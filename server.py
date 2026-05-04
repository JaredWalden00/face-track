"""FastAPI server that exposes the face-track pipeline over HTTP.

Run with:
    python server.py

Then on a device on the same WiFi, navigate to http://<windows-ip>:8000.

Two flows:
- "session": upload once, then scrub / play / preview frames live, then
  optionally kick off an export. This is what the web UI uses so that a phone
  can drive the same scrub-and-play experience as the desktop app.
- "job": background export of a (session, params) pair into an mp4 file that
  can be downloaded.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from exporter import export_video, probe_video, read_frame
from overlay import OverlayParams, load_overlay_png, render_overlay
from tracker import FaceTracker


HERE = Path(__file__).resolve().parent
WEB_DIR = HERE / "web"
JOB_TTL_SECONDS = 60 * 60        # auto-evict finished jobs after 1 hour
SESSION_TTL_SECONDS = 60 * 30    # auto-evict idle sessions after 30 minutes
PREVIEW_MAX_SIDE = 1280          # cap preview frame long-side (mobile bandwidth)


@dataclass
class SessionState:
    """One uploaded video + overlay, kept around to serve preview frames."""
    session_id: str
    work_dir: Path
    video_path: Path
    overlay_path: Path
    overlay_bgra: np.ndarray
    video_info: dict
    tracker: FaceTracker
    last_used: float = field(default_factory=time.time)
    render_lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class JobState:
    job_id: str
    work_dir: Path
    input_path: Path
    overlay_path: Path
    output_path: Path
    status: str = "queued"          # queued | running | done | error | cancelled
    progress: float = 0.0
    message: str = ""
    error: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


_sessions: dict[str, SessionState] = {}
_sessions_lock = threading.Lock()
_jobs: dict[str, JobState] = {}
_jobs_lock = threading.Lock()


# ---- helpers ----

def _safe_filename(name: str) -> str:
    name = Path(name).name
    return "".join(c if c.isalnum() or c in "._- " else "_" for c in name) or "file"


def _now() -> float:
    return time.time()


def _get_session(sid: str) -> SessionState:
    with _sessions_lock:
        s = _sessions.get(sid)
    if s is None:
        raise HTTPException(404, "Session not found")
    s.last_used = _now()
    return s


def _delete_session(sid: str) -> None:
    with _sessions_lock:
        s = _sessions.pop(sid, None)
    if s is None:
        return
    try:
        s.tracker.close()
    except Exception:
        pass
    shutil.rmtree(s.work_dir, ignore_errors=True)


def _cleanup_idle_sessions() -> None:
    now = _now()
    with _sessions_lock:
        stale = [s.session_id for s in _sessions.values()
                 if now - s.last_used > SESSION_TTL_SECONDS]
    for sid in stale:
        _delete_session(sid)


def _delete_job(job_id: str) -> None:
    with _jobs_lock:
        j = _jobs.pop(job_id, None)
    if j is None:
        return
    shutil.rmtree(j.work_dir, ignore_errors=True)


def _cleanup_old_jobs() -> None:
    now = _now()
    with _jobs_lock:
        stale = [j.job_id for j in _jobs.values()
                 if j.finished_at is not None and now - j.finished_at > JOB_TTL_SECONDS]
    for jid in stale:
        _delete_job(jid)


def _render_session_frame(
    session: SessionState,
    frame_index: int,
    params: OverlayParams,
    reset_tracker: bool,
) -> bytes:
    rotation = int(session.video_info.get("rotation") or 0)
    frame = read_frame(str(session.video_path), frame_index, rotation=rotation)

    pose = session.tracker.process(frame, reset_first=reset_tracker)
    if pose.ok:
        frame = render_overlay(frame, session.overlay_bgra, pose, params)

    h, w = frame.shape[:2]
    long_side = max(h, w)
    if long_side > PREVIEW_MAX_SIDE:
        scale = PREVIEW_MAX_SIDE / long_side
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise HTTPException(500, "JPEG encode failed")
    return buf.tobytes()


def _run_export(job: JobState, params: OverlayParams) -> None:
    def progress(pct: float, msg: str) -> None:
        with _jobs_lock:
            job.progress = pct
            job.message = msg

    with _jobs_lock:
        job.status = "running"

    try:
        export_video(
            input_path=str(job.input_path),
            overlay_png_path=str(job.overlay_path),
            output_path=str(job.output_path),
            params=params,
            progress=progress,
            cancel_event=job.cancel_event,
        )
    except Exception as e:
        with _jobs_lock:
            job.status = "cancelled" if "cancelled" in str(e).lower() else "error"
            job.error = str(e)
            job.finished_at = _now()
        return

    with _jobs_lock:
        job.status = "done"
        job.progress = 100.0
        job.message = "Done."
        job.finished_at = _now()


# ---- FastAPI app ----

app = FastAPI(title="face-track")

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def root():
    index = WEB_DIR / "index.html"
    if not index.exists():
        return HTMLResponse(
            "<h1>face-track</h1><p>Web UI not built yet.</p>", status_code=200,
        )
    return HTMLResponse(index.read_text(encoding="utf-8"))


# ---- session endpoints ----

@app.post("/api/sessions")
async def create_session(
    video: UploadFile = File(...),
    overlay: UploadFile = File(...),
):
    _cleanup_idle_sessions()

    session_id = uuid.uuid4().hex
    work_dir = Path(tempfile.mkdtemp(prefix=f"facetrack-sess-{session_id[:8]}-"))

    video_path = work_dir / f"video_{_safe_filename(video.filename or 'in.mp4')}"
    overlay_path = work_dir / f"ov_{_safe_filename(overlay.filename or 'overlay.png')}"

    try:
        with video_path.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        with overlay_path.open("wb") as f:
            shutil.copyfileobj(overlay.file, f)

        info = probe_video(str(video_path))
        overlay_bgra = load_overlay_png(str(overlay_path))
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(400, f"Could not prepare session: {e}")

    session = SessionState(
        session_id=session_id,
        work_dir=work_dir,
        video_path=video_path,
        overlay_path=overlay_path,
        overlay_bgra=overlay_bgra,
        video_info=info,
        tracker=FaceTracker(),
    )
    with _sessions_lock:
        _sessions[session_id] = session

    return {
        "session_id": session_id,
        "frames": int(info.get("frames") or 0),
        "fps": float(info.get("fps") or 30.0),
        "width": int(info.get("width") or 0),
        "height": int(info.get("height") or 0),
        "rotation": int(info.get("rotation") or 0),
    }


@app.get("/api/sessions/{sid}/frame")
def session_frame(
    sid: str,
    index: int = Query(0, ge=0),
    scale: float = Query(1.0),
    offset_x_mm: float = Query(0.0),
    offset_y_mm: float = Query(0.0),
    offset_z_mm: float = Query(0.0),
    reset: int = Query(0, ge=0, le=1),
):
    session = _get_session(sid)
    total = int(session.video_info.get("frames") or 0)
    if total > 0:
        index = min(index, total - 1)

    params = OverlayParams(
        scale=scale,
        offset_x_mm=offset_x_mm,
        offset_y_mm=offset_y_mm,
        offset_z_mm=offset_z_mm,
    )

    with session.render_lock:
        jpeg = _render_session_frame(session, index, params, reset_tracker=bool(reset))

    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/sessions/{sid}/reset")
def session_reset(sid: str):
    session = _get_session(sid)
    with session.render_lock:
        session.tracker.reset()
    return {"ok": True}


@app.post("/api/sessions/{sid}/export")
async def session_export(sid: str, params: dict):
    session = _get_session(sid)
    overlay_params = OverlayParams(
        scale=float(params.get("scale", 1.0)),
        offset_x_mm=float(params.get("offset_x_mm", 0.0)),
        offset_y_mm=float(params.get("offset_y_mm", 0.0)),
        offset_z_mm=float(params.get("offset_z_mm", 0.0)),
    )

    job_id = uuid.uuid4().hex
    job_dir = Path(tempfile.mkdtemp(prefix=f"facetrack-job-{job_id[:8]}-"))
    output_path = job_dir / "out.mp4"

    job = JobState(
        job_id=job_id,
        work_dir=job_dir,
        input_path=session.video_path,
        overlay_path=session.overlay_path,
        output_path=output_path,
    )
    with _jobs_lock:
        _jobs[job_id] = job

    threading.Thread(target=_run_export, args=(job, overlay_params), daemon=True).start()
    return {"job_id": job_id}


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    _delete_session(sid)
    return {"ok": True}


# ---- job endpoints ----

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return {
            "job_id": job.job_id,
            "status": job.status,
            "progress": job.progress,
            "message": job.message,
            "error": job.error,
        }


@app.get("/api/jobs/{job_id}/result")
def download_result(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        if job.status != "done":
            raise HTTPException(409, f"Job is {job.status}")
        out = job.output_path
    if not out.exists():
        raise HTTPException(410, "Output file is gone")
    return FileResponse(
        path=str(out),
        media_type="video/mp4",
        filename=f"facetrack_{job_id[:8]}.mp4",
    )


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        job.cancel_event.set()
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    _delete_job(job_id)
    return {"ok": True}


def main() -> None:
    if sys.version_info < (3, 9):
        sys.stderr.write(
            f"face-track requires Python >= 3.9. Detected: {sys.version.split()[0]}\n"
        )
        sys.exit(1)
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
