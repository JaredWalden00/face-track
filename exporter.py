import os
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

import cv2
import imageio_ffmpeg
import numpy as np

from overlay import OverlayParams, load_overlay_png, render_overlay
from tracker import FaceTracker


ProgressCallback = Callable[[float, str], None]


def _ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def _even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def export_video(
    input_path: str,
    overlay_png_path: str,
    output_path: str,
    params: OverlayParams,
    progress: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_raw = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = fps_raw if 1.0 <= fps_raw <= 240.0 else 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    if src_w <= 1 or src_h <= 1:
        cap.release()
        raise RuntimeError(
            f"Invalid source dimensions {src_w}x{src_h}; cannot export."
        )

    out_w = max(2, _even(src_w))
    out_h = max(2, _even(src_h))

    png = load_overlay_png(overlay_png_path)

    out_path = Path(output_path)
    tmp_path = out_path.parent / (out_path.name + ".tmp")

    cmd = [
        _ffmpeg_exe(),
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{fps}",
        "-i", "-",
        "-i", str(input_path),
        "-map", "0:v",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
        "-c:a", "copy",
        "-movflags", "+faststart",
        "-shortest",
        "-f", "mp4",
        str(tmp_path),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    tracker = FaceTracker()
    written = 0
    cancelled = False
    pipe_broken = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            ret, frame = cap.read()
            if not ret:
                break

            pose = tracker.process(frame)
            if pose.ok or pose.rvec is not None:
                frame = render_overlay(frame, png, pose, params)

            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = frame[:out_h, :out_w]

            try:
                proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError):
                pipe_broken = True
                break

            written += 1
            if progress is not None:
                pct = (written / total * 100.0) if total > 0 else 0.0
                progress(pct, f"Frame {written}/{total}")
    finally:
        cap.release()
        tracker.close()
        try:
            proc.stdin.close()
        except Exception:
            pass
        stderr_bytes = b""
        try:
            stderr_bytes = proc.stderr.read() or b""
        except Exception:
            pass
        rc = proc.wait()

    if cancelled:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise RuntimeError("Export cancelled.")

    if rc != 0 or pipe_broken:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        msg = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed (exit {rc}): {msg or 'unknown error'}")

    os.replace(tmp_path, out_path)
    if progress is not None:
        progress(100.0, "Done.")


def probe_video(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0,
    }
    cap.release()
    return info


def read_frame(path: str, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index))
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index}")
    return frame
