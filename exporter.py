import os
import queue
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


_ROT_FLAGS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def apply_rotation(frame: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate frame by 0/90/180/270 degrees clockwise. No-op for 0 / unknown."""
    flag = _ROT_FLAGS.get(rotation % 360)
    return cv2.rotate(frame, flag) if flag is not None else frame


def _meta_rotation(cap) -> int:
    """Read CAP_PROP_ORIENTATION_META; returns 0 / 90 / 180 / 270."""
    try:
        return int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    except Exception:
        return 0


def open_video_oriented(path: str):
    """Open a VideoCapture with auto-rotation requested. Returns
    (cap, manual_rotation) where manual_rotation is the *additional* rotation
    that the caller must apply to each read frame (0 if OpenCV already handled
    it). Caller owns cap and must release it."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
    except Exception:
        pass

    meta_rot = _meta_rotation(cap)
    if meta_rot == 0:
        return cap, 0

    # Probe the first frame to find out whether OpenCV honored the AUTO flag.
    ret, sample = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if not ret:
        return cap, 0

    fh, fw = sample.shape[:2]
    if meta_rot in (90, 270):
        # If frame is already taller than wide, OpenCV did the rotation for us.
        return (cap, 0) if fh > fw else (cap, meta_rot)
    # 180° doesn't change aspect ratio, so we can't detect from shape; just
    # apply it manually.
    return cap, 180


def export_video(
    input_path: str,
    overlay_png_path: str,
    output_path: str,
    params: OverlayParams,
    progress: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    cap, manual_rot = open_video_oriented(input_path)

    fps_raw = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = fps_raw if 1.0 <= fps_raw <= 240.0 else 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # Get true (rotated) dims from the first frame, then rewind.
    ret, first = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(f"Could not read first frame: {input_path}")
    if manual_rot:
        first = apply_rotation(first, manual_rot)
    src_h, src_w = first.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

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
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
        "-c:a", "aac",
        "-b:a", "192k",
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

    # Pipeline: reader thread reads + rotates, main thread tracks + composites,
    # writer thread sends bytes to ffmpeg. Bounded queues give backpressure.
    SENTINEL = object()
    reader_q: "queue.Queue" = queue.Queue(maxsize=4)
    writer_q: "queue.Queue" = queue.Queue(maxsize=4)

    pipe_broken = False
    cancelled = False
    written = 0

    def reader_worker():
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return
                ret_, frame = cap.read()
                if not ret_:
                    return
                if manual_rot:
                    frame = apply_rotation(frame, manual_rot)
                while True:
                    try:
                        reader_q.put(frame, timeout=0.5)
                        break
                    except queue.Full:
                        if cancel_event is not None and cancel_event.is_set():
                            return
        finally:
            try:
                reader_q.put(SENTINEL, timeout=2)
            except queue.Full:
                pass

    def writer_worker():
        nonlocal pipe_broken
        while True:
            item = writer_q.get()
            if item is SENTINEL:
                return
            try:
                proc.stdin.write(item.tobytes())
            except (BrokenPipeError, OSError):
                pipe_broken = True
                # Drain remaining items so the producer doesn't block forever.
                while True:
                    nxt = writer_q.get()
                    if nxt is SENTINEL:
                        return

    rt = threading.Thread(target=reader_worker, daemon=True)
    wt = threading.Thread(target=writer_worker, daemon=True)
    rt.start()
    wt.start()

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            try:
                frame = reader_q.get(timeout=2)
            except queue.Empty:
                continue
            if frame is SENTINEL:
                break

            pose = tracker.process(frame)
            if pose.ok or pose.rvec is not None:
                frame = render_overlay(frame, png, pose, params)

            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = frame[:out_h, :out_w]

            while True:
                try:
                    writer_q.put(frame, timeout=0.5)
                    break
                except queue.Full:
                    if pipe_broken or (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        break
            if pipe_broken:
                break

            written += 1
            if progress is not None:
                pct = (written / total * 100.0) if total > 0 else 0.0
                progress(pct, f"Frame {written}/{total}")
    finally:
        # Tell writer to drain and exit.
        try:
            writer_q.put(SENTINEL, timeout=5)
        except queue.Full:
            pass
        wt.join(timeout=10)
        # Reader: signal cancel so it stops reading; drain any leftovers.
        if cancel_event is not None:
            cancel_event.set()
        while True:
            try:
                item = reader_q.get_nowait()
            except queue.Empty:
                break
            if item is SENTINEL:
                break
        rt.join(timeout=2)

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
    cap, manual_rot = open_video_oriented(path)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(f"Could not read first frame: {path}")
    if manual_rot:
        frame = apply_rotation(frame, manual_rot)
    h, w = frame.shape[:2]
    info = {
        "width": w,
        "height": h,
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0,
        "rotation": manual_rot,
    }
    cap.release()
    return info


def read_frame(path: str, frame_index: int, rotation: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index))
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index}")
    if rotation:
        frame = apply_rotation(frame, rotation)
    return frame
