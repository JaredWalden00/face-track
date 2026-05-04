import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from config import (
    DEFAULT_OFFSET_X_MM,
    DEFAULT_OFFSET_Y_MM,
    DEFAULT_OFFSET_Z_MM,
    DEFAULT_SCALE,
)
from exporter import apply_rotation, export_video, probe_video, read_frame
from overlay import OverlayParams, load_overlay_png, render_overlay
from tracker import FaceTracker


PREVIEW_W = 640
PREVIEW_H = 360


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("face-track")
        self.root.geometry("780x720")

        self.video_path: Optional[str] = None
        self.png_path: Optional[str] = None
        self.png_bgra: Optional[np.ndarray] = None
        self.video_info: Optional[dict] = None
        self.video_rotation: int = 0
        self.preview_tracker: Optional[FaceTracker] = None

        self._preview_after_id: Optional[str] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None

        self.export_thread: Optional[threading.Thread] = None
        self.cancel_event: Optional[threading.Event] = None
        self.progress_queue: "queue.Queue[tuple]" = queue.Queue()

        self.playing: bool = False
        self.playback_cap: Optional[cv2.VideoCapture] = None
        self._play_after_id: Optional[str] = None
        self._programmatic_seek: bool = False

        self._build_ui()
        self.root.after(100, self._drain_queue)

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(self.root)
        frm.pack(fill="both", expand=True, padx=8, pady=8)

        row = 0
        ttk.Label(frm, text="Video:").grid(row=row, column=0, sticky="e", **pad)
        self.video_var = tk.StringVar()
        ttk.Entry(frm, textvariable=self.video_var, width=60).grid(
            row=row, column=1, sticky="we", **pad
        )
        ttk.Button(frm, text="Browse...", command=self._browse_video).grid(
            row=row, column=2, **pad
        )

        row += 1
        ttk.Label(frm, text="Overlay PNG:").grid(row=row, column=0, sticky="e", **pad)
        self.png_var = tk.StringVar()
        ttk.Entry(frm, textvariable=self.png_var, width=60).grid(
            row=row, column=1, sticky="we", **pad
        )
        ttk.Button(frm, text="Browse...", command=self._browse_png).grid(
            row=row, column=2, **pad
        )

        row += 1
        ttk.Label(frm, text="Frame:").grid(row=row, column=0, sticky="e", **pad)
        self.frame_var = tk.IntVar(value=0)
        self.frame_slider = ttk.Scale(
            frm, from_=0, to=0, orient="horizontal",
            variable=self.frame_var, command=self._on_frame_slider,
        )
        self.frame_slider.grid(row=row, column=1, columnspan=2, sticky="we", **pad)

        row += 1
        settings = ttk.Frame(frm)
        settings.grid(row=row, column=0, columnspan=3, sticky="we", **pad)
        settings.columnconfigure(2, weight=1)

        self.scale_var = self._build_setting_row(
            settings, 0, "Scale:", DEFAULT_SCALE, 0.1, 5.0
        )
        self.ox_var = self._build_setting_row(
            settings, 1, "Offset X (mm):", DEFAULT_OFFSET_X_MM, -300.0, 300.0
        )
        self.oy_var = self._build_setting_row(
            settings, 2, "Offset Y (mm):", DEFAULT_OFFSET_Y_MM, -300.0, 300.0
        )
        self.oz_var = self._build_setting_row(
            settings, 3, "Offset Z (mm):", DEFAULT_OFFSET_Z_MM, -200.0, 200.0
        )

        row += 1
        self.canvas = tk.Canvas(
            frm, width=PREVIEW_W, height=PREVIEW_H, bg="#222", highlightthickness=0
        )
        self.canvas.grid(row=row, column=0, columnspan=3, pady=8)

        row += 1
        button_row = ttk.Frame(frm)
        button_row.grid(row=row, column=0, columnspan=3, sticky="we", **pad)
        self.play_btn = ttk.Button(button_row, text="Play", command=self._on_play_toggle)
        self.play_btn.pack(side="left")
        self.export_btn = ttk.Button(button_row, text="Export...", command=self._on_export)
        self.export_btn.pack(side="left", padx=8)
        self.cancel_btn = ttk.Button(
            button_row, text="Cancel", command=self._on_cancel, state="disabled"
        )
        self.cancel_btn.pack(side="left")
        self.reset_btn = ttk.Button(
            button_row, text="Reset Tracking", command=self._on_reset_tracking
        )
        self.reset_btn.pack(side="left", padx=8)

        row += 1
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress = ttk.Progressbar(
            frm, orient="horizontal", mode="determinate", variable=self.progress_var,
            maximum=100.0,
        )
        self.progress.grid(row=row, column=0, columnspan=3, sticky="we", **pad)

        row += 1
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(frm, textvariable=self.status_var).grid(
            row=row, column=0, columnspan=3, sticky="w", **pad
        )

        frm.columnconfigure(1, weight=1)

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[
                ("Video", "*.mp4 *.mov *.avi *.mkv *.webm"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            info = probe_video(path)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        if self.playing:
            self._stop_playback()
        self.video_path = path
        self.video_info = info
        self.video_rotation = int(info.get("rotation", 0))
        self.video_var.set(path)
        max_frame = max(0, info["frames"] - 1)
        self.frame_slider.configure(to=max_frame)
        self.frame_var.set(0)
        if self.preview_tracker is not None:
            self.preview_tracker.close()
        self.preview_tracker = FaceTracker()
        self._schedule_preview()

    def _browse_png(self):
        path = filedialog.askopenfilename(
            title="Select overlay PNG",
            filetypes=[("PNG", "*.png"), ("Image", "*.png *.jpg *.jpeg"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.png_bgra = load_overlay_png(path)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        self.png_path = path
        self.png_var.set(path)
        self._schedule_preview()

    def _build_setting_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        default: float,
        lo: float,
        hi: float,
    ) -> tk.StringVar:
        pad = {"padx": 4, "pady": 3}
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="e", **pad)

        str_var = tk.StringVar(value=f"{default:g}")
        dbl_var = tk.DoubleVar(value=default)
        syncing = {"flag": False}

        def on_dbl_change(*_args):
            if syncing["flag"]:
                return
            try:
                v = dbl_var.get()
            except tk.TclError:
                return
            syncing["flag"] = True
            try:
                str_var.set(f"{v:.4g}")
            finally:
                syncing["flag"] = False
            self._on_setting_change()

        def on_str_change(*_args):
            if syncing["flag"]:
                return
            text = str_var.get().strip()
            try:
                v = float(text)
            except (ValueError, TypeError):
                return
            v_clamped = max(lo, min(hi, v))
            syncing["flag"] = True
            try:
                dbl_var.set(v_clamped)
            finally:
                syncing["flag"] = False
            self._on_setting_change()

        dbl_var.trace_add("write", on_dbl_change)
        str_var.trace_add("write", on_str_change)

        ttk.Entry(parent, textvariable=str_var, width=10).grid(
            row=row, column=1, sticky="w", **pad
        )
        ttk.Scale(
            parent, from_=lo, to=hi, orient="horizontal", variable=dbl_var
        ).grid(row=row, column=2, sticky="we", **pad)

        return str_var

    def _on_setting_change(self):
        if self.playing:
            return
        self._schedule_preview()

    @staticmethod
    def _parse_float(value: str, default: float) -> float:
        try:
            return float(str(value).strip())
        except (ValueError, TypeError):
            return default

    def _current_params(self) -> OverlayParams:
        return OverlayParams(
            scale=self._parse_float(self.scale_var.get(), DEFAULT_SCALE),
            offset_x_mm=self._parse_float(self.ox_var.get(), DEFAULT_OFFSET_X_MM),
            offset_y_mm=self._parse_float(self.oy_var.get(), DEFAULT_OFFSET_Y_MM),
            offset_z_mm=self._parse_float(self.oz_var.get(), DEFAULT_OFFSET_Z_MM),
        )

    def _on_frame_slider(self, _value=None):
        if self._programmatic_seek:
            return
        if self.playing and self.playback_cap is not None:
            idx = int(float(self.frame_var.get()))
            self.playback_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            if self.preview_tracker is not None:
                self.preview_tracker.reset()
            return
        self._schedule_preview()

    def _schedule_preview(self):
        if self._preview_after_id is not None:
            self.root.after_cancel(self._preview_after_id)
        self._preview_after_id = self.root.after(150, self._render_preview)

    def _render_preview(self):
        self._preview_after_id = None
        if self.video_path is None or self.playing:
            return
        try:
            frame = read_frame(
                self.video_path,
                int(self.frame_var.get()),
                rotation=self.video_rotation,
            )
        except Exception as e:
            self.status_var.set(f"Preview error: {e}")
            return
        self._render_frame_to_canvas(frame, reset_tracker=True)

    def _render_frame_to_canvas(
        self, frame: np.ndarray, reset_tracker: bool = False
    ) -> None:
        if self.png_bgra is not None and self.preview_tracker is not None:
            pose = self.preview_tracker.process(frame, reset_first=reset_tracker)
            params = self._current_params()
            if pose.ok:
                frame = render_overlay(frame, self.png_bgra, pose, params)

        h, w = frame.shape[:2]
        target_scale = min(PREVIEW_W / w, PREVIEW_H / h)
        if target_scale < 1.0:
            nw = max(1, int(w * target_scale))
            nh = max(1, int(h * target_scale))
            display = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            display = frame

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo_image = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(PREVIEW_W // 2, PREVIEW_H // 2, image=self._photo_image)

    def _on_play_toggle(self):
        if self.playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self):
        if self.video_path is None or self.video_info is None:
            messagebox.showwarning("No video", "Pick a video first.")
            return
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            messagebox.showerror("Error", f"Could not open video: {self.video_path}")
            return
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
        except Exception:
            pass
        start_idx = int(float(self.frame_var.get()))
        if start_idx >= max(0, self.video_info["frames"] - 1):
            start_idx = 0
            self._programmatic_seek = True
            try:
                self.frame_var.set(0)
            finally:
                self._programmatic_seek = False
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        self.playback_cap = cap
        if self.preview_tracker is not None:
            self.preview_tracker.reset()
        self.playing = True
        self.play_btn.configure(text="Pause")
        self.status_var.set("Playing...")
        self._play_tick()

    def _stop_playback(self):
        self.playing = False
        if self._play_after_id is not None:
            try:
                self.root.after_cancel(self._play_after_id)
            except Exception:
                pass
            self._play_after_id = None
        if self.playback_cap is not None:
            self.playback_cap.release()
            self.playback_cap = None
        self.play_btn.configure(text="Play")
        self.status_var.set("Paused.")

    def _play_tick(self):
        self._play_after_id = None
        if not self.playing or self.playback_cap is None:
            return

        t0 = time.perf_counter()
        ret, frame = self.playback_cap.read()
        if not ret:
            self.status_var.set("End of video.")
            self._stop_playback()
            return

        if self.video_rotation:
            frame = apply_rotation(frame, self.video_rotation)

        cur_idx = int(self.playback_cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self._programmatic_seek = True
        try:
            self.frame_var.set(cur_idx)
        finally:
            self._programmatic_seek = False

        self._render_frame_to_canvas(frame)

        fps = self.video_info["fps"] if self.video_info else 30.0
        target_ms = max(1, int(round(1000.0 / max(1.0, fps))))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        delay = max(1, target_ms - elapsed_ms)
        self._play_after_id = self.root.after(delay, self._play_tick)

    def _on_export(self):
        if self.video_path is None or self.png_path is None:
            messagebox.showwarning("Missing input", "Pick a video and an overlay PNG first.")
            return
        default_name = Path(self.video_path).stem + "_facetrack.mp4"
        out = filedialog.asksaveasfilename(
            title="Export to...",
            defaultextension=".mp4",
            initialfile=default_name,
            filetypes=[("MP4", "*.mp4")],
        )
        if not out:
            return

        if self.playing:
            self._stop_playback()

        params = self._current_params()
        self.cancel_event = threading.Event()
        self.export_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress_var.set(0.0)
        self.status_var.set("Exporting...")

        def worker():
            try:
                export_video(
                    input_path=self.video_path,
                    overlay_png_path=self.png_path,
                    output_path=out,
                    params=params,
                    progress=lambda pct, msg: self.progress_queue.put(("progress", pct, msg)),
                    cancel_event=self.cancel_event,
                )
                self.progress_queue.put(("done", out))
            except Exception as e:
                self.progress_queue.put(("error", str(e)))

        self.export_thread = threading.Thread(target=worker, daemon=True)
        self.export_thread.start()

    def _on_cancel(self):
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status_var.set("Cancelling...")

    def _on_reset_tracking(self):
        if self.preview_tracker is not None:
            self.preview_tracker.close()
        self.preview_tracker = FaceTracker() if self.video_path else None
        self.status_var.set("Tracking reset.")
        self._schedule_preview()

    def _drain_queue(self):
        try:
            while True:
                msg = self.progress_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, pct, status = msg
                    self.progress_var.set(pct)
                    self.status_var.set(status)
                elif kind == "done":
                    _, path = msg
                    self.progress_var.set(100.0)
                    self.status_var.set(f"Exported: {path}")
                    self.export_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    messagebox.showinfo("Done", f"Exported to:\n{path}")
                elif kind == "error":
                    _, err = msg
                    self.status_var.set(f"Error: {err}")
                    self.export_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    messagebox.showerror("Export failed", err)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_queue)

    def on_close(self):
        if self.playing:
            self._stop_playback()
        if self.preview_tracker is not None:
            self.preview_tracker.close()
        self.root.destroy()


def run():
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
