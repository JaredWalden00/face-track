import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import EMA_ALPHA


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_FILENAME = "face_landmarker.task"

# MediaPipe's face geometry pipeline assumes a perspective camera with
# this vertical FOV. We must use matching intrinsics when projecting
# points transformed by `facial_transformation_matrixes`, otherwise the
# overlay drifts off the face.
MP_VERTICAL_FOV_DEG = 63.0

# MediaPipe canonical face coords:  X right, Y up,  Z toward viewer.
# OpenCV camera coords:             X right, Y down, Z away from camera.
# Flipping Y and Z converts between them.
_MP_TO_CV = np.diag([1.0, -1.0, -1.0])

# MediaPipe's canonical face model is in centimeters; our overlay corners
# are in millimeters, so we scale the translation accordingly.
_CM_TO_MM = 10.0

# Cap the tracker's input resolution so 4K+ inputs don't tank playback.
# The matrix MediaPipe returns is FOV-only (no pixel units), so we can
# downscale the image we feed to MediaPipe without affecting the pose;
# we just have to build the projection K from the *original* dimensions.
_TRACKING_MAX_LONG_SIDE = 1920

# When detection fails for a few frames in a row (head briefly turning to
# profile / behind), keep displaying the overlay at the last good pose for
# up to this many consecutive misses (~1 s at 30 fps). After that the
# overlay hides, so a person actually leaving frame doesn't leave a ghost.
_HOLD_MISSES = 30


def _model_path() -> str:
    here = Path(__file__).resolve().parent
    models_dir = here / "models"
    models_dir.mkdir(exist_ok=True)
    target = models_dir / MODEL_FILENAME
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(target)
    return str(target)


@dataclass
class Pose:
    rvec: np.ndarray
    tvec: np.ndarray
    K: np.ndarray
    dist: np.ndarray
    ok: bool


def _intrinsics(width: int, height: int):
    fy = (height / 2.0) / math.tan(math.radians(MP_VERTICAL_FOV_DEG / 2.0))
    fx = fy
    K = np.array(
        [[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)
    return K, dist


class FaceTracker:
    def __init__(self):
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        BaseOptions = mp.tasks.BaseOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path()),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._smoothed_rvec: Optional[np.ndarray] = None
        self._smoothed_tvec: Optional[np.ndarray] = None
        self._last_pose: Optional[Pose] = None
        # (cx, cy, w, h) of last detected face in original-frame pixel coords.
        # Used as a tracking ROI so subsequent frames search a small region
        # around the last position — handles small / partially-off-frame faces.
        self._last_face_bbox: Optional[tuple] = None
        # Consecutive frames since last successful detection. Drives the
        # "hold last pose" behavior in _fail_soft.
        self._miss_count: int = 0

    def reset(self):
        self._smoothed_rvec = None
        self._smoothed_tvec = None
        self._last_pose = None
        self._last_face_bbox = None
        self._miss_count = 0

    @staticmethod
    def _crop_with_pad(
        frame: np.ndarray, cx: float, cy: float, cw: int, ch: int
    ):
        """Return a (ch, cw) crop centered on (cx, cy), padding with black
        where the requested region falls outside the frame. Also returns the
        crop's top-left (x0, y0) in original-frame coords (may be negative)."""
        fh, fw = frame.shape[:2]
        x0 = int(round(cx - cw / 2))
        y0 = int(round(cy - ch / 2))
        sx0 = max(0, x0)
        sy0 = max(0, y0)
        sx1 = min(fw, x0 + cw)
        sy1 = min(fh, y0 + ch)
        out = np.zeros((ch, cw, frame.shape[2]), dtype=frame.dtype)
        if sx1 > sx0 and sy1 > sy0:
            dx0 = sx0 - x0
            dy0 = sy0 - y0
            out[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = (
                frame[sy0:sy1, sx0:sx1]
            )
        return out, x0, y0

    def close(self):
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _fail_soft(self, K, dist) -> Pose:
        if self._last_pose is not None:
            # Hold the last good pose (with its own K) through brief
            # detection drops — head turning to profile / behind. After
            # _HOLD_MISSES consecutive failures the overlay hides.
            still_holding = self._miss_count <= _HOLD_MISSES
            return Pose(
                rvec=self._last_pose.rvec.copy(),
                tvec=self._last_pose.tvec.copy(),
                K=self._last_pose.K if still_holding else K,
                dist=self._last_pose.dist if still_holding else dist,
                ok=still_holding,
            )
        return Pose(
            rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), K=K, dist=dist, ok=False
        )

    def _detect_in(self, sub_frame: np.ndarray, x0: int, y0: int):
        """Run MediaPipe on a sub-image. Returns
        (rvec, tvec, K, dist, bbox) or None.

        - K's principal point is offset by (x0, y0) so projected pixels land
          in the *original* frame's coordinate space.
        - bbox is (cx, cy, w, h) of the detected face, also in original-frame
          coords. Used to drive the ROI memory.
        Smoothing is *not* applied here.
        """
        h, w = sub_frame.shape[:2]
        K, dist = _intrinsics(w, h)
        K[0, 2] += x0
        K[1, 2] += y0

        long_side = max(w, h)
        if long_side > _TRACKING_MAX_LONG_SIDE:
            track_scale = _TRACKING_MAX_LONG_SIDE / long_side
            tw = max(1, int(round(w * track_scale)))
            th = max(1, int(round(h * track_scale)))
            track_frame = cv2.resize(
                sub_frame, (tw, th), interpolation=cv2.INTER_AREA
            )
        else:
            track_frame = sub_frame

        rgb = cv2.cvtColor(track_frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.facial_transformation_matrixes or not result.face_landmarks:
            return None

        M = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
        R_cv = _MP_TO_CV @ M[:3, :3]
        t_cv = (_MP_TO_CV @ M[:3, 3].reshape(3, 1)) * _CM_TO_MM
        rvec, _ = cv2.Rodrigues(R_cv)

        landmarks = result.face_landmarks[0]
        xs = np.fromiter((lm.x for lm in landmarks), dtype=np.float64)
        ys = np.fromiter((lm.y for lm in landmarks), dtype=np.float64)
        bbox_x_min = float(xs.min()) * w + x0
        bbox_x_max = float(xs.max()) * w + x0
        bbox_y_min = float(ys.min()) * h + y0
        bbox_y_max = float(ys.max()) * h + y0
        bbox = (
            (bbox_x_min + bbox_x_max) * 0.5,
            (bbox_y_min + bbox_y_max) * 0.5,
            bbox_x_max - bbox_x_min,
            bbox_y_max - bbox_y_min,
        )
        return rvec, t_cv, K, dist, bbox

    def process(self, frame_bgr: np.ndarray, reset_first: bool = False) -> Pose:
        if reset_first:
            self.reset()

        h, w = frame_bgr.shape[:2]
        K_full, dist_full = _intrinsics(w, h)

        # Cascade order:
        #   1. ROI around last detected face (memory-based tracking)
        #   2. Full frame
        #   3. Progressively tighter center crops (catches small faces
        #      when there's no prior bbox to seed the ROI)
        # Each crop builds K with its principal point offset by the crop's
        # top-left so projected overlay pixels still land in the original
        # frame's coordinate space.
        attempts = []

        if self._last_face_bbox is not None:
            bcx, bcy, bw, bh = self._last_face_bbox
            roi_size = int(round(max(bw, bh) * 2.5))
            roi_size = max(roi_size, 192)
            roi_size = min(roi_size, max(w, h))
            roi_crop, rx0, ry0 = self._crop_with_pad(
                frame_bgr, bcx, bcy, roi_size, roi_size
            )
            attempts.append((roi_crop, rx0, ry0))

        attempts.append((frame_bgr, 0, 0))

        for frac in (0.6, 0.4):
            cw = max(192, int(round(w * frac)))
            ch = max(192, int(round(h * frac)))
            if cw >= w and ch >= h:
                continue
            x0 = (w - cw) // 2
            y0 = (h - ch) // 2
            attempts.append((frame_bgr[y0:y0 + ch, x0:x0 + cw], x0, y0))

        for sub_frame, x0, y0 in attempts:
            detection = self._detect_in(sub_frame, x0, y0)
            if detection is None:
                continue
            rvec, tvec, K, dist, bbox = detection

            if self._smoothed_rvec is None:
                self._smoothed_rvec = rvec.copy()
                self._smoothed_tvec = tvec.copy()
            else:
                self._smoothed_rvec = (
                    EMA_ALPHA * rvec + (1.0 - EMA_ALPHA) * self._smoothed_rvec
                )
                self._smoothed_tvec = (
                    EMA_ALPHA * tvec + (1.0 - EMA_ALPHA) * self._smoothed_tvec
                )

            self._last_face_bbox = bbox
            self._miss_count = 0

            pose = Pose(
                rvec=self._smoothed_rvec.copy(),
                tvec=self._smoothed_tvec.copy(),
                K=K,
                dist=dist,
                ok=True,
            )
            self._last_pose = pose
            return pose

        self._miss_count += 1
        return self._fail_soft(K_full, dist_full)
