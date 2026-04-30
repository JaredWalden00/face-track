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
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._smoothed_rvec: Optional[np.ndarray] = None
        self._smoothed_tvec: Optional[np.ndarray] = None
        self._last_pose: Optional[Pose] = None

    def reset(self):
        self._smoothed_rvec = None
        self._smoothed_tvec = None
        self._last_pose = None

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
            return Pose(
                rvec=self._last_pose.rvec.copy(),
                tvec=self._last_pose.tvec.copy(),
                K=K,
                dist=dist,
                ok=False,
            )
        return Pose(
            rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), K=K, dist=dist, ok=False
        )

    def process(self, frame_bgr: np.ndarray, reset_first: bool = False) -> Pose:
        if reset_first:
            self.reset()

        h, w = frame_bgr.shape[:2]
        K, dist = _intrinsics(w, h)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.facial_transformation_matrixes:
            return self._fail_soft(K, dist)

        M = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
        R_mp = M[:3, :3]
        t_mp = M[:3, 3].reshape(3, 1)

        R_cv = _MP_TO_CV @ R_mp
        t_cv = (_MP_TO_CV @ t_mp) * _CM_TO_MM

        rvec, _ = cv2.Rodrigues(R_cv)
        tvec = t_cv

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

        pose = Pose(
            rvec=self._smoothed_rvec.copy(),
            tvec=self._smoothed_tvec.copy(),
            K=K,
            dist=dist,
            ok=True,
        )
        self._last_pose = pose
        return pose
