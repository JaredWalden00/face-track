from dataclasses import dataclass

import cv2
import numpy as np

from config import FACE_REF_WIDTH_MM
from tracker import Pose


@dataclass
class OverlayParams:
    scale: float = 1.0
    offset_x_mm: float = 0.0
    offset_y_mm: float = 0.0
    offset_z_mm: float = 0.0


def load_overlay_png(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def _model_corners(png_w: int, png_h: int, params: OverlayParams) -> np.ndarray:
    half_w = 0.5 * params.scale * FACE_REF_WIDTH_MM
    half_h = half_w * (png_h / png_w)
    cx = params.offset_x_mm
    cy = params.offset_y_mm
    cz = params.offset_z_mm
    return np.array(
        [
            (cx - half_w, cy + half_h, cz),
            (cx + half_w, cy + half_h, cz),
            (cx + half_w, cy - half_h, cz),
            (cx - half_w, cy - half_h, cz),
        ],
        dtype=np.float64,
    )


def render_overlay(
    frame_bgr: np.ndarray,
    png_bgra: np.ndarray,
    pose: Pose,
    params: OverlayParams,
) -> np.ndarray:
    if not pose.ok and pose.rvec is None:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    png_h, png_w = png_bgra.shape[:2]

    corners_3d = _model_corners(png_w, png_h, params)
    proj, _ = cv2.projectPoints(corners_3d, pose.rvec, pose.tvec, pose.K, pose.dist)
    proj = proj.reshape(-1, 2).astype(np.float32)

    if not np.all(np.isfinite(proj)):
        return frame_bgr

    src = np.array(
        [[0, 0], [png_w - 1, 0], [png_w - 1, png_h - 1], [0, png_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, proj)
    warped = cv2.warpPerspective(
        png_bgra,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
    rgb = warped[:, :, :3].astype(np.float32)
    base = frame_bgr.astype(np.float32)
    out = alpha * rgb + (1.0 - alpha) * base
    return out.astype(np.uint8)
