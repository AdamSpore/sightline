"""Zhang, Sugano & Bulling (ETRA 2018) 3D Perspective Data Normalization + Physics-Based
3D Gaze-Ray to Screen-Plane Intersection (arXiv:2502.04074).

Exact 1:1 port of macOS `PerspectiveNormalizer.swift` using NumPy + OpenCV `warpPerspective`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .eye_patch_analyzer import equalize_histogram
from .models import Point


@dataclass(frozen=True)
class NormalizationResult:
    virtual_rotation: np.ndarray  # (3, 3) float64, rows = [right, down, forward]
    homography: np.ndarray  # (3, 3) float64, W = K_virt * S * R_virt * K_cam^-1
    inverse_homography: np.ndarray  # (3, 3) float64, W^-1
    target_center_3d_mm: np.ndarray  # (3,) float64, [X_c, Y_c, Z_c] in camera mm
    camera_focal_px: float


def compute_normalization(
    image_width: float,
    image_height: float,
    horizontal_fov_degrees: float,
    target_pixel_top_left: Point,
    depth_mm: float,
    head_yaw_rad: float,
    head_roll_rad: float,
    roi_width: float,
    roi_height: float,
    focal_norm: float = 960.0,
    distance_norm_mm: float = 600.0,
) -> Optional[NormalizationResult]:
    if (
        image_width <= 16.0
        or image_height <= 16.0
        or roi_width < 8.0
        or roi_height < 8.0
        or not (15.0 < horizontal_fov_degrees < 150.0)
        or not target_pixel_top_left.is_finite
        or not math.isfinite(depth_mm)
        or not (120.0 < depth_mm < 2500.0)
        or focal_norm <= 10.0
        or distance_norm_mm <= 50.0
    ):
        return None

    safe_yaw = max(-1.1, min(1.1, head_yaw_rad)) if math.isfinite(head_yaw_rad) else 0.0
    safe_roll = max(-0.85, min(0.85, head_roll_rad)) if math.isfinite(head_roll_rad) else 0.0

    cx = image_width * 0.5
    cy = image_height * 0.5
    f_cam = (image_width * 0.5) / math.tan((horizontal_fov_degrees * 0.5) * math.pi / 180.0)
    if not math.isfinite(f_cam) or f_cam <= 10.0:
        return None

    xc = ((target_pixel_top_left.x - cx) / f_cam) * depth_mm
    yc = ((target_pixel_top_left.y - cy) / f_cam) * depth_mm
    zc = depth_mm
    center = np.array([xc, yc, zc], dtype=np.float64)
    dist = float(np.linalg.norm(center))
    if not math.isfinite(dist) or dist <= 100.0:
        return None

    forward = center / dist
    h_rx = np.array(
        [
            math.cos(safe_yaw) * math.cos(safe_roll),
            math.cos(safe_yaw) * math.sin(safe_roll),
            -math.sin(safe_yaw),
        ],
        dtype=np.float64,
    )
    raw_down = np.cross(forward, h_rx)
    down_len = float(np.linalg.norm(raw_down))
    if down_len <= 1e-6:
        return None
    down = raw_down / down_len

    raw_right = np.cross(down, forward)
    right_len = float(np.linalg.norm(raw_right))
    if right_len <= 1e-6:
        return None
    right = raw_right / right_len

    R = np.vstack([right, down, forward])  # rows = [right, down, forward]

    z_scale = distance_norm_mm / dist
    S = np.diag([1.0, 1.0, z_scale])
    k_virt = np.array(
        [
            [focal_norm, 0.0, roi_width * 0.5],
            [0.0, focal_norm, roi_height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    k_cam_inv = np.array(
        [
            [1.0 / f_cam, 0.0, -cx / f_cam],
            [0.0, 1.0 / f_cam, -cy / f_cam],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    W = k_virt @ S @ R @ k_cam_inv
    det = float(np.linalg.det(W))
    if not math.isfinite(det) or abs(det) <= 1e-12:
        return None
    W_inv = np.linalg.inv(W)
    if not np.all(np.isfinite(W_inv)):
        return None

    return NormalizationResult(
        virtual_rotation=R,
        homography=W,
        inverse_homography=W_inv,
        target_center_3d_mm=center,
        camera_focal_px=f_cam,
    )


def denormalize_gaze(
    yaw_norm_deg: float,
    pitch_norm_deg: float,
    virtual_rotation: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Converts virtual-camera gaze angles (+yaw = RIGHT, +pitch = UP, deg) back into real camera coordinates."""
    safe_yaw = max(-85.0, min(85.0, yaw_norm_deg)) if math.isfinite(yaw_norm_deg) else 0.0
    safe_pitch = max(-85.0, min(85.0, pitch_norm_deg)) if math.isfinite(pitch_norm_deg) else 0.0
    y_rad = safe_yaw * math.pi / 180.0
    p_rad = safe_pitch * math.pi / 180.0

    g_virt = np.array(
        [
            -math.cos(p_rad) * math.sin(y_rad),
            -math.sin(p_rad),
            -math.cos(p_rad) * math.cos(y_rad),
        ],
        dtype=np.float64,
    )
    raw_cam = virtual_rotation.T @ g_virt
    length = float(np.linalg.norm(raw_cam))
    g_cam = (raw_cam / length) if length > 1e-9 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    yaw_cam_rad = math.atan2(-float(g_cam[0]), max(1e-6, -float(g_cam[2])))
    pitch_cam_rad = math.asin(max(-1.0, min(1.0, -float(g_cam[1]))))
    yaw_cam_deg = max(-89.0, min(89.0, yaw_cam_rad * 180.0 / math.pi))
    pitch_cam_deg = max(-89.0, min(89.0, pitch_cam_rad * 180.0 / math.pi))
    return yaw_cam_deg, pitch_cam_deg, g_cam


def project_gaze_ray_to_screen_cm(
    center_3d_mm: np.ndarray,
    unit_ray_cam: np.ndarray,
) -> tuple[float, float]:
    """Intersects real-camera 3D gaze ray with display bezel plane Z=0, returning user-perspective cm."""
    gz = min(-0.18, float(unit_ray_cam[2]))
    t = -float(center_3d_mm[2]) / gz
    hit_x_mm = float(center_3d_mm[0]) + t * float(unit_ray_cam[0])
    hit_y_mm = float(center_3d_mm[1]) + t * float(unit_ray_cam[1])
    x_cm = max(-80.0, min(80.0, -hit_x_mm * 0.1))
    y_cm = max(-50.0, min(80.0, hit_y_mm * 0.1))
    return x_cm, y_cm


def warp_to_rgb(
    source_bgr: np.ndarray,
    homography: np.ndarray,
    dst_width: int = 224,
    dst_height: int = 224,
) -> Optional[np.ndarray]:
    """Exact bilinear perspective warp of BGR uint8 frame -> RGB float32 [H, W, 3] in [0, 1]."""
    if source_bgr is None or source_bgr.ndim != 3 or source_bgr.shape[2] < 3:
        return None
    if source_bgr.shape[0] < 4 or source_bgr.shape[1] < 4:
        return None
    warped_bgr = cv2.warpPerspective(
        source_bgr[:, :, :3],
        homography,
        (dst_width, dst_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    return warped_rgb.astype(np.float32) * (1.0 / 255.0)


def warp_to_grayscale(
    source_gray_u8: np.ndarray,
    homography: np.ndarray,
    target_width: int = 60,
    target_height: int = 36,
    mirror_horizontally: bool = False,
    apply_histogram_equalization: bool = False,
) -> Optional[np.ndarray]:
    """Exact bilinear perspective warp of grayscale uint8 frame -> float32 [H, W] in [0, 1]."""
    if source_gray_u8 is None or source_gray_u8.ndim != 2:
        return None
    if source_gray_u8.shape[0] < 4 or source_gray_u8.shape[1] < 4:
        return None
    warped = cv2.warpPerspective(
        source_gray_u8,
        homography,
        (target_width, target_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if mirror_horizontally:
        warped = np.ascontiguousarray(warped[:, ::-1])
    out = warped.astype(np.float32) * (1.0 / 255.0)
    if apply_histogram_equalization:
        return equalize_histogram(out)
    return out
