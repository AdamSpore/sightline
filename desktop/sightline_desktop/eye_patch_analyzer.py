"""Vectorized sub-pixel binocular eye analyzer implementing:
1. Timm & Barth (2011) gradient-vector dot-product iris/pupil localization
   with 3x3 quadratic sub-pixel peak refinement.
2. HiFiGaze-inspired corneal specular reflection centroid relative to iris center.
3. Exact 256-bin histogram equalization (`cv2.equalizeHist` equivalent) + rotated eye crop extraction.
4. Eye Aspect Ratio (EAR).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from .models import Point


@dataclass(frozen=True)
class IrisLocalizationResult:
    iris_center: Point
    normalized_offset: Point
    corneal_offset: Point
    confidence: float


def localize_iris(grayscale: np.ndarray) -> IrisLocalizationResult:
    """Runs Timm & Barth sub-pixel iris localization on a 2D float32 grayscale patch [H, W] in [0, 1]."""
    if grayscale is None or grayscale.ndim != 2:
        return IrisLocalizationResult(Point(), Point(), Point(), 0.0)
    height, width = grayscale.shape
    if width < 9 or height < 7:
        return IrisLocalizationResult(
            Point(width * 0.5, height * 0.5),
            Point(),
            Point(),
            0.0,
        )

    patch = np.asarray(grayscale, dtype=np.float32)
    # 1. Exact 3x3 Gaussian blur [[1,2,1],[2,4,2],[1,2,1]] / 16 with edge clamping.
    padded = np.pad(patch, ((1, 1), (1, 1)), mode="edge")
    smooth = (
        padded[:-2, :-2]
        + 2.0 * padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + 2.0 * padded[1:-1, :-2]
        + 4.0 * padded[1:-1, 1:-1]
        + 2.0 * padded[1:-1, 2:]
        + padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
    ) * (1.0 / 16.0)

    # 2. Central-difference gradients on interior pixels.
    gx = 0.5 * (smooth[1:-1, 2:] - smooth[1:-1, :-2])
    gy = 0.5 * (smooth[2:, 1:-1] - smooth[:-2, 1:-1])
    mag = np.hypot(gx, gy)

    mean_mag = float(np.mean(mag))
    std_mag = float(np.std(mag))
    thresh = mean_mag + 0.3 * std_mag

    mask = (mag > thresh) & (mag > 1e-4)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return IrisLocalizationResult(
            Point(width * 0.5, height * 0.5),
            Point(),
            Point(),
            0.0,
        )

    # Convert interior indices back to full patch coordinates (+1).
    g_x = (xs + 1).astype(np.float32)
    g_y = (ys + 1).astype(np.float32)
    m_sel = mag[ys, xs]
    ngx = gx[ys, xs] / m_sel
    ngy = gy[ys, xs] / m_sel

    upper_lid_band_y = float(height) * 0.25
    is_upper_crease = (g_y < upper_lid_band_y) & (np.abs(ngy) > 2.0 * np.abs(ngx))
    g_w = np.where(is_upper_crease, np.float32(0.55), np.float32(1.0))

    # 3. Vectorized Timm-Barth objective over valid interior search region.
    x_start = max(2, width // 6)
    x_end = min(width - 3, width - width // 6)
    y_start = max(3, height // 5)
    y_end = min(height - 4, height - height // 5)
    max_limbus_r = max(6.5, float(min(width, height)) * 0.48)

    cy_grid, cx_grid = np.mgrid[y_start : y_end + 1, x_start : x_end + 1]
    c_x = cx_grid.reshape(-1, 1).astype(np.float32)  # (C, 1)
    c_y = cy_grid.reshape(-1, 1).astype(np.float32)  # (C, 1)

    dx = g_x[None, :] - c_x  # (C, G)
    dy = g_y[None, :] - c_y  # (C, G)
    dist = np.hypot(dx, dy)
    valid = (dist >= 1.5) & (dist <= max_limbus_r)
    safe_dist = np.where(valid, dist, np.float32(1.0))
    dot = (dx * ngx[None, :] + dy * ngy[None, :]) / safe_dist
    contrib = np.where(valid & (dot > 0.0), g_w[None, :] * dot * dot, np.float32(0.0))
    accum = np.sum(contrib, axis=1) / float(g_x.size)

    dark_weight = np.maximum(0.05, 1.0 - smooth[cy_grid.reshape(-1), cx_grid.reshape(-1)])
    flat_scores = dark_weight * accum

    scores = np.zeros((height, width), dtype=np.float32)
    scores[y_start : y_end + 1, x_start : x_end + 1] = flat_scores.reshape(cy_grid.shape)

    best_flat_idx = int(np.argmax(flat_scores))
    best_score = float(flat_scores[best_flat_idx])
    best_x = int(cx_grid.reshape(-1)[best_flat_idx])
    best_y = int(cy_grid.reshape(-1)[best_flat_idx])
    mean_score = float(np.mean(flat_scores)) if flat_scores.size > 0 else 0.0

    # 4. Sub-pixel quadratic parabolic peak interpolation.
    sub_x = float(best_x)
    sub_y = float(best_y)
    if x_start < best_x < x_end:
        s_l = float(scores[best_y, best_x - 1])
        s_c = float(scores[best_y, best_x])
        s_r = float(scores[best_y, best_x + 1])
        denom = s_l - 2.0 * s_c + s_r
        if abs(denom) > 1e-7:
            sub_x += max(-0.5, min(0.5, 0.5 * (s_l - s_r) / denom))
    if y_start < best_y < y_end:
        s_u = float(scores[best_y - 1, best_x])
        s_c = float(scores[best_y, best_x])
        s_d = float(scores[best_y + 1, best_x])
        denom = s_u - 2.0 * s_c + s_d
        if abs(denom) > 1e-7:
            sub_y += max(-0.5, min(0.5, 0.5 * (s_u - s_d) / denom))

    ratio = (best_score / mean_score) if mean_score > 1e-6 else 1.0
    confidence = max(0.0, min(1.0, (ratio - 1.05) / 1.5))

    # 5. HiFiGaze corneal specular reflection centroid strictly inside dark iris disc.
    iris_search_r = max(2.8, float(min(width, height)) * 0.20)
    r_int = int(math.ceil(iris_search_r))
    gx0 = max(1, best_x - r_int)
    gx1 = min(width - 2, best_x + r_int)
    gy0 = max(1, best_y - r_int)
    gy1 = min(height - 2, best_y + r_int)

    corneal_offset = Point(0.0, 0.0)
    if gx1 >= gx0 and gy1 >= gy0:
        yy, xx = np.mgrid[gy0 : gy1 + 1, gx0 : gx1 + 1]
        in_disc = np.hypot(xx.astype(np.float64) - sub_x, yy.astype(np.float64) - sub_y) <= iris_search_r
        vals = patch[gy0 : gy1 + 1, gx0 : gx1 + 1][in_disc]
        if vals.size > 4:
            max_luma = float(np.max(vals))
            mean_luma = float(np.mean(vals))
            if max_luma > mean_luma + 0.14:
                glint_thresh = mean_luma + 0.70 * (max_luma - mean_luma)
                sel_mask = in_disc & (patch[gy0 : gy1 + 1, gx0 : gx1 + 1] >= glint_thresh)
                if np.any(sel_mask):
                    w = (patch[gy0 : gy1 + 1, gx0 : gx1 + 1][sel_mask] - glint_thresh + 0.01).astype(np.float64)
                    wsum = float(np.sum(w))
                    if wsum > 0.0:
                        glint_x = float(np.sum(w * xx[sel_mask])) / wsum
                        glint_y = float(np.sum(w * yy[sel_mask])) / wsum
                        corneal_offset = Point(
                            (glint_x - sub_x) / float(width),
                            (glint_y - sub_y) / float(height),
                        )

    norm_offset = Point(
        ((sub_x + 0.5) / float(width)) - 0.5,
        ((sub_y + 0.5) / float(height)) - 0.5,
    )
    return IrisLocalizationResult(
        iris_center=Point(sub_x, sub_y),
        normalized_offset=norm_offset,
        corneal_offset=corneal_offset,
        confidence=confidence,
    )


def extract_rotated_grayscale_patch(
    gray_u8: np.ndarray,
    center: Point,
    width_px: float,
    height_px: float,
    u_axis: Point,
    v_axis: Point,
    target_width: int = 60,
    target_height: int = 36,
    mirror_horizontally: bool = False,
    apply_histogram_equalization: bool = False,
) -> Optional[np.ndarray]:
    """Extracts a roll-aligned grayscale patch along rigid eye axes (u_axis, v_axis)."""
    if gray_u8 is None or gray_u8.ndim != 2:
        return None
    img_h, img_w = gray_u8.shape
    if (
        img_w <= 16
        or img_h <= 16
        or not center.is_finite
        or not u_axis.is_finite
        or not v_axis.is_finite
        or not math.isfinite(width_px)
        or not math.isfinite(height_px)
        or width_px < 6.0
        or height_px < 4.0
        or target_width <= 0
        or target_height <= 0
    ):
        return None

    # Build affine map from target pixel coords -> source pixel coords via cv2.remap (fast & exact).
    tx = (np.arange(target_width, dtype=np.float32) + 0.5) / float(target_width) - 0.5
    if mirror_horizontally:
        tx = -tx
    ty = (np.arange(target_height, dtype=np.float32) + 0.5) / float(target_height) - 0.5
    nx = tx[None, :] * float(width_px)
    ny = ty[:, None] * float(height_px)

    map_x = (float(center.x) + nx * float(u_axis.x) + ny * float(v_axis.x)).astype(np.float32)
    map_y = (float(center.y) + nx * float(u_axis.y) + ny * float(v_axis.y)).astype(np.float32)

    sampled = cv2.remap(
        gray_u8,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    out = sampled.astype(np.float32) * (1.0 / 255.0)
    if apply_histogram_equalization:
        return equalize_histogram(out)
    return out


def equalize_histogram(patch: np.ndarray) -> np.ndarray:
    """Exact 256-bin histogram equalization (`cv2.equalizeHist` equivalent) on float32 [0, 1] array."""
    arr = np.asarray(patch, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    clean = np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), np.float32(0.0))
    u8 = np.rint(clean * 255.0).astype(np.uint8)
    eq_u8 = cv2.equalizeHist(u8)
    return eq_u8.astype(np.float32) * (1.0 / 255.0)


def compute_ear(contour_points: Sequence[Point]) -> float:
    if len(contour_points) < 4:
        return 0.28
    xs = [p.x for p in contour_points]
    ys = [p.y for p in contour_points]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    if w <= 1e-5:
        return 0.28
    return h / w
