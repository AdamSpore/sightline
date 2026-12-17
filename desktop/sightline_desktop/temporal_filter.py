"""Two-frame saccade-confirmed, normalized 1-Euro temporal gaze filter + eye-motion classifier.
Exact 1:1 port of macOS `TemporalGazeFilter.swift`.
"""

from __future__ import annotations

import math
import threading
from typing import Optional

from .models import EyeMotionState, Point


class TemporalGazeFilter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._min_cutoff_hz: float = 0.55
        self._beta_normalized: float = 0.55
        self._d_cutoff_hz: float = 1.0
        self._saccade_min_displacement_pt: float = 145.0
        self._saccade_max_displacement_pt: float = 230.0

        self._prev_timestamp: Optional[float] = None
        self._filtered_x: float = 0.0
        self._filtered_y: float = 0.0
        self._deriv_x: float = 0.0
        self._deriv_y: float = 0.0
        self._pending_saccade: Optional[tuple[float, float]] = None
        self._post_blink_freeze_frames: int = 0
        self._recent_fixations: list[tuple[float, Point]] = []
        self._fix_count: int = 0
        self._fix_mean_x: float = 0.0
        self._fix_mean_y: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self._prev_timestamp = None
            self._filtered_x = 0.0
            self._filtered_y = 0.0
            self._deriv_x = 0.0
            self._deriv_y = 0.0
            self._pending_saccade = None
            self._post_blink_freeze_frames = 0
            self._recent_fixations.clear()
            self._fix_count = 0
            self._fix_mean_x = 0.0
            self._fix_mean_y = 0.0

    def update(
        self,
        raw_point: Point,
        timestamp: float,
        is_blinking: bool,
        uncertainty_sigma_pt: float = 65.0,
        display_diagonal_pt: float = 2050.0,
    ) -> tuple[Point, EyeMotionState]:
        with self._lock:
            if not raw_point.is_finite or not math.isfinite(timestamp):
                return (
                    Point(self._filtered_x, self._filtered_y),
                    EyeMotionState.BLINK if is_blinking else EyeMotionState.FIXATION,
                )

            if self._prev_timestamp is None:
                if is_blinking:
                    return raw_point, EyeMotionState.BLINK
                self._prev_timestamp = timestamp
                self._filtered_x = raw_point.x
                self._filtered_y = raw_point.y
                return raw_point, EyeMotionState.FIXATION

            if timestamp < self._prev_timestamp:
                self._recent_fixations.clear()
            dt = max(1.0 / 240.0, min(0.25, timestamp - self._prev_timestamp))
            self._prev_timestamp = timestamp

            if is_blinking:
                self._pending_saccade = None
                self._post_blink_freeze_frames = 2
                return Point(self._filtered_x, self._filtered_y), EyeMotionState.BLINK
            if self._post_blink_freeze_frames > 0:
                self._post_blink_freeze_frames -= 1
                self._pending_saccade = None
                return Point(self._filtered_x, self._filtered_y), EyeMotionState.FIXATION

            rx = raw_point.x
            ry = raw_point.y
            dx = rx - self._filtered_x
            dy = ry - self._filtered_y
            dist = math.hypot(dx, dy)

            safe_sigma = uncertainty_sigma_pt if math.isfinite(uncertainty_sigma_pt) else 65.0
            safe_diag = max(400.0, display_diagonal_pt) if math.isfinite(display_diagonal_pt) else 2050.0
            sacc_thresh = max(
                self._saccade_min_displacement_pt,
                min(self._saccade_max_displacement_pt, safe_sigma * 2.15),
            )

            # 1. Two-frame saccade confirmation
            if dist > sacc_thresh:
                if self._pending_saccade is not None:
                    px, py = self._pending_saccade
                    agree_dist = math.hypot(rx - px, ry - py)
                    agree_radius = max(145.0, dist * 0.72)
                    if agree_dist < agree_radius:
                        self._filtered_x = 0.5 * (px + rx)
                        self._filtered_y = 0.5 * (py + ry)
                        self._deriv_x = 0.0
                        self._deriv_y = 0.0
                        self._pending_saccade = None
                        self._recent_fixations.clear()
                        self._fix_count = 1
                        self._fix_mean_x = self._filtered_x
                        self._fix_mean_y = self._filtered_y
                        return Point(self._filtered_x, self._filtered_y), EyeMotionState.SACCADE
                self._pending_saccade = (rx, ry)
                return Point(self._filtered_x, self._filtered_y), EyeMotionState.FIXATION
            else:
                self._pending_saccade = None

            # 2. Soft Winsorization on sub-saccade single-frame outliers
            max_innovation = max(85.0, sacc_thresh * 0.62)
            if dist > max_innovation:
                s = max_innovation / dist
                eff_dx = dx * s
                eff_dy = dy * s
            else:
                eff_dx = dx
                eff_dy = dy
            eff_rx = self._filtered_x + eff_dx
            eff_ry = self._filtered_y + eff_dy

            # 3. Normalized 1-Euro adaptive low-pass filter
            alpha_d = self._smoothing_alpha(self._d_cutoff_hz, dt)
            self._deriv_x = alpha_d * (eff_dx / dt) + (1.0 - alpha_d) * self._deriv_x
            self._deriv_y = alpha_d * (eff_dy / dt) + (1.0 - alpha_d) * self._deriv_y
            speed_norm = math.hypot(self._deriv_x, self._deriv_y) / safe_diag

            cutoff = self._min_cutoff_hz + self._beta_normalized * speed_norm
            if dist < 28.0 and speed_norm < 0.08:
                cutoff *= 0.65
            alpha = self._smoothing_alpha(cutoff, dt)
            self._filtered_x = alpha * eff_rx + (1.0 - alpha) * self._filtered_x
            self._filtered_y = alpha * eff_ry + (1.0 - alpha) * self._filtered_y

            # 4. Stationary fixation centroid integration
            fix_radius = max(42.0, min(90.0, safe_sigma * 1.15))
            if self._fix_count == 0 or math.hypot(rx - self._fix_mean_x, ry - self._fix_mean_y) > fix_radius:
                self._fix_count = 1
                self._fix_mean_x = rx
                self._fix_mean_y = ry
            else:
                self._fix_count = min(12, self._fix_count + 1)
                inv_n = 1.0 / float(self._fix_count)
                self._fix_mean_x += inv_n * (rx - self._fix_mean_x)
                self._fix_mean_y += inv_n * (ry - self._fix_mean_y)

            if self._fix_count >= 4 and speed_norm < 0.10:
                blend = min(0.42, float(self._fix_count - 3) * 0.055)
                out_pt = Point(
                    (1.0 - blend) * self._filtered_x + blend * self._fix_mean_x,
                    (1.0 - blend) * self._filtered_y + blend * self._fix_mean_y,
                )
            else:
                out_pt = Point(self._filtered_x, self._filtered_y)

            self._recent_fixations.append((timestamp, out_pt))
            cutoff_time = timestamp - 1.8
            self._recent_fixations = [(t, p) for (t, p) in self._recent_fixations if t >= cutoff_time]

            state = (
                EyeMotionState.READING_SWEEP
                if self._detect_reading_sweep_locked()
                else EyeMotionState.FIXATION
            )
            return out_pt, state

    def _detect_reading_sweep_locked(self) -> bool:
        if len(self._recent_fixations) < 8:
            return False
        ys: list[float] = [self._recent_fixations[0][1].y]
        progress_steps = 0
        total_steps = 0
        prev = self._recent_fixations[0][1]
        for _, cur in self._recent_fixations[1:]:
            ys.append(cur.y)
            dx = cur.x - prev.x
            dy = abs(cur.y - prev.y)
            if abs(dx) > 4.0:
                total_steps += 1
                if dx > 0.0 and dy < 24.0:
                    progress_steps += 1
            prev = cur
        if total_steps < 4:
            return False
        mean_y = sum(ys) / len(ys)
        var_y = sum((y - mean_y) ** 2 for y in ys) / len(ys)
        std_y = math.sqrt(max(0.0, var_y))
        horizontal_span = self._recent_fixations[-1][1].x - self._recent_fixations[0][1].x
        return std_y < 32.0 and horizontal_span > 45.0 and (progress_steps / total_steps) > 0.62

    @staticmethod
    def _smoothing_alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(0.05, cutoff))
        return 1.0 / (1.0 + tau / dt)
