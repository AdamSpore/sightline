"""Lightweight Windows screen-content analyzer (320x200 @ ~10 Hz via mss).

Extracts:
1. Bottom-up visual saliency peaks (local luminance contrast + edge density).
2. Motion transients (frame-to-frame difference: popups, animations, scrolling).
3. Screen luminance centroid (coupled into the HiFiGaze-inspired corneal reflection feature).

Supports reticle exclusion masks so Skydive Mode (`WDA_NONE`) never creates a self-chasing loop.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from .models import DisplayMetrics, Point, Rect, ScreenTarget, ScreenTargetKind


class ScreenSaliencyAnalyzer:
    GRID_W = 80
    GRID_H = 50

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._display_metrics = DisplayMetrics()
        self._prev_luma: Optional[np.ndarray] = None
        self._cached_targets: list[ScreenTarget] = []
        self._cached_brightness_centroid: Point = Point(0.5, 0.5)
        self._exclusion_norm_rects: list[Rect] = []
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def latest_saliency_targets(self) -> list[ScreenTarget]:
        with self._lock:
            return list(self._cached_targets)

    def latest_brightness_centroid(self) -> Point:
        with self._lock:
            return self._cached_brightness_centroid

    def update_display_metrics(self, display: DisplayMetrics) -> None:
        with self._lock:
            if self._display_metrics.display_id != display.display_id:
                self._prev_luma = None
                self._cached_targets.clear()
            self._display_metrics = display

    def set_exclusion_norm_rects(self, rects: list[Rect]) -> None:
        """Sets normalized [0, 1] regions (e.g., Skydive reticle) to ignore in saliency/motion."""
        with self._lock:
            self._exclusion_norm_rects = list(rects)

    def start(self, display: DisplayMetrics) -> None:
        with self._lock:
            self._display_metrics = display
            if self._running:
                return
            self._prev_luma = None
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, name="sightline-saliency", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            thread = self._thread
            self._thread = None
            self._prev_luma = None
            self._cached_targets.clear()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    def _capture_loop(self) -> None:
        try:
            import mss
        except Exception:
            with self._lock:
                self._running = False
            return

        with mss.mss() as sct:
            consecutive_errors = 0
            while True:
                t0 = time.monotonic()
                with self._lock:
                    if not self._running:
                        break
                    disp = self._display_metrics
                try:
                    pf = disp.physical_frame
                    mon = {
                        "left": int(round(pf.x)),
                        "top": int(round(pf.y)),
                        "width": max(16, int(round(pf.width))),
                        "height": max(16, int(round(pf.height))),
                    }
                    shot = sct.grab(mon)
                    raw_bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape((shot.height, shot.width, 4))
                    small = cv2.resize(raw_bgra, (320, 200), interpolation=cv2.INTER_AREA)
                    self.analyze_bgra(small)
                    consecutive_errors = 0
                except Exception:
                    consecutive_errors += 1
                    if consecutive_errors >= 5:
                        # Cleanly stand down (e.g. strict Wayland without XShm screen capture).
                        with self._lock:
                            self._running = False
                        break
                elapsed = time.monotonic() - t0
                sleep_s = max(0.02, 0.10 - elapsed)  # ~10 Hz (< 0.5% CPU)
                time.sleep(sleep_s)

    def analyze_bgra(self, bgra: np.ndarray) -> None:
        """Pure analysis kernel matching macOS `ScreenSaliencyAnalyzer.analyze` (directly testable)."""
        if bgra is None or bgra.ndim != 3 or bgra.shape[2] < 3:
            return
        h, w = bgra.shape[:2]
        if w < self.GRID_W or h < self.GRID_H:
            return

        # Downsample cleanly onto the 80x50 luma grid.
        sx = np.minimum(w - 1, ((np.arange(self.GRID_W, dtype=np.float32) + 0.5) * (w / float(self.GRID_W))).astype(np.int32))
        sy = np.minimum(h - 1, ((np.arange(self.GRID_H, dtype=np.float32) + 0.5) * (h / float(self.GRID_H))).astype(np.int32))
        sampled = bgra[np.ix_(sy, sx, [0, 1, 2])].astype(np.float32)  # (50, 80, 3) BGR
        luma = (0.114 * sampled[:, :, 0] + 0.587 * sampled[:, :, 1] + 0.299 * sampled[:, :, 2]) / 255.0

        with self._lock:
            prev = self._prev_luma
            metrics = self._display_metrics
            excl_rects = list(self._exclusion_norm_rects)

        # Build optional exclusion mask (active during Skydive Mode so our own reticle never self-chases).
        valid_mask = np.ones((self.GRID_H, self.GRID_W), dtype=bool)
        if excl_rects:
            for r in excl_rects:
                c0 = max(0, int(r.min_x * self.GRID_W))
                c1 = min(self.GRID_W, int(np.ceil(r.max_x * self.GRID_W)))
                r0 = max(0, int(r.min_y * self.GRID_H))
                r1 = min(self.GRID_H, int(np.ceil(r.max_y * self.GRID_H)))
                if c1 > c0 and r1 > r0:
                    valid_mask[r0:r1, c0:c1] = False

        # Brightness centroid weighted by y^2
        bw = (luma * luma).astype(np.float64) * valid_mask
        bright_sum = float(np.sum(bw))
        if bright_sum > 1e-4:
            gx_coords = (np.arange(self.GRID_W, dtype=np.float64) + 0.5) / float(self.GRID_W)
            gy_coords = (np.arange(self.GRID_H, dtype=np.float64) + 0.5) / float(self.GRID_H)
            cx = float(np.sum(bw * gx_coords[None, :])) / bright_sum
            cy = float(np.sum(bw * gy_coords[:, None])) / bright_sum
            centroid = Point(cx, cy)
        else:
            centroid = Point(0.5, 0.5)

        saliency = np.zeros((self.GRID_H, self.GRID_W), dtype=np.float32)
        motion = np.zeros((self.GRID_H, self.GRID_W), dtype=np.float32)

        gx_diff = np.abs(luma[1:-1, 2:] - luma[1:-1, :-2])
        gy_diff = np.abs(luma[2:, 1:-1] - luma[:-2, 1:-1])
        local_mean = 0.25 * (luma[1:-1, :-2] + luma[1:-1, 2:] + luma[:-2, 1:-1] + luma[2:, 1:-1])
        contrast = np.abs(luma[1:-1, 1:-1] - local_mean)
        saliency[1:-1, 1:-1] = (0.65 * np.hypot(gx_diff, gy_diff) + 0.35 * contrast) * valid_mask[1:-1, 1:-1]

        if prev is not None and prev.shape == luma.shape:
            motion[1:-1, 1:-1] = np.abs(luma[1:-1, 1:-1] - prev[1:-1, 1:-1]) * valid_mask[1:-1, 1:-1]

        # Preserve excluded pixels from previous luma so reticle movement doesn't trigger phantom diff next frame.
        stored_luma = luma.copy()
        if prev is not None and prev.shape == luma.shape and not np.all(valid_mask):
            stored_luma[~valid_mask] = prev[~valid_mask]

        cell_w, cell_h = 10, 10
        cols = self.GRID_W // cell_w
        rows = self.GRID_H // cell_h
        disp_w = metrics.frame_top_left.width
        disp_h = metrics.frame_top_left.height

        sal_cells = saliency.reshape(rows, cell_h, cols, cell_w).mean(axis=(1, 3))
        mot_cells = motion.reshape(rows, cell_h, cols, cell_w).mean(axis=(1, 3))

        peaks: list[tuple[float, bool, int, int, Rect]] = []
        for r in range(rows):
            for c in range(cols):
                avg_sal = float(sal_cells[r, c])
                avg_mot = float(mot_cells[r, c])
                rect = Rect(
                    x=(c / float(cols)) * disp_w,
                    y=(r / float(rows)) * disp_h,
                    width=disp_w / float(cols),
                    height=disp_h / float(rows),
                )
                if avg_mot > 0.06:
                    peaks.append((avg_mot * 3.0, True, r, c, rect))
                elif avg_sal > 0.08:
                    peaks.append((avg_sal, False, r, c, rect))

        peaks.sort(key=lambda item: item[0], reverse=True)
        targets: list[ScreenTarget] = []
        for score, is_motion, r, c, rect in peaks[:10]:
            if is_motion:
                targets.append(
                    ScreenTarget(
                        id=f"sck-motion-r{r}-c{c}",
                        kind=ScreenTargetKind.MOTION_TRANSIENT,
                        frame=rect,
                        app_name="Screen",
                        role="Motion",
                        title="Active Visual Motion",
                        base_prior=0.75,
                        dynamic_boost=min(1.5, score * 2.5),
                    )
                )
            else:
                targets.append(
                    ScreenTarget(
                        id=f"sck-sal-r{r}-c{c}",
                        kind=ScreenTargetKind.VISUAL_SALIENCY_PEAK,
                        frame=rect,
                        app_name="Screen",
                        role="Saliency",
                        title="Visual Content Region",
                        base_prior=min(0.90, 0.35 + score * 1.8),
                        dynamic_boost=0.0,
                    )
                )

        with self._lock:
            self._prev_luma = stored_luma
            self._cached_brightness_centroid = centroid
            self._cached_targets = targets
