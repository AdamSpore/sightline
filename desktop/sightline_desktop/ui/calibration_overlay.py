"""Full-screen interactive calibration & held-out accuracy verification window for Windows & Linux.

Matches macOS `CalibrationOverlayWindow.swift` 1:1:
- Camera Warmup & Live-Face Gate (never silently skips Dot 1 on cold start)
- Precision Calibration (25-pt 5x5 serpentine fixation-gated grid + 4-dir head turn + lateral posture lean)
- Quick Calibration (13-pt 9 outer + 4 inner diamond + 4-dir head turn)
- Held-Out Accuracy Verification (5 genuinely unseen targets disjoint from both 13-pt and 25-pt grids)
"""

from __future__ import annotations

import math
import time
from enum import Enum
from typing import Callable, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..engine import SightlineEngine
from ..models import CalibrationSampleSource, Point, VerificationReport

QUICK_GRID_POINTS: tuple[Point, ...] = (
    Point(0.50, 0.50),
    Point(0.06, 0.05),
    Point(0.50, 0.05),
    Point(0.94, 0.05),
    Point(0.94, 0.50),
    Point(0.94, 0.94),
    Point(0.50, 0.94),
    Point(0.06, 0.94),
    Point(0.06, 0.50),
)

INNER_DIAMOND_POINTS: tuple[Point, ...] = (
    Point(0.50, 0.28),
    Point(0.76, 0.50),
    Point(0.50, 0.72),
    Point(0.24, 0.50),
)

PRECISION_GRID_POINTS: tuple[Point, ...] = (
    Point(0.500, 0.500),
    Point(0.050, 0.050),
    Point(0.275, 0.050),
    Point(0.500, 0.050),
    Point(0.725, 0.050),
    Point(0.950, 0.050),
    Point(0.950, 0.275),
    Point(0.725, 0.275),
    Point(0.500, 0.275),
    Point(0.275, 0.275),
    Point(0.050, 0.275),
    Point(0.050, 0.500),
    Point(0.275, 0.500),
    Point(0.725, 0.500),
    Point(0.950, 0.500),
    Point(0.950, 0.725),
    Point(0.725, 0.725),
    Point(0.500, 0.725),
    Point(0.275, 0.725),
    Point(0.050, 0.725),
    Point(0.050, 0.940),
    Point(0.275, 0.940),
    Point(0.500, 0.940),
    Point(0.725, 0.940),
    Point(0.950, 0.940),
)

VERIFY_POINTS: tuple[Point, ...] = (
    Point(0.17, 0.17),
    Point(0.83, 0.17),
    Point(0.83, 0.82),
    Point(0.17, 0.82),
    Point(0.62, 0.39),
)


class CalibrationSessionMode(str, Enum):
    QUICK = "quick"
    PRECISION = "precision"
    VERIFY = "verify"


class _Stage(str, Enum):
    INTRO = "intro"
    WARMUP = "warmup"
    DOT_GRID = "dot_grid"
    HEAD_TILT = "head_tilt"
    POSTURE_SHIFT = "posture_shift"
    VERIFY_GRID = "verify_grid"
    COMPLETE = "complete"


class CalibrationOverlayWindow(QWidget):
    def __init__(
        self,
        engine: SightlineEngine,
        mode: CalibrationSessionMode,
        on_close: Callable[[], None],
    ) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Window
        )
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._engine = engine
        self._mode = mode
        self._on_close = on_close
        self._closed = False
        self._did_start_session = False

        self._stage = _Stage.INTRO
        self._points: list[Point] = []
        self._dot_idx: int = 0
        self._dot_started_at: float = 0.0
        self._dot_samples_captured: int = 0
        self._target_norm: Point = Point(0.5, 0.5)
        self._progress: float = 0.0
        self._fixation_locked: bool = False
        self._instruction: str = ""

        # Head-pose decoupling state
        self._pose_started_at: float = 0.0
        self._base_yaw: float = 0.0
        self._base_pitch: float = 0.0
        self._base_fx: float = 0.5
        self._head_left_done = False
        self._head_right_done = False
        self._head_up_done = False
        self._head_down_done = False
        self._lean_left_done = False
        self._lean_right_done = False
        self._last_pose_sample_yaw = 0.0
        self._last_pose_sample_pitch = 0.0
        self._last_pose_sample_fx = 0.5
        self._pose_captured_count = 0

        self._captured_total: int = 0
        self._verification_report: Optional[VerificationReport] = None

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

        self._build_cards()
        self._position_on_active_display()

    def _position_on_active_display(self) -> None:
        disp = self._engine.active_display
        f = disp.frame_top_left
        self.setGeometry(int(round(f.x)), int(round(f.y)), max(640, int(round(f.width))), max(400, int(round(f.height))))

    def _build_cards(self) -> None:
        root = QVBoxLayout(self)
        root.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._card = QWidget(self)
        self._card.setFixedWidth(480)
        self._card.setStyleSheet(
            "QWidget { background-color: rgba(18, 22, 32, 242); border: 1px solid rgba(255,255,255,30); border-radius: 16px; color: #f1f5f9; }"
            "QLabel { border: none; background: transparent; }"
            "QPushButton { padding: 8px 16px; border-radius: 8px; font-weight: 600; border: 1px solid rgba(255,255,255,35); background: rgba(255,255,255,14); color: #f8fafc; }"
            "QPushButton:hover { background: rgba(255,255,255,26); }"
            "QPushButton#primary { background: #06b6d4; border-color: #22d3ee; color: #04131c; }"
            "QPushButton#primary:hover { background: #22d3ee; }"
            "QPushButton#modeActive { background: rgba(6, 182, 212, 55); border-color: #22d3ee; color: #67e8f9; }"
        )
        cl = QVBoxLayout(self._card)
        cl.setContentsMargins(24, 22, 24, 22)
        cl.setSpacing(12)

        self._title_lbl = QLabel()
        self._title_lbl.setStyleSheet("font-size: 20px; font-weight: 700;")
        self._body_lbl = QLabel()
        self._body_lbl.setWordWrap(True)
        self._body_lbl.setStyleSheet("font-size: 13px; color: #cbd5e1;")

        self._mode_row = QHBoxLayout()
        self._btn_prec = QPushButton("Precision (25 pts · ~30s)")
        self._btn_quick = QPushButton("Quick (13 pts · ~15s)")
        self._btn_prec.clicked.connect(lambda: self._set_mode(CalibrationSessionMode.PRECISION))
        self._btn_quick.clicked.connect(lambda: self._set_mode(CalibrationSessionMode.QUICK))
        self._mode_row.addWidget(self._btn_prec)
        self._mode_row.addWidget(self._btn_quick)

        self._btn_row = QHBoxLayout()
        self._cancel_btn = QPushButton("Cancel (Esc)")
        self._cancel_btn.clicked.connect(self._cancel_and_close)
        self._start_btn = QPushButton("Start")
        self._start_btn.setObjectName("primary")
        self._start_btn.clicked.connect(self._on_primary_clicked)
        self._btn_row.addWidget(self._cancel_btn)
        self._btn_row.addStretch()
        self._btn_row.addWidget(self._start_btn)

        cl.addWidget(self._title_lbl)
        cl.addWidget(self._body_lbl)
        cl.addLayout(self._mode_row)
        cl.addLayout(self._btn_row)
        root.addWidget(self._card)
        self._refresh_intro_ui()

    def _set_mode(self, mode: CalibrationSessionMode) -> None:
        self._mode = mode
        self._engine.update_pref("prefer_precision_calibration", mode == CalibrationSessionMode.PRECISION)
        self._refresh_intro_ui()

    def _refresh_intro_ui(self) -> None:
        is_verify = self._mode == CalibrationSessionMode.VERIFY
        self._btn_prec.setVisible(not is_verify)
        self._btn_quick.setVisible(not is_verify)
        if is_verify:
            self._title_lbl.setText("Held-Out Accuracy Verification")
            self._body_lbl.setText(
                "Look directly at each of 5 unseen test dots (never used during calibration). "
                "Sightline measures honest raw webcam accuracy in degrees, centimeters, and pixels. Press Esc any time to cancel."
            )
            self._start_btn.setText("Start 5-Point Verification")
        else:
            self._btn_prec.setObjectName("modeActive" if self._mode == CalibrationSessionMode.PRECISION else "")
            self._btn_quick.setObjectName("modeActive" if self._mode == CalibrationSessionMode.QUICK else "")
            self._btn_prec.style().unpolish(self._btn_prec)
            self._btn_prec.style().polish(self._btn_prec)
            self._btn_quick.style().unpolish(self._btn_quick)
            self._btn_quick.style().polish(self._btn_quick)
            if self._mode == CalibrationSessionMode.PRECISION:
                self._title_lbl.setText("Precision Calibration (25 Points)")
                self._body_lbl.setText(
                    "Follow the glowing dot across a 5×5 grid, then gently turn your head (left/right/up/down) "
                    "and lean slightly side-to-side while keeping your eyes locked on the center pinpoint."
                )
                self._start_btn.setText("Start Precision Calibration")
            else:
                self._title_lbl.setText("Quick Calibration (13 Points)")
                self._body_lbl.setText(
                    "Follow the glowing dot across 13 targets, then gently turn your head in 4 directions "
                    "while keeping your eyes locked on the center pinpoint."
                )
                self._start_btn.setText("Start Quick Calibration")

    def _on_primary_clicked(self) -> None:
        if self._stage == _Stage.COMPLETE:
            self._finish_and_close()
            return
        if not self._engine.is_tracking:
            if not self._engine.start_tracking():
                self._body_lbl.setText(self._engine.last_error or "Could not start webcam tracking.")
                return
        self._did_start_session = True
        self._card.hide()
        if self._mode == CalibrationSessionMode.VERIFY:
            self._engine.begin_verification()
            self._points = list(VERIFY_POINTS)
        else:
            self._engine.begin_explicit_calibration()
            self._points = (
                list(PRECISION_GRID_POINTS)
                if self._mode == CalibrationSessionMode.PRECISION
                else list(QUICK_GRID_POINTS) + list(INNER_DIAMOND_POINTS)
            )
        self._stage = _Stage.WARMUP
        self._target_norm = Point(0.5, 0.5)
        self._dot_started_at = time.monotonic()
        self._instruction = "Warming up webcam — look at the center dot…"
        self._timer.start()
        self.update()

    def _tick(self) -> None:
        now = time.monotonic()
        if self._stage == _Stage.WARMUP:
            elapsed = now - self._dot_started_at
            if self._engine.has_fresh_face_observation(0.35) or elapsed > 4.0:
                self._dot_idx = 0
                self._dot_samples_captured = 0
                self._dot_started_at = now
                self._target_norm = self._points[0]
                self._stage = _Stage.VERIFY_GRID if self._mode == CalibrationSessionMode.VERIFY else _Stage.DOT_GRID
                self._instruction = (
                    f"Verify dot 1 / {len(self._points)} — keep eyes steady on the pinpoint"
                    if self._mode == CalibrationSessionMode.VERIFY
                    else f"Dot 1 / {len(self._points)} — look straight at the white pinpoint"
                )
            self.update()
            return

        if self._stage in (_Stage.DOT_GRID, _Stage.VERIFY_GRID):
            elapsed = now - self._dot_started_at
            is_verify = self._stage == _Stage.VERIFY_GRID
            settle_s = 0.42 if self._dot_idx > 0 else 0.25
            min_samples = 8 if is_verify else (6 if self._mode == CalibrationSessionMode.PRECISION else 8)
            max_dot_s = 1.65 if is_verify else 1.45

            self._fixation_locked = elapsed >= settle_s and (self._engine.is_currently_fixating() or elapsed >= settle_s + 0.35)
            if self._fixation_locked:
                if is_verify:
                    self._engine.record_verification_sample(self._target_norm)
                    self._dot_samples_captured += 1
                else:
                    gid = f"dot_{self._dot_idx}"
                    if self._engine.capture_calibration_sample(self._target_norm, CalibrationSampleSource.EXPLICIT_DOT, 1.0, gid):
                        self._dot_samples_captured += 1
            self._progress = min(1.0, self._dot_samples_captured / float(min_samples))

            if self._dot_samples_captured >= min_samples or elapsed >= max_dot_s:
                self._dot_idx += 1
                if self._dot_idx < len(self._points):
                    self._target_norm = self._points[self._dot_idx]
                    self._dot_started_at = now
                    self._dot_samples_captured = 0
                    self._progress = 0.0
                    self._fixation_locked = False
                    prefix = "Verify dot" if is_verify else "Dot"
                    self._instruction = f"{prefix} {self._dot_idx + 1} / {len(self._points)} — look at the white pinpoint"
                elif is_verify:
                    self._complete_verification()
                else:
                    self._enter_head_tilt_stage(now)
            self.update()
            return

        if self._stage == _Stage.HEAD_TILT:
            elapsed = now - self._pose_started_at
            pose = self._engine.latest_live_head_pose(0.35)
            if pose is not None:
                dy = pose.yaw - self._base_yaw
                dp = pose.pitch - self._base_pitch
                if dy < -0.10:
                    self._head_left_done = True
                if dy > 0.10:
                    self._head_right_done = True
                if dp > 0.07:
                    self._head_up_done = True
                if dp < -0.07:
                    self._head_down_done = True
                novelty = math.hypot(pose.yaw - self._last_pose_sample_yaw, pose.pitch - self._last_pose_sample_pitch)
                if novelty >= 0.025 or self._pose_captured_count < 4:
                    if self._engine.capture_calibration_sample(Point(0.5, 0.5), CalibrationSampleSource.EXPLICIT_DOT, 1.0, "head_tilt"):
                        self._last_pose_sample_yaw = pose.yaw
                        self._last_pose_sample_pitch = pose.pitch
                        self._pose_captured_count += 1
            done_dirs = sum([self._head_left_done, self._head_right_done, self._head_up_done, self._head_down_done])
            self._progress = max(done_dirs / 4.0, min(1.0, elapsed / 6.5))
            if (done_dirs == 4 and elapsed >= 2.2) or elapsed >= 7.0:
                if self._mode == CalibrationSessionMode.PRECISION:
                    self._enter_posture_shift_stage(now)
                else:
                    self._complete_calibration()
            self.update()
            return

        if self._stage == _Stage.POSTURE_SHIFT:
            elapsed = now - self._pose_started_at
            pose = self._engine.latest_live_head_pose(0.35)
            if pose is not None:
                dfx = pose.face_center_x - self._base_fx
                if dfx < -0.032:
                    self._lean_left_done = True
                if dfx > 0.032:
                    self._lean_right_done = True
                if abs(pose.face_center_x - self._last_pose_sample_fx) >= 0.012 or self._pose_captured_count < 4:
                    if self._engine.capture_calibration_sample(Point(0.5, 0.5), CalibrationSampleSource.EXPLICIT_DOT, 1.0, "head_pose_shift"):
                        self._last_pose_sample_fx = pose.face_center_x
                        self._pose_captured_count += 1
            done_leans = sum([self._lean_left_done, self._lean_right_done])
            self._progress = max(done_leans / 2.0, min(1.0, elapsed / 4.5))
            if (done_leans == 2 and elapsed >= 1.8) or elapsed >= 5.0:
                self._complete_calibration()
            self.update()

    def _enter_head_tilt_stage(self, now: float) -> None:
        self._stage = _Stage.HEAD_TILT
        self._target_norm = Point(0.5, 0.5)
        self._pose_started_at = now
        self._pose_captured_count = 0
        self._progress = 0.0
        pose = self._engine.latest_live_head_pose(0.5)
        self._base_yaw = pose.yaw if pose else 0.0
        self._base_pitch = pose.pitch if pose else 0.0
        self._last_pose_sample_yaw = self._base_yaw
        self._last_pose_sample_pitch = self._base_pitch
        self._instruction = "Keep eyes locked on the center pinpoint — gently turn head Left, Right, Up & Down"

    def _enter_posture_shift_stage(self, now: float) -> None:
        self._stage = _Stage.POSTURE_SHIFT
        self._target_norm = Point(0.5, 0.5)
        self._pose_started_at = now
        self._pose_captured_count = 0
        self._progress = 0.0
        pose = self._engine.latest_live_head_pose(0.5)
        self._base_fx = pose.face_center_x if pose else 0.5
        self._last_pose_sample_fx = self._base_fx
        self._instruction = "Keep eyes locked on the center pinpoint — lean gently Left & Right"

    def _complete_calibration(self) -> None:
        self._timer.stop()
        self._captured_total = self._engine.finish_explicit_calibration(keep_implicit=False)
        self._did_start_session = False
        self._stage = _Stage.COMPLETE
        loo = self._engine.telemetry.loo_error_degrees
        self._btn_prec.hide()
        self._btn_quick.hide()
        self._cancel_btn.hide()
        if self._captured_total > 0:
            self._title_lbl.setText("Calibration Complete")
            loo_txt = f"Estimated LOO accuracy: ~{loo:.2f}°" if loo is not None else "Personal model fitted."
            self._body_lbl.setText(
                f"Captured {self._captured_total} fixation-gated samples.\n{loo_txt}\n\n"
                "Tip: Look directly at your cursor and press Alt+R anytime for an instant 1-point drift recenter."
            )
        else:
            self._title_lbl.setText("Calibration Incomplete")
            self._body_lbl.setText("Not enough clean face observations were captured. Check lighting and camera alignment, then try again.")
        self._start_btn.setText("Done")
        self._card.show()
        self.update()

    def _complete_verification(self) -> None:
        self._timer.stop()
        self._verification_report = self._engine.finish_verification()
        self._did_start_session = False
        self._stage = _Stage.COMPLETE
        self._btn_prec.hide()
        self._btn_quick.hide()
        self._cancel_btn.hide()
        if self._verification_report is not None:
            rep = self._verification_report
            self._title_lbl.setText("Accuracy Verification Result")
            self._body_lbl.setText(
                f"Mean Raw Error: {rep.mean_error_degrees:.2f}° ({rep.mean_error_cm:.1f} cm · {rep.mean_error_points:.0f} pt)\n"
                f"Precision SD: ±{rep.precision_sd_degrees:.2f}° across {rep.sample_count} unseen samples."
            )
        else:
            self._title_lbl.setText("Verification Incomplete")
            self._body_lbl.setText("No valid face observations were recorded during verification.")
        self._start_btn.setText("Done")
        self._card.show()
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._cancel_and_close()
            return
        super().keyPressEvent(event)

    def _cancel_and_close(self) -> None:
        self._timer.stop()
        if self._did_start_session:
            self._engine.cancel_calibration_or_verification()
            self._did_start_session = False
        self._finish_and_close()

    def _finish_and_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self.hide()
        self.close()
        self._on_close()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QBrush(QColor(4, 7, 14, 218)))

        if self._stage in (_Stage.INTRO, _Stage.COMPLETE):
            p.end()
            return

        px = self._target_norm.x * self.width()
        py = self._target_norm.y * self.height()
        center = QPointF(px, py)
        is_pose = self._stage in (_Stage.HEAD_TILT, _Stage.POSTURE_SHIFT)
        accent = QColor(68, 232, 184) if (is_pose or self._fixation_locked) else QColor(36, 210, 245)

        # Compact on-dot 4-quadrant head-turn / 2-side lean progress halo
        if self._stage == _Stage.HEAD_TILT:
            halo_r = QRectF(px - 28, py - 28, 56, 56)
            for done, start_deg in (
                (self._head_right_done, -35),
                (self._head_up_done, 55),
                (self._head_left_done, 145),
                (self._head_down_done, 235),
            ):
                col = QColor(68, 232, 184) if done else QColor(255, 255, 255, 65)
                p.setPen(QPen(col, 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawArc(halo_r, start_deg * 16, 70 * 16)
        elif self._stage == _Stage.POSTURE_SHIFT:
            halo_r = QRectF(px - 28, py - 28, 56, 56)
            for done, start_deg in ((self._lean_right_done, -55), (self._lean_left_done, 125)):
                col = QColor(68, 232, 184) if done else QColor(255, 255, 255, 65)
                p.setPen(QPen(col, 3.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawArc(halo_r, start_deg * 16, 110 * 16)

        # Outer glowing progress ring
        ring_r = QRectF(px - 18, py - 18, 36, 36)
        p.setBrush(QBrush(QColor(accent.red(), accent.green(), accent.blue(), 42)))
        p.setPen(QPen(QColor(255, 255, 255, 45), 2.5))
        p.drawEllipse(ring_r)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(accent, 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(ring_r, 90 * 16, -int(min(1.0, self._progress) * 360 * 16))

        # Crisp center white fixation pinpoint
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(255, 255, 255)))
        p.drawEllipse(center, 3.8, 3.8)
        p.setBrush(QBrush(QColor(8, 12, 20)))
        p.drawEllipse(center, 1.3, 1.3)

        # Subtle instruction banner (away from dot when dot is near top)
        banner_y = self.height() - 78.0 if self._target_norm.y < 0.25 else 34.0
        font = QFont("Segoe UI", 12)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QPen(QColor(235, 242, 252)))
        p.drawText(QRectF(40, banner_y, self.width() - 80, 28), Qt.AlignmentFlag.AlignCenter, self._instruction)

        sub_font = QFont("Segoe UI", 9)
        p.setFont(sub_font)
        p.setPen(QPen(QColor(148, 163, 184)))
        p.drawText(QRectF(40, banner_y + 26, self.width() - 80, 20), Qt.AlignmentFlag.AlignCenter, "Press Esc to cancel")
        p.end()
