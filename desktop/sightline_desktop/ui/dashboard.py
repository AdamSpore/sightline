"""Modern Qt6 Control Dashboard for Sightline Desktop (Windows & Linux), matching macOS ControlDashboardView."""

from __future__ import annotations

import math
import sys
import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import display_utils
from ..agent_gaze_context import SKYDIVE_CUSTOM_INSTRUCTIONS
from ..camera_service import list_available_cameras
from ..engine import SightlineEngine
from ..model_manager import ensure_models_downloaded
from ..models import Point, TelemetrySnapshot
from .icon import make_sightline_icon, render_sightline_pixmap

DARK_STYLESHEET = """
QMainWindow, QWidget#rootContent {
    background-color: #0b101b;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", "Ubuntu", "Cantarell", sans-serif;
    font-size: 12.5px;
}
QScrollArea {
    background: transparent;
    border: none;
}
QFrame.card {
    background-color: #131b2b;
    border: 1px solid rgba(148, 163, 184, 34);
    border-radius: 12px;
}
QFrame.skydiveActive {
    background-color: #131b2b;
    border: 1.5px solid rgba(255, 36, 153, 140);
    border-radius: 12px;
}
QFrame.statBox {
    background-color: #162033;
    border: 1px solid rgba(148, 163, 184, 24);
    border-radius: 10px;
}
QLabel.sectionTitle {
    color: #94a3b8;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.6px;
}
QLabel.muted {
    color: #94a3b8;
    font-size: 11.5px;
}
QLabel.pillCyan {
    background-color: rgba(6, 182, 212, 38);
    color: #22d3ee;
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 10.5px;
    font-weight: 700;
}
QLabel.pillMuted {
    background-color: rgba(148, 163, 184, 30);
    color: #cbd5e1;
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 10.5px;
    font-weight: 700;
}
QLabel.pillSkydive {
    background-color: rgba(255, 36, 153, 52);
    color: #ff48ad;
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 10.5px;
    font-weight: 800;
}
QPushButton {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid rgba(148, 163, 184, 52);
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover { background-color: #28354b; }
QPushButton:disabled { color: #64748b; background-color: #151d2d; }
QPushButton#primaryCyan {
    background-color: #06b6d4;
    border-color: #22d3ee;
    color: #04131c;
    font-weight: 700;
}
QPushButton#primaryCyan:hover { background-color: #22d3ee; }
QPushButton#primaryRed {
    background-color: #ef4444;
    border-color: #f87171;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#primaryRed:hover { background-color: #f87171; }
QPushButton#primaryMagenta {
    background-color: #ec1d84;
    border-color: #ff48ad;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#primaryMagenta:hover { background-color: #ff48ad; }
QPushButton#dangerBtn {
    color: #fca5a5;
    border-color: rgba(239, 68, 68, 90);
}
QCheckBox {
    spacing: 8px;
    color: #e2e8f0;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #475569;
    background: #0f172a;
}
QCheckBox::indicator:checked {
    background: #06b6d4;
    border-color: #22d3ee;
}
QComboBox {
    background-color: #0f172a;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 8px;
}
QProgressBar {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    height: 12px;
    text-align: center;
    color: #e2e8f0;
    font-size: 10px;
}
QProgressBar::chunk {
    background-color: #06b6d4;
    border-radius: 5px;
}
"""


class ScreenRadarWidget(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._snapshot = TelemetrySnapshot()
        self.setMinimumHeight(148)
        self.setMaximumHeight(176)

    def set_snapshot(self, snap: TelemetrySnapshot) -> None:
        self._snapshot = snap
        self.update()

    def paintEvent(self, _event) -> None:
        snap = self._snapshot
        fused = snap.fused
        disp_w = max(1.0, snap.active_display.frame_top_left.width)
        disp_h = max(1.0, snap.active_display.frame_top_left.height)

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        p.setBrush(QBrush(QColor(6, 9, 16)))
        p.setPen(QPen(QColor(148, 163, 184, 52), 1.0))
        p.drawRoundedRect(rect, 8.0, 8.0)

        # Fit aspect-correct inner viewport
        aspect = disp_w / disp_h
        avail_w = self.width() - 4.0
        avail_h = self.height() - 4.0
        if avail_w / max(1.0, avail_h) > aspect:
            vp_h = avail_h
            vp_w = vp_h * aspect
        else:
            vp_w = avail_w
            vp_h = vp_w / aspect
        ox = (self.width() - vp_w) * 0.5
        oy = (self.height() - vp_h) * 0.5
        vp = QRectF(ox, oy, vp_w, vp_h)
        p.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        p.drawRect(vp)

        # Subtle 3x3 calibration grid lines
        p.setPen(QPen(QColor(255, 255, 255, 20), 1.0))
        for i in (1, 2):
            gx = ox + vp_w * (i / 3.0)
            gy = oy + vp_h * (i / 3.0)
            p.drawLine(QPointF(gx, oy), QPointF(gx, oy + vp_h))
            p.drawLine(QPointF(ox, gy), QPointF(ox + vp_w, gy))

        sx = vp_w / disp_w
        sy = vp_h / disp_h
        if (
            snap.is_face_detected
            and fused.filtered_raw_point.is_finite
            and fused.fused_point.is_finite
            and math.isfinite(fused.sigma_x)
            and math.isfinite(fused.sigma_y)
        ):
            rx = ox + fused.filtered_raw_point.x * sx
            ry = oy + fused.filtered_raw_point.y * sy
            fx = ox + fused.fused_point.x * sx
            fy = oy + fused.fused_point.y * sy

            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(34, 211, 238, 120), 1.2))
            p.drawEllipse(QPointF(rx, ry), fused.sigma_x * sx, fused.sigma_y * sy)

            if fused.snapped_target is not None and fused.snapped_target.frame.is_positive:
                t = fused.snapped_target.frame
                tr = QRectF(ox + t.x * sx, oy + t.y * sy, max(4.0, t.width * sx), max(4.0, t.height * sy))
                p.setBrush(QBrush(QColor(68, 232, 184, 65)))
                p.setPen(QPen(QColor(68, 232, 184), 1.5))
                p.drawRoundedRect(tr, 3.0, 3.0)

            dot_c = QColor(68, 232, 184) if fused.snapped_target is not None else QColor(34, 211, 238)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(dot_c))
            p.drawEllipse(QPointF(fx, fy), 4.5, 4.5)

        p.end()


class _ModelDownloadBridge(QObject):
    progress = Signal(str, int, int)
    finished = Signal(bool, str)


class ControlDashboardWindow(QMainWindow):
    def __init__(
        self,
        engine: SightlineEngine,
        on_start_calibration: Callable[[Optional[bool]], None],
        on_start_verification: Callable[[], None],
        on_toggle_tracking: Callable[[], None],
        minimize_to_tray: bool = True,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._on_start_calibration = on_start_calibration
        self._on_start_verification = on_start_verification
        self._on_toggle_tracking = on_toggle_tracking
        self._minimize_to_tray = minimize_to_tray
        self._is_calibration_presented = False
        self._syncing_controls = False

        self.setWindowTitle("Sightline")
        self.setWindowIcon(make_sightline_icon(active=True))
        self.resize(540, 760)
        self.setMinimumSize(490, 620)
        self.setStyleSheet(DARK_STYLESHEET)

        self._dl_bridge = _ModelDownloadBridge(self)
        self._dl_bridge.progress.connect(self._on_download_progress)
        self._dl_bridge.finished.connect(self._on_download_finished)
        self._downloading = False

        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self._clear_notice)

        self._build_ui()
        self.sync_from_engine()
        self.update_telemetry(engine.telemetry)

    def set_calibration_presented(self, presented: bool) -> None:
        self._is_calibration_presented = presented
        self.sync_from_engine()

    def show_action_notice(self, message: str) -> None:
        self._notice_lbl.setText(message)
        self._notice_lbl.show()
        self._notice_timer.start(2500)

    def _clear_notice(self) -> None:
        self._notice_lbl.hide()

    def closeEvent(self, event) -> None:
        if self._minimize_to_tray:
            event.ignore()
            self.hide()
            return
        super().closeEvent(event)

    # MARK: - UI Construction

    def _build_ui(self) -> None:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("rootContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        layout.addWidget(self._build_header())
        layout.addWidget(self._build_environment_card())
        layout.addWidget(self._build_looking_at_card())
        layout.addWidget(self._build_skydive_card())
        layout.addWidget(self._build_radar_card())
        layout.addWidget(self._build_metrics_grid())
        layout.addWidget(self._build_controls_card())
        layout.addStretch()

        scroll.setWidget(content)
        self.setCentralWidget(scroll)

    def _build_header(self) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)

        self._logo_lbl = QLabel()
        self._logo_lbl.setFixedSize(40, 40)
        self._logo_lbl.setPixmap(render_sightline_pixmap(40, active=False))

        col = QVBoxLayout()
        col.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = QLabel("Sightline")
        title.setStyleSheet("font-size: 18px; font-weight: 800; color: #f8fafc;")
        self._backend_pill = QLabel("Geometric Mode")
        self._backend_pill.setProperty("class", "pillCyan")
        top.addWidget(title)
        top.addWidget(self._backend_pill)
        top.addStretch()

        self._subtitle_lbl = QLabel("Webcam + ONNX neural ensemble + screen-content Bayesian eye tracking")
        self._subtitle_lbl.setProperty("class", "muted")
        col.addLayout(top)
        col.addWidget(self._subtitle_lbl)

        self._start_btn = QPushButton("Start")
        self._start_btn.setObjectName("primaryCyan")
        self._start_btn.setMinimumWidth(84)
        self._start_btn.clicked.connect(self._on_toggle_tracking)

        row.addWidget(self._logo_lbl)
        row.addLayout(col, 1)
        row.addWidget(self._start_btn)
        return w

    def _build_environment_card(self) -> QFrame:
        self._env_card = QFrame()
        self._env_card.setProperty("class", "card")
        lay = QVBoxLayout(self._env_card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        self._env_title = QLabel("NEURAL MODELS & SYSTEM STATUS")
        self._env_title.setProperty("class", "sectionTitle")
        hdr.addWidget(self._env_title)
        hdr.addStretch()
        self._download_btn = QPushButton("Download Models (~61 MB)")
        self._download_btn.setObjectName("primaryCyan")
        self._download_btn.clicked.connect(self._start_model_download)
        hdr.addWidget(self._download_btn)

        self._env_msg = QLabel("")
        self._env_msg.setWordWrap(True)
        self._env_msg.setProperty("class", "muted")

        self._dl_progress = QProgressBar()
        self._dl_progress.hide()

        lay.addLayout(hdr)
        lay.addWidget(self._env_msg)
        lay.addWidget(self._dl_progress)
        return self._env_card

    def _build_looking_at_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        t = QLabel("CURRENTLY LOOKING AT")
        t.setProperty("class", "sectionTitle")
        self._motion_pill = QLabel("FIXATION")
        self._motion_pill.setProperty("class", "pillMuted")
        hdr.addWidget(t)
        hdr.addStretch()
        hdr.addWidget(self._motion_pill)

        mid = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        self._target_title_lbl = QLabel("Start tracking to inspect gaze targets")
        self._target_title_lbl.setStyleSheet("font-size: 13.5px; font-weight: 600;")
        self._target_meta_lbl = QLabel("")
        self._target_meta_lbl.setProperty("class", "muted")
        col.addWidget(self._target_title_lbl)
        col.addWidget(self._target_meta_lbl)

        self._conf_lbl = QLabel("")
        self._conf_lbl.setStyleSheet("font-size: 16px; font-weight: 800; color: #44e8b8;")
        mid.addLayout(col, 1)
        mid.addWidget(self._conf_lbl)

        self._notice_lbl = QLabel("")
        self._notice_lbl.setStyleSheet("color: #22d3ee; font-weight: 600; font-size: 11.5px;")
        self._notice_lbl.hide()

        self._error_lbl = QLabel("")
        self._error_lbl.setWordWrap(True)
        self._error_lbl.setStyleSheet("color: #f87171; font-size: 11.5px;")
        self._error_lbl.hide()

        lay.addLayout(hdr)
        lay.addLayout(mid)
        lay.addWidget(self._notice_lbl)
        lay.addWidget(self._error_lbl)
        return card

    def _build_skydive_card(self) -> QFrame:
        self._skydive_card = QFrame()
        self._skydive_card.setProperty("class", "card")
        lay = QVBoxLayout(self._skydive_card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        t = QLabel("OPENAI SKYDIVE · LIVE EYE CONTEXT")
        t.setProperty("class", "sectionTitle")
        self._skydive_pill = QLabel("OFF")
        self._skydive_pill.setProperty("class", "pillMuted")
        hdr.addWidget(t)
        hdr.addStretch()
        hdr.addWidget(self._skydive_pill)

        self._chk_skydive = QCheckBox('Share "USER EYES" Reticle with Skydive / AI Screen Capture')
        self._chk_skydive.toggled.connect(lambda v: self._set_pref("skydive_mode", v))

        desc = QLabel(
            "Switches the HUD to capture-visible magenta USER EYES reticle (invisible to Zoom/OBS when OFF) "
            "and ignores synthetic clicks so AI agents never corrupt calibration."
        )
        desc.setWordWrap(True)
        desc.setProperty("class", "muted")

        self._chk_agent_strip = QCheckBox('Corner "USER EYES" Metadata Card (App & Element Label)')
        self._chk_agent_strip.toggled.connect(lambda v: self._set_pref("show_agent_telemetry_strip", v))

        self._chk_pin_hotkey = QCheckBox("Pin Eye Location Hotkey (Alt + G Locks Spot While Talking)")
        self._chk_pin_hotkey.toggled.connect(lambda v: self._set_pref("pin_gaze_hotkey", v))

        self._pinned_row = QWidget()
        pr = QHBoxLayout(self._pinned_row)
        pr.setContentsMargins(8, 4, 8, 4)
        self._pinned_row.setStyleSheet("background: rgba(245, 158, 11, 35); border-radius: 8px;")
        self._pinned_lbl = QLabel("")
        self._pinned_lbl.setStyleSheet("color: #fbbf24; font-weight: 700; font-size: 11.5px;")
        unpin_btn = QPushButton("Unpin")
        unpin_btn.clicked.connect(self._engine.clear_pinned_gaze)
        pr.addWidget(self._pinned_lbl, 1)
        pr.addWidget(unpin_btn)
        self._pinned_row.hide()

        btns = QHBoxLayout()
        self._copy_legend_btn = QPushButton("Copy One-Time Skydive Legend")
        self._copy_legend_btn.setObjectName("primaryCyan")
        self._copy_legend_btn.clicked.connect(self._copy_skydive_instructions)
        self._pin_btn = QPushButton("Pin (Alt+G)")
        self._pin_btn.clicked.connect(lambda: self._engine.toggle_pinned_gaze())
        btns.addWidget(self._copy_legend_btn)
        btns.addStretch()
        btns.addWidget(self._pin_btn)

        lay.addLayout(hdr)
        lay.addWidget(self._chk_skydive)
        lay.addWidget(desc)
        lay.addWidget(self._chk_agent_strip)
        lay.addWidget(self._chk_pin_hotkey)
        lay.addWidget(self._pinned_row)
        lay.addLayout(btns)
        return self._skydive_card

    def _build_radar_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        t = QLabel("LIVE SCREEN RADAR")
        t.setProperty("class", "sectionTitle")
        self._cal_btn = QPushButton("Calibrate (25-pt)")
        self._cal_btn.setObjectName("primaryCyan")
        self._cal_btn.clicked.connect(lambda: self._on_start_calibration(None))
        self._verify_btn = QPushButton("Verify Accuracy")
        self._verify_btn.clicked.connect(self._on_start_verification)
        hdr.addWidget(t)
        hdr.addStretch()
        hdr.addWidget(self._cal_btn)
        hdr.addWidget(self._verify_btn)

        self._radar = ScreenRadarWidget()
        lay.addLayout(hdr)
        lay.addWidget(self._radar)
        return card

    def _build_metrics_grid(self) -> QWidget:
        w = QWidget()
        grid = QGridLayout(w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)

        self._stat_labels: dict[str, QLabel] = {}
        specs = [
            ("accuracy", "Raw Accuracy", "Uncalibrated", 0, 0),
            ("sigma", "Uncertainty (1σ)", "±0.00°", 0, 1),
            ("distance", "Viewing Distance", "60 cm", 0, 2),
            ("cal_pts", "Calibration Pts", "0 + 0 click", 1, 0),
            ("targets", "Screen Targets", "0 active", 1, 1),
            ("drift_y", "Reading Drift Y", "+0 pt", 1, 2),
        ]
        for key, title, initial, r, c in specs:
            box = QFrame()
            box.setProperty("class", "statBox")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 8, 10, 8)
            bl.setSpacing(2)
            tl = QLabel(title)
            tl.setProperty("class", "muted")
            vl = QLabel(initial)
            vl.setStyleSheet("font-size: 13px; font-weight: 700; color: #f8fafc;")
            bl.addWidget(tl)
            bl.addWidget(vl)
            grid.addWidget(box, r, c)
            self._stat_labels[key] = vl
        return w

    def _build_controls_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        t = QLabel("INTELLIGENCE, DEVICES & INTERACTION")
        t.setProperty("class", "sectionTitle")
        lay.addWidget(t)

        # Camera & Display selectors
        dev_row = QHBoxLayout()
        dev_row.setSpacing(8)
        self._cam_combo = QComboBox()
        for idx, name in list_available_cameras(4):
            self._cam_combo.addItem(name, idx)
        self._cam_combo.currentIndexChanged.connect(self._on_camera_changed)

        self._disp_combo = QComboBox()
        for idx, disp in enumerate(display_utils.enumerate_displays()):
            self._disp_combo.addItem(f"{disp.name} ({int(disp.frame_top_left.width)}×{int(disp.frame_top_left.height)})", idx)
        self._disp_combo.currentIndexChanged.connect(self._on_monitor_changed)

        dev_row.addWidget(QLabel("Camera:"))
        dev_row.addWidget(self._cam_combo, 1)
        dev_row.addWidget(QLabel("Display:"))
        dev_row.addWidget(self._disp_combo, 1)
        lay.addLayout(dev_row)

        self._chk_fusion = QCheckBox("Screen-Content Bayesian Fusion (UI Accessibility + Saliency + Reading Lines)")
        self._chk_implicit = QCheckBox("Continual Pre-Click Self-Calibration (Learns silently from normal clicks)")
        self._chk_overlay = QCheckBox("Floating Accessibility Focus Ring & HUD")
        self._chk_ax_map = QCheckBox("Show All Detected UI Elements (Accessibility Map)")
        self._chk_unc = QCheckBox("Show ±1σ Webcam Uncertainty Ring")
        self._chk_warp = QCheckBox("MAGIC Pointing (Double-tap Alt to warp cursor to gaze)")
        self._chk_alt_space = QCheckBox("Hands-Free Click (Alt + Space clicks highlighted UI element)")
        self._chk_cycle = QCheckBox("Candidate Disambiguation (Alt + C cycles nearby elements)")
        self._chk_dwell = QCheckBox("Dwell-to-Click (0.9s fixation automatically clicks interactive controls)")
        self._chk_scroll = QCheckBox("Gentle Edge Gaze-Scroll")
        self._chk_ws = QCheckBox("Local WebSocket Stream (ws://127.0.0.1:18421 · 0 clients)")
        self._chk_prec = QCheckBox("Prefer 25-Point Precision Calibration (uncheck for Quick 13-pt)")

        bindings = [
            (self._chk_fusion, "screen_fusion"),
            (self._chk_implicit, "implicit_cal"),
            (self._chk_overlay, "overlay_visible"),
            (self._chk_ax_map, "show_accessibility_element_map"),
            (self._chk_unc, "show_uncertainty_ellipse"),
            (self._chk_warp, "gaze_warp"),
            (self._chk_alt_space, "alt_space_click"),
            (self._chk_cycle, "candidate_cycle"),
            (self._chk_dwell, "dwell_click"),
            (self._chk_scroll, "gaze_scroll"),
            (self._chk_ws, "web_socket"),
            (self._chk_prec, "prefer_precision_calibration"),
        ]
        for chk, key in bindings:
            chk.toggled.connect(lambda v, k=key: self._set_pref(k, v))
            lay.addWidget(chk)

        btn_row = QHBoxLayout()
        self._recenter_btn = QPushButton("Recenter Drift (Alt+R)")
        self._recenter_btn.clicked.connect(lambda: self._engine.recenter_drift_at_current_cursor())
        self._warp_btn = QPushButton("Warp Cursor")
        self._warp_btn.clicked.connect(self._engine.warp_cursor_to_current_gaze)
        self._reset_btn = QPushButton("Reset Calibration")
        self._reset_btn.setObjectName("dangerBtn")
        self._reset_btn.clicked.connect(self._engine.reset_calibration)
        btn_row.addWidget(self._recenter_btn)
        btn_row.addWidget(self._warp_btn)
        btn_row.addStretch()
        btn_row.addWidget(self._reset_btn)
        lay.addLayout(btn_row)
        return card

    # MARK: - State Sync & Telemetry Updates

    def _set_pref(self, key: str, value) -> None:
        if self._syncing_controls:
            return
        self._engine.update_pref(key, value)

    def _on_camera_changed(self, _idx: int) -> None:
        if self._syncing_controls:
            return
        cam_id = self._cam_combo.currentData()
        if cam_id is not None:
            self._engine.update_pref("camera_index", int(cam_id))

    def _on_monitor_changed(self, _idx: int) -> None:
        if self._syncing_controls:
            return
        mon_id = self._disp_combo.currentData()
        if mon_id is not None:
            self._engine.update_pref("monitor_index", int(mon_id))

    def _copy_skydive_instructions(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(SKYDIVE_CUSTOM_INSTRUCTIONS)
        self._engine.notify_user("Copied! Paste once into ChatGPT / Skydive Custom Instructions")

    def _start_model_download(self) -> None:
        if self._downloading:
            return
        self._downloading = True
        self._download_btn.setEnabled(False)
        self._dl_progress.setRange(0, 100)
        self._dl_progress.setValue(0)
        self._dl_progress.show()
        self._env_msg.setText("Downloading verified ONNX gaze ensemble + MediaPipe FaceLandmarker…")

        def _worker() -> None:
            try:
                ensure_models_downloaded(
                    verify_checksum=True,
                    progress_callback=lambda name, cur, tot: self._dl_bridge.progress.emit(name, cur, tot),
                )
                self._dl_bridge.finished.emit(True, "All neural models downloaded & verified!")
            except Exception as exc:
                self._dl_bridge.finished.emit(False, f"Download failed: {exc}")

        threading.Thread(target=_worker, name="sightline-model-dl", daemon=True).start()

    def _on_download_progress(self, filename: str, downloaded: int, total: int) -> None:
        if total > 0:
            pct = int(min(100, (downloaded * 100) // total))
            self._dl_progress.setValue(pct)
            self._env_msg.setText(f"Downloading {filename}: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)")
        else:
            self._env_msg.setText(f"Downloading {filename}: {downloaded / 1e6:.1f} MB…")

    def _on_download_finished(self, ok: bool, msg: str) -> None:
        self._downloading = False
        self._download_btn.setEnabled(True)
        self._dl_progress.hide()
        if ok:
            self._engine.reload_models()
            self._engine.notify_user(msg)
        else:
            self._env_msg.setText(msg)
        self.sync_from_engine()

    def sync_from_engine(self) -> None:
        self._syncing_controls = True
        try:
            prefs = self._engine.prefs
            tracking = self._engine.is_tracking
            self._logo_lbl.setPixmap(render_sightline_pixmap(40, active=tracking, ai_share=prefs.skydive_mode))
            self.setWindowIcon(make_sightline_icon(active=True, ai_share=prefs.skydive_mode))
            self._start_btn.setText("Stop" if tracking else "Start")
            self._start_btn.setObjectName("primaryRed" if tracking else "primaryCyan")
            self._start_btn.style().unpolish(self._start_btn)
            self._start_btn.style().polish(self._start_btn)
            self._start_btn.setDisabled(self._is_calibration_presented)

            self._cal_btn.setText("Calibrate (25-pt)" if prefs.prefer_precision_calibration else "Calibrate (13-pt)")
            self._cal_btn.setDisabled(self._is_calibration_presented)

            self._chk_skydive.setChecked(prefs.skydive_mode)
            self._chk_agent_strip.setChecked(prefs.show_agent_telemetry_strip)
            self._chk_agent_strip.setVisible(prefs.skydive_mode)
            self._chk_pin_hotkey.setChecked(prefs.pin_gaze_hotkey)
            self._chk_pin_hotkey.setVisible(prefs.skydive_mode)
            self._pin_btn.setVisible(prefs.skydive_mode)
            self._pin_btn.setEnabled(tracking)
            self._copy_legend_btn.setObjectName("primaryMagenta" if prefs.skydive_mode else "primaryCyan")
            self._copy_legend_btn.style().unpolish(self._copy_legend_btn)
            self._copy_legend_btn.style().polish(self._copy_legend_btn)
            self._skydive_card.setProperty("class", "skydiveActive" if prefs.skydive_mode else "card")
            self._skydive_card.style().unpolish(self._skydive_card)
            self._skydive_card.style().polish(self._skydive_card)

            self._chk_fusion.setChecked(prefs.screen_fusion)
            self._chk_implicit.setChecked(prefs.implicit_cal)
            self._chk_overlay.setChecked(prefs.overlay_visible)
            self._chk_ax_map.setChecked(prefs.show_accessibility_element_map)
            self._chk_ax_map.setEnabled(prefs.overlay_visible)
            self._chk_unc.setChecked(prefs.show_uncertainty_ellipse)
            self._chk_unc.setEnabled(prefs.overlay_visible)
            self._chk_warp.setChecked(prefs.gaze_warp)
            self._chk_alt_space.setChecked(prefs.alt_space_click)
            self._chk_cycle.setChecked(prefs.candidate_cycle)
            self._chk_dwell.setChecked(prefs.dwell_click)
            self._chk_scroll.setChecked(prefs.gaze_scroll)
            self._chk_ws.setChecked(prefs.web_socket)
            self._chk_prec.setChecked(prefs.prefer_precision_calibration)

            # Environment / Model banner
            notes: list[str] = []
            show_download = not self._engine.is_model_loaded
            if show_download:
                notes.append("Neural ONNX / MediaPipe models not yet downloaded locally. Click Download Models for full 3-model ensemble accuracy.")
            if sys.platform.startswith("linux"):
                sess = display_utils.detect_linux_session_type()
                if sess == "wayland":
                    notes.append("Linux Wayland session detected: tracking, calibration, HUD, Skydive Mode, and WebSocket work natively; use an X11 session for global hotkeys and cursor warp.")
                if hasattr(self._engine.uia_scanner, "is_available") and not self._engine.uia_scanner.is_available:
                    notes.append("Optional: install python3-gi + gir1.2-atspi-2.0 for Linux AT-SPI2 UI element snapping.")

            if notes or self._downloading:
                self._env_card.show()
                self._download_btn.setVisible(show_download)
                if not self._downloading:
                    self._env_msg.setText(" ".join(notes))
            else:
                self._env_card.hide()

            if self._engine.last_error:
                self._error_lbl.setText(self._engine.last_error)
                self._error_lbl.show()
            else:
                self._error_lbl.hide()
        finally:
            self._syncing_controls = False

    def update_telemetry(self, snap: TelemetrySnapshot) -> None:
        fused = snap.fused
        prefs = self._engine.prefs
        tracking = self._engine.is_tracking

        self._backend_pill.setText(snap.neural_backend_name if self._engine.is_model_loaded else "Geometric Mode")
        if tracking:
            self._subtitle_lbl.setText(f"{snap.fps:.0f} fps · {snap.neural_ms:.1f} ms neural · {snap.status_message}")
        else:
            self._subtitle_lbl.setText("Webcam + ONNX neural ensemble + screen-content Bayesian eye tracking")

        self._motion_pill.setText(fused.motion_state.value.upper())
        if fused.snapped_target is not None:
            t = fused.snapped_target
            self._target_title_lbl.setText(t.title or t.role)
            self._target_meta_lbl.setText(
                f"{t.app_name} · {t.kind.value} · {int(round(t.frame.width))}×{int(round(t.frame.height))} pt"
            )
            self._conf_lbl.setText(f"{int(round(fused.snap_confidence * 100))}%")
        else:
            self._target_title_lbl.setText(
                "Open canvas / blank region (no hallucinated snap)"
                if snap.is_face_detected
                else "Start tracking to inspect gaze targets"
            )
            self._target_meta_lbl.setText("")
            self._conf_lbl.setText("")

        # Skydive live indicator & pin
        is_live_skydive = prefs.skydive_mode and tracking and prefs.overlay_visible
        self._skydive_pill.setText("LIVE TO SKYDIVE" if is_live_skydive else ("ARMED" if prefs.skydive_mode else "OFF"))
        self._skydive_pill.setProperty("class", "pillSkydive" if is_live_skydive else "pillMuted")
        self._skydive_pill.style().unpolish(self._skydive_pill)
        self._skydive_pill.style().polish(self._skydive_pill)

        pinned = snap.agent_context.pinned_fixation
        if prefs.skydive_mode and pinned is not None:
            self._pinned_lbl.setText(f"Pinned: {pinned.compact_label}")
            self._pinned_row.show()
            self._pin_btn.setText("Unpin (Alt+G)")
        else:
            self._pinned_row.hide()
            self._pin_btn.setText("Pin (Alt+G)")

        self._radar.set_snapshot(snap)
        self._verify_btn.setEnabled(fused.is_calibrated and not self._is_calibration_presented)
        self._recenter_btn.setEnabled(tracking and fused.is_calibrated)
        self._warp_btn.setEnabled(tracking)

        if snap.last_verification is not None:
            acc = f"{snap.last_verification.mean_error_degrees:.2f}° ({snap.last_verification.mean_error_cm:.1f} cm)"
        elif snap.loo_error_degrees is not None:
            acc = f"~{snap.loo_error_degrees:.2f}° LOO"
        else:
            acc = "Uncalibrated"

        sigma_deg = snap.active_display.cm_to_degrees(
            snap.active_display.points_to_cm(Point(fused.sigma_x, fused.sigma_y)) * 0.707,
            snap.viewing_distance_cm,
        )
        self._stat_labels["accuracy"].setText(acc)
        self._stat_labels["sigma"].setText(f"±{sigma_deg:.2f}°")
        self._stat_labels["distance"].setText(f"{snap.viewing_distance_cm:.0f} cm")
        self._stat_labels["cal_pts"].setText(f"{snap.explicit_calibration_count} + {snap.implicit_calibration_count} click")
        self._stat_labels["targets"].setText(f"{snap.candidate_target_count} active")
        self._stat_labels["drift_y"].setText(f"{fused.reading_vertical_drift_pt:+.0f} pt")

        clients = self._engine.stream_server.connected_client_count
        noun = "client" if clients == 1 else "clients"
        self._chk_ws.setText(f"Local WebSocket Stream (ws://127.0.0.1:18421 · {clients} {noun})")
