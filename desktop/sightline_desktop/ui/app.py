"""Main Qt6 desktop application coordinator (Dashboard + Click-Through HUD + Calibration + System Tray)."""

from __future__ import annotations

import signal
import sys
from typing import Optional

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from .. import display_utils
from ..agent_gaze_context import SKYDIVE_CUSTOM_INSTRUCTIONS
from ..engine import SightlineEngine
from ..models import TelemetrySnapshot
from .calibration_overlay import CalibrationOverlayWindow, CalibrationSessionMode
from .dashboard import ControlDashboardWindow
from .hud_overlay import GazeOverlayHUDWindow
from .icon import make_sightline_icon


class _EngineSignalBridge(QObject):
    telemetry_ready = Signal(object)
    notice_ready = Signal(str)
    state_changed = Signal()


class SightlineDesktopApp:
    def __init__(self, qt_app: QApplication) -> None:
        self._qt_app = qt_app
        self._engine = SightlineEngine()
        self._bridge = _EngineSignalBridge()
        self._calibration_window: Optional[CalibrationOverlayWindow] = None

        self._tray_available = QSystemTrayIcon.isSystemTrayAvailable()
        self._hud = GazeOverlayHUDWindow()
        self._dashboard = ControlDashboardWindow(
            engine=self._engine,
            on_start_calibration=self.start_calibration,
            on_start_verification=self.start_verification,
            on_toggle_tracking=self.toggle_tracking,
            minimize_to_tray=self._tray_available,
        )

        self._bridge.telemetry_ready.connect(self._on_telemetry_ui)
        self._bridge.notice_ready.connect(self._dashboard.show_action_notice)
        self._bridge.state_changed.connect(self._on_state_changed_ui)

        self._engine.add_telemetry_listener(self._bridge.telemetry_ready.emit)
        self._engine.add_notice_listener(self._bridge.notice_ready.emit)
        self._engine.add_state_listener(self._bridge.state_changed.emit)

        self._tray: Optional[QSystemTrayIcon] = None
        if self._tray_available:
            self._setup_tray()

        self._qt_app.aboutToQuit.connect(self.shutdown)

    def show(self) -> None:
        self._dashboard.show()
        self._dashboard.raise_()
        self._dashboard.activateWindow()

    def _setup_tray(self) -> None:
        tray = QSystemTrayIcon(make_sightline_icon(active=False), self._qt_app)
        tray.setToolTip("Sightline Eye Tracker")
        menu = QMenu()

        self._act_toggle = QAction("Start Eye Tracking", menu)
        self._act_toggle.triggered.connect(self.toggle_tracking)
        self._act_cal_prec = QAction("Precision Calibrate (25 pts, ~30s)…", menu)
        self._act_cal_prec.triggered.connect(lambda: self.start_calibration(True))
        self._act_cal_quick = QAction("Quick Calibrate (13 pts, ~15s)…", menu)
        self._act_cal_quick.triggered.connect(lambda: self.start_calibration(False))
        self._act_verify = QAction("Verify Accuracy…", menu)
        self._act_verify.triggered.connect(self.start_verification)
        self._act_recenter = QAction("Recenter Drift at Cursor (Alt+R)", menu)
        self._act_recenter.triggered.connect(lambda: self._engine.recenter_drift_at_current_cursor())

        self._act_skydive = QAction("Skydive Mode (Share Eyes with AI)", menu, checkable=True)
        self._act_skydive.toggled.connect(lambda v: self._engine.update_pref("skydive_mode", v))
        self._act_pin = QAction("Pin Eye Target for Skydive (Alt+G)", menu)
        self._act_pin.triggered.connect(lambda: self._engine.toggle_pinned_gaze())
        self._act_copy = QAction("Copy Skydive Custom Instructions", menu)
        self._act_copy.triggered.connect(self._copy_skydive)

        self._act_hud = QAction("Floating Focus Ring & HUD", menu, checkable=True)
        self._act_hud.toggled.connect(lambda v: self._engine.update_pref("overlay_visible", v))
        self._act_fusion = QAction("Screen-Content Fusion", menu, checkable=True)
        self._act_fusion.toggled.connect(lambda v: self._engine.update_pref("screen_fusion", v))
        self._act_dwell = QAction("Dwell-to-Click (0.9s)", menu, checkable=True)
        self._act_dwell.toggled.connect(lambda v: self._engine.update_pref("dwell_click", v))

        act_open = QAction("Open Sightline Dashboard", menu)
        act_open.triggered.connect(self.show)
        act_quit = QAction("Quit Sightline", menu)
        act_quit.triggered.connect(self._quit_app)

        menu.addAction(self._act_toggle)
        menu.addAction(self._act_cal_prec)
        menu.addAction(self._act_cal_quick)
        menu.addAction(self._act_verify)
        menu.addAction(self._act_recenter)
        menu.addSeparator()
        menu.addAction(self._act_skydive)
        menu.addAction(self._act_pin)
        menu.addAction(self._act_copy)
        menu.addSeparator()
        menu.addAction(self._act_hud)
        menu.addAction(self._act_fusion)
        menu.addAction(self._act_dwell)
        menu.addSeparator()
        menu.addAction(act_open)
        menu.addAction(act_quit)

        tray.setContextMenu(menu)
        tray.activated.connect(
            lambda reason: self.show() if reason == QSystemTrayIcon.ActivationReason.Trigger else None
        )
        tray.show()
        self._tray = tray
        self._sync_tray()

    def _copy_skydive(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(SKYDIVE_CUSTOM_INSTRUCTIONS)
        self._engine.notify_user("Copied Skydive Custom Instructions!")

    def _sync_tray(self) -> None:
        if self._tray is None:
            return
        tracking = self._engine.is_tracking
        cal_open = self._calibration_window is not None
        prefs = self._engine.prefs
        is_cal = self._engine.telemetry.fused.is_calibrated

        self._tray.setIcon(make_sightline_icon(active=tracking, ai_share=prefs.skydive_mode))
        self._act_toggle.setText("Stop Eye Tracking" if tracking else "Start Eye Tracking")
        self._act_toggle.setDisabled(cal_open)
        self._act_cal_prec.setDisabled(cal_open)
        self._act_cal_quick.setDisabled(cal_open)
        self._act_verify.setDisabled(cal_open or not is_cal)
        self._act_recenter.setEnabled(tracking and is_cal)
        self._act_pin.setEnabled(tracking and prefs.skydive_mode)

        for act, val in (
            (self._act_skydive, prefs.skydive_mode),
            (self._act_hud, prefs.overlay_visible),
            (self._act_fusion, prefs.screen_fusion),
            (self._act_dwell, prefs.dwell_click),
        ):
            act.blockSignals(True)
            act.setChecked(val)
            act.blockSignals(False)

    def toggle_tracking(self) -> None:
        if self._calibration_window is not None:
            return
        if self._engine.is_tracking:
            self._engine.stop_tracking()
        else:
            self._engine.start_tracking()

    def start_calibration(self, precision: Optional[bool] = None) -> None:
        if self._calibration_window is not None:
            return
        use_prec = self._engine.prefs.prefer_precision_calibration if precision is None else precision
        if precision is not None:
            self._engine.update_pref("prefer_precision_calibration", precision)
        mode = CalibrationSessionMode.PRECISION if use_prec else CalibrationSessionMode.QUICK
        self._present_calibration(mode)

    def start_verification(self) -> None:
        if self._calibration_window is not None:
            return
        self._present_calibration(CalibrationSessionMode.VERIFY)

    def _present_calibration(self, mode: CalibrationSessionMode) -> None:
        self._engine.refresh_display_metrics()
        self._hud.hide()
        self._dashboard.set_calibration_presented(True)
        win = CalibrationOverlayWindow(self._engine, mode, self._on_calibration_closed)
        self._calibration_window = win
        self._sync_tray()
        win.show()
        win.raise_()
        win.activateWindow()

    def _on_calibration_closed(self) -> None:
        self._calibration_window = None
        self._dashboard.set_calibration_presented(False)
        self._sync_tray()
        self._on_telemetry_ui(self._engine.telemetry)

    def _on_state_changed_ui(self) -> None:
        self._dashboard.sync_from_engine()
        self._sync_tray()
        self._on_telemetry_ui(self._engine.telemetry)

    def _on_telemetry_ui(self, snap: TelemetrySnapshot) -> None:
        self._dashboard.update_telemetry(snap)
        prefs = self._engine.prefs
        self._hud.update_state(
            snapshot=snap,
            visible=prefs.overlay_visible and self._calibration_window is None,
            is_tracking=self._engine.is_tracking,
            skydive_mode=prefs.skydive_mode,
            show_uncertainty=prefs.show_uncertainty_ellipse,
            show_ax_map=prefs.show_accessibility_element_map,
            show_agent_strip=prefs.show_agent_telemetry_strip,
            candidate_cycle_enabled=prefs.candidate_cycle,
        )

    def _quit_app(self) -> None:
        self.shutdown()
        self._qt_app.quit()

    def shutdown(self) -> None:
        if self._calibration_window is not None:
            self._calibration_window.close()
            self._calibration_window = None
        self._hud.hide()
        self._hud.close()
        if self._tray is not None:
            self._tray.hide()
        self._engine.shutdown()


def run_gui() -> int:
    display_utils.enable_per_monitor_dpi_awareness()
    app = QApplication(sys.argv)
    app.setApplicationName("Sightline")
    app.setOrganizationName("Sightline")
    app.setQuitOnLastWindowClosed(not QSystemTrayIcon.isSystemTrayAvailable())

    # Allow Ctrl+C in terminal to quit Qt cleanly.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    pulse = QTimer()
    pulse.start(250)
    pulse.timeout.connect(lambda: None)

    controller = SightlineDesktopApp(app)
    controller.show()
    return app.exec()
