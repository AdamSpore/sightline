"""Headless Qt6 UI smoke tests & SightlineEngine lifecycle tests (runs with QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from sightline_desktop.__main__ import main as cli_main
from sightline_desktop.engine import SightlineEngine
from sightline_desktop.models import (
    EyeMotionState,
    FusedGazeState,
    Point,
    Rect,
    ScreenTarget,
    ScreenTargetKind,
    TelemetrySnapshot,
)
from sightline_desktop.ui.calibration_overlay import CalibrationOverlayWindow, CalibrationSessionMode
from sightline_desktop.ui.dashboard import ControlDashboardWindow
from sightline_desktop.ui.hud_overlay import GazeOverlayHUDWindow
from sightline_desktop.ui.icon import export_icon_files, render_sightline_pixmap

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def test_icon_rendering_and_ico_png_export(qt_app, tmp_path: Path):
    pm = render_sightline_pixmap(128, active=True)
    assert pm.width() == 128 and pm.height() == 128
    pm_paused = render_sightline_pixmap(64, active=False)
    assert pm_paused.width() == 64 and pm_paused.height() == 64
    pm_ai = render_sightline_pixmap(128, active=True, ai_share=True)
    assert pm_ai.width() == 128 and pm_ai.height() == 128
    png_path, ico_path = export_icon_files(tmp_path)
    assert png_path.is_file() and png_path.stat().st_size > 1000
    assert ico_path.is_file() and ico_path.stat().st_size > 1000


def test_engine_preferences_and_cli_check(tmp_path: Path):
    engine = SightlineEngine(
        profile_path=tmp_path / "cal.json",
        prefs_path=tmp_path / "prefs.json",
        models_dir=MODELS_DIR,
        ws_port=0,
    )
    try:
        engine.update_pref("skydive_mode", True)
        assert engine.prefs.skydive_mode is True
        assert engine.prefs.overlay_visible is True
        engine.update_pref("prefer_precision_calibration", False)

        # Reload preferences from disk into a second engine instance
        engine2 = SightlineEngine(
            profile_path=tmp_path / "cal.json",
            prefs_path=tmp_path / "prefs.json",
            models_dir=MODELS_DIR,
            ws_port=0,
        )
        try:
            assert engine2.prefs.skydive_mode is True
            assert engine2.prefs.prefer_precision_calibration is False
        finally:
            engine2.shutdown()
    finally:
        engine.shutdown()

    assert cli_main(["--check"]) == 0


def test_dashboard_hud_and_calibration_render_cleanly(qt_app, tmp_path: Path):
    engine = SightlineEngine(
        profile_path=tmp_path / "cal.json",
        prefs_path=tmp_path / "prefs.json",
        models_dir=MODELS_DIR,
        ws_port=0,
    )
    try:
        dash = ControlDashboardWindow(
            engine=engine,
            on_start_calibration=lambda _p: None,
            on_start_verification=lambda: None,
            on_toggle_tracking=lambda: None,
            minimize_to_tray=False,
        )
        btn = ScreenTarget("b1", ScreenTargetKind.BUTTON, Rect(300, 200, 120, 36), "Edge", "ButtonControl", "Search")
        snap = TelemetrySnapshot(
            fps=30.0,
            neural_ms=8.5,
            neural_backend_name="GazeTR + MPIIFaceGaze + EyeCNN (Flip-TTA DirectML)",
            viewing_distance_cm=58.0,
            fused=FusedGazeState(
                timestamp=1.0,
                filtered_raw_point=Point(355, 218),
                fused_point=Point(360, 218),
                sigma_x=34.0,
                sigma_y=36.0,
                motion_state=EyeMotionState.FIXATION,
                snapped_target=btn,
                top_candidates=[btn],
                snap_confidence=0.92,
                is_calibrated=True,
            ),
            is_face_detected=True,
            status_message="Locked: Edge · Search",
        )
        dash.update_telemetry(snap)
        dash.grab()

        # Test HUD painting in Standard Mode AND OpenAI Skydive Mode
        hud = GazeOverlayHUDWindow()
        hud.update_state(snap, True, True, False, True, True, False, True)
        hud.grab()
        hud.update_state(snap, True, True, True, True, False, True, True)
        hud.grab()
        hud.close()

        # Test Calibration Overlay in Precision & Verify modes
        closed = []
        cal_win = CalibrationOverlayWindow(engine, CalibrationSessionMode.PRECISION, lambda: closed.append(True))
        cal_win.grab()
        cal_win._cancel_and_close()
        assert closed == [True]
        dash.close()
    finally:
        engine.shutdown()
