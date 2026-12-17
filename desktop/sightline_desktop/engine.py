"""Central real-time SightlineEngine for Windows connecting:
Camera -> MediaPipe 478-pt/Iris + Timm-Barth + ONNX Gaze Ensemble (DirectML/CPU) ->
PersonalCalibrator (57-D Wiener Ridge + LODO-CV) -> TemporalGazeFilter ->
UIAutomationScanner + ScreenSaliencyAnalyzer -> BayesianGazeFusion ->
HUD / Dwell-to-Click / MAGIC Pointing / Skydive Mode / Local WebSocket Stream.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import display_utils
from .agent_gaze_context import AgentGazeContextTracker
from .atspi_scanner import AtspiAccessibilityScanner
from .bayesian_fusion import BayesianGazeFusion
from .camera_service import CameraCaptureService
from .cursor_controller import CursorWarpController
from .gaze_stream_server import GazeStreamServer
from .input_monitor import ImplicitCalibrationMonitor
from .models import (
    CalibrationSample,
    CalibrationSampleSource,
    DisplayMetrics,
    EMPTY_AGENT_CONTEXT,
    EyeMotionState,
    EyePatchFeatures,
    FusedGazeState,
    GazeObservation,
    HeadPose,
    Point,
    Rect,
    ScreenTarget,
    ScreenTargetKind,
    TelemetrySnapshot,
    VerificationReport,
)
from .onnx_gaze_runner import ONNXGazeRunner
from .personal_calibrator import PersonalCalibrator
from .prefs import PreferencesStore, SightlinePreferences
from .screen_saliency import ScreenSaliencyAnalyzer
from .temporal_filter import TemporalGazeFilter
from .uia_scanner import UIAutomationScanner
from .vision_pipeline import VisionPipeline


class SightlineEngine:
    def __init__(
        self,
        profile_path: Optional[Path] = None,
        prefs_path: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        ws_port: int = 18421,
    ) -> None:
        self._lock = threading.RLock()
        self._models_dir = models_dir
        self._prefs_store = PreferencesStore(prefs_path)
        self.prefs: SightlinePreferences = self._prefs_store.load()

        self.calibrator = PersonalCalibrator(profile_path=profile_path)
        self.stream_server = GazeStreamServer(port=ws_port)
        self.camera = CameraCaptureService(
            camera_index=self.prefs.camera_index,
            fov_degrees=self.prefs.camera_fov_degrees,
        )
        self.uia_scanner = (
            AtspiAccessibilityScanner()
            if sys.platform.startswith("linux")
            else UIAutomationScanner()
        )
        self.screen_analyzer = ScreenSaliencyAnalyzer()
        self.temporal_filter = TemporalGazeFilter()
        self.bayesian_fusion = BayesianGazeFusion()
        self.implicit_monitor = ImplicitCalibrationMonitor()
        self.cursor_controller = CursorWarpController()
        self.agent_context_tracker = AgentGazeContextTracker()

        self._process_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sightline-pipeline")
        self._action_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sightline-actions")

        self._is_tracking: bool = False
        self._tracking_generation: int = 0
        self._is_processing_frame: bool = False
        self._is_calibration_overlay_active: bool = False
        self._active_display: DisplayMetrics = display_utils.active_display_metrics(self.prefs.monitor_index)

        self._latest_observation: Optional[GazeObservation] = None
        self._latest_observation_host_time: float = 0.0
        self._recent_observations: list[tuple[float, GazeObservation]] = []
        self._latest_fused: Optional[FusedGazeState] = None
        self._pending_explicit_samples: list[CalibrationSample] = []
        self._last_captured_sample_ts: float = -1.0
        self._pending_verification_errors: list[tuple[float, float, float]] = []
        self._last_verification_sample_ts: float = -1.0
        self._last_verification_report: Optional[VerificationReport] = None
        self._frame_timestamps: list[float] = []

        self._candidate_cycle_offset: int = 0
        self._dwell_target_id: Optional[str] = None
        self._dwell_start_time: float = 0.0
        self._dwell_last_tick_time: float = 0.0
        self._dwell_blink_start_time: float = 0.0
        self._dwell_cooldown_until: float = 0.0
        self._last_dwell_triggered_target_id: Optional[str] = None
        self._steady_caret_start_time: float = 0.0
        self._last_implicit_caret_time: float = 0.0

        self.is_model_loaded: bool = False
        self.last_error: Optional[str] = None
        self.last_action_notice: Optional[str] = None
        self._active_neural_backend_name: str = "Geometric Mode"
        self._vision_pipeline: Optional[VisionPipeline] = None

        self._telemetry_listeners: list[Callable[[TelemetrySnapshot], None]] = []
        self._notice_listeners: list[Callable[[str], None]] = []
        self._state_listeners: list[Callable[[], None]] = []
        self._telemetry: TelemetrySnapshot = TelemetrySnapshot()

        self.calibrator.load_profile_if_available()
        self.reload_models()
        self._sync_monitor_flags()
        self.refresh_idle_telemetry()

    # MARK: - Observer Registration (used by Qt UI)

    def add_telemetry_listener(self, cb: Callable[[TelemetrySnapshot], None]) -> None:
        with self._lock:
            self._telemetry_listeners.append(cb)

    def add_notice_listener(self, cb: Callable[[str], None]) -> None:
        with self._lock:
            self._notice_listeners.append(cb)

    def add_state_listener(self, cb: Callable[[], None]) -> None:
        with self._lock:
            self._state_listeners.append(cb)

    @property
    def telemetry(self) -> TelemetrySnapshot:
        with self._lock:
            return self._telemetry

    @property
    def is_tracking(self) -> bool:
        with self._lock:
            return self._is_tracking

    @property
    def active_display(self) -> DisplayMetrics:
        with self._lock:
            return self._active_display

    def reload_models(self) -> bool:
        """Loads or reloads the 3-model ONNX ensemble and MediaPipe FaceLandmarker."""
        runner: Optional[ONNXGazeRunner] = None
        err_msg: Optional[str] = None
        try:
            runner = ONNXGazeRunner(models_dir=self._models_dir)
            backend = runner.active_backend_name
            loaded = True
        except Exception as exc:
            backend = "Geometric Mode"
            loaded = False
            err_msg = str(exc)

        vp = VisionPipeline(gaze_runner=runner, models_dir=self._models_dir)
        vp.horizontal_fov_degrees = self.prefs.camera_fov_degrees
        if not vp.is_landmarker_ready and err_msg is None:
            err_msg = "MediaPipe face_landmarker.task not found. Click 'Download Models' or run setup_windows.ps1 / setup_linux.sh."

        with self._lock:
            old_vp = self._vision_pipeline
            self._vision_pipeline = vp
            self._active_neural_backend_name = backend
            self.is_model_loaded = loaded and vp.is_landmarker_ready
            self.last_error = err_msg
        if old_vp is not None:
            old_vp.close()
        self.refresh_idle_telemetry()
        self._emit_state()
        return self.is_model_loaded

    def update_pref(self, key: str, value) -> None:
        if not hasattr(self.prefs, key):
            return
        setattr(self.prefs, key, value)
        self._prefs_store.save(self.prefs)

        if key == "screen_fusion" and not value:
            with self._lock:
                self._candidate_cycle_offset = 0
        elif key == "candidate_cycle" and not value:
            with self._lock:
                self._candidate_cycle_offset = 0
        elif key == "gaze_scroll" and not value:
            self.cursor_controller.reset_scroll_state()
        elif key == "web_socket":
            if value and self.is_tracking:
                self.stream_server.start()
            else:
                self.stream_server.stop()
        elif key == "skydive_mode":
            if value and not self.prefs.overlay_visible:
                self.prefs.overlay_visible = True
                self._prefs_store.save(self.prefs)
            if not value:
                self.agent_context_tracker.clear_pin()
                self.screen_analyzer.set_exclusion_norm_rects([])
                self._refresh_telemetry_agent_context()
        elif key == "camera_fov_degrees":
            self.camera.active_fov_degrees = float(value)
            with self._lock:
                if self._vision_pipeline is not None:
                    self._vision_pipeline.horizontal_fov_degrees = float(value)
        elif key == "monitor_index":
            self.refresh_display_metrics()

        self._sync_monitor_flags()
        self._emit_state()

    def _sync_monitor_flags(self) -> None:
        self.implicit_monitor.is_implicit_calibration_enabled = self.prefs.implicit_cal
        self.implicit_monitor.is_double_alt_warp_enabled = self.prefs.gaze_warp
        self.implicit_monitor.is_alt_space_click_enabled = self.prefs.alt_space_click
        self.implicit_monitor.is_candidate_cycle_enabled = self.prefs.candidate_cycle
        self.implicit_monitor.is_recenter_hotkey_enabled = True
        self.implicit_monitor.filter_all_external_synthetic = self.prefs.skydive_mode
        self.implicit_monitor.is_pin_gaze_hotkey_enabled = (
            self.prefs.skydive_mode and self.prefs.pin_gaze_hotkey
        )

    def refresh_display_metrics(self) -> None:
        metrics = display_utils.active_display_metrics(self.prefs.monitor_index)
        with self._lock:
            self._active_display = metrics
        self.screen_analyzer.update_display_metrics(metrics)
        if not self.is_tracking:
            self.refresh_idle_telemetry()

    def refresh_idle_telemetry(self) -> None:
        with self._lock:
            disp = self._active_display
            ver = self._last_verification_report
            backend = self._active_neural_backend_name
            is_cal = self.calibrator.is_fitted
            idle_fused = FusedGazeState(
                timestamp=time.monotonic(),
                filtered_raw_point=Point(disp.frame_top_left.width * 0.5, disp.frame_top_left.height * 0.5),
                fused_point=Point(disp.frame_top_left.width * 0.5, disp.frame_top_left.height * 0.5),
                sigma_x=max(26.0, self.calibrator.loo_rmse_x * disp.frame_top_left.width) if is_cal else 80.0,
                sigma_y=max(30.0, self.calibrator.loo_rmse_y * disp.frame_top_left.height) if is_cal else 80.0,
                motion_state=EyeMotionState.FIXATION,
                snapped_target=None,
                top_candidates=[],
                snap_confidence=0.0,
                reading_vertical_drift_pt=0.0,
                is_calibrated=is_cal,
            )
            snap = TelemetrySnapshot(
                fps=0.0,
                neural_ms=0.0,
                neural_backend_name=backend,
                total_pipeline_ms=0.0,
                viewing_distance_cm=60.0,
                head_pose=HeadPose(),
                eye_features=EyePatchFeatures(),
                fused=idle_fused,
                explicit_calibration_count=self.calibrator.explicit_count,
                implicit_calibration_count=self.calibrator.implicit_count,
                loo_error_degrees=self.calibrator.current_loo_error_degrees(disp),
                last_verification=ver,
                candidate_target_count=0,
                visible_targets=[],
                active_display=disp,
                is_face_detected=False,
                status_message="Calibrated — ready to track" if is_cal else "Idle",
                agent_context=EMPTY_AGENT_CONTEXT,
            )
            self._telemetry = snap
        self._emit_telemetry(snap)

    def start_tracking(self) -> bool:
        with self._lock:
            if self._is_tracking:
                return True
            self.last_error = None
            self.refresh_display_metrics()
            self.temporal_filter.reset()
            self.bayesian_fusion.reset()
            self.cursor_controller.reset_scroll_state()
            self.agent_context_tracker.reset(clear_pin=True)
            if self._vision_pipeline is not None:
                self._vision_pipeline.reset_temporal_state()
                self._vision_pipeline.horizontal_fov_degrees = self.prefs.camera_fov_degrees
            self._is_tracking = True
            self._tracking_generation += 1
            session_gen = self._tracking_generation
            disp = self._active_display

        def _on_frame(frame_bgr: np.ndarray, ts: float) -> None:
            with self._lock:
                if (
                    not self._is_tracking
                    or self._tracking_generation != session_gen
                    or self._is_processing_frame
                ):
                    return
                self._is_processing_frame = True
            self._process_executor.submit(self._process_frame_worker, frame_bgr, ts, session_gen)

        try:
            self.camera.start(_on_frame, camera_index=self.prefs.camera_index)
        except Exception as exc:
            with self._lock:
                self._is_tracking = False
                self._tracking_generation += 1
                self.last_error = str(exc)
            self._emit_state()
            return False

        self.screen_analyzer.start(disp)
        self._sync_monitor_flags()
        self.implicit_monitor.start(
            on_implicit_click=self._handle_implicit_click,
            on_warp_hotkey=self.warp_cursor_to_current_gaze,
            on_press_hotkey=self.press_highlighted_target,
            on_cycle_candidate_hotkey=self.cycle_highlighted_candidate,
            on_recenter_drift_hotkey=self.recenter_drift_at_current_cursor,
            on_pin_gaze_hotkey=self.toggle_pinned_gaze,
        )
        if self.prefs.web_socket:
            self.stream_server.start()
        self._emit_state()
        return True

    def stop_tracking(self) -> None:
        with self._lock:
            if not self._is_tracking:
                return
            self._is_tracking = False
            self._tracking_generation += 1
            self._latest_observation = None
            self._latest_observation_host_time = 0.0
            self._recent_observations.clear()
            self._latest_fused = None
            self._frame_timestamps.clear()
            self._candidate_cycle_offset = 0
            self._dwell_target_id = None
            self._dwell_last_tick_time = 0.0
            self._dwell_blink_start_time = 0.0
            self._last_dwell_triggered_target_id = None
            self._steady_caret_start_time = 0.0

        self.camera.stop()
        self.stream_server.stop()
        self.cursor_controller.reset_scroll_state()
        self.temporal_filter.reset()
        self.bayesian_fusion.reset()
        self.agent_context_tracker.reset(clear_pin=True)
        self.implicit_monitor.set_hotkey_eligibility(False, False, False, False)
        self.implicit_monitor.stop()
        self.screen_analyzer.stop()
        self.refresh_idle_telemetry()
        self._emit_state()

    def shutdown(self) -> None:
        self.stop_tracking()
        self.uia_scanner.stop()
        self.calibrator.flush_pending_disk_io()
        with self._lock:
            if self._vision_pipeline is not None:
                self._vision_pipeline.close()
                self._vision_pipeline = None
        self._process_executor.shutdown(wait=False)
        self._action_executor.shutdown(wait=False)

    # MARK: - Interactive Actions & Hotkeys

    def _handle_implicit_click(self, obs: GazeObservation, phys_click_pt: Point) -> None:
        disp = self.active_display
        local_pt = display_utils.physical_to_local_dip(phys_click_pt, disp)
        self.calibrator.add_implicit_sample(
            observation=obs,
            target_local_point=local_pt,
            display=disp,
            source=CalibrationSampleSource.IMPLICIT_CLICK,
        )

    def warp_cursor_to_current_gaze(self) -> None:
        with self._lock:
            fused = self._latest_fused
            disp = self._active_display
        if fused is None:
            return
        self.implicit_monitor.notify_synthetic_pointer_event(0.30)
        self.cursor_controller.warp_cursor(fused.fused_point, disp)

    def press_highlighted_target(self) -> bool:
        with self._lock:
            self._candidate_cycle_offset = 0
            fused = self._latest_fused
            obs = self._latest_observation
            disp = self._active_display
            implicit_enabled = self.prefs.implicit_cal
        if fused is None or fused.snapped_target is None:
            return False
        target = fused.snapped_target
        label = target.title or target.role

        def _do_press() -> None:
            did_press = self.uia_scanner.perform_press(target.id)
            if not did_press:
                self.implicit_monitor.notify_synthetic_pointer_event(0.35)
                did_press = self.cursor_controller.click_point(target.center, disp)
            if did_press:
                self.notify_user(f"Clicked: {label}")
                if implicit_enabled and fused.is_calibrated and obs is not None and not obs.eye_features.is_blinking:
                    self.calibrator.add_implicit_sample(
                        observation=obs,
                        target_local_point=target.center,
                        display=disp,
                        source=CalibrationSampleSource.IMPLICIT_CLICK,
                        base_weight=0.35,
                        max_mahalanobis=2.2,
                    )

        self._action_executor.submit(_do_press)
        return True

    def cycle_highlighted_candidate(self) -> None:
        with self._lock:
            fused = self._latest_fused
            if fused is None or fused.snapped_target is None or len(fused.top_candidates) <= 1:
                self._candidate_cycle_offset = 0
                return
            n = len(fused.top_candidates)
            self._candidate_cycle_offset = (self._candidate_cycle_offset + 1) % n
            idx = self._candidate_cycle_offset
        self.notify_user(f"Cycled candidate ({idx + 1}/{n})")

    def recenter_drift_at_current_cursor(self) -> bool:
        now = time.monotonic()
        with self._lock:
            obs = self._latest_observation
            obs_time = self._latest_observation_host_time
            disp = self._active_display
        if obs is None or (now - obs_time) >= 1.0:
            self.notify_user("No live face detected — look at cursor & press Alt+R")
            return False
        anchor = self.implicit_monitor.current_cursor_local_point(disp)
        bounds = Rect(0.0, 0.0, disp.frame_top_left.width, disp.frame_top_left.height)
        if not bounds.contains(anchor):
            self.notify_user("Move cursor onto this display & press Alt+R")
            return False
        ok = self.calibrator.apply_drift_recenter(obs, anchor, disp)
        if ok:
            with self._lock:
                self._candidate_cycle_offset = 0
            self.temporal_filter.reset()
            self.bayesian_fusion.reset()
            self.notify_user("Drift recentered at cursor")
        else:
            self.notify_user("Look directly at cursor & press Alt+R to recenter")
        return ok

    def toggle_pinned_gaze(self) -> bool:
        now = time.monotonic()
        had_pin = self.agent_context_tracker.latest_snapshot(now).pinned_fixation is not None
        pinned = self.agent_context_tracker.toggle_pin(now)
        self._refresh_telemetry_agent_context()
        if pinned is not None:
            self.notify_user(f"Pinned eye target for Skydive: {pinned.compact_label}")
            return True
        if had_pin:
            self.notify_user("Unpinned Skydive eye target")
            return True
        self.notify_user("No live gaze fixation to pin yet")
        return False

    def clear_pinned_gaze(self) -> None:
        self.agent_context_tracker.clear_pin()
        self._refresh_telemetry_agent_context()
        self.notify_user("Unpinned Skydive eye target")

    def notify_user(self, message: str) -> None:
        with self._lock:
            self.last_action_notice = message
            listeners = list(self._notice_listeners)
        for cb in listeners:
            try:
                cb(message)
            except Exception:
                pass

    def reset_calibration(self) -> None:
        self.calibrator.clear_all()
        self.temporal_filter.reset()
        self.bayesian_fusion.reset()
        self.agent_context_tracker.reset(clear_pin=True)
        self.implicit_monitor.set_hotkey_eligibility(False, False, False, False)
        with self._lock:
            self._last_verification_report = None
            self._candidate_cycle_offset = 0
            self._dwell_target_id = None
            self._dwell_last_tick_time = 0.0
            self._dwell_blink_start_time = 0.0
            self._last_dwell_triggered_target_id = None
            self._steady_caret_start_time = 0.0
        self._refresh_telemetry_calibration_metadata()

    # MARK: - Explicit Calibration & Held-Out Verification

    def has_fresh_face_observation(self, max_age_seconds: float = 0.35) -> bool:
        now = time.monotonic()
        with self._lock:
            obs = self._latest_observation
            return obs is not None and (now - self._latest_observation_host_time) < max_age_seconds and not obs.eye_features.is_blinking

    def latest_live_head_pose(self, max_age_seconds: float = 0.35) -> Optional[HeadPose]:
        now = time.monotonic()
        with self._lock:
            obs = self._latest_observation
            if obs is None or (now - self._latest_observation_host_time) >= max_age_seconds or obs.eye_features.is_blinking:
                return None
            return obs.head_pose

    def is_currently_fixating(self) -> bool:
        now = time.monotonic()
        with self._lock:
            fresh = [o for (t, o) in self._recent_observations if (now - t) < 0.45 and not o.eye_features.is_blinking]
            if len(fresh) < 3:
                return False
            tail = fresh[-3:]
            xs = [0.5 * (o.eye_features.left_vision_pupil_offset.x + o.eye_features.right_vision_pupil_offset.x) for o in tail]
            ys = [0.5 * (o.eye_features.left_vision_pupil_offset.y + o.eye_features.right_vision_pupil_offset.y) for o in tail]
            return math.hypot(max(xs) - min(xs), max(ys) - min(ys)) < 0.024

    def begin_explicit_calibration(self) -> None:
        self.implicit_monitor.is_paused_for_calibration = True
        self.implicit_monitor.set_hotkey_eligibility(False, False, False, False)
        self.cursor_controller.reset_scroll_state()
        with self._lock:
            self._is_calibration_overlay_active = True
            self._candidate_cycle_offset = 0
            self._pending_explicit_samples.clear()
            self._last_captured_sample_ts = -1.0

    def cancel_calibration_or_verification(self) -> None:
        self.implicit_monitor.is_paused_for_calibration = False
        with self._lock:
            self._is_calibration_overlay_active = False
            self._pending_explicit_samples.clear()
            self._pending_verification_errors.clear()
            self._last_captured_sample_ts = -1.0
            self._last_verification_sample_ts = -1.0

    def capture_calibration_sample(
        self,
        target_norm: Point,
        source: CalibrationSampleSource = CalibrationSampleSource.EXPLICIT_DOT,
        weight: float = 1.0,
        group_id: Optional[str] = None,
    ) -> bool:
        if not (
            target_norm.is_finite
            and -0.25 <= target_norm.x <= 1.25
            and -0.25 <= target_norm.y <= 1.25
            and math.isfinite(weight)
            and 0.0 < weight <= 1000.0
        ):
            return False
        now = time.monotonic()
        with self._lock:
            obs = self._latest_observation
            if obs is None or (now - self._latest_observation_host_time) >= 0.35 or obs.eye_features.is_blinking:
                return False
            if obs.timestamp == self._last_captured_sample_ts:
                return False
            self._last_captured_sample_ts = obs.timestamp
            self._pending_explicit_samples.append(
                CalibrationSample(
                    timestamp=obs.timestamp,
                    features=obs.build_feature_vector(),
                    pose_vector=obs.pose_vector,
                    target_norm=target_norm,
                    weight=weight,
                    source=source,
                    group_id=group_id,
                )
            )
            return True

    def finish_explicit_calibration(self, keep_implicit: bool = False) -> int:
        self.implicit_monitor.is_paused_for_calibration = False
        with self._lock:
            self._is_calibration_overlay_active = False
            samples = list(self._pending_explicit_samples)
            self._pending_explicit_samples.clear()
            self._last_captured_sample_ts = -1.0

        valid = [
            s
            for s in samples
            if s.target_norm.is_finite
            and -0.25 <= s.target_norm.x <= 1.25
            and -0.25 <= s.target_norm.y <= 1.25
        ]
        distinct = {f"{int(round(s.target_norm.x * 10.0))}_{int(round(s.target_norm.y * 10.0))}" for s in valid}
        if len(valid) < 12 or len(distinct) < 4:
            self._refresh_telemetry_calibration_metadata()
            return 0
        self.calibrator.replace_explicit_samples(valid, keep_implicit=keep_implicit)
        with self._lock:
            self._last_verification_report = None
            self._last_dwell_triggered_target_id = None
            self._candidate_cycle_offset = 0
        self.temporal_filter.reset()
        self.bayesian_fusion.reset()
        self._refresh_telemetry_calibration_metadata()
        return len(valid)

    def begin_verification(self) -> None:
        self.implicit_monitor.is_paused_for_calibration = True
        self.implicit_monitor.set_hotkey_eligibility(False, False, False, False)
        self.cursor_controller.reset_scroll_state()
        with self._lock:
            self._is_calibration_overlay_active = True
            self._candidate_cycle_offset = 0
            self._pending_verification_errors.clear()
            self._last_verification_sample_ts = -1.0

    def record_verification_sample(self, target_norm: Point) -> None:
        if not (target_norm.is_finite and -0.25 <= target_norm.x <= 1.25 and -0.25 <= target_norm.y <= 1.25):
            return
        now = time.monotonic()
        with self._lock:
            obs = self._latest_observation
            if obs is None or (now - self._latest_observation_host_time) >= 0.35 or obs.eye_features.is_blinking:
                return
            if obs.timestamp == self._last_verification_sample_ts:
                return
            self._last_verification_sample_ts = obs.timestamp
            disp = self._active_display
            pred = self.calibrator.predict(obs, disp)
            target_pt = Point(target_norm.x * disp.frame_top_left.width, target_norm.y * disp.frame_top_left.height)
            delta = Point(pred.raw_point.x - target_pt.x, pred.raw_point.y - target_pt.y)
            err_pt = math.hypot(delta.x, delta.y)
            err_cm = disp.points_to_cm(delta)
            err_deg = disp.cm_to_degrees(err_cm, obs.head_pose.estimated_distance_cm)
            if math.isfinite(err_pt) and math.isfinite(err_cm) and math.isfinite(err_deg):
                self._pending_verification_errors.append((err_deg, err_cm, err_pt))

    def finish_verification(self) -> Optional[VerificationReport]:
        self.implicit_monitor.is_paused_for_calibration = False
        with self._lock:
            self._is_calibration_overlay_active = False
            errs = list(self._pending_verification_errors)
            self._pending_verification_errors.clear()
            self._last_verification_sample_ts = -1.0
            if not errs:
                rep = None
            else:
                n = float(len(errs))
                mean_deg = sum(e[0] for e in errs) / n
                mean_cm = sum(e[1] for e in errs) / n
                mean_pt = sum(e[2] for e in errs) / n
                var_deg = sum((e[0] - mean_deg) ** 2 for e in errs) / n
                rep = VerificationReport(
                    timestamp=time.time(),
                    mean_error_degrees=mean_deg,
                    mean_error_cm=mean_cm,
                    mean_error_points=mean_pt,
                    precision_sd_degrees=math.sqrt(max(0.0, var_deg)),
                    sample_count=len(errs),
                )
                self._last_verification_report = rep
        self._refresh_telemetry_calibration_metadata()
        return rep

    # MARK: - Frame Pipeline

    def _process_frame_worker(self, frame_bgr: np.ndarray, ts: float, expected_gen: int) -> None:
        try:
            self._process_frame_inner(frame_bgr, ts, expected_gen)
        finally:
            with self._lock:
                self._is_processing_frame = False

    def _process_frame_inner(self, frame_bgr: np.ndarray, ts: float, expected_gen: int) -> None:
        with self._lock:
            if not self._is_tracking or self._tracking_generation != expected_gen:
                return
            disp = self._active_display
            ver_report = self._last_verification_report
            vp = self._vision_pipeline
            cal_active = self._is_calibration_overlay_active
            backend_fallback = self._active_neural_backend_name
            prefs = SightlinePreferences(**self.prefs.__dict__)

        brightness_centroid = self.screen_analyzer.latest_brightness_centroid()
        obs = vp.process(frame_bgr, ts, brightness_centroid) if vp is not None else None

        with self._lock:
            if not self._is_tracking or self._tracking_generation != expected_gen:
                return

        if obs is None:
            self.temporal_filter.reset()
            self.bayesian_fusion.reset()
            self.cursor_controller.reset_scroll_state()
            self.agent_context_tracker.reset(clear_pin=False)
            no_face_ctx = self.agent_context_tracker.latest_snapshot(time.monotonic())
            self.implicit_monitor.set_hotkey_eligibility(
                False, False, False, (not cal_active and prefs.skydive_mode and no_face_ctx.pinned_fixation is not None)
            )
            with self._lock:
                self._latest_observation = None
                self._latest_observation_host_time = 0.0
                self._recent_observations.clear()
                self._latest_fused = None
                self._candidate_cycle_offset = 0
                self._dwell_target_id = None
                self._dwell_last_tick_time = 0.0
                self._dwell_blink_start_time = 0.0
                self._last_dwell_triggered_target_id = None
                self._steady_caret_start_time = 0.0
                self._frame_timestamps.clear()
            fallback_fused = FusedGazeState(
                timestamp=ts,
                filtered_raw_point=Point(disp.frame_top_left.width * 0.5, disp.frame_top_left.height * 0.5),
                fused_point=Point(disp.frame_top_left.width * 0.5, disp.frame_top_left.height * 0.5),
                sigma_x=80.0,
                sigma_y=80.0,
                motion_state=EyeMotionState.FIXATION,
                snapped_target=None,
                is_calibrated=self.calibrator.is_fitted,
            )
            snap = TelemetrySnapshot(
                fps=0.0,
                neural_ms=0.0,
                neural_backend_name=backend_fallback,
                total_pipeline_ms=0.0,
                viewing_distance_cm=60.0,
                fused=fallback_fused,
                explicit_calibration_count=self.calibrator.explicit_count,
                implicit_calibration_count=self.calibrator.implicit_count,
                loo_error_degrees=self.calibrator.current_loo_error_degrees(disp),
                last_verification=ver_report,
                active_display=disp,
                is_face_detected=False,
                status_message="No face detected — face the webcam in even lighting",
                agent_context=no_face_ctx,
            )
            with self._lock:
                self._telemetry = snap
            if prefs.web_socket:
                self.stream_server.broadcast(snap, prefs.skydive_mode)
            self._emit_telemetry(snap)
            return

        self.implicit_monitor.record_observation(obs)
        calibrated = self.calibrator.predict(obs, disp)

        disp_diag = math.hypot(disp.frame_top_left.width, disp.frame_top_left.height)
        mean_sigma = 0.5 * (calibrated.sigma_x + calibrated.sigma_y)
        filtered_pt, motion_state = self.temporal_filter.update(
            raw_point=calibrated.raw_point,
            timestamp=ts,
            is_blinking=obs.eye_features.is_blinking,
            uncertainty_sigma_pt=mean_sigma,
            display_diagonal_pt=disp_diag,
        )

        if cal_active or not prefs.screen_fusion:
            ax_targets: list[ScreenTarget] = []
            sck_targets: list[ScreenTarget] = []
        else:
            search_radius = max(calibrated.sigma_x, calibrated.sigma_y) * 2.4
            self.uia_scanner.trigger_scan_if_needed(filtered_pt, search_radius, disp)
            ax_targets = self.uia_scanner.latest_targets()
            sck_targets = self.screen_analyzer.latest_saliency_targets()
        all_candidates = ax_targets + sck_targets

        with self._lock:
            if motion_state == EyeMotionState.SACCADE or cal_active or not prefs.screen_fusion:
                self._candidate_cycle_offset = 0
            cycle_offset = self._candidate_cycle_offset

        input_ctx = self.implicit_monitor.latest_input_context(disp)
        base_fused = self.bayesian_fusion.fuse(
            filtered_raw_point=filtered_pt,
            sigma_x=calibrated.sigma_x,
            sigma_y=calibrated.sigma_y,
            motion_state=motion_state,
            is_calibrated=calibrated.is_calibrated,
            candidates=all_candidates,
            cursor_local_point=input_ctx.point,
            cursor_recently_moved=input_ctx.recently_moved,
            cursor_velocity_pt_per_sec=input_ctx.velocity_pt_per_sec,
            recently_typed=input_ctx.recently_typed,
            candidate_cycle_offset=cycle_offset,
            timestamp=ts,
            enable_screen_fusion=prefs.screen_fusion,
        )

        if cycle_offset > 0 and (self.bayesian_fusion.is_cycle_invalidated or base_fused.snapped_target is None):
            with self._lock:
                if self._candidate_cycle_offset == cycle_offset:
                    self._candidate_cycle_offset = 0

        # Dwell-to-Click controller (with 0.45s natural blink pause & post-click cooldown)
        dwell_progress = 0.0
        dwell_target_to_click: Optional[ScreenTarget] = None
        host_now = time.monotonic()
        if (
            prefs.dwell_click
            and not cal_active
            and base_fused.is_calibrated
            and motion_state == EyeMotionState.FIXATION
            and base_fused.snapped_target is not None
            and not base_fused.snapped_target.id.startswith("ax-caret-")
            and self._is_interactive_for_dwell(base_fused.snapped_target.kind)
        ):
            target = base_fused.snapped_target
            with self._lock:
                if self._dwell_target_id != target.id:
                    self._dwell_target_id = target.id
                    self._dwell_start_time = host_now
                    if self._last_dwell_triggered_target_id != target.id:
                        self._last_dwell_triggered_target_id = None
                self._dwell_blink_start_time = 0.0
                self._dwell_last_tick_time = host_now
                if self._last_dwell_triggered_target_id == target.id or host_now < self._dwell_cooldown_until:
                    self._dwell_start_time = host_now
                else:
                    elapsed = host_now - self._dwell_start_time
                    dwell_progress = max(0.0, min(1.0, elapsed / max(0.45, prefs.dwell_click_seconds)))
                    if dwell_progress >= 1.0:
                        self._last_dwell_triggered_target_id = target.id
                        self._dwell_cooldown_until = host_now + 1.25
                        dwell_target_to_click = target
        elif motion_state == EyeMotionState.BLINK and prefs.dwell_click and not cal_active:
            with self._lock:
                if (
                    self._dwell_target_id is not None
                    and self._last_dwell_triggered_target_id != self._dwell_target_id
                    and host_now >= self._dwell_cooldown_until
                    and self._dwell_last_tick_time > 0.0
                ):
                    if self._dwell_blink_start_time <= 0.0:
                        self._dwell_blink_start_time = host_now
                    blink_dur = host_now - self._dwell_blink_start_time
                    step_gap = max(0.0, host_now - self._dwell_last_tick_time)
                    if blink_dur <= 0.45 and step_gap <= 0.45:
                        self._dwell_start_time += step_gap
                        self._dwell_last_tick_time = host_now
                        elapsed = host_now - self._dwell_start_time
                        dwell_progress = max(0.0, min(0.99, elapsed / max(0.45, prefs.dwell_click_seconds)))
                    else:
                        self._dwell_target_id = None
                        self._dwell_blink_start_time = 0.0
        else:
            with self._lock:
                self._dwell_target_id = None
                self._dwell_blink_start_time = 0.0
                if motion_state == EyeMotionState.SACCADE:
                    self._last_dwell_triggered_target_id = None

        if dwell_target_to_click is not None:
            t_click = dwell_target_to_click
            label = t_click.title or t_click.role

            def _run_dwell_click() -> None:
                ok = self.uia_scanner.perform_press(t_click.id)
                if not ok:
                    self.implicit_monitor.notify_synthetic_pointer_event(0.35)
                    ok = self.cursor_controller.click_point(t_click.center, disp)
                if ok:
                    self.notify_user(f"Dwell clicked: {label}")

            self._action_executor.submit(_run_dwell_click)

        # Steady active-typing-caret implicit self-calibration
        if (
            prefs.implicit_cal
            and not cal_active
            and base_fused.is_calibrated
            and input_ctx.recently_typed
            and motion_state == EyeMotionState.FIXATION
            and not obs.eye_features.is_blinking
            and base_fused.snapped_target is not None
            and base_fused.snapped_target.id.startswith("ax-caret-")
        ):
            caret = base_fused.snapped_target
            should_harvest = False
            with self._lock:
                if self._steady_caret_start_time <= 0.0:
                    self._steady_caret_start_time = host_now
                elif (host_now - self._steady_caret_start_time) >= 1.1 and (host_now - self._last_implicit_caret_time) >= 3.0:
                    self._last_implicit_caret_time = host_now
                    should_harvest = True
            if should_harvest:
                self.calibrator.add_implicit_sample(
                    observation=obs,
                    target_local_point=caret.center,
                    display=disp,
                    source=CalibrationSampleSource.IMPLICIT_CARET,
                    base_weight=0.22,
                    max_mahalanobis=1.8,
                )
        else:
            with self._lock:
                self._steady_caret_start_time = 0.0

        fused = FusedGazeState(
            timestamp=base_fused.timestamp,
            filtered_raw_point=base_fused.filtered_raw_point,
            fused_point=base_fused.fused_point,
            sigma_x=base_fused.sigma_x,
            sigma_y=base_fused.sigma_y,
            motion_state=base_fused.motion_state,
            snapped_target=base_fused.snapped_target,
            top_candidates=base_fused.top_candidates,
            snap_confidence=base_fused.snap_confidence,
            dwell_progress=dwell_progress,
            reading_vertical_drift_pt=base_fused.reading_vertical_drift_pt,
            is_calibrated=base_fused.is_calibrated,
        )

        # In Skydive Mode (WDA_NONE), exclude the small reticle/pill region from screen saliency
        # so our own magenta reticle NEVER causes a self-chasing motion feedback loop!
        if prefs.skydive_mode and prefs.overlay_visible and not cal_active:
            dw = max(1.0, disp.frame_top_left.width)
            dh = max(1.0, disp.frame_top_left.height)
            excls = [
                Rect(
                    max(0.0, (fused.fused_point.x - 95.0) / dw),
                    max(0.0, (fused.fused_point.y - 75.0) / dh),
                    min(1.0, 190.0 / dw),
                    min(1.0, 150.0 / dh),
                )
            ]
            self.screen_analyzer.set_exclusion_norm_rects(excls)
        else:
            self.screen_analyzer.set_exclusion_norm_rects([])

        agent_ctx = EMPTY_AGENT_CONTEXT if cal_active else self.agent_context_tracker.update(fused, host_now)

        self.implicit_monitor.set_hotkey_eligibility(
            can_press=(not cal_active and fused.snapped_target is not None),
            can_cycle=(not cal_active and fused.snapped_target is not None and len(fused.top_candidates) > 1),
            can_recenter=(not cal_active and calibrated.is_calibrated),
            can_pin_gaze=(
                not cal_active
                and prefs.skydive_mode
                and (
                    agent_ctx.current_fixation is not None
                    or agent_ctx.previous_fixation is not None
                    or agent_ctx.pinned_fixation is not None
                )
            ),
        )

        self.cursor_controller.process_gaze_scroll(fused, disp, enabled=prefs.gaze_scroll and not cal_active)

        with self._lock:
            self._latest_observation = obs
            self._latest_observation_host_time = host_now
            if not obs.eye_features.is_blinking:
                self._recent_observations.append((host_now, obs))
                if len(self._recent_observations) > 6:
                    self._recent_observations = self._recent_observations[-6:]
            self._latest_fused = fused
            self._frame_timestamps.append(host_now)
            cutoff = host_now - 1.0
            self._frame_timestamps = [t for t in self._frame_timestamps if t >= cutoff]
            fps = float(len(self._frame_timestamps))

        if obs.eye_features.is_blinking:
            status_msg = "Blink"
        elif not calibrated.is_calibrated:
            status_msg = "Uncalibrated preview — click Calibrate for high precision"
        elif fused.snapped_target is not None:
            label = fused.snapped_target.title or fused.snapped_target.role
            status_msg = f"Locked: {fused.snapped_target.app_name} · {label}"
        else:
            status_msg = f"Tracking ({motion_state.value})"

        snap = TelemetrySnapshot(
            fps=fps,
            neural_ms=obs.neural.inference_ms,
            neural_backend_name=obs.neural.backend_label,
            total_pipeline_ms=obs.total_pipeline_ms,
            viewing_distance_cm=obs.head_pose.estimated_distance_cm,
            head_pose=obs.head_pose,
            eye_features=obs.eye_features,
            fused=fused,
            explicit_calibration_count=self.calibrator.explicit_count,
            implicit_calibration_count=self.calibrator.implicit_count,
            loo_error_degrees=self.calibrator.current_loo_error_degrees(disp, obs.head_pose.estimated_distance_cm),
            last_verification=ver_report,
            candidate_target_count=len(ax_targets),
            visible_targets=ax_targets,
            active_display=disp,
            is_face_detected=True,
            status_message=status_msg,
            agent_context=agent_ctx,
        )
        with self._lock:
            self._telemetry = snap
        if prefs.web_socket:
            self.stream_server.broadcast(snap, prefs.skydive_mode)
        self._emit_telemetry(snap)

    # MARK: - Internal Helpers

    def _refresh_telemetry_calibration_metadata(self) -> None:
        if not self.is_tracking:
            self.refresh_idle_telemetry()
            return
        with self._lock:
            prev = self._telemetry
            disp = self._active_display
            ver = self._last_verification_report
            is_cal = self.calibrator.is_fitted
            updated_fused = FusedGazeState(
                timestamp=prev.fused.timestamp,
                filtered_raw_point=prev.fused.filtered_raw_point,
                fused_point=prev.fused.fused_point,
                sigma_x=prev.fused.sigma_x,
                sigma_y=prev.fused.sigma_y,
                motion_state=prev.fused.motion_state,
                snapped_target=prev.fused.snapped_target,
                top_candidates=prev.fused.top_candidates,
                snap_confidence=prev.fused.snap_confidence,
                dwell_progress=prev.fused.dwell_progress,
                reading_vertical_drift_pt=prev.fused.reading_vertical_drift_pt,
                is_calibrated=is_cal,
            )
            snap = TelemetrySnapshot(
                fps=prev.fps,
                neural_ms=prev.neural_ms,
                neural_backend_name=prev.neural_backend_name,
                total_pipeline_ms=prev.total_pipeline_ms,
                viewing_distance_cm=prev.viewing_distance_cm,
                head_pose=prev.head_pose,
                eye_features=prev.eye_features,
                fused=updated_fused,
                explicit_calibration_count=self.calibrator.explicit_count,
                implicit_calibration_count=self.calibrator.implicit_count,
                loo_error_degrees=self.calibrator.current_loo_error_degrees(disp, prev.viewing_distance_cm),
                last_verification=ver,
                candidate_target_count=prev.candidate_target_count,
                visible_targets=prev.visible_targets,
                active_display=disp,
                is_face_detected=prev.is_face_detected,
                status_message=prev.status_message,
                agent_context=prev.agent_context,
            )
            self._telemetry = snap
        self._emit_telemetry(snap)

    def _refresh_telemetry_agent_context(self) -> None:
        with self._lock:
            prev = self._telemetry
            ctx = self.agent_context_tracker.latest_snapshot(time.monotonic())
            snap = TelemetrySnapshot(
                fps=prev.fps,
                neural_ms=prev.neural_ms,
                neural_backend_name=prev.neural_backend_name,
                total_pipeline_ms=prev.total_pipeline_ms,
                viewing_distance_cm=prev.viewing_distance_cm,
                head_pose=prev.head_pose,
                eye_features=prev.eye_features,
                fused=prev.fused,
                explicit_calibration_count=prev.explicit_calibration_count,
                implicit_calibration_count=prev.implicit_calibration_count,
                loo_error_degrees=prev.loo_error_degrees,
                last_verification=prev.last_verification,
                candidate_target_count=prev.candidate_target_count,
                visible_targets=prev.visible_targets,
                active_display=prev.active_display,
                is_face_detected=prev.is_face_detected,
                status_message=prev.status_message,
                agent_context=ctx,
            )
            self._telemetry = snap
        self._emit_telemetry(snap)

    def _emit_telemetry(self, snap: TelemetrySnapshot) -> None:
        with self._lock:
            listeners = list(self._telemetry_listeners)
        for cb in listeners:
            try:
                cb(snap)
            except Exception:
                pass

    def _emit_state(self) -> None:
        with self._lock:
            listeners = list(self._state_listeners)
        for cb in listeners:
            try:
                cb()
            except Exception:
                pass

    @staticmethod
    def _is_interactive_for_dwell(kind: ScreenTargetKind) -> bool:
        return kind in (
            ScreenTargetKind.BUTTON,
            ScreenTargetKind.LINK,
            ScreenTargetKind.TAB,
            ScreenTargetKind.MENU_ITEM,
            ScreenTargetKind.TEXT_FIELD,
            ScreenTargetKind.LIST_ROW,
            ScreenTargetKind.GENERIC_CONTROL,
        )
