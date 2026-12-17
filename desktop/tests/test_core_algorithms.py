"""Comprehensive test suite for Sightline Desktop (Windows & Linux) core algorithms,
ONNX neural ensemble parity, WebSocket telemetry, and platform OS helpers."""

from __future__ import annotations

import asyncio
import json
import math
import socket
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from sightline_desktop import display_utils
from sightline_desktop import eye_patch_analyzer as epa
from sightline_desktop import perspective_normalizer as pn
from sightline_desktop.agent_gaze_context import (
    AgentGazeContextTracker,
    SKYDIVE_CUSTOM_INSTRUCTIONS,
    friendly_role_name,
)
from sightline_desktop.atspi_scanner import classify_atspi_role
from sightline_desktop.bayesian_fusion import BayesianGazeFusion
from sightline_desktop.cursor_controller import SIGHTLINE_EXTRA_INFO
from sightline_desktop.gaze_stream_server import GazeStreamServer
from sightline_desktop.input_monitor import (
    ImplicitCalibrationMonitor,
    LLKHF_INJECTED,
    LLMHF_INJECTED,
    should_ignore_injected_event,
)
from sightline_desktop.models import (
    CalibrationSample,
    CalibrationSampleSource,
    DisplayMetrics,
    EyeMotionState,
    EyePatchFeatures,
    FusedGazeState,
    GazeObservation,
    HeadPose,
    NeuralGazeOutput,
    Point,
    Rect,
    ScreenTarget,
    ScreenTargetKind,
    TelemetrySnapshot,
)
from sightline_desktop.onnx_gaze_runner import ONNXGazeRunner
from sightline_desktop.personal_calibrator import PersonalCalibrator
from sightline_desktop.screen_saliency import ScreenSaliencyAnalyzer
from sightline_desktop.temporal_filter import TemporalGazeFilter
from sightline_desktop.uia_scanner import (
    UIA_BUTTON,
    UIA_HYPERLINK,
    UIA_TEXT,
    VisibleWindow,
    classify_control_type,
    filter_app_windows,
    is_target_occluded,
    visible_area_fraction,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _make_v6_obs(
    tx: float,
    ty: float,
    head_yaw: float = 0.0,
    head_pitch: float = 0.0,
    face_center_x: float = 0.50,
    t: float = 0.0,
    noise_x: float = 0.0,
    noise_y: float = 0.0,
) -> GazeObservation:
    ux = tx - 0.5
    uy = ty - 0.5
    dist_cm = 58.0
    screen_x_cm = ux * 34.4
    screen_y_cm = ty * 22.2
    head_x_cm = (face_center_x - 0.5) * 81.2
    true_yaw_deg = math.atan2(screen_x_cm - head_x_cm, dist_cm) * 180.0 / math.pi
    true_pitch_deg = -math.atan2(screen_y_cm, dist_cm) * 180.0 / math.pi - 2.4 * (uy**3) * 18.0
    yaw_eff = true_yaw_deg + 2.2 + noise_x
    pitch_eff = true_pitch_deg - 1.5 + noise_y
    ray_x_cm = head_x_cm + dist_cm * math.tan(yaw_eff * math.pi / 180.0)
    ray_y_cm = dist_cm * math.tan((-pitch_eff) * math.pi / 180.0)
    vis_x = (true_yaw_deg / 34.0) * 0.26 - head_yaw * 0.14 + noise_x * 0.002
    vis_y = uy * 0.20 + 0.03 * (uy**3) - head_pitch * 0.12 + noise_y * 0.002
    return GazeObservation(
        timestamp=t,
        head_pose=HeadPose(
            yaw=head_yaw,
            pitch=head_pitch,
            roll=0.0,
            face_center_x=face_center_x,
            face_center_y=0.50,
            face_width_norm=0.26,
            estimated_distance_cm=dist_cm,
        ),
        eye_features=EyePatchFeatures(
            left_iris_offset=Point(vis_x * 0.9, vis_y * 0.9),
            right_iris_offset=Point(vis_x * 0.9, vis_y * 0.9),
            left_vision_pupil_offset=Point(vis_x, vis_y),
            right_vision_pupil_offset=Point(vis_x, vis_y),
            corneal_reflection_offset=Point(0.01 * ux, 0.01 * uy),
            left_ear=0.29 - 0.05 * max(0.0, uy),
            right_ear=0.29 - 0.05 * max(0.0, uy),
            upper_lid_offset=-0.22 + 0.09 * max(0.0, uy),
            is_blinking=False,
            iris_confidence=0.85,
        ),
        neural=NeuralGazeOutput(
            yaw_deg=yaw_eff,
            pitch_deg=pitch_eff,
            eye_yaw_deg=yaw_eff * 0.96,
            eye_pitch_deg=pitch_eff * 0.96,
            tr_yaw_deg=yaw_eff + 0.3,
            tr_pitch_deg=pitch_eff - 0.2,
            ray_screen_x_cm=ray_x_cm,
            ray_screen_y_cm=ray_y_cm,
            tr_ray_screen_x_cm=ray_x_cm,
            tr_ray_screen_y_cm=ray_y_cm,
            has_transformer_model=True,
            yaw_std_deg=3.5,
            pitch_std_deg=3.8,
            embedding=(ux * 0.4, uy * 0.4, 0.1, -0.1, 0.05, -0.05),
            eye_embedding=(ux * 0.3, uy * 0.3, 0.0, 0.0, 0.0, 0.0),
            tr_embedding=(ux * 0.5, uy * 0.5, ux * uy, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
    )


def test_57d_feature_vector_layout_and_finiteness():
    obs = _make_v6_obs(0.75, 0.25, head_yaw=0.15, face_center_x=0.55, t=1.0)
    fv = obs.build_feature_vector()
    assert len(fv) == 57
    assert fv[0] == 1.0
    assert all(math.isfinite(x) for x in fv)
    assert len(obs.pose_vector) == 6


def test_perspective_normalization_3d_ray_projection_and_warping():
    norm = pn.compute_normalization(
        image_width=1280.0,
        image_height=720.0,
        horizontal_fov_degrees=70.0,
        target_pixel_top_left=Point(640.0, 360.0),
        depth_mm=600.0,
        head_yaw_rad=0.0,
        head_roll_rad=0.0,
        roi_width=224.0,
        roi_height=224.0,
    )
    assert norm is not None
    # Virtual rotation must be orthonormal
    assert np.allclose(norm.virtual_rotation @ norm.virtual_rotation.T, np.eye(3), atol=1e-6)
    # Denormalizing canonical yaw=+15 deg (user RIGHT), pitch=-10 deg (DOWN) on centered face
    y_cam, p_cam, ray = pn.denormalize_gaze(15.0, -10.0, norm.virtual_rotation)
    assert abs(y_cam - 15.0) < 1e-4
    assert abs(p_cam - (-10.0)) < 1e-4
    x_cm, y_cm = pn.project_gaze_ray_to_screen_cm(norm.target_center_3d_mm, ray)
    assert x_cm > 10.0  # looking right -> positive user X cm
    assert y_cm > 5.0  # looking down -> positive user Y cm

    # Warping synthetic BGR frame succeeds with exact shape
    bgr = np.full((720, 1280, 3), 120, dtype=np.uint8)
    rgb01 = pn.warp_to_rgb(bgr, norm.homography, 224, 224)
    assert rgb01 is not None and rgb01.shape == (224, 224, 3)
    gray = np.full((720, 1280), 120, dtype=np.uint8)
    gpatch = pn.warp_to_grayscale(gray, norm.homography, 60, 36, mirror_horizontally=True, apply_histogram_equalization=True)
    assert gpatch is not None and gpatch.shape == (36, 60)


def test_timm_barth_subpixel_iris_and_corneal_glint():
    w, h = 40, 24
    true_cx, true_cy, radius = 23.35, 11.70, 5.4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - true_cx, yy - true_cy)
    # Smooth antialiased limbus edge matching SightlineCoreTests.swift
    t = np.clip((d - (radius - 0.8)) / 1.6, 0.0, 1.0)
    patch = 0.15 + 0.70 * t
    gd = np.hypot(xx - (true_cx + 1.8), yy - (true_cy - 1.2))
    patch = np.where(gd < 1.1, np.minimum(1.0, patch + 0.75 * (1.0 - gd / 1.1)), patch).astype(np.float32)

    res = epa.localize_iris(patch)
    err = math.hypot(res.iris_center.x - true_cx, res.iris_center.y - true_cy)
    assert err < 0.75
    assert res.confidence > 0.15
    assert res.corneal_offset.x > 0.01
    assert res.corneal_offset.y < -0.01

    # Verify 256-bin histogram equalization expands low-contrast indoor eye patch cleanly to [0, 1]
    dim_patch = (0.20 + patch * 0.25).astype(np.float32)
    eq = epa.equalize_histogram(dim_patch)
    assert eq.shape == dim_patch.shape
    assert float(np.min(eq)) < 0.05 and float(np.max(eq)) > 0.95


def test_onnx_3model_ensemble_inference_and_signs():
    if not (MODELS_DIR / "SightlineLaptopGaze.onnx").exists():
        pytest.skip("ONNX models not present in desktop/models")

    runner = ONNXGazeRunner(models_dir=MODELS_DIR, providers=["CPUExecutionProvider"])
    assert runner.has_transformer_model
    assert runner.has_eye_model

    def synth_face_rgb_nchw(iris_dx: float, iris_dy: float) -> np.ndarray:
        img = Image.new("RGB", (224, 224), (165, 138, 122))
        draw = ImageDraw.Draw(img)
        draw.ellipse([28, 12, 196, 218], fill=(208, 170, 146))
        draw.polygon([(112, 74), (100, 132), (124, 132)], fill=(186, 148, 125))
        draw.arc([84, 152, 140, 176], 10, 170, fill=(135, 76, 72), width=5)
        for cx in (62, 162):
            draw.arc([cx - 24, 52, cx + 24, 72], 190, 350, fill=(58, 42, 34), width=5)
            draw.ellipse([cx - 22, 69, cx + 22, 89], fill=(242, 240, 238), outline=(72, 54, 46), width=2)
            ix, iy = cx + iris_dx, 79 + iris_dy
            draw.ellipse([ix - 9, iy - 9, ix + 9, iy + 9], fill=(74, 56, 44))
            draw.ellipse([ix - 4, iy - 4, ix + 4, iy + 4], fill=(16, 14, 14))
            draw.ellipse([ix + 2, iy - 3, ix + 4, iy - 1], fill=(248, 248, 255))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, :, :, :])

    out_right = runner.predict_raw_rgb_nchw(synth_face_rgb_nchw(-6.0, 0.0))
    out_left = runner.predict_raw_rgb_nchw(synth_face_rgb_nchw(+6.0, 0.0))
    out_up = runner.predict_raw_rgb_nchw(synth_face_rgb_nchw(0.0, -4.0))
    out_down = runner.predict_raw_rgb_nchw(synth_face_rgb_nchw(0.0, +4.0))

    # Canonical sign verification: +yaw = user looking RIGHT, +pitch = UP
    assert out_right.yaw_deg > out_left.yaw_deg
    assert out_right.effective_tr_yaw_deg > out_left.effective_tr_yaw_deg
    assert out_up.pitch_deg > out_down.pitch_deg
    assert out_up.effective_tr_pitch_deg > out_down.effective_tr_pitch_deg
    assert len(out_right.embedding) == 6
    assert len(out_right.tr_embedding) == 8

    # Binocular 36x60 eye CNN inference
    eye_patch = np.full((36, 60), 0.5, dtype=np.float32)
    eye_res = runner.predict_binocular_eye_patches(eye_patch, eye_patch, 0.0, 0.0)
    assert eye_res is not None
    assert len(eye_res[4]) == 6


def test_personal_calibrator_25pt_precision_head_pose_recenter_and_persistence(tmp_path: Path):
    profile_path = tmp_path / "calibration.json"
    cal = PersonalCalibrator(profile_path=profile_path)
    disp = DisplayMetrics(
        display_id=1,
        frame_top_left=Rect(0.0, 0.0, 1728.0, 1117.0),
        physical_frame=Rect(0.0, 0.0, 3456.0, 2234.0),
        physical_width_mm=344.0,
        physical_height_mm=222.0,
        backing_scale_factor=2.0,
    )

    samples: list[CalibrationSample] = []
    t = 1.0
    xs = [0.05, 0.275, 0.50, 0.725, 0.95]
    ys = [0.05, 0.275, 0.50, 0.725, 0.94]
    rng = np.random.default_rng(7)
    dot_i = 0
    for y in ys:
        for x in xs:
            for _ in range(6):
                obs = _make_v6_obs(
                    x, y, t=t, noise_x=float(rng.normal(0, 0.2)), noise_y=float(rng.normal(0, 0.2))
                )
                samples.append(
                    CalibrationSample(
                        timestamp=t,
                        features=obs.build_feature_vector(),
                        pose_vector=obs.pose_vector,
                        target_norm=Point(x, y),
                        weight=1.0,
                        source=CalibrationSampleSource.EXPLICIT_DOT,
                        group_id=f"dot_{dot_i}",
                    )
                )
                t += 0.033
            dot_i += 1

    # Add head_tilt and head_pose_shift samples at center
    for hy, hp in [(-0.18, 0.0), (0.18, 0.0), (0.0, 0.14), (0.0, -0.14)]:
        for _ in range(4):
            obs = _make_v6_obs(0.5, 0.5, head_yaw=hy, head_pitch=hp, t=t)
            samples.append(
                CalibrationSample(
                    timestamp=t,
                    features=obs.build_feature_vector(),
                    pose_vector=obs.pose_vector,
                    target_norm=Point(0.5, 0.5),
                    weight=1.0,
                    source=CalibrationSampleSource.EXPLICIT_DOT,
                    group_id="head_tilt",
                )
            )
            t += 0.033
    for fx in (0.44, 0.56):
        for _ in range(4):
            obs = _make_v6_obs(0.5, 0.5, face_center_x=fx, t=t)
            samples.append(
                CalibrationSample(
                    timestamp=t,
                    features=obs.build_feature_vector(),
                    pose_vector=obs.pose_vector,
                    target_norm=Point(0.5, 0.5),
                    weight=1.0,
                    source=CalibrationSampleSource.EXPLICIT_DOT,
                    group_id="head_pose_shift",
                )
            )
            t += 0.033

    cal.replace_explicit_samples(samples)
    assert cal.is_fitted
    loo_deg = cal.current_loo_error_degrees(disp, 58.0)
    assert loo_deg is not None and loo_deg < 1.2

    # Evaluate on unseen held-out points including lateral posture shift
    unseen = [(0.17, 0.17), (0.83, 0.17), (0.83, 0.82), (0.17, 0.82), (0.62, 0.39)]
    errs_deg = []
    for ux, uy in unseen:
        obs = _make_v6_obs(ux, uy, face_center_x=0.54, t=t)
        pred = cal.predict(obs, disp)
        target_pt = Point(ux * disp.frame_top_left.width, uy * disp.frame_top_left.height)
        err_cm = disp.points_to_cm(Point(pred.raw_point.x - target_pt.x, pred.raw_point.y - target_pt.y))
        errs_deg.append(disp.cm_to_degrees(err_cm, 58.0))
    assert float(np.mean(errs_deg)) < 1.0

    # Instant 1-point drift recenter
    obs_center = _make_v6_obs(0.50, 0.50, t=t + 1.0)
    shifted_anchor = Point(0.56 * disp.frame_top_left.width, 0.54 * disp.frame_top_left.height)
    assert cal.apply_drift_recenter(obs_center, shifted_anchor, disp)
    pred_after = cal.predict(obs_center, disp)
    assert math.hypot(pred_after.raw_point.x - shifted_anchor.x, pred_after.raw_point.y - shifted_anchor.y) < 3.0

    # Reject bogus implicit outlier click (> 30% screen away)
    bogus_ok = cal.add_implicit_sample(obs_center, Point(50.0, 50.0), disp)
    assert not bogus_ok

    # Persistence round-trip
    cal.flush_pending_disk_io()
    cal2 = PersonalCalibrator(profile_path=profile_path)
    assert cal2.load_profile_if_available()
    assert cal2.is_fitted
    assert cal2.explicit_count == cal.explicit_count


def test_temporal_filter_spike_rejection_saccade_blink_and_reading():
    tf = TemporalGazeFilter()
    p0, s0 = tf.update(Point(500.0, 400.0), 0.0, False)
    assert s0 == EyeMotionState.FIXATION
    assert p0.x == 500.0

    # Single-frame wild spike must be rejected (held 1 frame)
    p_spike, s_spike = tf.update(Point(1200.0, 400.0), 0.033, False)
    assert s_spike == EyeMotionState.FIXATION
    assert abs(p_spike.x - 500.0) < 1.0

    # Bounce back cancels pending spike
    p_back, _ = tf.update(Point(505.0, 402.0), 0.066, False)
    assert abs(p_back.x - 500.0) < 10.0

    # Two-frame confirmed ballistic saccade snaps immediately to landing midpoint
    tf.update(Point(1100.0, 400.0), 0.100, False)
    p_sacc, s_sacc = tf.update(Point(1110.0, 400.0), 0.133, False)
    assert s_sacc == EyeMotionState.SACCADE
    assert abs(p_sacc.x - 1105.0) < 1.0

    # Blink freezes gaze
    p_blink, s_blink = tf.update(Point(100.0, 100.0), 0.166, True)
    assert s_blink == EyeMotionState.BLINK
    assert abs(p_blink.x - 1105.0) < 1.0

    # Reading sweep detection (left-to-right horizontal progression)
    tf.reset()
    state = EyeMotionState.FIXATION
    for i in range(12):
        _, state = tf.update(Point(300.0 + i * 28.0, 400.0 + (i % 2) * 2.0), i * 0.08, False)
    assert state == EyeMotionState.READING_SWEEP


def test_bayesian_fusion_blank_space_pull_cap_hysteresis_and_cycling():
    fusion = BayesianGazeFusion()
    btn_a = ScreenTarget("btn-a", ScreenTargetKind.BUTTON, Rect(400.0, 300.0, 90.0, 32.0), "Browser", "ButtonControl", "Submit", 1.35)
    btn_b = ScreenTarget("btn-b", ScreenTargetKind.BUTTON, Rect(510.0, 300.0, 90.0, 32.0), "Browser", "ButtonControl", "Cancel", 1.35)

    # Blank space far from any button -> zero hallucinated snap
    blank = fusion.fuse(Point(1200.0, 800.0), 45.0, 45.0, EyeMotionState.FIXATION, True, [btn_a, btn_b], None, False, timestamp=0.1)
    assert blank.snapped_target is None

    # Gaze near Submit snaps cleanly and stays within max_pull_sigma
    snapped = fusion.fuse(Point(450.0, 315.0), 45.0, 45.0, EyeMotionState.FIXATION, True, [btn_a, btn_b], None, False, timestamp=0.2)
    assert snapped.snapped_target is not None
    assert snapped.snapped_target.id == "btn-a"
    pull_mahal = math.hypot((snapped.fused_point.x - 450.0) / 45.0, (snapped.fused_point.y - 315.0) / 45.0)
    assert pull_mahal <= fusion.max_pull_sigma + 1e-6

    # Candidate cycling (Alt+C) advances cleanly to Cancel
    cycled = fusion.fuse(
        Point(480.0, 315.0), 55.0, 55.0, EyeMotionState.FIXATION, True, [btn_a, btn_b], None, False,
        candidate_cycle_offset=1, timestamp=0.25,
    )
    assert cycled.snapped_target is not None
    assert cycled.snapped_target.id == "btn-b"


def test_agent_gaze_context_and_role_mappings():
    assert friendly_role_name("ButtonControl") == "Button"
    assert friendly_role_name("push button") == "Button"
    assert friendly_role_name("page tab") == "Tab"
    assert friendly_role_name("AXLink") == "Link"
    assert "USER EYES" in SKYDIVE_CUSTOM_INSTRUCTIONS

    tracker = AgentGazeContextTracker()
    btn = ScreenTarget("b1", ScreenTargetKind.BUTTON, Rect(100, 100, 80, 30), "Chrome", "ButtonControl", "Send")
    ctx = tracker.update(
        FusedGazeState(1.0, Point(140, 115), Point(140, 115), 35, 35, EyeMotionState.FIXATION, btn, snap_confidence=0.9, is_calibrated=True),
        now=1.0,
    )
    ctx = tracker.update(
        FusedGazeState(1.5, Point(140, 115), Point(140, 115), 35, 35, EyeMotionState.FIXATION, btn, snap_confidence=0.9, is_calibrated=True),
        now=1.5,
    )
    assert ctx.current_fixation is not None
    assert abs(ctx.current_fixation.dwell_seconds - 0.5) < 1e-6

    pinned = tracker.toggle_pin(1.6)
    assert pinned is not None
    assert "Send" in pinned.compact_label
    assert tracker.toggle_pin(1.7) is None


def test_websocket_stream_server_schema_parity():
    # Pick a free ephemeral localhost port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = GazeStreamServer(port=port)
    server.start()
    try:
        async def _check_client() -> dict:
            import websockets

            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                # Give server loop a beat to register client
                await asyncio.sleep(0.05)
                btn = ScreenTarget("t1", ScreenTargetKind.BUTTON, Rect(10, 20, 80, 30), "VSCode", "ButtonControl", "Run")
                snap = TelemetrySnapshot(
                    viewing_distance_cm=58.0,
                    head_pose=HeadPose(yaw=0.1, pitch=-0.05, roll=0.02, estimated_distance_cm=58.0),
                    fused=FusedGazeState(
                        timestamp=42.0,
                        filtered_raw_point=Point(50.0, 35.0),
                        fused_point=Point(50.0, 35.0),
                        sigma_x=30.0,
                        sigma_y=32.0,
                        motion_state=EyeMotionState.FIXATION,
                        snapped_target=btn,
                        snap_confidence=0.88,
                        is_calibrated=True,
                    ),
                    is_face_detected=True,
                )
                server.broadcast(snap, skydive_mode_enabled=True)
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                return json.loads(msg)

        payload = asyncio.run(_check_client())
        assert payload["isCalibrated"] is True
        assert payload["isFaceDetected"] is True
        assert payload["skydiveModeEnabled"] is True
        assert payload["snappedTarget"]["title"] == "Run"
        assert payload["snappedTarget"]["appName"] == "VSCode"
        assert abs(payload["fusedX"] - 50.0) < 1e-6
    finally:
        server.stop()


def test_screen_saliency_motion_centroid_and_exclusion_mask():
    analyzer = ScreenSaliencyAnalyzer()
    disp = DisplayMetrics(frame_top_left=Rect(0, 0, 1600, 1000))
    analyzer.update_display_metrics(disp)

    # Frame 1: dark with bright quadrant on right
    f1 = np.zeros((200, 320, 4), dtype=np.uint8)
    f1[:, 200:300, :3] = 240
    analyzer.analyze_bgra(f1)
    assert analyzer.latest_brightness_centroid().x > 0.65
    assert any(t.kind == ScreenTargetKind.VISUAL_SALIENCY_PEAK for t in analyzer.latest_saliency_targets())

    # Frame 2: bright flash in top-left -> motion transient detected
    f2 = f1.copy()
    f2[10:60, 10:60, :3] = 250
    analyzer.analyze_bgra(f2)
    assert any(t.kind == ScreenTargetKind.MOTION_TRANSIENT for t in analyzer.latest_saliency_targets())

    # Frame 3 with exclusion mask covering bottom-left: flash inside excluded region must NOT trigger motion!
    analyzer.set_exclusion_norm_rects([Rect(0.0, 0.70, 0.30, 0.30)])
    f3 = f2.copy()
    f3[150:190, 10:70, :3] = 255
    analyzer.analyze_bgra(f3)
    for t in analyzer.latest_saliency_targets():
        if t.kind == ScreenTargetKind.MOTION_TRANSIENT:
            assert not (t.frame.x < 400 and t.frame.y > 700)


def test_windows_and_linux_os_helpers():
    # xrandr parser (Linux multi-monitor)
    sample_xrandr = """Screen 0: minimum 320 x 200, current 4480 x 1600, maximum 16384 x 16384
eDP-1 connected primary 2560x1600+0+0 (normal left inverted right x axis y axis) 302mm x 189mm
DP-1 connected 1920x1080+2560+0 (normal left inverted right x axis y axis) 527mm x 296mm
HDMI-1 disconnected (normal left inverted right x axis y axis)
"""
    displays = display_utils.parse_xrandr_output(sample_xrandr, scale_hint=1.5)
    assert len(displays) == 2
    assert "Primary" in displays[0].name
    assert displays[0].physical_width_mm == 302.0
    assert abs(displays[0].frame_top_left.width - (2560.0 / 1.5)) < 1e-4

    # DPI physical <-> local DIP round-trip
    local_pt = Point(600.0, 400.0)
    phys = display_utils.local_dip_to_physical(local_pt, displays[0])
    back = display_utils.physical_to_local_dip(phys, displays[0])
    assert abs(back.x - local_pt.x) < 1e-6 and abs(back.y - local_pt.y) < 1e-6

    # Windows UIA occlusion & classification
    win_front = VisibleWindow(hwnd=1, pid=100, bounds_physical=Rect(0, 0, 500, 500), class_name="Chrome_WidgetWin_1")
    win_back = VisibleWindow(hwnd=2, pid=200, bounds_physical=Rect(0, 0, 1000, 1000), class_name="Notepad")
    filtered = filter_app_windows([win_front, win_back], displays[0])
    assert len(filtered) == 2
    assert is_target_occluded(Point(200, 200), "Notepad", "ButtonControl", 200, filtered)
    assert not is_target_occluded(Point(200, 200), "Chrome", "ButtonControl", 100, filtered)
    assert not is_target_occluded(Point(200, 200), "Taskbar", "ButtonControl", 999, filtered)
    assert visible_area_fraction(Rect(0, 0, 100, 100), Rect(50, 0, 100, 100)) == pytest.approx(0.5)
    assert classify_control_type(UIA_BUTTON)[0] == ScreenTargetKind.BUTTON
    assert classify_control_type(UIA_HYPERLINK)[0] == ScreenTargetKind.LINK
    assert classify_control_type(UIA_TEXT, allow_text=False) is None

    # Linux AT-SPI2 role classification
    assert classify_atspi_role("push button")[0] == ScreenTargetKind.BUTTON
    assert classify_atspi_role("page tab")[0] == ScreenTargetKind.TAB
    assert classify_atspi_role("text", allow_text=False) is None

    # Synthetic / injected event filtering (Skydive Mode)
    assert should_ignore_injected_event(0, SIGHTLINE_EXTRA_INFO, filter_all_external_synthetic=False)
    assert should_ignore_injected_event(LLMHF_INJECTED, 0, filter_all_external_synthetic=True)
    assert not should_ignore_injected_event(LLMHF_INJECTED, 0, filter_all_external_synthetic=False)
    assert should_ignore_injected_event(LLKHF_INJECTED, 0, filter_all_external_synthetic=True, is_keyboard=True)

    # Pre-click gaze observation lookup & mid-saccade rejection
    mon = ImplicitCalibrationMonitor()
    base_t = time.monotonic()
    for i in range(6):
        obs = _make_v6_obs(0.5, 0.5, t=base_t + i * 0.03)
        mon._ring_buffer.append((base_t - 0.24 + i * 0.03, obs))
    found = mon.lookup_pre_click_observation(base_t)
    assert found is not None
