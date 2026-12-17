"""Combines MediaPipe FaceLandmarker (478 3D landmarks, 10 iris landmarks, 4x4 6DoF head pose),
EyePatchAnalyzer (sub-pixel Timm-Barth iris + HiFiGaze corneal glint + EAR), and ONNXGazeRunner
(3D perspective-normalized GazeTR-Hybrid + MPIIFaceGaze + MPIIGaze EyeCNN).

Exact geometric parity with macOS `VisionPipeline.swift`.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import eye_patch_analyzer as epa
from . import perspective_normalizer as pn
from .model_manager import resolve_model_path
from .models import EyePatchFeatures, GazeObservation, HeadPose, NeuralGazeOutput, Point, Rect
from .onnx_gaze_runner import ONNXGazeRunner

# MediaPipe canonical 478-point Face Landmarker indices:
# Subject's right eye (image-LEFT when user faces webcam)
_RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_RIGHT_IRIS_CENTER = 468
# Subject's left eye (image-RIGHT when user faces webcam)
_LEFT_EYE_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
_LEFT_IRIS_CENTER = 473
_NOSE_TIP = 1
_MOUTH_ANCHORS = (13, 14, 61, 291)


class VisionPipeline:
    def __init__(
        self,
        gaze_runner: Optional[ONNXGazeRunner] = None,
        landmarker_model_path: Optional[Path] = None,
        models_dir: Optional[Path] = None,
    ) -> None:
        self._gaze_runner = gaze_runner
        self._vision_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._horizontal_fov_degrees: float = 70.0

        self._baseline_ear: float = 0.28
        self._prev_ear: float = 0.28
        self._post_blink_hold_frames: int = 0
        self._consecutive_blink_frames: int = 0

        self._landmarker = None
        self._mp = None
        model_path = landmarker_model_path or resolve_model_path("face_landmarker.task", extra_dir=models_dir)
        if model_path is not None and model_path.is_file():
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                    output_facial_transformation_matrixes=True,
                )
                self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                self._mp = mp
            except Exception:
                self._landmarker = None

    @property
    def is_landmarker_ready(self) -> bool:
        return self._landmarker is not None

    @property
    def horizontal_fov_degrees(self) -> float:
        with self._state_lock:
            return self._horizontal_fov_degrees

    @horizontal_fov_degrees.setter
    def horizontal_fov_degrees(self, value: float) -> None:
        if math.isfinite(value) and 20.0 <= value <= 130.0:
            with self._state_lock:
                self._horizontal_fov_degrees = value

    def close(self) -> None:
        with self._vision_lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception:
                    pass
                self._landmarker = None

    def reset_temporal_state(self) -> None:
        with self._state_lock:
            self._baseline_ear = 0.28
            self._prev_ear = 0.28
            self._post_blink_hold_frames = 0
            self._consecutive_blink_frames = 0
        if self._gaze_runner is not None:
            self._gaze_runner.reset_temporal_state()

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        screen_brightness_centroid: Point = Point(0.5, 0.5),
    ) -> Optional[GazeObservation]:
        if frame_bgr is None or frame_bgr.ndim != 3 or self._landmarker is None or self._mp is None:
            return None

        t0 = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        with self._vision_lock:
            if self._landmarker is None:
                return None
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            if self._gaze_runner is not None:
                self._gaze_runner.reset_temporal_state()
            return None

        lms = result.face_landmarks[0]
        if len(lms) < 468:
            return None

        def lm_px(idx: int) -> Point:
            pt = lms[idx]
            return Point(float(pt.x) * img_w, float(pt.y) * img_h)

        xs_all = [float(p.x) for p in lms[:468]]
        ys_all = [float(p.y) for p in lms[:468]]
        min_nx, max_nx = max(0.0, min(xs_all)), min(1.0, max(xs_all))
        min_ny, max_ny = max(0.0, min(ys_all)), min(1.0, max(ys_all))
        bbox_norm = Rect(min_nx, min_ny, max(1e-4, max_nx - min_nx), max(1e-4, max_ny - min_ny))

        # Extract eye contours, iris centers (if 478 landmarks available), nose tip, and mouth center.
        left_eye_px = [lm_px(i) for i in _LEFT_EYE_CONTOUR]
        right_eye_px = [lm_px(i) for i in _RIGHT_EYE_CONTOUR]
        left_pupil_px: Optional[Point] = lm_px(_LEFT_IRIS_CENTER) if len(lms) > _LEFT_IRIS_CENTER else None
        right_pupil_px: Optional[Point] = lm_px(_RIGHT_IRIS_CENTER) if len(lms) > _RIGHT_IRIS_CENTER else None
        nose_tip_px = lm_px(_NOSE_TIP)
        mouth_center_px = self._centroid([lm_px(i) for i in _MOUTH_ANCHORS])

        # Build skull-anchored, roll-invariant binocular canthal frame.
        # u_axis ALWAYS points image-left -> image-right; v_axis points down (+y).
        lc0 = self._centroid(left_eye_px)
        rc0 = self._centroid(right_eye_px)
        first_c, second_c = (lc0, rc0) if lc0.x <= rc0.x else (rc0, lc0)
        d0 = max(1.0, math.hypot(second_c.x - first_c.x, second_c.y - first_c.y))
        u0 = Point((second_c.x - first_c.x) / d0, (second_c.y - first_c.y) / d0)

        left_canthus_mid, left_canthus_width = self._canthus_geometry(left_eye_px, u0)
        right_canthus_mid, right_canthus_width = self._canthus_geometry(right_eye_px, u0)

        m_a, m_b = (
            (left_canthus_mid, right_canthus_mid)
            if left_canthus_mid.x <= right_canthus_mid.x
            else (right_canthus_mid, left_canthus_mid)
        )
        dx = m_b.x - m_a.x
        dy = m_b.y - m_a.y
        span = math.hypot(dx, dy)
        if span > 12.0:
            inter_ocular_px = span
            u_axis = Point(dx / span, dy / span)
            v_axis = Point(-u_axis.y, u_axis.x)
            eye_mid_px = Point(0.5 * (m_a.x + m_b.x), 0.5 * (m_a.y + m_b.y))
        else:
            inter_ocular_px = max(12.0, bbox_norm.width * img_w * 0.42)
            u_axis = Point(1.0, 0.0)
            v_axis = Point(0.0, 1.0)
            eye_mid_px = Point(bbox_norm.mid_x * img_w, bbox_norm.mid_y * img_h)

        rigid_eye_scale = max(12.0, inter_ocular_px * 0.30)

        # 1. Head pose (6DoF from MediaPipe 4x4 transformation matrix with geometric fallback).
        lm_roll = math.atan2(u_axis.y, u_axis.x)
        rel_nose = Point(nose_tip_px.x - eye_mid_px.x, nose_tip_px.y - eye_mid_px.y)
        nose_x = (rel_nose.x * u_axis.x + rel_nose.y * u_axis.y) / inter_ocular_px
        lm_yaw = max(-0.85, min(0.85, -math.atan(2.1 * nose_x)))
        eye_to_nose = (rel_nose.x * v_axis.x + rel_nose.y * v_axis.y) / inter_ocular_px
        nm = Point(mouth_center_px.x - nose_tip_px.x, mouth_center_px.y - nose_tip_px.y)
        nose_to_mouth = (nm.x * v_axis.x + nm.y * v_axis.y) / inter_ocular_px
        total_v = max(0.25, eye_to_nose + nose_to_mouth)
        lm_pitch = max(-0.75, min(0.75, (0.55 - (eye_to_nose / total_v)) * 2.2))

        yaw, pitch, roll = lm_yaw, lm_pitch, lm_roll
        if result.facial_transformation_matrixes:
            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            if mat.shape == (4, 4) and np.all(np.isfinite(mat)):
                R = mat[:3, :3]
                # MediaPipe OpenGL camera space: +X = image-right, +Y = image-up, +Z = toward camera.
                # Face forward normal R[:, 2] points toward camera (+Z); flip if negative.
                fwd = R[:, 2]
                if fwd[2] < 0.0:
                    fwd = -fwd
                f_len = float(np.linalg.norm(fwd))
                if f_len > 1e-6:
                    fwd = fwd / f_len
                    # User turning RIGHT shifts nose image-LEFT (-X) -> +yaw = atan2(-fwd[0], fwd[2])
                    mp_yaw = math.atan2(-float(fwd[0]), max(1e-6, float(fwd[2])))
                    # User tilting UP tilts nose +Y in OpenGL Y-up -> +pitch = asin(fwd[1])
                    mp_pitch = math.asin(max(-1.0, min(1.0, float(fwd[1]))))
                    right_v = R[:, 0]
                    # Clockwise roll in top-left image coords drops image-right (-Y in OpenGL Y-up)
                    mp_roll = math.atan2(-float(right_v[1]), float(right_v[0]))
                    if all(math.isfinite(a) for a in (mp_yaw, mp_pitch, mp_roll)):
                        yaw = max(-1.1, min(1.1, mp_yaw))
                        pitch = max(-0.9, min(0.9, mp_pitch))
                        roll = max(-0.85, min(0.85, mp_roll))

        fov = self.horizontal_fov_degrees
        inter_ocular_norm = inter_ocular_px / max(1.0, float(img_w))
        tan_half_fov = math.tan((fov * 0.5) * math.pi / 180.0)
        cos_yaw = max(0.5, math.cos(yaw))
        raw_dist_cm = (6.3 * cos_yaw / max(0.03, inter_ocular_norm)) / (2.0 * tan_half_fov)
        clamped_dist_cm = min(130.0, max(25.0, raw_dist_cm))

        head_pose = HeadPose(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            face_center_x=1.0 - bbox_norm.mid_x,  # mirrored user perspective
            face_center_y=bbox_norm.mid_y,  # top-left Y
            face_width_norm=bbox_norm.width,
            estimated_distance_cm=clamped_dist_cm,
        )

        # 2. Roll-invariant EAR + upper-eyelid descent + adaptive blink guard
        left_ear = self._roll_invariant_ear(left_eye_px, left_canthus_mid, left_canthus_width, v_axis)
        right_ear = self._roll_invariant_ear(right_eye_px, right_canthus_mid, right_canthus_width, v_axis)
        mean_ear = 0.5 * (left_ear + right_ear)
        left_upper_lid = self._upper_lid_relative_offset(left_eye_px, left_canthus_mid, rigid_eye_scale, v_axis)
        right_upper_lid = self._upper_lid_relative_offset(right_eye_px, right_canthus_mid, rigid_eye_scale, v_axis)
        mean_upper_lid = 0.5 * (left_upper_lid + right_upper_lid)

        with self._state_lock:
            adaptive_thresh = max(0.115, min(0.21, self._baseline_ear * 0.64))
            ear_delta = abs(mean_ear - self._prev_ear)
            rapid_closing = (self._prev_ear - mean_ear) > 0.045 and mean_ear < self._baseline_ear * 0.80
            raw_blink = mean_ear < adaptive_thresh or rapid_closing
            self._prev_ear = mean_ear

            if raw_blink:
                self._consecutive_blink_frames += 1
                if self._consecutive_blink_frames >= 25 and mean_ear >= 0.11 and ear_delta < 0.02:
                    self._baseline_ear = 0.85 * self._baseline_ear + 0.15 * mean_ear
                    self._post_blink_hold_frames = 0
                    is_blinking = False
                else:
                    self._post_blink_hold_frames = 2
                    is_blinking = True
            else:
                self._consecutive_blink_frames = 0
                if self._post_blink_hold_frames > 0:
                    self._post_blink_hold_frames -= 1
                    is_blinking = True
                else:
                    if 0.13 < mean_ear < 0.48 and ear_delta < 0.03:
                        self._baseline_ear = 0.96 * self._baseline_ear + 0.04 * mean_ear
                    is_blinking = False

        # 3. Skull-anchored MediaPipe iris offsets (+x = user looking RIGHT, +y = DOWN)
        left_vis_offset: Optional[Point] = None
        right_vis_offset: Optional[Point] = None
        if left_pupil_px is not None and left_canthus_width > 4.0:
            rel = Point(left_pupil_px.x - left_canthus_mid.x, left_pupil_px.y - left_canthus_mid.y)
            left_vis_offset = Point(
                -(rel.x * u_axis.x + rel.y * u_axis.y) / rigid_eye_scale,
                (rel.x * v_axis.x + rel.y * v_axis.y) / rigid_eye_scale,
            )
        if right_pupil_px is not None and right_canthus_width > 4.0:
            rel = Point(right_pupil_px.x - right_canthus_mid.x, right_pupil_px.y - right_canthus_mid.y)
            right_vis_offset = Point(
                -(rel.x * u_axis.x + rel.y * u_axis.y) / rigid_eye_scale,
                (rel.x * v_axis.x + rel.y * v_axis.y) / rigid_eye_scale,
            )
        resolved_left_vis = left_vis_offset or right_vis_offset or Point()
        resolved_right_vis = right_vis_offset or left_vis_offset or Point()

        # 4. Roll-aligned sub-pixel Timm-Barth iris + HiFiGaze corneal glint
        gray_u8 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        left_iris: Optional[Point] = None
        right_iris: Optional[Point] = None
        left_iris_conf = 0.0
        right_iris_conf = 0.0
        corneal_sum_x = 0.0
        corneal_sum_y = 0.0
        corneal_count = 0
        conf_sum = 0.0
        conf_count = 0

        if not is_blinking:
            if left_canthus_width >= 8.0:
                crop_w = min(float(img_w - 2), max(left_canthus_width * 1.45, rigid_eye_scale * 1.35))
                crop_h = min(float(img_h - 2), crop_w * (24.0 / 40.0))
                patch = epa.extract_rotated_grayscale_patch(
                    gray_u8, left_canthus_mid, crop_w, crop_h, u_axis, v_axis, 40, 24, False, False
                )
                if patch is not None:
                    res = epa.localize_iris(patch)
                    if res.confidence > 0.02:
                        du_px = (((res.iris_center.x + 0.5) / 40.0) - 0.5) * crop_w
                        dv_px = (((res.iris_center.y + 0.5) / 24.0) - 0.5) * crop_h
                        left_iris = Point(-du_px / rigid_eye_scale, dv_px / rigid_eye_scale)
                        left_iris_conf = res.confidence
                        corneal_sum_x += -res.corneal_offset.x
                        corneal_sum_y += res.corneal_offset.y
                        corneal_count += 1
                        conf_sum += res.confidence
                        conf_count += 1

            if right_canthus_width >= 8.0:
                crop_w = min(float(img_w - 2), max(right_canthus_width * 1.45, rigid_eye_scale * 1.35))
                crop_h = min(float(img_h - 2), crop_w * (24.0 / 40.0))
                patch = epa.extract_rotated_grayscale_patch(
                    gray_u8, right_canthus_mid, crop_w, crop_h, u_axis, v_axis, 40, 24, False, False
                )
                if patch is not None:
                    res = epa.localize_iris(patch)
                    if res.confidence > 0.02:
                        du_px = (((res.iris_center.x + 0.5) / 40.0) - 0.5) * crop_w
                        dv_px = (((res.iris_center.y + 0.5) / 24.0) - 0.5) * crop_h
                        right_iris = Point(-du_px / rigid_eye_scale, dv_px / rigid_eye_scale)
                        right_iris_conf = res.confidence
                        corneal_sum_x += -res.corneal_offset.x
                        corneal_sum_y += res.corneal_offset.y
                        corneal_count += 1
                        conf_sum += res.confidence
                        conf_count += 1

        resolved_left_iris = left_iris or right_iris or Point()
        resolved_right_iris = right_iris or left_iris or Point()
        avg_corneal = (
            Point(corneal_sum_x / corneal_count, corneal_sum_y / corneal_count)
            if corneal_count > 0
            else Point()
        )
        avg_conf = (conf_sum / conf_count) if conf_count > 0 else 0.0

        eye_features = EyePatchFeatures(
            left_iris_offset=resolved_left_iris,
            right_iris_offset=resolved_right_iris,
            left_vision_pupil_offset=resolved_left_vis,
            right_vision_pupil_offset=resolved_right_vis,
            corneal_reflection_offset=avg_corneal,
            left_ear=left_ear,
            right_ear=right_ear,
            upper_lid_offset=mean_upper_lid,
            is_blinking=is_blinking,
            iris_confidence=avg_conf,
        )

        # 5. Run 3D perspective-normalized ONNX gaze ensemble
        neural = NeuralGazeOutput(
            backend_label=self._gaze_runner.active_backend_name if self._gaze_runner is not None else "Geometric Mode"
        )
        if not is_blinking and self._gaze_runner is not None:
            right_eye_60x36_mirrored: Optional[np.ndarray] = None
            left_eye_60x36: Optional[np.ndarray] = None
            right_eye_virt_rot: Optional[np.ndarray] = None
            left_eye_virt_rot: Optional[np.ndarray] = None
            right_eye_weight = 0.5
            left_eye_weight = 0.5

            if left_canthus_width >= 8.0 and right_canthus_width >= 8.0:
                left_is_img_left = left_canthus_mid.x <= right_canthus_mid.x
                img_left_mid = left_canthus_mid if left_is_img_left else right_canthus_mid
                img_left_w = left_canthus_width if left_is_img_left else right_canthus_width
                img_left_ear = left_ear if left_is_img_left else right_ear
                img_left_conf = left_iris_conf if left_is_img_left else right_iris_conf

                img_right_mid = right_canthus_mid if left_is_img_left else left_canthus_mid
                img_right_w = right_canthus_width if left_is_img_left else left_canthus_width
                img_right_ear = right_ear if left_is_img_left else left_ear
                img_right_conf = right_iris_conf if left_is_img_left else left_iris_conf

                yaw_bias_l = max(0.65, min(1.35, 1.0 + 0.55 * yaw))
                yaw_bias_r = max(0.65, min(1.35, 1.0 - 0.55 * yaw))
                right_eye_weight = max(0.15, min(1.0, img_left_ear / 0.24)) * (0.65 + 0.35 * min(1.0, img_left_conf)) * yaw_bias_r
                left_eye_weight = max(0.15, min(1.0, img_right_ear / 0.24)) * (0.65 + 0.35 * min(1.0, img_right_conf)) * yaw_bias_l

                depth_mm = clamped_dist_cm * 10.0
                r_norm = pn.compute_normalization(
                    float(img_w), float(img_h), fov, img_left_mid, depth_mm, yaw, lm_roll, 60.0, 36.0
                )
                l_norm = pn.compute_normalization(
                    float(img_w), float(img_h), fov, img_right_mid, depth_mm, yaw, lm_roll, 60.0, 36.0
                )
                if r_norm is not None and l_norm is not None:
                    right_eye_60x36_mirrored = pn.warp_to_grayscale(
                        gray_u8, r_norm.homography, 60, 36, mirror_horizontally=True, apply_histogram_equalization=True
                    )
                    left_eye_60x36 = pn.warp_to_grayscale(
                        gray_u8, l_norm.homography, 60, 36, mirror_horizontally=False, apply_histogram_equalization=True
                    )
                    right_eye_virt_rot = r_norm.virtual_rotation
                    left_eye_virt_rot = l_norm.virtual_rotation
                else:
                    eye_w = max(max(img_left_w, img_right_w) * 1.25, inter_ocular_px * 0.58)
                    eye_h = eye_w * (36.0 / 60.0)
                    right_eye_60x36_mirrored = epa.extract_rotated_grayscale_patch(
                        gray_u8, img_left_mid, eye_w, eye_h, u_axis, v_axis, 60, 36, True, True
                    )
                    left_eye_60x36 = epa.extract_rotated_grayscale_patch(
                        gray_u8, img_right_mid, eye_w, eye_h, u_axis, v_axis, 60, 36, False, True
                    )

            try:
                neural = self._gaze_runner.predict(
                    frame_bgr=frame_bgr,
                    face_bbox_norm_top_left=bbox_norm,
                    eye_mid_top_left_px=eye_mid_px,
                    inter_ocular_px=inter_ocular_px,
                    v_axis_top_left=v_axis,
                    head_yaw_rad=yaw,
                    head_pitch_rad=pitch,
                    head_roll_rad=lm_roll,
                    horizontal_fov_degrees=fov,
                    viewing_distance_cm=clamped_dist_cm,
                    right_eye_gray_60x36_mirrored=right_eye_60x36_mirrored,
                    left_eye_gray_60x36=left_eye_60x36,
                    right_eye_weight=right_eye_weight,
                    left_eye_weight=left_eye_weight,
                    right_eye_virtual_rotation=right_eye_virt_rot,
                    left_eye_virtual_rotation=left_eye_virt_rot,
                )
            except Exception:
                pass
        elif is_blinking and self._gaze_runner is not None:
            self._gaze_runner.reset_neural_median()

        total_ms = (time.perf_counter() - t0) * 1000.0
        return GazeObservation(
            timestamp=timestamp,
            head_pose=head_pose,
            eye_features=eye_features,
            neural=neural,
            screen_brightness_centroid=screen_brightness_centroid,
            total_pipeline_ms=total_ms,
        )

    @staticmethod
    def _centroid(points: list[Point]) -> Point:
        if not points:
            return Point()
        inv = 1.0 / float(len(points))
        return Point(sum(p.x for p in points) * inv, sum(p.y for p in points) * inv)

    @staticmethod
    def _canthus_geometry(contour_px: list[Point], u: Point) -> tuple[Point, float]:
        if not contour_px:
            return Point(), 0.0
        min_proj = float("inf")
        max_proj = -float("inf")
        p_min = contour_px[0]
        p_max = contour_px[0]
        for p in contour_px:
            proj = p.x * u.x + p.y * u.y
            if proj < min_proj:
                min_proj = proj
                p_min = p
            if proj > max_proj:
                max_proj = proj
                p_max = p
        mid = Point(0.5 * (p_min.x + p_max.x), 0.5 * (p_min.y + p_max.y))
        w = math.hypot(p_max.x - p_min.x, p_max.y - p_min.y)
        return mid, w

    @staticmethod
    def _roll_invariant_ear(
        contour_px: list[Point],
        midpoint: Point,
        width: float,
        v_axis: Point,
    ) -> float:
        if len(contour_px) < 4 or width <= 4.0:
            return 0.28
        vs = [(p.x - midpoint.x) * v_axis.x + (p.y - midpoint.y) * v_axis.y for p in contour_px]
        h = max(vs) - min(vs)
        return max(0.02, min(0.65, h / width))

    @staticmethod
    def _upper_lid_relative_offset(
        contour_px: list[Point],
        midpoint: Point,
        rigid_scale: float,
        v_axis: Point,
    ) -> float:
        if len(contour_px) < 4 or rigid_scale <= 4.0:
            return -0.22
        min_v = min((p.x - midpoint.x) * v_axis.x + (p.y - midpoint.y) * v_axis.y for p in contour_px)
        return max(-0.65, min(0.35, min_v / rigid_scale))
