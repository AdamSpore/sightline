"""3-model ONNX Runtime neural gaze ensemble (DirectML GPU/NPU + automatic CPU fallback).

Exact 1:1 port of macOS `CoreMLGazeRunner.swift`:
1. `SightlineLaptopGaze.onnx`: MPIIFaceGaze resnet_simple with built-in batch=2 Flip-TTA (224x224).
2. `SightlineGazeTR.onnx`:     GazeTR-Hybrid ResNet-18 + 6-layer Transformer with Flip-TTA (224x224).
3. `SightlineEyeGaze.onnx`:    MPIIGaze resnet_preact binocular [2, 1, 36, 60] eye-crop CNN.

Uses Zhang/Sugano 3D perspective normalization, inverse 3D gaze de-rotation, physics-based 3D gaze-ray
screen projection, live Flip-TTA + inter-model + binocular epistemic uncertainty, and 3-frame median guard.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from . import perspective_normalizer as pn
from .model_manager import resolve_model_path
from .models import NeuralGazeOutput, Point, Rect


class ONNXGazeRunnerError(RuntimeError):
    pass


def select_execution_providers() -> tuple[list[str], str]:
    available = ort.get_available_providers()
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"], "DirectML GPU"
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "CUDA GPU"
    if "ROCMExecutionProvider" in available:
        return ["ROCMExecutionProvider", "CPUExecutionProvider"], "ROCm GPU"
    if "OpenVINOExecutionProvider" in available:
        return ["OpenVINOExecutionProvider", "CPUExecutionProvider"], "OpenVINO"
    if "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"], "CoreML"
    return ["CPUExecutionProvider"], "CPU"


def _create_session(model_path: Path, providers: list[str]) -> tuple[ort.InferenceSession, str]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # DirectML prefers sequential execution and disabled mem_pattern for optimal stability.
    if providers and providers[0] == "DmlExecutionProvider":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    else:
        opts.intra_op_num_threads = max(1, min(4, (os_cpu_count() or 4) // 2))
    try:
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    except Exception:
        opts_cpu = ort.SessionOptions()
        opts_cpu.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(model_path), sess_options=opts_cpu, providers=["CPUExecutionProvider"])
    active = sess.get_providers()
    if "DmlExecutionProvider" in active:
        tag = "DirectML"
    elif "CUDAExecutionProvider" in active:
        tag = "CUDA"
    elif "ROCMExecutionProvider" in active:
        tag = "ROCm"
    elif "OpenVINOExecutionProvider" in active:
        tag = "OpenVINO"
    elif "CoreMLExecutionProvider" in active:
        tag = "CoreML"
    else:
        tag = "CPU"
    return sess, tag


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 4


class ONNXGazeRunner:
    def __init__(
        self,
        models_dir: Optional[Path] = None,
        face_model_path: Optional[Path] = None,
        gaze_tr_model_path: Optional[Path] = None,
        eye_model_path: Optional[Path] = None,
        providers: Optional[list[str]] = None,
    ) -> None:
        self._state_lock = threading.Lock()
        self._inference_lock = threading.Lock()

        chosen_providers, _ = (
            (providers, "Custom") if providers is not None else select_execution_providers()
        )

        resolved_face = face_model_path or resolve_model_path("SightlineLaptopGaze.onnx", extra_dir=models_dir)
        if resolved_face is None or not resolved_face.is_file():
            raise ONNXGazeRunnerError(
                "SightlineLaptopGaze.onnx not found. Run setup_windows.ps1 / setup_linux.sh or click Download Models."
            )

        self._face_sess, self._provider_tag = _create_session(resolved_face, chosen_providers)

        resolved_tr = gaze_tr_model_path or resolve_model_path("SightlineGazeTR.onnx", extra_dir=models_dir)
        self._tr_sess: Optional[ort.InferenceSession] = None
        if resolved_tr is not None and resolved_tr.is_file():
            try:
                self._tr_sess, _ = _create_session(resolved_tr, chosen_providers)
            except Exception:
                self._tr_sess = None

        resolved_eye = eye_model_path or resolve_model_path("SightlineEyeGaze.onnx", extra_dir=models_dir)
        self._eye_sess: Optional[ort.InferenceSession] = None
        if resolved_eye is not None and resolved_eye.is_file():
            try:
                self._eye_sess, _ = _create_session(resolved_eye, chosen_providers)
            except Exception:
                self._eye_sess = None

        if self._tr_sess is not None and self._eye_sess is not None:
            self.active_backend_name = f"GazeTR + MPIIFaceGaze + EyeCNN (Flip-TTA {self._provider_tag})"
        elif self._tr_sess is not None:
            self.active_backend_name = f"GazeTR + MPIIFaceGaze (Flip-TTA {self._provider_tag})"
        elif self._eye_sess is not None:
            self.active_backend_name = f"MPIIFaceGaze + EyeCNN ({self._provider_tag})"
        else:
            self.active_backend_name = f"MPIIFaceGaze ({self._provider_tag})"

        # Stabilized face-center & metric depth state
        self._smooth_cx: Optional[float] = None
        self._smooth_cy: Optional[float] = None
        self._smooth_side: Optional[float] = None
        self._smooth_depth_mm: Optional[float] = None

        # 3-frame median spike filters
        self._recent_yaw: list[float] = []
        self._recent_pitch: list[float] = []
        self._recent_eye_yaw: list[float] = []
        self._recent_eye_pitch: list[float] = []
        self._recent_tr_yaw: list[float] = []
        self._recent_tr_pitch: list[float] = []

    @property
    def has_transformer_model(self) -> bool:
        return self._tr_sess is not None

    @property
    def has_eye_model(self) -> bool:
        return self._eye_sess is not None

    def reset_temporal_state(self) -> None:
        with self._state_lock:
            self._smooth_cx = None
            self._smooth_cy = None
            self._smooth_side = None
            self._smooth_depth_mm = None
            self._recent_yaw.clear()
            self._recent_pitch.clear()
            self._recent_eye_yaw.clear()
            self._recent_eye_pitch.clear()
            self._recent_tr_yaw.clear()
            self._recent_tr_pitch.clear()

    def reset_neural_median(self) -> None:
        with self._state_lock:
            self._recent_yaw.clear()
            self._recent_pitch.clear()
            self._recent_eye_yaw.clear()
            self._recent_eye_pitch.clear()
            self._recent_tr_yaw.clear()
            self._recent_tr_pitch.clear()

    def predict(
        self,
        frame_bgr: np.ndarray,
        face_bbox_norm_top_left: Rect,
        eye_mid_top_left_px: Optional[Point] = None,
        inter_ocular_px: Optional[float] = None,
        v_axis_top_left: Point = Point(0.0, 1.0),
        head_yaw_rad: float = 0.0,
        head_pitch_rad: float = 0.0,
        head_roll_rad: float = 0.0,
        horizontal_fov_degrees: float = 70.0,
        viewing_distance_cm: float = 60.0,
        right_eye_gray_60x36_mirrored: Optional[np.ndarray] = None,
        left_eye_gray_60x36: Optional[np.ndarray] = None,
        right_eye_weight: float = 0.5,
        left_eye_weight: float = 0.5,
        right_eye_virtual_rotation: Optional[np.ndarray] = None,
        left_eye_virtual_rotation: Optional[np.ndarray] = None,
    ) -> NeuralGazeOutput:
        t0 = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]

        is_landmark_anchored = (
            eye_mid_top_left_px is not None
            and inter_ocular_px is not None
            and inter_ocular_px >= 16.0
        )
        if is_landmark_anchored and eye_mid_top_left_px is not None and inter_ocular_px is not None:
            raw_side = min(float(min(img_w, img_h)), max(32.0, inter_ocular_px * 2.24))
            raw_cx = eye_mid_top_left_px.x + v_axis_top_left.x * (inter_ocular_px * 0.33)
            raw_cy = eye_mid_top_left_px.y + v_axis_top_left.y * (inter_ocular_px * 0.33)
        else:
            raw_side = min(
                float(min(img_w, img_h)),
                max(face_bbox_norm_top_left.width * img_w, face_bbox_norm_top_left.height * img_h) * 0.92,
            )
            raw_cx = face_bbox_norm_top_left.mid_x * img_w
            raw_cy = face_bbox_norm_top_left.mid_y * img_h

        if not (math.isfinite(raw_cx) and math.isfinite(raw_cy) and math.isfinite(raw_side) and raw_side > 16.0):
            return NeuralGazeOutput(backend_label=self.active_backend_name)

        raw_depth_mm = max(250.0, min(1300.0, (viewing_distance_cm if math.isfinite(viewing_distance_cm) else 60.0) * 10.0))

        with self._state_lock:
            if (
                self._smooth_cx is None
                or self._smooth_cy is None
                or self._smooth_side is None
                or self._smooth_depth_mm is None
            ):
                self._smooth_cx = raw_cx
                self._smooth_cy = raw_cy
                self._smooth_side = raw_side
                self._smooth_depth_mm = raw_depth_mm
            else:
                shift = math.hypot(raw_cx - self._smooth_cx, raw_cy - self._smooth_cy)
                size_diff = abs(raw_side - self._smooth_side)
                if shift > max(img_w, img_h) * 0.22:
                    self._smooth_cx = raw_cx
                    self._smooth_cy = raw_cy
                    self._smooth_side = raw_side
                    self._smooth_depth_mm = raw_depth_mm
                else:
                    pos_alpha = (
                        (0.35 if shift < self._smooth_side * 0.012 else 0.75)
                        if is_landmark_anchored
                        else (0.12 if shift < self._smooth_side * 0.022 else 0.42)
                    )
                    size_alpha = (
                        (0.22 if size_diff < self._smooth_side * 0.018 else 0.55)
                        if is_landmark_anchored
                        else (0.10 if size_diff < self._smooth_side * 0.025 else 0.35)
                    )
                    self._smooth_cx += pos_alpha * (raw_cx - self._smooth_cx)
                    self._smooth_cy += pos_alpha * (raw_cy - self._smooth_cy)
                    self._smooth_side += size_alpha * (raw_side - self._smooth_side)
                    self._smooth_depth_mm += size_alpha * (raw_depth_mm - self._smooth_depth_mm)
            cx = self._smooth_cx
            cy = self._smooth_cy
            side = self._smooth_side
            depth_mm = self._smooth_depth_mm

        norm = (
            pn.compute_normalization(
                image_width=float(img_w),
                image_height=float(img_h),
                horizontal_fov_degrees=horizontal_fov_degrees,
                target_pixel_top_left=Point(cx, cy),
                depth_mm=depth_mm,
                head_yaw_rad=head_yaw_rad,
                head_roll_rad=head_roll_rad,
                roi_width=224.0,
                roi_height=224.0,
                focal_norm=960.0,
                distance_norm_mm=600.0,
            )
            if is_landmark_anchored
            else None
        )

        rgb01: Optional[np.ndarray] = None
        if norm is not None:
            rgb01 = pn.warp_to_rgb(frame_bgr, norm.homography, 224, 224)
        if rgb01 is None:
            rgb01 = self._fallback_crop_rgb01(frame_bgr, cx, cy, side, head_roll_rad)

        nchw = np.ascontiguousarray(np.transpose(rgb01, (2, 0, 1))[None, :, :, :], dtype=np.float32)

        with self._inference_lock:
            face_yaw_raw, face_pitch_raw, face_embed, face_flip_y, face_flip_p = self._run_face_locked(nchw)
            tr_res = self._run_gazetr_locked(nchw)

        face_yaw_cam = face_yaw_raw
        face_pitch_cam = face_pitch_raw
        ray_x_cm = 0.0
        ray_y_cm = 0.0

        tr_yaw_cam = face_yaw_raw
        tr_pitch_cam = face_pitch_raw
        tr_ray_x_cm = 0.0
        tr_ray_y_cm = 0.0
        tr_embed: tuple[float, ...] = (0.0,) * 8
        has_tr = tr_res is not None

        if norm is not None:
            face_yaw_cam, face_pitch_cam, face_ray = pn.denormalize_gaze(
                face_yaw_raw, face_pitch_raw, norm.virtual_rotation
            )
            ray_x_cm, ray_y_cm = pn.project_gaze_ray_to_screen_cm(norm.target_center_3d_mm, face_ray)

            if tr_res is not None:
                tr_yaw_cam, tr_pitch_cam, tr_ray = pn.denormalize_gaze(
                    tr_res[0], tr_res[1], norm.virtual_rotation
                )
                tr_embed = tr_res[4]
                tr_ray_x_cm, tr_ray_y_cm = pn.project_gaze_ray_to_screen_cm(norm.target_center_3d_mm, tr_ray)
            else:
                tr_yaw_cam = face_yaw_cam
                tr_pitch_cam = face_pitch_cam
                tr_ray_x_cm = ray_x_cm
                tr_ray_y_cm = ray_y_cm
        elif tr_res is not None:
            tr_yaw_cam = tr_res[0]
            tr_pitch_cam = tr_res[1]
            tr_embed = tr_res[4]

        yaw_std = 4.0
        pitch_std = 4.2
        if face_flip_y > 0.0 or face_flip_p > 0.0:
            yaw_std = 0.65 * yaw_std + 0.35 * max(1.8, face_flip_y * 1.1)
            pitch_std = 0.65 * pitch_std + 0.35 * max(1.8, face_flip_p * 1.1)
        if tr_res is not None:
            inter_yaw = abs(face_yaw_cam - tr_yaw_cam)
            inter_pitch = abs(face_pitch_cam - tr_pitch_cam)
            yaw_std = 0.60 * yaw_std + 0.20 * max(1.8, tr_res[2]) + 0.20 * min(16.0, inter_yaw)
            pitch_std = 0.60 * pitch_std + 0.20 * max(1.8, tr_res[3]) + 0.20 * min(16.0, inter_pitch)

        eye_yaw = face_yaw_cam
        eye_pitch = face_pitch_cam
        eye_embed: tuple[float, ...] = (0.0,) * 6
        if (
            self._eye_sess is not None
            and right_eye_gray_60x36_mirrored is not None
            and left_eye_gray_60x36 is not None
        ):
            eye_res = self.predict_binocular_eye_patches(
                right_eye_mirrored=right_eye_gray_60x36_mirrored,
                left_eye=left_eye_gray_60x36,
                head_pitch_rad=head_pitch_rad,
                head_yaw_rad=head_yaw_rad,
                right_eye_weight=right_eye_weight,
                left_eye_weight=left_eye_weight,
                right_eye_virtual_rotation=right_eye_virtual_rotation,
                left_eye_virtual_rotation=left_eye_virtual_rotation,
            )
            if eye_res is not None:
                eye_yaw, eye_pitch, dis_y, dis_p, eye_embed = eye_res
                yaw_std = max(2.0, min(18.0, 0.65 * yaw_std + 0.35 * dis_y))
                pitch_std = max(2.0, min(18.0, 0.65 * pitch_std + 0.35 * dis_p))

        with self._state_lock:
            def push_med(buf: list[float], val: float) -> float:
                if math.isfinite(val):
                    buf.append(val)
                if len(buf) > 3:
                    del buf[0]
                if not buf:
                    return 0.0
                s = sorted(buf)
                return s[len(s) // 2]

            med_yaw = push_med(self._recent_yaw, face_yaw_cam)
            med_pitch = push_med(self._recent_pitch, face_pitch_cam)
            med_eye_yaw = push_med(self._recent_eye_yaw, eye_yaw)
            med_eye_pitch = push_med(self._recent_eye_pitch, eye_pitch)
            med_tr_yaw = push_med(self._recent_tr_yaw, tr_yaw_cam)
            med_tr_pitch = push_med(self._recent_tr_pitch, tr_pitch_cam)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return NeuralGazeOutput(
            yaw_deg=med_yaw,
            pitch_deg=med_pitch,
            eye_yaw_deg=med_eye_yaw,
            eye_pitch_deg=med_eye_pitch,
            tr_yaw_deg=med_tr_yaw,
            tr_pitch_deg=med_tr_pitch,
            ray_screen_x_cm=ray_x_cm,
            ray_screen_y_cm=ray_y_cm,
            tr_ray_screen_x_cm=tr_ray_x_cm,
            tr_ray_screen_y_cm=tr_ray_y_cm,
            has_transformer_model=has_tr,
            yaw_std_deg=yaw_std,
            pitch_std_deg=pitch_std,
            embedding=face_embed,
            eye_embedding=eye_embed,
            tr_embedding=tr_embed,
            inference_ms=total_ms,
            backend_label=self.active_backend_name,
        )

    def predict_binocular_eye_patches(
        self,
        right_eye_mirrored: np.ndarray,
        left_eye: np.ndarray,
        head_pitch_rad: float,
        head_yaw_rad: float,
        right_eye_weight: float = 0.5,
        left_eye_weight: float = 0.5,
        right_eye_virtual_rotation: Optional[np.ndarray] = None,
        left_eye_virtual_rotation: Optional[np.ndarray] = None,
    ) -> Optional[tuple[float, float, float, float, tuple[float, ...]]]:
        if self._eye_sess is None:
            return None
        r_arr = np.asarray(right_eye_mirrored, dtype=np.float32).reshape(1, 36, 60)
        l_arr = np.asarray(left_eye, dtype=np.float32).reshape(1, 36, 60)
        eye_batch = np.ascontiguousarray(np.stack([r_arr, l_arr], axis=0), dtype=np.float32)  # [2, 1, 36, 60]
        safe_p = float(head_pitch_rad) if math.isfinite(head_pitch_rad) else 0.0
        safe_y = float(head_yaw_rad) if math.isfinite(head_yaw_rad) else 0.0
        poses = np.array([[safe_p, -safe_y], [safe_p, safe_y]], dtype=np.float32)

        with self._inference_lock:
            out_gaze, out_embed = self._eye_sess.run(
                ["eye_gaze", "eye_embed"],
                {"eye_images": eye_batch, "head_poses": poses},
            )

        raw_r_yaw = -float(out_gaze[0, 0])
        raw_r_pitch = float(out_gaze[0, 1])
        raw_l_yaw = float(out_gaze[1, 0])
        raw_l_pitch = float(out_gaze[1, 1])
        if not all(math.isfinite(v) for v in (raw_r_yaw, raw_r_pitch, raw_l_yaw, raw_l_pitch)):
            return None

        if right_eye_virtual_rotation is not None:
            raw_r_yaw, raw_r_pitch, _ = pn.denormalize_gaze(raw_r_yaw, raw_r_pitch, right_eye_virtual_rotation)
        if left_eye_virtual_rotation is not None:
            raw_l_yaw, raw_l_pitch, _ = pn.denormalize_gaze(raw_l_yaw, raw_l_pitch, left_eye_virtual_rotation)

        safe_rw = right_eye_weight if (math.isfinite(right_eye_weight) and right_eye_weight > 0.0) else 0.5
        safe_lw = left_eye_weight if (math.isfinite(left_eye_weight) and left_eye_weight > 0.0) else 0.5
        w_r = max(0.15, min(0.85, safe_rw / max(1e-6, safe_rw + safe_lw)))
        w_l = 1.0 - w_r

        avg_yaw = max(-90.0, min(90.0, w_r * raw_r_yaw + w_l * raw_l_yaw))
        avg_pitch = max(-90.0, min(90.0, w_r * raw_r_pitch + w_l * raw_l_pitch))
        dis_y = abs(raw_r_yaw - raw_l_yaw)
        dis_p = abs(raw_r_pitch - raw_l_pitch)
        flat_emb = out_embed.reshape(-1)
        emb = tuple(float(flat_emb[i]) if math.isfinite(float(flat_emb[i])) else 0.0 for i in range(6))
        return avg_yaw, avg_pitch, dis_y, dis_p, emb

    def predict_raw_rgb_nchw(self, nchw: np.ndarray) -> NeuralGazeOutput:
        """Direct inference on pre-formatted [1, 3, 224, 224] RGB float32 tensor (for tests & benchmarks)."""
        t0 = time.perf_counter()
        with self._inference_lock:
            fy, fp, femb, _, _ = self._run_face_locked(nchw)
            tr = self._run_gazetr_locked(nchw)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if tr is not None:
            return NeuralGazeOutput(
                yaw_deg=fy,
                pitch_deg=fp,
                eye_yaw_deg=fy,
                eye_pitch_deg=fp,
                tr_yaw_deg=tr[0],
                tr_pitch_deg=tr[1],
                has_transformer_model=True,
                yaw_std_deg=4.0,
                pitch_std_deg=4.2,
                embedding=femb,
                tr_embedding=tr[4],
                inference_ms=dt_ms,
                backend_label=self.active_backend_name,
            )
        return NeuralGazeOutput(
            yaw_deg=fy,
            pitch_deg=fp,
            eye_yaw_deg=fy,
            eye_pitch_deg=fp,
            has_transformer_model=False,
            yaw_std_deg=4.0,
            pitch_std_deg=4.2,
            embedding=femb,
            inference_ms=dt_ms,
            backend_label=self.active_backend_name,
        )

    def _run_face_locked(
        self, nchw: np.ndarray
    ) -> tuple[float, float, tuple[float, ...], float, float]:
        ang, emb, flip = self._face_sess.run(
            ["gaze_angles", "gaze_embed", "flip_diff"],
            {"face_image": nchw},
        )
        raw_y = float(ang[0, 0])
        raw_p = float(ang[0, 1])
        yaw_deg = max(-90.0, min(90.0, raw_y)) if math.isfinite(raw_y) else 0.0
        pitch_deg = max(-90.0, min(90.0, raw_p)) if math.isfinite(raw_p) else 0.0
        fy = float(flip[0, 0])
        fp = float(flip[0, 1])
        flip_y = max(0.0, min(45.0, fy)) if math.isfinite(fy) else 0.0
        flip_p = max(0.0, min(45.0, fp)) if math.isfinite(fp) else 0.0
        flat_e = emb.reshape(-1)
        embed = tuple(float(flat_e[i]) if math.isfinite(float(flat_e[i])) else 0.0 for i in range(6))
        return yaw_deg, pitch_deg, embed, flip_y, flip_p

    def _run_gazetr_locked(
        self, nchw: np.ndarray
    ) -> Optional[tuple[float, float, float, float, tuple[float, ...]]]:
        if self._tr_sess is None:
            return None
        try:
            ang, emb, flip = self._tr_sess.run(
                ["gaze_angles", "cls_embed", "flip_diff"],
                {"face_image": nchw},
            )
        except Exception:
            return None
        raw_y = float(ang[0, 0])
        raw_p = float(ang[0, 1])
        if not (math.isfinite(raw_y) and math.isfinite(raw_p)):
            return None
        yaw_deg = max(-90.0, min(90.0, raw_y))
        pitch_deg = max(-90.0, min(90.0, raw_p))
        fy = float(flip[0, 0])
        fp = float(flip[0, 1])
        flip_y = max(0.0, min(45.0, fy)) if math.isfinite(fy) else 0.0
        flip_p = max(0.0, min(45.0, fp)) if math.isfinite(fp) else 0.0
        flat_e = emb.reshape(-1)
        embed = tuple(float(flat_e[i]) if math.isfinite(float(flat_e[i])) else 0.0 for i in range(8))
        return yaw_deg, pitch_deg, flip_y, flip_p, embed

    @staticmethod
    def _fallback_crop_rgb01(
        frame_bgr: np.ndarray,
        cx: float,
        cy: float,
        side: float,
        head_roll_rad: float,
    ) -> np.ndarray:
        img_h, img_w = frame_bgr.shape[:2]
        src = frame_bgr
        if math.isfinite(head_roll_rad) and 0.015 < abs(head_roll_rad) < 0.55:
            rot_mat = cv2.getRotationMatrix2D((cx, cy), head_roll_rad * 180.0 / math.pi, 1.0)
            src = cv2.warpAffine(frame_bgr, rot_mat, (img_w, img_h), borderMode=cv2.BORDER_REPLICATE)
        half = side * 0.5
        x0 = max(0, int(round(cx - half)))
        y0 = max(0, int(round(cy - half)))
        x1 = min(img_w, max(x0 + 4, int(round(cx + half))))
        y1 = min(img_h, max(y0 + 4, int(round(cy + half))))
        crop = cv2.resize(src[y0:y1, x0:x1], (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return rgb.astype(np.float32) * (1.0 / 255.0)
