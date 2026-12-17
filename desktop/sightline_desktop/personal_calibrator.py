"""Pose-robust, low-jitter v6 personal gaze calibrator (exact 1:1 port of macOS PersonalCalibrator.swift):

1. Physical standardization floors on 6DoF head pose & position.
2. Per-dot robust MAD outlier trimming across fixed calibration targets.
3. Empirical Within-Fixation Noise-Covariance Regularization (Wiener / Errors-in-Variables Ridge).
4. Exact Leave-One-Dot-Out (Group) Cross-Validation auto-tuning independently for X & Y with nested
   Post-Ridge Affine Gain Debiasing + LODO-CV-validated monotonic vertical cubic S-curve.
5. True 3D geometric head-translation compensation + instant 1-point drift recenter (Alt+R)
   + Huber-gated MAC-Gaze time-decayed pre-click & typing-caret self-calibration.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

from .models import (
    CalibratedGaze,
    CalibrationSample,
    CalibrationSampleSource,
    DisplayMetrics,
    GazeObservation,
    HeadPose,
    EyePatchFeatures,
    NeuralGazeOutput,
    Point,
)


def default_profile_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    folder = base / "Sightline"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "calibration.json"


class PersonalCalibrator:
    CURRENT_PROFILE_VERSION = 6
    MAX_IMPLICIT_SAMPLES = 160

    def __init__(self, profile_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._io_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sightline-cal-io")
        self._profile_path = Path(profile_path) if profile_path is not None else default_profile_path()
        self._profile_generation: int = 0

        self._explicit_samples: list[CalibrationSample] = []
        self._implicit_samples: list[CalibrationSample] = []
        self._implicit_accepted_total: int = 0

        self._weights_x: np.ndarray = np.empty(0, dtype=np.float64)
        self._weights_y: np.ndarray = np.empty(0, dtype=np.float64)
        self._affine_gain_x: float = 1.0
        self._affine_bias_x: float = 0.0
        self._affine_gain_y: float = 1.0
        self._affine_bias_y: float = 0.0
        self._vertical_cubic_c2: float = 0.0
        self._vertical_cubic_c3: float = 0.0
        self._drift_offset_norm_x: float = 0.0
        self._drift_offset_norm_y: float = 0.0
        self._feat_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._feat_std: np.ndarray = np.empty(0, dtype=np.float64)
        self._pose_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._pose_var: np.ndarray = np.empty(0, dtype=np.float64)

        self._loo_rmse_x: float = 0.045
        self._loo_rmse_y: float = 0.055
        self._is_fitted: bool = False

    @property
    def loo_rmse_x(self) -> float:
        with self._lock:
            return self._loo_rmse_x

    @property
    def loo_rmse_y(self) -> float:
        with self._lock:
            return self._loo_rmse_y

    @property
    def is_fitted(self) -> bool:
        with self._lock:
            return self._is_fitted

    @property
    def explicit_count(self) -> int:
        with self._lock:
            return len(self._explicit_samples)

    @property
    def implicit_count(self) -> int:
        with self._lock:
            return len(self._implicit_samples)

    @property
    def current_drift_offset_norm(self) -> Point:
        with self._lock:
            return Point(self._drift_offset_norm_x, self._drift_offset_norm_y)

    def reset_drift_offset(self) -> None:
        with self._lock:
            self._drift_offset_norm_x = 0.0
            self._drift_offset_norm_y = 0.0

    def apply_drift_recenter(
        self,
        observation: GazeObservation,
        known_local_point: Point,
        display: DisplayMetrics,
    ) -> bool:
        if observation.eye_features.is_blinking:
            return False
        w = display.frame_top_left.width
        h = display.frame_top_left.height
        if w <= 10.0 or h <= 10.0:
            return False
        target_x = known_local_point.x / w
        target_y = known_local_point.y / h
        if not (0.0 <= target_x <= 1.0 and 0.0 <= target_y <= 1.0):
            return False

        with self._lock:
            if not self._is_fitted or self._weights_x.size == 0:
                return False
            bx, by = self._predict_normalized_base_locked(observation, display)
            if not (math.isfinite(bx) and math.isfinite(by)):
                return False
            dx = target_x - bx
            dy = target_y - by
            if math.hypot(dx, dy) > 0.28:
                return False
            self._drift_offset_norm_x = max(-0.18, min(0.18, dx))
            self._drift_offset_norm_y = max(-0.18, min(0.18, dy))
            return True

    def clear_all(self) -> None:
        with self._lock:
            self._profile_generation += 1
            gen = self._profile_generation
            self._explicit_samples.clear()
            self._implicit_samples.clear()
            self._implicit_accepted_total = 0
            self._weights_x = np.empty(0, dtype=np.float64)
            self._weights_y = np.empty(0, dtype=np.float64)
            self._affine_gain_x = 1.0
            self._affine_bias_x = 0.0
            self._affine_gain_y = 1.0
            self._affine_bias_y = 0.0
            self._vertical_cubic_c2 = 0.0
            self._vertical_cubic_c3 = 0.0
            self._drift_offset_norm_x = 0.0
            self._drift_offset_norm_y = 0.0
            self._is_fitted = False

        path = self._profile_path

        def _delete() -> None:
            with self._lock:
                still_current = self._profile_generation == gen
            if still_current:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

        self._io_executor.submit(_delete)

    def replace_explicit_samples(
        self,
        samples: list[CalibrationSample],
        keep_implicit: bool = False,
    ) -> None:
        clean = [s for s in samples if self._is_finite_sample(s)]
        with self._lock:
            self._profile_generation += 1
            self._explicit_samples = self._trim_outliers_by_dot_group(clean)
            if not keep_implicit:
                self._implicit_samples.clear()
                self._implicit_accepted_total = 0
            self._drift_offset_norm_x = 0.0
            self._drift_offset_norm_y = 0.0
            self._refit_locked()
        self.save_profile()

    def add_implicit_sample(
        self,
        observation: GazeObservation,
        target_local_point: Point,
        display: DisplayMetrics,
        source: CalibrationSampleSource = CalibrationSampleSource.IMPLICIT_CLICK,
        base_weight: float = 0.45,
        max_mahalanobis: float = 2.8,
    ) -> bool:
        if observation.eye_features.is_blinking:
            return False
        w = display.frame_top_left.width
        h = display.frame_top_left.height
        if w <= 10.0 or h <= 10.0:
            return False
        nx = target_local_point.x / w
        ny = target_local_point.y / h
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return False

        raw_feats = observation.build_feature_vector()
        raw_pose = observation.pose_vector
        if not (all(math.isfinite(x) for x in raw_feats) and all(math.isfinite(x) for x in raw_pose)):
            return False

        should_save = False
        with self._lock:
            if self._is_fitted:
                pred = self._predict_locked(observation, display)
                err_x = target_local_point.x - pred.raw_point.x
                err_y = target_local_point.y - pred.raw_point.y
                mahal = math.hypot(err_x / max(26.0, pred.sigma_x), err_y / max(26.0, pred.sigma_y))
                norm_err = math.hypot(err_x / w, err_y / h)
                if not math.isfinite(mahal) or mahal > max_mahalanobis or norm_err > 0.18:
                    return False
                added_weight = base_weight if mahal <= 1.35 else (base_weight * 1.35 / mahal)
            else:
                added_weight = 0.5

            sample = CalibrationSample(
                timestamp=observation.timestamp,
                features=raw_feats,
                pose_vector=raw_pose,
                target_norm=Point(nx, ny),
                weight=added_weight,
                source=source,
            )
            self._implicit_samples.append(sample)
            if len(self._implicit_samples) > self.MAX_IMPLICIT_SAMPLES:
                self._implicit_samples = self._implicit_samples[-self.MAX_IMPLICIT_SAMPLES :]
            self._implicit_accepted_total += 1
            self._profile_generation += 1

            if len(self._explicit_samples) >= 5 or len(self._implicit_samples) >= 12:
                total_w = sum(s.weight for s in self._explicit_samples) + sum(
                    s.weight for s in self._implicit_samples
                )
                decay = max(0.88, 1.0 - added_weight / max(5.0, total_w))
                self._drift_offset_norm_x *= decay
                self._drift_offset_norm_y *= decay
                self._refit_locked()
            should_save = (self._implicit_accepted_total % 5) == 0

        if should_save:
            self.save_profile()
        return True

    def predict(self, observation: GazeObservation, display: DisplayMetrics) -> CalibratedGaze:
        with self._lock:
            return self._predict_locked(observation, display)

    def _predict_locked(self, observation: GazeObservation, display: DisplayMetrics) -> CalibratedGaze:
        w = display.frame_top_left.width
        h = display.frame_top_left.height

        if not self._is_fitted or self._weights_x.size == 0:
            dist_cm = max(30.0, observation.head_pose.estimated_distance_cm)
            screen_w_cm = max(20.0, display.physical_width_mm / 10.0)
            screen_h_cm = max(12.0, display.physical_height_mm / 10.0)
            if observation.neural.ray_screen_x_cm != 0.0 or observation.neural.ray_screen_y_cm != 0.0:
                if observation.neural.has_transformer_model and (
                    observation.neural.tr_ray_screen_x_cm != 0.0 or observation.neural.tr_ray_screen_y_cm != 0.0
                ):
                    x_cm = 0.55 * observation.neural.ray_screen_x_cm + 0.45 * observation.neural.tr_ray_screen_x_cm
                    y_cm = 0.55 * observation.neural.ray_screen_y_cm + 0.45 * observation.neural.tr_ray_screen_y_cm
                else:
                    x_cm = observation.neural.ray_screen_x_cm
                    y_cm = observation.neural.ray_screen_y_cm
            else:
                yaw_deg = (
                    max(-60.0, min(60.0, observation.neural.yaw_deg))
                    if math.isfinite(observation.neural.yaw_deg)
                    else 0.0
                )
                pitch_deg = (
                    max(-60.0, min(60.0, observation.neural.pitch_deg))
                    if math.isfinite(observation.neural.pitch_deg)
                    else -10.0
                )
                x_cm = dist_cm * math.tan(yaw_deg * math.pi / 180.0)
                y_cm = dist_cm * math.tan(-pitch_deg * math.pi / 180.0)

            nx = min(1.05, max(-0.05, 0.5 + x_cm / screen_w_cm))
            ny = min(1.05, max(-0.05, y_cm / screen_h_cm))
            unc_pt = display.degrees_to_points(3.8, dist_cm)
            return CalibratedGaze(
                timestamp=observation.timestamp,
                raw_point=Point(nx * w, ny * h),
                sigma_x=unc_pt,
                sigma_y=unc_pt * 1.15,
                is_calibrated=False,
                confidence=0.25,
            )

        bx, by = self._predict_normalized_base_locked(observation, display)
        raw_x = bx + self._drift_offset_norm_x
        raw_y = by + self._drift_offset_norm_y
        pred_x = raw_x if math.isfinite(raw_x) else 0.5
        pred_y = raw_y if math.isfinite(raw_y) else 0.5

        pose = observation.pose_vector
        p_n = min(len(pose), self._pose_mean.size)
        pose_drift_sq = 0.0
        for i in range(p_n):
            pv = pose[i] if math.isfinite(pose[i]) else float(self._pose_mean[i])
            d = pv - float(self._pose_mean[i])
            pose_drift_sq += (d * d) / max(0.015, float(self._pose_var[i]))
        pose_factor = 1.0 + 0.14 * max(0.0, math.sqrt(pose_drift_sq / max(1.0, float(p_n))) - 1.0)
        neural_std_factor = 1.0 + 0.02 * max(
            0.0, 0.5 * (observation.neural.yaw_std_deg + observation.neural.pitch_std_deg) - 8.0
        )
        ear_penalty = 1.25 if observation.eye_features.mean_ear < 0.18 else 1.0
        scale = min(2.6, pose_factor * neural_std_factor * ear_penalty)

        sigma_x = max(26.0, min(w * 0.22, self._loo_rmse_x * w * scale))
        sigma_y = max(30.0, min(h * 0.26, self._loo_rmse_y * h * scale))
        conf = max(0.15, min(0.99, 1.0 / scale))

        clamped_x = min(w * 1.04, max(-w * 0.04, pred_x * w))
        clamped_y = min(h * 1.04, max(-h * 0.04, pred_y * h))

        return CalibratedGaze(
            timestamp=observation.timestamp,
            raw_point=Point(clamped_x, clamped_y),
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            is_calibrated=True,
            confidence=conf,
        )

    def _predict_normalized_base_locked(
        self,
        observation: GazeObservation,
        display: DisplayMetrics,
    ) -> tuple[float, float]:
        raw_feat = observation.build_feature_vector()
        z = self._standardize_locked(raw_feat)
        ridge_x = float(np.dot(z, self._weights_x))
        ridge_y = float(np.dot(z, self._weights_y))
        pred_x = self._affine_gain_x * ridge_x + self._affine_bias_x
        pred_y = self._apply_vertical_post_map(
            ridge_y,
            self._affine_gain_y,
            self._affine_bias_y,
            self._vertical_cubic_c2,
            self._vertical_cubic_c3,
        )

        if self._pose_mean.size >= 5 and self._feat_std.size >= 25:
            dfx = observation.head_pose.face_center_x - float(self._pose_mean[3])
            dfy = observation.head_pose.face_center_y - float(self._pose_mean[4])
            if not (math.isfinite(dfx) and math.isfinite(dfy)):
                return pred_x, pred_y
            eff_x = self._soft_threshold(dfx, 0.018)
            eff_y = self._soft_threshold(dfy, 0.018)
            if eff_x != 0.0 or eff_y != 0.0:
                dist_cm = max(30.0, min(110.0, observation.head_pose.estimated_distance_cm))
                screen_w_cm = max(20.0, display.physical_width_mm / 10.0)
                screen_h_cm = max(12.0, display.physical_height_mm / 10.0)
                geom_slope_x = (2.0 * dist_cm * 0.7002) / screen_w_cm
                geom_slope_y = (2.0 * dist_cm * 0.3939) / screen_h_cm

                is_v6 = len(raw_feat) == 57
                fx_idx = 40 if is_v6 else (23 if len(raw_feat) in (32, 34) else (20 if len(raw_feat) == 29 else -1))
                fy_idx = 41 if is_v6 else (24 if len(raw_feat) in (32, 34) else (21 if len(raw_feat) == 29 else -1))
                learned_slope_x = (
                    max(0.0, self._affine_gain_x * float(self._weights_x[fx_idx]) / max(1e-4, float(self._feat_std[fx_idx])))
                    if 0 < fx_idx < self._weights_x.size
                    else 0.0
                )
                learned_slope_y = (
                    max(0.0, self._affine_gain_y * float(self._weights_y[fy_idx]) / max(1e-4, float(self._feat_std[fy_idx])))
                    if 0 < fy_idx < self._weights_y.size
                    else 0.0
                )
                blend_x = 0.32 if is_v6 else 0.52
                blend_y = 0.28 if is_v6 else 0.45
                res_x = max(0.0, geom_slope_x - learned_slope_x) * blend_x
                res_y = max(0.0, geom_slope_y - learned_slope_y) * blend_y
                pred_x += max(-0.12, min(0.12, eff_x * res_x))
                pred_y += max(-0.12, min(0.12, eff_y * res_y))

        return pred_x, pred_y

    @staticmethod
    def _apply_vertical_post_map(
        raw_pred_y: float,
        gain: float,
        bias: float,
        c2: float,
        c3: float,
    ) -> float:
        lin = gain * raw_pred_y + bias
        if c2 == 0.0 and c3 == 0.0:
            return lin
        u = max(-0.62, min(0.62, lin - 0.5))
        return lin + c2 * (u * u - 0.08) + c3 * (u * u * u)

    @staticmethod
    def _soft_threshold(v: float, deadzone: float) -> float:
        if v > deadzone:
            return v - deadzone
        if v < -deadzone:
            return v + deadzone
        return 0.0

    def current_loo_error_degrees(
        self,
        display: DisplayMetrics,
        viewing_distance_cm: float = 60.0,
    ) -> Optional[float]:
        with self._lock:
            if not self._is_fitted:
                return None
            dx_pt = self._loo_rmse_x * display.frame_top_left.width
            dy_pt = self._loo_rmse_y * display.frame_top_left.height
            cm = display.points_to_cm(Point(dx_pt, dy_pt))
            return display.cm_to_degrees(cm, viewing_distance_cm)

    # MARK: - Persistence

    def save_profile(self) -> None:
        with self._lock:
            gen = self._profile_generation
            payload = {
                "version": self.CURRENT_PROFILE_VERSION,
                "updatedAt": time.time(),
                "explicitSamples": [s.to_dict() for s in self._explicit_samples],
                "implicitSamples": [s.to_dict() for s in self._implicit_samples],
            }
        path = self._profile_path

        def _write() -> None:
            with self._lock:
                if self._profile_generation != gen:
                    return
            try:
                raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                with self._lock:
                    if self._profile_generation != gen:
                        return
                path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(raw)
                    os.replace(tmp_name, path)
                except Exception:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
            except Exception:
                pass

        self._io_executor.submit(_write)

    def flush_pending_disk_io(self) -> None:
        fut = self._io_executor.submit(lambda: None)
        fut.result(timeout=5.0)

    def load_profile_if_available(self) -> bool:
        if not self._profile_path.exists():
            return False
        try:
            data = json.loads(self._profile_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if data.get("version") != self.CURRENT_PROFILE_VERSION:
            return False

        expected_dim = len(
            GazeObservation(
                timestamp=0.0,
                head_pose=HeadPose(),
                eye_features=EyePatchFeatures(),
                neural=NeuralGazeOutput(),
            ).build_feature_vector()
        )
        try:
            valid_explicit = [
                s
                for s in (CalibrationSample.from_dict(d) for d in data.get("explicitSamples", []))
                if len(s.features) == expected_dim and self._is_finite_sample(s)
            ][-2000:]
            valid_implicit = [
                s
                for s in (CalibrationSample.from_dict(d) for d in data.get("implicitSamples", []))
                if len(s.features) == expected_dim and self._is_finite_sample(s)
            ][-self.MAX_IMPLICIT_SAMPLES :]
        except Exception:
            return False

        if len(valid_explicit) + len(valid_implicit) < 6:
            return False

        with self._lock:
            self._profile_generation += 1
            self._explicit_samples = valid_explicit
            self._implicit_samples = valid_implicit
            self._implicit_accepted_total = len(valid_implicit)
            self._refit_locked()
            return self._is_fitted

    @staticmethod
    def _is_finite_sample(s: CalibrationSample) -> bool:
        return (
            math.isfinite(s.weight)
            and 0.0 < s.weight <= 1000.0
            and s.target_norm.is_finite
            and -0.25 <= s.target_norm.x <= 1.25
            and -0.25 <= s.target_norm.y <= 1.25
            and len(s.features) > 0
            and all(math.isfinite(x) and abs(x) < 1e6 for x in s.features)
            and len(s.pose_vector) > 0
            and all(math.isfinite(x) and abs(x) < 1e6 for x in s.pose_vector)
        )

    @staticmethod
    def _is_head_pose_group(group_key: str) -> bool:
        return group_key == "head_tilt" or group_key.startswith("head_pose")

    @staticmethod
    def _dot_group_key(sample: CalibrationSample) -> str:
        if sample.group_id:
            return sample.group_id
        gx = int(round(sample.target_norm.x * 20.0))
        gy = int(round(sample.target_norm.y * 20.0))
        return f"dot_{gx}_{gy}"

    def _trim_outliers_by_dot_group(self, samples: list[CalibrationSample]) -> list[CalibrationSample]:
        if not samples:
            return []
        grouped: dict[str, list[int]] = {}
        for idx, s in enumerate(samples):
            if s.source == CalibrationSampleSource.EXPLICIT_DOT:
                gid = self._dot_group_key(s)
                if self._is_head_pose_group(gid):
                    continue
                grouped.setdefault(gid, []).append(idx)

        drop_indices: set[int] = set()
        for raw_idxs in grouped.values():
            if len(raw_idxs) < 5:
                continue
            dim = len(samples[raw_idxs[0]].features)
            idxs = [i for i in raw_idxs if len(samples[i].features) == dim]
            if len(idxs) < 5:
                continue
            check_cols = [c for c in (1, 2, 7, 8) if c < dim]
            if not check_cols:
                continue

            medians: list[float] = []
            mads: list[float] = []
            for col in check_cols:
                vals = sorted(samples[i].features[col] for i in idxs)
                med = vals[len(vals) // 2]
                abs_devs = sorted(abs(v - med) for v in vals)
                mad = max(0.015, abs_devs[len(abs_devs) // 2] * 1.4826)
                medians.append(med)
                mads.append(mad)

            scored: list[tuple[int, float]] = []
            for idx in idxs:
                sum_sq = 0.0
                for k, col in enumerate(check_cols):
                    z = (samples[idx].features[col] - medians[k]) / mads[k]
                    sum_sq += z * z
                scored.append((idx, math.sqrt(sum_sq / len(check_cols))))

            max_drops = max(1, int(len(idxs) * 0.35))
            dropped = 0
            for idx, sc in sorted(scored, key=lambda x: x[1], reverse=True):
                if dropped >= max_drops:
                    break
                if sc > 2.6:
                    drop_indices.add(idx)
                    dropped += 1

        return [s for i, s in enumerate(samples) if i not in drop_indices]

    # MARK: - Fitting Engine (Physical Floors + Empirical Σ_noise Ridge + Exact LODO CV)

    def _refit_locked(self) -> None:
        raw_all = self._explicit_samples + self._implicit_samples
        first_valid = next((s for s in raw_all if self._is_finite_sample(s)), None)
        if first_valid is None or len(first_valid.features) <= 1 or len(first_valid.pose_vector) == 0:
            self._is_fitted = False
            return

        dim = len(first_valid.features)
        p_dim = len(first_valid.pose_vector)
        all_samples = [
            s
            for s in raw_all
            if self._is_finite_sample(s) and len(s.features) == dim and len(s.pose_vector) == p_dim
        ]
        n = len(all_samples)
        if n < 5:
            self._is_fitted = False
            return

        floors = self._physical_std_floors(dim)

        group_map: dict[str, list[int]] = {}
        head_pose_groups: dict[str, list[int]] = {}
        head_tilt_indices: list[int] = []
        latest_implicit_ts = 0.0

        for i, s in enumerate(all_samples):
            if s.source == CalibrationSampleSource.EXPLICIT_DOT:
                key = self._dot_group_key(s)
                if self._is_head_pose_group(key):
                    head_tilt_indices.append(i)
                    head_pose_groups.setdefault(key, []).append(i)
                else:
                    group_map.setdefault(key, []).append(i)
            elif s.source in (CalibrationSampleSource.IMPLICIT_CLICK, CalibrationSampleSource.IMPLICIT_CARET):
                if math.isfinite(s.timestamp) and s.timestamp > latest_implicit_ts:
                    latest_implicit_ts = s.timestamp

        fixed_dot_groups: list[tuple[str, list[int], Point]] = [
            (k, idxs, all_samples[idxs[0]].target_norm)
            for k, idxs in sorted(group_map.items())
            if len(idxs) >= 2
        ]

        eff_weights = np.array([s.weight for s in all_samples], dtype=np.float64)
        if head_pose_groups and len(fixed_dot_groups) >= 4:
            dot_weight_sum = sum(float(np.sum(eff_weights[idxs])) for _, idxs, _ in fixed_dot_groups)
            mean_dot_weight = dot_weight_sum / float(len(fixed_dot_groups))
            max_per_pose_group_w = max(1.0, mean_dot_weight * 1.5)
            for idxs in head_pose_groups.values():
                raw_gw = float(np.sum(eff_weights[idxs]))
                if raw_gw > max_per_pose_group_w:
                    eff_weights[idxs] *= max_per_pose_group_w / raw_gw

        if latest_implicit_ts > 0.0:
            for i, s in enumerate(all_samples):
                if s.source in (CalibrationSampleSource.IMPLICIT_CLICK, CalibrationSampleSource.IMPLICIT_CARET):
                    age = max(0.0, latest_implicit_ts - s.timestamp)
                    recency = max(0.25, math.exp(-age / 1200.0)) if math.isfinite(age) else 1.0
                    eff_weights[i] *= recency

        X = np.array([s.features for s in all_samples], dtype=np.float64)  # (n, dim)
        P = np.array([s.pose_vector for s in all_samples], dtype=np.float64)  # (n, p_dim)
        tx = np.array([s.target_norm.x for s in all_samples], dtype=np.float64)
        ty = np.array([s.target_norm.y for s in all_samples], dtype=np.float64)

        w_sum = max(1e-6, float(np.sum(eff_weights)))
        mean = np.zeros(dim, dtype=np.float64)
        mean[1:] = (eff_weights @ X[:, 1:]) / w_sum
        diff = X[:, 1:] - mean[1:]
        emp_var = np.ones(dim, dtype=np.float64)
        emp_var[1:] = (eff_weights @ (diff * diff)) / w_sum
        std = np.ones(dim, dtype=np.float64)
        std[1:] = np.maximum(floors[1:], np.sqrt(np.maximum(0.0, emp_var[1:])))

        self._feat_mean = mean
        self._feat_std = std

        p_mean = (eff_weights @ P) / w_sum
        p_diff = P - p_mean
        p_var = np.maximum(0.02, (eff_weights @ (p_diff * p_diff)) / w_sum)
        self._pose_mean = p_mean
        self._pose_var = p_var

        Z = np.ones_like(X)
        Z[:, 1:] = (X[:, 1:] - mean[1:]) / std[1:]

        # Empirical within-fixation noise variance (Wiener inverse-SNR²).
        is_v6 = dim == 57
        has_modern = dim in (32, 34)
        if is_v6:
            hp_start, hp_end = 37, 42
            yaw_idx, pitch_idx = 37, 38
        elif has_modern:
            hp_start, hp_end = 20, 25
            yaw_idx, pitch_idx = 20, 21
        elif dim == 29:
            hp_start, hp_end = 17, 22
            yaw_idx, pitch_idx = 17, 18
        else:
            hp_start, hp_end = -1, -2
            yaw_idx, pitch_idx = None, None

        raw_within_var = np.zeros(dim, dtype=np.float64)
        noise_dof = 0.0
        for _, idxs, _ in fixed_dot_groups:
            if len(idxs) < 3:
                continue
            if yaw_idx is not None and pitch_idx is not None:
                yaws = X[idxs, yaw_idx]
                pitches = X[idxs, pitch_idx]
                if float(np.max(yaws) - np.min(yaws)) > 0.06 or float(np.max(pitches) - np.min(pitches)) > 0.06:
                    continue
            Xg = X[idxs, :]
            g_mean = np.mean(Xg, axis=0)
            dg = Xg - g_mean
            raw_within_var += np.sum(dg * dg, axis=0)
            noise_dof += float(len(idxs) - 1)

        sigma_noise_var = np.zeros(dim, dtype=np.float64)
        if noise_dof > 0.0:
            wv = raw_within_var / noise_dof
            sigma_noise_var[1:] = np.minimum(4.0, wv[1:] / np.maximum(1e-8, emp_var[1:]))
            if hp_start <= hp_end:
                sigma_noise_var[hp_start : hp_end + 1] = 0.0

        group_mean_z = (
            np.array([np.mean(Z[idxs], axis=0) for _, idxs, _ in fixed_dot_groups], dtype=np.float64)
            if fixed_dot_groups
            else np.empty((0, dim), dtype=np.float64)
        )

        ZW = Z * eff_weights[:, None]
        g_total = ZW.T @ Z
        bx_total = ZW.T @ tx
        by_total = ZW.T @ ty

        base_lambdas = self._group_base_lambdas(dim, n)
        if "head_pose_shift" in head_pose_groups and len(head_pose_groups["head_pose_shift"]) >= 4:
            fx_idx = 40 if is_v6 else (23 if has_modern else -1)
            if 0 < fx_idx < dim:
                fxs = X[head_pose_groups["head_pose_shift"], fx_idx]
                if float(np.max(fxs) - np.min(fxs)) >= 0.035:
                    base_lambdas[fx_idx] *= 0.40

        best_lambda_x = 1.0
        best_noise_x = 1.0 if noise_dof > 0.0 else 0.0
        best_lambda_y = 1.0
        best_noise_y = 1.0 if noise_dof > 0.0 else 0.0
        best_loo_x = 0.045
        best_loo_y = 0.055
        cached_group_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

        if len(fixed_dot_groups) >= 5:
            for _, g_idxs, g_target in fixed_dot_groups:
                idxs = list(g_idxs)
                if head_tilt_indices:
                    matching = [
                        p_idx
                        for p_idx in head_tilt_indices
                        if math.hypot(
                            all_samples[p_idx].target_norm.x - g_target.x,
                            all_samples[p_idx].target_norm.y - g_target.y,
                        )
                        < 0.08
                    ]
                    if matching:
                        idxs.extend(matching)
                zg = Z[idxs]
                wg = eff_weights[idxs]
                zwg = zg * wg[:, None]
                cached_group_stats.append((zwg.T @ zg, zwg.T @ tx[idxs], zwg.T @ ty[idxs], float(np.sum(wg))))

            lambda_grid = [0.15, 0.5, 1.8, 5.5] if len(fixed_dot_groups) >= 18 else [0.25, 0.8, 2.2, 6.0]
            noise_grid = [0.25, 1.0, 3.0, 8.0] if noise_dof > 0.0 else [0.0]
            best_obj_x = float("inf")
            best_obj_y = float("inf")
            g_targs_x = np.array([g[2].x for g in fixed_dot_groups], dtype=np.float64)
            g_targs_y = np.array([g[2].y for g in fixed_dot_groups], dtype=np.float64)
            num_g = len(fixed_dot_groups)
            diag_idx = np.arange(dim)

            for l_scale in lambda_grid:
                for n_alpha in noise_grid:
                    sq_err_x = 0.0
                    sq_err_y = 0.0
                    jit_var_x = 0.0
                    jit_var_y = 0.0
                    eval_count = 0.0
                    grp_jit_count = 0.0
                    all_solved = True

                    for g_idx, (_, g_idxs, _) in enumerate(fixed_dot_groups):
                        g_mat, g_bx, g_by, g_w = cached_group_stats[g_idx]
                        rem_w = max(1.0, w_sum - g_w)
                        A = g_total - g_mat
                        diag_add = base_lambdas * l_scale
                        if n_alpha > 0.0:
                            diag_add = diag_add + n_alpha * rem_w * sigma_noise_var
                        A[diag_idx, diag_idx] += diag_add
                        try:
                            L = np.linalg.cholesky(A)
                        except np.linalg.LinAlgError:
                            all_solved = False
                            break

                        rhs = np.column_stack([bx_total - g_bx, by_total - g_by])
                        sol = self._cholesky_solve_multi(L, rhs)
                        wx, wy = sol[:, 0], sol[:, 1]

                        mask = np.ones(num_g, dtype=bool)
                        mask[g_idx] = False
                        tr_pred_x = group_mean_z[mask] @ wx
                        tr_pred_y = group_mean_z[mask] @ wy
                        gx_gain, gx_bias = self._fit_affine_debias(tr_pred_x, g_targs_x[mask])
                        gy_gain, gy_bias = self._fit_affine_debias(tr_pred_y, g_targs_y[mask])

                        zg = Z[g_idxs]
                        pxs = gx_gain * (zg @ wx) + gx_bias
                        pys = gy_gain * (zg @ wy) + gy_bias
                        ex = tx[g_idxs] - pxs
                        ey = ty[g_idxs] - pys
                        sq_err_x += float(np.sum(ex * ex))
                        sq_err_y += float(np.sum(ey * ey))
                        eval_count += float(len(g_idxs))
                        if len(g_idxs) >= 2:
                            jit_var_x += float(np.var(pxs))
                            jit_var_y += float(np.var(pys))
                            grp_jit_count += 1.0

                    if not all_solved or eval_count <= 0.0:
                        continue
                    mse_x = sq_err_x / eval_count
                    mse_y = sq_err_y / eval_count
                    mean_jit_x = (jit_var_x / grp_jit_count) if grp_jit_count > 0.0 else 0.0
                    mean_jit_y = (jit_var_y / grp_jit_count) if grp_jit_count > 0.0 else 0.0
                    obj_x = mse_x + 0.75 * mean_jit_x
                    obj_y = mse_y + 0.75 * mean_jit_y
                    if obj_x < best_obj_x:
                        best_obj_x = obj_x
                        best_lambda_x = l_scale
                        best_noise_x = n_alpha
                        best_loo_x = math.sqrt(mse_x)
                    if obj_y < best_obj_y:
                        best_obj_y = obj_y
                        best_lambda_y = l_scale
                        best_noise_y = n_alpha
                        best_loo_y = math.sqrt(mse_y)

        # Final fit on all samples using each axis's independently CV-selected (lambda, noiseAlpha).
        diag_idx = np.arange(dim)

        def make_reg_mat(l_scale: float, n_alpha: float) -> np.ndarray:
            mat = g_total.copy()
            diag_add = base_lambdas * l_scale
            if n_alpha > 0.0:
                diag_add = diag_add + n_alpha * w_sum * sigma_noise_var
            mat[diag_idx, diag_idx] += diag_add
            return mat

        try:
            Lx = np.linalg.cholesky(make_reg_mat(best_lambda_x, best_noise_x))
            if best_lambda_x == best_lambda_y and best_noise_x == best_noise_y:
                Ly = Lx
            else:
                Ly = np.linalg.cholesky(make_reg_mat(best_lambda_y, best_noise_y))
        except np.linalg.LinAlgError:
            self._is_fitted = False
            return

        wx = self._cholesky_solve_vec(Lx, bx_total)
        wy = self._cholesky_solve_vec(Ly, by_total)
        self._weights_x = wx
        self._weights_y = wy

        self._vertical_cubic_c2 = 0.0
        self._vertical_cubic_c3 = 0.0
        if len(fixed_dot_groups) >= 5:
            preds_x = group_mean_z @ wx
            preds_y = group_mean_z @ wy
            targs_x = np.array([g[2].x for g in fixed_dot_groups], dtype=np.float64)
            targs_y = np.array([g[2].y for g in fixed_dot_groups], dtype=np.float64)
            dx_gain, dx_bias = self._fit_affine_debias(preds_x, targs_x)
            dy_gain, dy_bias = self._fit_affine_debias(preds_y, targs_y)
            self._affine_gain_x = dx_gain
            self._affine_gain_y = dy_gain
            if self._implicit_samples:
                sum_px = float(eff_weights @ (Z @ wx))
                sum_tx = float(eff_weights @ tx)
                sum_py = float(eff_weights @ (Z @ wy))
                sum_ty = float(eff_weights @ ty)
                self._affine_bias_x = max(-0.18, min(0.18, (sum_tx - dx_gain * sum_px) / w_sum))
                self._affine_bias_y = max(-0.18, min(0.18, (sum_ty - dy_gain * sum_py) / w_sum))
            else:
                self._affine_bias_x = dx_bias
                self._affine_bias_y = dy_bias

            if len(fixed_dot_groups) >= 7 and len(cached_group_stats) == len(fixed_dot_groups):
                cubic_sq_err_y = 0.0
                cubic_eval_count = 0.0
                cubic_valid = True
                num_g = len(fixed_dot_groups)
                for g_idx, (_, g_idxs, _) in enumerate(fixed_dot_groups):
                    g_mat, _, g_by, g_w = cached_group_stats[g_idx]
                    rem_w = max(1.0, w_sum - g_w)
                    A = g_total - g_mat
                    diag_add = base_lambdas * best_lambda_y
                    if best_noise_y > 0.0:
                        diag_add = diag_add + best_noise_y * rem_w * sigma_noise_var
                    A[diag_idx, diag_idx] += diag_add
                    try:
                        fold_Ly = np.linalg.cholesky(A)
                    except np.linalg.LinAlgError:
                        cubic_valid = False
                        break
                    fold_wy = self._cholesky_solve_vec(fold_Ly, by_total - g_by)
                    mask = np.ones(num_g, dtype=bool)
                    mask[g_idx] = False
                    tr_pred_y = group_mean_z[mask] @ fold_wy
                    tr_targ_y = targs_y[mask]
                    f_gain, f_bias = self._fit_affine_debias(tr_pred_y, tr_targ_y)
                    fold_lin_y = f_gain * tr_pred_y + f_bias
                    f_c2, f_c3 = self._fit_monotonic_vertical_cubic_residual(fold_lin_y, tr_targ_y)
                    raw_ys = Z[g_idxs] @ fold_wy
                    for k, idx in enumerate(g_idxs):
                        py = self._apply_vertical_post_map(float(raw_ys[k]), f_gain, f_bias, f_c2, f_c3)
                        ey = float(ty[idx]) - py
                        cubic_sq_err_y += ey * ey
                        cubic_eval_count += 1.0

                if cubic_valid and cubic_eval_count > 0.0:
                    cubic_loo_y = math.sqrt(cubic_sq_err_y / cubic_eval_count)
                    if cubic_loo_y < best_loo_y * 0.98:
                        final_lin_y = dy_gain * preds_y + dy_bias
                        c2, c3 = self._fit_monotonic_vertical_cubic_residual(final_lin_y, targs_y)
                        self._vertical_cubic_c2 = c2
                        self._vertical_cubic_c3 = c3
                        best_loo_y = cubic_loo_y
        elif n >= 8:
            dx_gain, dx_bias = self._fit_affine_debias(Z @ wx, tx)
            dy_gain, dy_bias = self._fit_affine_debias(Z @ wy, ty)
            self._affine_gain_x = dx_gain
            self._affine_bias_x = dx_bias
            self._affine_gain_y = dy_gain
            self._affine_bias_y = dy_bias
        else:
            self._affine_gain_x = 1.0
            self._affine_bias_x = 0.0
            self._affine_gain_y = 1.0
            self._affine_bias_y = 0.0

        if len(fixed_dot_groups) >= 5:
            self._loo_rmse_x = max(0.014, min(0.16, best_loo_x))
            self._loo_rmse_y = max(0.016, min(0.18, best_loo_y))
        else:
            # Hat-matrix LOO fallback
            yx_mat = np.linalg.solve(Lx, Z.T)  # (dim, n)
            yy_mat = np.linalg.solve(Ly, Z.T)
            lev_x = np.sum(yx_mat * yx_mat, axis=0)
            lev_y = np.sum(yy_mat * yy_mat, axis=0)
            hi_x = np.minimum(0.92, eff_weights * lev_x)
            hi_y = np.minimum(0.92, eff_weights * lev_y)
            ex = tx - (self._affine_gain_x * (Z @ wx) + self._affine_bias_x)
            ey = ty - (self._affine_gain_y * (Z @ wy) + self._affine_bias_y)
            loo_ex = ex / np.maximum(0.08, 1.0 - hi_x)
            loo_ey = ey / np.maximum(0.08, 1.0 - hi_y)
            loo_sq_x = float(eff_weights @ (loo_ex * loo_ex))
            loo_sq_y = float(eff_weights @ (loo_ey * loo_ey))
            self._loo_rmse_x = max(0.014, min(0.16, math.sqrt(loo_sq_x / max(1e-6, w_sum))))
            self._loo_rmse_y = max(0.016, min(0.18, math.sqrt(loo_sq_y / max(1e-6, w_sum))))

        self._is_fitted = True

    @staticmethod
    def _cholesky_solve_vec(L: np.ndarray, b: np.ndarray) -> np.ndarray:
        y = np.linalg.solve(L, b)
        return np.linalg.solve(L.T, y)

    @staticmethod
    def _cholesky_solve_multi(L: np.ndarray, B: np.ndarray) -> np.ndarray:
        Y = np.linalg.solve(L, B)
        return np.linalg.solve(L.T, Y)

    @staticmethod
    def _fit_affine_debias(preds: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
        count = min(preds.size, targets.size)
        if count < 4:
            return 1.0, 0.0
        p = preds[:count]
        t = targets[:count]
        mean_p = float(np.mean(p))
        mean_t = float(np.mean(t))
        dp = p - mean_p
        dt = t - mean_t
        var_p = float(np.mean(dp * dp))
        if var_p <= 0.008:
            return 1.0, 0.0
        cov_pt = float(np.mean(dp * dt))
        gain = max(0.85, min(1.32, cov_pt / var_p))
        bias = max(-0.18, min(0.18, mean_t - gain * mean_p))
        return gain, bias

    @staticmethod
    def _fit_monotonic_vertical_cubic_residual(
        linear_preds: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, float]:
        count = min(linear_preds.size, targets.size)
        if count < 6:
            return 0.0, 0.0
        u = np.clip(linear_preds[:count] - 0.5, -0.6, 0.6)
        f0 = u * u - 0.08
        f1 = u * u * u
        r = targets[:count] - linear_preds[:count]
        a00 = 0.08 + float(np.dot(f0, f0))
        a01 = float(np.dot(f0, f1))
        a11 = 0.08 + float(np.dot(f1, f1))
        b0 = float(np.dot(f0, r))
        b1 = float(np.dot(f1, r))
        det = a00 * a11 - a01 * a01
        if det <= 1e-9:
            return 0.0, 0.0
        c2 = max(-0.24, min(0.24, (a11 * b0 - a01 * b1) / det))
        c3 = max(-0.55, min(0.55, (-a01 * b0 + a00 * b1) / det))
        for step in range(-11, 12):
            uu = step * 0.05
            if 1.0 + 2.0 * c2 * uu + 3.0 * c3 * uu * uu < 0.45:
                c2 *= 0.5
                c3 *= 0.5
                break
        return c2, c3

    @staticmethod
    def _physical_std_floors(dim: int) -> np.ndarray:
        floors = np.full(dim, 1e-4, dtype=np.float64)
        floors[0] = 1.0
        if dim == 57:
            floors[1:7] = 0.008
            floors[7:11] = 0.010
            floors[11:13] = 0.010
            floors[13:16] = 0.008
            floors[16:22] = 0.025
            floors[22:26] = 0.030
            floors[26:34] = 0.010
            floors[34:37] = 0.004
            floors[37:40] = 0.13
            floors[40:42] = 0.08
            floors[42] = 0.15
            floors[43:] = 0.012
        elif dim in (32, 34):
            floors[1:7] = 0.008
            floors[7:11] = 0.010
            floors[11:13] = 0.010
            floors[13:16] = 0.004
            floors[16:18] = 0.025
            floors[18:20] = 0.025
            floors[20:23] = 0.13
            floors[23:25] = 0.08
            floors[25] = 0.15
            floors[26:] = 0.012
        return floors

    @staticmethod
    def _group_base_lambdas(dim: int, sample_count: int) -> np.ndarray:
        sample_scale = max(0.45, min(2.0, 24.0 / float(max(1, sample_count))))
        lambdas = np.full(dim, 6.0 * sample_scale, dtype=np.float64)
        lambdas[0] = 1e-6
        if dim == 57:
            lambdas[1:3] = 0.45 * sample_scale
            lambdas[3:7] = 1.3 * sample_scale
            lambdas[7:11] = 1.6 * sample_scale
            lambdas[11:13] = 0.85 * sample_scale
            lambdas[13:16] = 1.8 * sample_scale
            lambdas[16:18] = 0.22 * sample_scale
            lambdas[18:20] = 0.55 * sample_scale
            lambdas[20:22] = 0.22 * sample_scale
            lambdas[22:26] = 0.30 * sample_scale
            lambdas[26:34] = 1.4 * sample_scale
            lambdas[34:37] = 4.0 * sample_scale
            lambdas[37:40] = 3.2 * sample_scale
            lambdas[40:43] = 6.0 * sample_scale
            lambdas[43:51] = 6.0 * sample_scale
            lambdas[51:] = 4.0 * sample_scale
        elif dim in (32, 34):
            lambdas[1:3] = 0.35 * sample_scale
            lambdas[3:7] = 1.2 * sample_scale
            lambdas[7:11] = 1.5 * sample_scale
            lambdas[11:13] = 0.9 * sample_scale
            lambdas[13:16] = 4.0 * sample_scale
            lambdas[16:18] = 1.0 * sample_scale
            lambdas[18:20] = 1.0 * sample_scale
            lambdas[20:23] = 3.2 * sample_scale
            lambdas[23:26] = 6.0 * sample_scale
            lambdas[26:] = 6.5 * sample_scale
        return lambdas

    def _standardize_locked(self, raw: list[float]) -> np.ndarray:
        m = self._feat_mean.size
        out = np.zeros(m, dtype=np.float64)
        if not raw or m == 0:
            return out
        out[0] = 1.0
        k = min(len(raw), m)
        for j in range(1, k):
            v = raw[j]
            out[j] = ((v - float(self._feat_mean[j])) / float(self._feat_std[j])) if math.isfinite(v) else 0.0
        return out
