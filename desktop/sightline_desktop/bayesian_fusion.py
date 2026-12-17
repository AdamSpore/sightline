"""Screen-Content-Aware Bayesian Gaze Fusion Engine (exact 1:1 port of macOS BayesianGazeFusion.swift)."""

from __future__ import annotations

import math
import threading
from typing import Optional

from .models import EyeMotionState, FusedGazeState, Point, ScreenTarget, ScreenTargetKind


class BayesianGazeFusion:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.max_pull_sigma: float = 1.50
        self.background_prior_weight: float = 0.85
        self.min_snap_posterior: float = 0.48
        self.keep_lock_posterior: float = 0.28
        self.hysteresis_boost: float = 1.70
        self.pull_smoothing_tau: float = 0.060

        self._locked_target: Optional[ScreenTarget] = None
        self._last_top_candidates: list[ScreenTarget] = []
        self._last_snap_confidence: float = 0.0
        self._pending_switch_id: Optional[str] = None
        self._pending_switch_frames: int = 0
        self._pending_drop_frames: int = 0

        self._smoothed_pull_x: float = 0.0
        self._smoothed_pull_y: float = 0.0
        self._last_timestamp: Optional[float] = None

        self._reading_drift_history: list[float] = []
        self._current_reading_drift_pt: float = 0.0

        self._fixation_frames: int = 0
        self._fixation_mean_x: float = 0.0
        self._fixation_mean_y: float = 0.0

        self._frozen_cycle_ids: list[str] = []
        self._last_presented_candidate_ids: list[str] = []
        self._last_seen_cycle_offset: int = 0
        self._cycle_invalidated: bool = False

    @property
    def is_cycle_invalidated(self) -> bool:
        with self._lock:
            return self._cycle_invalidated

    def reset(self) -> None:
        with self._lock:
            self._locked_target = None
            self._last_top_candidates.clear()
            self._last_snap_confidence = 0.0
            self._pending_switch_id = None
            self._pending_switch_frames = 0
            self._pending_drop_frames = 0
            self._smoothed_pull_x = 0.0
            self._smoothed_pull_y = 0.0
            self._last_timestamp = None
            self._reading_drift_history.clear()
            self._current_reading_drift_pt = 0.0
            self._fixation_frames = 0
            self._fixation_mean_x = 0.0
            self._fixation_mean_y = 0.0
            self._frozen_cycle_ids.clear()
            self._last_presented_candidate_ids.clear()
            self._last_seen_cycle_offset = 0
            self._cycle_invalidated = False

    def fuse(
        self,
        filtered_raw_point: Point,
        sigma_x: float,
        sigma_y: float,
        motion_state: EyeMotionState,
        is_calibrated: bool,
        candidates: list[ScreenTarget],
        cursor_local_point: Optional[Point],
        cursor_recently_moved: bool,
        cursor_velocity_pt_per_sec: Point = Point(),
        recently_typed: bool = False,
        candidate_cycle_offset: int = 0,
        timestamp: float = 0.0,
        enable_screen_fusion: bool = True,
    ) -> FusedGazeState:
        with self._lock:
            sx = max(24.0, sigma_x if math.isfinite(sigma_x) else 65.0)
            sy = max(28.0, sigma_y if math.isfinite(sigma_y) else 65.0)
            if not filtered_raw_point.is_finite or not math.isfinite(timestamp):
                return FusedGazeState(
                    timestamp=timestamp if math.isfinite(timestamp) else (self._last_timestamp or 0.0),
                    filtered_raw_point=Point(),
                    fused_point=Point(),
                    sigma_x=sx,
                    sigma_y=sy,
                    motion_state=EyeMotionState.FIXATION,
                    snapped_target=None,
                    top_candidates=[],
                    snap_confidence=0.0,
                    reading_vertical_drift_pt=self._current_reading_drift_pt,
                    is_calibrated=is_calibrated,
                )

            dt = (
                max(1.0 / 240.0, min(0.25, timestamp - self._last_timestamp))
                if self._last_timestamp is not None
                else (1.0 / 30.0)
            )
            self._last_timestamp = timestamp

            if motion_state == EyeMotionState.BLINK and enable_screen_fusion:
                return FusedGazeState(
                    timestamp=timestamp,
                    filtered_raw_point=filtered_raw_point,
                    fused_point=Point(
                        filtered_raw_point.x + self._smoothed_pull_x,
                        filtered_raw_point.y + self._smoothed_pull_y,
                    ),
                    sigma_x=sx,
                    sigma_y=sy,
                    motion_state=EyeMotionState.BLINK,
                    snapped_target=self._locked_target,
                    top_candidates=list(self._last_top_candidates),
                    snap_confidence=self._last_snap_confidence,
                    reading_vertical_drift_pt=self._current_reading_drift_pt,
                    is_calibrated=is_calibrated,
                )

            if (
                not enable_screen_fusion
                or not candidates
                or motion_state in (EyeMotionState.SACCADE, EyeMotionState.BLINK)
            ):
                if motion_state == EyeMotionState.SACCADE or not enable_screen_fusion or not candidates:
                    self._locked_target = None
                    self._last_top_candidates.clear()
                    self._last_snap_confidence = 0.0
                    self._pending_switch_id = None
                    self._pending_switch_frames = 0
                    self._pending_drop_frames = 0
                    self._smoothed_pull_x = 0.0
                    self._smoothed_pull_y = 0.0
                    self._fixation_frames = 0
                    self._frozen_cycle_ids.clear()
                    self._last_presented_candidate_ids.clear()
                    self._cycle_invalidated = True
                return FusedGazeState(
                    timestamp=timestamp,
                    filtered_raw_point=filtered_raw_point,
                    fused_point=filtered_raw_point,
                    sigma_x=sx,
                    sigma_y=sy,
                    motion_state=motion_state,
                    snapped_target=None,
                    top_candidates=[],
                    snap_confidence=0.0,
                    reading_vertical_drift_pt=self._current_reading_drift_pt,
                    is_calibrated=is_calibrated,
                )

            # Progressive fixation centroid sharpening
            query_x = filtered_raw_point.x
            query_y = filtered_raw_point.y
            eval_sx = sx
            eval_sy = sy
            if motion_state == EyeMotionState.FIXATION:
                mean_sigma = 0.5 * (sx + sy)
                if (
                    self._fixation_frames == 0
                    or math.hypot(query_x - self._fixation_mean_x, query_y - self._fixation_mean_y)
                    > mean_sigma * 0.72
                ):
                    self._fixation_frames = 1
                    self._fixation_mean_x = query_x
                    self._fixation_mean_y = query_y
                else:
                    self._fixation_frames = min(14, self._fixation_frames + 1)
                    inv_n = 1.0 / float(self._fixation_frames)
                    self._fixation_mean_x += inv_n * (query_x - self._fixation_mean_x)
                    self._fixation_mean_y += inv_n * (query_y - self._fixation_mean_y)
                if self._fixation_frames >= 3:
                    blend = min(0.62, float(self._fixation_frames - 2) * 0.09)
                    query_x = (1.0 - blend) * query_x + blend * self._fixation_mean_x
                    query_y = (1.0 - blend) * query_y + blend * self._fixation_mean_y
                    sharpen = 1.0 / math.sqrt(1.0 + 0.14 * float(min(self._fixation_frames, 12) - 1))
                    eval_sx = max(18.0, sx * sharpen)
                    eval_sy = max(20.0, sy * sharpen)
            else:
                self._fixation_frames = 0

            if motion_state == EyeMotionState.READING_SWEEP:
                query_y += self._current_reading_drift_pt
            else:
                self._current_reading_drift_pt *= 0.96
                if abs(self._current_reading_drift_pt) < 0.5:
                    self._current_reading_drift_pt = 0.0
                    self._reading_drift_history.clear()

            wrapped_back_to_zero = self._last_seen_cycle_offset > 0 and candidate_cycle_offset == 0
            wrapped_origin_id = (
                self._frozen_cycle_ids[0] if (wrapped_back_to_zero and self._frozen_cycle_ids) else None
            )
            if candidate_cycle_offset != self._last_seen_cycle_offset:
                self._last_seen_cycle_offset = candidate_cycle_offset
                self._cycle_invalidated = False
            if candidate_cycle_offset == 0:
                self._cycle_invalidated = False

            has_nearby_ax = False
            for t in candidates:
                if t.kind in (ScreenTargetKind.VISUAL_SALIENCY_PEAK, ScreenTargetKind.MOTION_TRANSIENT):
                    continue
                r = t.frame
                if not r.is_valid_non_negative:
                    continue
                cx = min(max(query_x, r.min_x), r.max_x)
                cy = min(max(query_y, r.min_y), r.max_y)
                d = math.hypot((query_x - cx) / eval_sx, (query_y - cy) / eval_sy)
                if math.isfinite(d) and d < 1.85:
                    has_nearby_ax = True
                    break

            scores: list[tuple[ScreenTarget, float, float, Point]] = []
            prev_id = self._locked_target.id if self._locked_target is not None else None
            active_cycle_check = candidate_cycle_offset > 0 and not self._cycle_invalidated

            for target in candidates:
                rect = target.frame
                if (
                    not rect.is_valid_non_negative
                    or not math.isfinite(target.base_prior)
                    or not math.isfinite(target.dynamic_boost)
                ):
                    continue
                clamped_x = min(max(query_x, rect.min_x), rect.max_x)
                clamped_y = min(max(query_y, rect.min_y), rect.max_y)
                box_dx = query_x - clamped_x
                box_dy = query_y - clamped_y
                center_dx = query_x - rect.mid_x
                center_dy = query_y - rect.mid_y

                edge_mahal = math.hypot(box_dx / eval_sx, box_dy / eval_sy)
                if not math.isfinite(edge_mahal) or edge_mahal > 2.5:
                    continue

                eff_dx = box_dx + 0.18 * (center_dx - box_dx)
                eff_dy = box_dy + 0.18 * (center_dy - box_dy)
                line_sy = (
                    min(eval_sy, 24.0)
                    if (motion_state == EyeMotionState.READING_SWEEP and target.kind == ScreenTargetKind.TEXT_LINE)
                    else eval_sy
                )
                log_lik = -0.5 * ((eff_dx * eff_dx) / (eval_sx * eval_sx) + (eff_dy * eff_dy) / (line_sy * line_sy))

                prior = max(0.05, target.base_prior + target.dynamic_boost)
                area = max(100.0, rect.width * rect.height)
                prior *= 1.0 + 0.35 / (1.0 + area / 12_000.0)

                if has_nearby_ax and target.kind == ScreenTargetKind.VISUAL_SALIENCY_PEAK:
                    prior *= 0.15
                if motion_state == EyeMotionState.READING_SWEEP and target.kind == ScreenTargetKind.TEXT_LINE:
                    prior *= 1.55
                if recently_typed and target.id.startswith("ax-caret-"):
                    prior *= 1.65
                if cursor_recently_moved and cursor_local_point is not None:
                    cur = cursor_local_point
                    if rect.inset_by(-8.0, -8.0).contains(cur):
                        prior *= 1.32
                    elif math.hypot(cur.x - rect.mid_x, cur.y - rect.mid_y) < 120.0:
                        prior *= 1.22

                    speed = math.hypot(cursor_velocity_pt_per_sec.x, cursor_velocity_pt_per_sec.y)
                    if speed > 45.0:
                        vx = cursor_velocity_pt_per_sec.x / speed
                        vy = cursor_velocity_pt_per_sec.y / speed
                        to_x = rect.mid_x - cur.x
                        to_y = rect.mid_y - cur.y
                        dist = math.hypot(to_x, to_y)
                        if 12.0 < dist < 300.0:
                            cos_ang = (to_x * vx + to_y * vy) / dist
                            if cos_ang > 0.72:
                                falloff = max(0.25, 1.0 - dist / 340.0)
                                prior *= 1.0 + 0.42 * cos_ang * falloff

                base_w = prior * math.exp(log_lik)
                if not math.isfinite(base_w):
                    continue
                hyst_mult = self.hysteresis_boost if (target.id == prev_id and not active_cycle_check) else 1.0
                unnorm_w = base_w * hyst_mult
                anchor = (
                    Point(clamped_x, rect.mid_y)
                    if (target.kind == ScreenTargetKind.TEXT_LINE and rect.width > 160.0)
                    else Point(rect.mid_x, rect.mid_y)
                )
                scores.append((target, unnorm_w, base_w, anchor))

            bg_weight = self.background_prior_weight * 0.70
            total_weight = bg_weight + sum(s[1] for s in scores)
            sorted_scores = sorted(scores, key=lambda e: e[1], reverse=True)

            if not sorted_scores:
                self._locked_target = None
                self._last_top_candidates.clear()
                self._last_snap_confidence = 0.0
                self._pending_switch_id = None
                self._pending_switch_frames = 0
                self._pending_drop_frames = 0
                self._smoothed_pull_x = 0.0
                self._smoothed_pull_y = 0.0
                self._frozen_cycle_ids.clear()
                self._last_presented_candidate_ids.clear()
                self._cycle_invalidated = True
                return FusedGazeState(
                    timestamp=timestamp,
                    filtered_raw_point=filtered_raw_point,
                    fused_point=filtered_raw_point,
                    sigma_x=eval_sx,
                    sigma_y=eval_sy,
                    motion_state=motion_state,
                    snapped_target=None,
                    top_candidates=[],
                    snap_confidence=0.0,
                    reading_vertical_drift_pt=self._current_reading_drift_pt,
                    is_calibrated=is_calibrated,
                )

            best = sorted_scores[0]
            base_sorted = sorted(scores, key=lambda e: e[2], reverse=True)
            filtered_for_cycle = [
                e
                for e in base_sorted
                if not (has_nearby_ax and e[0].kind == ScreenTargetKind.VISUAL_SALIENCY_PEAK)
                and e[2] > bg_weight * 0.40
            ]
            top_entries = (filtered_for_cycle or base_sorted)[:3]
            score_by_id = {e[0].id: e for e in scores}

            if candidate_cycle_offset == 0 or self._cycle_invalidated:
                self._frozen_cycle_ids.clear()
            else:
                if not self._frozen_cycle_ids:
                    seeded = [score_by_id[i] for i in self._last_presented_candidate_ids if i in score_by_id]
                    if len(seeded) >= 2:
                        top_entries = seeded
                        self._frozen_cycle_ids = [e[0].id for e in seeded]
                    else:
                        self._frozen_cycle_ids = [e[0].id for e in top_entries]
                else:
                    reordered = [score_by_id[i] for i in self._frozen_cycle_ids if i in score_by_id]
                    if len(reordered) >= 2:
                        top_entries = reordered
                    else:
                        self._frozen_cycle_ids.clear()
                        self._cycle_invalidated = True

            effective_cycle_offset = 0 if self._cycle_invalidated else candidate_cycle_offset
            top_candidate_targets = [e[0] for e in top_entries]

            best_post = best[1] / max(1e-9, total_weight)
            fg_prob = 1.0 - (bg_weight / max(1e-9, total_weight))
            target_vs_bg = best[1] / max(1e-9, best[1] + bg_weight)
            beats_bg = best[1] > bg_weight * 1.08 and fg_prob >= 0.56

            can_engage_cycle = (
                (best_post >= self.keep_lock_posterior or beats_bg)
                if self._locked_target is not None
                else (best_post >= self.min_snap_posterior or beats_bg)
            )

            active_entry: Optional[tuple[ScreenTarget, float, float, Point]] = None
            if effective_cycle_offset > 0 and len(top_entries) > 1 and can_engage_cycle:
                chosen = top_entries[effective_cycle_offset % len(top_entries)]
                self._pending_switch_id = None
                self._pending_switch_frames = 0
                self._pending_drop_frames = 0
                active_entry = (
                    chosen[0],
                    chosen[1] / max(1e-9, total_weight),
                    chosen[1] / max(1e-9, chosen[1] + bg_weight),
                    chosen[3],
                )
            elif wrapped_origin_id is not None and wrapped_origin_id in score_by_id and can_engage_cycle:
                origin = score_by_id[wrapped_origin_id]
                self._pending_switch_id = None
                self._pending_switch_frames = 0
                self._pending_drop_frames = 0
                active_entry = (
                    origin[0],
                    origin[1] / max(1e-9, total_weight),
                    origin[1] / max(1e-9, origin[1] + bg_weight),
                    origin[3],
                )
            elif self._locked_target is not None and self._locked_target.id in score_by_id:
                prev_score = score_by_id[self._locked_target.id]
                prev_post = prev_score[1] / max(1e-9, total_weight)
                prev_vs_bg = prev_score[1] / max(1e-9, prev_score[1] + bg_weight)
                prev_still_valid = prev_post >= self.keep_lock_posterior or prev_score[1] > bg_weight * 0.85
                if best[0].id == self._locked_target.id:
                    self._pending_switch_id = None
                    self._pending_switch_frames = 0
                    if prev_still_valid or beats_bg:
                        self._pending_drop_frames = 0
                        active_entry = (best[0], best_post, target_vs_bg, best[3])
                    else:
                        self._pending_drop_frames += 1
                        active_entry = (
                            None
                            if self._pending_drop_frames >= 2
                            else (prev_score[0], prev_post, prev_vs_bg, prev_score[3])
                        )
                elif best_post >= self.min_snap_posterior or beats_bg:
                    if self._pending_switch_id == best[0].id:
                        self._pending_switch_frames += 1
                    else:
                        self._pending_switch_id = best[0].id
                        self._pending_switch_frames = 1
                    if self._pending_switch_frames >= 2 or best[1] > prev_score[1] * 1.8:
                        self._pending_switch_id = None
                        self._pending_switch_frames = 0
                        self._pending_drop_frames = 0
                        active_entry = (best[0], best_post, target_vs_bg, best[3])
                    else:
                        active_entry = (prev_score[0], prev_post, prev_vs_bg, prev_score[3])
                elif prev_still_valid:
                    self._pending_switch_id = None
                    self._pending_switch_frames = 0
                    self._pending_drop_frames = 0
                    active_entry = (prev_score[0], prev_post, prev_vs_bg, prev_score[3])
                else:
                    self._pending_drop_frames += 1
                    active_entry = (
                        None
                        if self._pending_drop_frames >= 2
                        else (prev_score[0], prev_post, prev_vs_bg, prev_score[3])
                    )
            else:
                self._pending_switch_id = None
                self._pending_switch_frames = 0
                self._pending_drop_frames = 0
                if best_post >= self.min_snap_posterior or beats_bg:
                    active_entry = (best[0], best_post, target_vs_bg, best[3])

            if active_entry is None:
                self._locked_target = None
                self._last_top_candidates = top_candidate_targets
                self._last_snap_confidence = best_post
                self._frozen_cycle_ids.clear()
                self._last_presented_candidate_ids.clear()
                self._cycle_invalidated = True
                decay = math.exp(-dt / max(0.02, self.pull_smoothing_tau))
                self._smoothed_pull_x *= decay
                self._smoothed_pull_y *= decay
                if math.hypot(self._smoothed_pull_x, self._smoothed_pull_y) < 0.5:
                    self._smoothed_pull_x = 0.0
                    self._smoothed_pull_y = 0.0
                return FusedGazeState(
                    timestamp=timestamp,
                    filtered_raw_point=filtered_raw_point,
                    fused_point=Point(
                        filtered_raw_point.x + self._smoothed_pull_x,
                        filtered_raw_point.y + self._smoothed_pull_y,
                    ),
                    sigma_x=eval_sx,
                    sigma_y=eval_sy,
                    motion_state=motion_state,
                    snapped_target=None,
                    top_candidates=top_candidate_targets,
                    snap_confidence=best_post,
                    reading_vertical_drift_pt=self._current_reading_drift_pt,
                    is_calibrated=is_calibrated,
                )

            w_target, w_post, w_vs_bg, w_anchor = active_entry
            switched_new = self._locked_target is None or self._locked_target.id != w_target.id
            self._locked_target = w_target

            if effective_cycle_offset == 0:
                existing_idx = next((i for i, t in enumerate(top_candidate_targets) if t.id == w_target.id), None)
                if existing_idx is not None:
                    if existing_idx != 0:
                        moved = top_candidate_targets.pop(existing_idx)
                        top_candidate_targets.insert(0, moved)
                else:
                    top_candidate_targets.insert(0, w_target)
                    top_candidate_targets = top_candidate_targets[:3]
                self._last_presented_candidate_ids = [t.id for t in top_candidate_targets]

            if motion_state == EyeMotionState.READING_SWEEP and w_target.kind == ScreenTargetKind.TEXT_LINE:
                obs_drift_y = w_target.frame.mid_y - filtered_raw_point.y
                if abs(obs_drift_y) < sy * 1.6:
                    self._reading_drift_history.append(obs_drift_y)
                    if len(self._reading_drift_history) > 15:
                        self._reading_drift_history.pop(0)
                    s_hist = sorted(self._reading_drift_history)
                    self._current_reading_drift_pt = s_hist[len(s_hist) // 2]

            display_conf = max(w_post, 0.5 * (w_post + w_vs_bg))
            blend = min(0.95, max(0.55, w_vs_bg))
            target_dx = (w_anchor.x - filtered_raw_point.x) * blend
            target_dy = (w_anchor.y - filtered_raw_point.y) * blend
            pull_mahal = math.hypot(target_dx / sx, target_dy / sy)
            if pull_mahal > self.max_pull_sigma:
                scale = self.max_pull_sigma / pull_mahal
                target_dx *= scale
                target_dy *= scale

            ease_alpha = 1.0 if (switched_new and dt > 0.20) else (1.0 - math.exp(-dt / max(0.02, self.pull_smoothing_tau)))
            self._smoothed_pull_x += ease_alpha * (target_dx - self._smoothed_pull_x)
            self._smoothed_pull_y += ease_alpha * (target_dy - self._smoothed_pull_y)

            smooth_mahal = math.hypot(self._smoothed_pull_x / sx, self._smoothed_pull_y / sy)
            if smooth_mahal > self.max_pull_sigma:
                scale = self.max_pull_sigma / smooth_mahal
                self._smoothed_pull_x *= scale
                self._smoothed_pull_y *= scale

            self._last_top_candidates = top_candidate_targets
            self._last_snap_confidence = display_conf

            return FusedGazeState(
                timestamp=timestamp,
                filtered_raw_point=filtered_raw_point,
                fused_point=Point(
                    filtered_raw_point.x + self._smoothed_pull_x,
                    filtered_raw_point.y + self._smoothed_pull_y,
                ),
                sigma_x=eval_sx,
                sigma_y=eval_sy,
                motion_state=motion_state,
                snapped_target=w_target,
                top_candidates=top_candidate_targets,
                snap_confidence=display_conf,
                reading_vertical_drift_pt=self._current_reading_drift_pt,
                is_calibrated=is_calibrated,
            )
