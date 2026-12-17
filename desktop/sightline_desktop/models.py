"""Canonical data models and 57-D feature builder matching macOS SightlineCore."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


@dataclass(frozen=True)
class Point:
    x: float = 0.0
    y: float = 0.0

    @property
    def is_finite(self) -> bool:
        return math.isfinite(self.x) and math.isfinite(self.y)


@dataclass(frozen=True)
class Rect:
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0

    @property
    def min_x(self) -> float:
        return self.x

    @property
    def min_y(self) -> float:
        return self.y

    @property
    def max_x(self) -> float:
        return self.x + self.width

    @property
    def max_y(self) -> float:
        return self.y + self.height

    @property
    def mid_x(self) -> float:
        return self.x + 0.5 * self.width

    @property
    def mid_y(self) -> float:
        return self.y + 0.5 * self.height

    @property
    def center(self) -> Point:
        return Point(self.mid_x, self.mid_y)

    @property
    def is_valid_non_negative(self) -> bool:
        return (
            math.isfinite(self.x)
            and math.isfinite(self.y)
            and math.isfinite(self.width)
            and math.isfinite(self.height)
            and self.width >= 0.0
            and self.height >= 0.0
        )

    @property
    def is_positive(self) -> bool:
        return self.is_valid_non_negative and self.width > 0.0 and self.height > 0.0

    def contains(self, pt: Point) -> bool:
        return self.min_x <= pt.x <= self.max_x and self.min_y <= pt.y <= self.max_y

    def inset_by(self, dx: float, dy: float) -> Rect:
        return Rect(self.x + dx, self.y + dy, self.width - 2.0 * dx, self.height - 2.0 * dy)

    def intersects(self, other: Rect) -> bool:
        return not (
            self.max_x <= other.min_x
            or other.max_x <= self.min_x
            or self.max_y <= other.min_y
            or other.max_y <= self.min_y
        )

    def intersection(self, other: Rect) -> Rect:
        x0 = max(self.min_x, other.min_x)
        y0 = max(self.min_y, other.min_y)
        x1 = min(self.max_x, other.max_x)
        y1 = min(self.max_y, other.max_y)
        if x1 <= x0 or y1 <= y0:
            return Rect(0.0, 0.0, 0.0, 0.0)
        return Rect(x0, y0, x1 - x0, y1 - y0)


@dataclass(frozen=True)
class DisplayMetrics:
    """Active display geometry.

    Canonical coordinates in Sightline are Top-Left Display Points (DIPs = physical_px / scale),
    matching Qt logical coordinates and macOS SightlineCore thresholds at any Windows DPI scaling.
    `physical_frame` holds the exact Win32 physical pixel rect for Win32/UIA/mss conversion.
    """

    display_id: int = 0
    name: str = "Primary Display"
    frame_top_left: Rect = field(default_factory=lambda: Rect(0.0, 0.0, 1920.0, 1080.0))
    physical_frame: Rect = field(default_factory=lambda: Rect(0.0, 0.0, 1920.0, 1080.0))
    physical_width_mm: float = 345.0
    physical_height_mm: float = 194.0
    backing_scale_factor: float = 1.0

    @property
    def points_per_cm_x(self) -> float:
        if (
            not math.isfinite(self.physical_width_mm)
            or not math.isfinite(self.frame_top_left.width)
            or self.physical_width_mm <= 1.0
            or self.frame_top_left.width <= 1.0
        ):
            return 50.0
        return self.frame_top_left.width / (self.physical_width_mm / 10.0)

    @property
    def points_per_cm_y(self) -> float:
        if (
            not math.isfinite(self.physical_height_mm)
            or not math.isfinite(self.frame_top_left.height)
            or self.physical_height_mm <= 1.0
            or self.frame_top_left.height <= 1.0
        ):
            return 50.0
        return self.frame_top_left.height / (self.physical_height_mm / 10.0)

    @property
    def average_points_per_cm(self) -> float:
        return 0.5 * (self.points_per_cm_x + self.points_per_cm_y)

    def points_to_cm(self, delta_pt: Point) -> float:
        if not delta_pt.is_finite:
            return 0.0
        dx_cm = delta_pt.x / self.points_per_cm_x
        dy_cm = delta_pt.y / self.points_per_cm_y
        return math.hypot(dx_cm, dy_cm)

    def cm_to_degrees(self, cm: float, viewing_distance_cm: float) -> float:
        if not math.isfinite(cm):
            return 0.0
        safe_dist = viewing_distance_cm if math.isfinite(viewing_distance_cm) else 60.0
        d = max(25.0, safe_dist)
        return math.atan2(cm, d) * 180.0 / math.pi

    def degrees_to_points(self, degrees: float, viewing_distance_cm: float) -> float:
        if not math.isfinite(degrees):
            return 0.0
        clamped_deg = max(-85.0, min(85.0, degrees))
        safe_dist = viewing_distance_cm if math.isfinite(viewing_distance_cm) else 60.0
        d = max(25.0, safe_dist)
        cm = d * math.tan(clamped_deg * math.pi / 180.0)
        return cm * self.average_points_per_cm


@dataclass(frozen=True)
class HeadPose:
    """6DoF head pose in canonical Sightline conventions:
    - yaw (rad): + = user turning RIGHT
    - pitch (rad): + = user tilting head UP
    - roll (rad): + = clockwise in top-left image coords
    - face_center_x: mirrored user perspective [0, 1] (+ = user right)
    - face_center_y: top-left image Y [0, 1] (+ = down)
    """

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    face_center_x: float = 0.5
    face_center_y: float = 0.5
    face_width_norm: float = 0.25
    estimated_distance_cm: float = 60.0


@dataclass(frozen=True)
class EyePatchFeatures:
    left_iris_offset: Point = field(default_factory=Point)
    right_iris_offset: Point = field(default_factory=Point)
    left_vision_pupil_offset: Point = field(default_factory=Point)
    right_vision_pupil_offset: Point = field(default_factory=Point)
    corneal_reflection_offset: Point = field(default_factory=Point)
    left_ear: float = 0.28
    right_ear: float = 0.28
    upper_lid_offset: float = -0.22
    is_blinking: bool = False
    iris_confidence: float = 1.0

    @property
    def mean_ear(self) -> float:
        return 0.5 * (self.left_ear + self.right_ear)


@dataclass(frozen=True)
class NeuralGazeOutput:
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    eye_yaw_deg: float = 0.0
    eye_pitch_deg: float = 0.0
    tr_yaw_deg: Optional[float] = None
    tr_pitch_deg: Optional[float] = None
    ray_screen_x_cm: float = 0.0
    ray_screen_y_cm: float = 0.0
    tr_ray_screen_x_cm: float = 0.0
    tr_ray_screen_y_cm: float = 0.0
    has_transformer_model: bool = False
    yaw_std_deg: float = 5.0
    pitch_std_deg: float = 5.0
    embedding: tuple[float, ...] = field(default_factory=lambda: (0.0,) * 6)
    eye_embedding: tuple[float, ...] = field(default_factory=lambda: (0.0,) * 6)
    tr_embedding: tuple[float, ...] = field(default_factory=lambda: (0.0,) * 8)
    inference_ms: float = 0.0
    backend_label: str = "GazeTR + MPIIFaceGaze + EyeCNN (ONNX)"

    @property
    def effective_tr_yaw_deg(self) -> float:
        return self.yaw_deg if self.tr_yaw_deg is None else self.tr_yaw_deg

    @property
    def effective_tr_pitch_deg(self) -> float:
        return self.pitch_deg if self.tr_pitch_deg is None else self.tr_pitch_deg


@dataclass(frozen=True)
class GazeObservation:
    timestamp: float
    head_pose: HeadPose
    eye_features: EyePatchFeatures
    neural: NeuralGazeOutput
    screen_brightness_centroid: Point = field(default_factory=lambda: Point(0.5, 0.5))
    total_pipeline_ms: float = 0.0

    def build_feature_vector(self) -> list[float]:
        """Exact 57-D v6 feature vector matching macOS SightlineCore 1:1."""
        ny = self.neural.yaw_deg / 35.0
        np_ = self.neural.pitch_deg / 35.0
        ey = self.neural.eye_yaw_deg / 35.0
        ep = self.neural.eye_pitch_deg / 35.0
        tr_yaw = self.neural.effective_tr_yaw_deg
        tr_pitch = self.neural.effective_tr_pitch_deg
        ty = tr_yaw / 35.0
        tp = tr_pitch / 35.0

        dist_cm = max(25.0, min(130.0, self.head_pose.estimated_distance_cm))
        has_face_ray = self.neural.ray_screen_x_cm != 0.0 or self.neural.ray_screen_y_cm != 0.0
        ray_x = (
            self.neural.ray_screen_x_cm / 20.0
            if has_face_ray
            else dist_cm * math.tan(max(-1.1, min(1.1, self.neural.yaw_deg * math.pi / 180.0))) / 20.0
        )
        ray_y = (
            self.neural.ray_screen_y_cm / 20.0
            if has_face_ray
            else dist_cm * math.tan(max(-1.1, min(1.1, -self.neural.pitch_deg * math.pi / 180.0))) / 20.0
        )
        has_tr_ray = self.neural.tr_ray_screen_x_cm != 0.0 or self.neural.tr_ray_screen_y_cm != 0.0
        tr_ray_x = (
            self.neural.tr_ray_screen_x_cm / 20.0
            if has_tr_ray
            else dist_cm * math.tan(max(-1.1, min(1.1, tr_yaw * math.pi / 180.0))) / 20.0
        )
        tr_ray_y = (
            self.neural.tr_ray_screen_y_cm / 20.0
            if has_tr_ray
            else dist_cm * math.tan(max(-1.1, min(1.1, -tr_pitch * math.pi / 180.0))) / 20.0
        )

        left_vis_x = self.eye_features.left_vision_pupil_offset.x
        right_vis_x = self.eye_features.right_vision_pupil_offset.x
        left_vis_y = self.eye_features.left_vision_pupil_offset.y
        right_vis_y = self.eye_features.right_vision_pupil_offset.y
        avg_vis_x = 0.5 * (left_vis_x + right_vis_x)
        avg_vis_y = 0.5 * (left_vis_y + right_vis_y)

        left_iris_x = self.eye_features.left_iris_offset.x
        right_iris_x = self.eye_features.right_iris_offset.x
        avg_iris_x = 0.5 * (left_iris_x + right_iris_x)
        avg_iris_y = 0.5 * (self.eye_features.left_iris_offset.y + self.eye_features.right_iris_offset.y)

        glint_x = self.eye_features.corneal_reflection_offset.x
        glint_y = self.eye_features.corneal_reflection_offset.y
        bright_x = (
            self.screen_brightness_centroid.x - 0.5
            if math.isfinite(self.screen_brightness_centroid.x)
            else 0.0
        )
        coupled_glint_x = glint_x - 0.08 * bright_x

        hy = self.head_pose.yaw
        hp = self.head_pose.pitch
        hr = self.head_pose.roll
        fx = self.head_pose.face_center_x - 0.5
        fy = self.head_pose.face_center_y - 0.5
        inv_depth = 60.0 / dist_cm - 1.0

        v: list[float] = [
            1.0,
            avg_vis_x,
            avg_vis_y,
            left_vis_x,
            right_vis_x,
            left_vis_y,
            right_vis_y,
            avg_iris_x,
            avg_iris_y,
            left_iris_x,
            right_iris_x,
            self.eye_features.mean_ear - 0.28,
            self.eye_features.upper_lid_offset + 0.22,
            glint_x,
            glint_y,
            coupled_glint_x,
            ny,
            np_,
            ey,
            ep,
            ty,
            tp,
            ray_x,
            ray_y,
            tr_ray_x,
            tr_ray_y,
            ny * ny,
            np_ * np_,
            ny * np_,
            np_ * np_ * np_,
            ty * ty,
            tp * tp,
            ty * tp,
            tp * tp * tp,
            avg_vis_x * avg_vis_x,
            avg_vis_y * avg_vis_y,
            avg_vis_x * avg_vis_y,
            hy,
            hp,
            hr,
            fx,
            fy,
            inv_depth,
        ]
        for i in range(4):
            v.append(float(self.neural.embedding[i]) if i < len(self.neural.embedding) else 0.0)
        for i in range(4):
            v.append(float(self.neural.eye_embedding[i]) if i < len(self.neural.eye_embedding) else 0.0)
        for i in range(6):
            v.append(float(self.neural.tr_embedding[i]) if i < len(self.neural.tr_embedding) else 0.0)
        return v

    @property
    def pose_vector(self) -> list[float]:
        return [
            self.head_pose.yaw,
            self.head_pose.pitch,
            self.head_pose.roll,
            self.head_pose.face_center_x,
            self.head_pose.face_center_y,
            self.head_pose.estimated_distance_cm / 60.0,
        ]


class CalibrationSampleSource(str, Enum):
    EXPLICIT_DOT = "explicitDot"
    SMOOTH_PURSUIT = "smoothPursuit"
    IMPLICIT_CLICK = "implicitClick"
    IMPLICIT_CARET = "implicitCaret"


@dataclass(frozen=True)
class CalibrationSample:
    timestamp: float
    features: list[float]
    pose_vector: list[float]
    target_norm: Point
    weight: float
    source: CalibrationSampleSource
    group_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "features": self.features,
            "poseVector": self.pose_vector,
            "targetNorm": {"x": self.target_norm.x, "y": self.target_norm.y},
            "weight": self.weight,
            "source": self.source.value,
            "groupID": self.group_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> CalibrationSample:
        t = d["targetNorm"]
        return cls(
            timestamp=float(d["timestamp"]),
            features=[float(x) for x in d["features"]],
            pose_vector=[float(x) for x in d["poseVector"]],
            target_norm=Point(float(t["x"]), float(t["y"])),
            weight=float(d["weight"]),
            source=CalibrationSampleSource(d["source"]),
            group_id=d.get("groupID"),
        )


@dataclass(frozen=True)
class CalibratedGaze:
    timestamp: float
    raw_point: Point
    sigma_x: float
    sigma_y: float
    is_calibrated: bool
    confidence: float


class ScreenTargetKind(str, Enum):
    BUTTON = "button"
    LINK = "link"
    TAB = "tab"
    TEXT_FIELD = "textField"
    TEXT_LINE = "textLine"
    MENU_ITEM = "menuItem"
    LIST_ROW = "listRow"
    IMAGE_OR_VIDEO = "imageOrVideo"
    VISUAL_SALIENCY_PEAK = "visualSaliencyPeak"
    MOTION_TRANSIENT = "motionTransient"
    GENERIC_CONTROL = "genericControl"


@dataclass(frozen=True)
class ScreenTarget:
    id: str
    kind: ScreenTargetKind
    frame: Rect
    app_name: str
    role: str
    title: str
    base_prior: float = 1.0
    dynamic_boost: float = 0.0

    @property
    def center(self) -> Point:
        return self.frame.center


class EyeMotionState(str, Enum):
    FIXATION = "fixation"
    SACCADE = "saccade"
    READING_SWEEP = "readingSweep"
    BLINK = "blink"


@dataclass(frozen=True)
class FusedGazeState:
    timestamp: float
    filtered_raw_point: Point
    fused_point: Point
    sigma_x: float
    sigma_y: float
    motion_state: EyeMotionState
    snapped_target: Optional[ScreenTarget]
    top_candidates: list[ScreenTarget] = field(default_factory=list)
    snap_confidence: float = 0.0
    dwell_progress: float = 0.0
    reading_vertical_drift_pt: float = 0.0
    is_calibrated: bool = False


@dataclass(frozen=True)
class VerificationReport:
    timestamp: float
    mean_error_degrees: float
    mean_error_cm: float
    mean_error_points: float
    precision_sd_degrees: float
    sample_count: int


@dataclass(frozen=True)
class AgentFixationRecord:
    target: Optional[ScreenTarget]
    gaze_point: Point
    started_at: float
    last_seen_at: float
    snap_confidence: float

    @property
    def dwell_seconds(self) -> float:
        return max(0.0, self.last_seen_at - self.started_at)

    @property
    def display_label(self) -> str:
        from .agent_gaze_context import friendly_role_name

        if self.target is not None:
            role = friendly_role_name(self.target.role)
            cleaned = self.target.title.replace("\n", " ").strip()
            if not cleaned:
                title_part = role
            elif len(cleaned) <= 44:
                title_part = f'"{cleaned}"'
            else:
                title_part = f'"{cleaned[:41]}…"'
            app = self.target.app_name or "Screen"
            if not cleaned:
                return f"{app} · {role}"
            return f"{app} · {title_part} · {role}"
        x = round(self.gaze_point.x) if math.isfinite(self.gaze_point.x) else 0
        y = round(self.gaze_point.y) if math.isfinite(self.gaze_point.y) else 0
        return f"Canvas · ({x}, {y})"

    @property
    def compact_label(self) -> str:
        from .agent_gaze_context import friendly_role_name

        if self.target is not None:
            role = friendly_role_name(self.target.role)
            cleaned = self.target.title.replace("\n", " ").strip()
            if not cleaned:
                title_part = role
            elif len(cleaned) <= 28:
                title_part = f'"{cleaned}"'
            else:
                title_part = f'"{cleaned[:25]}…"'
            if not self.target.app_name:
                return title_part
            return f"{self.target.app_name}: {title_part}"
        x = round(self.gaze_point.x) if math.isfinite(self.gaze_point.x) else 0
        y = round(self.gaze_point.y) if math.isfinite(self.gaze_point.y) else 0
        return f"Canvas ({x}, {y})"


@dataclass(frozen=True)
class AgentGazeContext:
    current_fixation: Optional[AgentFixationRecord] = None
    previous_fixation: Optional[AgentFixationRecord] = None
    pinned_fixation: Optional[AgentFixationRecord] = None
    captured_at: float = 0.0

    @property
    def previous_fixation_age_seconds(self) -> Optional[float]:
        if self.previous_fixation is None:
            return None
        return max(0.0, self.captured_at - self.previous_fixation.last_seen_at)

    def formatted_prompt_snippet(self) -> str:
        parts: list[str] = []
        if self.pinned_fixation is not None:
            parts.append(f"Pinned: {self.pinned_fixation.display_label}")
        if self.current_fixation is not None:
            parts.append(
                f"Looking at: {self.current_fixation.display_label} "
                f"(dwell {self.current_fixation.dwell_seconds:.1f}s)"
            )
        if self.previous_fixation is not None and self.previous_fixation_age_seconds is not None:
            parts.append(
                f"Previously: {self.previous_fixation.compact_label} "
                f"({self.previous_fixation_age_seconds:.1f}s ago)"
            )
        if not parts:
            return "[Sightline Gaze Context: No active fixation]"
        return "[Sightline Gaze Context | " + " | ".join(parts) + "]"


EMPTY_AGENT_CONTEXT = AgentGazeContext()


@dataclass(frozen=True)
class TelemetrySnapshot:
    fps: float = 0.0
    neural_ms: float = 0.0
    neural_backend_name: str = "Geometric Mode"
    total_pipeline_ms: float = 0.0
    viewing_distance_cm: float = 60.0
    head_pose: HeadPose = field(default_factory=HeadPose)
    eye_features: EyePatchFeatures = field(default_factory=EyePatchFeatures)
    fused: FusedGazeState = field(
        default_factory=lambda: FusedGazeState(
            timestamp=0.0,
            filtered_raw_point=Point(),
            fused_point=Point(),
            sigma_x=80.0,
            sigma_y=80.0,
            motion_state=EyeMotionState.FIXATION,
            snapped_target=None,
            snap_confidence=0.0,
            is_calibrated=False,
        )
    )
    explicit_calibration_count: int = 0
    implicit_calibration_count: int = 0
    loo_error_degrees: Optional[float] = None
    last_verification: Optional[VerificationReport] = None
    candidate_target_count: int = 0
    visible_targets: list[ScreenTarget] = field(default_factory=list)
    active_display: DisplayMetrics = field(default_factory=DisplayMetrics)
    is_face_detected: bool = False
    status_message: str = "Ready"
    agent_context: AgentGazeContext = field(default_factory=lambda: EMPTY_AGENT_CONTEXT)
