"""Thread-safe fixation history & pin tracker powering OpenAI Skydive / AI agent gaze context."""

from __future__ import annotations

import math
import threading
from typing import Optional

from .models import (
    AgentFixationRecord,
    AgentGazeContext,
    EyeMotionState,
    FusedGazeState,
    Point,
    ScreenTarget,
)

SKYDIVE_CUSTOM_INSTRUCTIONS: str = """I run Sightline, a real-time eye-tracking overlay that shows exactly where my eyes are looking directly on screen so you have live gaze context while I speak or type.

How to read the Sightline visual markers:
- Live Eye Reticle (vivid magenta hollow crosshair ring + "USER EYES" pill): Marks the exact spot on screen my eyes are looking at right now.
- Pinned Eye Target (optional gold hollow crosshair ring labeled "PINNED EYE TARGET"): Appears only when I explicitly lock a spot for you (Alt + G). Always prioritize a Pinned Eye Target if one is visible.
- Optional Corner "USER EYES" Card: If shown in a top corner, displays the desktop Accessibility metadata (app name, element title, and control type) under my gaze.

How to use this gaze context:
- When I use deictic references like "this", "that", "here", "click it", "explain that", or "move this over there", resolve them to whatever sits under the magenta "USER EYES" reticle synchronized with when I spoke (or under "PINNED EYE TARGET" if pinned).
- Never click or interact with Sightline's "USER EYES" tags or overlays—they are click-through annotations. Always click the underlying app element at the center of the reticle."""


_ROLE_MAP: dict[str, str] = {
    # Windows UI Automation ControlType names
    "ButtonControl": "Button",
    "SplitButtonControl": "Button",
    "HyperlinkControl": "Link",
    "TabItemControl": "Tab",
    "EditControl": "Input",
    "ComboBoxControl": "Input",
    "DocumentControl": "Text",
    "TextControl": "Text",
    "MenuItemControl": "Menu",
    "CheckBoxControl": "Checkbox",
    "RadioButtonControl": "Radio",
    "ListItemControl": "Item",
    "TreeItemControl": "Item",
    "DataItemControl": "Item",
    "ImageControl": "Image",
    "SliderControl": "Slider",
    "TextCaret": "Caret",
    # Linux AT-SPI2 role names
    "push button": "Button",
    "toggle button": "Button",
    "check box": "Checkbox",
    "radio button": "Radio",
    "link": "Link",
    "page tab": "Tab",
    "entry": "Input",
    "password text": "Input",
    "combo box": "Input",
    "menu item": "Menu",
    "list item": "Item",
    "table cell": "Item",
    "tree item": "Item",
    "text": "Text",
    "paragraph": "Text",
    "label": "Text",
    "heading": "Text",
    "image": "Image",
    "slider": "Slider",
    # macOS AX compatibility aliases
    "AXButton": "Button",
    "AXPopUpButton": "Button",
    "AXMenuButton": "Button",
    "AXLink": "Link",
    "AXTab": "Tab",
    "AXTextField": "Input",
    "AXSearchField": "Input",
    "AXComboBox": "Input",
    "AXTextCaret": "Caret",
    "AXTextArea": "Text",
    "AXMenuItem": "Menu",
    "AXCheckBox": "Checkbox",
    "AXRadioButton": "Radio",
    "AXRow": "Item",
    "AXStaticText": "Text",
    "AXTextLine": "Text",
    "AXImage": "Image",
    "AXSlider": "Slider",
}


def friendly_role_name(raw_role: str) -> str:
    if raw_role in _ROLE_MAP:
        return _ROLE_MAP[raw_role]
    if raw_role.endswith("Control") and len(raw_role) > 7:
        return raw_role[:-7]
    if raw_role.startswith("AX") and len(raw_role) > 2:
        return raw_role[2:]
    return raw_role or "Element"


def is_agent_companion_app(app_name: str) -> bool:
    lower = app_name.lower()
    return "chatgpt" in lower or "skydive" in lower or "openai" in lower


class AgentGazeContextTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: Optional[AgentFixationRecord] = None
        self._previous: Optional[AgentFixationRecord] = None
        self._pinned: Optional[AgentFixationRecord] = None
        self._blink_started_at: float = 0.0
        self._last_host_time: float = 0.0

        self.min_previous_dwell_seconds: float = 0.22
        self.previous_retention_seconds: float = 3.5
        self.agent_glance_retention_seconds: float = 6.5
        self.canvas_cluster_radius_pt: float = 72.0
        self.max_blink_bridge_seconds: float = 0.45

    def reset(self, clear_pin: bool = True) -> None:
        with self._lock:
            self._current = None
            self._previous = None
            if clear_pin:
                self._pinned = None
            self._blink_started_at = 0.0
            self._last_host_time = 0.0

    def toggle_pin(self, now: float) -> Optional[AgentFixationRecord]:
        with self._lock:
            if self._pinned is not None:
                self._pinned = None
                return None
            source = self._current or self._previous
            if source is None:
                return None
            locked = AgentFixationRecord(
                target=source.target,
                gaze_point=source.gaze_point,
                started_at=source.started_at,
                last_seen_at=now,
                snap_confidence=source.snap_confidence,
            )
            self._pinned = locked
            return locked

    def clear_pin(self) -> None:
        with self._lock:
            self._pinned = None

    def latest_snapshot(self, now: float) -> AgentGazeContext:
        with self._lock:
            active_prev = self._valid_previous_locked(now, self._current.target if self._current else None)
            return AgentGazeContext(
                current_fixation=self._current,
                previous_fixation=active_prev,
                pinned_fixation=self._pinned,
                captured_at=now,
            )

    def update(self, fused: FusedGazeState, now: float) -> AgentGazeContext:
        with self._lock:
            if not fused.fused_point.is_finite:
                active_prev = self._valid_previous_locked(now, self._current.target if self._current else None)
                return AgentGazeContext(
                    current_fixation=self._current,
                    previous_fixation=active_prev,
                    pinned_fixation=self._pinned,
                    captured_at=now,
                )

            if fused.motion_state == EyeMotionState.BLINK:
                if self._blink_started_at <= 0.0:
                    self._blink_started_at = now
                blink_age = now - self._blink_started_at
                if blink_age <= self.max_blink_bridge_seconds and self._current is not None and self._last_host_time > 0.0:
                    gap = max(0.0, now - self._last_host_time)
                    cur = self._current
                    self._current = AgentFixationRecord(
                        target=cur.target,
                        gaze_point=cur.gaze_point,
                        started_at=cur.started_at + gap,
                        last_seen_at=now,
                        snap_confidence=cur.snap_confidence,
                    )
                elif blink_age > self.max_blink_bridge_seconds:
                    self._promote_current_locked(replacing_with=None)
                    self._current = None
                self._last_host_time = now
                active_prev = self._valid_previous_locked(now, self._current.target if self._current else None)
                return AgentGazeContext(
                    current_fixation=self._current,
                    previous_fixation=active_prev,
                    pinned_fixation=self._pinned,
                    captured_at=now,
                )

            self._blink_started_at = 0.0

            if fused.motion_state == EyeMotionState.SACCADE:
                self._last_host_time = now
                active_prev = self._valid_previous_locked(now, self._current.target if self._current else None)
                return AgentGazeContext(
                    current_fixation=self._current,
                    previous_fixation=active_prev,
                    pinned_fixation=self._pinned,
                    captured_at=now,
                )

            incoming = fused.snapped_target
            if self._current is not None and self._is_same_fixation(self._current, incoming, fused.fused_point):
                cur = self._current
                blended = Point(
                    cur.gaze_point.x * 0.7 + fused.fused_point.x * 0.3,
                    cur.gaze_point.y * 0.7 + fused.fused_point.y * 0.3,
                )
                self._current = AgentFixationRecord(
                    target=incoming or cur.target,
                    gaze_point=incoming.center if incoming is not None else blended,
                    started_at=cur.started_at,
                    last_seen_at=now,
                    snap_confidence=max(cur.snap_confidence * 0.5 + fused.snap_confidence * 0.5, fused.snap_confidence),
                )
            else:
                self._promote_current_locked(replacing_with=incoming)
                self._current = AgentFixationRecord(
                    target=incoming,
                    gaze_point=incoming.center if incoming is not None else fused.fused_point,
                    started_at=now,
                    last_seen_at=now,
                    snap_confidence=fused.snap_confidence,
                )

            self._last_host_time = now
            active_prev = self._valid_previous_locked(now, self._current.target if self._current else None)
            return AgentGazeContext(
                current_fixation=self._current,
                previous_fixation=active_prev,
                pinned_fixation=self._pinned,
                captured_at=now,
            )

    def _is_same_fixation(
        self,
        existing: AgentFixationRecord,
        incoming_target: Optional[ScreenTarget],
        incoming_point: Point,
    ) -> bool:
        a, b = existing.target, incoming_target
        if a is not None and b is not None:
            if a.id == b.id:
                return True
            if a.app_name == b.app_name and a.role == b.role and a.title and a.title == b.title:
                if math.hypot(a.center.x - b.center.x, a.center.y - b.center.y) < 24.0:
                    return True
            return False
        if a is None and b is None:
            return math.hypot(existing.gaze_point.x - incoming_point.x, existing.gaze_point.y - incoming_point.y) <= self.canvas_cluster_radius_pt
        return False

    def _promote_current_locked(self, replacing_with: Optional[ScreenTarget]) -> None:
        cur = self._current
        if cur is None:
            return
        if cur.target is not None and is_agent_companion_app(cur.target.app_name):
            return
        if cur.dwell_seconds < self.min_previous_dwell_seconds:
            return
        if replacing_with is not None and cur.target is not None and replacing_with.id == cur.target.id:
            return
        self._previous = cur

    def _valid_previous_locked(self, now: float, current_target: Optional[ScreenTarget]) -> Optional[AgentFixationRecord]:
        prev = self._previous
        if prev is None:
            return None
        if current_target is not None and prev.target is not None and current_target.id == prev.target.id:
            return None
        age = max(0.0, now - prev.last_seen_at)
        glancing = current_target is not None and is_agent_companion_app(current_target.app_name)
        limit = self.agent_glance_retention_seconds if glancing else self.previous_retention_seconds
        if age > limit:
            self._previous = None
            return None
        return prev
