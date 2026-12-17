"""JSON-backed user preferences stored cleanly in `%LOCALAPPDATA%\\Sightline\\preferences.json`."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


def default_prefs_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    d = base / "Sightline"
    d.mkdir(parents=True, exist_ok=True)
    return d / "preferences.json"


@dataclass
class SightlinePreferences:
    screen_fusion: bool = True
    implicit_cal: bool = True
    overlay_visible: bool = True
    gaze_warp: bool = False
    alt_space_click: bool = True
    candidate_cycle: bool = True
    dwell_click: bool = False
    dwell_click_seconds: float = 0.90
    gaze_scroll: bool = False
    web_socket: bool = True
    show_uncertainty_ellipse: bool = True
    show_accessibility_element_map: bool = False
    skydive_mode: bool = False
    show_agent_telemetry_strip: bool = False
    pin_gaze_hotkey: bool = True
    prefer_precision_calibration: bool = True
    camera_index: int = 0
    camera_fov_degrees: float = 70.0
    monitor_index: int = 0


class PreferencesStore:
    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = Path(path) if path is not None else default_prefs_path()

    def load(self) -> SightlinePreferences:
        if not self._path.exists():
            return SightlinePreferences()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return SightlinePreferences()
        defaults = asdict(SightlinePreferences())
        merged = {k: raw.get(k, v) for k, v in defaults.items()}
        merged["dwell_click_seconds"] = max(0.45, min(2.5, float(merged["dwell_click_seconds"])))
        merged["camera_fov_degrees"] = max(35.0, min(120.0, float(merged["camera_fov_degrees"])))
        merged["camera_index"] = max(0, int(merged["camera_index"]))
        merged["monitor_index"] = max(0, int(merged["monitor_index"]))
        return SightlinePreferences(**merged)

    def save(self, prefs: SightlinePreferences) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(asdict(prefs), indent=2).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(dir=str(self._path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp_name, self._path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
