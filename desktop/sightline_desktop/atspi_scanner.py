"""Native Linux AT-SPI2 Accessibility Tree scanner (GNOME, KDE Plasma, GTK, Qt, Chrome, Firefox, Electron).

Linux equivalent of macOS `AccessibilityScanner.swift` and Windows `UIAutomationScanner`:
1. Discovers the active focused window + desktop panels via `gi.repository.Atspi` (D-Bus AT-SPI2),
   strictly excluding Sightline's own PID.
2. Tier A (~3 Hz): Viewport-pruned BFS over the active window collecting buttons, links, tabs,
   text fields, menu items, list rows, and text lines.
3. Tier B (~11 Hz): 5-point `Atspi.Component.get_accessible_at_point` hit-test + 5-level ancestor climb.
4. Native activation via `Atspi.Action.do_action(0)` or `Atspi.Component.grab_focus`.

Gracefully degrades to a no-op if `gi.repository.Atspi` is not installed or AT-SPI2 is disabled.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from typing import Any, Optional

from . import display_utils
from .models import DisplayMetrics, Point, Rect, ScreenTarget, ScreenTargetKind

IS_LINUX = sys.platform.startswith("linux")

_ATSPI_ROLE_MAP: dict[str, tuple[ScreenTargetKind, str, float]] = {
    "push button": (ScreenTargetKind.BUTTON, "Button", 1.35),
    "toggle button": (ScreenTargetKind.BUTTON, "Button", 1.30),
    "check box": (ScreenTargetKind.BUTTON, "Checkbox", 1.25),
    "radio button": (ScreenTargetKind.BUTTON, "Radio", 1.25),
    "link": (ScreenTargetKind.LINK, "Link", 1.35),
    "page tab": (ScreenTargetKind.TAB, "Tab", 1.35),
    "entry": (ScreenTargetKind.TEXT_FIELD, "Input", 1.20),
    "password text": (ScreenTargetKind.TEXT_FIELD, "Input", 1.20),
    "combo box": (ScreenTargetKind.TEXT_FIELD, "Input", 1.20),
    "spin button": (ScreenTargetKind.TEXT_FIELD, "Input", 1.15),
    "menu item": (ScreenTargetKind.MENU_ITEM, "Menu", 1.30),
    "check menu item": (ScreenTargetKind.MENU_ITEM, "Menu", 1.25),
    "radio menu item": (ScreenTargetKind.MENU_ITEM, "Menu", 1.25),
    "menu": (ScreenTargetKind.MENU_ITEM, "Menu", 1.20),
    "list item": (ScreenTargetKind.LIST_ROW, "Item", 1.05),
    "table cell": (ScreenTargetKind.LIST_ROW, "Item", 1.05),
    "tree item": (ScreenTargetKind.LIST_ROW, "Item", 1.05),
    "icon": (ScreenTargetKind.BUTTON, "Button", 1.15),
    "slider": (ScreenTargetKind.GENERIC_CONTROL, "Slider", 1.15),
    "text": (ScreenTargetKind.TEXT_LINE, "Text", 0.90),
    "paragraph": (ScreenTargetKind.TEXT_LINE, "Text", 0.90),
    "label": (ScreenTargetKind.TEXT_LINE, "Text", 0.85),
    "heading": (ScreenTargetKind.TEXT_LINE, "Text", 0.95),
    "static": (ScreenTargetKind.TEXT_LINE, "Text", 0.85),
    "image": (ScreenTargetKind.IMAGE_OR_VIDEO, "Image", 0.80),
}


def classify_atspi_role(
    role_name: str,
    allow_text: bool = True,
) -> Optional[tuple[ScreenTargetKind, str, float]]:
    norm = (role_name or "").strip().lower().replace("_", " ")
    info = _ATSPI_ROLE_MAP.get(norm)
    if info is None:
        return None
    kind, friendly, prior = info
    if not allow_text and kind in (ScreenTargetKind.TEXT_LINE, ScreenTargetKind.IMAGE_OR_VIDEO):
        return None
    return kind, friendly, prior


def is_atspi_available() -> bool:
    if not IS_LINUX:
        return False
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi  # noqa: F401

        return True
    except Exception:
        return False


def _dedup_key(frame: Rect) -> str:
    return f"{int(round(frame.x / 6.0))}_{int(round(frame.y / 6.0))}_{int(round(frame.width / 8.0))}_{int(round(frame.height / 8.0))}"


def _visible_area_fraction(rect: Rect, viewport: Rect) -> float:
    area = rect.width * rect.height
    if area <= 1e-6:
        return 0.0
    inter = rect.intersection(viewport)
    return (inter.width * inter.height) / area


class AtspiAccessibilityScanner:
    """Thread-safe Linux AT-SPI2 accessibility scanner."""

    def __init__(self) -> None:
        self._own_pid = os.getpid()
        self._lock = threading.Lock()
        self._cached_targets: list[ScreenTarget] = []
        self._cached_full_tree_targets: list[ScreenTarget] = []
        self._worker_elements: dict[str, Any] = {}
        self._worker_full_tree_elements: dict[str, Any] = {}

        self._last_local_scan_time: float = 0.0
        self._last_full_tree_scan_time: float = 0.0
        self._is_scanning: bool = False
        self.min_scan_interval: float = 0.09
        self.full_tree_scan_interval: float = 0.35

        self._cmd_queue: queue.Queue = queue.Queue(maxsize=8)
        self._stop_event = threading.Event()
        self._available = is_atspi_available()
        self._worker_thread: Optional[threading.Thread] = None
        if self._available:
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="sightline-atspi", daemon=True
            )
            self._worker_thread.start()

    @property
    def is_available(self) -> bool:
        return self._available

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._cmd_queue.put_nowait(("stop",))
        except queue.Full:
            pass
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)

    def latest_targets(self) -> list[ScreenTarget]:
        with self._lock:
            return list(self._cached_targets)

    def perform_press(self, target_id: str, timeout: float = 0.35) -> bool:
        if not self._available or self._worker_thread is None or not self._worker_thread.is_alive():
            return False
        done = threading.Event()
        res_box = [False]
        try:
            self._cmd_queue.put(("press", target_id, res_box, done), timeout=0.1)
        except queue.Full:
            return False
        done.wait(timeout=timeout)
        return bool(res_box[0])

    def trigger_scan_if_needed(
        self,
        gaze_local_point: Point,
        search_radius_pt: float,
        display: DisplayMetrics,
    ) -> None:
        if not self._available or self._worker_thread is None or not self._worker_thread.is_alive():
            return
        now = time.monotonic()
        with self._lock:
            if self._is_scanning or (now - self._last_local_scan_time) < self.min_scan_interval:
                return
            self._is_scanning = True
            self._last_local_scan_time = now
            do_full = (now - self._last_full_tree_scan_time) >= self.full_tree_scan_interval
            if do_full:
                self._last_full_tree_scan_time = now
        try:
            self._cmd_queue.put_nowait(("scan", gaze_local_point, max(150.0, search_radius_pt), display, do_full))
        except queue.Full:
            with self._lock:
                self._is_scanning = False

    def _worker_loop(self) -> None:
        try:
            import gi

            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi
        except Exception:
            self._available = False
            return

        try:
            Atspi.init()
        except Exception:
            pass

        while not self._stop_event.is_set():
            try:
                cmd = self._cmd_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            kind = cmd[0]
            if kind == "stop":
                break
            if kind == "press":
                _, target_id, res_box, done = cmd
                try:
                    res_box[0] = self._invoke_on_worker(Atspi, target_id)
                except Exception:
                    res_box[0] = False
                finally:
                    done.set()
            elif kind == "scan":
                _, gaze_local, radius, display, do_full = cmd
                try:
                    self._run_scan_cycle(Atspi, gaze_local, radius, display, do_full)
                except Exception:
                    pass
                finally:
                    with self._lock:
                        self._is_scanning = False

    def _invoke_on_worker(self, Atspi: Any, target_id: str) -> bool:
        elem = self._worker_elements.get(target_id)
        if elem is None:
            return False
        try:
            action = elem.get_action_iface()
            if action is not None and action.get_n_actions() > 0:
                if action.do_action(0):
                    return True
        except Exception:
            pass
        try:
            comp = elem.get_component_iface()
            if comp is not None and comp.grab_focus():
                return True
        except Exception:
            pass
        return False

    def _run_scan_cycle(
        self,
        Atspi: Any,
        gaze_local: Point,
        radius: float,
        display: DisplayMetrics,
        do_full: bool,
    ) -> None:
        desktop = Atspi.get_desktop(0)
        if desktop is None:
            return
        viewport_local = Rect(0.0, 0.0, display.frame_top_left.width, display.frame_top_left.height)

        active_windows: list[tuple[Any, str]] = []
        try:
            app_count = desktop.get_child_count()
        except Exception:
            return

        for i in range(min(app_count, 64)):
            try:
                app = desktop.get_child_at_index(i)
                if app is None:
                    continue
                try:
                    if int(app.get_process_id()) == self._own_pid:
                        continue
                except Exception:
                    pass
                app_name = (app.get_name() or "App").strip()
                win_count = app.get_child_count()
                for w_idx in range(min(win_count, 8)):
                    win = app.get_child_at_index(w_idx)
                    if win is None:
                        continue
                    states = win.get_state_set()
                    if states is None:
                        continue
                    is_active = states.contains(Atspi.StateType.ACTIVE)
                    is_panel = app_name.lower() in ("gnome-shell", "plasmashell", "xfce4-panel", "mate-panel")
                    if is_active or (is_panel and states.contains(Atspi.StateType.VISIBLE)):
                        active_windows.append((win, app_name))
            except Exception:
                continue

        if do_full:
            tree_targets: list[ScreenTarget] = []
            tree_elems: dict[str, Any] = {}
            seen: set[str] = set()
            deadline = time.monotonic() + 0.032
            for win, app_name in active_windows[:3]:
                if time.monotonic() > deadline:
                    break
                self._bfs_collect(
                    Atspi, win, app_name, display, viewport_local, deadline, 450, 16, 180, seen, tree_targets, tree_elems
                )
            self._worker_full_tree_elements = tree_elems
            with self._lock:
                self._cached_full_tree_targets = tree_targets

        # Tier B: 5-point local hit-test around gaze on active window(s)
        local_targets: list[ScreenTarget] = []
        local_elems: dict[str, Any] = {}
        local_seen: set[str] = set()
        search_rect = Rect(gaze_local.x - radius, gaze_local.y - radius, radius * 2.0, radius * 2.0)
        offsets = (
            Point(0.0, 0.0),
            Point(-radius * 0.35, 0.0),
            Point(radius * 0.35, 0.0),
            Point(0.0, -radius * 0.35),
            Point(0.0, radius * 0.35),
        )
        probe_deadline = time.monotonic() + 0.022
        for win, app_name in active_windows[:2]:
            if time.monotonic() > probe_deadline:
                break
            try:
                comp = win.get_component_iface()
            except Exception:
                comp = None
            if comp is None:
                continue
            for off in offsets:
                if time.monotonic() > probe_deadline:
                    break
                lp = display_utils.clamp_to_display(Point(gaze_local.x + off.x, gaze_local.y + off.y), display, margin=2.0)
                pp = display_utils.local_dip_to_physical(lp, display)
                try:
                    leaf = comp.get_accessible_at_point(int(round(pp.x)), int(round(pp.y)), Atspi.CoordType.SCREEN)
                except Exception:
                    continue
                if leaf is None:
                    continue
                best_elem = leaf
                best_t: Optional[ScreenTarget] = None
                cur = leaf
                for _ in range(5):
                    if cur is None:
                        break
                    t = self._make_target(Atspi, cur, app_name, display, allow_text=False)
                    if t is not None and t.frame.intersects(search_rect):
                        best_elem = cur
                        best_t = t
                        if t.kind in (
                            ScreenTargetKind.BUTTON,
                            ScreenTargetKind.LINK,
                            ScreenTargetKind.TAB,
                            ScreenTargetKind.MENU_ITEM,
                            ScreenTargetKind.TEXT_FIELD,
                        ):
                            break
                    try:
                        cur = cur.get_parent()
                    except Exception:
                        break
                chosen = best_t or self._make_target(Atspi, leaf, app_name, display, allow_text=True)
                chosen_elem = best_elem if best_t is not None else leaf
                if chosen is not None and chosen.frame.intersects(search_rect):
                    k = _dedup_key(chosen.frame)
                    if k not in local_seen:
                        local_seen.add(k)
                        local_targets.append(chosen)
                        local_elems[chosen.id] = chosen_elem

        with self._lock:
            full_t = list(self._cached_full_tree_targets)

        merged: list[ScreenTarget] = []
        merged_elems: dict[str, Any] = {}
        merged_keys: set[str] = set()
        for src_t, src_e in ((local_targets, local_elems), (full_t, self._worker_full_tree_elements)):
            for t in src_t:
                k = _dedup_key(t.frame)
                if k not in merged_keys:
                    merged_keys.add(k)
                    merged.append(t)
                    if t.id in src_e:
                        merged_elems[t.id] = src_e[t.id]

        self._worker_elements = merged_elems
        with self._lock:
            self._cached_targets = merged

    def _bfs_collect(
        self,
        Atspi: Any,
        root: Any,
        app_name: str,
        display: DisplayMetrics,
        viewport_local: Rect,
        deadline: float,
        max_nodes: int,
        max_depth: int,
        max_targets: int,
        seen: set[str],
        out_targets: list[ScreenTarget],
        out_elems: dict[str, Any],
    ) -> None:
        q: list[tuple[Any, int]] = [(root, 0)]
        head = 0
        visited = 0
        while head < len(q) and visited < max_nodes and len(out_targets) < max_targets:
            if (visited & 0x1F) == 0 and time.monotonic() > deadline:
                break
            elem, depth = q[head]
            head += 1
            visited += 1
            stop_desc = False
            if depth > 0:
                rect = self._element_local_rect(Atspi, elem, display)
                if rect is None or rect.width < 4.0 or rect.height < 4.0 or not rect.intersects(viewport_local):
                    continue
                target = self._make_target(Atspi, elem, app_name, display, allow_text=True, precomputed_rect=rect)
                if target is not None and _visible_area_fraction(target.frame, viewport_local) >= 0.25:
                    k = _dedup_key(target.frame)
                    if k not in seen:
                        seen.add(k)
                        out_targets.append(target)
                        out_elems[target.id] = elem
                    if target.kind in (
                        ScreenTargetKind.BUTTON,
                        ScreenTargetKind.LINK,
                        ScreenTargetKind.TAB,
                        ScreenTargetKind.MENU_ITEM,
                        ScreenTargetKind.TEXT_FIELD,
                    ):
                        stop_desc = True
            if stop_desc or depth >= max_depth:
                continue
            try:
                n_children = min(elem.get_child_count(), 64)
            except Exception:
                continue
            for idx in range(n_children):
                try:
                    kid = elem.get_child_at_index(idx)
                    if kid is not None:
                        q.append((kid, depth + 1))
                except Exception:
                    break

    def _element_local_rect(self, Atspi: Any, elem: Any, display: DisplayMetrics) -> Optional[Rect]:
        try:
            states = elem.get_state_set()
            if states is not None and not (
                states.contains(Atspi.StateType.SHOWING) and states.contains(Atspi.StateType.VISIBLE)
            ):
                return None
            comp = elem.get_component_iface()
            if comp is None:
                return None
            ext = comp.get_extents(Atspi.CoordType.SCREEN)
            if ext.width <= 1 or ext.height <= 1:
                return None
            phys = Rect(float(ext.x), float(ext.y), float(ext.width), float(ext.height))
            return display_utils.physical_rect_to_local_dip(phys, display)
        except Exception:
            return None

    def _make_target(
        self,
        Atspi: Any,
        elem: Any,
        app_name: str,
        display: DisplayMetrics,
        allow_text: bool = True,
        precomputed_rect: Optional[Rect] = None,
    ) -> Optional[ScreenTarget]:
        rect = precomputed_rect or self._element_local_rect(Atspi, elem, display)
        if rect is None or rect.width < 6.0 or rect.height < 6.0:
            return None
        if rect.width > display.frame_top_left.width * 0.85 and rect.height > display.frame_top_left.height * 0.70:
            return None
        try:
            role_name = str(elem.get_role_name() or "")
        except Exception:
            return None
        classified = classify_atspi_role(role_name, allow_text=allow_text)
        if classified is None:
            return None
        kind, role, prior = classified
        try:
            title = str(elem.get_name() or "").strip()
        except Exception:
            title = ""
        tid = f"atspi-{app_name}-{role}-{int(round(rect.x))}-{int(round(rect.y))}-{int(round(rect.width))}x{int(round(rect.height))}"
        return ScreenTarget(
            id=tid,
            kind=kind,
            frame=rect,
            app_name=app_name,
            role=role,
            title=title[:120],
            base_prior=prior,
            dynamic_boost=0.0,
        )
