"""Native Windows UI Automation (IUIAutomation COM) 2-tier accessibility scanner.

Windows equivalent of macOS `AccessibilityScanner.swift`:
1. Z-order visible window discovery (`EnumWindows` + `DwmGetWindowAttribute(DWMWA_CLOAKED)`),
   strictly excluding Sightline's own PID.
2. Tier A (~3 Hz): Viewport-pruned BFS over foreground & under-gaze app windows + Windows Taskbar.
3. Tier B (~11 Hz): 5-point `ElementFromPoint` local hit-test around gaze + 5-level ancestor climb
   to resolve nested text/icons inside interactive buttons/links/tabs + live typing caret (`GetGUIThreadInfo`).
4. Native UIA activation (`InvokePattern`, `TogglePattern`, `SelectionItemPattern`, `SetFocus`).
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from . import display_utils
from .models import DisplayMetrics, Point, Rect, ScreenTarget, ScreenTargetKind

IS_WINDOWS = sys.platform == "win32"

# Standard Windows UI Automation ControlType IDs
UIA_BUTTON = 50000
UIA_CHECKBOX = 50002
UIA_COMBOBOX = 50003
UIA_EDIT = 50004
UIA_HYPERLINK = 50005
UIA_IMAGE = 50006
UIA_LISTITEM = 50007
UIA_MENUITEM = 50011
UIA_RADIOBUTTON = 50013
UIA_SLIDER = 50015
UIA_TEXT = 50020
UIA_TABITEM = 50019
UIA_TREEITEM = 50024
UIA_CUSTOM = 50025
UIA_DATAITEM = 50029
UIA_DOCUMENT = 50030
UIA_SPLITBUTTON = 50031
UIA_GROUP = 50026

# UIA Pattern IDs
UIA_INVOKE_PATTERN = 10000
UIA_SELECTION_ITEM_PATTERN = 10010
UIA_TOGGLE_PATTERN = 10015
UIA_EXPAND_COLLAPSE_PATTERN = 10005

_CONTROL_TYPE_INFO: dict[int, tuple[ScreenTargetKind, str, float]] = {
    UIA_BUTTON: (ScreenTargetKind.BUTTON, "ButtonControl", 1.35),
    UIA_SPLITBUTTON: (ScreenTargetKind.BUTTON, "SplitButtonControl", 1.35),
    UIA_CHECKBOX: (ScreenTargetKind.BUTTON, "CheckBoxControl", 1.25),
    UIA_RADIOBUTTON: (ScreenTargetKind.BUTTON, "RadioButtonControl", 1.25),
    UIA_HYPERLINK: (ScreenTargetKind.LINK, "HyperlinkControl", 1.35),
    UIA_TABITEM: (ScreenTargetKind.TAB, "TabItemControl", 1.35),
    UIA_EDIT: (ScreenTargetKind.TEXT_FIELD, "EditControl", 1.20),
    UIA_COMBOBOX: (ScreenTargetKind.TEXT_FIELD, "ComboBoxControl", 1.20),
    UIA_MENUITEM: (ScreenTargetKind.MENU_ITEM, "MenuItemControl", 1.30),
    UIA_LISTITEM: (ScreenTargetKind.LIST_ROW, "ListItemControl", 1.05),
    UIA_TREEITEM: (ScreenTargetKind.LIST_ROW, "TreeItemControl", 1.05),
    UIA_DATAITEM: (ScreenTargetKind.LIST_ROW, "DataItemControl", 1.05),
    UIA_TEXT: (ScreenTargetKind.TEXT_LINE, "TextControl", 0.90),
    UIA_DOCUMENT: (ScreenTargetKind.TEXT_FIELD, "DocumentControl", 0.85),
    UIA_IMAGE: (ScreenTargetKind.IMAGE_OR_VIDEO, "ImageControl", 0.80),
    UIA_SLIDER: (ScreenTargetKind.GENERIC_CONTROL, "SliderControl", 1.15),
}

_IGNORED_WINDOW_CLASSES = frozenset({
    "Progman",
    "WorkerW",
    "Windows.UI.Core.CoreWindow",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "DV2ControlHost",
    "ForegroundStaging",
    "ApplicationManager_DesktopShellWindow",
})


@dataclass(frozen=True)
class VisibleWindow:
    hwnd: int
    pid: int
    bounds_physical: Rect
    class_name: str = ""
    process_name: str = ""


def visible_area_fraction(rect: Rect, viewport: Rect) -> float:
    area = rect.width * rect.height
    if area <= 1e-6:
        return 0.0
    inter = rect.intersection(viewport)
    return (inter.width * inter.height) / area


def filter_app_windows(windows: list[VisibleWindow], display: DisplayMetrics) -> list[VisibleWindow]:
    disp_w = max(1.0, display.physical_frame.width)
    disp_h = max(1.0, display.physical_frame.height)
    out: list[VisibleWindow] = []
    for win in windows:
        if win.bounds_physical.width < 16.0 or win.bounds_physical.height < 16.0:
            continue
        if win.class_name in _IGNORED_WINDOW_CLASSES:
            continue
        if not win.bounds_physical.intersects(display.physical_frame):
            continue
        # Ignore full-screen transparent overlay shells that aren't normal apps.
        if win.class_name.startswith("Ghost") or win.class_name == "EdgeUiInputTopWndClass":
            continue
        if win.bounds_physical.width > disp_w * 2.5 and win.bounds_physical.height > disp_h * 2.5:
            continue
        out.append(win)
    return out


def is_target_occluded(
    target_center_physical: Point,
    target_app_name: str,
    target_role: str,
    owner_pid: Optional[int],
    occluding_windows: list[VisibleWindow],
) -> bool:
    if not owner_pid:
        return False
    if target_app_name == "Taskbar" or target_role == "MenuItemControl":
        return False
    for win in occluding_windows:
        if win.bounds_physical.contains(target_center_physical):
            return win.pid != owner_pid
    return False


def classify_control_type(
    control_type_id: int,
    allow_text: bool = True,
) -> Optional[tuple[ScreenTargetKind, str, float]]:
    info = _CONTROL_TYPE_INFO.get(control_type_id)
    if info is None:
        return None
    kind, role, prior = info
    if not allow_text and kind in (ScreenTargetKind.TEXT_LINE, ScreenTargetKind.IMAGE_OR_VIDEO):
        return None
    return kind, role, prior


def _dedup_key(frame: Rect) -> str:
    return f"{int(round(frame.x / 6.0))}_{int(round(frame.y / 6.0))}_{int(round(frame.width / 8.0))}_{int(round(frame.height / 8.0))}"


class UIAutomationScanner:
    """Thread-safe Windows UI Automation scanner running on a dedicated MTA COM worker thread."""

    def __init__(self) -> None:
        self._own_pid = os.getpid()
        self._lock = threading.Lock()
        self._cached_targets: list[ScreenTarget] = []
        self._cached_full_tree_targets: list[ScreenTarget] = []
        self._cached_full_tree_pids: dict[str, int] = {}
        self._cached_taskbar_targets: list[ScreenTarget] = []

        # COM element references live strictly on the MTA worker thread!
        self._worker_elements: dict[str, Any] = {}
        self._worker_full_tree_elements: dict[str, Any] = {}
        self._worker_taskbar_elements: dict[str, Any] = {}

        self._last_local_scan_time: float = 0.0
        self._last_full_tree_scan_time: float = 0.0
        self._last_taskbar_scan_time: float = 0.0
        self._last_fg_pid: int = 0
        self._is_scanning: bool = False

        self.min_scan_interval: float = 0.09
        self.full_tree_scan_interval: float = 0.35

        self._cmd_queue: queue.Queue = queue.Queue(maxsize=8)
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        if IS_WINDOWS:
            self._worker_thread = threading.Thread(
                target=self._com_worker_loop, name="sightline-uia", daemon=True
            )
            self._worker_thread.start()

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
        """Invokes native UIA Invoke/Toggle/SelectionItem/SetFocus on the MTA worker thread."""
        if not IS_WINDOWS or self._worker_thread is None or not self._worker_thread.is_alive():
            return False
        done = threading.Event()
        result_box = [False]
        try:
            self._cmd_queue.put(("press", target_id, result_box, done), timeout=0.1)
        except queue.Full:
            return False
        done.wait(timeout=timeout)
        return bool(result_box[0])

    def trigger_scan_if_needed(
        self,
        gaze_local_point: Point,
        search_radius_pt: float,
        display: DisplayMetrics,
    ) -> None:
        if not IS_WINDOWS or self._worker_thread is None or not self._worker_thread.is_alive():
            return
        now = time.monotonic()
        with self._lock:
            if self._is_scanning or (now - self._last_local_scan_time) < self.min_scan_interval:
                return
            self._is_scanning = True
            self._last_local_scan_time = now
            do_full = (now - self._last_full_tree_scan_time) >= self.full_tree_scan_interval
            do_taskbar = (now - self._last_taskbar_scan_time) >= 2.0
            if do_full:
                self._last_full_tree_scan_time = now
            if do_taskbar:
                self._last_taskbar_scan_time = now

        try:
            self._cmd_queue.put_nowait(
                ("scan", gaze_local_point, max(150.0, search_radius_pt), display, do_full, do_taskbar)
            )
        except queue.Full:
            with self._lock:
                self._is_scanning = False

    # MARK: - Dedicated Windows MTA COM Worker

    def _com_worker_loop(self) -> None:
        try:
            import ctypes

            # COINIT_MULTITHREADED = 0x0 (Microsoft recommended apartment for UI Automation clients)
            ctypes.windll.ole32.CoInitializeEx(None, 0x0)
        except Exception:
            pass

        uia = None
        walker = None
        try:
            import comtypes.client

            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient

            uia = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                interface=UIAutomationClient.IUIAutomation,
            )
            walker = uia.ControlViewWalker
        except Exception:
            uia = None
            walker = None

        try:
            while not self._stop_event.is_set():
                try:
                    cmd = self._cmd_queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                kind = cmd[0]
                if kind == "stop":
                    break
                if kind == "press":
                    _, target_id, result_box, done = cmd
                    try:
                        if uia is not None:
                            result_box[0] = self._invoke_element_on_worker(target_id)
                    except Exception:
                        result_box[0] = False
                    finally:
                        done.set()
                elif kind == "scan":
                    _, gaze_local, radius, display, do_full, do_taskbar = cmd
                    try:
                        if uia is not None and walker is not None:
                            self._run_scan_cycle_on_worker(
                                uia, walker, gaze_local, radius, display, do_full, do_taskbar
                            )
                    except Exception:
                        pass
                    finally:
                        with self._lock:
                            self._is_scanning = False
        finally:
            self._worker_elements.clear()
            self._worker_full_tree_elements.clear()
            self._worker_taskbar_elements.clear()
            try:
                import ctypes

                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass

    def _invoke_element_on_worker(self, target_id: str) -> bool:
        elem = self._worker_elements.get(target_id)
        if elem is None:
            return False
        from comtypes.gen import UIAutomationClient

        # 1. InvokePattern (buttons, links, menu items)
        try:
            pat = elem.GetCurrentPattern(UIA_INVOKE_PATTERN)
            if pat:
                pat.QueryInterface(UIAutomationClient.IUIAutomationInvokePattern).Invoke()
                return True
        except Exception:
            pass
        # 2. SelectionItemPattern (tabs, list rows)
        try:
            pat = elem.GetCurrentPattern(UIA_SELECTION_ITEM_PATTERN)
            if pat:
                pat.QueryInterface(UIAutomationClient.IUIAutomationSelectionItemPattern).Select()
                return True
        except Exception:
            pass
        # 3. TogglePattern (checkboxes, switches)
        try:
            pat = elem.GetCurrentPattern(UIA_TOGGLE_PATTERN)
            if pat:
                pat.QueryInterface(UIAutomationClient.IUIAutomationTogglePattern).Toggle()
                return True
        except Exception:
            pass
        # 4. ExpandCollapsePattern (combo boxes, menus)
        try:
            pat = elem.GetCurrentPattern(UIA_EXPAND_COLLAPSE_PATTERN)
            if pat:
                ec = pat.QueryInterface(UIAutomationClient.IUIAutomationExpandCollapsePattern)
                ec.Expand()
                return True
        except Exception:
            pass
        # 5. Text fields: SetFocus
        try:
            ct = int(elem.CurrentControlType)
            if ct in (UIA_EDIT, UIA_COMBOBOX, UIA_DOCUMENT):
                elem.SetFocus()
                return True
        except Exception:
            pass
        return False

    def _run_scan_cycle_on_worker(
        self,
        uia: Any,
        walker: Any,
        gaze_local: Point,
        radius: float,
        display: DisplayMetrics,
        do_full: bool,
        do_taskbar: bool,
    ) -> None:
        visible_windows = self._fetch_visible_windows_win32()
        app_windows = filter_app_windows(visible_windows, display)
        viewport_local = Rect(0.0, 0.0, display.frame_top_left.width, display.frame_top_left.height)
        gaze_clamped = display_utils.clamp_to_display(gaze_local, display, margin=2.0)
        gaze_phys = display_utils.local_dip_to_physical(gaze_clamped, display)

        fg_hwnd, fg_pid = self._foreground_window_info()
        if fg_pid != 0 and fg_pid != self._own_pid and fg_pid != self._last_fg_pid:
            self._last_fg_pid = fg_pid
            do_full = True

        # Tier A: Window-wide UIA tree BFS (~3 Hz or on foreground app switch)
        if do_full:
            tree_targets: list[ScreenTarget] = []
            tree_elems: dict[str, Any] = {}
            tree_pids: dict[str, int] = {}
            seen: set[str] = set()
            deadline = time.monotonic() + 0.032

            hwnds_to_scan: list[tuple[int, int, str]] = []
            top_under_gaze = next(
                (w for w in app_windows if w.pid != self._own_pid and w.bounds_physical.contains(gaze_phys)),
                None,
            )
            if top_under_gaze is not None:
                hwnds_to_scan.append((top_under_gaze.hwnd, top_under_gaze.pid, top_under_gaze.process_name))

            if fg_hwnd and fg_pid != 0 and fg_pid != self._own_pid:
                if not any(h == fg_hwnd for h, _, _ in hwnds_to_scan):
                    fg_name = self._process_name_for_pid(fg_pid)
                    hwnds_to_scan.append((fg_hwnd, fg_pid, fg_name))

            for hwnd, pid, proc_name in hwnds_to_scan:
                if time.monotonic() > deadline:
                    break
                try:
                    root = uia.ElementFromHandle(hwnd)
                except Exception:
                    continue
                if root is None:
                    continue
                before = len(tree_targets)
                self._bfs_collect_targets(
                    root=root,
                    walker=walker,
                    app_name=proc_name or "App",
                    display=display,
                    viewport_local=viewport_local,
                    deadline=deadline,
                    max_nodes=550,
                    max_depth=18,
                    max_targets=200,
                    seen=seen,
                    out_targets=tree_targets,
                    out_elems=tree_elems,
                )
                for idx in range(before, len(tree_targets)):
                    tree_pids[tree_targets[idx].id] = pid

            self._worker_full_tree_elements = tree_elems
            with self._lock:
                self._cached_full_tree_targets = tree_targets
                self._cached_full_tree_pids = tree_pids

        # Periodic Windows Taskbar scan (~0.5 Hz)
        if do_taskbar:
            tb_targets: list[ScreenTarget] = []
            tb_elems: dict[str, Any] = {}
            tb_seen: set[str] = set()
            self._scan_taskbar(uia, walker, display, viewport_local, tb_seen, tb_targets, tb_elems)
            self._worker_taskbar_elements = tb_elems
            with self._lock:
                self._cached_taskbar_targets = tb_targets

        # Tier B: Deep local 5-point ElementFromPoint hit-test + ancestor climb (~11 Hz)
        local_targets: list[ScreenTarget] = []
        local_elems: dict[str, Any] = {}
        local_seen: set[str] = set()
        probe_deadline = time.monotonic() + 0.022

        # Live typing caret via Win32 GetGUIThreadInfo
        caret_target = self._fetch_caret_target(display, viewport_local)
        if caret_target is not None:
            k = _dedup_key(caret_target.frame)
            if k not in local_seen:
                local_seen.add(k)
                local_targets.append(caret_target)

        search_rect_local = Rect(
            gaze_local.x - radius,
            gaze_local.y - radius,
            radius * 2.0,
            radius * 2.0,
        )
        offsets = (
            Point(0.0, 0.0),
            Point(-radius * 0.35, 0.0),
            Point(radius * 0.35, 0.0),
            Point(0.0, -radius * 0.35),
            Point(0.0, radius * 0.35),
        )
        from ctypes import wintypes

        for off in offsets:
            if time.monotonic() > probe_deadline:
                break
            lp = display_utils.clamp_to_display(Point(gaze_local.x + off.x, gaze_local.y + off.y), display, margin=2.0)
            pp = display_utils.local_dip_to_physical(lp, display)
            try:
                leaf = uia.ElementFromPoint(wintypes.POINT(int(round(pp.x)), int(round(pp.y))))
            except Exception:
                continue
            if leaf is None:
                continue
            try:
                hit_pid = int(leaf.CurrentProcessId)
            except Exception:
                continue
            if hit_pid == 0 or hit_pid == self._own_pid:
                continue
            app_name = self._process_name_for_pid(hit_pid) or "App"

            best_elem = leaf
            best_target: Optional[ScreenTarget] = None
            cur = leaf
            for _ in range(5):
                if cur is None:
                    break
                t = self._make_target(cur, app_name, display, allow_text=False)
                if t is not None and t.frame.intersects(search_rect_local):
                    best_elem = cur
                    best_target = t
                    if t.kind in (
                        ScreenTargetKind.BUTTON,
                        ScreenTargetKind.LINK,
                        ScreenTargetKind.TAB,
                        ScreenTargetKind.MENU_ITEM,
                        ScreenTargetKind.TEXT_FIELD,
                    ):
                        break
                try:
                    cur = walker.GetParentElement(cur)
                except Exception:
                    break

            chosen = best_target or self._make_target(leaf, app_name, display, allow_text=True)
            chosen_elem = best_elem if best_target is not None else leaf
            if chosen is not None and chosen.frame.intersects(search_rect_local):
                k = _dedup_key(chosen.frame)
                if k not in local_seen:
                    local_seen.add(k)
                    local_targets.append(chosen)
                    local_elems[chosen.id] = chosen_elem

        # Merge local hits + Z-order-visible full tree + Taskbar
        with self._lock:
            full_t = list(self._cached_full_tree_targets)
            full_p = dict(self._cached_full_tree_pids)
            tb_t = list(self._cached_taskbar_targets)

        merged_targets: list[ScreenTarget] = []
        merged_elems: dict[str, Any] = {}
        merged_keys: set[str] = set()

        def merge_in(targets: list[ScreenTarget], elems: dict[str, Any], pids: Optional[dict[str, int]] = None) -> None:
            for t in targets:
                if pids is not None:
                    phys_center = display_utils.local_dip_to_physical(t.center, display)
                    if is_target_occluded(phys_center, t.app_name, t.role, pids.get(t.id), app_windows):
                        continue
                k = _dedup_key(t.frame)
                if k not in merged_keys:
                    merged_keys.add(k)
                    merged_targets.append(t)
                    if t.id in elems:
                        merged_elems[t.id] = elems[t.id]

        merge_in(local_targets, local_elems)
        merge_in(full_t, self._worker_full_tree_elements, pids=full_p)
        merge_in(tb_t, self._worker_taskbar_elements)

        self._worker_elements = merged_elems
        with self._lock:
            self._cached_targets = merged_targets

    def _bfs_collect_targets(
        self,
        root: Any,
        walker: Any,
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

            stop_descending = False
            if depth > 0:
                local_rect = self._element_local_rect(elem, display)
                if local_rect is None or local_rect.width < 4.0 or local_rect.height < 4.0 or not local_rect.intersects(viewport_local):
                    continue
                target = self._make_target(elem, app_name, display, allow_text=True, precomputed_rect=local_rect)
                if target is not None and visible_area_fraction(target.frame, viewport_local) >= 0.25:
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
                        stop_descending = True

            if stop_descending or depth >= max_depth:
                continue

            try:
                child = walker.GetFirstChildElement(elem)
            except Exception:
                continue
            count = 0
            while child is not None and count < 64:
                q.append((child, depth + 1))
                count += 1
                try:
                    child = walker.GetNextSiblingElement(child)
                except Exception:
                    break

    def _scan_taskbar(
        self,
        uia: Any,
        walker: Any,
        display: DisplayMetrics,
        viewport_local: Rect,
        seen: set[str],
        out_targets: list[ScreenTarget],
        out_elems: dict[str, Any],
    ) -> None:
        import ctypes

        hwnd = ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None)
        if not hwnd:
            return
        try:
            root = uia.ElementFromHandle(hwnd)
        except Exception:
            return
        if root is None:
            return
        self._bfs_collect_targets(
            root=root,
            walker=walker,
            app_name="Taskbar",
            display=display,
            viewport_local=viewport_local,
            deadline=time.monotonic() + 0.018,
            max_nodes=180,
            max_depth=8,
            max_targets=64,
            seen=seen,
            out_targets=out_targets,
            out_elems=out_elems,
        )

    def _element_local_rect(self, elem: Any, display: DisplayMetrics) -> Optional[Rect]:
        try:
            if elem.CurrentIsOffscreen:
                return None
            r = elem.CurrentBoundingRectangle
            w = float(r.right - r.left)
            h = float(r.bottom - r.top)
            if w <= 1.0 or h <= 1.0:
                return None
            phys = Rect(float(r.left), float(r.top), w, h)
            return display_utils.physical_rect_to_local_dip(phys, display)
        except Exception:
            return None

    def _make_target(
        self,
        elem: Any,
        app_name: str,
        display: DisplayMetrics,
        allow_text: bool = True,
        precomputed_rect: Optional[Rect] = None,
    ) -> Optional[ScreenTarget]:
        rect = precomputed_rect or self._element_local_rect(elem, display)
        if rect is None:
            return None
        if rect.width < 6.0 or rect.height < 6.0:
            return None
        if rect.width > display.frame_top_left.width * 0.85 and rect.height > display.frame_top_left.height * 0.70:
            return None
        try:
            ct_id = int(elem.CurrentControlType)
        except Exception:
            return None
        classified = classify_control_type(ct_id, allow_text=allow_text)
        if classified is None:
            return None
        kind, role, prior = classified
        try:
            title = str(elem.CurrentName or "").strip()
        except Exception:
            title = ""
        tid = f"uia-{app_name}-{role}-{int(round(rect.x))}-{int(round(rect.y))}-{int(round(rect.width))}x{int(round(rect.height))}"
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

    def _fetch_caret_target(self, display: DisplayMetrics, viewport_local: Rect) -> Optional[ScreenTarget]:
        import ctypes
        from ctypes import wintypes

        class GUITHREADINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("hwndActive", wintypes.HWND),
                ("hwndFocus", wintypes.HWND),
                ("hwndCapture", wintypes.HWND),
                ("hwndMenuOwner", wintypes.HWND),
                ("hwndMoveSize", wintypes.HWND),
                ("hwndCaret", wintypes.HWND),
                ("rcCaret", wintypes.RECT),
            ]

        user32 = ctypes.windll.user32
        fg = user32.GetForegroundWindow()
        if not fg:
            return None
        pid = wintypes.DWORD(0)
        tid = user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
        if not tid or pid.value == self._own_pid:
            return None
        info = GUITHREADINFO()
        info.cbSize = ctypes.sizeof(GUITHREADINFO)
        if not user32.GetGUIThreadInfo(tid, ctypes.byref(info)) or not info.hwndCaret:
            return None
        rc = info.rcCaret
        if rc.bottom <= rc.top:
            return None
        pt1 = wintypes.POINT(rc.left, rc.top)
        pt2 = wintypes.POINT(rc.right, rc.bottom)
        if not user32.ClientToScreen(info.hwndCaret, ctypes.byref(pt1)):
            return None
        if not user32.ClientToScreen(info.hwndCaret, ctypes.byref(pt2)):
            return None
        phys_rect = Rect(
            float(pt1.x) - 10.0,
            float(pt1.y) - 4.0,
            max(20.0, float(pt2.x - pt1.x) + 20.0),
            max(16.0, float(pt2.y - pt1.y) + 8.0),
        )
        local_rect = display_utils.physical_rect_to_local_dip(phys_rect, display)
        if not local_rect.intersects(viewport_local):
            return None
        app_name = self._process_name_for_pid(pid.value) or "App"
        return ScreenTarget(
            id=f"ax-caret-{pid.value}-{int(round(local_rect.x))}-{int(round(local_rect.y))}",
            kind=ScreenTargetKind.TEXT_FIELD,
            frame=local_rect,
            app_name=app_name,
            role="TextCaret",
            title="Typing Caret",
            base_prior=1.35,
            dynamic_boost=0.25,
        )

    @staticmethod
    def _foreground_window_info() -> tuple[int, int]:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return 0, 0
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(hwnd), int(pid.value)

    @staticmethod
    def _process_name_for_pid(pid: int) -> str:
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = ctypes.windll.kernel32
        h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(len(buf))
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                stem = os.path.splitext(os.path.basename(buf.value))[0]
                return stem
        except Exception:
            pass
        finally:
            kernel32.CloseHandle(h)
        return ""

    def _fetch_visible_windows_win32(self) -> list[VisibleWindow]:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        try:
            dwmapi = ctypes.windll.dwmapi
        except Exception:
            dwmapi = None

        DWMWA_CLOAKED = 14
        windows: list[VisibleWindow] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _enum_cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            if dwmapi is not None:
                cloaked = wintypes.DWORD(0)
                if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0:
                    if cloaked.value != 0:
                        return True
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            w = float(rect.right - rect.left)
            h = float(rect.bottom - rect.top)
            if w < 16.0 or h < 16.0:
                return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            windows.append(
                VisibleWindow(
                    hwnd=int(hwnd),
                    pid=int(pid.value),
                    bounds_physical=Rect(float(rect.left), float(rect.top), w, h),
                    class_name=cls_buf.value,
                    process_name=self._process_name_for_pid(int(pid.value)),
                )
            )
            return True

        try:
            user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        except Exception:
            pass
        return windows
