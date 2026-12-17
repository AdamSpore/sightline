"""Cross-platform display geometry, DPI scaling, and physical panel dimensions for Windows & Linux."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from typing import Optional

from .models import DisplayMetrics, Point, Rect

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")


def detect_linux_session_type() -> str:
    """Returns 'wayland', 'x11', or 'unknown' on Linux."""
    if not IS_LINUX:
        return "not-linux"
    st = (os.environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    if st in ("wayland", "x11"):
        return st
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "unknown"


def enable_per_monitor_dpi_awareness() -> None:
    """Enables Per-Monitor DPI Awareness v2 on Windows 10/11 before any window or coordinate query."""
    if not IS_WINDOWS:
        return
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                import ctypes

                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def parse_xrandr_output(output: str, scale_hint: float = 1.0) -> list[DisplayMetrics]:
    """Parses `xrandr --query` connected monitor lines (pure function, directly unit-tested)."""
    displays: list[tuple[bool, DisplayMetrics]] = []
    # Example: "eDP-1 connected primary 2560x1600+0+0 (normal ...) 302mm x 189mm"
    pattern = re.compile(
        r"^(\S+)\s+connected\s+(primary\s+)?(\d+)x(\d+)\+(-?\d+)\+(-?\d+).*?(?:(\d+)mm\s+x\s+(\d+)mm)?\s*$"
    )
    scale = max(1.0, float(scale_hint) if math.isfinite(scale_hint) else 1.0)
    for line in output.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        name = m.group(1)
        is_primary = bool(m.group(2))
        phys_w = float(int(m.group(3)))
        phys_h = float(int(m.group(4)))
        phys_x = float(int(m.group(5)))
        phys_y = float(int(m.group(6)))
        w_mm = float(int(m.group(7))) if m.group(7) else 0.0
        h_mm = float(int(m.group(8))) if m.group(8) else 0.0
        if not (120.0 <= w_mm <= 2000.0 and 80.0 <= h_mm <= 1500.0):
            diag_in = 15.6 if phys_w >= 2400 else 24.0
            aspect = phys_w / max(1.0, phys_h)
            h_mm = (diag_in * 25.4) / math.hypot(aspect, 1.0)
            w_mm = h_mm * aspect
        label = f"{name}" + (" (Primary)" if is_primary else "")
        displays.append(
            (
                is_primary,
                DisplayMetrics(
                    display_id=len(displays),
                    name=label,
                    frame_top_left=Rect(phys_x / scale, phys_y / scale, phys_w / scale, phys_h / scale),
                    physical_frame=Rect(phys_x, phys_y, phys_w, phys_h),
                    physical_width_mm=w_mm,
                    physical_height_mm=h_mm,
                    backing_scale_factor=scale,
                ),
            )
        )
    displays.sort(key=lambda item: (not item[0], item[1].physical_frame.x, item[1].physical_frame.y))
    return [d for _, d in displays]


def _enumerate_linux_displays() -> list[DisplayMetrics]:
    # 1. Prefer live Qt6 QGuiApplication.screens() when a Qt application is running (works on BOTH Wayland & X11!)
    try:
        from PySide6.QtGui import QGuiApplication

        app = QGuiApplication.instance()
        if app is not None:
            screens = app.screens()
            primary = app.primaryScreen()
            out: list[tuple[bool, DisplayMetrics]] = []
            for idx, scr in enumerate(screens):
                geo = scr.geometry()
                dpr = max(1.0, float(scr.devicePixelRatio()))
                phys_sz = scr.physicalSize()
                w_mm = float(phys_sz.width())
                h_mm = float(phys_sz.height())
                if not (120.0 <= w_mm <= 2000.0 and 80.0 <= h_mm <= 1500.0):
                    aspect = max(1.0, float(geo.width())) / max(1.0, float(geo.height()))
                    diag_in = 15.6 if dpr > 1.2 else 24.0
                    h_mm = (diag_in * 25.4) / math.hypot(aspect, 1.0)
                    w_mm = h_mm * aspect
                is_prim = scr == primary
                label = (scr.name() or f"Display {idx + 1}") + (" (Primary)" if is_prim else "")
                out.append(
                    (
                        is_prim,
                        DisplayMetrics(
                            display_id=idx,
                            name=label,
                            frame_top_left=Rect(float(geo.x()), float(geo.y()), float(geo.width()), float(geo.height())),
                            physical_frame=Rect(
                                float(geo.x()) * dpr,
                                float(geo.y()) * dpr,
                                float(geo.width()) * dpr,
                                float(geo.height()) * dpr,
                            ),
                            physical_width_mm=w_mm,
                            physical_height_mm=h_mm,
                            backing_scale_factor=dpr,
                        ),
                    )
                )
            if out:
                out.sort(key=lambda item: (not item[0], item[1].physical_frame.x, item[1].physical_frame.y))
                return [d for _, d in out]
    except Exception:
        pass

    # 2. Fallback to `xrandr --query` on X11 / XWayland
    try:
        res = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, timeout=1.5)
        if res.returncode == 0 and res.stdout:
            scale_env = float(os.environ.get("GDK_SCALE") or os.environ.get("QT_SCALE_FACTOR") or "1.0")
            parsed = parse_xrandr_output(res.stdout, scale_hint=scale_env)
            if parsed:
                return parsed
    except Exception:
        pass

    return [DisplayMetrics()]


def enumerate_displays() -> list[DisplayMetrics]:
    """Enumerates connected displays on Windows & Linux with exact rects, DPI scale, and mm dimensions."""
    if IS_LINUX:
        return _enumerate_linux_displays()
    if not IS_WINDOWS:
        return [
            DisplayMetrics(
                display_id=0,
                name="Primary Display",
                frame_top_left=Rect(0.0, 0.0, 1920.0, 1080.0),
                physical_frame=Rect(0.0, 0.0, 1920.0, 1080.0),
                physical_width_mm=345.0,
                physical_height_mm=194.0,
                backing_scale_factor=1.0,
            )
        ]

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    try:
        shcore = ctypes.windll.shcore
    except Exception:
        shcore = None

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    displays: list[tuple[bool, DisplayMetrics]] = []

    def _callback(hmon, _hdc, _lprect, _lparam):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            return True

        r = info.rcMonitor
        phys_w = float(max(1, r.right - r.left))
        phys_h = float(max(1, r.bottom - r.top))

        dpi_x = ctypes.c_uint(96)
        dpi_y = ctypes.c_uint(96)
        if shcore is not None:
            try:
                res = shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
                if res != 0:
                    dpi_x.value = 96
            except Exception:
                dpi_x.value = 96
        scale = max(1.0, float(dpi_x.value) / 96.0)

        width_mm = 0.0
        height_mm = 0.0
        try:
            dc = gdi32.CreateDCW("DISPLAY", info.szDevice, None, None)
            if dc:
                try:
                    w_mm = float(gdi32.GetDeviceCaps(dc, 4))
                    h_mm = float(gdi32.GetDeviceCaps(dc, 6))
                    if 120.0 <= w_mm <= 2000.0 and 80.0 <= h_mm <= 1500.0:
                        width_mm = w_mm
                        height_mm = h_mm
                finally:
                    gdi32.DeleteDC(dc)
        except Exception:
            pass

        if width_mm <= 0.0 or height_mm <= 0.0:
            diag_in = 15.6 if scale >= 1.25 else 24.0
            aspect = phys_w / max(1.0, phys_h)
            height_mm = (diag_in * 25.4) / math.hypot(aspect, 1.0)
            width_mm = height_mm * aspect

        is_primary = bool(info.dwFlags & 1)
        idx = len(displays)
        label = f"Display {idx + 1}" + (" (Primary)" if is_primary else "")
        logical_rect = Rect(float(r.left) / scale, float(r.top) / scale, phys_w / scale, phys_h / scale)
        phys_rect = Rect(float(r.left), float(r.top), phys_w, phys_h)
        displays.append(
            (
                is_primary,
                DisplayMetrics(
                    display_id=int(hmon),
                    name=label,
                    frame_top_left=logical_rect,
                    physical_frame=phys_rect,
                    physical_width_mm=width_mm,
                    physical_height_mm=height_mm,
                    backing_scale_factor=scale,
                ),
            )
        )
        return True

    try:
        user32.EnumDisplayMonitors(0, 0, MONITORENUMPROC(_callback), 0)
    except Exception:
        pass

    if not displays:
        return [DisplayMetrics()]
    displays.sort(key=lambda item: (not item[0], item[1].physical_frame.x, item[1].physical_frame.y))
    return [d for _, d in displays]


def active_display_metrics(monitor_index: int = 0) -> DisplayMetrics:
    all_disp = enumerate_displays()
    if 0 <= monitor_index < len(all_disp):
        return all_disp[monitor_index]
    return all_disp[0]


def clamp_to_display(local_pt: Point, display: DisplayMetrics, margin: float = 0.0) -> Point:
    w = display.frame_top_left.width
    h = display.frame_top_left.height
    x = max(margin, min(max(margin, w - margin), local_pt.x))
    y = max(margin, min(max(margin, h - margin), local_pt.y))
    return Point(x, y)


def physical_to_local_dip(phys_pt: Point, display: DisplayMetrics) -> Point:
    scale = max(1e-4, display.backing_scale_factor)
    return Point(
        (phys_pt.x - display.physical_frame.x) / scale,
        (phys_pt.y - display.physical_frame.y) / scale,
    )


def local_dip_to_physical(local_pt: Point, display: DisplayMetrics) -> Point:
    scale = max(1e-4, display.backing_scale_factor)
    return Point(
        display.physical_frame.x + local_pt.x * scale,
        display.physical_frame.y + local_pt.y * scale,
    )


def physical_rect_to_local_dip(phys_rect: Rect, display: DisplayMetrics) -> Rect:
    scale = max(1e-4, display.backing_scale_factor)
    return Rect(
        x=(phys_rect.x - display.physical_frame.x) / scale,
        y=(phys_rect.y - display.physical_frame.y) / scale,
        width=phys_rect.width / scale,
        height=phys_rect.height / scale,
    )


def local_rect_to_physical(local_rect: Rect, display: DisplayMetrics) -> Rect:
    scale = max(1e-4, display.backing_scale_factor)
    return Rect(
        x=display.physical_frame.x + local_rect.x * scale,
        y=display.physical_frame.y + local_rect.y * scale,
        width=local_rect.width * scale,
        height=local_rect.height * scale,
    )


def get_cursor_physical_point() -> Optional[Point]:
    if IS_WINDOWS:
        try:
            import ctypes
            from ctypes import wintypes

            pt = wintypes.POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return Point(float(pt.x), float(pt.y))
        except Exception:
            return None
    elif IS_LINUX:
        # Fast direct X11 XQueryPointer via ctypes (no subprocess overhead).
        try:
            import ctypes

            x11 = ctypes.CDLL("libX11.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XDefaultRootWindow.restype = ctypes.c_ulong
            x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            dpy = x11.XOpenDisplay(None)
            if not dpy:
                return None
            try:
                root = x11.XDefaultRootWindow(dpy)
                r_ret = ctypes.c_ulong()
                c_ret = ctypes.c_ulong()
                rx, ry, wx, wy = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
                mask = ctypes.c_uint()
                if x11.XQueryPointer(
                    dpy,
                    root,
                    ctypes.byref(r_ret),
                    ctypes.byref(c_ret),
                    ctypes.byref(rx),
                    ctypes.byref(ry),
                    ctypes.byref(wx),
                    ctypes.byref(wy),
                    ctypes.byref(mask),
                ):
                    return Point(float(rx.value), float(ry.value))
            finally:
                x11.XCloseDisplay(dpy)
        except Exception:
            return None
    return None
