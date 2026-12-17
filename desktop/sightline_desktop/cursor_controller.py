"""Cross-platform pointer control for Windows (Win32 SetCursorPos/SendInput) and Linux (X11 XTest / xdotool / ydotool):
1. MAGIC Pointing cursor warp
2. Clean unmodified left-click (releases Alt modifier cleanly)
3. Gentle edge gaze-scrolling
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from typing import Optional

from . import display_utils
from .models import DisplayMetrics, EyeMotionState, FusedGazeState, Point

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")
SIGHTLINE_EXTRA_INFO = 0x534C494E  # "SLIN" tag for self-injected Win32 SendInput events


class CursorWarpController:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._edge_dwell_start: Optional[float] = None
        self._edge_direction: int = 0
        self._last_scroll_time: float = 0.0

    def reset_scroll_state(self) -> None:
        with self._lock:
            self._edge_dwell_start = None
            self._edge_direction = 0

    def warp_cursor(self, local_point: Point, display: DisplayMetrics) -> bool:
        if not local_point.is_finite:
            return False
        clamped = display_utils.clamp_to_display(local_point, display, margin=4.0)
        phys = display_utils.local_dip_to_physical(clamped, display)
        px, py = int(round(phys.x)), int(round(phys.y))
        if IS_WINDOWS:
            try:
                import ctypes

                return bool(ctypes.windll.user32.SetCursorPos(px, py))
            except Exception:
                return False
        if IS_LINUX:
            return self._linux_warp(px, py)
        return False

    def click_point(self, local_point: Point, display: DisplayMetrics) -> bool:
        if not local_point.is_finite:
            return False
        clamped = display_utils.clamp_to_display(local_point, display, margin=4.0)
        phys = display_utils.local_dip_to_physical(clamped, display)
        px, py = int(round(phys.x)), int(round(phys.y))
        if IS_WINDOWS:
            if not self.warp_cursor(local_point, display):
                return False
            try:
                self._win32_unmodified_left_click()
                return True
            except Exception:
                return False
        if IS_LINUX:
            return self._linux_click(px, py)
        return False

    def process_gaze_scroll(
        self,
        fused: FusedGazeState,
        display: DisplayMetrics,
        enabled: bool,
    ) -> None:
        if (
            not enabled
            or not fused.is_calibrated
            or not fused.fused_point.is_finite
            or fused.motion_state not in (EyeMotionState.FIXATION, EyeMotionState.READING_SWEEP)
        ):
            self.reset_scroll_state()
            return

        norm_y = fused.fused_point.y / max(1.0, display.frame_top_left.height)
        if norm_y > 0.87:
            desired_dir = -1
        elif norm_y < 0.11:
            desired_dir = 1
        else:
            desired_dir = 0

        now = time.monotonic()
        should_scroll = 0
        with self._lock:
            if desired_dir == 0:
                self._edge_dwell_start = None
                self._edge_direction = 0
            elif desired_dir != self._edge_direction:
                self._edge_direction = desired_dir
                self._edge_dwell_start = now
            elif (
                self._edge_dwell_start is not None
                and (now - self._edge_dwell_start) > 0.65
                and (now - self._last_scroll_time) > 0.05
            ):
                self._last_scroll_time = now
                should_scroll = desired_dir

        if should_scroll != 0:
            if IS_WINDOWS:
                try:
                    self._win32_mouse_wheel(should_scroll * 45)
                except Exception:
                    pass
            elif IS_LINUX:
                self._linux_scroll(should_scroll)

    # MARK: - Linux X11 XTest / xdotool / ydotool Backend

    @staticmethod
    def _linux_warp(px: int, py: int) -> bool:
        try:
            import ctypes

            x11 = ctypes.CDLL("libX11.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XDefaultRootWindow.restype = ctypes.c_ulong
            x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            dpy = x11.XOpenDisplay(None)
            if dpy:
                try:
                    root = x11.XDefaultRootWindow(dpy)
                    x11.XWarpPointer(dpy, 0, root, 0, 0, 0, 0, px, py)
                    x11.XFlush(dpy)
                    return True
                finally:
                    x11.XCloseDisplay(dpy)
        except Exception:
            pass
        if shutil.which("xdotool"):
            try:
                subprocess.run(["xdotool", "mousemove", str(px), str(py)], check=False, timeout=0.5)
                return True
            except Exception:
                pass
        if shutil.which("ydotool"):
            try:
                subprocess.run(["ydotool", "mousemove", "--absolute", "-x", str(px), "-y", str(py)], check=False, timeout=0.5)
                return True
            except Exception:
                pass
        return False

    @staticmethod
    def _linux_click(px: int, py: int) -> bool:
        try:
            import ctypes

            x11 = ctypes.CDLL("libX11.so.6")
            xtst = ctypes.CDLL("libXtst.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XDefaultRootWindow.restype = ctypes.c_ulong
            x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
            x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            x11.XKeysymToKeycode.restype = ctypes.c_uint
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
            xtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]

            dpy = x11.XOpenDisplay(None)
            if dpy:
                try:
                    root = x11.XDefaultRootWindow(dpy)
                    # Release Alt_L (0xFFE9) / Alt_R (0xFFEA) so Alt+Space never causes Alt+Click!
                    for keysym in (0xFFE9, 0xFFEA):
                        kc = x11.XKeysymToKeycode(dpy, keysym)
                        if kc:
                            xtst.XTestFakeKeyEvent(dpy, kc, 0, 0)
                    x11.XWarpPointer(dpy, 0, root, 0, 0, 0, 0, px, py)
                    x11.XFlush(dpy)
                    xtst.XTestFakeButtonEvent(dpy, 1, 1, 0)
                    x11.XFlush(dpy)
                    time.sleep(0.018)
                    xtst.XTestFakeButtonEvent(dpy, 1, 0, 0)
                    x11.XFlush(dpy)
                    return True
                finally:
                    x11.XCloseDisplay(dpy)
        except Exception:
            pass
        if shutil.which("xdotool"):
            try:
                subprocess.run(["xdotool", "mousemove", str(px), str(py), "click", "--clearmodifiers", "1"], check=False, timeout=0.6)
                return True
            except Exception:
                pass
        if shutil.which("ydotool"):
            try:
                subprocess.run(["ydotool", "mousemove", "--absolute", "-x", str(px), "-y", str(py)], check=False, timeout=0.5)
                subprocess.run(["ydotool", "click", "0xC0"], check=False, timeout=0.5)
                return True
            except Exception:
                pass
        return False

    @staticmethod
    def _linux_scroll(direction: int) -> None:
        # X11 button 4 = scroll up, button 5 = scroll down
        btn = 4 if direction > 0 else 5
        try:
            import ctypes

            x11 = ctypes.CDLL("libX11.so.6")
            xtst = ctypes.CDLL("libXtst.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            xtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
            dpy = x11.XOpenDisplay(None)
            if dpy:
                try:
                    xtst.XTestFakeButtonEvent(dpy, btn, 1, 0)
                    xtst.XTestFakeButtonEvent(dpy, btn, 0, 0)
                    x11.XFlush(dpy)
                    return
                finally:
                    x11.XCloseDisplay(dpy)
        except Exception:
            pass
        if shutil.which("xdotool"):
            try:
                subprocess.run(["xdotool", "click", str(btn)], check=False, timeout=0.4)
            except Exception:
                pass

    # MARK: - Windows Win32 SendInput Backend

    @staticmethod
    def _win32_unmodified_left_click() -> None:
        import ctypes
        from ctypes import wintypes

        INPUT_MOUSE = 0
        INPUT_KEYBOARD = 1
        KEYEVENTF_KEYUP = 0x0002
        MOUSEEVENTF_LEFTDOWN = 0x0002
        MOUSEEVENTF_LEFTUP = 0x0004
        VK_LMENU = 0xA4
        VK_RMENU = 0xA5
        ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

        class _INPUTUNION(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("union", _INPUTUNION)]

        user32 = ctypes.windll.user32
        pre_inputs = []
        for vk in (VK_LMENU, VK_RMENU):
            if user32.GetAsyncKeyState(vk) & 0x8000:
                inp = INPUT(type=INPUT_KEYBOARD)
                inp.union.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=SIGHTLINE_EXTRA_INFO)
                pre_inputs.append(inp)
        if pre_inputs:
            arr = (INPUT * len(pre_inputs))(*pre_inputs)
            user32.SendInput(len(pre_inputs), arr, ctypes.sizeof(INPUT))

        down = INPUT(type=INPUT_MOUSE)
        down.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTDOWN, time=0, dwExtraInfo=SIGHTLINE_EXTRA_INFO)
        user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
        time.sleep(0.018)
        up = INPUT(type=INPUT_MOUSE)
        up.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTUP, time=0, dwExtraInfo=SIGHTLINE_EXTRA_INFO)
        user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))

    @staticmethod
    def _win32_mouse_wheel(delta: int) -> None:
        import ctypes
        from ctypes import wintypes

        INPUT_MOUSE = 0
        MOUSEEVENTF_WHEEL = 0x0800
        ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("mi", MOUSEINPUT)]

        ev = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=ctypes.c_uint32(int(delta)).value,
                dwFlags=MOUSEEVENTF_WHEEL,
                time=0,
                dwExtraInfo=SIGHTLINE_EXTRA_INFO,
            ),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(ev), ctypes.sizeof(INPUT))
