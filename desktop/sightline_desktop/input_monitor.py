"""Passive Windows global input monitor & hands-free hotkey dispatcher (Win32 WH_MOUSE_LL / WH_KEYBOARD_LL).

Features (exact parity with macOS `ImplicitCalibrationMonitor.swift`):
1. Ring-buffers trailing 3 seconds of clean non-blinking `GazeObservation`s.
2. Harvests fixation-stable pre-click gaze [-260ms, -80ms] on every real physical mouse click.
3. Tracks cursor position, directional velocity ("User See, User Point" cone), and recent typing.
4. Filters synthetic/injected events (`LLMHF_INJECTED` / `LLKHF_INJECTED` / Sightline `SIGHTLINE_EXTRA_INFO`)
   so Sightline's own clicks and OpenAI Skydive's automated clicks never corrupt personal calibration.
5. Context-eligible Windows global hotkeys (consumed ONLY when eligible):
   - Double-tap Alt: MAGIC Pointing cursor warp (opt-in)
   - Alt + Space: Click highlighted UI element (opt-in)
   - Alt + C: Cycle top-3 Bayesian candidates inside uncertainty cone (never interferes with Windows Alt+Tab!)
   - Alt + R: Instant 1-point drift recenter at cursor
   - Alt + G: Pin / unpin eye target for OpenAI Skydive Mode
"""

from __future__ import annotations

import math
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from . import display_utils
from .cursor_controller import SIGHTLINE_EXTRA_INFO
from .models import DisplayMetrics, GazeObservation, Point

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")

# Win32 hook & event constants
WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
WM_QUIT = 0x0012
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105

LLMHF_INJECTED = 0x00000001
LLMHF_LOWER_IL_INJECTED = 0x00000002
LLKHF_INJECTED = 0x00000010
LLKHF_LOWER_IL_INJECTED = 0x00000002

VK_LMENU = 0xA4
VK_RMENU = 0xA5
VK_MENU = 0x12
VK_SPACE = 0x20
VK_C = 0x43
VK_G = 0x47
VK_R = 0x52
VK_CONTROL = 0x11
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_SHIFT = 0x10
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_LWIN = 0x5B
VK_RWIN = 0x5C


@dataclass(frozen=True)
class CursorInputContext:
    point: Optional[Point] = None
    velocity_pt_per_sec: Point = Point()
    recently_moved: bool = False
    recently_typed: bool = False


def should_ignore_injected_event(
    flags: int,
    extra_info: int,
    filter_all_external_synthetic: bool,
    is_keyboard: bool = False,
) -> bool:
    """Pure classifier matching macOS `ImplicitCalibrationMonitor.shouldIgnoreSyntheticEvent`."""
    if extra_info == SIGHTLINE_EXTRA_INFO:
        return True
    injected_mask = (LLKHF_INJECTED | LLKHF_LOWER_IL_INJECTED) if is_keyboard else (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED)
    is_injected = bool(flags & injected_mask)
    if not is_injected:
        return False
    return bool(filter_all_external_synthetic)


class ImplicitCalibrationMonitor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ring_buffer: list[tuple[float, GazeObservation]] = []
        self._max_buffer_age: float = 3.0

        self._on_implicit_click: Optional[Callable[[GazeObservation, Point], None]] = None
        self._on_warp_hotkey: Optional[Callable[[], None]] = None
        self._on_press_hotkey: Optional[Callable[[], None]] = None
        self._on_cycle_candidate_hotkey: Optional[Callable[[], None]] = None
        self._on_recenter_drift_hotkey: Optional[Callable[[], None]] = None
        self._on_pin_gaze_hotkey: Optional[Callable[[], None]] = None

        self._last_cursor_phys: Point = Point()
        self._last_cursor_move_time: float = 0.0
        self._smoothed_vel_phys_per_sec: Point = Point()
        self._last_key_down_time: float = 0.0
        self._last_alt_tap_time: float = 0.0
        self._alt_down: bool = False
        self._alt_chording: bool = False
        self._ctrl_down: bool = False
        self._shift_down: bool = False
        self._win_down: bool = False
        self._synthetic_ignore_until: float = 0.0

        self.is_implicit_calibration_enabled: bool = True
        self.is_paused_for_calibration: bool = False
        self.is_double_alt_warp_enabled: bool = False
        self.is_alt_space_click_enabled: bool = True
        self.is_candidate_cycle_enabled: bool = True
        self.is_recenter_hotkey_enabled: bool = True
        self.is_pin_gaze_hotkey_enabled: bool = False
        self.filter_all_external_synthetic: bool = False

        self._can_press_target: bool = False
        self._can_cycle_candidates: bool = False
        self._can_recenter_drift: bool = False
        self._can_pin_gaze: bool = False

        self._running: bool = False
        self._hook_thread: Optional[threading.Thread] = None
        self._hook_thread_id: int = 0
        self._linux_mouse_listener = None
        self._linux_kbd_listener = None
        self._dispatch_queue: queue.Queue = queue.Queue(maxsize=64)
        self._dispatch_thread: Optional[threading.Thread] = None

    def set_hotkey_eligibility(
        self,
        can_press: bool,
        can_cycle: bool,
        can_recenter: bool,
        can_pin_gaze: bool = False,
    ) -> None:
        with self._lock:
            self._can_press_target = can_press
            self._can_cycle_candidates = can_cycle
            self._can_recenter_drift = can_recenter
            self._can_pin_gaze = can_pin_gaze

    def notify_synthetic_pointer_event(self, duration_seconds: float = 0.30) -> None:
        until = time.monotonic() + duration_seconds
        with self._lock:
            self._synthetic_ignore_until = max(self._synthetic_ignore_until, until)
            self._smoothed_vel_phys_per_sec = Point()

    def record_observation(self, observation: GazeObservation) -> None:
        if observation.eye_features.is_blinking:
            return
        now = time.monotonic()
        with self._lock:
            self._ring_buffer.append((now, observation))
            cutoff = now - self._max_buffer_age
            if len(self._ring_buffer) > 120:
                self._ring_buffer = [(t, o) for (t, o) in self._ring_buffer if t >= cutoff]

    def latest_input_context(self, display: DisplayMetrics) -> CursorInputContext:
        with self._lock:
            now = time.monotonic()
            recently_typed = self._last_key_down_time > 0.0 and (now - self._last_key_down_time) < 2.2
            if self._last_cursor_move_time <= 0.0:
                return CursorInputContext(recently_typed=recently_typed)
            age = now - self._last_cursor_move_time
            local = display_utils.physical_to_local_dip(self._last_cursor_phys, display)
            scale = max(1e-4, display.backing_scale_factor)
            vel = (
                Point(self._smoothed_vel_phys_per_sec.x / scale, self._smoothed_vel_phys_per_sec.y / scale)
                if age < 0.25
                else Point()
            )
            return CursorInputContext(
                point=local,
                velocity_pt_per_sec=vel,
                recently_moved=age < 1.2,
                recently_typed=recently_typed,
            )

    def current_cursor_local_point(self, display: DisplayMetrics) -> Point:
        live = display_utils.get_cursor_physical_point()
        if live is not None:
            return display_utils.physical_to_local_dip(live, display)
        with self._lock:
            if self._last_cursor_move_time > 0.0:
                return display_utils.physical_to_local_dip(self._last_cursor_phys, display)
        return Point(display.frame_top_left.width * 0.5, display.frame_top_left.height * 0.5)

    def lookup_pre_click_observation(self, click_timestamp: float) -> Optional[GazeObservation]:
        with self._lock:
            win_start = click_timestamp - 0.26
            win_end = click_timestamp - 0.08
            cands = [(t, o) for (t, o) in self._ring_buffer if win_start <= t <= win_end]
            if not cands:
                return None
            if len(cands) >= 2:
                xs = [
                    0.5 * (o.eye_features.left_vision_pupil_offset.x + o.eye_features.right_vision_pupil_offset.x)
                    for _, o in cands
                ]
                ys = [
                    0.5 * (o.eye_features.left_vision_pupil_offset.y + o.eye_features.right_vision_pupil_offset.y)
                    for _, o in cands
                ]
                if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) > 0.14:
                    return None
            target_t = click_timestamp - 0.16
            best = min(cands, key=lambda item: abs(item[0] - target_t))
            return best[1]

    def start(
        self,
        on_implicit_click: Callable[[GazeObservation, Point], None],
        on_warp_hotkey: Callable[[], None],
        on_press_hotkey: Callable[[], None],
        on_cycle_candidate_hotkey: Callable[[], None],
        on_recenter_drift_hotkey: Callable[[], None],
        on_pin_gaze_hotkey: Callable[[], None],
    ) -> None:
        with self._lock:
            self._on_implicit_click = on_implicit_click
            self._on_warp_hotkey = on_warp_hotkey
            self._on_press_hotkey = on_press_hotkey
            self._on_cycle_candidate_hotkey = on_cycle_candidate_hotkey
            self._on_recenter_drift_hotkey = on_recenter_drift_hotkey
            self._on_pin_gaze_hotkey = on_pin_gaze_hotkey
            if self._running:
                return
            self._running = True
            self._dispatch_thread = threading.Thread(
                target=self._dispatch_loop, name="sightline-input-dispatch", daemon=True
            )
            self._dispatch_thread.start()
            if IS_WINDOWS:
                self._hook_thread = threading.Thread(
                    target=self._win32_hook_loop, name="sightline-win32-hooks", daemon=True
                )
                self._hook_thread.start()
            elif IS_LINUX:
                self._start_linux_listeners_locked()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            tid = self._hook_thread_id
            hook_t = self._hook_thread
            disp_t = self._dispatch_thread
            m_list = self._linux_mouse_listener
            k_list = self._linux_kbd_listener
            self._hook_thread = None
            self._dispatch_thread = None
            self._linux_mouse_listener = None
            self._linux_kbd_listener = None
            self._hook_thread_id = 0
        if m_list is not None:
            try:
                m_list.stop()
            except Exception:
                pass
        if k_list is not None:
            try:
                k_list.stop()
            except Exception:
                pass
        if IS_WINDOWS and tid:
            try:
                import ctypes

                ctypes.windll.user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        try:
            self._dispatch_queue.put_nowait(None)
        except queue.Full:
            pass
        if hook_t is not None and hook_t.is_alive():
            hook_t.join(timeout=1.5)
        if disp_t is not None and disp_t.is_alive():
            disp_t.join(timeout=1.5)

    def _enqueue_action(self, fn: Callable[[], None]) -> None:
        try:
            self._dispatch_queue.put_nowait(fn)
        except queue.Full:
            pass

    def _dispatch_loop(self) -> None:
        while True:
            item = self._dispatch_queue.get()
            if item is None:
                break
            try:
                item()
            except Exception:
                pass

    def _win32_hook_loop(self) -> None:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        LRESULT = ctypes.c_ssize_t
        ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = wintypes.BOOL

        class MSLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("pt", wintypes.POINT),
                ("mouseData", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        class KBDLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("vkCode", wintypes.DWORD),
                ("scanCode", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        with self._lock:
            self._hook_thread_id = int(kernel32.GetCurrentThreadId())

        def _mouse_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and l_param:
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                    now = time.monotonic()
                    ignore = should_ignore_injected_event(
                        flags=int(info.flags),
                        extra_info=int(info.dwExtraInfo),
                        filter_all_external_synthetic=self.filter_all_external_synthetic,
                        is_keyboard=False,
                    )
                    if not ignore:
                        phys = Point(float(info.pt.x), float(info.pt.y))
                        if w_param == WM_MOUSEMOVE:
                            with self._lock:
                                if now >= self._synthetic_ignore_until:
                                    dt = now - self._last_cursor_move_time
                                    if 0.002 < dt < 0.25 and self._last_cursor_move_time > 0.0:
                                        vx = (phys.x - self._last_cursor_phys.x) / dt
                                        vy = (phys.y - self._last_cursor_phys.y) / dt
                                        self._smoothed_vel_phys_per_sec = Point(
                                            0.55 * self._smoothed_vel_phys_per_sec.x + 0.45 * vx,
                                            0.55 * self._smoothed_vel_phys_per_sec.y + 0.45 * vy,
                                        )
                                    else:
                                        self._smoothed_vel_phys_per_sec = Point()
                                    self._last_cursor_phys = phys
                                    self._last_cursor_move_time = now
                        elif w_param == WM_LBUTTONDOWN:
                            with self._lock:
                                ok = (
                                    self.is_implicit_calibration_enabled
                                    and not self.is_paused_for_calibration
                                    and now >= self._synthetic_ignore_until
                                )
                                cb = self._on_implicit_click
                            if ok and cb is not None:
                                obs = self.lookup_pre_click_observation(now)
                                if obs is not None:
                                    self._enqueue_action(lambda o=obs, p=phys, f=cb: f(o, p))
                except Exception:
                    pass
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        def _kbd_proc(n_code: int, w_param: int, l_param: int) -> int:
            swallow = False
            if n_code >= 0 and l_param:
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    vk = int(info.vkCode)
                    now = time.monotonic()
                    ignore = should_ignore_injected_event(
                        flags=int(info.flags),
                        extra_info=int(info.dwExtraInfo),
                        filter_all_external_synthetic=self.filter_all_external_synthetic,
                        is_keyboard=True,
                    )
                    if not ignore:
                        is_down = w_param in (WM_KEYDOWN, WM_SYSKEYDOWN)
                        is_up = w_param in (WM_KEYUP, WM_SYSKEYUP)
                        if vk in (VK_LMENU, VK_RMENU, VK_MENU):
                            if is_down:
                                if not self._alt_down:
                                    self._alt_down = True
                                    self._alt_chording = False
                            elif is_up:
                                was_clean_tap = self._alt_down and not self._alt_chording and not (self._ctrl_down or self._shift_down or self._win_down)
                                self._alt_down = False
                                self._alt_chording = False
                                if was_clean_tap and self.is_double_alt_warp_enabled and not self.is_paused_for_calibration:
                                    if 0.04 < (now - self._last_alt_tap_time) < 0.34:
                                        self._last_alt_tap_time = 0.0
                                        cb = self._on_warp_hotkey
                                        if cb is not None:
                                            self._enqueue_action(cb)
                                    else:
                                        self._last_alt_tap_time = now
                        elif vk in (VK_CONTROL, VK_LCONTROL, VK_RCONTROL):
                            self._ctrl_down = is_down
                        elif vk in (VK_SHIFT, VK_LSHIFT, VK_RSHIFT):
                            self._shift_down = is_down
                        elif vk in (VK_LWIN, VK_RWIN):
                            self._win_down = is_down
                        elif is_down:
                            if self._alt_down and not (self._ctrl_down or self._shift_down or self._win_down):
                                self._alt_chording = True
                                with self._lock:
                                    paused = self.is_paused_for_calibration
                                    can_press = self._can_press_target
                                    can_cycle = self._can_cycle_candidates
                                    can_recenter = self._can_recenter_drift
                                    can_pin = self._can_pin_gaze
                                if not paused:
                                    if vk == VK_SPACE and self.is_alt_space_click_enabled and can_press:
                                        cb = self._on_press_hotkey
                                        if cb is not None:
                                            self._enqueue_action(cb)
                                            swallow = True
                                    elif vk == VK_C and self.is_candidate_cycle_enabled and can_cycle:
                                        cb = self._on_cycle_candidate_hotkey
                                        if cb is not None:
                                            self._enqueue_action(cb)
                                            swallow = True
                                    elif vk == VK_R and self.is_recenter_hotkey_enabled and can_recenter:
                                        cb = self._on_recenter_drift_hotkey
                                        if cb is not None:
                                            self._enqueue_action(cb)
                                            swallow = True
                                    elif vk == VK_G and self.is_pin_gaze_hotkey_enabled and can_pin:
                                        cb = self._on_pin_gaze_hotkey
                                        if cb is not None:
                                            self._enqueue_action(cb)
                                            swallow = True
                            else:
                                with self._lock:
                                    self._last_key_down_time = now
                except Exception:
                    pass
            if swallow:
                return 1
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        mouse_cb = HOOKPROC(_mouse_proc)
        kbd_cb = HOOKPROC(_kbd_proc)
        h_mouse = user32.SetWindowsHookExW(WH_MOUSE_LL, mouse_cb, None, 0)
        h_kbd = user32.SetWindowsHookExW(WH_KEYBOARD_LL, kbd_cb, None, 0)
        try:
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            if h_mouse:
                user32.UnhookWindowsHookEx(h_mouse)
            if h_kbd:
                user32.UnhookWindowsHookEx(h_kbd)

    def _start_linux_listeners_locked(self) -> None:
        """Starts non-privileged X11 Record listeners via pynput on Linux (graceful no-op on Wayland)."""
        if display_utils.detect_linux_session_type() == "wayland":
            return
        try:
            from pynput import keyboard, mouse
        except Exception:
            return

        def on_move(x: float, y: float) -> None:
            now = time.monotonic()
            phys = Point(float(x), float(y))
            with self._lock:
                if now < self._synthetic_ignore_until:
                    return
                dt = now - self._last_cursor_move_time
                if 0.002 < dt < 0.25 and self._last_cursor_move_time > 0.0:
                    vx = (phys.x - self._last_cursor_phys.x) / dt
                    vy = (phys.y - self._last_cursor_phys.y) / dt
                    self._smoothed_vel_phys_per_sec = Point(
                        0.55 * self._smoothed_vel_phys_per_sec.x + 0.45 * vx,
                        0.55 * self._smoothed_vel_phys_per_sec.y + 0.45 * vy,
                    )
                else:
                    self._smoothed_vel_phys_per_sec = Point()
                self._last_cursor_phys = phys
                self._last_cursor_move_time = now

        def on_click(x: float, y: float, button, pressed: bool) -> None:
            if not pressed or button != mouse.Button.left:
                return
            now = time.monotonic()
            phys = Point(float(x), float(y))
            with self._lock:
                ok = (
                    self.is_implicit_calibration_enabled
                    and not self.is_paused_for_calibration
                    and now >= self._synthetic_ignore_until
                )
                cb = self._on_implicit_click
            if ok and cb is not None:
                obs = self.lookup_pre_click_observation(now)
                if obs is not None:
                    self._enqueue_action(lambda o=obs, p=phys, f=cb: f(o, p))

        def on_press(key) -> None:
            now = time.monotonic()
            if key in (keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt_gr):
                if not self._alt_down:
                    self._alt_down = True
                    self._alt_chording = False
                return
            if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
                self._ctrl_down = True
                return
            if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
                self._shift_down = True
                return
            if key in (keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r):
                self._win_down = True
                return

            if self._alt_down and not (self._ctrl_down or self._shift_down or self._win_down):
                self._alt_chording = True
                with self._lock:
                    paused = self.is_paused_for_calibration
                    can_press = self._can_press_target
                    can_cycle = self._can_cycle_candidates
                    can_recenter = self._can_recenter_drift
                    can_pin = self._can_pin_gaze
                if not paused:
                    ch = getattr(key, "char", None)
                    ch_l = ch.lower() if isinstance(ch, str) else ""
                    if key == keyboard.Key.space and self.is_alt_space_click_enabled and can_press:
                        if self._on_press_hotkey is not None:
                            self._enqueue_action(self._on_press_hotkey)
                    elif ch_l == "c" and self.is_candidate_cycle_enabled and can_cycle:
                        if self._on_cycle_candidate_hotkey is not None:
                            self._enqueue_action(self._on_cycle_candidate_hotkey)
                    elif ch_l == "r" and self.is_recenter_hotkey_enabled and can_recenter:
                        if self._on_recenter_drift_hotkey is not None:
                            self._enqueue_action(self._on_recenter_drift_hotkey)
                    elif ch_l == "g" and self.is_pin_gaze_hotkey_enabled and can_pin:
                        if self._on_pin_gaze_hotkey is not None:
                            self._enqueue_action(self._on_pin_gaze_hotkey)
            else:
                with self._lock:
                    self._last_key_down_time = now

        def on_release(key) -> None:
            now = time.monotonic()
            if key in (keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt_gr):
                was_clean = (
                    self._alt_down
                    and not self._alt_chording
                    and not (self._ctrl_down or self._shift_down or self._win_down)
                )
                self._alt_down = False
                self._alt_chording = False
                if was_clean and self.is_double_alt_warp_enabled and not self.is_paused_for_calibration:
                    if 0.04 < (now - self._last_alt_tap_time) < 0.34:
                        self._last_alt_tap_time = 0.0
                        if self._on_warp_hotkey is not None:
                            self._enqueue_action(self._on_warp_hotkey)
                    else:
                        self._last_alt_tap_time = now
            elif key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
                self._ctrl_down = False
            elif key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
                self._shift_down = False
            elif key in (keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r):
                self._win_down = False

        try:
            m_listener = mouse.Listener(on_move=on_move, on_click=on_click)
            k_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            m_listener.daemon = True
            k_listener.daemon = True
            m_listener.start()
            k_listener.start()
            self._linux_mouse_listener = m_listener
            self._linux_kbd_listener = k_listener
        except Exception:
            pass

