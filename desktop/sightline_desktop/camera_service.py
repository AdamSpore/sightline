"""Cross-platform webcam capture service (Windows DirectShow/MSMF & Linux V4L2) with fixed geometry."""

from __future__ import annotations

import glob
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")


def list_available_cameras(max_probes: int = 6) -> list[tuple[int, str]]:
    """Probes camera devices cleanly with friendly names on Linux V4L2 and Windows DirectShow."""
    found: list[tuple[int, str]] = []
    if IS_LINUX:
        dev_paths = sorted(glob.glob("/dev/video*"))
        for dev in dev_paths[: max_probes * 2]:
            suffix = dev.replace("/dev/video", "")
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            cap = None
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        sys_name = Path(f"/sys/class/video4linux/video{idx}/name")
                        friendly = sys_name.read_text(encoding="utf-8").strip() if sys_name.exists() else f"Webcam {idx}"
                        found.append((idx, f"{friendly} (/dev/video{idx})"))
                        if len(found) >= max_probes:
                            break
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
    else:
        backend = cv2.CAP_DSHOW if IS_WINDOWS else cv2.CAP_ANY
        for idx in range(min(4, max_probes)):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    found.append((idx, f"Webcam {idx}"))
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

    if not found:
        found.append((0, "Default Webcam (0)"))
    return found


class CameraCaptureService:
    def __init__(self, camera_index: int = 0, fov_degrees: float = 70.0) -> None:
        self._lock = threading.Lock()
        self.camera_index: int = max(0, int(camera_index))
        self.active_fov_degrees: float = float(fov_degrees)
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._callback: Optional[Callable[[np.ndarray, float], None]] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(
        self,
        on_frame: Callable[[np.ndarray, float], None],
        camera_index: Optional[int] = None,
    ) -> None:
        with self._lock:
            if self._running:
                return
            if camera_index is not None:
                self.camera_index = max(0, int(camera_index))
            cap = self._open_camera(self.camera_index)
            if cap is None:
                hint = (
                    "Check Windows Camera Privacy Settings (Settings -> Privacy & security -> Camera)"
                    if IS_WINDOWS
                    else "Check /dev/video* permissions (add user to the 'video' group: sudo usermod -aG video $USER)"
                )
                raise RuntimeError(
                    f"Could not open webcam {self.camera_index}. {hint} and close other apps using the camera."
                )
            self._cap = cap
            self._callback = on_frame
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, name="sightline-camera", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            thread = self._thread
            self._thread = None
            self._callback = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def _open_camera(self, idx: int) -> Optional[cv2.VideoCapture]:
        if IS_WINDOWS:
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        elif IS_LINUX:
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_ZOOM, 0)
            except Exception:
                pass
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap
            cap.release()
        return None

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        while True:
            with self._lock:
                if not self._running or self._cap is None:
                    break
                cap = self._cap
                cb = self._callback
            ok, frame = cap.read()
            ts = time.monotonic()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                time.sleep(0.015 if consecutive_failures < 10 else 0.05)
                continue
            consecutive_failures = 0
            if cb is not None:
                try:
                    cb(frame, ts)
                except Exception:
                    pass
