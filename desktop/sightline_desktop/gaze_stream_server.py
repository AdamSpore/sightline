"""Localhost-only WebSocket telemetry server (`ws://127.0.0.1:18421`) streaming the exact
same JSON schema as macOS `GazeStreamServer.swift`."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Optional

from .models import ScreenTarget, TelemetrySnapshot


def _finite(v: float) -> float:
    return float(v) if math.isfinite(v) else 0.0


def _encode_target(t: Optional[ScreenTarget]) -> Optional[dict]:
    if t is None:
        return None
    return {
        "appName": t.app_name,
        "kind": t.kind.value,
        "role": t.role,
        "title": t.title,
        "x": _finite(t.frame.x),
        "y": _finite(t.frame.y),
        "width": _finite(t.frame.width),
        "height": _finite(t.frame.height),
    }


def build_stream_payload(snapshot: TelemetrySnapshot, skydive_mode_enabled: bool = False) -> dict:
    cur = snapshot.agent_context.current_fixation
    prev = snapshot.agent_context.previous_fixation
    pinned = snapshot.agent_context.pinned_fixation
    return {
        "timestamp": _finite(snapshot.fused.timestamp),
        "isCalibrated": bool(snapshot.fused.is_calibrated),
        "isFaceDetected": bool(snapshot.is_face_detected),
        "motionState": snapshot.fused.motion_state.value,
        "rawX": _finite(snapshot.fused.filtered_raw_point.x),
        "rawY": _finite(snapshot.fused.filtered_raw_point.y),
        "fusedX": _finite(snapshot.fused.fused_point.x),
        "fusedY": _finite(snapshot.fused.fused_point.y),
        "sigmaX": _finite(snapshot.fused.sigma_x),
        "sigmaY": _finite(snapshot.fused.sigma_y),
        "viewingDistanceCM": _finite(snapshot.viewing_distance_cm),
        "headYawRad": _finite(snapshot.head_pose.yaw),
        "headPitchRad": _finite(snapshot.head_pose.pitch),
        "headRollRad": _finite(snapshot.head_pose.roll),
        "snapConfidence": _finite(snapshot.fused.snap_confidence),
        "snappedTarget": _encode_target(snapshot.fused.snapped_target),
        "dwellSeconds": _finite(cur.dwell_seconds) if cur is not None else None,
        "previousTarget": _encode_target(prev.target) if prev is not None else None,
        "pinnedTarget": _encode_target(pinned.target) if pinned is not None else None,
        "skydiveModeEnabled": bool(skydive_mode_enabled),
    }


class GazeStreamServer:
    def __init__(self, port: int = 18421) -> None:
        self.port = int(port)
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._clients: set = set()
        self._running: bool = False
        self._ready_event = threading.Event()

    @property
    def connected_client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._ready_event.clear()
            t = threading.Thread(target=self._run_loop, name="sightline-ws", daemon=True)
            self._thread = t
            t.start()
        self._ready_event.wait(timeout=2.0)

    def stop(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            loop = self._loop
            stop_ev = self._stop_event
            thread = self._thread
        if loop is not None and stop_ev is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop_ev.set)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._clients.clear()
            self._thread = None
            self._loop = None
            self._stop_event = None

    def broadcast(self, snapshot: TelemetrySnapshot, skydive_mode_enabled: bool = False) -> None:
        with self._lock:
            if not self._running or not self._clients or self._loop is None:
                return
            loop = self._loop
        payload = json.dumps(build_stream_payload(snapshot, skydive_mode_enabled), separators=(",", ":"))
        if not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._schedule_send, payload)
            except RuntimeError:
                pass

    def _schedule_send(self, text: str) -> None:
        with self._lock:
            clients = list(self._clients)
        for ws in clients:
            asyncio.ensure_future(self._send_one(ws, text))

    async def _send_one(self, ws, text: str) -> None:
        try:
            await asyncio.wait_for(ws.send(text), timeout=0.25)
        except Exception:
            with self._lock:
                self._clients.discard(ws)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_ev = asyncio.Event()
        with self._lock:
            self._loop = loop
            self._stop_event = stop_ev
        try:
            loop.run_until_complete(self._serve(stop_ev))
        except Exception:
            self._ready_event.set()
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()
            with self._lock:
                self._clients.clear()
                self._running = False

    async def _serve(self, stop_ev: asyncio.Event) -> None:
        import websockets

        async def handler(ws):
            with self._lock:
                self._clients.add(ws)
            try:
                async for _ in ws:
                    pass
            except Exception:
                pass
            finally:
                with self._lock:
                    self._clients.discard(ws)

        try:
            async with websockets.serve(
                handler,
                "127.0.0.1",
                self.port,
                max_size=64 * 1024,
                ping_interval=20,
                ping_timeout=20,
            ):
                self._ready_event.set()
                await stop_ev.wait()
        except OSError:
            self._ready_event.set()
