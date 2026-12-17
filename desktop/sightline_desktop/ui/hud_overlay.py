"""Transparent, click-through, non-activating floating HUD overlay for Windows & Linux.

- Windows: Win32 `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`
  + live `SetWindowDisplayAffinity` (`WDA_EXCLUDEFROMCAPTURE` by default, switched live to `WDA_NONE`
  when OpenAI Skydive Mode is enabled!).
- Linux: Qt `WindowTransparentForInput | FramelessWindowHint | WindowStaysOnTopHint | Tool`
  + X11 `XShapeCombineRectangles` empty input shape so mouse clicks pass cleanly through.
"""

from __future__ import annotations

import math
import sys
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from ..agent_gaze_context import friendly_role_name
from ..models import EyeMotionState, ScreenTargetKind, TelemetrySnapshot

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")

LIVE_EYE_COLOR = QColor(255, 36, 153)  # Vivid Hot Magenta (#FF2499)
PINNED_EYE_COLOR = QColor(255, 204, 31)  # Bright Gold (#FFCC1F)
ACCENT_CYAN = QColor(36, 210, 245)
MINT_COLOR = QColor(68, 232, 184)


def _apply_win32_overlay_styles(hwnd: int, capture_visible: bool) -> None:
    if not IS_WINDOWS or not hwnd:
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        GWL_EXSTYLE = -20
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_LAYERED = 0x00080000
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOPMOST = 0x00000008
        WDA_NONE = 0x00000000
        WDA_EXCLUDEFROMCAPTURE = 0x00000011

        if ctypes.sizeof(ctypes.c_void_p) == 8:
            get_wl = user32.GetWindowLongPtrW
            set_wl = user32.SetWindowLongPtrW
            get_wl.restype = ctypes.c_ssize_t
            set_wl.restype = ctypes.c_ssize_t
            get_wl.argtypes = [ctypes.c_void_p, ctypes.c_int]
            set_wl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
        else:
            get_wl = user32.GetWindowLongW
            set_wl = user32.SetWindowLongW
            get_wl.restype = ctypes.c_long
            set_wl.restype = ctypes.c_long
            get_wl.argtypes = [ctypes.c_void_p, ctypes.c_int]
            set_wl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]

        ex = get_wl(hwnd, GWL_EXSTYLE)
        desired = ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST
        if desired != ex:
            set_wl(hwnd, GWL_EXSTYLE, desired)

        user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.SetWindowDisplayAffinity.restype = ctypes.c_int
        affinity = WDA_NONE if capture_visible else WDA_EXCLUDEFROMCAPTURE
        user32.SetWindowDisplayAffinity(hwnd, affinity)
    except Exception:
        pass


def _apply_x11_click_through(win_id: int) -> None:
    if not IS_LINUX or not win_id:
        return
    try:
        import ctypes

        x11 = ctypes.CDLL("libX11.so.6")
        xext = ctypes.CDLL("libXext.so.6")
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return
        try:
            # ShapeInput = 2, ShapeSet = 0 -> empty rectangle list makes entire window click-through!
            xext.XShapeCombineRectangles(dpy, ctypes.c_ulong(win_id), 2, 0, 0, None, 0, 0, 0)
            x11.XFlush(dpy)
        finally:
            x11.XCloseDisplay(dpy)
    except Exception:
        pass


class GazeOverlayHUDWindow(QWidget):
    def __init__(self) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._snapshot: TelemetrySnapshot = TelemetrySnapshot()
        self._skydive_mode: bool = False
        self._show_uncertainty: bool = True
        self._show_ax_map: bool = False
        self._show_agent_strip: bool = False
        self._candidate_cycle_enabled: bool = True
        self._last_capture_visible: Optional[bool] = None

    def update_state(
        self,
        snapshot: TelemetrySnapshot,
        visible: bool,
        is_tracking: bool,
        skydive_mode: bool,
        show_uncertainty: bool,
        show_ax_map: bool,
        show_agent_strip: bool,
        candidate_cycle_enabled: bool,
    ) -> None:
        self._snapshot = snapshot
        self._skydive_mode = skydive_mode
        self._show_uncertainty = show_uncertainty
        self._show_ax_map = show_ax_map
        self._show_agent_strip = show_agent_strip
        self._candidate_cycle_enabled = candidate_cycle_enabled

        if visible and is_tracking:
            frame = snapshot.active_display.frame_top_left
            x, y, w, h = int(round(frame.x)), int(round(frame.y)), max(320, int(round(frame.width))), max(200, int(round(frame.height)))
            if self.geometry().x() != x or self.geometry().y() != y or self.width() != w or self.height() != h:
                self.setGeometry(x, y, w, h)
            if not self.isVisible():
                self.show()
                self._last_capture_visible = None
            if IS_WINDOWS and self._last_capture_visible != skydive_mode:
                _apply_win32_overlay_styles(int(self.winId()), capture_visible=skydive_mode)
                self._last_capture_visible = skydive_mode
            elif IS_LINUX and self._last_capture_visible is None:
                _apply_x11_click_through(int(self.winId()))
                self._last_capture_visible = skydive_mode
            self.update()
        else:
            if self.isVisible():
                self.hide()

    def paintEvent(self, _event) -> None:
        snap = self._snapshot
        fused = snap.fused
        agent_ctx = snap.agent_context
        is_skydive = self._skydive_mode

        disp_w = max(320.0, snap.active_display.frame_top_left.width)
        disp_h = max(200.0, snap.active_display.frame_top_left.height)
        sx = self.width() / disp_w
        sy = self.height() / disp_h

        has_live = (
            snap.is_face_detected
            and fused.motion_state != EyeMotionState.BLINK
            and fused.filtered_raw_point.is_finite
            and fused.fused_point.is_finite
        )
        if not has_live and not (is_skydive and agent_ctx.pinned_fixation is not None):
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        focus_color = LIVE_EYE_COLOR if is_skydive else ACCENT_CYAN

        # 0. Optional map of all discovered UI accessibility elements
        if not is_skydive and has_live and self._show_ax_map:
            snapped_id = fused.snapped_target.id if fused.snapped_target else None
            c = QColor(focus_color)
            c.setAlpha(72)
            p.setPen(QPen(c, 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for t in snap.visible_targets:
                if t.id == snapped_id or not t.frame.is_positive:
                    continue
                r = QRectF(t.frame.x * sx - 0.5, t.frame.y * sy - 0.5, t.frame.width * sx + 1.0, t.frame.height * sy + 1.0)
                cr = min(6.0, max(3.0, min(r.width(), r.height()) * 0.2))
                p.drawRoundedRect(r, cr, cr)

        # 1. Calibrated 1-sigma uncertainty ellipse
        if (
            not is_skydive
            and has_live
            and self._show_uncertainty
            and math.isfinite(fused.sigma_x)
            and math.isfinite(fused.sigma_y)
            and fused.sigma_x > 0.0
            and fused.sigma_y > 0.0
        ):
            rx = fused.filtered_raw_point.x * sx
            ry = fused.filtered_raw_point.y * sy
            c = QColor(focus_color)
            c.setAlpha(38 if fused.snapped_target is not None else 68)
            pen = QPen(c, 1.2, Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([5.0, 4.0])
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(rx, ry), fused.sigma_x * sx, fused.sigma_y * sy)

        # 1b. Secondary candidates inside uncertainty cone
        if (
            not is_skydive
            and has_live
            and self._candidate_cycle_enabled
            and len(fused.top_candidates) > 1
            and fused.snapped_target is not None
        ):
            snapped_id = fused.snapped_target.id
            c = QColor(focus_color)
            c.setAlpha(58)
            pen = QPen(c, 1.25, Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([4.0, 3.0])
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for alt in fused.top_candidates:
                if alt.id == snapped_id or not alt.frame.is_positive:
                    continue
                r = QRectF(alt.frame.x * sx - 1.0, alt.frame.y * sy - 1.0, alt.frame.width * sx + 2.0, alt.frame.height * sy + 2.0)
                cr = min(8.0, max(4.0, min(r.width(), r.height()) * 0.22))
                p.drawRoundedRect(r, cr, cr)

        # 1c. Skydive Mode: Optional Pinned Eye Spot (Alt+G)
        if is_skydive and agent_ctx.pinned_fixation is not None and agent_ctx.pinned_fixation.gaze_point.is_finite:
            pt = QPointF(agent_ctx.pinned_fixation.gaze_point.x * sx, agent_ctx.pinned_fixation.gaze_point.y * sy)
            self._draw_crosshair_reticle(p, pt, 19.0, PINNED_EYE_COLOR, center_color=PINNED_EYE_COLOR)
            place_below = pt.y() < 60.0
            tag_y = min(self.height() - 22.0, pt.y() + 36.0) if place_below else max(22.0, pt.y() - 36.0)
            tag_x = min(max(pt.x(), 110.0), self.width() - 110.0)
            self._draw_capsule_pill(
                p,
                QPointF(tag_x, tag_y),
                "PINNED EYE TARGET",
                bg=PINNED_EYE_COLOR,
                fg=QColor(10, 10, 12),
                border=QColor(0, 0, 0, 195),
                bold=True,
            )

        # 2. Live Gaze Indicator
        if has_live:
            raw_pt = QPointF(fused.filtered_raw_point.x * sx, fused.filtered_raw_point.y * sy)
            fused_pt = QPointF(fused.fused_point.x * sx, fused.fused_point.y * sy)

            if is_skydive:
                self._draw_crosshair_reticle(p, fused_pt, 17.0, LIVE_EYE_COLOR, center_color=QColor(255, 255, 255))
                dwell_sec = agent_ctx.current_fixation.dwell_seconds if agent_ctx.current_fixation else 0.0
                label = f"USER EYES · {dwell_sec:.1f}s" if dwell_sec >= 0.4 else "USER EYES"
                place_above = fused_pt.y() > self.height() - 54.0
                tag_y = max(22.0, fused_pt.y() - 34.0) if place_above else min(self.height() - 22.0, fused_pt.y() + 34.0)
                tag_x = min(max(fused_pt.x(), 84.0), self.width() - 84.0)
                self._draw_capsule_pill(
                    p,
                    QPointF(tag_x, tag_y),
                    label,
                    bg=QColor(8, 10, 16, 224),
                    fg=QColor(255, 255, 255),
                    border=LIVE_EYE_COLOR,
                    bold=True,
                    dwell_progress=fused.dwell_progress,
                )
            elif fused.snapped_target is not None and fused.snapped_target.frame.is_positive:
                target = fused.snapped_target
                r = QRectF(target.frame.x * sx, target.frame.y * sy, target.frame.width * sx, target.frame.height * sy)
                radius = min(11.0, max(5.0, min(r.width(), r.height()) * 0.24))
                ring_color = MINT_COLOR if target.kind == ScreenTargetKind.TEXT_LINE else focus_color

                halo = QColor(ring_color)
                halo.setAlpha(68)
                p.setPen(QPen(halo, 6.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(r.adjusted(-5, -5, 5, 5), radius + 4.0, radius + 4.0)

                key_r = r.adjusted(-2, -2, 2, 2)
                fill_c = QColor(ring_color)
                fill_c.setAlpha(20)
                p.setBrush(QBrush(fill_c))
                p.setPen(QPen(QColor(0, 0, 0, 175), 5.0))
                p.drawRoundedRect(key_r, radius + 1.5, radius + 1.5)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(ring_color, 3.0))
                p.drawRoundedRect(key_r, radius + 1.5, radius + 1.5)

                p.setPen(QPen(QColor(255, 255, 255, 140), 0.9))
                p.drawRoundedRect(r.adjusted(-0.5, -0.5, 0.5, 0.5), max(3.0, radius), max(3.0, radius))

                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(255, 255, 255, 115)))
                p.drawEllipse(raw_pt, 3.0, 3.0)

                # Floating accessibility badge
                role_label = friendly_role_name(target.role)
                title = target.title or role_label
                if len(title) > 36:
                    title = title[:33] + "…"
                badge_text = f"{title} · {role_label}"
                cand_count = len(fused.top_candidates)
                if self._candidate_cycle_enabled and cand_count > 1:
                    idx = next((i + 1 for i, c in enumerate(fused.top_candidates) if c.id == target.id), 1)
                    badge_text += f"  [Alt+C {idx}/{cand_count}]"

                place_below = r.top() < 46.0
                badge_y = min(self.height() - 22.0, r.bottom() + 18.0) if place_below else max(18.0, r.top() - 18.0)
                badge_x = min(max(r.center().x(), 150.0), self.width() - 150.0)
                self._draw_capsule_pill(
                    p,
                    QPointF(badge_x, badge_y),
                    badge_text,
                    bg=QColor(10, 12, 18, 212),
                    fg=QColor(255, 255, 255),
                    border=ring_color,
                    bold=False,
                    dwell_progress=fused.dwell_progress,
                )
            else:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(255, 255, 255, 128)))
                p.drawEllipse(raw_pt, 3.0, 3.0)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(focus_color, 2.0))
                p.drawEllipse(fused_pt, 10.0, 10.0)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(focus_color))
                p.drawEllipse(fused_pt, 2.5, 2.5)

        # 3. Optional Skydive Corner Metadata Card (gaze-dodging top-right / top-left)
        if is_skydive and self._show_agent_strip:
            gaze_top_right = has_live and (fused.filtered_raw_point.x * sx) > (self.width() - 410.0) and (fused.filtered_raw_point.y * sy) < 195.0
            card_w = 344.0
            card_h = 74.0 if agent_ctx.pinned_fixation is not None else 56.0
            card_x = 18.0 if gaze_top_right else max(18.0, self.width() - card_w - 18.0)
            card_y = 22.0
            card_rect = QRectF(card_x, card_y, card_w, card_h)
            p.setBrush(QBrush(QColor(10, 12, 18, 224)))
            p.setPen(QPen(LIVE_EYE_COLOR, 1.5))
            p.drawRoundedRect(card_rect, 11.0, 11.0)

            hdr_font = QFont("Segoe UI", 8)
            hdr_font.setBold(True)
            p.setFont(hdr_font)
            p.setPen(QPen(LIVE_EYE_COLOR))
            p.drawText(QRectF(card_x + 12, card_y + 7, card_w - 24, 16), Qt.AlignmentFlag.AlignLeft, "USER EYES · SIGHTLINE")

            if has_live and agent_ctx.current_fixation is not None:
                cur = agent_ctx.current_fixation
                stat_txt = f"{cur.dwell_seconds:.1f}s" + (f" · {int(round(fused.snap_confidence * 100))}%" if cur.target else "")
                body_txt = cur.display_label
            else:
                stat_txt = "BLINK" if snap.is_face_detected else "PAUSED"
                body_txt = "Using pinned eye target" if agent_ctx.pinned_fixation else "Looking away from camera"

            p.setPen(QPen(QColor(220, 225, 235)))
            p.drawText(QRectF(card_x + 12, card_y + 7, card_w - 24, 16), Qt.AlignmentFlag.AlignRight, stat_txt)

            body_font = QFont("Segoe UI", 10)
            body_font.setBold(True)
            p.setFont(body_font)
            p.setPen(QPen(QColor(255, 255, 255)))
            fm = QFontMetricsF(body_font)
            elided = fm.elidedText(body_txt, Qt.TextElideMode.ElideRight, card_w - 24)
            p.drawText(QRectF(card_x + 12, card_y + 26, card_w - 24, 22), Qt.AlignmentFlag.AlignLeft, elided)

            if agent_ctx.pinned_fixation is not None:
                pin_font = QFont("Segoe UI", 8)
                pin_font.setBold(True)
                p.setFont(pin_font)
                p.setPen(QPen(PINNED_EYE_COLOR))
                pin_txt = f"PINNED: {agent_ctx.pinned_fixation.compact_label}"
                p.drawText(QRectF(card_x + 12, card_y + 49, card_w - 24, 18), Qt.AlignmentFlag.AlignLeft, pin_txt)

        p.end()

    @staticmethod
    def _draw_crosshair_reticle(
        p: QPainter,
        center: QPointF,
        radius: float,
        color: QColor,
        center_color: QColor,
    ) -> None:
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(0, 0, 0, 195), 4.8))
        p.drawEllipse(center, radius, radius)
        p.setPen(QPen(color, 2.5))
        p.drawEllipse(center, radius, radius)

        inner_r = radius - 3.0
        outer_r = radius + 9.0
        ticks = [
            (QPointF(center.x() - outer_r, center.y()), QPointF(center.x() - inner_r, center.y())),
            (QPointF(center.x() + inner_r, center.y()), QPointF(center.x() + outer_r, center.y())),
            (QPointF(center.x(), center.y() - outer_r), QPointF(center.x(), center.y() - inner_r)),
            (QPointF(center.x(), center.y() + inner_r), QPointF(center.x(), center.y() + outer_r)),
        ]
        p.setPen(QPen(QColor(0, 0, 0, 195), 4.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b in ticks:
            p.drawLine(a, b)
        p.setPen(QPen(color, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b in ticks:
            p.drawLine(a, b)

        p.setBrush(QBrush(center_color))
        p.setPen(QPen(QColor(0, 0, 0, 195), 1.0))
        p.drawEllipse(center, 2.8, 2.8)

    @staticmethod
    def _draw_capsule_pill(
        p: QPainter,
        center: QPointF,
        text: str,
        bg: QColor,
        fg: QColor,
        border: QColor,
        bold: bool = False,
        dwell_progress: float = 0.0,
    ) -> None:
        font = QFont("Segoe UI", 9)
        font.setBold(bold)
        p.setFont(font)
        fm = QFontMetricsF(font)
        extra_left = 18.0 if dwell_progress > 0.04 else 0.0
        tw = min(340.0, fm.horizontalAdvance(text))
        w = tw + 20.0 + extra_left
        h = 24.0
        rect = QRectF(center.x() - w * 0.5, center.y() - h * 0.5, w, h)
        p.setBrush(QBrush(bg))
        p.setPen(QPen(border, 1.4))
        p.drawRoundedRect(rect, h * 0.5, h * 0.5)

        if dwell_progress > 0.04:
            ring_rect = QRectF(rect.left() + 7.0, center.y() - 6.0, 12.0, 12.0)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 65), 2.0))
            p.drawEllipse(ring_rect)
            p.setPen(QPen(MINT_COLOR, 2.2))
            p.drawArc(ring_rect, 90 * 16, -int(min(1.0, dwell_progress) * 360 * 16))

        p.setPen(QPen(fg))
        text_rect = QRectF(rect.left() + 10.0 + extra_left, rect.top(), w - 20.0 - extra_left, h)
        elided = fm.elidedText(text, Qt.TextElideMode.ElideRight, text_rect.width())
        p.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, elided)
