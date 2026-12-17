"""Sightline desktop icon renderer using bundled high-res optical artwork (matching macOS Sightline.app)."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)


def _find_icon_source_path(ai_share: bool = False) -> Optional[Path]:
    filename = "AppIconAIShare.png" if ai_share else "AppIconSource.png"
    candidates: list[Path] = [
        Path(__file__).resolve().parent / "assets" / filename,
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "sightline_desktop" / "ui" / "assets" / filename)
        candidates.append(Path(meipass) / "assets" / filename)
    # Dev checkout fallback to repo root Resources/
    candidates.append(Path(__file__).resolve().parents[3] / "Resources" / filename)
    for p in candidates:
        if p.is_file():
            return p
    return None


@lru_cache(maxsize=4)
def _load_master_image(ai_share: bool = False) -> Optional[QImage]:
    src = _find_icon_source_path(ai_share=ai_share)
    if src is None and ai_share:
        src = _find_icon_source_path(ai_share=False)
    if src is None:
        return None
    img = QImage(str(src))
    if img.isNull():
        return None
    return img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


def _desaturate_paused(src: QImage) -> QImage:
    """Returns a subtly dimmed, cool-slate desaturated copy for Paused state."""
    gray = src.convertToFormat(QImage.Format.Format_Grayscale8).convertToFormat(
        QImage.Format.Format_ARGB32_Premultiplied
    )
    out = QImage(src.size(), QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.drawImage(0, 0, gray)
    p.setOpacity(0.24)
    p.drawImage(0, 0, src)
    p.setOpacity(1.0)
    p.fillRect(out.rect(), QColor(6, 10, 20, 64))
    p.end()
    return out


def _render_fallback_pixmap(size: int, active: bool, ai_share: bool) -> QPixmap:
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    s = float(size)

    inset = s * 0.06
    bg_rect = QRectF(inset, inset, s - 2.0 * inset, s - 2.0 * inset)
    bg_path = QPainterPath()
    bg_path.addRoundedRect(bg_rect, s * 0.22, s * 0.22)
    p.save()
    p.setClipPath(bg_path)

    grad = QLinearGradient(0.0, 0.0, s, s)
    if ai_share:
        grad.setColorAt(0.0, QColor(14, 10, 28))
        grad.setColorAt(1.0, QColor(28, 16, 44))
    else:
        grad.setColorAt(0.0, QColor(8, 14, 28))
        grad.setColorAt(1.0, QColor(18, 32, 56))
    p.fillRect(QRectF(0.0, 0.0, s, s), QBrush(grad))

    cx = s * 0.5
    cy = s * 0.5
    eye_w = s * 0.36
    eye_h = s * 0.22

    eye_path = QPainterPath()
    eye_path.moveTo(QPointF(cx - eye_w, cy))
    eye_path.quadTo(QPointF(cx, cy - eye_h * 1.65), QPointF(cx + eye_w, cy))
    eye_path.quadTo(QPointF(cx, cy + eye_h * 1.65), QPointF(cx - eye_w, cy))

    if not active:
        outer_color = QColor(148, 163, 184, 210)
        iris_fill = QColor(148, 163, 184, 48)
        iris_stroke = QColor(175, 190, 208, 220)
        glint_color = QColor(220, 230, 240)
    elif ai_share:
        outer_color = QColor(255, 58, 162, 235)
        iris_fill = QColor(255, 36, 153, 66)
        iris_stroke = QColor(235, 92, 255, 242)
        glint_color = QColor(255, 175, 224)
    else:
        outer_color = QColor(64, 224, 245, 235)
        iris_fill = QColor(36, 214, 199, 66)
        iris_stroke = QColor(71, 245, 209, 242)
        glint_color = QColor(115, 250, 255)

    p.setPen(QPen(outer_color, max(1.5, s * 0.036), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(eye_path)

    iris_r = s * 0.16
    p.setBrush(QBrush(iris_fill))
    p.setPen(QPen(iris_stroke, max(1.2, s * 0.028)))
    p.drawEllipse(QPointF(cx, cy), iris_r, iris_r)

    pupil_r = s * 0.068
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(QColor(255, 255, 255)))
    p.drawEllipse(QPointF(cx, cy), pupil_r, pupil_r)

    glint_r = s * 0.026
    p.setBrush(QBrush(glint_color))
    p.drawEllipse(QPointF(cx + iris_r * 0.45, cy - iris_r * 0.45), glint_r, glint_r)

    p.restore()
    p.end()
    return QPixmap.fromImage(img)


def render_sightline_pixmap(size: int = 256, active: bool = True, ai_share: bool = False) -> QPixmap:
    master = _load_master_image(ai_share=ai_share)
    if master is None:
        return _render_fallback_pixmap(size=size, active=active, ai_share=ai_share)

    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)

    s = float(size)
    inset = s * 0.055 if size >= 32 else s * 0.03
    body = s - 2.0 * inset
    radius = body * 0.2237
    body_rect = QRectF(inset, inset, body, body)

    clip_path = QPainterPath()
    clip_path.addRoundedRect(body_rect, radius, radius)

    body_px = max(1, int(round(body)))
    scaled = master.scaled(
        body_px,
        body_px,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    if not active:
        scaled = _desaturate_paused(scaled)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    p.save()
    p.setClipPath(clip_path)
    p.drawImage(body_rect, scaled)
    p.restore()

    # Subtle top-lit specular glass inner rim highlight matching native macOS & Win11 icons
    rim_w = max(0.8, s * 0.008)
    rim_rect = body_rect.adjusted(rim_w * 0.5, rim_w * 0.5, -rim_w * 0.5, -rim_w * 0.5)
    rim_path = QPainterPath()
    rim_path.addRoundedRect(rim_rect, max(1.0, radius - rim_w * 0.5), max(1.0, radius - rim_w * 0.5))
    rim_grad = QLinearGradient(0.0, body_rect.top(), 0.0, body_rect.bottom())
    rim_grad.setColorAt(0.0, QColor(255, 255, 255, 72 if active else 38))
    rim_grad.setColorAt(0.45, QColor(255, 255, 255, 18 if active else 10))
    if active and ai_share:
        rim_grad.setColorAt(1.0, QColor(255, 36, 153, 82))
    elif active:
        rim_grad.setColorAt(1.0, QColor(31, 199, 240, 68))
    else:
        rim_grad.setColorAt(1.0, QColor(255, 255, 255, 10))
    p.setPen(QPen(QBrush(rim_grad), rim_w))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(rim_path)

    p.end()
    return QPixmap.fromImage(img)


def make_sightline_icon(active: bool = True, ai_share: bool = False) -> QIcon:
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(render_sightline_pixmap(sz, active=active, ai_share=ai_share))
    return icon


def export_icon_files(out_dir: Path) -> tuple[Path, Path]:
    """Exports `sightline.png` (Linux .desktop) and `sightline.ico` (Windows exe/shortcut)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "sightline.png"
    ico_path = out_dir / "sightline.ico"
    pm256 = render_sightline_pixmap(256, active=True, ai_share=False)
    pm256.save(str(png_path), "PNG")
    try:
        from PIL import Image

        pm512 = render_sightline_pixmap(512, active=True, ai_share=False)
        tmp512 = out_dir / ".sightline_512_tmp.png"
        pm512.save(str(tmp512), "PNG")
        try:
            pil_img = Image.open(tmp512).convert("RGBA")
            pil_img.save(
                ico_path,
                format="ICO",
                sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
            )
        finally:
            tmp512.unlink(missing_ok=True)
    except Exception:
        pm256.save(str(ico_path), "ICO")
    return png_path, ico_path
