"""Programmatic Sightline glowing cyan eye icon renderer (matching macOS Sightline.app icon)."""

from __future__ import annotations

from pathlib import Path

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


def render_sightline_pixmap(size: int = 256, active: bool = True) -> QPixmap:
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
    grad.setColorAt(0.0, QColor(13, 20, 36))
    grad.setColorAt(1.0, QColor(23, 41, 61))
    p.fillRect(QRectF(0.0, 0.0, s, s), QBrush(grad))

    cx = s * 0.5
    cy = s * 0.5
    eye_w = s * 0.36
    eye_h = s * 0.22

    eye_path = QPainterPath()
    eye_path.moveTo(QPointF(cx - eye_w, cy))
    eye_path.quadTo(QPointF(cx, cy - eye_h * 1.65), QPointF(cx + eye_w, cy))
    eye_path.quadTo(QPointF(cx, cy + eye_h * 1.65), QPointF(cx - eye_w, cy))

    outer_color = QColor(64, 224, 245, 235) if active else QColor(148, 163, 184, 210)
    p.setPen(QPen(outer_color, max(1.5, s * 0.036), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(eye_path)

    iris_r = s * 0.16
    iris_fill = QColor(36, 214, 199, 66) if active else QColor(148, 163, 184, 48)
    iris_stroke = QColor(71, 245, 209, 242) if active else QColor(175, 190, 208, 220)
    p.setBrush(QBrush(iris_fill))
    p.setPen(QPen(iris_stroke, max(1.2, s * 0.028)))
    p.drawEllipse(QPointF(cx, cy), iris_r, iris_r)

    pupil_r = s * 0.068
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(QColor(255, 255, 255)))
    p.drawEllipse(QPointF(cx, cy), pupil_r, pupil_r)

    glint_r = s * 0.026
    glint_color = QColor(115, 250, 255) if active else QColor(220, 230, 240)
    p.setBrush(QBrush(glint_color))
    p.drawEllipse(QPointF(cx + iris_r * 0.45, cy - iris_r * 0.45), glint_r, glint_r)

    p.restore()
    p.end()
    return QPixmap.fromImage(img)


def make_sightline_icon(active: bool = True) -> QIcon:
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(render_sightline_pixmap(sz, active=active))
    return icon


def export_icon_files(out_dir: Path) -> tuple[Path, Path]:
    """Exports `sightline.png` (Linux .desktop) and `sightline.ico` (Windows exe/shortcut)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "sightline.png"
    ico_path = out_dir / "sightline.ico"
    pm256 = render_sightline_pixmap(256, active=True)
    pm256.save(str(png_path), "PNG")
    try:
        from PIL import Image

        pil_img = Image.open(png_path).convert("RGBA")
        pil_img.save(
            ico_path,
            format="ICO",
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
        )
    except Exception:
        pm256.save(str(ico_path), "ICO")
    return png_path, ico_path
