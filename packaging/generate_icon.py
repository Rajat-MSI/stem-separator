"""Generate a crisp multi-resolution Windows .ico file from the app's QPainter badge."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from stem_separator.ui.widgets import draw_app_badge


def _write_ico(images: list[QImage], out_path: Path) -> None:
    """Write multiple ARGB32 QImages as a PNG-compressed Windows .ico file."""
    import struct
    from PySide6.QtCore import QBuffer, QIODevice

    png_blobs: list[tuple[int, bytes]] = []
    for img in images:
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "PNG")
        png_blobs.append((img.width(), bytes(buf.data())))
        buf.close()

    header = struct.pack("<HHH", 0, 1, len(png_blobs))
    offset = 6 + 16 * len(png_blobs)
    entries = bytearray()
    payload = bytearray()
    for size, blob in png_blobs:
        dim = 0 if size >= 256 else size
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(blob), offset))
        payload.extend(blob)
        offset += len(blob)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + bytes(entries) + bytes(payload))


def main() -> int:
    _app = QApplication.instance() or QApplication([])
    sizes = (16, 24, 32, 48, 64, 128, 256)
    images: list[QImage] = []
    for px in sizes:
        img = QImage(px, px, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        draw_app_badge(painter, float(px))
        painter.end()
        images.append(img)
    out = ROOT / "packaging" / "app_icon.ico"
    _write_ico(images, out)
    print(f"Generated icon: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
