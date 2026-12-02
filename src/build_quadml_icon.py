# -*- coding: utf-8 -*-
"""Build square QuadML icons from assets/QuadML.png.

Used for the PyInstaller EXE icon (QuadML.spec), the copy next to QuadML.exe
for shortcuts, the Inno Setup icons, the runtime window icon fallbacks
(main_window._resolve_app_icon_path) and the macOS QuadML.icns
(QuadML_mac.spec, via iconutil).

QuadML.png is a wide wordmark, so desktop and taskbar use the same letterboxed
full logo in QuadML.ico. Frames are BMP, not PNG-in-ICO, so Windows Explorer,
PyInstaller and Qt5 can decode them for the taskbar.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.normpath(os.path.join(_CODE_DIR, '..', 'assets'))
LOGO_PNG = os.path.join(ASSETS_DIR, 'QuadML.png')
OUT_ICO = os.path.join(ASSETS_DIR, 'QuadML.ico')
OUT_ICNS = os.path.join(ASSETS_DIR, 'QuadML.icns')
# Windows Explorer prefers these sizes; 256 is important for modern shells.
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)
# Apple iconutil expects these iconset filenames (1x + 2x where applicable).
ICNS_SLOT_SIZES = (
    (16, 'icon_16x16.png'),
    (32, 'icon_16x16@2x.png'),
    (32, 'icon_32x32.png'),
    (64, 'icon_32x32@2x.png'),
    (128, 'icon_128x128.png'),
    (256, 'icon_128x128@2x.png'),
    (256, 'icon_256x256.png'),
    (512, 'icon_256x256@2x.png'),
    (512, 'icon_512x512.png'),
    (1024, 'icon_512x512@2x.png'),
)
WHITE_THRESHOLD = 248


def _strip_white_background(image: Image.Image) -> Image.Image:
    """Make banner white and near-white pixels transparent."""
    rgba = image.convert('RGBA')
    pixels = rgba.load()
    width, height = rgba.size
    for y in range(height):
        for x in range(width):
            r, g, b, a = pixels[x, y]
            if a == 0:
                continue
            if r >= WHITE_THRESHOLD and g >= WHITE_THRESHOLD and b >= WHITE_THRESHOLD:
                pixels[x, y] = (r, g, b, 0)
    return rgba


def _content_bbox(image: Image.Image):
    alpha = image.split()[-1]
    return alpha.getbbox() or (0, 0, image.width, image.height)


def _full_logo_mark(source: Image.Image) -> Image.Image:
    """Crop only empty margins; keep the entire QuadML wordmark intact."""
    mark = _strip_white_background(source.copy())
    bbox = _content_bbox(mark)
    return mark.crop(bbox)


def _square_icon_frame(logo_mark: Image.Image, size: int) -> Image.Image:
    """Fit the FULL logo into a transparent square (letterbox, no crop)."""
    mark = logo_mark.copy()
    pad = max(1, size // 16)
    mark.thumbnail((max(1, size - 2 * pad), max(1, size - 2 * pad)), Image.Resampling.LANCZOS)
    square = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    square.paste(
        mark,
        ((size - mark.width) // 2, (size - mark.height) // 2),
        mark,
    )
    return square


def build_quadml_icon() -> str:
    if not os.path.isfile(LOGO_PNG):
        raise FileNotFoundError(LOGO_PNG)
    logo = Image.open(LOGO_PNG).convert('RGBA')
    mark = _full_logo_mark(logo)
    # Largest-first + append_images embeds all sizes (Pillow drops extras if
    # the primary frame is tiny, e.g. 16x16).
    sizes_desc = tuple(sorted(ICON_SIZES, reverse=True))
    frames = [_square_icon_frame(mark, size) for size in sizes_desc]
    # BMP DIB: Qt taskbar / Windows shell often fail on PNG-compressed ICO entries.
    frames[0].save(
        OUT_ICO,
        format='ICO',
        append_images=frames[1:],
        bitmap_format='bmp',
    )
    return OUT_ICO


def build_quadml_icns() -> str:
    """Build ``QuadML.icns`` with macOS ``iconutil`` (no-op helper on other OSes)."""
    if sys.platform != 'darwin':
        raise RuntimeError('build_quadml_icns requires macOS (iconutil)')
    if not os.path.isfile(LOGO_PNG):
        raise FileNotFoundError(LOGO_PNG)
    if shutil.which('iconutil') is None:
        raise RuntimeError('iconutil not found on PATH')

    logo = Image.open(LOGO_PNG).convert('RGBA')
    mark = _full_logo_mark(logo)
    tmp = tempfile.mkdtemp(prefix='QuadML_iconset_')
    iconset = os.path.join(tmp, 'QuadML.iconset')
    os.makedirs(iconset, exist_ok=True)
    try:
        for size, name in ICNS_SLOT_SIZES:
            _square_icon_frame(mark, size).save(os.path.join(iconset, name), format='PNG')
        subprocess.run(
            ['iconutil', '-c', 'icns', iconset, '-o', OUT_ICNS],
            check=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return OUT_ICNS


def _count_ico_sizes(path: str) -> list:
    """Read ICO directory entries (Pillow n_frames is unreliable for ICO)."""
    import struct

    data = open(path, 'rb').read()
    count = struct.unpack_from('<H', data, 4)[0]
    sizes = []
    for i in range(count):
        off = 6 + i * 16
        w, h = struct.unpack_from('<BB', data, off)
        sizes.append((256 if w == 0 else w, 256 if h == 0 else h))
    return sizes


if __name__ == '__main__':
    path = build_quadml_icon()
    sizes = _count_ico_sizes(path)
    print(f'Wrote {path} ({os.path.getsize(path)} bytes, frames={len(sizes)}, sizes={sizes})')
    if sys.platform == 'darwin':
        icns = build_quadml_icns()
        print(f'Wrote {icns} ({os.path.getsize(icns)} bytes)')
