# -*- coding: utf-8 -*-
"""
Cross-platform layout helpers so controls resize instead of using fixed
Windows pixel widths.

Widgets get a low minimum (LABEL_FLOOR, COMBO_FLOOR, ...) and an
Expanding/Preferred policy so they shrink on small windows and share extra
width; natural size comes from QFontMetrics so text stays readable. Build rows
with make_field_group (label | control | optional info button) and
make_flex_row. Prefer one field group per row on Mac, since packed fixed blocks
overlap.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontMetrics
from PyQt5.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

# Compact vertical spacing; Expanding policies grow with the window.
CONTROL_ROW_HEIGHT = 30
CONTROL_GAP = 6
FIELD_GAP = 10
ROW_SPACING = 6
INFO_BTN_SIZE = 22
LABEL_PAD = 8
COMBO_CHROME = 28  # dropdown arrow + inner padding (for sizeHint only)
# Low floors so rows can shrink, but MAIN window minimum keeps UI readable.
SPIN_FLOOR = 52
COMBO_FLOOR = 72
LABEL_FLOOR = 40
RADIO_FLOOR = 72
BUTTON_HEIGHT = 34
BUTTON_FLOOR = 120
PROGRESS_BAR_HEIGHT = 28
PROGRESS_BAR_FLOOR = 160
CHIP_HEIGHT = 28
CHIP_FLOOR = 120


def _font_metrics(source: Optional[Union[QWidget, QFont]] = None) -> QFontMetrics:
    if isinstance(source, QFont):
        return QFontMetrics(source)
    if isinstance(source, QWidget) and source.font() is not None:
        return QFontMetrics(source.font())
    return QFontMetrics(QFont())


def text_width(
    text: str,
    source: Optional[Union[QWidget, QFont]] = None,
    *,
    padding: int = LABEL_PAD,
) -> int:
    """Pixel width of ``text`` for the widget/font, plus padding."""
    metrics = _font_metrics(source)
    advance = getattr(metrics, 'horizontalAdvance', None)
    raw = int(advance(text)) if callable(advance) else int(metrics.width(text))
    return max(0, raw) + max(0, int(padding))


def label_min_width(
    text: str,
    source: Optional[Union[QWidget, QFont]] = None,
    *,
    padding: int = LABEL_PAD,
    floor: int = LABEL_FLOOR,
) -> int:
    return max(int(floor), text_width(text, source, padding=padding))


def combo_content_width(
    combo: QComboBox,
    *,
    padding: int = COMBO_CHROME,
    floor: int = COMBO_FLOOR,
    extra_items: Optional[Iterable[str]] = None,
) -> int:
    """Comfortable width for the widest item (used as sizeHint, not as a hard min)."""
    metrics = _font_metrics(combo)
    advance = getattr(metrics, 'horizontalAdvance', None)
    widest = 0
    items = [combo.itemText(i) for i in range(combo.count())]
    if extra_items:
        items.extend(list(extra_items))
    for item in items:
        if not item:
            continue
        raw = int(advance(item)) if callable(advance) else int(metrics.width(item))
        widest = max(widest, raw)
    return max(int(floor), widest + max(0, int(padding)))


# Old alias of combo_content_width; nothing in src/ uses it now.
combo_min_width = combo_content_width


def configure_flex_label(
    label: QLabel,
    text: Optional[str] = None,
    *,
    floor: int = LABEL_FLOOR,
) -> QLabel:
    """
    Label prefers full text width but can shrink toward ``floor`` when the
    window gets small (Preferred policy + low minimum).
    """
    shown = text if text is not None else (label.text() or '')
    preferred = label_min_width(shown, label, floor=floor)
    label.setMinimumWidth(int(floor))
    # Right-aligned text means any extra width a layout hands this label
    # (it's Preferred, not Fixed) pushes the visible text right, opening a
    # blank gap on the left. Cap it at its own preferred width so row slack
    # always goes to the control/stretch item it belongs to, never the label.
    label.setMaximumWidth(preferred)
    # Encourage a readable default without blocking aggressive shrink.
    label.resize(preferred, CONTROL_ROW_HEIGHT)
    label.setMinimumHeight(CONTROL_ROW_HEIGHT)
    label.setMaximumHeight(CONTROL_ROW_HEIGHT)
    label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
    label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return label


def configure_flex_combo(
    combo: QComboBox,
    *,
    height: int = CONTROL_ROW_HEIGHT,
    floor: int = COMBO_FLOOR,
    extra_items: Optional[Iterable[str]] = None,
) -> QComboBox:
    """
    Compact combo: low minimum for small windows; Expanding shares free width.

    Content width drives the natural sizeHint so defaults stay readable, but
    the widget can shrink well below that when the main window is reduced.
    """
    content_w = combo_content_width(combo, floor=floor, extra_items=extra_items)
    combo.setMinimumWidth(int(floor))
    combo.setMinimumHeight(height)
    combo.setMaximumHeight(height)
    # sizeHint follows content; Expanding lets the layout grow/shrink around it.
    combo.resize(content_w, height)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return combo


def configure_flex_spin(
    spin: QSpinBox,
    *,
    height: int = CONTROL_ROW_HEIGHT,
    min_width: int = SPIN_FLOOR,
) -> QSpinBox:
    spin.setMinimumWidth(int(min_width))
    spin.setMinimumHeight(height)
    spin.setMaximumHeight(height)
    spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return spin


def configure_flex_radio(
    radio: QWidget,
    *,
    height: int = CONTROL_ROW_HEIGHT,
    floor: int = RADIO_FLOOR,
) -> QWidget:
    """Radio / similar control: small floor, expands with the row."""
    radio.setMinimumWidth(int(floor))
    radio.setMinimumHeight(height)
    radio.setMaximumHeight(height)
    radio.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return radio


def configure_flex_button(
    button: QPushButton,
    *,
    min_width: int = BUTTON_FLOOR,
    height: int = BUTTON_HEIGHT,
) -> QPushButton:
    """Action button: readable default, shares row width, never overlaps neighbors."""
    button.setMinimumWidth(int(min_width))
    button.setMinimumHeight(int(height))
    button.setMaximumHeight(int(height))
    button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return button


def configure_flex_progress_bar(
    bar: QProgressBar,
    *,
    min_width: int = PROGRESS_BAR_FLOOR,
    height: int = PROGRESS_BAR_HEIGHT,
) -> QProgressBar:
    """Progress bar grows/shrinks with the window; keeps a usable minimum."""
    bar.setMinimumWidth(int(min_width))
    bar.setMinimumHeight(int(height))
    bar.setMaximumHeight(int(height))
    bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return bar


def configure_flex_chip(
    label: QLabel,
    *,
    min_width: int = CHIP_FLOOR,
    height: int = CHIP_HEIGHT,
    max_height: Optional[int] = None,
) -> QLabel:
    """Status chip (CPU/RAM, elapsed): expands with the row without crowding neighbors."""
    label.setMinimumWidth(int(min_width))
    label.setMinimumHeight(int(height))
    label.setMaximumHeight(int(max_height) if max_height is not None else int(height) + 24)
    label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    return label


def make_field_group(
    label: QLabel,
    control: QWidget,
    info_btn: Optional[QWidget] = None,
    *,
    stretch_control: bool = True,
) -> QWidget:
    """
    One logical field: [label | flexible control | optional info].

    The group itself expands so sibling fields share row width when the
    main window is resized, including when it is made very small.
    """
    wrap = QWidget()
    layout = QHBoxLayout(wrap)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(CONTROL_GAP)
    layout.addWidget(label, 0, Qt.AlignVCenter)
    layout.addWidget(control, 1 if stretch_control else 0, Qt.AlignVCenter)
    if info_btn is not None:
        layout.addWidget(info_btn, 0, Qt.AlignVCenter)
    wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    wrap.setMinimumHeight(CONTROL_ROW_HEIGHT)
    return wrap


def make_flex_row(
    fields: Sequence[QWidget],
    *,
    spacing: int = FIELD_GAP,
    add_stretch: bool = False,
) -> QWidget:
    """
    Horizontal row of field groups. Each Expanding field shares free width.

    Prefer multiple ``make_flex_row`` calls (one row each) over packing too
    many fixed blocks into a single line, which makes them overlap on Mac.
    """
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for field in fields:
        if field is None:
            continue
        stretch = 1 if field.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding else 0
        layout.addWidget(field, stretch, Qt.AlignVCenter)
    if add_stretch:
        layout.addStretch(1)
    row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    row.setMinimumHeight(CONTROL_ROW_HEIGHT)
    return row
