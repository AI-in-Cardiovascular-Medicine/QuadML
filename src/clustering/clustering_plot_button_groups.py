# -*- coding: utf-8 -*-
"""
Grouped clustering plot buttons for VisualizationGUI.

``populate_clustering_plot_button_groups`` buckets specs from
``group_clustering_plot_button_specs`` into QGroupBox sections (one row of
buttons per group). Callers supply button styling callbacks so this module
stays free of VisualizationGUI theme helpers.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QGroupBox, QHBoxLayout, QPushButton, QSizePolicy, QWidget

from clustering_pipeline_visualization import group_clustering_plot_button_specs

PlotSpec4 = Tuple[str, str, str, str]
PlotSpec5 = Tuple[str, str, str, str, str]
StyleFn = Callable[[int], str]

CLUSTERING_GROUP_PLOT_BTN_MIN_WIDTH = 112
CLUSTERING_GROUP_PLOT_BTN_MAX_WIDTH = 212
CLUSTERING_GROUP_PLOT_BTN_HEIGHT = 42
CLUSTERING_GROUP_PLOT_BTN_WRAP_HEIGHT = 58


def _clustering_button_layout(
    text: str,
    btn: QPushButton,
) -> Tuple[str, int, int]:
    """Return display label, width, and height for one clustering plot button."""
    from shared.gui.gui_layout import text_width

    raw = (text or '').strip() or 'Plot'
    if '\n' in raw:
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        display = '\n'.join(lines[:2]) if lines else 'Plot'
        line_widths = [text_width(line, btn, padding=20) for line in display.splitlines()]
        width = max(
            CLUSTERING_GROUP_PLOT_BTN_MIN_WIDTH,
            min(CLUSTERING_GROUP_PLOT_BTN_MAX_WIDTH, max(line_widths)),
        )
        height = (
            CLUSTERING_GROUP_PLOT_BTN_HEIGHT
            if display.count('\n') == 0
            else CLUSTERING_GROUP_PLOT_BTN_WRAP_HEIGHT
        )
        return display, width, height

    single_line = raw.replace('\n', ' ')
    needed = text_width(single_line, btn, padding=20)
    if needed <= CLUSTERING_GROUP_PLOT_BTN_MAX_WIDTH:
        width = max(CLUSTERING_GROUP_PLOT_BTN_MIN_WIDTH, needed)
        return single_line, width, CLUSTERING_GROUP_PLOT_BTN_HEIGHT

    words = single_line.split()
    if len(words) >= 2:
        mid = (len(words) + 1) // 2
        line1 = ' '.join(words[:mid])
        line2 = ' '.join(words[mid:])
        display = f'{line1}\n{line2}'
        line_widths = [
            text_width(line, btn, padding=20)
            for line in (line1, line2)
        ]
        width = max(
            CLUSTERING_GROUP_PLOT_BTN_MIN_WIDTH,
            min(CLUSTERING_GROUP_PLOT_BTN_MAX_WIDTH, max(line_widths)),
        )
        return display, width, CLUSTERING_GROUP_PLOT_BTN_WRAP_HEIGHT

    width = max(CLUSTERING_GROUP_PLOT_BTN_MIN_WIDTH, CLUSTERING_GROUP_PLOT_BTN_MAX_WIDTH)
    return single_line, width, CLUSTERING_GROUP_PLOT_BTN_HEIGHT


def configure_clustering_group_plot_button(
    btn: QPushButton,
    text: str,
    *,
    style_sheet: str = '',
) -> None:
    """Size a clustering plot button so its label is readable on one or two lines."""
    if style_sheet:
        btn.setStyleSheet(style_sheet)
    display, width, height = _clustering_button_layout(text, btn)
    btn.setText(display)
    btn.setFixedSize(width, height)


def clear_clustering_plot_button_host(
    host_layout,
    button_list: List,
    section_list: List,
    discard_widget: Callable[[QWidget], None],
) -> None:
    """Remove grouped plot sections and tracked buttons from a host layout."""
    for btn in list(button_list):
        discard_widget(btn)
    button_list.clear()
    for section in list(section_list):
        discard_widget(section)
    section_list.clear()
    if host_layout is not None:
        while host_layout.count():
            item = host_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                discard_widget(widget)


def _make_clustering_plot_section(
    section_title: str,
    section_specs: Sequence[PlotSpec5],
    *,
    on_click,
    button_list: List,
    btn_index_start: int,
    button_style_fn: StyleFn,
    group_style: str,
    initially_disabled: bool = False,
) -> Tuple[QGroupBox, int]:
    section = QGroupBox(section_title)
    section.setObjectName('ClusteringPlotSection')
    section.setStyleSheet(group_style)
    section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
    row_layout = QHBoxLayout(section)
    row_layout.setContentsMargins(8, 10, 8, 8)
    row_layout.setSpacing(5)
    row_layout.addStretch(1)
    btn_index = btn_index_start
    for text, category, _color, tooltip, _cat_key in section_specs:
        btn = QPushButton()
        style_sheet = button_style_fn(btn_index)
        configure_clustering_group_plot_button(btn, text, style_sheet=style_sheet)
        btn.setToolTip(tooltip)
        if initially_disabled:
            btn.setEnabled(False)
        btn.setProperty('clustering_category', category)
        btn.clicked.connect(lambda _checked, cat=category: on_click(cat))
        row_layout.addWidget(btn, 0, Qt.AlignVCenter)
        button_list.append(btn)
        btn_index += 1
    row_layout.addStretch(1)
    return section, btn_index


def populate_clustering_plot_button_groups(
    host_layout,
    specs: Sequence[PlotSpec4],
    *,
    button_list: List,
    section_list: List,
    on_click,
    discard_widget: Callable[[QWidget], None],
    button_style_fn: StyleFn,
    group_style: str,
    initially_disabled: bool = False,
) -> None:
    """Fill a vertical host layout with grouped clustering plot buttons."""
    clear_clustering_plot_button_host(
        host_layout, button_list, section_list, discard_widget,
    )
    if host_layout is None or not specs:
        return
    grouped = group_clustering_plot_button_specs(specs)
    if not grouped:
        return
    btn_index = 0
    for title, section_specs in grouped:
        section, btn_index = _make_clustering_plot_section(
            title,
            section_specs,
            on_click=on_click,
            button_list=button_list,
            btn_index_start=btn_index,
            button_style_fn=button_style_fn,
            group_style=group_style,
            initially_disabled=initially_disabled,
        )
        host_layout.addWidget(section)
        section_list.append(section)
