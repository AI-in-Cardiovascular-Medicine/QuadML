# -*- coding: utf-8 -*-
"""On-screen Survival plots stay readable in GUI dark mode."""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
import numpy as np

_CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV = os.path.join(_CODE, 'survival_analysis')
for path in (_CODE, _SURV):
    if path not in sys.path:
        sys.path.insert(0, path)


def _set_dark(enabled: bool):
    from shared.gui import gui_theme
    prev = gui_theme.is_dark_mode()
    gui_theme.set_dark_mode(enabled)
    return gui_theme, prev


def test_theme_helpers_switch_with_dark_mode():
    from survival_plots import (
        _annotation_color,
        _bar_edge_color,
        _muted_text_color,
        _ref_line_color,
    )

    gui_theme, prev = _set_dark(False)
    try:
        assert _ref_line_color() == '#636e72'
        assert _annotation_color().lower() == gui_theme.MATPLOTLIB_LIGHT['annotation'].lower()
        light_edge = _bar_edge_color()
        gui_theme.set_dark_mode(True)
        dark = gui_theme.matplotlib_theme_tokens(dark=True)
        assert _ref_line_color().lower() == dark['tick'].lower()
        assert _annotation_color().lower() == dark['annotation'].lower()
        assert _muted_text_color().lower() == dark['text'].lower()
        assert _bar_edge_color().lower() == dark['bar_edge'].lower()
        assert _bar_edge_color().lower() != light_edge.lower() or light_edge.lower() == dark['bar_edge'].lower()
    finally:
        gui_theme.set_dark_mode(prev)


def test_compare_pipeline_palette_has_no_navy():
    from survival_visualization import _COMPARE_PIPELINE_PALETTE

    assert '#2c3e50' not in {c.lower() for c in _COMPARE_PIPELINE_PALETTE}


def test_c_index_bar_dark_mode_reference_and_axes():
    from survival_plots import SurvivalPlots

    gui_theme, prev = _set_dark(True)
    fig = Figure()
    try:
        ax = fig.add_subplot(111)
        ok = SurvivalPlots().draw_c_index_bar_on_axes(
            ax, ['P1', 'P2'], [0.7, 0.8], train_values=[0.75, 0.82],
            title='Harrell C-index',
        )
        assert ok
        t = gui_theme.matplotlib_theme_tokens(dark=True)
        assert to_hex(fig.get_facecolor()).lower() == t['figure'].lower()
        assert to_hex(ax.get_facecolor()).lower() == t['axes'].lower()
        dashed = [line for line in ax.lines if str(line.get_linestyle()) in ('--', 'dashed')]
        assert dashed
        ref_hex = to_hex(dashed[0].get_color()).lower()
        assert ref_hex != '#2c3e50'
        assert ref_hex == t['tick'].lower()
        legend = ax.get_legend()
        if legend is not None and legend.get_texts():
            assert to_hex(legend.get_texts()[0].get_color()).lower() == t['text'].lower()
    finally:
        gui_theme.set_dark_mode(prev)


def test_km_dark_mode_axes_and_labels():
    from survival_plots import SurvivalPlots

    gui_theme, prev = _set_dark(True)
    fig = Figure()
    try:
        rng = np.random.default_rng(0)
        duration = rng.uniform(10, 400, size=40)
        event = rng.integers(0, 2, size=40)
        ok = SurvivalPlots().draw_kaplan_meier_on_figure(
            fig, duration, event, subset='test',
        )
        if not ok:
            return
        t = gui_theme.matplotlib_theme_tokens(dark=True)
        ax = fig.axes[0]
        assert to_hex(fig.get_facecolor()).lower() == t['figure'].lower()
        assert to_hex(ax.get_facecolor()).lower() == t['axes'].lower()
        assert to_hex(ax.xaxis.label.get_color()).lower() == t['label'].lower()
        assert to_hex(ax.title.get_color()).lower() == t['title'].lower()
    finally:
        gui_theme.set_dark_mode(prev)


def test_figure_theme_recolors_dark_footnote_on_dark_axes():
    from shared.gui.gui_theme import apply_matplotlib_figure_theme, matplotlib_theme_tokens

    gui_theme, prev = _set_dark(True)
    fig = Figure()
    try:
        ax = fig.add_subplot(111)
        ax.set_facecolor('#172026')
        txt = ax.text(0.5, 0.5, 'footnote', color='#2d3436', transform=ax.transAxes)
        apply_matplotlib_figure_theme(fig, dark=True)
        t = matplotlib_theme_tokens(dark=True)
        assert to_hex(txt.get_color()).lower() == t['text'].lower()
        assert to_hex(fig.get_facecolor()).lower() == t['figure'].lower()
    finally:
        gui_theme.set_dark_mode(prev)


def test_aft_qq_dark_mode_reference_line_visible():
    from survival_plots import SurvivalPlots

    gui_theme, prev = _set_dark(True)
    fig = Figure()
    try:
        fitted = np.linspace(100, 500, 20)
        empirical = fitted + np.linspace(-20, 20, 20)
        ok = SurvivalPlots().draw_aft_qq_arrays_on_figure(fig, fitted, empirical)
        assert ok
        t = gui_theme.matplotlib_theme_tokens(dark=True)
        ax = fig.axes[0]
        dashed = [line for line in ax.lines if str(line.get_linestyle()) in ('--', 'dashed')]
        assert dashed
        assert to_hex(dashed[0].get_color()).lower() == t['tick'].lower()
        assert to_hex(ax.get_facecolor()).lower() == t['axes'].lower()
    finally:
        gui_theme.set_dark_mode(prev)


def test_theme_keeps_bright_external_dashdot_series_color():
    """External horizon curves use '-.' + markers; do not force them to tick black."""
    from shared.gui.gui_theme import apply_matplotlib_figure_theme
    from survival_plots import SurvivalPlots

    gui_theme, prev = _set_dark(False)
    fig = Figure()
    try:
        yellow = '#f1c40f'
        row = {
            'AUC 1y | Train': 0.80, 'AUC 2y | Train': 0.78,
            'AUC 1y | Test': 0.75, 'AUC 2y | Test': 0.72,
            'AUC 1y | External': 0.70, 'AUC 2y | External': 0.68,
        }
        ok = SurvivalPlots().draw_td_auc_horizon_compare_on_figure(
            fig,
            [('', row)],
            splits=('Train', 'Test', 'External'),
            colors_by_split={
                'Train': ['#3498db'],
                'Test': ['#e84393'],
                'External': [yellow],
            },
        )
        assert ok
        apply_matplotlib_figure_theme(fig, dark=False)
        ax = fig.axes[0]
        external = [
            ln for ln in ax.lines
            if str(ln.get_linestyle()) in ('-.', 'dashdot') and ln.get_marker() not in (None, 'None', '')
        ]
        assert external
        assert to_hex(external[0].get_color()).lower() == yellow.lower()
    finally:
        gui_theme.set_dark_mode(prev)
