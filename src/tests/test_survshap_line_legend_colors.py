# -*- coding: utf-8 -*-
"""SurvSHAP(t) multi-series line colors must stay aligned with the legend after styling."""
from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib.colors import to_rgb

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_survshap_native_lines_keep_palette_after_style():
    import matplotlib.pyplot as plt

    from shared.interpretability.interpretability_plot_style import apply_interpretability_figure_style

    # Same order as survival_interpretability._SURVSHAP_LINE_PALETTE
    palette = [
        '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
        '#1abc9c', '#e84393', '#636e72',
    ]
    fig, ax = plt.subplots()
    t = np.linspace(0.0, 10.0, 20)
    drawn = []
    for i, name in enumerate(('fac_histol', 'fac_stage', 'fac_num_stage')):
        color = palette[i]
        ax.plot(t, np.sin(t + i) * (i + 1) * 0.05, label=name, color=color, linewidth=2)
        drawn.append((name, to_rgb(color)))
    ax.axhline(0.0, color='#636e72', linewidth=0.8)
    ax.legend()

    try:
        apply_interpretability_figure_style(
            fig, 'survshap_native_lines', 'SurvSHAP',
            style_state={'bar_color_preset': 'SHAP default', 'font_size': 8},
        )
        by_label = {
            str(line.get_label()): to_rgb(line.get_color())
            for line in ax.get_lines()
            if line.get_label() and not str(line.get_label()).startswith('_')
        }
        for name, expected in drawn:
            assert np.allclose(by_label[name], expected, atol=0.02), (
                f'{name}: line color {by_label[name]} != legend palette {expected}'
            )
        legend = ax.get_legend()
        assert legend is not None
        handles = getattr(legend, 'legend_handles', None) or legend.legendHandles
        for text, handle in zip(legend.get_texts(), handles):
            name = text.get_text()
            handle_rgb = to_rgb(handle.get_color())
            assert np.allclose(handle_rgb, by_label[name], atol=0.02), (
                f'{name}: legend {handle_rgb} != line {by_label[name]}'
            )
    finally:
        plt.close(fig)


def test_axis_has_labeled_multi_series():
    import matplotlib.pyplot as plt

    from shared.interpretability.interpretability_plot_style import _axis_has_labeled_multi_series

    fig, ax = plt.subplots()
    try:
        ax.plot([0, 1], [0, 1], label='a')
        assert not _axis_has_labeled_multi_series(ax)
        ax.plot([0, 1], [1, 0], label='b')
        assert _axis_has_labeled_multi_series(ax)
    finally:
        plt.close(fig)
