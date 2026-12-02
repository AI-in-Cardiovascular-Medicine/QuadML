# -*- coding: utf-8 -*-
"""A single-panel heatmap with many rows and few columns (e.g. Model \\
Feature Selection rows, a handful of metric columns) fills the available
width instead of a narrow, aspect-locked square block.
"""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('PyQt5')

import matplotlib.pyplot as plt  # noqa: E402

from shared.plots.plotting import Plotting  # noqa: E402


def _tall_narrow_pivot() -> pd.DataFrame:
    # Many rows, few columns.
    rng = np.random.default_rng(0)
    rows = [f'Model{i} \\ StdSc' for i in range(15)]
    cols = ['SKB', 'RFE', 'PCA', 'None']
    return pd.DataFrame(rng.random((15, 4)), index=rows, columns=cols)


def test_render_metric_heatmap_on_axes_returns_colorbar():
    fig, ax = plt.subplots(figsize=(14, 9))
    result = Plotting.render_metric_heatmap_on_axes(
        ax, _tall_narrow_pivot(), 'NPV External', use_gui_theme=False,
    )
    assert result is not None
    assert result is not False
    plt.close(fig)


def test_square_false_fills_available_width():
    fig, ax = plt.subplots(figsize=(14, 9))
    Plotting.render_metric_heatmap_on_axes(
        ax, _tall_narrow_pivot(), 'NPV External', use_gui_theme=False, square=False,
    )
    fig.tight_layout(pad=1.6, rect=(0, 0, 1, 0.96))
    fig.canvas.draw()

    ax_pos = ax.get_position()
    # Cells stretch to fill the width instead of staying square-locked.
    assert (ax_pos.x1 - ax_pos.x0) > 0.5
    plt.close(fig)


def test_square_true_still_locks_aspect():
    fig, ax = plt.subplots(figsize=(14, 9))
    Plotting.render_metric_heatmap_on_axes(
        ax, _tall_narrow_pivot(), 'NPV External', use_gui_theme=False, square=True,
    )
    fig.tight_layout(pad=1.6, rect=(0, 0, 1, 0.96))
    fig.canvas.draw()

    ax_pos = ax.get_position()
    # 15 rows vs 4 columns, height-bound: square-locked axes stay narrow.
    assert (ax_pos.x1 - ax_pos.x0) < 0.5
    plt.close(fig)
