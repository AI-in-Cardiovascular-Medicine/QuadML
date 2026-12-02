# -*- coding: utf-8 -*-
"""C-indices Summary groups Train/Test/External under each metric."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_discrimination_chart_groups_by_metric_not_split():
    from shared.gui.visualization_gui import VisualizationGUI

    gui = VisualizationGUI.__new__(VisualizationGUI)
    gui._normalize_chart_data_type = MagicMock(return_value='train_test_external')
    gui._viz_chart_includes_train = MagicMock(return_value=True)
    gui._viz_chart_includes_test = MagicMock(return_value=True)
    gui._viz_chart_includes_external = MagicMock(return_value=True)
    gui._REGRESSION_BAR_TRAIN_COLOR = '#36A2EB'
    gui._REGRESSION_BAR_TEST_COLOR = '#FF6384'
    gui._REGRESSION_BAR_EXTERNAL_COLOR = '#16a085'
    gui._CLASSIFICATION_CHART_DEFAULT_FONT_SIZE = 8
    gui._CLASSIFICATION_CHART_DEFAULT_LEGEND_POSITION = 'Top Right'
    gui._classification_legend_loc = MagicMock(return_value='upper right')

    def _safe_get_numeric(data, col, default=-1.0):
        return float(data.get(col, default))

    gui._safe_get_numeric = _safe_get_numeric

    row = {
        'Harrell C-index | Train': 0.70,
        'Harrell C-index | Test': 0.68,
        'Harrell C-index | External': 0.66,
        'Uno C-index | Train': 0.69,
        'Uno C-index | Test': 0.67,
        'Uno C-index | External': 0.65,
    }
    fig = plt.figure()
    try:
        gui.create_survival_discrimination_chart_for_dialog(
            fig, [{'type': 'csv', 'data': row}], data_type='train_test_external',
            show_ci=False, show_values=False,
        )
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['Harrell C-index', 'Uno C-index']
        # One bar per split x metric
        assert len(ax.patches) == 6
    finally:
        plt.close(fig)


def test_draw_live_discrimination_shows_values_and_train_ci_whiskers():
    from survival_visualization import draw_live_discrimination_metrics_bar
    from matplotlib.container import ErrorbarContainer

    row = {
        'Harrell C-index | Train': 0.75,
        'Harrell C-index | Test': 0.70,
        'Harrell C-index 95% CI | Train': '[0.70, 0.80]',
        'Harrell C-index 95% CI | Test': '[0.65, 0.75]',
        'Uno C-index | Train': 0.74,
        'Uno C-index | Test': 0.69,
        'Uno C-index 95% CI | Train': '[0.69, 0.79]',
        'Uno C-index 95% CI | Test': '[0.64, 0.74]',
    }
    fig = plt.figure()
    try:
        ok = draw_live_discrimination_metrics_bar(
            fig, row, subset_key='train_test', show_values=True, show_ci=True,
        )
        assert ok
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert '0.750' in texts and '0.700' in texts
        n_err = sum(1 for c in ax.containers if isinstance(c, ErrorbarContainer))
        # Train + Test for each of 2 metrics gives 4 whisker sets
        assert n_err >= 4
    finally:
        plt.close(fig)
