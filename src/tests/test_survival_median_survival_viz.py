# -*- coding: utf-8 -*-
"""Median Survival is not offered as a KM Models Plots button."""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib.figure import Figure

_CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV = os.path.join(_CODE, 'survival_analysis')
for path in (_CODE, _SURV):
    if path not in sys.path:
        sys.path.insert(0, path)


def _viz():
    from shared.gui.visualization_gui import VisualizationGUI

    class _Parent:
        pass

    gui = VisualizationGUI.__new__(VisualizationGUI)
    gui.parent = _Parent()
    return gui


def test_km_models_plots_hide_median_survival_button():
    from survival_visualization import plot_button_specs_for_model

    cats = {s[4] for s in plot_button_specs_for_model('Kaplan-Meier')}
    assert cats == {'km'}
    assert 'median_survival' not in cats


def test_median_survival_value_rejects_inf_and_nan():
    viz = _viz()
    assert viz._median_survival_value(
        {'Median survival | Test': float('inf')}, 'Test',
    ) == -1.0
    assert viz._median_survival_value(
        {'Median survival | Test': float('nan')}, 'Test',
    ) == -1.0
    assert viz._median_survival_value(
        {'Median survival | Train': 365.0}, 'Train',
    ) == 365.0


def test_median_survival_chart_skips_infinite_test_only():
    from shared.gui.visualization_gui import VisualizationGUI

    viz = _viz()
    row = {
        'Survival Model': 'Kaplan-Meier',
        'Cleaning Method': 'None',
        'Feature Selection': 'N/A (not used)',
        'Imputation Algorithm': 'N/A (not used)',
        'Scaling Method': 'N/A (not used)',
        'Median survival | Train': 365.0,
        'Median survival | Test': float('inf'),
    }
    fig = Figure()
    viz.create_median_survival_chart_for_dialog(
        fig, [{'type': 'csv', 'data': row}], VisualizationGUI._CHART_DATA_TEST_ONLY,
    )
    assert len(fig.axes[0].patches) == 0
