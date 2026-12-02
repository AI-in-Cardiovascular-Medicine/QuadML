# -*- coding: utf-8 -*-
"""Calibration and td-AUC plots keep negative slopes and poor AUCs on the axes."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_plots import SurvivalPlots  # noqa: E402


def _horizon_ylim(metric, ys, bounds):
    fig, ax = plt.subplots()
    SurvivalPlots._calibration_horizon_ylim(ax, metric, 1.0, [ys], [bounds])
    ylim = ax.get_ylim()
    plt.close(fig)
    return ylim


def test_negative_calibration_slope_and_ci_are_on_axis():
    lo, hi = _horizon_ylim('Calibration Slope', [-0.4, 0.8], [(-0.9, 0.1), (0.5, 1.1)])
    assert lo < -0.9 and hi > 1.1


def test_positive_slope_keeps_zero_floor_and_ici_stays_nonnegative():
    assert _horizon_ylim('Calibration Slope', [0.95, 1.02], [None, None])[0] == 0.0
    assert _horizon_ylim('Integrated Calibration Index', [0.02, 0.04], [None, None])[0] == 0.0


def _bar_ylim(test_value):
    df = pd.DataFrame([{
        'Survival Model': 'CoxPH', 'Feature Selection': 'None', 'Scaling Method': 'None',
        'Imputation Algorithm': 'None',
        'Calibration Slope | Train': 0.9, 'Calibration Slope | Test': test_value,
    }])
    fig = plt.figure()
    assert SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig, df, 'CoxPH', metric_name='Calibration Slope', y_axis_from_zero=True,
    )
    ylim = fig.axes[0].get_ylim()
    plt.close(fig)
    return ylim


def test_calibration_bar_floor_only_when_all_nonnegative():
    assert _bar_ylim(1.1)[0] == 0.0
    assert _bar_ylim(-0.5)[0] < -0.5


def test_td_auc_ylim_shows_inverted_auc():
    lo, hi = SurvivalPlots._td_auc_ylim_from_series([[0.25, 0.30]], [[None, None]])
    assert lo <= 0.22 and hi == 1.05
    assert SurvivalPlots._td_auc_ylim_from_series([[0.6, 0.7]], [[(0.5, 0.8), None]]) == (0.45, 1.05)
    assert SurvivalPlots._td_auc_ylim_from_series([[0.02]], [[(-0.01, 0.1)]])[0] == 0.0
