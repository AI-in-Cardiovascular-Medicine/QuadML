# -*- coding: utf-8 -*-
"""SurvSHAP Summary/Waterfall prefer pre-scale display; Dependence is integrated-time."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_survshap_display_frame_prefers_pre_scale_values():
    from survival_interpretability import _survshap_display_frame, _survshap_features_for_summary

    class _Shv:
        values = np.zeros((2, 2))
        data = np.array([[-1.0, 2.0], [0.5, -0.5]])

    class _Obj:
        explain_split = 'test'
        survshap_X_explain = pd.DataFrame({'age': [-1.0, 0.5], 'score': [2.0, -0.5]}, index=[10, 11])
        X_display_test = pd.DataFrame({'age': [55.0, 61.0], 'score': [12.0, 18.0]}, index=[10, 11])
        X_test = survshap_X_explain

        def _X_for_explain_split(self, split=None):
            return self.X_test

    interpret = _Obj()
    X_disp = _survshap_display_frame(interpret)
    assert float(X_disp.loc[10, 'age']) == 55.0
    X_plot = _survshap_features_for_summary(_Shv(), interpret)
    assert float(X_plot.iloc[0]['age']) == 55.0


def test_survshap_groups_include_dependence_sentinel():
    from survival_interpretability import get_interpretability_plot_groups, interpretability_plot_label

    groups = dict(get_interpretability_plot_groups(
        'SurvSHAP', 'survival', eval_times=[30.0, 90.0],
    ))
    global_pids = groups.get('Global Explanation', [])
    assert '__survshap_summary_horizon__' in global_pids
    assert '__survshap_dependence_horizon__' in global_pids
    assert interpretability_plot_label(
        'SurvSHAP', 'survshap_dependence', 'survival',
    ).startswith('Dependence (mean over horizons')


def test_survshap_dependence_density_strip_is_subtle_grey():
    import matplotlib.pyplot as plt
    from survival_interpretability import (
        _SURVSHAP_DEPENDENCE_HIST_ALPHA,
        _SURVSHAP_DEPENDENCE_HIST_Y_FRAC,
        _style_survshap_dependence_like_classic,
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    rng = np.random.default_rng(0)
    x = rng.normal(65.0, 8.0, 120)
    y = rng.normal(0.0, 0.08, 120)
    ax.scatter(x, y, c=rng.normal(6.5, 0.4, 120), cmap='coolwarm', s=12)
    ax.set_ylim(-0.2, 0.3)
    _style_survshap_dependence_like_classic(
        ax, pd.DataFrame({'x8': x}), 'x8', show_density=True,
    )
    hist_patches = [p for p in ax.patches if p.get_zorder() <= 0]
    assert hist_patches, 'expected a bottom density strip'
    assert hist_patches[0].get_facecolor()[3] == pytest.approx(
        _SURVSHAP_DEPENDENCE_HIST_ALPHA, abs=0.02,
    )
    ylim = ax.get_ylim()
    max_hist_top = max(p.get_y() + p.get_height() for p in hist_patches)
    assert max_hist_top - ylim[0] <= (
        _SURVSHAP_DEPENDENCE_HIST_Y_FRAC * (ylim[1] - ylim[0]) + 1e-6
    )
    plt.close(fig)


def test_survshap_integrated_summary_label():
    from survival_interpretability import interpretability_plot_label

    assert interpretability_plot_label(
        'SurvSHAP', 'survshap_summary_integrated', 'survival',
    ) == 'SHAP Summary (mean over horizons)'


def test_survshap_integrated_shap_values_mean_over_horizons():
    from survival_interpretability import _survshap_integrated_shap_values

    class _Shv:
        def __init__(self, values):
            self.values = values

    by_horizon = {
        30.0: _Shv(np.array([[1.0, 2.0], [3.0, 4.0]])),
        90.0: _Shv(np.array([[3.0, 0.0], [1.0, 2.0]])),
    }
    out = _survshap_integrated_shap_values(by_horizon)
    np.testing.assert_allclose(out, np.array([[2.0, 1.0], [2.0, 3.0]]))
