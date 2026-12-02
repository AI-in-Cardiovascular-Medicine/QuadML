# -*- coding: utf-8 -*-
"""SurvSHAP plot layer prefers native matrices (reference-aligned)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _sample_interpret():
    mats = {
        'aggregated': pd.DataFrame(
            [[0.10, -0.05], [0.20, -0.10], [0.05, 0.02]],
            index=[10, 11, 12],
            columns=['age', 'score'],
        ),
        't = 30.0': pd.DataFrame(
            [[0.08, -0.04], [0.15, -0.08], [0.03, 0.01]],
            index=[10, 11, 12],
            columns=['age', 'score'],
        ),
        't = 365.0': pd.DataFrame(
            [[0.12, -0.06], [0.22, -0.11], [0.06, 0.03]],
            index=[10, 11, 12],
            columns=['age', 'score'],
        ),
        't = 1095.0': pd.DataFrame(
            [[0.09, -0.03], [0.18, -0.09], [0.04, 0.02]],
            index=[10, 11, 12],
            columns=['age', 'score'],
        ),
    }
    feat = pd.DataFrame(
        [[55.0, 1.2], [61.0, 0.8], [48.0, 1.5]],
        index=[10, 11, 12],
        columns=['age', 'score'],
    )
    X_full = pd.DataFrame(
        np.arange(20).reshape(10, 2).astype(float),
        columns=['age', 'score'],
    )
    return SimpleNamespace(
        survshap_matrices=mats,
        survshap_feature_matrix=feat,
        survshap_X_explain=feat,
        survshap_X_display=feat,
        survshap_by_horizon=None,
        survshap_compute_options={
            'use_all': False,
            'n_patients': 3,
            'n_train_samples': 50,
            'n_jobs': 4,
        },
        survshap_n_train_samples_used=50,
        X_test=X_full,
        explain_split='test',
    )


def test_cohort_caption_includes_sample_and_background():
    from survival_interpretability import _survshap_cohort_caption

    interpret = _sample_interpret()
    caption = _survshap_cohort_caption(interpret)
    assert '3 patients' in caption
    assert 'sample of 10' in caption
    assert 'background n=50' in caption


def test_aggregated_risk_uses_time_weighted_trapezoid_not_integral():
    """Beeswarm-scale Summary/Dependence: trapezoidal ∫φ(t)dt / (t_max - t_min), not ∫φ(t)dt."""
    from survival_interpretability import _survshap_aggregated_risk_values

    interpret = _sample_interpret()
    vals = _survshap_aggregated_risk_values(interpret)
    assert vals.shape == (3, 2)
    # Time-weighted (t=30, 365, 1095) trapezoid of S(t) rows, then risk-flip (-integral/span).
    # age row0: trapz([0.08, 0.12, 0.09], x=[30, 365, 1095]) / (1095-30) = 110.15/1065
    np.testing.assert_allclose(vals[0], [-0.10342723, 0.04657277], rtol=1e-6)
    # Must not equal a naive unweighted mean (ignores the uneven horizon spacing).
    assert not np.allclose(vals[0], [-0.0966666667, 0.0433333333])
    # Must not equal the integral ``aggregated`` matrix (negated, raw units x days).
    assert not np.allclose(vals[0], [-0.10, 0.05])


def test_resolve_horizon_uses_select_time_keys():
    from survival_interpretability import _survshap_resolve_horizon_explanation

    interpret = _sample_interpret()
    shv, matched, key = _survshap_resolve_horizon_explanation(interpret, 360.0)
    assert key == 't = 365.0'
    assert matched == pytest.approx(365.0)
    assert shv is not None
    assert np.asarray(shv.values).shape == (3, 2)
    # Risk-oriented: negate of matrix
    np.testing.assert_allclose(shv.values[0], [-0.12, 0.06])


def test_make_explanation_negates_sf_like_reference():
    from survival_interpretability import _survshap_make_explanation

    interpret = _sample_interpret()
    exp = _survshap_make_explanation(interpret, 'aggregated')
    assert list(exp.feature_names) == ['age', 'score']
    assert exp.values.shape == (3, 2)
    np.testing.assert_allclose(exp.data[0], [55.0, 1.2])


def test_cached_patient_native_result_from_matrices():
    from survival_interpretability import _survshap_cached_patient_native_result

    interpret = _sample_interpret()
    result = _survshap_cached_patient_native_result(interpret, 1)
    assert result is not None
    assert result['from_cache'] is True
    assert len(result['timestamps']) == 3
    assert result['shap_values'].shape == (2, 3)
    # First feature at t=30 for patient 1: -0.15
    np.testing.assert_allclose(result['shap_values'][0, 0], -0.15)


def test_heatmap_times_use_all_matrix_keys_not_bridge_only():
    from survival_interpretability import _survshap_sorted_time_keys

    interpret = _sample_interpret()
    keys = _survshap_sorted_time_keys(interpret.survshap_matrices)
    assert keys == ['t = 30.0', 't = 365.0', 't = 1095.0']


def test_fallback_integrated_mean_when_no_matrices():
    from survival_interpretability import _survshap_aggregated_risk_values

    class _Shv:
        def __init__(self, values):
            self.values = values

    by_horizon = {
        30.0: _Shv(np.array([[1.0, 2.0], [3.0, 4.0]])),
        365.0: _Shv(np.array([[3.0, 0.0], [1.0, 2.0]])),
    }
    interpret = SimpleNamespace(survshap_matrices=None)
    vals = _survshap_aggregated_risk_values(interpret, by_horizon)
    np.testing.assert_allclose(vals, [[2.0, 1.0], [2.0, 3.0]])
