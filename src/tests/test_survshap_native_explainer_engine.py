# -*- coding: utf-8 -*-
"""Unit tests for native SurvSHAP(t) engine (Survival only)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_resolve_survshap_n_jobs_caps_by_cpu_and_memory():
    from survshap_explainer import resolve_survshap_n_jobs

    tiny = resolve_survshap_n_jobs(1000, pickle_bytes=1024)
    assert 1 <= tiny <= (os.cpu_count() or 1)

    huge = resolve_survshap_n_jobs(32, pickle_bytes=500 * 1024 ** 2)
    assert huge >= 1
    assert huge <= tiny or huge <= 32


def test_normalize_orientation_nonsquare_features_vs_times():
    """FS=None style: 9 features x 6 times must transpose, not crash."""
    from survshap_explainer import normalize_survshap_kernel_shap_matrix

    n_features, n_times = 9, 6
    correct = np.arange(n_features * n_times, dtype=float).reshape(n_features, n_times)
    swapped = correct.T  # (6, 9), the layout that would crash
    out = normalize_survshap_kernel_shap_matrix(swapped, n_features, n_times)
    assert out.shape == (n_features, n_times)
    np.testing.assert_array_equal(out, correct)


def test_survshap_explainer_getstate_drops_active_parallel():
    """Parallel handle must not be pickled into loky worker tasks."""
    from survshap_explainer import SurvivalSHAPExplainer

    explainer = SurvivalSHAPExplainer.__new__(SurvivalSHAPExplainer)
    explainer._active_parallel = object()  # non-picklable stand-in
    explainer.features = ['a']
    state = explainer.__getstate__()
    assert state['_active_parallel'] is None

    restored = SurvivalSHAPExplainer.__new__(SurvivalSHAPExplainer)
    restored.__setstate__({**state, 'features': ['a', 'b']})
    assert restored._active_parallel is None
    assert restored.features == ['a', 'b']


def test_format_survshap_duration():
    from survshap_explainer import format_survshap_duration

    assert format_survshap_duration(12) == '< 1 minute'
    assert 'min' in format_survshap_duration(120)
    assert 'h' in format_survshap_duration(4000)


def test_select_survshap_explain_rows_all_and_sample():
    from survshap_explainer import select_survshap_explain_rows

    X = pd.DataFrame({'a': np.arange(50.0), 'b': np.arange(50.0, 100.0)})
    all_rows = select_survshap_explain_rows(X, use_all=True, n_patients=10)
    assert len(all_rows) == 50

    sample = select_survshap_explain_rows(X, use_all=False, n_patients=8, random_state=0)
    assert len(sample) == 8
    assert list(sample.columns) == ['a', 'b']

    sample2 = select_survshap_explain_rows(X, use_all=False, n_patients=8, random_state=0)
    pd.testing.assert_frame_equal(sample, sample2)


def test_select_survshap_time_keys_nearest():
    from survshap_explainer import select_survshap_time_keys

    mats = {
        'aggregated': pd.DataFrame(),
        't = 365.0': pd.DataFrame(),
        't = 730.0': pd.DataFrame(),
        't = 1095.0': pd.DataFrame(),
    }
    keys = select_survshap_time_keys(mats, [360.0, 1100.0])
    assert keys == ['t = 365.0', 't = 1095.0']


def test_survshap_matrices_to_risk_arrays_flips_sf():
    from survshap_explainer import survshap_matrices_to_risk_arrays

    mats = {
        'aggregated': pd.DataFrame([[1.0, -2.0]], columns=['a', 'b']),
    }
    risk = survshap_matrices_to_risk_arrays(mats, function_type='sf')
    assert risk['aggregated'][0, 0] == -1.0
    assert risk['aggregated'][0, 1] == 2.0


def test_survshap_cache_fingerprint_stable_and_sensitive():
    from survshap_explainer import survshap_cache_fingerprint

    kwargs = dict(
        pkl_path=None,
        feature_names=['a', 'b'],
        eval_times=[365.0, 730.0],
        explain_split='test',
        use_all=False,
        n_patients=100,
        n_train_samples=50,
        random_state=42,
        model_name='Cox',
        calculation_method='shap_kernel',
    )
    a = survshap_cache_fingerprint(**kwargs)
    b = survshap_cache_fingerprint(**kwargs)
    assert a == b
    kwargs['n_patients'] = 50
    assert survshap_cache_fingerprint(**kwargs) != a
    kwargs['n_patients'] = 100
    kwargs['calculation_method'] = 'kernel'
    assert survshap_cache_fingerprint(**kwargs) != a


def test_save_load_survshap_cache_roundtrip(tmp_path):
    from survshap_explainer import load_survshap_cache, save_survshap_cache

    mats = {
        'aggregated': pd.DataFrame([[0.1, -0.2]], index=[10], columns=['age', 'score']),
        't = 365.0': pd.DataFrame([[0.05, -0.1]], index=[10], columns=['age', 'score']),
    }
    feat = pd.DataFrame([[1.0, 2.0]], index=[10], columns=['age', 'score'])
    out = tmp_path / 'survshap_test.pkl'
    save_survshap_cache(
        str(out),
        shap_matrices=mats,
        feature_matrix=feat,
        baseline_function=np.array([0.8, 0.7]),
        meta={'fingerprint': 'abc', 'n_explained': 1},
    )
    assert out.is_file()
    assert (tmp_path / 'survshap_test.meta.json').is_file()
    loaded = load_survshap_cache(str(out))
    assert list(loaded['shap_matrices']['aggregated'].columns) == ['age', 'score']
    assert float(loaded['shap_matrices']['aggregated'].iloc[0, 0]) == pytest.approx(0.1)
    assert loaded['feature_matrix'].index.tolist() == [10]
    with open(tmp_path / 'survshap_test.meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    assert meta['n_explained'] == 1


def test_resolve_survshap_n_train_samples_caps_rsf_est_only():
    """Reference-style: RSF/EST background <=50; Cox keeps requested size."""
    from survshap_explainer import (
        _REDUCED_BACKGROUND_SIZE,
        resolve_survshap_n_train_samples,
    )

    assert _REDUCED_BACKGROUND_SIZE == 50
    assert resolve_survshap_n_train_samples('Random Survival Forest (RSF)', 100) == 50
    assert resolve_survshap_n_train_samples('Extra Survival Trees', 100) == 50
    assert resolve_survshap_n_train_samples('Random Survival Forest (RSF)', 40) == 40
    assert resolve_survshap_n_train_samples('Cox Proportional Hazards', 100) == 100
    assert resolve_survshap_n_train_samples('Weibull AFT', 100) == 100


def test_survshap_coalition_budget_scales_with_features():
    from survshap_explainer import survshap_cache_fingerprint, survshap_coalition_budget

    assert [survshap_coalition_budget(p) for p in (1, 5, 6, 20, 30, 40)] == [10, 50, 60, 200, 300, 300]
    a = survshap_cache_fingerprint(feature_names=['a'] * 5, eval_times=[365.0, 730.0])
    b = survshap_cache_fingerprint(feature_names=['a'] * 20, eval_times=[365.0, 730.0])
    c = survshap_cache_fingerprint(
        feature_names=['a'] * 5, eval_times=[365.0, 730.0], shap_kernel_nsamples=2048,
    )
    assert len({a, b, c}) == 3


def test_survshap_method_description_states_what_was_used():
    from survshap_explainer import survshap_method_description

    assert survshap_method_description(5, 100, 80) == (
        'SurvSHAP(t): KernelSHAP using all 30 coalitions, with a background of '
        '100 training patients; 80 patients explained.'
    )
    assert 'using 200 of 1,048,574 coalitions (sampled)' in survshap_method_description(20, 50, 100)
    assert 'using 300 of 1.1e+12 coalitions (sampled)' in survshap_method_description(40, 50, 100)
    assert 'exact' not in survshap_method_description(5, 100, 80).lower()



def test_survshap_cache_fingerprint_depends_on_explained_patients():
    from survshap_explainer import survshap_cache_fingerprint

    # A different or edited cohort with the same columns must not reuse results.
    X = pd.DataFrame({'age': [60.0, 70.0, 55.0], 'crp': [3.0, 8.0, 1.0]}, index=[4, 7, 9])
    kwargs = dict(feature_names=['age', 'crp'], eval_times=[365.0])
    a = survshap_cache_fingerprint(X_explain=X, **kwargs)
    assert survshap_cache_fingerprint(X_explain=X.copy(), **kwargs) == a
    edited = X.copy()
    edited.loc[7, 'crp'] = 9.0
    assert survshap_cache_fingerprint(X_explain=edited, **kwargs) != a
    other_rows = X.copy()
    other_rows.index = [1, 2, 3]
    assert survshap_cache_fingerprint(X_explain=other_rows, **kwargs) != a
    assert survshap_cache_fingerprint(X_explain=X.iloc[:2], **kwargs) != a
