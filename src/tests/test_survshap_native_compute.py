# -*- coding: utf-8 -*-
"""SurvSHAP Compute uses native SurvSHAP(t) (Survival only)."""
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


def test_apply_native_payload_sets_matrices_and_bridge():
    from survshap_explainer import apply_survshap_cache_to_interpret

    mats = {
        'aggregated': pd.DataFrame([[0.2, -0.1]], index=[3], columns=['a', 'b']),
        't = 365.0': pd.DataFrame([[0.1, -0.05]], index=[3], columns=['a', 'b']),
    }
    feat = pd.DataFrame([[1.0, 2.0]], index=[3], columns=['a', 'b'])
    interpret = SimpleNamespace()
    apply_survshap_cache_to_interpret(
        interpret,
        {
            'shap_matrices': mats,
            'feature_matrix': feat,
            'baseline_function': np.array([0.9]),
            'unscaled_feature_matrix': None,
            'cache_path': None,
            'fingerprint': 'abc',
        },
        explain_split='test',
        eval_times=[365.0],
    )
    assert interpret.survshap_matrices is mats
    assert interpret.survshap_feature_matrix is feat
    assert interpret.survshap_explain_split == 'test'
    assert interpret.survshap_by_horizon is not None
    assert 365.0 in interpret.survshap_by_horizon


def test_persist_native_session_after_compute(tmp_path):
    from survshap_explainer import (
        persist_survshap_session_cache,
        survshap_cache_fingerprint,
        try_load_survshap_session_cache,
    )

    root = str(tmp_path / 'results')
    os.makedirs(root)
    mats = {
        'aggregated': pd.DataFrame([[0.3, -0.2]], index=[1], columns=['x', 'y']),
        't = 30.0': pd.DataFrame([[0.1, -0.1]], index=[1], columns=['x', 'y']),
    }
    feat = pd.DataFrame([[4.0, 5.0]], index=[1], columns=['x', 'y'])
    fp = survshap_cache_fingerprint(
        pkl_path=None,
        feature_names=['x', 'y'],
        eval_times=[30.0],
        explain_split='test',
        use_all=False,
        n_patients=100,
        n_train_samples=50,
        random_state=42,
        model_name='Cox',
    )
    path = persist_survshap_session_cache(
        root,
        'Phase4Model',
        'test',
        shap_matrices=mats,
        feature_matrix=feat,
        baseline_function=None,
        fingerprint=fp,
        extra_meta={'algorithm': 'survshap_native'},
    )
    hit = try_load_survshap_session_cache(root, 'Phase4Model', 'test', fingerprint=fp)
    assert hit is not None
    assert os.path.isfile(path)
    assert hit['meta'].get('algorithm') == 'survshap_native'


def test_survival_loader_no_longer_exports_kernel_survshap_compute_helpers():
    from shared.app import survival_loader

    exported = set(getattr(survival_loader, '__all__', []))
    assert 'run_survshap_explainer' not in exported
    assert 'resolve_survshap_kernel_budgets' not in exported


def test_explain_all_honours_cancel_check_between_chunks(monkeypatch):
    """Stop Computing must abort between completed SurvSHAP patients."""
    from survshap_explainer import SurvSHAPCancelled, SurvivalSHAPExplainer

    calls = {'n': 0}

    def fake_iter_parallel_results(self, x_chunk):
        shap_rows = {
            'aggregated': np.zeros(len(self.features), dtype=float),
        }
        feat_row = np.zeros(len(self.features), dtype=float)
        for _ in range(len(x_chunk)):
            calls['n'] += 1
            yield (shap_rows, feat_row, np.array([0.9]))

    monkeypatch.setattr(
        SurvivalSHAPExplainer, '_iter_parallel_results', fake_iter_parallel_results,
    )

    explainer = SurvivalSHAPExplainer.__new__(SurvivalSHAPExplainer)
    explainer.features = ['a', 'b']
    explainer.n_jobs = 2
    explainer._active_parallel = None
    explainer.shap_matrices = None
    explainer.feature_matrix = None
    explainer.baseline_function = None

    X = pd.DataFrame({'a': np.arange(6.0), 'b': np.arange(6.0, 12.0)})

    def cancel_after_two():
        return calls['n'] >= 2

    with pytest.raises(SurvSHAPCancelled):
        explainer.explain_all(X, estimate_time=False, cancel_check=cancel_after_two)

    assert calls['n'] == 2
    assert explainer.shap_matrices is None


def test_explain_all_progress_is_monotonic_across_warmup_probe_rest(monkeypatch):
    """estimate_time splits patients into batches; progress must not reset per batch."""
    from survshap_explainer import SurvivalSHAPExplainer

    def fake_iter_parallel_results(self, x_chunk):
        shap_rows = {'aggregated': np.zeros(len(self.features), dtype=float)}
        feat_row = np.zeros(len(self.features), dtype=float)
        for _ in range(len(x_chunk)):
            yield (shap_rows, feat_row, np.array([0.9]))

    monkeypatch.setattr(
        SurvivalSHAPExplainer, '_iter_parallel_results', fake_iter_parallel_results,
    )
    monkeypatch.setattr(
        SurvivalSHAPExplainer,
        '_maybe_shrink_background',
        lambda self, *a, **k: None,
    )

    explainer = SurvivalSHAPExplainer.__new__(SurvivalSHAPExplainer)
    explainer.features = ['a', 'b']
    explainer.n_jobs = 2
    explainer._active_parallel = None
    explainer.shap_matrices = None
    explainer.feature_matrix = None
    explainer.baseline_function = None

    # Large enough to force warmup + probe + rest (warmup=2, probe>=100).
    n = 120
    X = pd.DataFrame({'a': np.arange(float(n)), 'b': np.arange(float(n), float(2 * n))})
    reports = []

    def on_progress(done, total):
        reports.append((int(done), int(total)))

    explainer.explain_all(
        X,
        estimate_time=True,
        min_probe_size=10,
        progress_callback=on_progress,
    )

    assert reports, 'expected progress callbacks'
    assert all(total == n for _done, total in reports)
    dones = [done for done, _total in reports]
    assert dones == sorted(dones), dones
    assert dones[0] > 0
    assert dones[-1] == n


def test_predict_survival_curve_matrix_rejects_ssvm_without_sf():
    from survival_interpretability import predict_survival_curve_matrix

    class _Est:
        model_name = 'Survival Support Vector Machine (SSVM)'
        _sksurv_mode = True

        def get_fitted_estimator(self):
            return SimpleNamespace()  # no predict_survival_function

    with pytest.raises(ValueError, match='S\\(t\\)'):
        predict_survival_curve_matrix(
            _Est(),
            pd.DataFrame({'a': [1.0, 2.0]}),
            [30.0, 90.0],
        )


def test_predict_survival_curve_matrix_sksurv_vectorized_matches_scalar():
    """Vectorized sf(t_arr) must match per-timestamp sf(t) on StepFunction rows."""
    from sksurv.functions import StepFunction
    from survival_interpretability import predict_survival_curve_matrix

    times = np.asarray([1.0, 2.0, 3.0, 5.0], dtype=float)
    sf0 = StepFunction(x=np.asarray([0.0, 2.0, 4.0, 6.0]), y=np.asarray([1.0, 0.8, 0.5, 0.2]))
    sf1 = StepFunction(x=np.asarray([0.0, 1.5, 3.0, 6.0]), y=np.asarray([1.0, 0.9, 0.6, 0.3]))

    class _Fitted:
        def predict_survival_function(self, X):
            return [sf0, sf1]

    class _Est:
        model_name = 'Random Survival Forest (RSF)'
        _sksurv_mode = True

        def get_fitted_estimator(self):
            return _Fitted()

    X = pd.DataFrame({'a': [0.0, 1.0]})
    out = predict_survival_curve_matrix(_Est(), X, times)
    assert out.shape == (2, len(times))
    expected = np.vstack([np.asarray(sf0(times), dtype=float), np.asarray(sf1(times), dtype=float)])
    np.testing.assert_allclose(out, expected, rtol=0.0, atol=1e-12)

    # ndarray batch (KernelExplainer) must not require a DataFrame.
    out_np = predict_survival_curve_matrix(_Est(), np.asarray(X, dtype=float), times)
    np.testing.assert_allclose(out_np, expected, rtol=0.0, atol=1e-12)


def test_interpolate_survival_grid_matches_np_interp():
    from survival_interpretability import interpolate_survival_grid

    grid = np.asarray([0.0, 2.0, 4.0], dtype=float)
    vals = np.column_stack([
        np.asarray([1.0, 0.8, 0.4], dtype=float),
        np.asarray([1.0, 0.5, 0.1], dtype=float),
    ])
    times = np.asarray([1.0, 2.0, 3.5], dtype=float)
    out = interpolate_survival_grid(grid, vals, times)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out[0], np.interp(times, grid, vals[:, 0]))
    np.testing.assert_allclose(out[1], np.interp(times, grid, vals[:, 1]))
