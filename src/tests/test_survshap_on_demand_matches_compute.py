# -*- coding: utf-8 -*-
"""On-demand local SurvSHAP(t) uses Compute's background, time grid and budget."""
from __future__ import annotations

import os
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _interpret():
    from survival_estimator import build_survival_estimator
    from survival_interpretability import SurvivalExplainableModel

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=['a', 'b', 'c'])
    duration = rng.exponential(100, 80) * np.exp(-0.5 * X['a'].to_numpy()) + 1
    event = rng.randint(0, 2, 80)
    est = build_survival_estimator('Cox Proportional Hazards')
    est.fit(X, pd.DataFrame({'duration': duration, 'event': event}))
    X_test = pd.DataFrame(rng.normal(size=(12, 3)), columns=['a', 'b', 'c'], index=range(100, 112))
    return SimpleNamespace(
        model=SurvivalExplainableModel(est), X_train=X, duration_train=duration, event_train=event,
        survival_model_name='Cox Proportional Hazards', eval_times=[30.0, 60.0, 120.0],
    ), X_test


def test_on_demand_curve_equals_compute_curve():
    from shared.app.random_seed import SEED
    from survival_interpretability import _survshap_on_demand_result, densify_survshap_eval_times
    from survshap_explainer import build_survival_shap_explainer

    interpret, X_test = _interpret()
    times = densify_survshap_eval_times(
        interpret.eval_times, duration_train=interpret.duration_train, event_train=interpret.event_train,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        native = build_survival_shap_explainer(
            interpret.model, interpret.X_train, interpret.duration_train, interpret.event_train, times,
            n_train_samples=30, n_jobs=1, random_state=SEED,
        )
        native.explain_all(X_test.iloc[:3])
        interpret.survshap_matrices = native.shap_matrices
        interpret.survshap_n_train_samples_used = native.n_train_samples_used

        result = _survshap_on_demand_result(interpret, X_test, 1)
    assert result['from_cache'] is False
    keys = sorted(
        [k for k in native.shap_matrices if k.startswith('t = ')], key=lambda k: float(k[4:]),
    )
    cached = -np.asarray([native.shap_matrices[k].iloc[1].values for k in keys]).T
    np.testing.assert_allclose(result['timestamps'], [float(k[4:]) for k in keys])
    np.testing.assert_allclose(result['shap_values'], cached, atol=1e-10)


def test_without_compute_uses_densified_horizons():
    from survival_interpretability import _survshap_on_demand_result, densify_survshap_eval_times

    interpret, X_test = _interpret()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = _survshap_on_demand_result(interpret, X_test, 0)
    expected = densify_survshap_eval_times(
        interpret.eval_times, duration_train=interpret.duration_train, event_train=interpret.event_train,
    )
    np.testing.assert_allclose(result['timestamps'], np.sort(expected))
    assert result['shap_values'].shape == (3, len(expected))
    assert interpret._survshap_on_demand_explainer[1].n_train_samples_used == 80
