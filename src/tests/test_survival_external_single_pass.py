# -*- coding: utf-8 -*-
"""External cohort metrics + plot bundle share one prediction pass."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_evaluate_external_cohort_predicts_once(monkeypatch):
    import survival_metrics as sm

    calls = {'n': 0}

    def _fake_predict(search_or_pipeline, X, eval_times=None, *, compute_survival_curves=True):
        calls['n'] += 1
        n = len(X)
        times = np.asarray(eval_times if eval_times is not None else [100.0, 200.0], dtype=float)
        risk = np.linspace(0.2, 0.8, n)
        surv = np.ones((n, len(times)), dtype=float) * 0.5 if compute_survival_curves else None
        return risk, surv

    monkeypatch.setattr(sm, 'predict_risk_and_survival_curves', _fake_predict)
    monkeypatch.setattr(
        sm,
        'evaluate_survival_predictions',
        lambda *a, **k: {'Harrell C-index': 0.6, 'Uno C-index': 0.55},
    )
    monkeypatch.setattr(sm, 'bootstrap_survival_metric_cis', lambda *a, **k: {})
    monkeypatch.setattr(sm, 'log_harrell_uno_orientation_warning', lambda *a, **k: None)
    monkeypatch.setattr(sm, 'log_split_metric_availability', lambda *a, **k: None)

    y_train = pd.DataFrame({
        'duration': [10.0, 20.0, 30.0, 40.0],
        'event': [1, 0, 1, 1],
    })
    y_ext = pd.DataFrame({
        'duration': [15.0, 25.0, 35.0],
        'event': [1, 1, 0],
    })
    X_train = pd.DataFrame({'a': [1.0, 2.0, 3.0, 4.0]})
    X_ext = pd.DataFrame({'a': [1.5, 2.5, 3.5]})

    metrics, bundle = sm.evaluate_external_cohort(
        object(),
        X_train,
        y_train,
        X_ext,
        y_ext,
        eval_times=[100.0, 200.0],
        bootstrap_ci=False,
        model_name='Fake',
    )

    assert calls['n'] == 1
    assert metrics['Harrell C-index'] == 0.6
    assert bundle['risk_external'].shape == (3,)
    assert bundle['survival_probs_external'].shape == (3, 2)
    assert len(bundle['duration_external']) == 3
