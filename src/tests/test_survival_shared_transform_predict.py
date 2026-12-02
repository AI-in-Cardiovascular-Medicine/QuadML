# -*- coding: utf-8 -*-
"""Risk + survival curves should share one preprocessing pass per split."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_metrics import (  # noqa: E402
    predict_risk_and_survival_curves,
    survival_probability_matrix,
)


class _CountingTransform:
    def __init__(self):
        self.n_transform = 0

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        self.n_transform += 1
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(np.asarray(X, dtype=float))


class _FakeSurvivalStep:
    def __init__(self):
        self.model_name = 'Fake Model'
        self._fitted = object()

    def predict(self, X):
        n = len(X)
        return np.linspace(0.1, 1.0, n)


def test_predict_risk_and_survival_curves_transforms_once(monkeypatch):
    counter = _CountingTransform()
    surv = _FakeSurvivalStep()
    pipe = Pipeline([
        ('imputation_method', counter),
        ('scaling_method', _CountingTransform()),
        ('feature_selection', _CountingTransform()),
        ('survival_model', surv),
    ])

    # Force survival curves path to accept Fake Model without real fitter logic.
    def _fake_surv_matrix(fitted_pipeline, X, eval_times, *, X_transformed=None):
        assert X_transformed is not None
        n = len(X_transformed)
        t = np.asarray(eval_times, dtype=float).ravel()
        return np.ones((n, len(t)), dtype=float) * 0.5

    monkeypatch.setattr(
        'survival_metrics.survival_probability_matrix',
        _fake_surv_matrix,
    )

    X = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [0.1, 0.2, 0.3]})
    risk, surv_probs = predict_risk_and_survival_curves(
        pipe,
        X,
        eval_times=[100.0, 200.0],
        compute_survival_curves=True,
    )

    assert risk.shape == (3,)
    assert surv_probs is not None
    assert surv_probs.shape == (3, 2)
    # One transform per preprocessing step (not twice for risk + curves).
    assert counter.n_transform == 1
    assert pipe.named_steps['scaling_method'].n_transform == 1
    assert pipe.named_steps['feature_selection'].n_transform == 1


def test_survival_probability_matrix_reuses_transformed_features():
    counter = _CountingTransform()
    pipe = Pipeline([
        ('imputation_method', counter),
        ('scaling_method', _CountingTransform()),
        ('feature_selection', _CountingTransform()),
        ('survival_model', _FakeSurvivalStep()),
    ])
    X = pd.DataFrame({'a': [1.0, 2.0], 'b': [0.5, 0.6]})
    Xt = pd.DataFrame({'f0': [1.0, 2.0]})

    # Without a real fitter, curve prediction returns None, but must not re-transform.
    out = survival_probability_matrix(
        pipe,
        X,
        eval_times=[365.0],
        X_transformed=Xt,
    )
    assert out is None
    assert counter.n_transform == 0
