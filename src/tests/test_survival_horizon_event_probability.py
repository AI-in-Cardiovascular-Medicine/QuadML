# -*- coding: utf-8 -*-
"""Horizon XAI targets event probability 1−S(t), not S(t)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _FakeSurvEstimator:
    model_name = 'Fake'

    def get_fitted_estimator(self):
        return self

    def predict(self, X):
        return np.ones(len(X), dtype=float)


def test_predict_event_is_one_minus_survival(monkeypatch):
    from survival_interpretability import (
        SurvivalExplainableModel,
        SurvivalHorizonEstimator,
        predict_event_probability_at_time,
    )
    import survival_interpretability as si

    def _fake_s(estimator, X, time):
        n = len(X)
        return np.full(n, 0.8, dtype=float)

    monkeypatch.setattr(si, 'predict_survival_probability_at_time', _fake_s)

    X = pd.DataFrame({'a': [1.0, 2.0]})
    event = predict_event_probability_at_time(_FakeSurvEstimator(), X, 365.0)
    np.testing.assert_allclose(event, [0.2, 0.2])

    wrapped = SurvivalExplainableModel(_FakeSurvEstimator(), reference_columns=['a'])
    np.testing.assert_allclose(wrapped.predict_event_at(X, 100.0), [0.2, 0.2])

    horizon = SurvivalHorizonEstimator(_FakeSurvEstimator(), 365.0, X_reference=X)
    np.testing.assert_allclose(horizon.predict(X), [0.2, 0.2])
