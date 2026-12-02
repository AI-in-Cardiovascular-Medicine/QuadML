# -*- coding: utf-8 -*-
"""A covariate named 'duration' or 'event' stays in Cox / AFT models."""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _data(n=300, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({'duration': rng.normal(size=n), 'event': rng.normal(size=n), 'b': rng.normal(size=n)})
    t = rng.exponential(100 * np.exp(-1.5 * X['duration'].to_numpy()))
    c = rng.exponential(150, n)
    y = pd.DataFrame({'duration': np.minimum(t, c) + 1, 'event': (t <= c).astype(int)})
    return X, y


@pytest.mark.parametrize('model', ['Cox Proportional Hazards', 'Weibull AFT', 'Log-Normal AFT'])
def test_covariates_named_like_outcome_are_kept(model):
    from survival_estimator import build_survival_estimator

    X, y = _data()
    est = build_survival_estimator(model)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        est.fit(X, y)
    params = est._fitted.params_
    names = {str(i[1]) if isinstance(i, tuple) else str(i) for i in params.index}
    assert {'duration', 'event', 'b'} <= names
    coef = params.xs('duration', level=1).iloc[0] if isinstance(params.index, pd.MultiIndex) else params['duration']
    assert (coef > 0.5) if model == 'Cox Proportional Hazards' else (coef < -0.5)
    assert np.isfinite(est.predict(X.head(5))).all()


def test_training_frame_keeps_covariate_and_ph_test_runs():
    from survival_estimator import build_survival_estimator
    from survival_metrics import LIFELINES_DURATION_COL, compute_cox_ph_fit_metrics, lifelines_outcome_frame

    X, y = _data()
    est = build_survival_estimator('Cox Proportional Hazards')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        est.fit(X, y)
        frame = lifelines_outcome_frame(X, y['duration'], y['event'])
        np.testing.assert_array_equal(frame['duration'], X['duration'])
        np.testing.assert_array_equal(frame[LIFELINES_DURATION_COL], y['duration'])
        metrics = compute_cox_ph_fit_metrics(est._fitted, frame)
    assert metrics
