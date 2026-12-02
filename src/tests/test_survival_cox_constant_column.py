# -*- coding: utf-8 -*-
"""Cox PH: a covariate constant in the training set (e.g. a rare category absent
from a CV fold) is left out of the fit instead of stopping it with NaN."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for _p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from survival_estimator import SurvivalEstimator, build_survival_y_frame  # noqa: E402


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=['a', 'b', 'c'])
    X.insert(1, 'rare', 0.0)  # constant in this training set, between other columns
    duration = pd.Series(rng.exponential(10, n) * np.exp(-0.5 * X['a']))
    event = pd.Series((rng.random(n) < 0.7).astype(int))
    return X, build_survival_y_frame(duration, event)


def _cox():
    return SurvivalEstimator(model_name='Cox Proportional Hazards', penalizer=0.1, l1_ratio=0.0)


def test_cox_fits_with_constant_column():
    X, y = _data()
    est = _cox().fit(X, y)
    assert 'rare' not in [str(c) for c in est.get_fitted_estimator().params_.index]
    assert est.n_features_in_ == 4


def test_cox_predictions_match_fit_without_constant_column():
    X, y = _data()
    X_test, _ = _data(seed=1)
    X_test['rare'] = 1.0  # the left-out column gets no weight at prediction
    with_const = _cox().fit(X, y).predict(X_test)
    without = _cox().fit(X.drop(columns='rare'), y).predict(X_test.drop(columns='rare'))
    np.testing.assert_allclose(with_const, without)


def test_cox_array_input_matches_by_position_labels():
    X, y = _data()
    X_test, _ = _data(seed=1)
    est = _cox().fit(X.to_numpy(), y)
    from_array = est.predict(X_test.to_numpy())
    from_frame = _cox().fit(X.drop(columns='rare'), y).predict(X_test.drop(columns='rare'))
    np.testing.assert_allclose(from_array, from_frame)
