# -*- coding: utf-8 -*-
"""Survival SFS/SBS: shuffled event-stratified folds, NaN C-index folds/candidates
handled explicitly."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytest.importorskip('sksurv')
from sklearn.linear_model import Ridge  # noqa: E402

from shared.pipeline.feature_selector import (  # noqa: E402
    FeatureSelector,
    _SurvivalCIndexScorer,
    _SurvivalSequentialSelector,
)
from survival_estimator import build_survival_y_frame  # noqa: E402


def _sorted_by_event(n=120, p=3, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({f'x{i}': rng.normal(size=n) for i in range(p)})
    time = rng.exponential(scale=np.exp(-0.5 * X['x0'].values)) + 0.01
    event = np.zeros(n, dtype=int)
    event[: n // 4] = 1  # all events in the first rows: plain KFold leaves folds without events
    return X, build_survival_y_frame(pd.Series(time), pd.Series(event)), event


@pytest.mark.parametrize('method', ['Sequential Forward Selection', 'Sequential Backward Selection'])
def test_every_validation_fold_has_events(method, capsys):
    X, y, event = _sorted_by_event()
    fs = FeatureSelector(method, n_features=2, task_type='survival')
    fs.fit(X, y)
    folds = fs.selector.cv
    assert len(folds) == 5
    for _train, test in folds:
        assert event[test].sum() >= 1
    assert 'event-stratified' in capsys.readouterr().out


def test_single_event_falls_back_and_raises_instead_of_picking_blindly(capsys):
    # One event: every fold lacks events in training or validation, so no C-index exists.
    X, y, _ = _sorted_by_event()
    y['event'] = 0
    y.loc[0, 'event'] = 1
    fs = FeatureSelector('Sequential Forward Selection', n_features=1, task_type='survival')
    with pytest.raises(ValueError, match='could not be computed for any candidate'):
        fs.fit(X, y)
    assert 'falling back to shuffled' in capsys.readouterr().out


def test_scorer_nan_without_events():
    X, y, _ = _sorted_by_event()
    y['event'] = 0

    class _Model:
        def predict(self, X):
            return np.asarray(X)[:, 0]

    assert np.isnan(_SurvivalCIndexScorer()(_Model(), X.to_numpy(), y))


def _regression_data(n=60, seed=1):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 3))
    return X, 3 * X[:, 0] + X[:, 1] + rng.normal(scale=0.1, size=n)


def _r2(estimator, X, y):
    resid = y - estimator.predict(X)
    return 1 - resid.var() / y.var()


def test_nan_candidate_is_skipped():
    X, y = _regression_data()

    def scorer(estimator, X_val, y_val):
        # x0 (true coefficient 3) is the best single feature; its candidate scores NaN.
        return float('nan') if abs(estimator.coef_[0]) > 2 else _r2(estimator, X_val, y_val)

    sel = _SurvivalSequentialSelector(Ridge(), n_features_to_select=1, scoring=scorer, cv=2).fit(X, y)
    assert not sel.get_support()[0]  # best feature x0 scores NaN, so it is not picked


def test_nan_fold_left_out_of_candidate_mean():
    X, y = _regression_data()
    calls = {'n': 0}

    def scorer(estimator, X_val, y_val):
        calls['n'] += 1
        return float('nan') if calls['n'] % 2 else _r2(estimator, X_val, y_val)

    sel = _SurvivalSequentialSelector(Ridge(), n_features_to_select=1, scoring=scorer, cv=2).fit(X, y)
    assert sel.get_support()[0]


def test_all_candidates_nan_raises():
    X, y = _regression_data()
    with pytest.raises(ValueError, match='could not be computed for any candidate'):
        _SurvivalSequentialSelector(
            Ridge(), n_features_to_select=1, scoring=lambda *a: float('nan'), cv=2,
        ).fit(X, y)
