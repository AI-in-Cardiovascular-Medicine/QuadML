# -*- coding: utf-8 -*-
"""Survival Select K Best univariate Cox failures are visible (Survival only)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
_SHARED = os.path.join(_CODE_DIR, 'shared')
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)
_SURV = os.path.join(_CODE_DIR, 'survival_analysis')
if _SURV not in sys.path:
    sys.path.insert(0, _SURV)


def _toy_survival_xy(*, n=40, seed=0):
    rng = np.random.RandomState(seed)
    age = rng.normal(60, 10, size=n)
    bmi = rng.normal(25, 4, size=n)
    # Strong signal for event/time
    risk = 0.08 * (age - 60) + 0.05 * (bmi - 25)
    time = rng.exponential(scale=np.exp(-risk))
    event = (rng.rand(n) < 0.55).astype(int)
    X = pd.DataFrame({'age': age, 'bmi': bmi})
    from survival_estimator import build_survival_y_frame

    y = build_survival_y_frame(pd.Series(time), pd.Series(event))
    return X, y


def test_constant_feature_scores_neg_inf_and_warns(capsys):
    from shared.pipeline.feature_selector import _survival_univariate_cox_scores

    X, y = _toy_survival_xy()
    X = X.copy()
    X['const'] = 1.0
    scores, _p = _survival_univariate_cox_scores(X, y)
    assert np.isfinite(scores[0])
    assert np.isfinite(scores[1])
    assert np.isneginf(scores[2])
    captured = capsys.readouterr().out
    assert 'failed univariate Cox' in captured
    assert 'constant' in captured


def test_non_finite_feature_scores_neg_inf_and_warns(capsys):
    from shared.pipeline.feature_selector import _survival_univariate_cox_scores

    X, y = _toy_survival_xy()
    X = X.copy()
    X['bad'] = X['age'].astype(float)
    X.loc[0, 'bad'] = np.nan
    scores, _p = _survival_univariate_cox_scores(X, y)
    assert np.isneginf(scores[2])
    captured = capsys.readouterr().out
    assert 'non_finite' in captured


def test_all_features_fail_raises_clear_error():
    from shared.pipeline.feature_selector import _survival_univariate_cox_scores

    X, y = _toy_survival_xy()
    X = pd.DataFrame({
        'c1': np.ones(len(X)),
        'c2': np.full(len(X), 2.0),
    })
    with pytest.raises(ValueError, match='all features failed univariate Cox'):
        _survival_univariate_cox_scores(X, y)


def test_select_k_best_survives_mixed_failures(capsys):
    from shared.pipeline.feature_selector import FeatureSelector

    X, y = _toy_survival_xy(n=50)
    X = X.copy()
    X['const'] = 0.0
    fs = FeatureSelector(method='Select K Best', n_features=2, task_type='survival')
    fs.fit(X, y)
    selected = list(X.columns[fs.selector.get_support()])
    assert 'age' in selected or 'bmi' in selected
    assert 'const' not in selected
    captured = capsys.readouterr().out
    assert 'failed univariate Cox' in captured
    assert 'constant' in captured
