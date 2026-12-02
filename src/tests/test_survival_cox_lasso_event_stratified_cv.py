# -*- coding: utf-8 -*-
"""Cox-LASSO alpha CV uses event-stratified folds (Survival only)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (
    _CODE_DIR,
    os.path.join(_CODE_DIR, 'shared'),
    os.path.join(_CODE_DIR, 'survival_analysis'),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_cox_lasso_cv_prefers_event_stratified(capsys):
    from shared.pipeline.feature_selector import _cox_lasso_alpha_cv_splits

    rng = np.random.RandomState(0)
    n = 100
    X = rng.normal(size=(n, 3))
    event = np.array([1] * 40 + [0] * 60)
    rng.shuffle(event)

    splits, mode, n_splits = _cox_lasso_alpha_cv_splits(X, event, cv=5, random_state=0)
    assert mode == 'event_stratified'
    assert n_splits == 5
    assert len(splits) == 5
    for _train, valid in splits:
        # Each validation fold should contain both events and censors.
        assert event[valid].sum() >= 1
        assert (1 - event[valid]).sum() >= 1
    assert 'event-stratified' in capsys.readouterr().out


def test_cox_lasso_cv_reduces_folds_when_events_scarce(capsys):
    from shared.pipeline.feature_selector import _cox_lasso_alpha_cv_splits

    # 3 events cannot support 5 stratified folds (needs >=5 per class rule).
    event = np.array([1, 1, 1] + [0] * 27)
    X = np.zeros((len(event), 2))
    splits, mode, n_splits = _cox_lasso_alpha_cv_splits(X, event, cv=5, random_state=0)
    assert mode == 'event_stratified'
    assert n_splits < 5
    assert n_splits >= 2
    assert len(splits) == n_splits
    out = capsys.readouterr().out
    assert 'reduced' in out.lower() or 'event-stratified' in out


def test_cox_lasso_cv_falls_back_when_single_class(capsys):
    from shared.pipeline.feature_selector import _cox_lasso_alpha_cv_splits

    event = np.ones(20, dtype=int)
    X = np.zeros((20, 2))
    splits, mode, n_splits = _cox_lasso_alpha_cv_splits(X, event, cv=4, random_state=0)
    assert mode == 'kfold_fallback'
    assert n_splits == 4
    assert len(splits) == 4
    assert 'falling back' in capsys.readouterr().out.lower()


def test_survival_lasso_fit_sets_event_stratified_cv_mode():
    from shared.pipeline.feature_selector import SurvivalCoxLassoSelector
    from survival_estimator import build_survival_y_frame

    rng = np.random.RandomState(1)
    n = 80
    X = pd.DataFrame({
        'a': rng.normal(size=n),
        'b': rng.normal(size=n),
        'c': rng.normal(size=n),
    })
    # Correlated survival signal so Coxnet has non-zero path
    risk = 0.5 * X['a'].values
    time = rng.exponential(scale=np.exp(-risk))
    event = (rng.rand(n) < 0.45).astype(int)
    # Ensure both classes present with enough counts for 3-fold stratify
    event[:20] = 1
    event[20:40] = 0
    y = build_survival_y_frame(pd.Series(time), pd.Series(event))

    sel = SurvivalCoxLassoSelector(n_features=2, cv=3)
    sel.fit(X, y)
    assert sel.cv_mode_ == 'event_stratified'
    assert sel.cv_n_splits_ == 3
    assert sel.support_ is not None
    assert int(sel.support_.sum()) >= 1


def test_survival_cox_lasso_wide_p_gt_n_does_not_raise_arithmetic_error():
    """Cold single-α Coxnet fits raise on p>n; path-per-fold CV must not."""
    from shared.pipeline.feature_selector import SurvivalCoxLassoSelector
    from survival_estimator import build_survival_y_frame

    rng = np.random.RandomState(0)
    n, p = 40, 60
    X = pd.DataFrame(
        rng.normal(size=(n, p)),
        columns=[f'f{i}' for i in range(p)],
    )
    risk = X.iloc[:, 0].values
    time = rng.exponential(scale=np.exp(-0.3 * risk))
    event = (rng.rand(n) < 0.5).astype(int)
    event[:10] = 1
    event[10:20] = 0
    y = build_survival_y_frame(pd.Series(time), pd.Series(event))

    sel = SurvivalCoxLassoSelector(n_features=5, cv=3)
    sel.fit(X, y)  # must not raise ArithmeticError
    assert sel.support_ is not None
    assert int(sel.support_.sum()) >= 1
    assert sel.chosen_alpha_ is not None
