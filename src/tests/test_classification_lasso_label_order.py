# -*- coding: utf-8 -*-
"""Multiclass classification Lasso FS must not depend on integer label order."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LassoCV, LogisticRegressionCV

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.pipeline.feature_selector import (  # noqa: E402
    FeatureSelector,
    _classification_lasso_estimator,
    _infer_classification_problem_kind,
)


def _multiclass_xy(seed: int = 0):
    rng = np.random.RandomState(seed)
    n, p = 150, 6
    X = rng.randn(n, p)
    # Classes driven by x0 / x2 so selection has a stable signal.
    y = np.zeros(n, dtype=int)
    y[X[:, 0] > 0.4] = 1
    y[X[:, 2] < -0.4] = 2
    # Ensure all three classes present.
    assert len(np.unique(y)) == 3
    return X, y


def test_classification_lasso_estimator_branches():
    assert isinstance(_classification_lasso_estimator('binary'), LassoCV)
    assert isinstance(_classification_lasso_estimator('multiclass'), LogisticRegressionCV)


def test_infer_multiclass_kind():
    assert _infer_classification_problem_kind(np.array([0, 1, 2, 0, 1, 2])) == 'multiclass'
    assert _infer_classification_problem_kind(np.array([0, 1, 0, 1])) == 'binary'


def test_multiclass_lasso_selection_invariant_to_label_permutation():
    X, y = _multiclass_xy()
    # Four permutations of {0,1,2}; label-order dependence can give 3 different sets.
    perms = [
        {0: 0, 1: 1, 2: 2},
        {0: 2, 1: 0, 2: 1},
        {0: 1, 1: 2, 2: 0},
        {0: 2, 1: 1, 2: 0},
    ]
    supports = []
    for mapping in perms:
        y_perm = np.vectorize(mapping.__getitem__)(y)
        sel = FeatureSelector(
            method='Lasso',
            n_features=2,
            task_type='classification',
        )
        sel.fit(X, y_perm)
        supports.append(tuple(sel.selector.get_support().tolist()))

    assert len(set(supports)) == 1, f'label-order changed support: {supports}'


def test_binary_lasso_still_uses_lassocv_path():
    rng = np.random.RandomState(1)
    X = rng.randn(80, 5)
    y = (X[:, 0] > 0).astype(int)
    sel = FeatureSelector(method='Lasso', n_features=2, task_type='classification')
    sel.fit(X, y)
    assert isinstance(sel.selector.estimator, LassoCV)
    assert int(sel.selector.get_support().sum()) == 2


def test_regression_lasso_still_uses_lassocv():
    rng = np.random.RandomState(2)
    X = rng.randn(60, 5)
    y = X[:, 0] + 0.1 * rng.randn(60)
    sel = FeatureSelector(method='Lasso', n_features=2, task_type='regression')
    sel.fit(X, y)
    assert isinstance(sel.selector.estimator_, LassoCV) or isinstance(
        sel.selector.estimator, LassoCV,
    )
