# -*- coding: utf-8 -*-
"""Iterative/MissForest must iterate under sklearn 1.5.2 (not silent mean fill)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.pipeline.imputation import imputation  # noqa: E402

_X = np.array([[np.nan, 0.0, 1.0], [2.0, np.nan, 3.0], [4.0, 5.0, np.nan]])


def test_iterative_matches_keep_empty_false_not_mean():
    mean_only = SimpleImputer(strategy='mean').fit_transform(_X)
    buggy = IterativeImputer(keep_empty_features=True, random_state=0, max_iter=10).fit_transform(_X)
    expected = IterativeImputer(keep_empty_features=False, random_state=0, max_iter=10).fit_transform(_X)

    out = imputation(method='Iterative Imputation', max_iter=10, random_state=0).fit_transform(_X)

    assert np.allclose(buggy, mean_only)  # documents the sklearn 1.5.2 bug
    assert not np.allclose(out, mean_only)
    assert np.allclose(out, expected)


def test_iterative_keeps_all_nan_column():
    X = np.column_stack([np.full(3, np.nan), _X])
    out = imputation(method='Iterative Imputation', max_iter=10, random_state=0).fit_transform(X)
    assert out.shape == X.shape
    assert np.allclose(out[:, 0], 0.0)
    assert not np.allclose(out[:, 1:], SimpleImputer(strategy='mean').fit_transform(_X))


def test_missforest_not_mean_only():
    mean_only = SimpleImputer(strategy='mean').fit_transform(_X)
    out = imputation(method='MissForest Imputation').fit_transform(_X)
    assert out.shape == _X.shape
    assert not np.allclose(out, mean_only)
