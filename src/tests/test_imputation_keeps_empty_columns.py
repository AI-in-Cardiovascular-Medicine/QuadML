# -*- coding: utf-8 -*-
"""A column with no observed value in a training fold is kept by every imputer, so
the feature set and column names stay the same in every fold."""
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

from shared.pipeline.imputation import imputation, survival_imputation  # noqa: E402

METHODS = [
    'Simple Imputation', 'K-Nearest Neighbors Imputation', 'Iterative Imputation',
    'MissForest Imputation', 'Matrix Completion',
]


def _frames(seed=0):
    rng = np.random.RandomState(seed)
    train = pd.DataFrame(rng.normal(size=(30, 3)), columns=['a', 'b', 'c'])
    train['b'] = np.nan
    train.loc[::4, 'a'] = np.nan
    test = pd.DataFrame(rng.normal(size=(10, 3)), columns=['a', 'b', 'c'])  # b observed here
    return train, test


@pytest.mark.parametrize('method', METHODS)
def test_all_missing_training_column_kept(method):
    train, test = _frames()
    imp = imputation(strategy='median', method=method).fit(train)
    for X in (train, test):
        out = imp.transform(X)
        assert out.shape == X.shape
        assert not np.isnan(out).any()
    np.testing.assert_allclose(imp.transform(test)[:, 2], test['c'], atol=1e-6)


@pytest.mark.parametrize('method', METHODS)
def test_survival_step_keeps_names(method):
    train, test = _frames()
    out = survival_imputation(strategy='median', method=method).fit(train).transform(test)
    assert list(out.columns) == ['a', 'b', 'c']


def test_constant_strategy_fills_empty_column_with_fill_value():
    train, _ = _frames()
    out = imputation(strategy='constant', method='Simple Imputation', fill_value=-7).fit(train).transform(train)
    assert (out[:, 1] == -7).all()
