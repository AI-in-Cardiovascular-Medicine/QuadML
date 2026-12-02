# -*- coding: utf-8 -*-
"""Requested feature counts are capped to what the method allows: SFS/SBS keep fewer
than all features, PCA at most as many components as rows."""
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

from shared.pipeline.feature_selector import FeatureSelector  # noqa: E402


def _data(n=60, p=5):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'x{i}' for i in range(p)])
    return X, pd.Series((X['x0'] > 0).astype(int))


@pytest.mark.parametrize('method', ['Sequential Forward Selection', 'Sequential Backward Selection'])
def test_sequential_all_features_requested(method):
    X, y = _data()
    fs = FeatureSelector(method, n_features=5, task_type='classification').fit(X, y)
    assert np.shape(fs.transform(X))[1] == 4


def test_survival_sequential_all_features_requested():
    from survival_estimator import build_survival_y_frame

    X, y = _data(n=80)
    rng = np.random.RandomState(1)
    yy = build_survival_y_frame(pd.Series(rng.exponential(10, 80) + 1), pd.Series(rng.binomial(1, 0.6, 80)))
    fs = FeatureSelector('Sequential Forward Selection', n_features=5, task_type='survival').fit(X, yy)
    assert np.shape(fs.transform(X))[1] == 4


def test_pca_more_components_than_rows():
    X, y = _data(n=8, p=20)
    fs = FeatureSelector('Principal Component Analysis', n_features=15, task_type='classification').fit(X, y)
    assert np.shape(fs.transform(X))[1] == 8


def test_within_limits_unchanged():
    X, y = _data()
    assert np.shape(FeatureSelector('Sequential Forward Selection', n_features=2, task_type='classification')
                    .fit(X, y).transform(X))[1] == 2
    assert np.shape(FeatureSelector('Principal Component Analysis', n_features=3, task_type='classification')
                    .fit(X, y).transform(X))[1] == 3


def test_boruta_missing_package_gives_clear_message(monkeypatch):
    X, y = _data()
    monkeypatch.setitem(sys.modules, 'boruta', None)  # as if not installed
    with pytest.raises(ImportError, match='pip install boruta==0.4.3'):
        FeatureSelector('Boruta', n_features=3, task_type='classification').fit(X, y)
