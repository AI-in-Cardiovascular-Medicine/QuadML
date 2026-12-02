# -*- coding: utf-8 -*-
"""Classification/regression Lasso must not transform to (n, 0)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_lasso_select_from_model_raises_when_all_coefs_zero(monkeypatch):
    from shared.pipeline.feature_selector import LassoSelectFromModel
    from sklearn.linear_model import LassoCV as RealLassoCV

    class ZeroCoefLassoCV(RealLassoCV):
        def fit(self, X, y, **kwargs):
            super().fit(X, y, **kwargs)
            self.coef_ = np.zeros_like(self.coef_)
            return self

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(80, 8)), columns=[f'f{i}' for i in range(8)])
    y = pd.Series(rng.normal(size=80))

    sel = LassoSelectFromModel(estimator=ZeroCoefLassoCV(), max_features=3)
    with pytest.raises(ValueError, match='all coefficients are zero'):
        sel.fit(X, y)


def test_feature_selector_lasso_uses_guarded_selector_and_raises(monkeypatch):
    from shared.pipeline.feature_selector import FeatureSelector, LassoSelectFromModel
    from sklearn.linear_model import LassoCV as RealLassoCV

    class ZeroCoefLassoCV(RealLassoCV):
        def fit(self, X, y, **kwargs):
            super().fit(X, y, **kwargs)
            self.coef_ = np.zeros_like(self.coef_)
            return self

    monkeypatch.setattr('shared.pipeline.feature_selector.LassoCV', ZeroCoefLassoCV)

    rng = np.random.RandomState(1)
    X = pd.DataFrame(rng.normal(size=(100, 10)), columns=[f'f{i}' for i in range(10)])
    y = pd.Series(rng.normal(size=100))
    fs = FeatureSelector(method='Lasso', n_features=5, task_type='regression')
    assert isinstance(fs.selector, LassoSelectFromModel)
    with pytest.raises(ValueError, match='all coefficients are zero'):
        fs.fit(X, y)
