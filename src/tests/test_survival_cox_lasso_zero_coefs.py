# -*- coding: utf-8 -*-
"""Survival Cox-LASSO must not invent top-k when all coefs are zero."""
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


def test_all_zero_coefs_raise_instead_of_fake_topk():
    from shared.pipeline.feature_selector import _cox_lasso_support_from_abs_coefs

    with pytest.raises(ValueError, match='all coefficients are zero'):
        _cox_lasso_support_from_abs_coefs(np.zeros(8), n_keep=5)


def test_nonzero_coefs_keep_top_by_abs():
    from shared.pipeline.feature_selector import _cox_lasso_support_from_abs_coefs

    coefs = np.array([0.0, 0.4, 0.0, 0.1, 0.9, 0.0])
    support, n_nonzero, n_kept = _cox_lasso_support_from_abs_coefs(coefs, n_keep=2)
    assert n_nonzero == 3
    assert n_kept == 2
    assert support.tolist() == [False, True, False, False, True, False]


def test_survival_lasso_fit_raises_when_forced_all_zero(monkeypatch):
    """Integration: SurvivalCoxLassoSelector refuses silent top-k on all-zero coefs."""
    from shared.pipeline.feature_selector import SurvivalCoxLassoSelector
    from survival_estimator import build_survival_y_frame
    from sksurv.linear_model import CoxnetSurvivalAnalysis as RealCoxnet

    rng = np.random.RandomState(0)
    n = 60
    X = pd.DataFrame({
        'a': rng.normal(size=n),
        'b': rng.normal(size=n),
        'c': rng.normal(size=n),
    })
    time = rng.exponential(scale=10.0, size=n)
    event = (rng.rand(n) < 0.4).astype(int)
    y = build_survival_y_frame(pd.Series(time), pd.Series(event))

    class ZeroCoefCoxnet(RealCoxnet):
        def fit(self, X, y, **kwargs):
            super().fit(X, y, **kwargs)
            coef = np.asarray(self.coef_)
            self.coef_ = np.zeros_like(coef)
            return self

    monkeypatch.setattr(
        'sksurv.linear_model.CoxnetSurvivalAnalysis',
        ZeroCoefCoxnet,
    )

    sel = SurvivalCoxLassoSelector(n_features=2, cv=3)
    with pytest.raises(ValueError, match='all coefficients are zero'):
        sel.fit(X, y)
