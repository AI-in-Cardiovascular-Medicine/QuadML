# -*- coding: utf-8 -*-
"""SSVM predictions are risk scores (higher = worse) for every rank_ratio."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
_SURV_DIR = _CODE_DIR / 'survival_analysis'
for p in (_CODE_DIR, _SURV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from survival_estimator import SurvivalEstimator  # noqa: E402
from survival_metrics import harrell_c_index  # noqa: E402
from survival_config import SSVM_MODEL_NAME, SSVM_RANK_RATIO  # noqa: E402


def _data(n=200, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=['a', 'b', 'c'])
    hazard = np.exp(1.2 * X['a'] - 0.8 * X['b'])
    t_event = rng.exponential(10.0 / hazard)
    t_cens = rng.exponential(15.0, n)
    y = pd.DataFrame({
        'duration': np.minimum(t_event, t_cens) + 0.01,
        'event': (t_event <= t_cens).astype(int),
    })
    return X, y


@pytest.mark.parametrize('rank_ratio', sorted({0.5, 1.0, *map(float, SSVM_RANK_RATIO)}))
@pytest.mark.parametrize('fit_intercept', [False, True])
def test_ssvm_risk_concordant_for_all_rank_ratios(rank_ratio, fit_intercept):
    X, y = _data()
    est = SurvivalEstimator(
        model_name=SSVM_MODEL_NAME, rank_ratio=rank_ratio,
        fit_intercept=fit_intercept, alpha=1.0, max_iter=100,
    )
    est.fit(X, y)
    c = harrell_c_index(y['duration'], y['event'], est.predict(X))
    assert c > 0.6, (rank_ratio, fit_intercept, c)
