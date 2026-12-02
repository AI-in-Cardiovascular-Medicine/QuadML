# -*- coding: utf-8 -*-
"""Tests for Survival Support Vector Machine (SSVM) integration."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_estimator import SurvivalEstimator, build_survival_y_frame  # noqa: E402
from survival_models import SurvivalModels  # noqa: E402
from survival_config import (  # noqa: E402
    SKSURV_ML_MODEL_NAMES,
    SKSURV_SVM_MODEL_NAMES,
    SSVM_MODEL_NAME,
)

pytest.importorskip('sksurv')


def test_ssvm_in_catalog_and_grids():
    registry = SurvivalModels()
    assert SSVM_MODEL_NAME in registry.list_model_names()
    assert SSVM_MODEL_NAME in SKSURV_SVM_MODEL_NAMES
    assert SSVM_MODEL_NAME in SKSURV_ML_MODEL_NAMES
    # List of sub-grids so fit_intercept=True never pairs with rank_ratio >= 1.
    grid = registry.get_param_grid(SSVM_MODEL_NAME)
    for key in ('survival_model__alpha', 'survival_model__rank_ratio', 'survival_model__max_iter'):
        assert all(key in sub for sub in grid)
    ok, _ = registry.is_available(SSVM_MODEL_NAME)
    assert ok is True


def test_ssvm_fit_predict_risk_only():
    rng = np.random.RandomState(0)
    n = 80
    X = pd.DataFrame({
        'x1': rng.normal(size=n),
        'x2': rng.normal(size=n),
    })
    duration = pd.Series(rng.uniform(1, 50, size=n))
    event = pd.Series((rng.uniform(size=n) > 0.35).astype(int))
    y = build_survival_y_frame(duration, event)

    est = SurvivalEstimator(
        model_name=SSVM_MODEL_NAME,
        alpha=1.0,
        rank_ratio=0.5,
        max_iter=30,
        fit_intercept=True,
        optimizer='avltree',
    )
    est.fit(X, y)
    risk = est.predict(X)
    assert risk.shape == (n,)
    assert np.isfinite(risk).all()

    fitted = est.get_fitted_estimator()
    assert fitted is not None
    assert not hasattr(fitted, 'predict_survival_function')
