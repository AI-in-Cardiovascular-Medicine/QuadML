# -*- coding: utf-8 -*-
"""Tests for Survival Gradient Boosting Machine (SGBM) integration."""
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
    SGBM_MODEL_NAME,
    SKSURV_GRADIENT_BOOSTING_MODEL_NAMES,
    SKSURV_ML_MODEL_NAMES,
)

pytest.importorskip('sksurv')


def test_sgbm_in_catalog_and_grids():
    registry = SurvivalModels()
    assert SGBM_MODEL_NAME in registry.list_model_names()
    assert SGBM_MODEL_NAME in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES
    assert SGBM_MODEL_NAME in SKSURV_ML_MODEL_NAMES
    grid = registry.get_param_grid(SGBM_MODEL_NAME)
    assert 'survival_model__n_estimators' in grid
    assert 'survival_model__learning_rate' in grid
    ok, _ = registry.is_available(SGBM_MODEL_NAME)
    assert ok is True


def test_sgbm_fit_predict_risk_and_survival():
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
        model_name=SGBM_MODEL_NAME,
        n_estimators=20,
        learning_rate=0.1,
        max_depth=2,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        subsample=0.9,
    )
    est.fit(X, y)
    risk = est.predict(X)
    assert risk.shape == (n,)
    assert np.isfinite(risk).all()

    fitted = est.get_fitted_estimator()
    assert fitted is not None
    funcs = fitted.predict_survival_function(np.asarray(X, dtype=float))
    assert len(funcs) == n
    assert float(funcs[0](10.0)) <= 1.0
