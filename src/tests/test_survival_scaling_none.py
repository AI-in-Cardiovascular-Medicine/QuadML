# -*- coding: utf-8 -*-
"""Survival Scaling = None must pass through imputed features unchanged."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.scaling import (  # noqa: E402
    IdentityScaler,
    SCALING_OPTIMIZATION_GRIDS,
    SurvivalScalingStep,
    survival_scaling,
)


def test_survival_scaling_factory_none_is_identity():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(
        rng.normal(loc=10.0, scale=5.0, size=(30, 4)),
        columns=[f'f{i}' for i in range(4)],
    )
    step = survival_scaling(method='None')
    assert isinstance(step, SurvivalScalingStep)
    step.fit(X)
    assert isinstance(step._inner.scaler, IdentityScaler)
    out = step.transform(X)
    assert list(out.columns) == list(X.columns)
    pd.testing.assert_frame_equal(out, X)


def test_survival_pipeline_step_none_keeps_dataframe():
    """Same survival_scaling() helper SurvivalEstimator wires into the pipeline."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(40, 5)), columns=[f'f{i}' for i in range(5)])
    step = survival_scaling(method='None')
    step.fit(X)
    out = step.transform(X)
    assert isinstance(out, pd.DataFrame)
    pd.testing.assert_frame_equal(out, X)


def test_survival_none_has_no_scaling_optimization_grid():
    assert 'None' not in SCALING_OPTIMIZATION_GRIDS
