# -*- coding: utf-8 -*-
"""Classification Scaling = None must pass through imputed features unchanged."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.scaling import IdentityScaler, SCALING_OPTIMIZATION_GRIDS, make_scaling  # noqa: E402


def test_classification_scaling_factory_none_is_identity():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=10.0, scale=5.0, size=(30, 4))
    step = make_scaling(method='None')
    step.fit(X)
    assert isinstance(step.scaler, IdentityScaler)
    out = step.transform(X)
    np.testing.assert_allclose(np.asarray(out), X)


def test_classification_pipeline_step_none_keeps_values():
    """Same make_scaling() helper search_classification wires into the pipeline."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(40, 5)), columns=[f'f{i}' for i in range(5)])
    step = make_scaling(method='None')
    step.fit(X)
    out = step.transform(X)
    np.testing.assert_allclose(np.asarray(out), X.to_numpy())


def test_none_has_no_scaling_optimization_grid():
    assert 'None' not in SCALING_OPTIMIZATION_GRIDS
