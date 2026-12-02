# -*- coding: utf-8 -*-
"""Clustering Scaling = None must pass through imputed features unchanged."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_config import (  # noqa: E402
    CLUSTERING_ONLY_SCALING_METHODS,
    CLUSTERING_SCALING_METHODS,
)
from clustering_pipeline_transforms import clustering_scaling  # noqa: E402
from shared.pipeline.scaling import IdentityScaler, SCALING_PARAM_GRIDS, ScalingTransformer  # noqa: E402


def test_clustering_scaling_allowlist_includes_none():
    assert 'None' in CLUSTERING_SCALING_METHODS
    assert CLUSTERING_SCALING_METHODS[0] == 'None'
    assert 'None' in CLUSTERING_ONLY_SCALING_METHODS
    assert 'None' in SCALING_PARAM_GRIDS


def test_scaling_transformer_none_is_identity():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=10.0, scale=5.0, size=(30, 4))
    step = ScalingTransformer(method='None')
    step.fit(X)
    assert isinstance(step.scaler, IdentityScaler)
    out = step.transform(X)
    np.testing.assert_allclose(np.asarray(out), X)


def test_clustering_pipeline_scaling_none_keeps_values():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(40, 5)), columns=[f'f{i}' for i in range(5)])
    step = clustering_scaling(method='None')
    step.fit(X)
    out = step.transform(X)
    assert list(out.columns) == list(X.columns)
    pd.testing.assert_frame_equal(out, X)
