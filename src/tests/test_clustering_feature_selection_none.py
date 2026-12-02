# -*- coding: utf-8 -*-
"""Clustering Feature Selection = None must pass through all features."""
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
    CLUSTERING_FEATURE_PIPELINE_METHODS,
    CLUSTERING_FEATURE_SELECTION_METHODS,
    filter_clustering_feature_selection_algorithms,
)
from clustering_pipeline_transforms import clustering_feature_selection  # noqa: E402


def test_clustering_fs_allowlist_includes_none():
    assert 'None' in CLUSTERING_FEATURE_SELECTION_METHODS
    assert 'None' in CLUSTERING_FEATURE_PIPELINE_METHODS


def test_filter_clustering_feature_selection_keeps_none():
    incoming = [('None', {}), ('Select K Best', {'k': 5})]
    filtered = filter_clustering_feature_selection_algorithms(incoming)
    assert filtered == [('None', {})]


def test_clustering_pipeline_none_keeps_all_columns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 7)), columns=[f'f{i}' for i in range(7)])
    step = clustering_feature_selection(method='None', n_features='max')
    step.fit(X)
    out = step.transform(X)
    assert list(out.columns) == list(X.columns)
    assert out.shape == X.shape
