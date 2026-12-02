# -*- coding: utf-8 -*-
"""Sample-clustered heatmap keeps the features that separate the clusters (eta²),
not the largest raw variance, so units do not decide the selection."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import build_sample_clustered_heatmap_data  # noqa: E402


def _data(scale=1.0):
    rng = np.random.default_rng(0)
    n = 150
    labels = np.repeat([0, 1, 2], n // 3)
    sep = pd.DataFrame({f'sep{i}': labels * 1.0 + rng.normal(0, 0.3, n) for i in range(5)})
    noise = pd.DataFrame({f'noise{i}': rng.normal(0, 100.0, n) for i in range(70)})
    X = pd.concat([sep, noise], axis=1)
    X['sep0'] = X['sep0'] * scale
    return X, labels


def _kept(scale):
    X, labels = _data(scale)
    out = build_sample_clustered_heatmap_data(X, labels, model_name='K-Means')
    return set(out['feature_names'])


def test_separating_features_kept():
    assert {f'sep{i}' for i in range(5)} <= _kept(1.0)


def test_selection_does_not_depend_on_units():
    assert _kept(1.0) == _kept(1000.0)
