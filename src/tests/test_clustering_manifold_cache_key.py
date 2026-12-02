# -*- coding: utf-8 -*-
"""Manifold sweep cache must not collide across tuned preprocessing."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_visualization import preprocessing_cache_key  # noqa: E402


def test_preprocessing_cache_key_differs_when_matrices_differ():
    methods = dict(
        feature_selection='None',
        scaling_method='Standard Scaler',
        imputation='K-Nearest Neighbors Imputation_mean',
        dimensionality_reduction='None',
    )
    a = np.arange(12, dtype=float).reshape(4, 3)
    b = a + 1.0
    key_a = preprocessing_cache_key(**methods, X_transformed=a)
    key_b = preprocessing_cache_key(**methods, X_transformed=b)
    assert key_a != key_b


def test_preprocessing_cache_key_stable_for_same_matrix():
    methods = dict(
        feature_selection='Select K Best',
        scaling_method='MinMax Scaler',
        imputation='Simple Imputation_mean',
        dimensionality_reduction='PCA',
    )
    x = np.linspace(0.0, 1.0, 20).reshape(5, 4)
    assert preprocessing_cache_key(**methods, X_transformed=x) == preprocessing_cache_key(
        **methods, X_transformed=x.copy(),
    )


def test_preprocessing_cache_key_without_matrix_still_uses_methods():
    key = preprocessing_cache_key('None', 'Standard Scaler', 'Simple Imputation_mean')
    other = preprocessing_cache_key('None', 'MinMax Scaler', 'Simple Imputation_mean')
    assert key != other
    assert len(key) == 16
