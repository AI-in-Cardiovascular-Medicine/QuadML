# -*- coding: utf-8 -*-
"""Spectral Clustering RBF gamma is relative to the data scale."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from clustering.spectral_scaled_gamma import ScaledGammaSpectralClustering, scaled_spectral_gamma  # noqa: E402
from clustering.clustering_visualization import spectral_affinity_matrix  # noqa: E402


def _blobs(scale):
    X, y = make_blobs(n_samples=300, centers=3, n_features=2, cluster_std=0.5, random_state=0)
    return X * scale, y


def test_partition_invariant_to_data_scale():
    X, y = _blobs(1.0)
    small = ScaledGammaSpectralClustering(n_clusters=3, gamma=10, random_state=0).fit(X)
    large = ScaledGammaSpectralClustering(n_clusters=3, gamma=10, random_state=0).fit(X * 1e4)
    assert adjusted_rand_score(y, large.labels_) > 0.9
    assert adjusted_rand_score(small.labels_, large.labels_) == 1.0
    assert np.isclose(large.gamma_, 10 / (2 * (X * 1e4).var()))


def test_relative_param_kept_and_clone_works():
    X, _ = _blobs(100.0)
    model = ScaledGammaSpectralClustering(n_clusters=3, gamma=2.0, random_state=0).fit(X)
    assert model.gamma == 2.0
    assert clone(model).get_params()['gamma'] == 2.0


def test_fast_path_affinity_uses_same_gamma():
    X, _ = _blobs(1e3)
    mat = spectral_affinity_matrix(X, affinity='rbf', gamma=5.0)
    d2 = np.sum((X[0] - X[1]) ** 2)
    assert np.isclose(mat[0, 1], np.exp(-scaled_spectral_gamma(X, 5.0) * d2))
