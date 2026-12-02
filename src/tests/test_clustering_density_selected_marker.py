# -*- coding: utf-8 -*-
"""Density-parameter plot evaluates the selected eps / min_cluster_size itself
instead of snapping to the nearest swept value."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_visualization import density_param_scores  # noqa: E402


def _expected(labels, X):
    mask = labels >= 0
    return float(silhouette_score(X[mask], labels[mask])), float(np.mean(~mask))


def test_dbscan_selected_eps_is_evaluated_not_snapped():
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
    curves = density_param_scores(X, 'DBSCAN', {'min_samples': 5}, selected_value=0.35)
    sel = curves['selected']
    assert sel['value'] == 0.35
    assert 0.35 not in curves['values']
    sil, noise = _expected(DBSCAN(eps=0.35, min_samples=5).fit_predict(X), X)
    assert np.isclose(sel['silhouette'], sil)
    assert np.isclose(sel['noise_fraction'], noise)


def test_hdbscan_selected_min_cluster_size_is_evaluated():
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
    curves = density_param_scores(X, 'HDBSCAN', {'min_cluster_size': 15}, selected_value=15.0)
    sel = curves['selected']
    assert sel['value'] == 15
    sil, noise = _expected(HDBSCAN(min_cluster_size=15).fit_predict(X), X)
    assert np.isclose(sel['silhouette'], sil)
    assert np.isclose(sel['noise_fraction'], noise)


def test_no_selected_value_returns_none():
    X, _ = make_blobs(n_samples=200, centers=3, random_state=0)
    assert density_param_scores(X, 'DBSCAN', {'min_samples': 5})['selected'] is None
