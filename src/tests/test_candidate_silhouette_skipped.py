# -*- coding: utf-8 -*-
"""Search candidates of GMM / density models skip the O(n^2) silhouette they never
use; centroid models keep it for selection."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.pipeline import Pipeline

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_estimator import ClusteringEstimator  # noqa: E402
from clustering_metrics import compute_internal_metrics  # noqa: E402
from search_clustering import _fit_clustering_candidate  # noqa: E402


def _cand(model, params):
    X, _ = make_blobs(n_samples=200, centers=3, random_state=0)
    pipe = Pipeline([('clustering_model', ClusteringEstimator(model_name=model))])
    return _fit_clustering_candidate(pipe, params, X, model)[2]


def test_gmm_candidate_has_no_silhouette():
    m = _cand('Gaussian Mixture Model', {'clustering_model__n_components': 3})
    assert np.isnan(m['Silhouette Score'])
    assert np.isfinite(m['BIC'])


def test_kmeans_candidate_keeps_silhouette():
    m = _cand('K-Means', {'clustering_model__n_clusters': 3})
    assert np.isfinite(m['Silhouette Score'])


def test_default_still_computes_silhouette():
    X, y = make_blobs(n_samples=100, centers=3, random_state=0)
    assert np.isfinite(compute_internal_metrics(X, y)['Silhouette Score'])
