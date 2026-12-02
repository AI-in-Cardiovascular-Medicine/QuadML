# -*- coding: utf-8 -*-
"""DBCV is undefined for clusters of identical points, so density models cannot win
with clusters of duplicate rows on discrete data; continuous data unaffected."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from sklearn.datasets import make_blobs

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from search_clustering import _dbcv_score, _final_candidate_dbcv  # noqa: E402


def test_cluster_of_identical_points_rejected():
    X = np.array([[0, 0]] * 10 + [[5, 5]] * 10 + [[0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([0] * 10 + [1] * 10 + [2] * 3)
    with pytest.raises(ValueError, match='identical points'):
        _dbcv_score(X, labels)
    assert np.isnan(_final_candidate_dbcv(X, labels, 'DBSCAN'))


def test_continuous_clusters_still_scored():
    X, y = make_blobs(n_samples=150, centers=3, random_state=0)
    assert np.isfinite(_dbcv_score(X, y))
