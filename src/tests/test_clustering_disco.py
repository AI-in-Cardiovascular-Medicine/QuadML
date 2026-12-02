# -*- coding: utf-8 -*-
"""DISCO (Beer et al., ICLR 2026): density-based validity that also scores noise labels."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.datasets import make_moons

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import clustering_disco as cd  # noqa: E402


def _moons_with_noise():
    X, y = make_moons(200, noise=0.05, random_state=0)
    noise = np.random.RandomState(0).uniform(-1.5, 2.5, (20, 2))
    return np.vstack([X, noise]), np.r_[y, -np.ones(20, dtype=int)]


def test_reference_value_from_authors_example():
    # Docstring example of the reference implementation (github.com/pasiweber/DISCO): 0.71...
    X, _ = make_moons(random_state=42)
    assert round(cd.disco_score(X, HDBSCAN().fit_predict(X)), 4) == 0.7141


def test_edge_cases_follow_the_paper():
    X, y = _moons_with_noise()
    assert cd.disco_score(X, -np.ones(len(X), dtype=int)) == -1.0      # only noise
    assert cd.disco_score(X, np.zeros(len(X), dtype=int)) == 0.0       # one cluster, no noise
    one_plus_noise = np.where(y < 0, -1, 0)
    assert np.isfinite(cd.disco_score(X, one_plus_noise))             # Eq. 8


def test_true_partition_beats_sparse_cluster_thrown_into_noise():
    # The DBCV failure mode: a whole cluster labelled as noise must score lower.
    X, truth = _moons_with_noise()
    moon_as_noise = truth.copy()
    moon_as_noise[truth == 1] = -1
    assert cd.disco_score(X, truth) > cd.disco_score(X, moon_as_noise)


def test_true_partition_beats_fragmented_partition():
    X, truth = _moons_with_noise()
    fragmented = truth.copy()
    moon = np.flatnonzero(truth == 1)
    fragmented[moon[np.argsort(X[moon, 0])][:50]] = 2
    assert cd.disco_score(X, truth) > cd.disco_score(X, fragmented)


def test_duplicate_points_do_not_break_the_score():
    X, y = _moons_with_noise()
    X_dup = np.vstack([X, np.repeat(X[:1], 10, axis=0)])
    labels = np.r_[y, np.full(10, y[0])]
    assert np.isfinite(cd.disco_score(X_dup, labels))


def test_dc_dist_cached_per_matrix():
    X, y = _moons_with_noise()
    cd._cache.clear()
    cd.disco_score(X, y)
    cd.disco_score(X, np.where(y < 0, -1, 0))
    assert len(cd._cache) == 1


def test_large_inputs_use_a_fixed_subsample(monkeypatch):
    monkeypatch.setattr(cd, 'DISCO_SUBSAMPLE_SIZE', 300)
    monkeypatch.setattr(cd, 'disco_subsample_index',
                        lambda n, size=300: None if n <= size else np.sort(
                            np.random.RandomState(0).choice(n, size, replace=False)))
    cd._cache.clear()
    rng = np.random.RandomState(1)
    X = np.vstack([rng.normal(0, 0.3, (400, 2)), rng.normal(5, 0.3, (400, 2))])
    labels = np.r_[np.zeros(400, int), np.ones(400, int)]
    rows, kappa, dc = cd._disco_inputs(X, cd.DISCO_MIN_POINTS)
    assert len(rows) == 300 and dc.shape == (300, 300) and len(kappa) == 300
    assert cd.disco_score(X, labels) > 0.5
