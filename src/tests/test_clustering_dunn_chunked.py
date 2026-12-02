# -*- coding: utf-8 -*-
"""Dunn index computed in chunks (same value) and skipped for search candidates."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.metrics import pairwise_distances

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_metrics import compute_dunn_index, compute_internal_metrics  # noqa: E402


def _dunn_full_matrix(X, labels):
    keep = labels >= 0
    X, labels = X[keep], labels[keep]
    D = pairwise_distances(X)
    same = labels[:, None] == labels[None, :]
    return D[~same].min() / D[same].max()


def test_chunked_dunn_matches_full_matrix():
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(c, 1.0, size=(300, 4)) for c in (0, 5, 10)])
    labels = np.repeat([0, 1, 2], 300)
    labels[:10] = -1  # noise is excluded
    assert compute_dunn_index(X, labels) == np.float64(_dunn_full_matrix(X, labels)).item()


def test_dunn_skipped_when_not_requested():
    rng = np.random.RandomState(1)
    X = np.vstack([rng.normal(c, 1.0, size=(50, 2)) for c in (0, 6)])
    labels = np.repeat([0, 1], 50)
    assert np.isfinite(compute_internal_metrics(X, labels, model_name='K-Means')['Dunn Index'])
    skipped = compute_internal_metrics(X, labels, model_name='K-Means', include_dunn=False)
    assert np.isnan(skipped.get('Dunn Index', np.nan))


def test_optics_core_border_not_reported():
    # With unlimited max_eps every OPTICS core distance is finite, so every
    # clustered point would be Core (Border always 0); roles are not reported.
    from sklearn.cluster import DBSCAN, OPTICS

    from clustering_metrics import compute_density_point_roles
    from clustering_pipeline_visualization import compute_density_role_labels

    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(c, 0.5, size=(80, 2)) for c in (0, 5)] + [rng.uniform(-3, 8, (10, 2))])
    optics = OPTICS(min_samples=5).fit(X)
    roles = compute_density_point_roles(optics.labels_, optics, model_name='OPTICS')
    assert np.isnan(roles['Core Points']) and np.isnan(roles['Border Points'])
    assert roles['Noise Points'] == int((optics.labels_ < 0).sum())
    plot_roles = compute_density_role_labels(X, optics.labels_, 'OPTICS', {})
    assert set(plot_roles) <= {'Clustered', 'Noise'}

    dbscan = DBSCAN(eps=0.6, min_samples=5).fit(X)
    roles = compute_density_point_roles(dbscan.labels_, dbscan, model_name='DBSCAN')
    assert roles['Core Points'] == len(dbscan.core_sample_indices_)
