# -*- coding: utf-8 -*-
"""Smoke tests for Calinski-Harabasz / Davies-Bouldin vs-k plots."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_visualization import kmeans_scores_vs_k, ClusteringPlots  # noqa: E402
from clustering_pipeline_visualization import (  # noqa: E402
    CLUSTERING_PLOT_BUTTON_SPECS,
    _OVERLAY_COMPARE_CATEGORIES,
    _PLOT_PREFIXES,
)


def test_kmeans_scores_vs_k_returns_curves():
    rng = np.random.RandomState(0)
    X = np.vstack([
        rng.normal(0, 0.4, size=(40, 2)),
        rng.normal(3, 0.4, size=(40, 2)),
        rng.normal(6, 0.4, size=(40, 2)),
    ])
    for score in ('inertia', 'calinski_harabasz', 'davies_bouldin'):
        ks, values = kmeans_scores_vs_k(X, score=score, k_values=(2, 3, 4))
        assert len(ks) >= 2
        assert len(ks) == len(values)
        assert all(np.isfinite(v) for v in values)


def test_kmeans_partition_scores_vs_k_shared_sweep():
    from clustering_visualization import kmeans_partition_scores_vs_k

    rng = np.random.RandomState(0)
    X = np.vstack([
        rng.normal(0, 0.4, size=(40, 2)),
        rng.normal(3, 0.4, size=(40, 2)),
        rng.normal(6, 0.4, size=(40, 2)),
    ])
    bundle = kmeans_partition_scores_vs_k(X, k_values=(2, 3, 4))
    assert len(bundle['ks']) >= 2
    for score in ('inertia', 'calinski_harabasz', 'davies_bouldin'):
        assert len(bundle['scores'][score]) == len(bundle['ks'])
        ks, values = kmeans_scores_vs_k(X, score=score, k_values=(2, 3, 4))
        assert ks == _finite_keys(bundle['ks'], bundle['scores'][score])
        assert values == _finite_vals(bundle['scores'][score])


def _finite_keys(ks, values):
    return [int(k) for k, v in zip(ks, values) if np.isfinite(v)]


def _finite_vals(values):
    return [float(v) for v in values if np.isfinite(v)]


def test_ch_db_button_specs_and_prefixes():
    cats = {spec[1] for spec in CLUSTERING_PLOT_BUTTON_SPECS}
    assert 'calinski_harabasz_plot' in cats
    assert 'davies_bouldin_plot' in cats
    assert 'all_pipeline_plots' not in cats
    assert 'calinski_harabasz_plot' in _PLOT_PREFIXES
    assert 'davies_bouldin_plot' in _PLOT_PREFIXES
    assert 'calinski_harabasz_plot' in _OVERLAY_COMPARE_CATEGORIES
    assert 'davies_bouldin_plot' in _OVERLAY_COMPARE_CATEGORIES


def test_plot_calinski_davies_save(tmp_path):
    rng = np.random.RandomState(1)
    X = rng.normal(size=(60, 3))
    plots = ClusteringPlots()
    plots.figsize = (4, 3)
    ch = plots.plot_calinski_harabasz(X, 'CH', str(tmp_path), file_tag='t1', k_values=(2, 3, 4))
    db = plots.plot_davies_bouldin(X, 'DB', str(tmp_path), file_tag='t1', k_values=(2, 3, 4))
    assert ch and ch.endswith('.png')
    assert db and db.endswith('.png')
