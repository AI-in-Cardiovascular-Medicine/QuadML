# -*- coding: utf-8 -*-
"""Core/Border/Noise roles use the overridden eps / min_cluster_size together with
the override labels, so the plot does not mix two clusterings."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.cluster import DBSCAN  # noqa: E402
from sklearn.datasets import make_blobs  # noqa: E402

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import clustering_pipeline_visualization as cpv  # noqa: E402


def _draw_and_capture(monkeypatch, style):
    X, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.6, random_state=0)
    base = DBSCAN(eps=0.5, min_samples=5).fit(X)
    inputs = {
        'labels': base.labels_,
        'X_transformed': X,
        'model_name': 'DBSCAN',
        'best_params': {'clustering_model__eps': 0.5, 'clustering_model__min_samples': 5},
    }
    monkeypatch.setattr(cpv, 'load_clustering_plot_inputs', lambda *a, **k: inputs)
    seen = {}
    real = cpv.compute_density_role_labels

    def _spy(X_, labels_, model_name, params=None):
        roles = real(X_, labels_, model_name, params)
        seen.update(labels=np.asarray(labels_), roles=roles)
        return roles

    monkeypatch.setattr(cpv, 'compute_density_role_labels', _spy)
    fig = plt.figure()
    try:
        assert cpv.draw_live_clustering_plot(fig, {}, '', 'density_roles_scatter', style=style)
    finally:
        plt.close(fig)
    return X, seen


def test_roles_follow_overridden_eps(monkeypatch):
    X, seen = _draw_and_capture(monkeypatch, {'override_param_value': 0.35})
    ref = DBSCAN(eps=0.35, min_samples=5).fit(X)
    assert np.array_equal(seen['labels'], ref.labels_)
    core = np.zeros(len(X), dtype=bool)
    core[ref.core_sample_indices_] = True
    assert np.array_equal(seen['roles'] == 'Core', core)


def test_roles_without_override_use_saved_params(monkeypatch):
    X, seen = _draw_and_capture(monkeypatch, None)
    ref = DBSCAN(eps=0.5, min_samples=5).fit(X)
    core = np.zeros(len(X), dtype=bool)
    core[ref.core_sample_indices_] = True
    assert np.array_equal(seen['roles'] == 'Core', core)
