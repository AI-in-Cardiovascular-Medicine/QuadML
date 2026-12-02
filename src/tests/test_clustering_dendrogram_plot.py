# -*- coding: utf-8 -*-
"""Agglomerative dendrogram pipeline plot."""
from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib.figure import Figure
from sklearn.datasets import make_blobs

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import (  # noqa: E402
    clustering_plot_available_for_model,
    clustering_plot_button_specs_for_model,
    _draw_clustering_plot_on_figure,
)
from clustering_visualization import (  # noqa: E402
    agglomerative_linkage_matrix,
    dendrogram_color_threshold,
)


def test_agglomerative_linkage_matrix():
    X, _ = make_blobs(n_samples=60, centers=3, cluster_std=0.5, random_state=0)
    bundle = agglomerative_linkage_matrix(X, linkage_method='ward')
    assert bundle is not None
    assert bundle['Z'].shape[0] == bundle['n_used'] - 1
    thresh = dendrogram_color_threshold(bundle['Z'], 3)
    assert thresh is not None and np.isfinite(thresh)


def test_draw_dendrogram_plot():
    X, _ = make_blobs(n_samples=50, centers=2, cluster_std=0.45, random_state=1)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'dendrogram_plot',
        labels=np.zeros(len(X), dtype=int),
        X_transformed=X,
        model_name='Agglomerative Clustering',
        best_params={'n_clusters': 2, 'linkage': 'ward'},
        title_base='Agglomerative',
    )
    assert ok is True


def test_dendrogram_gated_to_agglomerative():
    assert clustering_plot_available_for_model(
        'dendrogram_plot', 'Agglomerative Clustering',
    )
    assert not clustering_plot_available_for_model('dendrogram_plot', 'Genie')
    assert not clustering_plot_available_for_model('dendrogram_plot', 'K-Means')
    agg = {s[1] for s in clustering_plot_button_specs_for_model('Agglomerative Clustering')}
    assert 'dendrogram_plot' in agg
    genie = {s[1] for s in clustering_plot_button_specs_for_model('Genie')}
    assert 'dendrogram_plot' not in genie
