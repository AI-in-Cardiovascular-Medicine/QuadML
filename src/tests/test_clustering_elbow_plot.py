# -*- coding: utf-8 -*-
"""Elbow plot highlights the pipeline's selected cluster count."""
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
    _draw_clustering_plot_on_figure,
    selected_partition_k,
)


def test_selected_partition_k_reads_params():
    assert selected_partition_k({'n_clusters': 4}) == 4
    assert selected_partition_k({'clustering_model__n_clusters': 5}) == 5
    assert selected_partition_k({'n_components': 3}) == 3
    assert selected_partition_k({'clustering_model__n_components': 6}) == 6
    assert selected_partition_k({'n_clusters': 'bad'}) is None
    assert selected_partition_k({}) is None


def test_draw_elbow_plot_marks_selected_k_for_gmm():
    X, _ = make_blobs(n_samples=70, centers=3, cluster_std=0.5, random_state=2)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'elbow_plot',
        labels=np.zeros(len(X), dtype=int),
        X_transformed=X,
        model_name='Gaussian Mixture Model',
        best_params={'n_components': 4, 'covariance_type': 'full'},
        title_base='GMM',
    )
    assert ok is True
    ax = fig.axes[0]
    _, labels = ax.get_legend_handles_labels()
    assert any('Selected k=4' in label for label in labels)


def test_draw_elbow_plot_marks_selected_k():
    X, _ = make_blobs(n_samples=70, centers=3, cluster_std=0.5, random_state=1)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'elbow_plot',
        labels=np.zeros(len(X), dtype=int),
        X_transformed=X,
        model_name='K-Means',
        best_params={'n_clusters': 4},
        title_base='K-Means',
    )
    assert ok is True
    ax = fig.axes[0]
    _, labels = ax.get_legend_handles_labels()
    assert any('Selected k=4' in label for label in labels)
    assert any(
        getattr(c, 'get_paths', lambda: [])() and c.get_label() == 'Selected k=4'
        for c in ax.collections
    )


def test_elbow_plot_log_scale_toggle():
    from clustering_pipeline_visualization import clustering_plot_supports_log_scale

    assert clustering_plot_supports_log_scale('elbow_plot')
    assert not clustering_plot_supports_log_scale('silhouette_knife')
    X, _ = make_blobs(n_samples=70, centers=3, cluster_std=0.5, random_state=1)
    scales = {}
    for log_scale in (False, True):
        fig = Figure()
        _draw_clustering_plot_on_figure(
            fig,
            'elbow_plot',
            labels=np.zeros(len(X), dtype=int),
            X_transformed=X,
            model_name='K-Means',
            best_params={'n_clusters': 3},
            title_base='K-Means',
            style={'log_scale': log_scale},
        )
        scales[log_scale] = fig.axes[0].get_yscale()
    assert scales == {False: 'linear', True: 'log'}
