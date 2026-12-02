# -*- coding: utf-8 -*-
"""
k-dependence plots use the real selected algorithm (not a K-Means proxy) and
always include the actually-selected k; density-based models get an
analogous eps/xi/min_cluster_size dependence plot, and the k-distance graph
marks the actually-used eps.
"""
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

from clustering_visualization import (  # noqa: E402
    default_k_sweep_range,
    density_param_scores,
    is_degenerate_density_labels,
    partition_model_scores_vs_k,
)
from clustering_pipeline_visualization import _draw_clustering_plot_on_figure  # noqa: E402


def _blobs(n_samples=200, centers=5, seed=0):
    X, _ = make_blobs(n_samples=n_samples, centers=centers, cluster_std=0.5, random_state=seed)
    return X


def test_partition_model_scores_vs_k_uses_real_algorithm():
    X = _blobs()
    for model, params in (
        ('Agglomerative Clustering', {'linkage': 'ward'}),
        ('Genie', {'gini_threshold': 0.3}),
        ('Gaussian Mixture Model', {'covariance_type': 'full'}),
        ('Spectral Clustering', {'affinity': 'rbf', 'gamma': 1.0, 'n_neighbors': 10}),
        ('Birch', {'threshold': 0.5}),
    ):
        bundle = partition_model_scores_vs_k(X, model, params, k_values=(2, 3, 4, 5, 6))
        assert len(bundle['ks']) >= 2, model
        for key in ('inertia', 'calinski_harabasz', 'davies_bouldin'):
            assert len(bundle['scores'][key]) == len(bundle['ks']), (model, key)
            assert all(np.isfinite(v) for v in bundle['scores'][key]), (model, key)


def test_partition_model_scores_vs_k_unknown_model_is_empty():
    bundle = partition_model_scores_vs_k(_blobs(), 'DBSCAN', {})
    assert bundle['ks'] == []


def test_default_k_sweep_range_always_includes_chosen_k():
    # Curated K-Means range tops out well below 25; chosen_k must still appear.
    widened = default_k_sweep_range('K-Means', n_samples=200, chosen_k=25)
    assert 25 in widened
    assert min(widened) >= 2

    narrow = default_k_sweep_range('Birch', n_samples=200, chosen_k=None)
    assert min(narrow) >= 2


def test_elbow_plot_highlights_k_outside_curated_range():
    X = _blobs(n_samples=200, centers=8, seed=3)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'elbow_plot',
        labels=np.zeros(len(X), dtype=int),
        X_transformed=X,
        model_name='Agglomerative Clustering',
        best_params={'n_clusters': 20, 'linkage': 'ward'},
        title_base='Agglomerative Clustering',
    )
    assert ok is True
    ax = fig.axes[0]
    _, labels = ax.get_legend_handles_labels()
    assert any('Selected k=20' in label for label in labels)


def test_density_param_scores_for_each_density_model():
    X = _blobs(n_samples=250, centers=4, seed=1)
    for model, params in (
        ('DBSCAN', {'min_samples': 5}),
        ('OPTICS', {'min_samples': 5}),
        ('HDBSCAN', {'min_samples': 5}),
    ):
        curves = density_param_scores(X, model, params)
        assert len(curves['values']) >= 2, model
        assert len(curves['silhouette']) == len(curves['values'])
        assert len(curves['noise_fraction']) == len(curves['values'])
        assert all(0.0 <= v <= 1.0 for v in curves['noise_fraction'])


def test_density_param_scores_non_density_model_is_empty():
    curves = density_param_scores(_blobs(), 'K-Means', {})
    assert curves['values'] == []


def test_kdistance_graph_marks_selected_eps_for_dbscan_only():
    X = _blobs(n_samples=150, centers=3, seed=2)
    labels = np.zeros(len(X), dtype=int)

    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, 'kdistance_graph', labels=labels, X_transformed=X,
        model_name='DBSCAN', best_params={'eps': 0.55, 'min_samples': 5},
        min_samples=5, title_base='DBSCAN',
    )
    assert ok is True
    _, leg_labels = fig.axes[0].get_legend_handles_labels()
    assert any('Selected eps=0.55' in label for label in leg_labels)

    fig2 = Figure()
    ok2 = _draw_clustering_plot_on_figure(
        fig2, 'kdistance_graph', labels=labels, X_transformed=X,
        model_name='OPTICS', best_params={'min_samples': 5, 'xi': 0.05},
        min_samples=5, title_base='OPTICS',
    )
    assert ok2 is True
    _, leg_labels2 = fig2.axes[0].get_legend_handles_labels()
    assert not any('Selected eps' in label for label in leg_labels2)


def test_kdistance_graph_available_for_hdbscan_with_updated_message():
    X = _blobs(n_samples=60, centers=2, seed=4)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, 'kdistance_graph', labels=np.zeros(len(X), dtype=int), X_transformed=X,
        model_name='HDBSCAN', best_params={'min_samples': 5}, min_samples=5,
        title_base='HDBSCAN',
    )
    assert ok is True

    fig2 = Figure()
    ok2 = _draw_clustering_plot_on_figure(
        fig2, 'kdistance_graph', labels=np.zeros(len(X), dtype=int), X_transformed=X,
        model_name='K-Means', best_params={'n_clusters': 3}, min_samples=5,
        title_base='K-Means',
    )
    assert ok2 is True
    text = fig2.axes[0].texts[0].get_text()
    assert 'HDBSCAN' in text


def test_density_param_dependence_plot_draws_and_marks_used_value():
    X = _blobs(n_samples=200, centers=4, seed=5)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, 'density_param_dependence', labels=np.zeros(len(X), dtype=int),
        X_transformed=X, model_name='HDBSCAN',
        best_params={'min_samples': 5, 'min_cluster_size': 10},
        title_base='HDBSCAN',
    )
    assert ok is True
    ax = fig.axes[0]
    _, leg_labels = ax.get_legend_handles_labels()
    assert any('Silhouette Score' in label for label in leg_labels)
    assert any('Noise fraction' in label for label in leg_labels)


def test_density_param_dependence_not_applicable_for_partition_model():
    X = _blobs(n_samples=60, centers=2, seed=6)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, 'density_param_dependence', labels=np.zeros(len(X), dtype=int),
        X_transformed=X, model_name='K-Means', best_params={'n_clusters': 3},
        title_base='K-Means',
    )
    assert ok is True
    text = fig.axes[0].texts[0].get_text()
    assert 'density-based models only' in text


def test_is_degenerate_density_labels_flags_mostly_noise_and_too_many_clusters():
    n = 200
    all_noise = np.full(n, -1)
    assert is_degenerate_density_labels(all_noise, n) is True

    mostly_noise = np.array([-1] * 180 + [0] * 20)
    assert is_degenerate_density_labels(mostly_noise, n) is True

    too_many_clusters = np.arange(n)  # every point its own cluster
    assert is_degenerate_density_labels(too_many_clusters, n) is True

    sane = np.array([0] * 100 + [1] * 100)
    assert is_degenerate_density_labels(sane, n) is False


def test_density_param_scores_excludes_degenerate_eps_range():
    """DBSCAN eps must not span into all-noise / too-many-clusters territory."""
    X = _blobs(n_samples=400, centers=6, seed=7)
    curves = density_param_scores(X, 'DBSCAN', {'min_samples': 5})
    assert len(curves['values']) >= 2
    for noise_frac in curves['noise_fraction']:
        assert noise_frac < 0.5


def test_kdistance_graph_hdbscan_uses_min_cluster_size_and_marks_noise():
    X = _blobs(n_samples=80, centers=2, seed=4)
    labels = np.zeros(len(X), dtype=int)
    labels[:7] = -1
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, 'kdistance_graph', labels=labels, X_transformed=X,
        model_name='HDBSCAN', best_params={'min_cluster_size': 16, 'min_samples': None},
        min_samples=5, title_base='HDBSCAN',
    )
    assert ok is True
    ax = fig.axes[0]
    assert 'min_samples=16' in ax.get_title()
    leg_labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert 'Noise points (7)' in leg_labels and 'Clustered points (73)' in leg_labels


def test_density_roles_scatter_uses_clustering_space_not_pca():
    import pandas as pd

    X = _blobs(n_samples=80, centers=2, seed=4)
    df = pd.DataFrame(X, columns=['width', 'height'])
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, 'density_roles_scatter', labels=np.zeros(len(X), dtype=int), X_transformed=X,
        X_transformed_df=df, model_name='DBSCAN', best_params={'eps': 0.5, 'min_samples': 5},
        title_base='DBSCAN',
    )
    assert ok is True
    ax = fig.axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('width', 'height')
    xs = np.concatenate([c.get_offsets()[:, 0] for c in ax.collections])
    assert np.isclose(xs.min(), X[:, 0].min()) and np.isclose(xs.max(), X[:, 0].max())
