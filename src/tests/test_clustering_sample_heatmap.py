# -*- coding: utf-8 -*-
"""Sample Clustered Heatmap (genomics-style samples x features)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.datasets import make_blobs

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import (  # noqa: E402
    CLUSTERING_PLOT_BUTTON_SPECS,
    CLUSTERING_PLOT_CATEGORY_TO_GROUP,
    _SIDE_BY_SIDE_COMPARE_EXCLUDE,
    _draw_clustering_plot_on_figure,
    build_sample_clustered_heatmap_data,
    compare_plot_button_specs,
    sample_heatmap_uses_row_dendrogram,
)


def test_sample_heatmap_registered_in_profiling_group():
    cats = {spec[1] for spec in CLUSTERING_PLOT_BUTTON_SPECS}
    assert 'sample_clustered_heatmap' in cats
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['sample_clustered_heatmap'] == 'Cluster Profiling'
    assert 'sample_clustered_heatmap' in _SIDE_BY_SIDE_COMPARE_EXCLUDE
    compare_cats = {spec[1] for spec in compare_plot_button_specs(['K-Means'])}
    assert 'sample_clustered_heatmap' not in compare_cats


def test_sample_heatmap_dendrogram_only_for_agglomerative():
    assert sample_heatmap_uses_row_dendrogram('Agglomerative Clustering')
    assert not sample_heatmap_uses_row_dendrogram('K-Means')
    assert not sample_heatmap_uses_row_dendrogram('Genie')
    assert not sample_heatmap_uses_row_dendrogram('DBSCAN')


def test_build_sample_heatmap_orders_by_cluster():
    X, labels = make_blobs(n_samples=60, centers=3, n_features=5, random_state=0)
    # Shuffle so order is not already by cluster.
    rng = np.random.RandomState(1)
    perm = rng.permutation(len(labels))
    X = X[perm]
    labels = labels[perm]
    bundle = build_sample_clustered_heatmap_data(
        X,
        labels,
        model_name='K-Means',
        max_samples=60,
        max_features=5,
    )
    assert bundle is not None
    assert bundle['use_dendrogram'] is False
    assert bundle['matrix'].shape == (60, 5)
    cluster_ids = np.asarray(bundle['row_cluster_ids'])
    # Non-decreasing when noise is absent.
    assert np.all(np.diff(cluster_ids) >= 0)


def test_build_sample_heatmap_caps_features_and_samples():
    X, labels = make_blobs(n_samples=200, centers=4, n_features=20, random_state=2)
    bundle = build_sample_clustered_heatmap_data(
        X,
        labels,
        model_name='K-Means',
        max_samples=50,
        max_features=8,
    )
    assert bundle is not None
    assert bundle['matrix'].shape[0] <= 50
    assert bundle['matrix'].shape[1] == 8
    assert any('samples' in n for n in bundle['notes'])
    assert any('features' in n for n in bundle['notes'])


def test_build_sample_heatmap_agglomerative_has_linkage():
    X, labels = make_blobs(n_samples=40, centers=2, n_features=4, random_state=3)
    bundle = build_sample_clustered_heatmap_data(
        X,
        labels,
        X_transformed=X,
        model_name='Agglomerative Clustering',
        best_params={'linkage': 'ward', 'n_clusters': 2},
        max_samples=40,
        max_features=4,
    )
    assert bundle is not None
    assert bundle['use_dendrogram'] is True
    assert bundle['Z'] is not None
    assert bundle['Z'].shape[0] == bundle['matrix'].shape[0] - 1

def test_build_sample_heatmap_excludes_cluster_column():
    # The benchmark column is removed upstream (load_clustering_plot_inputs; see
    # test_clustering_benchmark_not_plot_feature.py).
    X, labels = make_blobs(n_samples=40, centers=2, n_features=4, random_state=6)
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(4)])
    df['cluster'] = labels
    bundle = build_sample_clustered_heatmap_data(
        df,
        labels,
        model_name='K-Means',
        max_samples=40,
        max_features=10,
    )
    assert bundle is not None
    assert 'cluster' not in bundle['feature_names']
    assert bundle['matrix'].shape[1] == 4


def test_draw_sample_heatmap_orientation_features_on_y():
    X, labels = make_blobs(n_samples=30, centers=2, n_features=5, random_state=7)
    feature_names = [f'f{i}' for i in range(X.shape[1])]
    fig = Figure(figsize=(8, 6))
    ok = _draw_clustering_plot_on_figure(
        fig,
        'sample_clustered_heatmap',
        labels=labels,
        X_transformed=X,
        X_features=pd.DataFrame(X, columns=feature_names),
        model_name='K-Means',
        title_base='K-Means',
    )
    assert ok is True
    # Main heatmap: features as rows (labels on the right), clusters on x-axis.
    hm_axes = [ax for ax in fig.axes if ax.get_xlabel() == 'Clusters']
    assert hm_axes
    ax = hm_axes[0]
    assert ax.get_ylabel() == 'Features'
    assert ax.yaxis.get_ticks_position() in ('right', 'default')
    ylabels = [t.get_text() for t in ax.get_yticklabels()]
    assert set(ylabels) == set(feature_names)
    xticklabels = [t.get_text() for t in ax.get_xticklabels()]
    assert xticklabels
    assert all(lab.strip() for lab in xticklabels)


def test_draw_sample_heatmap_kmeans():
    X, labels = make_blobs(n_samples=45, centers=3, n_features=6, random_state=4)
    fig = Figure(figsize=(8, 6))
    ok = _draw_clustering_plot_on_figure(
        fig,
        'sample_clustered_heatmap',
        labels=labels,
        X_transformed=X,
        X_features=pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])]),
        model_name='K-Means',
        title_base='K-Means',
    )
    assert ok is True
    assert len(fig.axes) >= 2


def test_draw_sample_heatmap_agglomerative():
    X, labels = make_blobs(n_samples=35, centers=2, n_features=5, random_state=5)
    fig = Figure(figsize=(8, 6))
    ok = _draw_clustering_plot_on_figure(
        fig,
        'sample_clustered_heatmap',
        labels=labels,
        X_transformed=X,
        X_features=pd.DataFrame(X, columns=[f'g{i}' for i in range(X.shape[1])]),
        model_name='Agglomerative Clustering',
        best_params={'linkage': 'ward', 'n_clusters': 2},
        title_base='Agglomerative',
    )
    assert ok is True
    assert len(fig.axes) >= 2


def _feature_tree_colors(style):
    X, labels = make_blobs(n_samples=45, centers=3, n_features=9, random_state=4)
    fig = Figure(figsize=(8, 6))
    _draw_clustering_plot_on_figure(
        fig,
        'sample_clustered_heatmap',
        labels=labels,
        X_transformed=X,
        X_features=pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])]),
        model_name='K-Means',
        title_base='K-Means',
        style=style,
    )
    tree_ax = fig.axes[1]  # colour strip, then feature tree
    colors = set()
    for coll in tree_ax.collections:
        for rgba in coll.get_colors():
            colors.add(tuple(np.round(rgba[:3], 3)))
    return colors


def test_feature_tree_black_by_default():
    assert _feature_tree_colors(None) == {(0.0, 0.0, 0.0)}


def test_feature_tree_colors_avoid_cluster_palette():
    from matplotlib.colors import to_rgb
    from clustering_pipeline_visualization import (
        cluster_palette_color,
        clustering_plot_supports_feature_tree_color,
    )

    assert clustering_plot_supports_feature_tree_color('sample_clustered_heatmap')
    assert not clustering_plot_supports_feature_tree_color('elbow_plot')
    colors = _feature_tree_colors({'color_feature_tree': True}) - {(0.0, 0.0, 0.0)}
    assert len(colors) >= 2
    cluster_rgb = [np.asarray(to_rgb(cluster_palette_color(i))) for i in range(3)]
    for c in colors:
        assert all(np.linalg.norm(np.asarray(c) - a) >= 0.35 for a in cluster_rgb)


def _draw_kmeans_heatmap(style):
    X, labels = make_blobs(n_samples=45, centers=3, n_features=6, random_state=4)
    fig = Figure(figsize=(8, 6))
    _draw_clustering_plot_on_figure(
        fig,
        'sample_clustered_heatmap',
        labels=labels,
        X_transformed=X,
        X_features=pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])]),
        model_name='K-Means',
        title_base='K-Means',
        style=style,
    )
    return fig


def test_sample_heatmap_cluster_colors_and_palette_controls():
    from clustering_pipeline_visualization import (
        clustering_plot_color_mode,
        clustering_plot_supports_heatmap_palette,
        clustering_plot_supports_solo_cluster,
        sample_heatmap_palette_names,
    )

    assert clustering_plot_color_mode('sample_clustered_heatmap') == 'cluster'
    assert not clustering_plot_supports_solo_cluster('sample_clustered_heatmap')
    assert clustering_plot_supports_heatmap_palette('sample_clustered_heatmap')
    assert 'SHAP default' in sample_heatmap_palette_names()


def test_sample_heatmap_uses_custom_cluster_color():
    fig = _draw_kmeans_heatmap({'cluster_colors': {'C1': '#000000'}})
    strip = fig.axes[0].images[0].get_array()
    assert np.any(np.all(np.asarray(strip[0]) == 0.0, axis=1))


def test_sample_heatmap_palette_sets_colormap():
    from matplotlib.colors import to_hex

    hm = lambda fig: [ax for ax in fig.axes if ax.get_xlabel() == 'Clusters'][0].images[0]
    default = hm(_draw_kmeans_heatmap(None)).get_cmap()
    shap = hm(_draw_kmeans_heatmap({'heatmap_palette': 'SHAP default'})).get_cmap()
    assert default.name == 'vlag'
    assert to_hex(shap(1.0)) == '#ff0052' and to_hex(shap(0.0)) == '#1e88e5'
