# -*- coding: utf-8 -*-
"""Algorithm-specific clustering pipeline plot button visibility."""
from __future__ import annotations

import os
import sys

import pytest

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import (  # noqa: E402
    clustering_plot_available_for_model,
    clustering_plot_button_specs_for_model,
    clustering_plot_button_specs_for_models,
    compare_plot_button_specs,
)


PARTITION_CATS = {
    'elbow_plot',
    'calinski_harabasz_plot',
    'davies_bouldin_plot',
}
DENSITY_CATS = {'kdistance_graph', 'density_param_dependence', 'density_roles_scatter'}


@pytest.mark.parametrize(
    'model',
    [
        'K-Means',
        'Gaussian Mixture Model',
        'Agglomerative Clustering',
        'Genie',
        'Spectral Clustering',
        'Birch',
    ],
)
def test_partition_models_show_vs_k_plots(model):
    cats = {spec[1] for spec in clustering_plot_button_specs_for_model(model)}
    assert PARTITION_CATS.issubset(cats)
    assert 'kdistance_graph' not in cats
    assert 'density_param_dependence' not in cats
    assert 'density_roles_scatter' not in cats
    assert 'optics_reachability' not in cats
    if model == 'Gaussian Mixture Model':
        assert 'gmm_bic_aic_plot' in cats
    else:
        assert 'gmm_bic_aic_plot' not in cats
    if model == 'Agglomerative Clustering':
        assert 'dendrogram_plot' in cats
    else:
        assert 'dendrogram_plot' not in cats


@pytest.mark.parametrize('model', ['DBSCAN', 'OPTICS', 'HDBSCAN'])
def test_density_models_hide_partition_plots(model):
    cats = {spec[1] for spec in clustering_plot_button_specs_for_model(model)}
    assert PARTITION_CATS.isdisjoint(cats)
    assert 'density_param_dependence' in cats
    assert 'density_roles_scatter' in cats
    assert 'pca_cluster_scatter' in cats
    assert 'cluster_sizes' in cats
    # HDBSCAN has no eps: condensed tree instead of the k-distance graph.
    assert ('kdistance_graph' in cats) is (model != 'HDBSCAN')
    assert ('hdbscan_condensed_tree' in cats) is (model == 'HDBSCAN')
    if model == 'OPTICS':
        assert 'optics_reachability' in cats
    else:
        assert 'optics_reachability' not in cats


def test_mixed_models_use_intersection():
    cats = {
        spec[1]
        for spec in clustering_plot_button_specs_for_models(['K-Means', 'DBSCAN'])
    }
    assert PARTITION_CATS.isdisjoint(cats)
    assert 'kdistance_graph' not in cats
    assert 'density_roles_scatter' not in cats
    assert 'optics_reachability' not in cats
    assert 'pca_cluster_scatter' in cats


def test_empty_models_returns_full_catalogue():
    full = clustering_plot_button_specs_for_models(None)
    assert len(full) > 10
    assert any(spec[1] == 'calinski_harabasz_plot' for spec in full)
    assert any(spec[1] == 'kdistance_graph' for spec in full)
    assert any(spec[1] == 'density_param_dependence' for spec in full)
    assert any(spec[1] == 'density_roles_scatter' for spec in full)
    assert any(spec[1] == 'optics_reachability' for spec in full)
    assert any(spec[1] == 'gmm_bic_aic_plot' for spec in full)
    assert any(spec[1] == 'dendrogram_plot' for spec in full)


def test_compare_specs_exclude_box_violin_and_filter_models():
    specs = compare_plot_button_specs(['DBSCAN'])
    cats = {spec[1] for spec in specs}
    assert 'feature_boxplot' not in cats
    assert 'feature_violin' not in cats
    assert 'calinski_harabasz_plot' not in cats
    assert 'kdistance_graph' in cats
    assert 'density_param_dependence' in cats
    assert 'density_roles_scatter' in cats
    assert 'optics_reachability' not in cats


def test_availability_helper():
    assert clustering_plot_available_for_model('calinski_harabasz_plot', 'DBSCAN') is False
    assert clustering_plot_available_for_model('calinski_harabasz_plot', 'K-Means') is True
    assert clustering_plot_available_for_model('kdistance_graph', 'DBSCAN') is True
    assert clustering_plot_available_for_model('kdistance_graph', 'K-Means') is False
    assert clustering_plot_available_for_model('density_param_dependence', 'HDBSCAN') is True
    assert clustering_plot_available_for_model('density_param_dependence', 'K-Means') is False
    assert clustering_plot_available_for_model('density_roles_scatter', 'DBSCAN') is True
    assert clustering_plot_available_for_model('optics_reachability', 'OPTICS') is True
    assert clustering_plot_available_for_model('optics_reachability', 'DBSCAN') is False
    assert clustering_plot_available_for_model('gmm_bic_aic_plot', 'Gaussian Mixture Model') is True
    assert clustering_plot_available_for_model('gmm_bic_aic_plot', 'K-Means') is False
    assert clustering_plot_available_for_model('dendrogram_plot', 'Agglomerative Clustering') is True
    assert clustering_plot_available_for_model('dendrogram_plot', 'Genie') is False
    assert clustering_plot_available_for_model('pca_cluster_scatter', 'DBSCAN') is True


def test_hdbscan_condensed_tree_selected_branches_match_labels():
    import numpy as np
    from matplotlib.figure import Figure
    from sklearn.datasets import make_blobs
    from clustering_pipeline_visualization import _draw_clustering_plot_on_figure, hdbscan_condensed_tree

    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.4, random_state=0)
    params = {'min_cluster_size': 15, 'min_samples': None, 'cluster_selection_method': 'eom'}
    tree, node_labels = hdbscan_condensed_tree(X, params)
    assert sorted(node_labels.values()) == [0, 1, 2]
    from sklearn.cluster import HDBSCAN
    labels = HDBSCAN(min_cluster_size=15).fit_predict(X)
    fig = Figure()
    assert _draw_clustering_plot_on_figure(
        fig, 'hdbscan_condensed_tree', labels=labels, X_transformed=X,
        model_name='HDBSCAN', best_params=params, title_base='HDBSCAN',
    ) is True
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert legend == ['C1', 'C2', 'C3']
