# -*- coding: utf-8 -*-
"""Clustering-space component scatter with axis selection."""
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
    _clustering_plot_transformed_matrix,
    _draw_clustering_plot_on_figure,
    clustering_component_axis_labels,
    clustering_component_scatter_coords,
    clustering_component_space_kind,
    clustering_plot_supports_component_axes,
    clustering_transformed_dataframe,
    init_clustering_component_style_state,
    resolve_component_axis_indices,
)


def test_clustering_plot_transformed_matrix_prefers_dataframe():
    df = pd.DataFrame([[1.0, 2.0]], columns=['PC1', 'PC2'])
    arr = np.array([[9.0, 8.0]])
    assert _clustering_plot_transformed_matrix(df, arr) is df
    assert np.array_equal(
        _clustering_plot_transformed_matrix(None, arr),
        arr,
    )


def test_component_space_kind():
    assert clustering_component_space_kind('Principal Component Analysis') == 'pca'
    assert clustering_component_space_kind('Independent Component Analysis') == 'ica'
    assert clustering_component_space_kind('None') == 'features'


def test_component_axis_labels():
    assert clustering_component_axis_labels('Principal Component Analysis', 3) == ['PC1', 'PC2', 'PC3']
    assert clustering_component_axis_labels('Independent Component Analysis', 2) == ['IC1', 'IC2']


def test_transformed_dataframe_relabels_pca_columns():
    df = pd.DataFrame(np.random.randn(10, 4), columns=[f'feature_{i}' for i in range(4)])
    out = clustering_transformed_dataframe(df, 'Principal Component Analysis')
    assert list(out.columns) == ['PC1', 'PC2', 'PC3', 'PC4']


def test_scatter_coords_use_selected_components():
    X, _ = make_blobs(n_samples=40, centers=3, n_features=4, cluster_std=0.4, random_state=0)
    df = pd.DataFrame(X, columns=[f'col_{i}' for i in range(X.shape[1])])
    x, y, x_label, y_label, direct = clustering_component_scatter_coords(
        df,
        'Principal Component Analysis',
        x_idx=0,
        y_idx=2,
    )
    assert x_label == 'PC1'
    assert y_label == 'PC3'
    assert direct is True
    renamed = clustering_transformed_dataframe(df, 'Principal Component Analysis')
    np.testing.assert_allclose(x, renamed.iloc[:, 0].to_numpy())
    np.testing.assert_allclose(y, renamed.iloc[:, 2].to_numpy())


def test_resolve_component_axis_indices_avoids_duplicate():
    xi, yi = resolve_component_axis_indices(5, 2, 2)
    assert xi == 2
    assert yi != xi


def test_draw_component_scatter_with_axis_style():
    X, labels = make_blobs(n_samples=50, centers=2, n_features=3, cluster_std=0.45, random_state=1)
    df = pd.DataFrame(X[:, :3], columns=['PC1', 'PC2', 'PC3'])
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'pca_cluster_scatter',
        labels=labels,
        X_transformed=df.to_numpy(),
        X_transformed_df=df,
        feature_selection='Principal Component Analysis',
        title_base='K-Means',
        style={'component_x_idx': 1, 'component_y_idx': 2},
    )
    assert ok is True
    ax = fig.axes[0]
    assert ax.get_xlabel() == 'PC2'
    assert ax.get_ylabel() == 'PC3'


def test_component_axes_supported_only_for_component_scatter():
    assert clustering_plot_supports_component_axes('pca_cluster_scatter')
    assert not clustering_plot_supports_component_axes('tsne_cluster_scatter')


def test_init_component_style_state():
    style = {}
    init_clustering_component_style_state(style, None, None, 'pca_cluster_scatter')
    assert style['component_x_idx'] == 0
    assert style['component_y_idx'] == 1


def test_original_features_scatter_supports_component_axes():
    assert clustering_plot_supports_component_axes('original_features_scatter')


def test_draw_original_features_scatter_uses_raw_feature_names():
    X, labels = make_blobs(n_samples=50, centers=2, n_features=3, cluster_std=0.45, random_state=1)
    raw_df = pd.DataFrame(X, columns=['pixel_0', 'pixel_1', 'pixel_2'])
    dr_df = pd.DataFrame(X[:, :2], columns=['PC1', 'PC2'])
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'original_features_scatter',
        labels=labels,
        X_transformed=dr_df.to_numpy(),
        X_transformed_df=dr_df,
        X_features=raw_df,
        feature_selection='Principal Component Analysis',
        title_base='K-Means',
        style={'component_x_idx': 0, 'component_y_idx': 2},
    )
    assert ok is True
    ax = fig.axes[0]
    assert ax.get_xlabel() == 'pixel_0'
    assert ax.get_ylabel() == 'pixel_2'
    assert 'Original features' in ax.get_title()


def test_dr_components_scatter_not_applicable_without_dr():
    """When no DR was applied, Reduced Components must point at Original Features
    instead of silently falling back to plotting raw features itself."""
    X, labels = make_blobs(n_samples=40, centers=2, n_features=3, cluster_std=0.4, random_state=2)
    df = pd.DataFrame(X, columns=['f0', 'f1', 'f2'])
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'pca_cluster_scatter',
        labels=labels,
        X_transformed=df.to_numpy(),
        X_transformed_df=df,
        feature_selection='None',
        title_base='K-Means',
    )
    assert ok is True
    text = fig.axes[0].texts[0].get_text()
    assert 'No dimensionality reduction' in text
