# -*- coding: utf-8 -*-
"""
Per-instance clustering plots (scatter, cluster sizes, profile heatmap, ...)
can be recomputed live for an alternate k / density parameter, refitting
only the final clustering step on the already-transformed feature matrix.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import (  # noqa: E402
    _override_labels_for_style,
    clustering_override_param_bounds,
    clustering_override_param_name,
    clustering_plot_supports_param_override,
    distinct_override_param_values,
    draw_live_clustering_plot,
    init_clustering_param_override_style_state,
    load_clustering_plot_inputs,
    refit_clustering_labels_for_override,
)


def test_supports_param_override_gating():
    assert clustering_plot_supports_param_override('cluster_sizes', 'K-Means') is True
    assert clustering_plot_supports_param_override('cluster_sizes', 'DBSCAN') is True
    assert clustering_plot_supports_param_override('cluster_sizes', 'HDBSCAN') is True
    assert clustering_plot_supports_param_override('elbow_plot', 'K-Means') is False
    assert clustering_plot_supports_param_override('kdistance_graph', 'DBSCAN') is False
    assert clustering_plot_supports_param_override('cluster_sizes', 'OPTICS') is True


def test_override_param_name_per_model():
    assert clustering_override_param_name('K-Means') == 'n_clusters'
    assert clustering_override_param_name('Gaussian Mixture Model') == 'n_components'
    assert clustering_override_param_name('DBSCAN') == 'eps'
    assert clustering_override_param_name('OPTICS') == 'xi'
    assert clustering_override_param_name('HDBSCAN') == 'min_cluster_size'
    assert clustering_override_param_name('unknown') == ''


def test_override_param_bounds_include_the_chosen_value():
    lo, hi, default, is_float = clustering_override_param_bounds(
        'K-Means', 200, {'n_clusters': 25},
    )
    assert lo <= 25 <= hi
    assert default == 25
    assert is_float is False

    lo, hi, default, is_float = clustering_override_param_bounds(
        'DBSCAN', 200, {'eps': 0.5},
    )
    assert lo < 0.5 < hi
    assert is_float is True


def test_refit_clustering_labels_for_override_changes_cluster_count():
    X, _ = make_blobs(n_samples=200, centers=6, cluster_std=0.5, random_state=0)
    labels = refit_clustering_labels_for_override(X, 'K-Means', {'n_clusters': 6}, 3)
    assert labels is not None
    assert len(np.unique(labels)) == 3


def test_refit_optics_and_spectral_overrides_match_full_refit():
    """OPTICS/Spectral overrides use a graph/matrix-reuse fast path that must
    stay bit-identical to a from-scratch fit at the same hyperparameters."""
    from sklearn.cluster import OPTICS
    from spectral_scaled_gamma import ScaledGammaSpectralClustering

    X, _ = make_blobs(n_samples=250, centers=5, cluster_std=0.5, random_state=0)

    fast = refit_clustering_labels_for_override(X, 'OPTICS', {'min_samples': 5, 'metric': 'euclidean'}, 0.08)
    naive = OPTICS(min_samples=5, xi=0.08, metric='euclidean', cluster_method='xi').fit(X)
    assert np.array_equal(fast, naive.labels_)

    fast_sc = refit_clustering_labels_for_override(
        X, 'Spectral Clustering', {'affinity': 'rbf', 'gamma': 0.5, 'n_neighbors': 10}, 5,
    )
    naive_sc = ScaledGammaSpectralClustering(
        n_clusters=5, affinity='rbf', gamma=0.5, random_state=42, assign_labels='kmeans',
    ).fit(X)
    assert np.array_equal(fast_sc, naive_sc.labels_)


def test_distinct_override_param_values_collapses_flat_regions():
    """A slider should only stop where the clustering result actually changes."""
    X, _ = make_blobs(n_samples=300, centers=5, cluster_std=0.4, random_state=0)
    values = distinct_override_param_values(
        X, 'K-Means', {'n_clusters': 5}, lo=2, hi=10, is_float=False,
    )
    assert values == sorted(set(values))
    assert min(values) >= 2 and max(values) <= 10
    assert len(values) <= 9

    # HDBSCAN's min_cluster_size is often flat across most of a raw range;
    # the distinct list must be much shorter than a dense probe of it.
    hdb_values = distinct_override_param_values(
        X, 'HDBSCAN', {'min_cluster_size': 5, 'min_samples': 5}, lo=2, hi=150, is_float=False,
    )
    assert len(hdb_values) < 40


def test_distinct_override_param_values_spans_every_k_uncollapsed():
    """n_clusters always changes the result by definition; unlike density
    parameters, it must never be subsampled/collapsed, even over a wide range."""
    X, _ = make_blobs(n_samples=300, centers=5, cluster_std=0.4, random_state=0)
    values = distinct_override_param_values(
        X, 'K-Means', {'n_clusters': 5}, lo=2, hi=80, is_float=False,
    )
    assert values == [float(v) for v in range(2, 81)]

    values_spectral = distinct_override_param_values(
        X, 'Spectral Clustering', {'n_clusters': 5}, lo=2, hi=60, is_float=False,
    )
    assert values_spectral == [float(v) for v in range(2, 61)]


def test_override_labels_for_style_noop_when_value_unchanged():
    inputs = {'model_name': 'K-Means', 'best_params': {'n_clusters': 5}, 'X_transformed': np.zeros((10, 2))}
    assert _override_labels_for_style(inputs, None) is None
    assert _override_labels_for_style(inputs, {}) is None
    assert _override_labels_for_style(inputs, {'override_param_value': 5}) is None


@pytest.fixture(scope='module')
def real_kmeans_result():
    """A real search output folder with one saved K-Means (k=6) combo."""
    import search_clustering as SC

    X, _ = make_blobs(n_samples=300, centers=6, cluster_std=0.5, random_state=0)
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])
    tmpdir = tempfile.mkdtemp()
    df.to_csv(os.path.join(tmpdir, 'final_file.csv'), index=False)
    SC.SearchMethodClustering(
        output_folder=tmpdir,
        imputation_methods=[('mean', 'Simple Imputation', {})],
        scaling_methods=[('Standard Scaler', {})],
        feature_selection_algorithms=[('None', {})],
        clustering_models_to_use={'K-Means': {}},
        search_budget_profile='Fast',
        global_cluster_count_config={'mode': 'fixed', 'fixed_value': 6},
    )
    results_csv = os.path.join(tmpdir, 'Final_Results.csv')
    row = pd.read_csv(results_csv).iloc[0].to_dict()
    return row, tmpdir


def test_end_to_end_override_refits_real_saved_result(real_kmeans_result):
    row, results_root = real_kmeans_result
    inputs = load_clustering_plot_inputs(row, results_root)
    assert inputs is not None
    assert len(np.unique(inputs['labels'])) == 6

    alt_labels = _override_labels_for_style(inputs, {'override_param_value': 3})
    assert alt_labels is not None
    assert len(np.unique(alt_labels)) == 3

    same_labels = _override_labels_for_style(inputs, {'override_param_value': 6})
    assert same_labels is None


def test_end_to_end_style_state_and_live_draw(real_kmeans_result):
    row, results_root = real_kmeans_result
    style_state = {}
    init_clustering_param_override_style_state(style_state, row, results_root, 'cluster_sizes')
    assert style_state['override_param_name'] == 'n_clusters'
    values = style_state['override_param_values']
    assert min(values) <= 6 <= max(values)
    assert style_state['override_param_is_float'] is False
    assert style_state['override_param_default'] == 6.0

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure

    fig = Figure()
    ok = draw_live_clustering_plot(
        fig, row, results_root, 'cluster_sizes', style={'override_param_value': 3},
    )
    assert ok is True

    fig2 = Figure()
    ok2 = draw_live_clustering_plot(
        fig2, row, results_root, 'cluster_profile_heatmap', style={'override_param_value': 3},
    )
    assert ok2 is True


def test_no_override_keys_for_diagnostic_curve_plots(real_kmeans_result):
    row, results_root = real_kmeans_result
    style_state = {}
    init_clustering_param_override_style_state(style_state, row, results_root, 'elbow_plot')
    assert 'override_param_name' not in style_state
