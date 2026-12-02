# -*- coding: utf-8 -*-
"""Density structure plots: core/border/noise + OPTICS reachability."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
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
    compute_density_role_labels,
    optics_reachability_series,
    _draw_clustering_plot_on_figure,
)
from clustering_results_format import (  # noqa: E402
    clustering_params_from_result_row,
    parse_best_parameters_string,
)


def test_parse_best_parameters_string():
    parsed = parse_best_parameters_string('eps=0.5; min_samples=10; metric=euclidean')
    assert parsed['eps'] == 0.5
    assert parsed['min_samples'] == 10
    assert parsed['metric'] == 'euclidean'
    assert parsed['clustering_model__eps'] == 0.5


def test_clustering_params_from_result_row_prefers_dict():
    row = {
        'best_params': {'clustering_model__eps': 0.7, 'clustering_model__min_samples': 5},
        'Best parameters': 'eps=0.1; min_samples=99',
    }
    params = clustering_params_from_result_row(row)
    assert params['eps'] == 0.7
    assert params['min_samples'] == 5


def test_density_roles_dbscan_blob():
    X, _ = make_blobs(n_samples=120, centers=2, cluster_std=0.35, random_state=0)
    # Approximate DBSCAN labels: dense blobs, a few far noise points.
    labels = np.zeros(len(X), dtype=int)
    labels[60:] = 1
    X = np.vstack([X, np.array([[20.0, 20.0], [21.0, 21.0]])])
    labels = np.concatenate([labels, np.array([-1, -1])])
    roles = compute_density_role_labels(
        X, labels, 'DBSCAN', {'eps': 1.0, 'min_samples': 5},
    )
    assert set(np.unique(roles)).issubset({'Core', 'Border', 'Noise'})
    assert np.any(roles == 'Noise')
    assert np.any(roles == 'Core')


def test_optics_reachability_series_runs():
    X, labels = make_blobs(n_samples=80, centers=3, cluster_std=0.4, random_state=1)
    series = optics_reachability_series(
        X, labels, {'min_samples': 5, 'xi': 0.05, 'min_cluster_size': 0.1},
    )
    assert series is not None
    assert len(series['x']) == len(series['reachability'])
    assert np.all(np.isfinite(series['reachability']))


def test_draw_density_roles_and_reachability():
    X, _ = make_blobs(n_samples=60, centers=2, cluster_std=0.4, random_state=2)
    labels = np.zeros(len(X), dtype=int)
    labels[30:] = 1
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'density_roles_scatter',
        labels=labels,
        X_transformed=X,
        model_name='DBSCAN',
        best_params={'eps': 0.8, 'min_samples': 5},
        title_base='DBSCAN',
    )
    assert ok is True

    fig2 = Figure()
    ok2 = _draw_clustering_plot_on_figure(
        fig2,
        'optics_reachability',
        labels=labels,
        X_transformed=X,
        model_name='OPTICS',
        best_params={'min_samples': 5, 'xi': 0.05, 'min_cluster_size': 0.15},
        title_base='OPTICS',
    )
    assert ok2 is True


@pytest.mark.parametrize(
    'model,expect_roles,expect_reach',
    [
        ('DBSCAN', True, False),
        ('OPTICS', True, True),
        ('K-Means', False, False),
    ],
)
def test_density_plot_button_visibility(model, expect_roles, expect_reach):
    cats = {spec[1] for spec in clustering_plot_button_specs_for_model(model)}
    assert ('density_roles_scatter' in cats) is expect_roles
    assert ('optics_reachability' in cats) is expect_reach
    assert clustering_plot_available_for_model('optics_reachability', model) is expect_reach
