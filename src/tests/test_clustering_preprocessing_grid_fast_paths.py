# -*- coding: utf-8 -*-
"""Fast paths and derived eps / threshold use each candidate's own preprocessing."""
import os
import sys
from unittest import mock

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering'), os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from sklearn.cluster import DBSCAN  # noqa: E402
from sklearn.datasets import make_blobs  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import search_clustering as sc  # noqa: E402
from clustering.clustering_pipeline_transforms import clustering_scaling  # noqa: E402


def _data():
    X, _ = make_blobs(n_samples=150, centers=3, n_features=3, random_state=0)
    return pd.DataFrame(X * np.array([1.0, 50.0, 0.1]) + 100.0, columns=['a', 'b', 'c'])


def _pipe(model):
    return Pipeline([('scaling_method', clustering_scaling(method='Normalizer')), ('clustering_model', model)])


def test_preprocessed_matrix_applies_point_params():
    X = _data()
    pipe = _pipe(DBSCAN())
    l1 = sc._preprocessed_matrix(pipe, {'scaling_method__norm': 'l1', 'clustering_model__eps': 1}, X)
    mx = sc._preprocessed_matrix(pipe, {'scaling_method__norm': 'max'}, X)
    assert not np.allclose(l1, mx)
    np.testing.assert_allclose(np.abs(l1).sum(axis=1), 1.0)
    assert pipe.named_steps['scaling_method'].get_params().get('norm') != 'l1'


def test_dbscan_eps_derived_per_preprocessing():
    X = _data()
    pipe = _pipe(DBSCAN())
    seen = {}

    def derive(X_pre, point):
        eps = sc.k_distance_knee_eps(X_pre, k=point['clustering_model__min_samples'])
        seen[point['scaling_method__norm']] = eps
        return {'clustering_model__eps': eps}

    grid = {'scaling_method__norm': ['l1', 'max'], 'clustering_model__min_samples': [5]}
    with mock.patch.object(sc, '_fit_clustering_candidate', side_effect=lambda p, params, X, m: None):
        try:
            sc.run_clustering_hyperparam_search(pipe, grid, 'DBSCAN', X, derive_point_params=derive)
        except RuntimeError:
            pass
    for norm, eps in seen.items():
        X_pre = sc._preprocessed_matrix(pipe, {'scaling_method__norm': norm}, X)
        assert eps == sc.k_distance_knee_eps(X_pre, k=5)
    assert seen['l1'] != seen['max']


def test_optics_fast_path_uses_point_preprocessing():
    calls = []

    def record(pipeline, point, X):
        calls.append(sc._preprocessing_params(point))
        return np.zeros((10, 2))

    with mock.patch.object(sc, '_preprocessed_matrix', side_effect=record), \
            mock.patch.object(sc, 'build_optics_graph', side_effect=RuntimeError):
        sc._best_optics_for_point(
            None, {'scaling_method__norm': 'l1', 'clustering_model__min_samples': 5},
            {'clustering_model__xi': [0.1]}, 1, np.zeros((10, 2)), 'OPTICS', 0,
        )
    assert calls == [{'scaling_method__norm': 'l1'}]


def test_spectral_groups_split_by_preprocessing():
    calls = []

    def record(pipeline, point, X):
        calls.append(sc._preprocessing_params(point))
        raise RuntimeError

    points = [
        {'scaling_method__norm': norm, 'clustering_model__affinity': 'rbf', 'clustering_model__n_clusters': k}
        for norm in ('l1', 'max') for k in (2, 3)
    ]
    with mock.patch.object(sc, '_preprocessed_matrix', side_effect=record):
        sc._run_spectral_search(None, points, {'clustering_model__gamma': [1.0]}, 1, None, 'Spectral Clustering', 0, 1)
    assert sorted(c['scaling_method__norm'] for c in calls) == ['l1', 'max']
