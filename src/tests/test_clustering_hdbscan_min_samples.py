# -*- coding: utf-8 -*-
"""HDBSCAN min_samples is None (= min_cluster_size) in the search and in every
visualization refit, so a refit at best_params reproduces the saved labels."""
import os
import sys

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_estimator import ClusteringEstimator  # noqa: E402
from clustering_models import ClusteringModels  # noqa: E402
from clustering_pipeline_visualization import _fit_hdbscan_estimator  # noqa: E402
from search_clustering import fitted_cluster_labels, run_clustering_hyperparam_search  # noqa: E402


def _data():
    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=[0.4, 0.8, 1.2, 2.0], random_state=3)
    noise = np.random.RandomState(0).uniform(X.min(), X.max(), size=(40, 2))
    return np.vstack([X, noise])


def _pipeline():
    return Pipeline([('clustering_model', ClusteringEstimator(model_name='HDBSCAN'))])


def test_hdbscan_built_with_min_samples_none():
    est = ClusteringEstimator(model_name='HDBSCAN', min_cluster_size=15)._build_estimator()
    assert est.min_samples is None


def test_dbscan_and_optics_keep_min_samples_5_by_default():
    assert ClusteringEstimator(model_name='DBSCAN')._build_estimator().min_samples == 5
    assert ClusteringEstimator(model_name='OPTICS')._build_estimator().min_samples == 5


def test_grids_record_min_samples_none():
    models = ClusteringModels()
    assert models.param_grids['HDBSCAN']['clustering_model__min_samples'] == [None]
    assert models.param_distributions['HDBSCAN']['clustering_model__min_samples'] == [None]


@pytest.mark.parametrize('mcs', [10, 15, 25])
def test_refit_reproduces_candidate_labels(mcs):
    X = _data()
    params = {
        'clustering_model__min_samples': None,
        'clustering_model__min_cluster_size': mcs,
        'clustering_model__cluster_selection_method': 'eom',
    }
    fitted = _pipeline().set_params(**params).fit(X)
    refit = _fit_hdbscan_estimator(X, params)
    assert adjusted_rand_score(fitted_cluster_labels(fitted), refit.labels_) == 1.0


def test_search_best_params_refit_matches_saved_labels():
    X = _data()
    result = run_clustering_hyperparam_search(
        _pipeline(), ClusteringModels().param_grids['HDBSCAN'], 'HDBSCAN', X,
    )
    assert result.best_params_['clustering_model__min_samples'] is None
    refit = _fit_hdbscan_estimator(X, result.best_params_)
    saved = fitted_cluster_labels(result.best_estimator_)
    assert adjusted_rand_score(saved, refit.labels_) == 1.0
