# -*- coding: utf-8 -*-
"""Clustering inner-loop hyperparameter selection: validity filters, DISCO for
density-based models, and rank-averaged selection for centroid-based/other
models."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from search_clustering import (  # noqa: E402
    MAX_NOISE_FRACTION,
    PREFERRED_MAX_LARGEST_CLUSTER_FRACTION,
    PREFERRED_MAX_NOISE_FRACTION,
    _candidate_is_valid,
    _clustering_selection_key,
    _clustering_selection_score,
    _dbcv_score,
    _select_centroid_candidate,
)


def test_candidate_rejected_with_fewer_than_two_clusters():
    assert not _candidate_is_valid('K-Means', {'n_clusters': 1})
    assert not _candidate_is_valid('DBSCAN', {'n_clusters': 0, 'noise_fraction': 0.0})
    assert _candidate_is_valid('K-Means', {'n_clusters': 2, 'min_cluster_size': 5})


def test_density_candidate_rejected_above_max_noise_fraction():
    metrics_ok = {'n_clusters': 3, 'min_cluster_size': 5, 'noise_fraction': MAX_NOISE_FRACTION}
    metrics_bad = {'n_clusters': 3, 'min_cluster_size': 5, 'noise_fraction': MAX_NOISE_FRACTION + 0.01}
    assert _candidate_is_valid('DBSCAN', metrics_ok)
    assert not _candidate_is_valid('DBSCAN', metrics_bad)
    # Noise filter is density-only: same noise_fraction value is fine for K-Means.
    assert _candidate_is_valid('K-Means', metrics_bad)


def test_dbcv_score_prefers_well_separated_clusters():
    rng = np.random.RandomState(0)
    blob_a = rng.normal(loc=0.0, scale=0.2, size=(50, 2))
    blob_b = rng.normal(loc=10.0, scale=0.2, size=(50, 2))
    X_good = np.vstack([blob_a, blob_b])
    labels_good = np.array([0] * 50 + [1] * 50)

    labels_bad = rng.randint(0, 2, size=100)  # arbitrary, unrelated to X_good

    good_score = _dbcv_score(X_good, labels_good)
    bad_score = _dbcv_score(X_good, labels_bad)
    assert good_score > bad_score


def test_dbcv_score_subsamples_large_inputs_without_error():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(6000, 3))
    labels = rng.randint(0, 3, size=6000)
    score = _dbcv_score(X, labels)  # must not raise, even above the 5000-row cap
    assert np.isfinite(score)


def test_selection_score_rejects_invalid_before_branching_by_model():
    assert _clustering_selection_score('K-Means', {'n_clusters': 1}) == float('-inf')
    assert _clustering_selection_score(
        'DBSCAN', {'n_clusters': 3, 'noise_fraction': 0.9},
    ) == float('-inf')


def test_selection_score_gmm_uses_negative_bic():
    metrics = {'n_clusters': 2, 'min_cluster_size': 5, 'BIC': 123.4}
    assert _clustering_selection_score('Gaussian Mixture Model', metrics) == -123.4


def test_selection_score_density_uses_precomputed_disco():
    metrics = {'n_clusters': 2, 'min_cluster_size': 5, 'noise_fraction': 0.1, '_disco_score': 0.42}
    assert _clustering_selection_score('DBSCAN', metrics) == 0.42


def test_selection_key_prefers_density_candidates_within_noise_limit():
    low_noise = {'n_clusters': 3, 'min_cluster_size': 5, 'noise_fraction': 0.05, '_disco_score': -0.2}
    high_noise = {'n_clusters': 25, 'min_cluster_size': 3, 'noise_fraction': 0.31, '_disco_score': 0.1}
    assert _clustering_selection_key('DBSCAN', low_noise) > _clustering_selection_key('DBSCAN', high_noise)
    at_limit = {**low_noise, 'noise_fraction': PREFERRED_MAX_NOISE_FRACTION}
    assert _clustering_selection_key('DBSCAN', at_limit)[0]


def test_selection_key_falls_back_to_disco_above_noise_limit():
    a = {'n_clusters': 3, 'min_cluster_size': 5, 'noise_fraction': 0.4, '_disco_score': 0.1}
    b = {'n_clusters': 3, 'min_cluster_size': 5, 'noise_fraction': 0.35, '_disco_score': 0.3}
    assert max([a, b], key=lambda m: _clustering_selection_key('HDBSCAN', m)) is b


def test_selection_key_ignores_noise_for_non_density_models():
    metrics = {'n_clusters': 3, 'min_cluster_size': 5, 'noise_fraction': 0.4, 'BIC': 10.0}
    assert _clustering_selection_key('Gaussian Mixture Model', metrics) == (True, -10.0)


def test_selection_score_centroid_falls_back_to_silhouette():
    metrics = {'n_clusters': 3, 'min_cluster_size': 5, 'Silhouette Score': 0.55}
    assert _clustering_selection_score('K-Means', metrics) == 0.55


def _fake_result(sil: float, ch: float, db: float):
    return (object(), {}, {
        'n_clusters': 3,
        'Silhouette Score': sil,
        'Calinski-Harabasz Index': ch,
        'Davies-Bouldin Index': db,
    })


def test_select_centroid_candidate_picks_best_average_rank():
    # B is best on Silhouette and CH (rank 1 each) and worst on DB (rank 3):
    # average rank (1+1+3)/3 = 1.67. C is consistently mid-pack on every
    # index (rank 2 each): average rank 2.0, worse than B's, even though no
    # single index picks B outright. A is worst on Silhouette/CH, best on DB:
    # average rank (3+3+1)/3 = 2.33, the worst of the three. B must win.
    a = _fake_result(sil=0.2, ch=50.0, db=0.5)
    b = _fake_result(sil=0.8, ch=200.0, db=2.0)
    c = _fake_result(sil=0.5, ch=100.0, db=1.0)
    winner = _select_centroid_candidate([a, b, c])
    assert winner is b


def test_select_centroid_candidate_breaks_ties_by_silhouette():
    # Identical CH/DB for both gives the same average rank unless Silhouette breaks it.
    a = _fake_result(sil=0.4, ch=100.0, db=1.0)
    b = _fake_result(sil=0.6, ch=100.0, db=1.0)
    winner = _select_centroid_candidate([a, b])
    assert winner is b


def test_select_centroid_candidate_single_result_short_circuits():
    only = _fake_result(sil=0.1, ch=1.0, db=1.0)
    assert _select_centroid_candidate([only]) is only


def test_kmeans_final_candidate_reports_dbcv_and_keeps_selection():
    """Non-density models get a reporting-only DBCV on their final selected
    candidate; selection itself (Silhouette/CH/DB rank-average) is untouched."""
    from sklearn.pipeline import Pipeline
    from clustering_estimator import ClusteringEstimator
    from search_clustering import (
        run_clustering_hyperparam_search,
        fitted_cluster_labels,
        clustering_feature_matrix_for_metrics,
        _final_candidate_dbcv,
    )

    rng = np.random.RandomState(0)
    blob_a = rng.normal(loc=0.0, scale=0.2, size=(40, 2))
    blob_b = rng.normal(loc=10.0, scale=0.2, size=(40, 2))
    blob_c = rng.normal(loc=0.0, scale=0.2, size=(40, 2)) + [10.0, 0.0]
    X = np.vstack([blob_a, blob_b, blob_c])

    pipeline = Pipeline([('clustering_model', ClusteringEstimator(model_name='K-Means'))])
    param_grid = {
        'clustering_model__n_clusters': [2, 3, 4],
        'clustering_model__n_init': [10],
    }
    result = run_clustering_hyperparam_search(
        pipeline, param_grid, 'K-Means', X, n_jobs=1, random_state=0,
    )
    # Selection is unaffected: K-Means still correctly finds the 3 blobs.
    assert result.best_params_['clustering_model__n_clusters'] == 3

    labels = fitted_cluster_labels(result.best_estimator_)
    X_metric = clustering_feature_matrix_for_metrics(result.best_estimator_, X)
    dbcv = _final_candidate_dbcv(X_metric, labels, 'K-Means')
    assert np.isfinite(dbcv)


def test_dbscan_eps_never_searched_above_the_k_distance_knee():
    from clustering_config import DBSCAN_EPS_KNEE_SCALES

    assert max(DBSCAN_EPS_KNEE_SCALES) == 1.0
    assert min(DBSCAN_EPS_KNEE_SCALES) < 1.0


def test_selection_key_prefers_density_candidates_without_a_giant_cluster():
    giant = {'n_clusters': 2, 'min_cluster_size': 6, 'noise_fraction': 0.01,
             'largest_cluster_fraction': 0.99, '_disco_score': 0.55}
    split = {'n_clusters': 15, 'min_cluster_size': 20, 'noise_fraction': 0.05,
             'largest_cluster_fraction': 0.08, '_disco_score': 0.30}
    assert max([giant, split], key=lambda m: _clustering_selection_key('DBSCAN', m)) is split
    at_limit = {**giant, 'largest_cluster_fraction': PREFERRED_MAX_LARGEST_CLUSTER_FRACTION}
    assert _clustering_selection_key('DBSCAN', at_limit)[0]


def test_largest_cluster_fraction_counts_noise_rows():
    from clustering_metrics import cluster_size_summary

    summary = cluster_size_summary(np.r_[np.zeros(90, int), np.ones(5, int), -np.ones(5, int)])
    assert summary['largest_cluster_fraction'] == 0.9
