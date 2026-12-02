# -*- coding: utf-8 -*-
"""Ranking metrics must use transformed features, not raw X."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from clustering.search_clustering import (
    clustering_feature_matrix_for_metrics,
    fitted_cluster_labels,
    silhouette_pipeline_scorer,
)
from clustering.clustering_metrics import compute_internal_metrics, compute_silhouette_score


def _scaled_kmeans_pipeline(random_state: int = 0) -> Pipeline:
    return Pipeline(
        steps=[
            ('scaler', StandardScaler()),
            ('clustering_model', KMeans(n_clusters=2, n_init=10, random_state=random_state)),
        ]
    )


def test_clustering_feature_matrix_for_metrics_uses_preprocessors():
    rng = np.random.RandomState(0)
    # Unscaled columns with very different magnitudes.
    X = np.column_stack(
        [
            rng.normal(0.0, 1.0, size=80),
            rng.normal(1000.0, 50.0, size=80),
        ]
    )
    pipe = _scaled_kmeans_pipeline().fit(X)
    Xt = clustering_feature_matrix_for_metrics(pipe, X)
    assert Xt.shape == X.shape
    # After StandardScaler, columns should be close to zero mean and unit variance.
    assert abs(float(np.mean(Xt[:, 0]))) < 1e-6
    assert abs(float(np.std(Xt[:, 0])) - 1.0) < 0.05
    assert abs(float(np.mean(Xt[:, 1]))) < 1e-6
    assert abs(float(np.std(Xt[:, 1])) - 1.0) < 0.05


def test_silhouette_scorer_matches_transformed_not_raw():
    rng = np.random.RandomState(1)
    X = np.column_stack(
        [
            np.r_[rng.normal(0.0, 0.3, 40), rng.normal(3.0, 0.3, 40)],
            rng.normal(1e4, 1e3, 80),  # dominant raw-scale noise dimension
        ]
    )
    pipe = _scaled_kmeans_pipeline(random_state=1).fit(X)
    labels = fitted_cluster_labels(pipe)
    Xt = clustering_feature_matrix_for_metrics(pipe, X)

    sil_raw = compute_silhouette_score(X, labels)
    sil_tx = compute_silhouette_score(Xt, labels)
    sil_scorer = silhouette_pipeline_scorer(pipe, X)

    assert not np.isnan(sil_tx)
    assert sil_scorer == pytest.approx(float(sil_tx), rel=0, abs=1e-9)
    # On this construction, raw and transformed silhouette should differ.
    assert abs(float(sil_raw) - float(sil_tx)) > 1e-6


def test_internal_metrics_ranking_uses_transformed_space():
    rng = np.random.RandomState(2)
    X = np.column_stack(
        [
            np.r_[rng.normal(-2.0, 0.25, 30), rng.normal(2.0, 0.25, 30)],
            rng.normal(500.0, 80.0, 60),
        ]
    )
    pipe = _scaled_kmeans_pipeline(random_state=2).fit(X)
    labels = fitted_cluster_labels(pipe)
    Xt = clustering_feature_matrix_for_metrics(pipe, X)

    metrics_raw = compute_internal_metrics(X, labels, model_name='K-Means')
    metrics_tx = compute_internal_metrics(Xt, labels, model_name='K-Means')

    assert metrics_tx['Silhouette Score'] == pytest.approx(
        float(compute_silhouette_score(Xt, labels)),
        rel=0,
        abs=1e-9,
    )
    assert metrics_raw['Silhouette Score'] != pytest.approx(
        metrics_tx['Silhouette Score'],
        rel=0,
        abs=1e-6,
    )
