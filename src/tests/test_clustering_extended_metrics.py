# -*- coding: utf-8 -*-
"""Extended internal clustering metrics (balance, Dunn, inertia, density roles, GMM)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, KMeans, OPTICS
from sklearn.mixture import GaussianMixture

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLUST_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUST_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_metrics import (  # noqa: E402
    cluster_size_summary,
    compute_density_point_roles,
    compute_dunn_index,
    compute_gmm_likelihood_metrics,
    compute_inertia_wcss,
    compute_internal_metrics,
)


def test_cluster_size_balance_and_imbalance():
    labels = np.array([0, 0, 0, 1, 1, 2])
    summary = cluster_size_summary(labels)
    assert summary['n_clusters'] == 3
    assert summary['min_cluster_size'] == 1
    assert summary['max_cluster_size'] == 3
    assert summary['Cluster Size Balance'] == pytest.approx(1.0 / 3.0)
    assert summary['Cluster Size Imbalance'] == pytest.approx(3.0)


def test_cluster_size_summary_ignores_missing_label_ids():
    # Labels 0 and 2 only; must not invent an empty cluster 1 via bincount.
    labels = np.array([0, 0, 2, 2, 2])
    summary = cluster_size_summary(labels)
    assert summary['n_clusters'] == 2
    assert summary['min_cluster_size'] == 2
    assert summary['max_cluster_size'] == 3


def test_dunn_and_inertia_for_kmeans():
    rng = np.random.RandomState(0)
    X = np.vstack(
        [
            rng.normal(0.0, 0.2, size=(40, 2)),
            rng.normal(5.0, 0.2, size=(40, 2)),
        ]
    )
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
    labels = km.labels_
    dunn = compute_dunn_index(X, labels)
    inertia = compute_inertia_wcss(X, labels, fitted_estimator=km)
    assert np.isfinite(dunn) and dunn > 0
    assert inertia == pytest.approx(float(km.inertia_), rel=0, abs=1e-6)

    metrics = compute_internal_metrics(
        X, labels, model_name='K-Means', fitted_estimator=km,
    )
    assert metrics['Dunn Index'] == pytest.approx(dunn, rel=0, abs=1e-9)
    assert metrics['Inertia (WCSS)'] == pytest.approx(inertia, rel=0, abs=1e-9)
    assert np.isfinite(metrics['Cluster Size Balance'])


def test_dbscan_core_border_noise_counts():
    rng = np.random.RandomState(1)
    X = np.vstack(
        [
            rng.normal(0.0, 0.15, size=(30, 2)),
            rng.normal(4.0, 0.15, size=(30, 2)),
            rng.uniform(-2.0, 6.0, size=(8, 2)),  # scattered noise-ish
        ]
    )
    db = DBSCAN(eps=0.6, min_samples=4).fit(X)
    roles = compute_density_point_roles(db.labels_, fitted_estimator=db, model_name='DBSCAN')
    assert roles['Core Points'] + roles['Border Points'] + roles['Noise Points'] == len(X)
    metrics = compute_internal_metrics(
        X, db.labels_, model_name='DBSCAN', fitted_estimator=db,
    )
    assert metrics['Core Points'] == roles['Core Points']
    assert metrics['Noise Points'] == roles['Noise Points']


def test_optics_density_roles_noise_only():
    rng = np.random.RandomState(2)
    X = np.vstack(
        [
            rng.normal(0.0, 0.2, size=(25, 2)),
            rng.normal(3.5, 0.2, size=(25, 2)),
        ]
    )
    opt = OPTICS(min_samples=5, xi=0.05, min_cluster_size=0.1).fit(X)
    metrics = compute_internal_metrics(
        X, opt.labels_, model_name='OPTICS', fitted_estimator=opt,
    )
    # No single-radius core points for OPTICS: only noise is counted.
    assert np.isnan(metrics['Core Points']) and np.isnan(metrics['Border Points'])
    assert metrics['Noise Points'] == int((opt.labels_ < 0).sum())


def test_gmm_bic_aic_log_likelihood():
    rng = np.random.RandomState(3)
    X = np.vstack(
        [
            rng.normal(0.0, 0.4, size=(35, 2)),
            rng.normal(3.0, 0.4, size=(35, 2)),
        ]
    )
    gmm = GaussianMixture(n_components=2, random_state=0).fit(X)
    ll = compute_gmm_likelihood_metrics(X, gmm)
    assert np.isfinite(ll['BIC'])
    assert np.isfinite(ll['AIC'])
    assert np.isfinite(ll['Log-Likelihood'])
    metrics = compute_internal_metrics(
        X, gmm.predict(X), model_name='Gaussian Mixture Model', fitted_estimator=gmm,
    )
    assert metrics['BIC'] == pytest.approx(ll['BIC'], rel=0, abs=1e-6)
    assert metrics['AIC'] == pytest.approx(ll['AIC'], rel=0, abs=1e-6)
    assert metrics['Log-Likelihood'] == pytest.approx(ll['Log-Likelihood'], rel=0, abs=1e-6)
    # Partition GMM also gets Dunn.
    assert np.isfinite(metrics['Dunn Index'])
