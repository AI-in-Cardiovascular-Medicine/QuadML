# -*- coding: utf-8 -*-
"""GMM BIC/AIC vs-k pipeline plot."""
from __future__ import annotations

import os
import sys

import numpy as np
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
    _draw_clustering_plot_on_figure,
)
from clustering_visualization import gmm_information_scores_vs_k  # noqa: E402


def test_gmm_information_scores_vs_k_shape():
    X, _ = make_blobs(n_samples=90, centers=3, cluster_std=0.55, random_state=0)
    curves = gmm_information_scores_vs_k(
        X, k_values=(2, 3, 4, 5), covariance_type='diag',
    )
    assert len(curves['ks']) >= 2
    assert len(curves['ks']) == len(curves['bic']) == len(curves['aic'])
    assert all(np.isfinite(v) for v in curves['bic'])
    assert all(np.isfinite(v) for v in curves['aic'])


def test_draw_gmm_bic_aic_plot():
    X, _ = make_blobs(n_samples=70, centers=2, cluster_std=0.5, random_state=1)
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig,
        'gmm_bic_aic_plot',
        labels=np.zeros(len(X), dtype=int),
        X_transformed=X,
        model_name='Gaussian Mixture Model',
        best_params={'n_components': 2, 'covariance_type': 'diag'},
        title_base='GMM',
    )
    assert ok is True


def test_gmm_bic_aic_gated_to_gmm():
    assert clustering_plot_available_for_model(
        'gmm_bic_aic_plot', 'Gaussian Mixture Model',
    )
    assert not clustering_plot_available_for_model('gmm_bic_aic_plot', 'K-Means')
    assert not clustering_plot_available_for_model('gmm_bic_aic_plot', 'DBSCAN')
    gmm_cats = {s[1] for s in clustering_plot_button_specs_for_model('Gaussian Mixture Model')}
    km_cats = {s[1] for s in clustering_plot_button_specs_for_model('K-Means')}
    assert 'gmm_bic_aic_plot' in gmm_cats
    assert 'gmm_bic_aic_plot' not in km_cats


def test_gmm_curve_bic_matches_searched_estimator():
    """Curve uses the same GMM settings as the search (n_init=10), so BIC agrees."""
    from sklearn.datasets import make_blobs
    from clustering_estimator import build_clustering_estimator

    X, _ = make_blobs(n_samples=200, centers=4, cluster_std=1.5, random_state=0)
    curves = gmm_information_scores_vs_k(X, k_values=[2, 4, 6], covariance_type='full')
    for k, bic in zip(curves['ks'], curves['bic']):
        est = build_clustering_estimator(
            'Gaussian Mixture Model', n_components=k, covariance_type='full',
        )
        gmm = est.fit(X)._fitted
        assert np.isclose(bic, gmm.bic(X))
