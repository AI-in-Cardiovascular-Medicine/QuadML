# -*- coding: utf-8 -*-
"""GMM BIC/AIC curve is memoised: a redraw returns the same values without refitting;
different data or settings are recomputed."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.datasets import make_blobs

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import clustering_visualization as cv  # noqa: E402


def test_cached_equals_fresh_and_skips_refit(monkeypatch):
    cv._GMM_CURVE_CACHE.clear()
    X, _ = make_blobs(n_samples=150, centers=3, random_state=0)
    first = cv.gmm_information_scores_vs_k(X, k_values=[2, 3, 4], covariance_type='diag')
    calls = []
    monkeypatch.setattr(cv, '_gmm_information_scores_uncached',
                        lambda *a: calls.append(a) or {'ks': [], 'bic': [], 'aic': []})
    again = cv.gmm_information_scores_vs_k(X.copy(), k_values=[2, 3, 4], covariance_type='diag')
    assert again == first and not calls
    cv.gmm_information_scores_vs_k(X + 1e-9, k_values=[2, 3, 4], covariance_type='diag')
    cv.gmm_information_scores_vs_k(X, k_values=[2, 3], covariance_type='diag')
    cv.gmm_information_scores_vs_k(X, k_values=[2, 3, 4], covariance_type='full')
    assert len(calls) == 3


def test_returned_lists_are_copies():
    cv._GMM_CURVE_CACHE.clear()
    X, _ = make_blobs(n_samples=100, centers=2, random_state=1)
    a = cv.gmm_information_scores_vs_k(X, k_values=[2, 3])
    a['ks'].append(99)
    assert 99 not in cv.gmm_information_scores_vs_k(X, k_values=[2, 3])['ks']


def test_cache_is_bounded():
    cv._GMM_CURVE_CACHE.clear()
    X, _ = make_blobs(n_samples=60, centers=2, random_state=2)
    for i in range(cv._GMM_CURVE_CACHE_SIZE + 3):
        cv.gmm_information_scores_vs_k(X + i, k_values=[2])
    assert len(cv._GMM_CURVE_CACHE) == cv._GMM_CURVE_CACHE_SIZE
