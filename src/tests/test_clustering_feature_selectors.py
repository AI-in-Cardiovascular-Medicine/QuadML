# -*- coding: utf-8 -*-
"""Clustering-oriented unsupervised feature selectors."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.datasets import make_blobs

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (_CODE_DIR,):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.pipeline.feature_selector import (  # noqa: E402
    CorrelationThresholdSelector,
    FeatureSelector,
    LaplacianScoreSelector,
)


def test_correlation_threshold_selector_drops_duplicates():
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=80)
    X = np.column_stack([x0, x0 + 1e-6, rng.normal(size=80)])
    sel = CorrelationThresholdSelector(threshold=0.9).fit(X)
    assert int(sel.support_.sum()) == 2


def test_laplacian_score_selector_keeps_k():
    X, _ = make_blobs(n_samples=60, n_features=6, centers=3, random_state=1)
    sel = LaplacianScoreSelector(k=3, n_neighbors=5).fit(X)
    assert int(sel.support_.sum()) == 3
    # Sparse affinity: nnz is O(k_nn * n), not a dense n x n.
    n = X.shape[0]
    assert hasattr(sel, 'n_affinity_nnz_')
    assert sel.n_affinity_nnz_ <= 2 * 5 * n + n  # symmetrized kNN budget
    assert sel.n_affinity_nnz_ < n * n // 4


def _dense_laplacian_scores(X, n_neighbors=5):
    """Reference dense implementation (legacy formula) for parity checks."""
    from sklearn.neighbors import NearestNeighbors

    X = np.asarray(X, dtype=float)
    n_samples, n_features = X.shape
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X)
    distances, indices = nn.kneighbors(X)
    distances, indices = distances[:, 1:], indices[:, 1:]
    sigma = float(np.median(distances))
    if not np.isfinite(sigma) or sigma <= 1e-12:
        sigma = 1.0
    W = np.zeros((n_samples, n_samples), dtype=float)
    for i in range(n_samples):
        for jj, j in enumerate(indices[i]):
            w = float(np.exp(-(distances[i, jj] ** 2) / (sigma ** 2)))
            W[i, j] = max(W[i, j], w)
            W[j, i] = max(W[j, i], w)
    d = W.sum(axis=1)
    L = np.diag(d) - W
    d_sum = float(d.sum())
    scores = np.full(n_features, np.inf, dtype=float)
    for f in range(n_features):
        fr = X[:, f] - float(np.dot(d, X[:, f]) / d_sum)
        denom = float(np.dot(fr, d * fr))
        if denom <= 1e-12:
            continue
        scores[f] = float(fr @ L @ fr) / denom
    return scores


def test_laplacian_score_sparse_matches_dense_formula():
    X, _ = make_blobs(n_samples=40, n_features=5, centers=2, random_state=4)
    sel = LaplacianScoreSelector(k=2, n_neighbors=5).fit(X)
    ref = _dense_laplacian_scores(X, n_neighbors=5)
    # Finite scores should agree; ranking of kept features should match.
    finite = np.isfinite(sel.scores_) & np.isfinite(ref)
    assert finite.any()
    np.testing.assert_allclose(sel.scores_[finite], ref[finite], rtol=1e-5, atol=1e-7)
    assert set(np.where(sel.support_)[0]) == set(np.argsort(ref)[:2])


def test_feature_selector_wrappers_fit_transform():
    X, _ = make_blobs(n_samples=50, n_features=5, centers=2, random_state=2)
    import pandas as pd
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])

    corr = FeatureSelector('Correlation Thresholding', n_features=5, threshold=0.95)
    corr.fit(df)
    out = corr.transform(df)
    assert out.shape[0] == df.shape[0]
    assert out.shape[1] <= df.shape[1]

    lap = FeatureSelector('Laplacian Score', n_features=2)
    lap.fit(df)
    out2 = lap.transform(df)
    assert out2.shape == (df.shape[0], 2)

    agg = FeatureSelector('Feature Agglomeration', n_features=2)
    agg.fit(df)
    out3 = agg.transform(df)
    assert out3.shape == (df.shape[0], 2)

    keep = FeatureSelector('None', n_features=1)
    keep.fit(df)
    out4 = keep.transform(df)
    assert out4.shape == df.shape
    assert keep.get_selected_features(df) == list(df.columns)
