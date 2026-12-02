# -*- coding: utf-8 -*-
"""Matrix Completion standardizes with Train statistics and beats mean filling."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.pipeline.imputation import imputation, standardization_stats  # noqa: E402


def _low_rank_mixed_scale(n=400, seed=0):
    rng = np.random.RandomState(seed)
    latent = rng.normal(size=(n, 2))
    X = latent @ rng.normal(size=(2, 6)) + 0.1 * rng.normal(size=(n, 6))
    return X * np.array([1.0, 10.0, 100.0, 1000.0, 0.01, 5.0]) + np.array([0, 50, 500, 1e4, 1, 20])


def _masked(X, frac=0.2, seed=1):
    mask = np.random.RandomState(seed).rand(*X.shape) < frac
    Xm = X.copy()
    Xm[mask] = np.nan
    return Xm, mask


def _rmse(X_true, X_imp, mask):
    return np.sqrt((((X_imp - X_true) / X_true.std(axis=0))[mask] ** 2).mean())


def test_matrix_completion_beats_mean_fill_on_mixed_scales():
    X = _low_rank_mixed_scale()
    Xm, mask = _masked(X)
    imp = imputation(method='Matrix Completion')
    out = imp.fit(Xm).transform(Xm)
    mean_fill = np.where(np.isnan(Xm), np.nanmean(Xm, axis=0), Xm)
    assert not np.isnan(out).any()
    np.testing.assert_allclose(out[~mask], X[~mask])
    assert _rmse(X, out, mask) < 0.7 * _rmse(X, mean_fill, mask)


def test_transform_uses_train_statistics():
    X = _low_rank_mixed_scale()
    Xm, _ = _masked(X)
    imp = imputation(method='Matrix Completion').fit(Xm[:300])
    mean, scale = standardization_stats(Xm[:300])
    np.testing.assert_allclose(imp.softimpute_mean_, mean)
    np.testing.assert_allclose(imp.softimpute_scale_, scale)
    assert not np.isnan(imp.transform(Xm[300:])).any()


def test_all_missing_and_constant_columns():
    X = _low_rank_mixed_scale(n=50)
    X[:, 0] = 3.0
    X[:, 1] = np.nan
    X[5, 2] = np.nan
    out = imputation(method='Matrix Completion').fit(X).transform(X)
    assert not np.isnan(out).any()
    np.testing.assert_allclose(out[:, 0], 3.0)
