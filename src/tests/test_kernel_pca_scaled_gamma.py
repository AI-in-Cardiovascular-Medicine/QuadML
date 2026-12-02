# -*- coding: utf-8 -*-
"""Kernel PCA default gamma follows the data scale (sklearn's gamma='scale')."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_blobs
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import StandardScaler

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.feature_selector import ScaledGammaKernelPCA  # noqa: E402


def _raw_blobs():
    X, _ = make_blobs(n_samples=200, centers=2, n_features=8, cluster_std=100, center_box=(0, 1000), random_state=0)
    return X


def test_raw_coordinates_fit_with_scaled_gamma():
    X = _raw_blobs()
    kpca = ScaledGammaKernelPCA(n_components=4, kernel='rbf').fit(X)
    assert np.isclose(kpca.gamma_, 1.0 / (X.shape[1] * X.var()))
    assert kpca.gamma is None  # params unchanged after fit
    assert np.all(kpca.transform(X).std(axis=0) > 0)


def test_standardized_data_matches_sklearn_default():
    X = StandardScaler().fit_transform(_raw_blobs())
    ours = ScaledGammaKernelPCA(n_components=3, kernel='rbf').fit_transform(X)
    ref = KernelPCA(n_components=3, kernel='rbf').fit_transform(X)
    assert np.allclose(np.abs(ours), np.abs(ref), atol=1e-6)


def test_explicit_gamma_kept_and_clone_works():
    kpca = ScaledGammaKernelPCA(n_components=2, kernel='rbf', gamma=0.5)
    assert clone(kpca).get_params()['gamma'] == 0.5
    assert kpca.fit(StandardScaler().fit_transform(_raw_blobs())).gamma_ == 0.5
