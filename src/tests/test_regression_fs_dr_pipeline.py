# -*- coding: utf-8 -*-
"""Regression sequential Feature Selection then Dimensionality Reduction pipeline."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REGRESSION_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _REGRESSION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from search_regression import MainPipeline  # noqa: E402


def _toy_xy(n=40, p=8, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])
    y = pd.Series(X.sum(axis=1) + rng.normal(scale=0.1, size=n))
    return X, y


def _pipeline(
    feature_selection='None',
    fs_params=None,
    n_features='max',
    dimensionality_reduction='None',
    dr_params=None,
    dr_n_features=None,
):
    return MainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        feature_selection, fs_params or {},
        LinearRegression(),
        n_features,
        dimensionality_reduction=dimensionality_reduction,
        dr_params=dr_params,
        dr_n_features=dr_n_features,
    )


def test_pipeline_step_order_includes_dr():
    pipe = _pipeline()
    assert list(pipe.named_steps) == [
        'imputation_method',
        'scaling_method',
        'feature_selection',
        'dimensionality_reduction',
        'regressor',
    ]


def test_existing_get_pipeline_kwargs_default_to_skip_dr():
    pipe = MainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        LinearRegression(),
        'max',
    )
    assert pipe.named_steps['dimensionality_reduction'].method == 'None'
    assert pipe.named_steps['feature_selection'].method == 'None'


def test_select_k_best_then_pca_sequential():
    X, y = _toy_xy()
    pipe = _pipeline(
        feature_selection='Select K Best',
        fs_params={'k': 5},
        n_features=5,
        dimensionality_reduction='Principal Component Analysis',
        dr_params={},
        dr_n_features=3,
    )
    pipe.fit(X, y)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 3
    assert pipe.named_steps['feature_selection'].method == 'Select K Best'
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Principal Component Analysis'
    )


def test_none_then_kernel_pca_sequential():
    X, y = _toy_xy()
    pipe = _pipeline(
        feature_selection='None',
        n_features='max',
        dimensionality_reduction='Kernel Principal Component Analysis',
        dr_params={'kernel': 'rbf'},
        dr_n_features=3,
    )
    pipe.fit(X, y)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 3
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Kernel Principal Component Analysis'
    )


def test_none_then_ica_sequential():
    X, y = _toy_xy()
    pipe = _pipeline(
        feature_selection='None',
        dimensionality_reduction='Independent Component Analysis',
        dr_n_features=2,
    )
    pipe.fit(X, y)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 2
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Independent Component Analysis'
    )


def test_transitional_pca_in_feature_selection_routes_to_dr():
    """PCA passed as feature_selection is routed to the dimensionality_reduction step."""
    X, y = _toy_xy()
    pipe = _pipeline(
        feature_selection='Principal Component Analysis',
        n_features=3,
    )
    assert pipe.named_steps['feature_selection'].method == 'None'
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Principal Component Analysis'
    )
    pipe.fit(X, y)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 3


def test_transitional_kernel_pca_in_feature_selection_routes_to_dr():
    X, y = _toy_xy()
    pipe = _pipeline(
        feature_selection='Kernel Principal Component Analysis',
        fs_params={'kernel': 'poly'},
        n_features=2,
    )
    assert pipe.named_steps['feature_selection'].method == 'None'
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Kernel Principal Component Analysis'
    )
    pipe.fit(X, y)
    assert pipe[:-1].transform(X).shape[1] == 2


def test_cannot_use_pca_as_fs_when_dr_already_set():
    try:
        _pipeline(
            feature_selection='Principal Component Analysis',
            n_features=3,
            dimensionality_reduction='Independent Component Analysis',
            dr_n_features=2,
        )
        assert False, 'expected ValueError'
    except ValueError as exc:
        assert 'Cannot use' in str(exc)
        assert 'Feature Selection' in str(exc)


def test_fs_rejects_lda_and_clustering_only():
    try:
        _pipeline(feature_selection='Linear Discriminant Analysis', n_features=2)
        assert False, 'expected ValueError'
    except ValueError as exc:
        assert 'not allowed' in str(exc).lower() or 'Feature selection' in str(exc)

    try:
        _pipeline(feature_selection='Laplacian Score', n_features=2)
        assert False, 'expected ValueError'
    except ValueError as exc:
        assert 'not allowed' in str(exc).lower() or 'Feature selection' in str(exc)


def test_dr_rejects_select_k_best():
    try:
        _pipeline(
            feature_selection='None',
            dimensionality_reduction='Select K Best',
            dr_n_features=3,
        )
        assert False, 'expected ValueError'
    except ValueError as exc:
        assert 'Dimensionality reduction' in str(exc) or 'not allowed' in str(exc).lower()


def test_none_none_keeps_all_scaled_columns():
    X, y = _toy_xy(p=6)
    pipe = _pipeline(n_features='max', dimensionality_reduction='None')
    pipe.fit(X, y)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 6
