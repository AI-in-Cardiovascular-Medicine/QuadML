# -*- coding: utf-8 -*-
"""Clustering pipeline with sequential Feature Selection and Dimensionality Reduction."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_estimator import ClusteringEstimator, ClusteringMainPipeline  # noqa: E402
from clustering_pipeline_transforms import (  # noqa: E402
    clustering_dimensionality_reduction,
    clustering_feature_selection,
)


def _toy_X(n=40, p=8, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])


def test_pipeline_step_order_includes_dr():
    pipe = ClusteringMainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        ClusteringEstimator(model_name='K-Means'),
        n_features='max',
        dimensionality_reduction='None',
    )
    assert list(pipe.named_steps) == [
        'imputation_method',
        'scaling_method',
        'feature_selection',
        'dimensionality_reduction',
        'clustering_model',
    ]


def test_correlation_then_pca_sequential():
    X = _toy_X()
    pipe = ClusteringMainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'Correlation Thresholding', {'threshold': 0.95},
        ClusteringEstimator(model_name='K-Means', n_clusters=2),
        n_features='max',
        dimensionality_reduction='Principal Component Analysis',
        dr_params={},
        dr_n_features=3,
    )
    pipe.fit(X)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 3
    cols = list(Xt.columns) if hasattr(Xt, 'columns') else []
    assert cols == ['PC1', 'PC2', 'PC3']


def test_none_then_kernel_pca_sequential():
    X = _toy_X()
    pipe = ClusteringMainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        ClusteringEstimator(model_name='K-Means', n_clusters=2),
        n_features='max',
        dimensionality_reduction='Kernel Principal Component Analysis',
        dr_params={'kernel': 'rbf'},
        dr_n_features=3,
    )
    pipe.fit(X)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 3
    cols = list(Xt.columns) if hasattr(Xt, 'columns') else []
    assert cols == ['KPC1', 'KPC2', 'KPC3']
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Kernel Principal Component Analysis'
    )


def test_laplacian_forces_dr_none_in_pipeline():
    X = _toy_X()
    pipe = ClusteringMainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'Laplacian Score', {},
        ClusteringEstimator(model_name='K-Means', n_clusters=2),
        n_features=4,
        dimensionality_reduction='Principal Component Analysis',
        dr_params={},
        dr_n_features=2,
    )
    assert pipe.named_steps['dimensionality_reduction'].method == 'None'
    pipe.fit(X)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 4


def test_transitional_pca_in_feature_selection_routes_to_dr():
    """Existing SEARCH may still pass PCA as feature_selection (transitional)."""
    X = _toy_X()
    pipe = ClusteringMainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'Principal Component Analysis', {},
        ClusteringEstimator(model_name='K-Means', n_clusters=2),
        n_features=3,
    )
    assert pipe.named_steps['feature_selection'].method == 'None'
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Principal Component Analysis'
    )
    pipe.fit(X)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 3
    assert list(Xt.columns) == ['PC1', 'PC2', 'PC3']


def test_none_none_keeps_all_scaled_columns():
    X = _toy_X(p=6)
    pipe = ClusteringMainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        ClusteringEstimator(model_name='K-Means', n_clusters=2),
        n_features='max',
        dimensionality_reduction='None',
    )
    pipe.fit(X)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 6


def test_fs_step_rejects_pca():
    step = clustering_feature_selection(method='Principal Component Analysis', n_features=2)
    try:
        step.fit(_toy_X())
        assert False, 'expected ValueError'
    except ValueError as exc:
        assert 'not allowed' in str(exc).lower() or 'Feature selection' in str(exc)


def test_dr_step_rejects_laplacian():
    step = clustering_dimensionality_reduction(method='Laplacian Score', n_features=2)
    try:
        step.fit(_toy_X())
        assert False, 'expected ValueError'
    except ValueError as exc:
        assert 'not allowed' in str(exc).lower() or 'Dimensionality reduction' in str(exc)
