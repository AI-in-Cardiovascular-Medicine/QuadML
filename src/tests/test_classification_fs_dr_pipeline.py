# -*- coding: utf-8 -*-
"""Classification sequential Feature Selection then Dimensionality Reduction pipeline."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from classification.search_classification import (  # noqa: E402
    BALANCE_STRATEGY_SMOTE,
    impute_feature_frame,
    MainPipeline,
    predict_labels_and_proba_from_imputed,
)


def _toy_xy(n=40, p=8, seed=0, n_classes=2):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])
    y = pd.Series(rng.integers(0, n_classes, size=n))
    return X, y


def _pipeline(
    feature_selection='None',
    fs_params=None,
    n_features='max',
    dimensionality_reduction='None',
    dr_params=None,
    dr_n_features=None,
    balance_strategy=None,
):
    kwargs = {
        'dimensionality_reduction': dimensionality_reduction,
        'dr_params': dr_params,
        'dr_n_features': dr_n_features,
    }
    if balance_strategy is not None:
        kwargs['balance_strategy'] = balance_strategy
    return MainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        feature_selection, fs_params or {},
        LogisticRegression(max_iter=200),
        n_features,
        **kwargs,
    )


def test_pipeline_step_order_includes_dr():
    pipe = _pipeline()
    assert list(pipe.named_steps) == [
        'imputation_method',
        'scaling_method',
        'feature_selection',
        'dimensionality_reduction',
        'classifier',
    ]


def test_existing_get_pipeline_kwargs_default_to_skip_dr():
    pipe = MainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        LogisticRegression(max_iter=200),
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


def test_none_then_lda_sequential():
    X, y = _toy_xy(n_classes=3)
    pipe = _pipeline(
        feature_selection='None',
        dimensionality_reduction='Linear Discriminant Analysis',
        dr_n_features=2,
    )
    pipe.fit(X, y)
    Xt = pipe[:-1].transform(X)
    assert Xt.shape[1] == 2
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Linear Discriminant Analysis'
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


def test_transitional_lda_in_feature_selection_routes_to_dr():
    X, y = _toy_xy()
    pipe = _pipeline(
        feature_selection='Linear Discriminant Analysis',
        n_features=1,
    )
    assert pipe.named_steps['feature_selection'].method == 'None'
    assert pipe.named_steps['dimensionality_reduction'].method == (
        'Linear Discriminant Analysis'
    )
    pipe.fit(X, y)
    assert pipe[:-1].transform(X).shape[1] == 1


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


def test_fs_rejects_clustering_only():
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


def _predict_from_imputed_matches_full_pipeline(pipe, X, y):
    pipe.fit(X, y)
    search = type('Search', (), {'best_estimator_': pipe})()
    imputed = impute_feature_frame(search, X, X.columns)
    y_pred, y_proba = predict_labels_and_proba_from_imputed(search, imputed)
    np.testing.assert_array_equal(y_pred, pipe.predict(X))
    np.testing.assert_allclose(y_proba, pipe.predict_proba(X), rtol=1e-6, atol=1e-6)


def test_predict_from_imputed_applies_kernel_pca():
    X, y = _toy_xy(p=15)
    pipe = _pipeline(
        feature_selection='Select K Best',
        fs_params={'k': 15},
        n_features=15,
        dimensionality_reduction='Kernel Principal Component Analysis',
        dr_params={'kernel': 'rbf'},
        dr_n_features=5,
    )
    _predict_from_imputed_matches_full_pipeline(pipe, X, y)
    assert pipe.named_steps['classifier'].n_features_in_ == 5


def test_predict_from_imputed_applies_lda():
    X, y = _toy_xy(p=15, n_classes=2)
    pipe = _pipeline(
        feature_selection='Select K Best',
        fs_params={'k': 15},
        n_features=15,
        dimensionality_reduction='Linear Discriminant Analysis',
        dr_n_features=1,
    )
    _predict_from_imputed_matches_full_pipeline(pipe, X, y)
    assert pipe.named_steps['classifier'].n_features_in_ == 1


def test_smote_is_after_dimensionality_reduction():
    pytest.importorskip('imblearn')
    pipe = _pipeline(
        dimensionality_reduction='Principal Component Analysis',
        dr_n_features=2,
        balance_strategy=BALANCE_STRATEGY_SMOTE,
    )
    assert list(pipe.named_steps) == [
        'imputation_method',
        'scaling_method',
        'feature_selection',
        'dimensionality_reduction',
        'sampler',
        'classifier',
    ]
