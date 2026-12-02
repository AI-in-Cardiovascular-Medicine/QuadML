# -*- coding: utf-8 -*-
"""ICE/PDP feature names: original columns when DR is off, components when on."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLASSIFICATION_DIR = os.path.join(_CODE_DIR, 'classification')
_REGRESSION_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _CLASSIFICATION_DIR, _REGRESSION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classification.search_classification import MainPipeline as clf_pipeline  # noqa: E402
from search_regression import MainPipeline as reg_pipeline  # noqa: E402
from shared.interpretability.interpretability_pipeline import (  # noqa: E402
    classification_regression_pdp_ice_picker_names,
    pipeline_dimensionality_reduction_is_active,
    resolve_pdp_ice_feature_against_matrix,
    transform_classification_to_model_and_display_input,
    transform_regression_to_model_and_display_input,
)
from shared.interpretability.interpretability_session import (  # noqa: E402
    ClassificationPdpDisplayEstimator,
    classification_pdp_estimator_and_data,
    regression_pdp_estimator_and_data,
)


CSV_NAMES = ['age', 'bmi', 'glucose', 'bp']


def _toy_xy(n=40, p=8, seed=0, n_classes=2, regression=False):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])
    X = X.rename(columns={'f0': 'age', 'f1': 'bmi'})
    if regression:
        y = pd.Series(X.sum(axis=1) + rng.normal(scale=0.1, size=n))
    else:
        y = pd.Series(rng.integers(0, n_classes, size=n))
    return X, y


def _clf_pipe(dimensionality_reduction='None', dr_n=3):
    return clf_pipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        LogisticRegression(max_iter=200),
        'max',
        dimensionality_reduction=dimensionality_reduction,
        dr_params={'n_components': dr_n} if dimensionality_reduction != 'None' else {},
        dr_n_features=dr_n,
    )


def _reg_pipe(dimensionality_reduction='None', dr_n=3):
    return reg_pipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        LinearRegression(),
        'max',
        dimensionality_reduction=dimensionality_reduction,
        dr_params={'n_components': dr_n} if dimensionality_reduction != 'None' else {},
        dr_n_features=dr_n,
    )


def test_resolve_stale_original_name_uses_component():
    assert resolve_pdp_ice_feature_against_matrix(
        'age', ['KPC1', 'KPC2'],
    ) == 'KPC1'
    assert resolve_pdp_ice_feature_against_matrix(
        'KPC2', ['KPC1', 'KPC2'],
    ) == 'KPC2'
    assert resolve_pdp_ice_feature_against_matrix(
        'age', ['KPC1', 'KPC2'], exclude=['KPC1'],
    ) == 'KPC2'


def test_classification_no_dr_picker_keeps_original_names():
    X, y = _toy_xy()
    pipe = _clf_pipe('None')
    pipe.fit(X, y)
    assert not pipeline_dimensionality_reduction_is_active(pipe)
    names = classification_regression_pdp_ice_picker_names(
        pipeline=pipe,
        csv_names=CSV_NAMES,
        X_sample=X.head(8),
    )
    assert names == CSV_NAMES


def test_classification_kernel_pca_picker_uses_components():
    X, y = _toy_xy()
    pipe = _clf_pipe('Kernel Principal Component Analysis', 3)
    pipe.fit(X, y)
    assert pipeline_dimensionality_reduction_is_active(pipe)
    X_model, _X_display = transform_classification_to_model_and_display_input(pipe, X)
    names = classification_regression_pdp_ice_picker_names(
        pipeline=pipe,
        csv_names=CSV_NAMES,
        X_sample=X.head(8),
    )
    assert names
    assert len(names) == X_model.shape[1]
    assert [str(name) for name in names] == [f'KPC{i + 1}' for i in range(len(names))]


def test_classification_pdp_wrapper_skipped_when_kernel_pca():
    X, y = _toy_xy()
    pipe = _clf_pipe('Kernel Principal Component Analysis', 3)
    pipe.fit(X, y)
    X_model, X_display = transform_classification_to_model_and_display_input(pipe, X)

    class _Interpret:
        gui_mode = 'classification'
        pipeline_model = pipe
        model = type('Wrap', (), {'model': pipe.named_steps['classifier']})()

    interpret = _Interpret()
    interpret.X_test = X_model
    interpret.X_display_test = X_display
    assert classification_pdp_estimator_and_data(interpret) is None
    feature = resolve_pdp_ice_feature_against_matrix('age', list(X_model.columns))
    assert feature in list(X_model.columns)


def test_classification_pdp_wrapper_kept_without_dr():
    X, y = _toy_xy()
    pipe = _clf_pipe('None')
    pipe.fit(X, y)
    X_model, X_display = transform_classification_to_model_and_display_input(pipe, X)

    class _Interpret:
        gui_mode = 'classification'
        pipeline_model = pipe
        model = type('Wrap', (), {'model': pipe.named_steps['classifier']})()

    interpret = _Interpret()
    interpret.X_test = X_model
    interpret.X_display_test = X_display
    est, X_pdp = classification_pdp_estimator_and_data(interpret)
    assert isinstance(est, ClassificationPdpDisplayEstimator)
    assert 'age' in list(X_pdp.columns)
    assert resolve_pdp_ice_feature_against_matrix('age', list(X_pdp.columns)) == 'age'


def test_regression_no_dr_picker_keeps_original_names():
    X, y = _toy_xy(regression=True)
    pipe = _reg_pipe('None')
    pipe.fit(X, y)
    assert not pipeline_dimensionality_reduction_is_active(pipe)
    names = classification_regression_pdp_ice_picker_names(
        pipeline=pipe,
        csv_names=CSV_NAMES,
        X_sample=X.head(8),
    )
    assert names == CSV_NAMES


def test_regression_kernel_pca_picker_uses_components():
    X, y = _toy_xy(regression=True)
    pipe = _reg_pipe('Kernel Principal Component Analysis', 3)
    pipe.fit(X, y)
    assert pipeline_dimensionality_reduction_is_active(pipe)
    names = classification_regression_pdp_ice_picker_names(
        pipeline=pipe,
        csv_names=CSV_NAMES,
        X_sample=X.head(8),
    )
    assert names
    assert [str(name) for name in names] == [f'KPC{i + 1}' for i in range(len(names))]


def test_regression_pdp_wrapper_skipped_when_kernel_pca():
    X, y = _toy_xy(regression=True)
    pipe = _reg_pipe('Kernel Principal Component Analysis', 3)
    pipe.fit(X, y)
    X_model, X_display = transform_regression_to_model_and_display_input(pipe, X)

    class _Interpret:
        gui_mode = 'regression'
        pipeline_model = pipe
        model = type('Wrap', (), {'model': pipe.named_steps['regressor']})()

    interpret = _Interpret()
    interpret.X_test = X_model
    interpret.X_display_test = X_display
    assert regression_pdp_estimator_and_data(interpret) is None
    feature = resolve_pdp_ice_feature_against_matrix('age', list(X_model.columns))
    assert feature in list(X_model.columns)
