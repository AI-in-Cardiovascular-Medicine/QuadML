# -*- coding: utf-8 -*-
"""Regression interpretability applies sequential DR; Kernel PCA copy."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REGRESSION_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _REGRESSION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from search_regression import MainPipeline  # noqa: E402
from shared.gui.feature_selection_gui import FEATURE_METHOD_SUMMARIES, FeatureSelectionGUI  # noqa: E402
from shared.interpretability.interpretability_pipeline import (  # noqa: E402
    transform_regression_to_model_and_display_input,
    transform_to_model_input,
)


def _toy_xy(n=40, p=8, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])
    y = pd.Series(X.sum(axis=1) + rng.normal(scale=0.1, size=n))
    return X, y


def _pipeline(dimensionality_reduction='Principal Component Analysis', dr_n=3):
    return MainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        LinearRegression(),
        'max',
        dimensionality_reduction=dimensionality_reduction,
        dr_params={'n_components': dr_n},
        dr_n_features=dr_n,
    )


def test_interpretability_model_space_uses_dr_components():
    X, y = _toy_xy()
    pipe = _pipeline('Principal Component Analysis', 3)
    pipe.fit(X, y)
    X_model, X_display = transform_regression_to_model_and_display_input(pipe, X)
    assert X_model.shape[1] == 3
    assert list(X_model.columns) == list(X_display.columns)
    assert X_model.shape == X_display.shape
    via_transform = transform_to_model_input(pipe, X)
    assert list(via_transform.columns) == list(X_model.columns)
    np.testing.assert_allclose(via_transform.values, X_model.values, rtol=1e-6, atol=1e-6)


def test_interpretability_kernel_pca_uses_kpc_columns():
    X, y = _toy_xy()
    pipe = _pipeline('Kernel Principal Component Analysis', 2)
    pipe.fit(X, y)
    X_model, X_display = transform_regression_to_model_and_display_input(pipe, X)
    assert X_model.shape[1] == 2
    assert [str(c) for c in X_model.columns] == [
        str(c) for c in X_display.columns
    ]
    assert [str(c) for c in X_model.columns] == ['KPC1', 'KPC2']


def test_interpretability_skips_dr_none():
    X, y = _toy_xy()
    pipe = _pipeline('None')
    pipe.fit(X, y)
    X_model, _X_display = transform_regression_to_model_and_display_input(pipe, X)
    assert X_model.shape[1] == X.shape[1]
    assert list(X_model.columns) == list(X.columns)


def test_kernel_pca_copy_mentions_regression_not_clustering_only():
    summary = FEATURE_METHOD_SUMMARIES['Kernel Principal Component Analysis']
    assert 'Classification' in summary
    assert 'Clustering' in summary
    assert 'Regression' in summary
    assert 'Clustering DR only' not in summary
    gui = FeatureSelectionGUI(SimpleNamespace(current_mode='regression'))
    text = gui.get_feature_method_description('Kernel Principal Component Analysis')
    assert 'Classification' in text
    assert 'Clustering' in text
    assert 'Regression' in text
    assert 'Clustering only' not in text
