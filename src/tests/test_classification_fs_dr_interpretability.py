# -*- coding: utf-8 -*-
"""Classification interpretability applies sequential DR; Kernel PCA copy."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLASSIFICATION_DIR = os.path.join(_CODE_DIR, 'classification')
for _path in (_CODE_DIR, _CLASSIFICATION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classification.search_classification import MainPipeline  # noqa: E402
from shared.gui.feature_selection_gui import FEATURE_METHOD_SUMMARIES, FeatureSelectionGUI  # noqa: E402
from shared.interpretability.interpretability_pipeline import (  # noqa: E402
    transform_classification_to_model_and_display_input,
    transform_to_model_input,
)


def _toy_xy(n=40, p=8, seed=0, n_classes=2):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])
    y = pd.Series(rng.integers(0, n_classes, size=n))
    return X, y


def _pipeline(dimensionality_reduction='Principal Component Analysis', dr_n=3):
    return MainPipeline.get_pipeline(
        'mean', 'Simple Imputation', {},
        'Standard Scaler', {},
        'None', {},
        LogisticRegression(max_iter=200),
        'max',
        dimensionality_reduction=dimensionality_reduction,
        dr_params={'n_components': dr_n},
        dr_n_features=dr_n,
    )


def test_interpretability_model_space_uses_dr_components():
    X, y = _toy_xy()
    pipe = _pipeline('Principal Component Analysis', 3)
    pipe.fit(X, y)
    X_model, X_display = transform_classification_to_model_and_display_input(pipe, X)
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
    X_model, X_display = transform_classification_to_model_and_display_input(pipe, X)
    assert X_model.shape[1] == 2
    assert [str(c) for c in X_model.columns] == [
        str(c) for c in X_display.columns
    ]
    assert [str(c) for c in X_model.columns] == ['KPC1', 'KPC2']


def test_interpretability_lda_uses_component_space():
    X, y = _toy_xy(n_classes=3)
    pipe = _pipeline('Linear Discriminant Analysis', 2)
    pipe.fit(X, y)
    X_model, X_display = transform_classification_to_model_and_display_input(pipe, X)
    assert X_model.shape[1] == 2
    assert list(X_model.columns) == list(X_display.columns)


def test_interpretability_skips_dr_none():
    X, y = _toy_xy()
    pipe = _pipeline('None')
    pipe.fit(X, y)
    X_model, X_display = transform_classification_to_model_and_display_input(pipe, X)
    assert X_model.shape[1] == X.shape[1]
    assert list(X_model.columns) == list(X.columns)
    assert not np.allclose(X_model.values, X_display.values)


def test_kernel_pca_copy_mentions_classification_dr():
    summary = FEATURE_METHOD_SUMMARIES['Kernel Principal Component Analysis']
    assert 'Classification' in summary
    assert 'Clustering DR only' not in summary
    gui = FeatureSelectionGUI(SimpleNamespace(current_mode='classification'))
    text = gui.get_feature_method_description('Kernel Principal Component Analysis')
    assert 'Classification' in text
    clf = FeatureSelectionGUI.get_classification_decision_guide()
    assert 'two sequential pipeline steps' in clf
    assert 'Kernel Principal Component Analysis' in clf
    assert 'Linear Discriminant Analysis' in clf
    assert 'Feature Selection × Dimensionality Reduction' in clf
    from classification.classification_explanations import (
        get_classification_interpretability_method_explanations,
        get_classification_results_metric_explanations,
    )
    interp = get_classification_interpretability_method_explanations()
    assert 'LDA' in interp or 'component space' in interp
    metrics = get_classification_results_metric_explanations()
    assert 'dimensionality' in metrics.lower()
