# -*- coding: utf-8 -*-
"""Normalizer PDP/ICE must not use column-wise display-to-model mapping."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from shared.pipeline.feature_selector import FeatureSelector
from shared.pipeline.scaling import make_scaling
from shared.interpretability.interpretability_session import (
    ClassificationPdpDisplayEstimator,
    RegressionPdpDisplayEstimator,
    classification_pdp_estimator_and_data,
    regression_pdp_estimator_and_data,
)
from shared.interpretability.interpretability_pipeline import (
    classification_display_values_to_model_frame,
    transform_classification_to_model_and_display_input,
    transform_regression_to_model_and_display_input,
)


class _NamedImputer(SimpleImputer):
    def fit(self, X, y=None):
        if hasattr(X, 'columns'):
            self._feature_columns_ = list(X.columns)
        return super().fit(X, y)


def _classification_pipe(scaler):
    return Pipeline([
        ('imputation_method', _NamedImputer(strategy='median')),
        ('scaling_method', scaler),
        ('feature_selection', FeatureSelector(
            method='Select K Best', n_features=2, task_type='classification',
        )),
        ('classifier', LogisticRegression(max_iter=500)),
    ])


def _regression_pipe(scaler):
    return Pipeline([
        ('imputation_method', _NamedImputer(strategy='median')),
        ('scaling_method', scaler),
        ('feature_selection', FeatureSelector(
            method='Select K Best', n_features=2, task_type='regression',
        )),
        ('regressor', LinearRegression()),
    ])


class TestNormalizerPdpIce(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.X_train = pd.DataFrame({
            'a': rng.randn(40),
            'b': rng.randn(40),
            'c': rng.randn(40),
        })
        self.X_test = pd.DataFrame({
            'a': rng.randn(8),
            'b': rng.randn(8),
            'c': rng.randn(8),
        })
        self.y_cls = (self.X_train['b'] > 0).astype(int).to_numpy()
        self.y_reg = self.X_train['b'].to_numpy()

    def test_classification_normalizer_falls_back_to_model_space(self):
        pipe = _classification_pipe(make_scaling(method='Normalizer', norm='l2'))
        pipe.fit(self.X_train, self.y_cls)
        X_model, X_display = transform_classification_to_model_and_display_input(
            pipe, self.X_test,
        )
        self.assertFalse(np.allclose(X_model.values, X_display.values))

        class _Interpret:
            gui_mode = 'classification'
            pipeline_model = pipe
            model = type('Wrap', (), {'model': pipe.named_steps['classifier']})()

        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display
        self.assertIsNone(classification_pdp_estimator_and_data(interpret))

    def test_regression_normalizer_falls_back_to_model_space(self):
        pipe = _regression_pipe(make_scaling(method='Normalizer', norm='l2'))
        pipe.fit(self.X_train, self.y_reg)
        X_model, X_display = transform_regression_to_model_and_display_input(
            pipe, self.X_test,
        )
        self.assertFalse(np.allclose(X_model.values, X_display.values))

        class _Interpret:
            gui_mode = 'regression'
            pipeline_model = pipe
            model = type('Wrap', (), {'model': pipe.named_steps['regressor']})()

        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display
        self.assertIsNone(regression_pdp_estimator_and_data(interpret))

    def test_classification_standard_scaler_keeps_display_adapter(self):
        pipe = _classification_pipe(make_scaling(method='Standard Scaler'))
        pipe.fit(self.X_train, self.y_cls)
        X_model, X_display = transform_classification_to_model_and_display_input(
            pipe, self.X_test,
        )

        class _Interpret:
            gui_mode = 'classification'
            pipeline_model = pipe
            model = type('Wrap', (), {'model': pipe.named_steps['classifier']})()

        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display
        est, X_pdp = classification_pdp_estimator_and_data(interpret)
        self.assertIsInstance(est, ClassificationPdpDisplayEstimator)
        np.testing.assert_allclose(X_pdp.values, X_display.values)

    def test_regression_standard_scaler_keeps_display_adapter(self):
        pipe = _regression_pipe(make_scaling(method='Standard Scaler'))
        pipe.fit(self.X_train, self.y_reg)
        X_model, X_display = transform_regression_to_model_and_display_input(
            pipe, self.X_test,
        )

        class _Interpret:
            gui_mode = 'regression'
            pipeline_model = pipe
            model = type('Wrap', (), {'model': pipe.named_steps['regressor']})()

        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display
        est, X_pdp = regression_pdp_estimator_and_data(interpret)
        self.assertIsInstance(est, RegressionPdpDisplayEstimator)
        np.testing.assert_allclose(X_pdp.values, X_display.values)

    def test_display_mapper_still_raises_for_normalizer(self):
        pipe = _classification_pipe(make_scaling(method='Normalizer', norm='l2'))
        pipe.fit(self.X_train, self.y_cls)
        with self.assertRaises(ValueError) as ctx:
            classification_display_values_to_model_frame(
                pd.DataFrame({'a': [1.0, 5.0, 20.0], 'b': [2.0, 2.0, 2.0]}),
                pipe.named_steps['scaling_method'],
                ['a', 'b', 'c'],
            )
        self.assertIn('Normalizer', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
