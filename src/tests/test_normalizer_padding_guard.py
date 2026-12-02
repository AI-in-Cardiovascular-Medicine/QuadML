# -*- coding: utf-8 -*-
"""Normalizer + NaN-padded unselected features must not rebuild X_model."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from shared.pipeline.feature_selector import FeatureSelector
from shared.pipeline.scaling import make_scaling
from shared.interpretability.interpretability_pipeline import (
    export_columns_for_selected_features_csv,
    raise_if_normalizer_would_pad,
    scaling_step_is_row_normalizer,
    transform_classification_to_model_and_display_input,
    transform_regression_to_model_and_display_input,
    transform_to_model_input,
)


class _NamedImputer(SimpleImputer):
    """SimpleImputer that records training column names for align/pad."""

    def fit(self, X, y=None):
        if hasattr(X, 'columns'):
            self._feature_columns_ = list(X.columns)
        return super().fit(X, y)


def _fs(n_features=2, *, task_type='classification'):
    return FeatureSelector(
        method='Select K Best', n_features=n_features, task_type=task_type,
    )


def _classification_pipe(*, scaler):
    return Pipeline([
        ('imputation_method', _NamedImputer(strategy='median')),
        ('scaling_method', scaler),
        ('feature_selection', _fs(2)),
        ('classifier', LogisticRegression(max_iter=500)),
    ])


def _regression_pipe(*, scaler):
    return Pipeline([
        ('imputation_method', _NamedImputer(strategy='median')),
        ('scaling_method', scaler),
        ('feature_selection', _fs(2, task_type='regression')),
        ('regressor', LinearRegression()),
    ])


class TestNormalizerPadding(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.X_full = pd.DataFrame({
            'a': rng.randn(40),
            'b': rng.randn(40),
            'c': rng.randn(40),
        })
        self.y_cls = (self.X_full['b'] > 0).astype(int).to_numpy()
        self.y_reg = self.X_full['b'].to_numpy()

    def test_scaling_step_detects_normalizer(self):
        step = make_scaling(method='Normalizer', norm='l2')
        step.fit(self.X_full)
        self.assertTrue(scaling_step_is_row_normalizer(step))
        std = make_scaling(method='Standard Scaler')
        std.fit(self.X_full)
        self.assertFalse(scaling_step_is_row_normalizer(std))

    def test_raise_when_padding_before_normalizer(self):
        step = make_scaling(method='Normalizer')
        step.fit(self.X_full)
        selected_only = self.X_full[['a', 'b']]
        with self.assertRaises(ValueError) as ctx:
            raise_if_normalizer_would_pad(
                selected_only, list(self.X_full.columns), step,
            )
        self.assertIn('Normalizer', str(ctx.exception))

    def test_no_raise_for_standard_scaler_padding(self):
        step = make_scaling(method='Standard Scaler')
        step.fit(self.X_full)
        raise_if_normalizer_would_pad(
            self.X_full[['a', 'b']], list(self.X_full.columns), step,
        )

    def test_transform_raises_on_selected_only_normalizer(self):
        pipe = _classification_pipe(scaler=make_scaling(method='Normalizer', norm='l2'))
        pipe.fit(self.X_full, self.y_cls)
        selected = list(
            pipe.named_steps['feature_selection'].get_selected_features(self.X_full)
        )
        X_sel = self.X_full[selected]
        with self.assertRaises(ValueError) as ctx:
            transform_classification_to_model_and_display_input(pipe, X_sel)
        self.assertIn('Normalizer', str(ctx.exception))

    def test_transform_ok_with_full_features_normalizer(self):
        pipe = _classification_pipe(scaler=make_scaling(method='Normalizer', norm='l2'))
        pipe.fit(self.X_full, self.y_cls)
        X_model, X_display = transform_classification_to_model_and_display_input(
            pipe, self.X_full,
        )
        imputed = pipe.named_steps['imputation_method'].transform(self.X_full)
        if hasattr(imputed, 'values'):
            imputed = np.asarray(imputed, dtype=float)
        scaled = pipe.named_steps['scaling_method'].transform(imputed)
        scaled_df = pd.DataFrame(
            scaled, columns=self.X_full.columns, index=self.X_full.index,
        )
        expected = pipe.named_steps['feature_selection'].transform(scaled_df)
        if hasattr(expected, 'values'):
            expected = np.asarray(expected, dtype=float)
        np.testing.assert_allclose(X_model.values, expected, rtol=1e-6, atol=1e-6)
        self.assertEqual(X_model.shape[1], 2)
        self.assertEqual(list(X_display.columns), list(X_model.columns))

    def test_standard_scaler_selected_only_matches_full(self):
        pipe = _classification_pipe(scaler=make_scaling(method='Standard Scaler'))
        pipe.fit(self.X_full, self.y_cls)
        selected = list(
            pipe.named_steps['feature_selection'].get_selected_features(self.X_full)
        )
        X_full_model, _ = transform_classification_to_model_and_display_input(
            pipe, self.X_full,
        )
        X_sel_model, _ = transform_classification_to_model_and_display_input(
            pipe, self.X_full[selected],
        )
        np.testing.assert_allclose(
            X_full_model.values, X_sel_model.values, rtol=1e-6, atol=1e-6,
        )

    def test_padded_normalizer_would_distort_row(self):
        """Document why the guard exists: padding changes kept-feature norms."""
        row = np.array([[3.0, 4.0, 0.0]])  # L2=5 gives [0.6, 0.8, 0]
        true = Normalizer(norm='l2').transform(row)
        # Selected-only + impute-as-mean(0) for missing c (already 0 here) is fine;
        # use a non-zero imputed filler to show distortion.
        padded = np.array([[3.0, 4.0, 12.0]])  # imputed unselected
        wrong = Normalizer(norm='l2').transform(padded)
        self.assertFalse(np.allclose(true[0, :2], wrong[0, :2]))

    def test_export_columns_normalizer_keeps_all(self):
        step = make_scaling(method='Normalizer')
        step.fit(self.X_full)
        cols = export_columns_for_selected_features_csv(
            self.X_full, ['a', 'b'], step,
        )
        self.assertEqual(cols, ['a', 'b', 'c'])

    def test_export_columns_standard_keeps_selected(self):
        step = make_scaling(method='Standard Scaler')
        step.fit(self.X_full)
        cols = export_columns_for_selected_features_csv(
            self.X_full, ['a', 'b'], step,
        )
        self.assertEqual(cols, ['a', 'b'])

    def test_classification_export_includes_all_for_normalizer(self):
        from classification.search_classification import build_selected_features_export

        pipe = _classification_pipe(scaler=make_scaling(method='Normalizer', norm='l2'))
        pipe.fit(self.X_full, self.y_cls)

        class _Search:
            best_estimator_ = pipe

        export_df, selected = build_selected_features_export(
            _Search(), self.X_full, self.y_cls,
        )
        self.assertEqual(len(selected), 2)
        for col in self.X_full.columns:
            self.assertIn(col, export_df.columns)
        # Round-trip: full export must transform without raising.
        feature_cols = [c for c in export_df.columns if c in self.X_full.columns]
        X_model, _ = transform_classification_to_model_and_display_input(
            pipe, export_df[feature_cols],
        )
        self.assertEqual(X_model.shape[1], 2)

    def test_regression_export_and_transform(self):
        from regression.search_regression import build_selected_features_export

        pipe = _regression_pipe(scaler=make_scaling(method='Normalizer', norm='l2'))
        pipe.fit(self.X_full, self.y_reg)

        class _Search:
            best_estimator_ = pipe

        export_df, selected = build_selected_features_export(
            _Search(), self.X_full, self.y_reg,
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual(
            [c for c in export_df.columns if c in self.X_full.columns],
            list(self.X_full.columns),
        )
        X_model, _ = transform_regression_to_model_and_display_input(
            pipe, export_df[list(self.X_full.columns)],
        )
        self.assertEqual(list(X_model.columns), list(selected) or list(X_model.columns))
        self.assertEqual(X_model.shape[1], 2)

    def test_transform_to_model_input_raises(self):
        pipe = _classification_pipe(scaler=make_scaling(method='Normalizer'))
        pipe.fit(self.X_full, self.y_cls)
        with self.assertRaises(ValueError):
            transform_to_model_input(pipe, self.X_full[['a', 'b']])


if __name__ == '__main__':
    unittest.main()
