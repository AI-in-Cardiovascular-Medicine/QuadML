# -*- coding: utf-8 -*-
"""Survival align must not NaN-pad before row-wise Normalizer."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared.pipeline.scaling import SurvivalScalingStep  # noqa: E402
from survival_interpretability_pipeline import (  # noqa: E402
    align_survival_pipeline_input,
    transform_survival_to_model_and_display_input,
)


class _NamedImputeStep:
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_columns_ = list(X_df.columns)
        return self

    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols = getattr(self, 'feature_columns_', list(X_df.columns))
        return X_df.reindex(columns=cols)


class _FSStep:
    def __init__(self, keep):
        self.keep = list(keep)
        self.selected_columns_ = list(keep)
        self.feature_columns_ = None
        self._inner = type('Inner', (), {'selector': None})()

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_columns_ = list(X.columns)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.keep]
        cols = getattr(self, 'feature_columns_', []) or []
        arr = np.asarray(X, dtype=float)
        idx = [cols.index(c) for c in self.keep]
        return arr[:, idx]

    def get_selected_features(self, X):
        return list(self.keep)


class _DummySurvivalModel:
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def _survival_pipe(*, method: str) -> Pipeline:
    return Pipeline([
        ('imputation_method', _NamedImputeStep()),
        ('scaling_method', SurvivalScalingStep(method=method, norm='l2')),
        ('feature_selection', _FSStep(['age', 'score'])),
        ('survival_model', _DummySurvivalModel()),
    ])


class TestSurvivalNormalizerPadding(unittest.TestCase):
    def setUp(self):
        self.X_full = pd.DataFrame({
            'age': [40.0, 50.0, 60.0, 70.0],
            'score': [10.0, 20.0, 30.0, 40.0],
            'noise': [1.0, 2.0, 3.0, 4.0],
        })

    def test_align_raises_when_padding_before_normalizer(self):
        pipe = _survival_pipe(method='Normalizer')
        pipe.fit(self.X_full, y=None)
        with self.assertRaises(ValueError) as ctx:
            align_survival_pipeline_input(
                self.X_full[['age', 'score']],
                list(self.X_full.columns),
                scale_step=pipe.named_steps['scaling_method'],
            )
        self.assertIn('Normalizer', str(ctx.exception))

    def test_align_pads_for_standard_scaler(self):
        pipe = _survival_pipe(method='Standard Scaler')
        pipe.fit(self.X_full, y=None)
        out = align_survival_pipeline_input(
            self.X_full[['age', 'score']],
            list(self.X_full.columns),
            scale_step=pipe.named_steps['scaling_method'],
        )
        self.assertEqual(list(out.columns), list(self.X_full.columns))
        self.assertTrue(out['noise'].isna().all())

    def test_transform_raises_on_selected_only_normalizer(self):
        pipe = _survival_pipe(method='Normalizer')
        pipe.fit(self.X_full, y=None)
        with self.assertRaises(ValueError) as ctx:
            transform_survival_to_model_and_display_input(
                pipe, self.X_full[['age', 'score']],
            )
        self.assertIn('Normalizer', str(ctx.exception))

    def test_transform_ok_with_full_features_normalizer(self):
        pipe = _survival_pipe(method='Normalizer')
        pipe.fit(self.X_full, y=None)
        X_model, X_display = transform_survival_to_model_and_display_input(
            pipe, self.X_full,
        )
        self.assertEqual(list(X_model.columns), ['age', 'score'])
        self.assertEqual(list(X_display.columns), ['age', 'score'])
        self.assertFalse(np.allclose(X_model.values, X_display.values))

    def test_transform_selected_only_standard_scaler_ok(self):
        pipe = _survival_pipe(method='Standard Scaler')
        pipe.fit(self.X_full, y=None)
        X_full_model, _ = transform_survival_to_model_and_display_input(
            pipe, self.X_full,
        )
        X_sel_model, _ = transform_survival_to_model_and_display_input(
            pipe, self.X_full[['age', 'score']],
        )
        np.testing.assert_allclose(
            X_full_model.values, X_sel_model.values, rtol=1e-6, atol=1e-6,
        )


if __name__ == '__main__':
    unittest.main()
