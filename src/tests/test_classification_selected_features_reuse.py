# -*- coding: utf-8 -*-
"""Selected-feature CSV export and prediction share one imputation."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from classification.search_classification import (
    build_selected_features_export,
    fitted_pipeline,
    impute_feature_frame,
    predict_labels_and_proba_from_imputed,
    selected_feature_names,
)
from shared.pipeline.feature_selector import FeatureSelector


class _CountingImputer(SimpleImputer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.transform_calls = 0

    def transform(self, X):
        self.transform_calls += 1
        return super().transform(X)


class _FakeFS:
    def __init__(self, selected):
        self._selected = list(selected)

    def get_selected_features(self, X):
        return [c for c in self._selected if c in X.columns]


class TestSelectedFeatureReuseImpute(unittest.TestCase):
    def test_selected_feature_names_no_transform(self):
        fs = _FakeFS(['b', 'a'])
        names = selected_feature_names(fs, ['a', 'b', 'c'])
        self.assertEqual(names, ['b', 'a'])

    def test_impute_once_then_predict_and_export(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({
            'a': rng.randn(40),
            'b': rng.randn(40),
            'c': rng.randn(40),
        })
        X.loc[0:3, 'a'] = np.nan
        y = (X['b'] > 0).astype(int).to_numpy()

        imputer = _CountingImputer(strategy='median')
        pipe = Pipeline([
            ('imputation_method', imputer),
            ('scaling_method', StandardScaler()),
            ('feature_selection', FeatureSelector(
                method='Select K Best', n_features=2, task_type='classification',
            )),
            ('classifier', LogisticRegression(max_iter=500)),
        ])
        pipe.fit(X, y)

        class _Search:
            best_estimator_ = pipe

        search = _Search()
        self.assertEqual(imputer.transform_calls, 1)  # fit path may transform

        calls_before = imputer.transform_calls
        imputed = impute_feature_frame(search, X, X.columns)
        self.assertEqual(imputer.transform_calls, calls_before + 1)

        export_df, selected = build_selected_features_export(
            search, imputed, y, sample_ids=None,
        )
        # Export must not call imputer again
        self.assertEqual(imputer.transform_calls, calls_before + 1)
        self.assertEqual(len(selected), 2)
        for col in selected:
            self.assertIn(col, export_df.columns)

        y_pred, y_proba = predict_labels_and_proba_from_imputed(search, imputed)
        # Still no extra impute
        self.assertEqual(imputer.transform_calls, calls_before + 1)
        self.assertEqual(len(y_pred), len(X))
        self.assertEqual(y_proba.shape, (len(X), 2))

        # Full predict_proba would impute again; document the saved call
        pipe.predict_proba(X)
        self.assertEqual(imputer.transform_calls, calls_before + 2)

    def test_fitted_pipeline_unwraps_search(self):
        class _Pipe:
            named_steps = {}

        class _Search:
            best_estimator_ = _Pipe()

        self.assertIs(fitted_pipeline(_Search()), _Search.best_estimator_)
        pipe = _Pipe()
        self.assertIs(fitted_pipeline(pipe), pipe)


if __name__ == '__main__':
    unittest.main()
