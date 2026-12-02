# -*- coding: utf-8 -*-
"""Write regressor feature-importance ranking once per combo."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from regression.search_regression import (
    regressor_feature_importance_scores,
    write_regressor_feature_importance_txt,
)
from shared.pipeline.feature_selector import FeatureSelector


class TestRegressorFeatureImportanceTxtOnce(unittest.TestCase):
    def _tree_search(self, n_features=4):
        rng = np.random.RandomState(0)
        X = rng.randn(40, n_features)
        y = X[:, 0] + 0.1 * rng.randn(40)
        pipe = Pipeline([
            ('imputation_method', SimpleImputer(strategy='mean')),
            ('scaling_method', StandardScaler()),
            ('feature_selection', FeatureSelector(
                method='Select K Best', n_features=n_features, task_type='regression',
            )),
            ('regressor', DecisionTreeRegressor(max_depth=3, random_state=0)),
        ])
        pipe.fit(X, y)

        class _Search:
            best_estimator_ = pipe

        selected = [f'f{i}' for i in range(n_features)]
        return _Search(), selected

    def test_writes_single_file_without_split_suffix(self):
        search, selected = self._tree_search()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_regressor_feature_importance_txt(
                search, selected, tmp, 'DT_demo',
            )
            self.assertIsNotNone(path)
            self.assertTrue(path.endswith('DT_demo_important_features.txt'))
            self.assertTrue(os.path.isfile(path))
            names = os.listdir(tmp)
            self.assertEqual(names, ['DT_demo_important_features.txt'])
            lines = open(path, encoding='utf-8').read().strip().splitlines()
            self.assertEqual(len(lines), len(selected))
            self.assertEqual(set(lines), set(selected))

    def test_linear_model_uses_abs_coef(self):
        rng = np.random.RandomState(1)
        X = rng.randn(50, 3)
        y = X[:, 0] + 0.5 * X[:, 1]
        pipe = Pipeline([
            ('imputation_method', SimpleImputer(strategy='mean')),
            ('scaling_method', StandardScaler()),
            ('feature_selection', FeatureSelector(
                method='Select K Best', n_features=3, task_type='regression',
            )),
            ('regressor', Ridge(alpha=1.0)),
        ])
        pipe.fit(X, y)

        class _Search:
            best_estimator_ = pipe

        scores = regressor_feature_importance_scores(pipe.named_steps['regressor'])
        self.assertIsNotNone(scores)
        self.assertEqual(scores.size, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_regressor_feature_importance_txt(
                _Search(), ['a', 'b', 'c'], tmp, 'Ridge_demo',
            )
            self.assertIsNotNone(path)
            self.assertTrue(os.path.isfile(path))

    def test_returns_none_for_knn(self):
        from sklearn.neighbors import KNeighborsRegressor

        rng = np.random.RandomState(2)
        X = rng.randn(30, 3)
        y = X[:, 0]
        pipe = Pipeline([
            ('imputation_method', SimpleImputer(strategy='mean')),
            ('scaling_method', StandardScaler()),
            ('feature_selection', FeatureSelector(
                method='Select K Best', n_features=3, task_type='regression',
            )),
            ('regressor', KNeighborsRegressor(n_neighbors=3)),
        ])
        pipe.fit(X, y)

        class _Search:
            best_estimator_ = pipe

        with tempfile.TemporaryDirectory() as tmp:
            path = write_regressor_feature_importance_txt(
                _Search(), ['a', 'b', 'c'], tmp, 'KNN_demo',
            )
            self.assertIsNone(path)
            self.assertEqual(os.listdir(tmp), [])


if __name__ == '__main__':
    unittest.main()
