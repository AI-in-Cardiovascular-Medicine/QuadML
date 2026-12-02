# -*- coding: utf-8 -*-
"""Classifier feature-importance ranking is written once per combo."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from classification.search_classification import (
    classifier_feature_importance_scores,
    write_classifier_feature_importance_txt,
)
from shared.pipeline.feature_selector import FeatureSelector


class TestFeatureImportanceTxtOnce(unittest.TestCase):
    def _tree_search(self, n_features=4):
        X = np.random.RandomState(0).randn(30, n_features)
        y = (X[:, 0] > 0).astype(int)
        pipe = Pipeline([
            ('imputation_method', SimpleImputer(strategy='mean')),
            ('scaling_method', StandardScaler()),
            ('feature_selection', FeatureSelector(
                method='Select K Best', n_features=n_features, task_type='classification',
            )),
            ('classifier', DecisionTreeClassifier(max_depth=3, random_state=0)),
        ])
        pipe.fit(X, y)

        class _Search:
            best_estimator_ = pipe

        selected = [f'f{i}' for i in range(n_features)]
        return _Search(), selected

    def test_writes_single_file_without_split_suffix(self):
        search, selected = self._tree_search()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_classifier_feature_importance_txt(
                search, selected, tmp, 'DT_demo',
            )
            self.assertIsNotNone(path)
            self.assertTrue(path.endswith('DT_demo_important_features.txt'))
            self.assertTrue(os.path.isfile(path))
            # No legacy train/test/external copies
            names = os.listdir(tmp)
            self.assertEqual(names, ['DT_demo_important_features.txt'])
            lines = open(path, encoding='utf-8').read().strip().splitlines()
            self.assertEqual(len(lines), len(selected))
            self.assertEqual(set(lines), set(selected))

    def test_linear_model_uses_abs_coef(self):
        X = np.random.RandomState(1).randn(40, 3)
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
        pipe = Pipeline([
            ('imputation_method', SimpleImputer(strategy='mean')),
            ('scaling_method', StandardScaler()),
            ('feature_selection', FeatureSelector(
                method='Select K Best', n_features=3, task_type='classification',
            )),
            ('classifier', LogisticRegression(max_iter=500)),
        ])
        pipe.fit(X, y)

        class _Search:
            best_estimator_ = pipe

        scores = classifier_feature_importance_scores(pipe.named_steps['classifier'])
        self.assertIsNotNone(scores)
        self.assertEqual(scores.size, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_classifier_feature_importance_txt(
                _Search(), ['a', 'b', 'c'], tmp, 'LR_demo',
            )
            self.assertIsNotNone(path)
            self.assertTrue(os.path.isfile(path))

    def test_returns_none_for_knn(self):
        from sklearn.neighbors import KNeighborsClassifier

        X = np.random.RandomState(2).randn(20, 3)
        y = (X[:, 0] > 0).astype(int)
        pipe = Pipeline([
            ('imputation_method', SimpleImputer(strategy='mean')),
            ('scaling_method', StandardScaler()),
            ('feature_selection', FeatureSelector(
                method='Select K Best', n_features=3, task_type='classification',
            )),
            ('classifier', KNeighborsClassifier(n_neighbors=3)),
        ])
        pipe.fit(X, y)

        class _Search:
            best_estimator_ = pipe

        with tempfile.TemporaryDirectory() as tmp:
            path = write_classifier_feature_importance_txt(
                _Search(), ['a', 'b', 'c'], tmp, 'KNN_demo',
            )
            self.assertIsNone(path)
            self.assertEqual(os.listdir(tmp), [])


if __name__ == '__main__':
    unittest.main()
