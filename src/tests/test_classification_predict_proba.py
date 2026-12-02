# -*- coding: utf-8 -*-
"""Unit tests for single-pass predict_proba label derivation."""
from __future__ import annotations

import unittest

import numpy as np

from classification.search_classification import (
    labels_from_predict_proba,
    predict_labels_and_proba,
    resolve_estimator_classes,
)


class _FakeEstimator:
    def __init__(self, classes, proba):
        self.classes_ = np.asarray(classes)
        self._proba = np.asarray(proba, dtype=float)

    def predict_proba(self, X):
        n = len(X) if hasattr(X, '__len__') else self._proba.shape[0]
        return self._proba[:n]


class TestPredictLabelsAndProba(unittest.TestCase):
    def test_binary_argmax_matches_classes(self):
        classes = np.array([0, 1])
        proba = np.array([
            [0.9, 0.1],
            [0.2, 0.8],
            [0.55, 0.45],
        ])
        pred = labels_from_predict_proba(proba, classes)
        np.testing.assert_array_equal(pred, [0, 1, 0])

    def test_multiclass_string_labels(self):
        classes = np.array(['a', 'b', 'c'])
        proba = np.array([
            [0.1, 0.7, 0.2],
            [0.8, 0.1, 0.1],
            [0.2, 0.2, 0.6],
        ])
        pred = labels_from_predict_proba(proba, classes)
        np.testing.assert_array_equal(pred, ['b', 'a', 'c'])

    def test_predict_labels_and_proba_single_call(self):
        proba = np.array([[0.1, 0.9], [0.6, 0.4]])
        est = _FakeEstimator([0, 1], proba)
        calls = {'n': 0}
        orig = est.predict_proba

        def counted(X):
            calls['n'] += 1
            return orig(X)

        est.predict_proba = counted
        y_pred, y_proba = predict_labels_and_proba(est, [[0], [1]])
        self.assertEqual(calls['n'], 1)
        np.testing.assert_array_equal(y_pred, [1, 0])
        np.testing.assert_allclose(y_proba, proba)

    def test_resolve_classes_from_best_estimator_pipeline(self):
        class _Clf:
            classes_ = np.array([2, 5])

        class _Pipe:
            named_steps = {'classifier': _Clf()}

        class _Search:
            best_estimator_ = _Pipe()

        classes = resolve_estimator_classes(_Search())
        np.testing.assert_array_equal(classes, [2, 5])

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            labels_from_predict_proba(
                np.array([[0.5, 0.5]]),
                np.array([0, 1, 2]),
            )


if __name__ == '__main__':
    unittest.main()
