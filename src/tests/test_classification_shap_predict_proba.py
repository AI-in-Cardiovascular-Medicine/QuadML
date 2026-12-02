# -*- coding: utf-8 -*-
"""Unit tests for classification SHAP predict_proba output (multi-class)."""
from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

# Interpretability imports alibi at module level; stub if the env cannot load it.
if 'alibi.explainers' not in sys.modules:
    sys.modules.setdefault('alibi', MagicMock())
    sys.modules['alibi.explainers'] = MagicMock()

from shared.interpretability.interpretability_session import (  # noqa: E402
    Interpret,
    default_shap_class_index,
    resolve_classification_classes,
)


class _ProbaModel:
    def __init__(self, classes, proba):
        self.classes_ = np.asarray(classes)
        self._proba = np.asarray(proba, dtype=float)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def predict_proba(self, X):
        n = len(X) if hasattr(X, '__len__') else self._proba.shape[0]
        return self._proba[:n]


class TestResolveClassificationClasses(unittest.TestCase):
    def test_prefers_model_classes_order(self):
        model = _ProbaModel(['b', 'a', 'c'], np.zeros((1, 3)))
        self.assertEqual(resolve_classification_classes(model), ['b', 'a', 'c'])

    def test_fallback_y_unique(self):
        y = pd.Series(['z', 'x', 'y', 'x'])
        self.assertEqual(resolve_classification_classes(object(), y), ['x', 'y', 'z'])

    def test_default_shap_class_index(self):
        self.assertEqual(default_shap_class_index(2), 1)
        self.assertEqual(default_shap_class_index(3), 0)
        self.assertEqual(default_shap_class_index(1), 0)


class TestShapPredictProba(unittest.TestCase):
    def _make_interpret(self, classes, proba, gui_mode='classification', class_idx=None):
        X = pd.DataFrame({'f0': [0.0, 1.0], 'f1': [1.0, 0.0]})
        y = pd.Series([classes[0], classes[-1]])
        model = _ProbaModel(classes, proba)
        interpret = Interpret(model, X, X, y, y, method='shap')
        interpret.gui_mode = gui_mode
        if class_idx is not None:
            interpret.shap_class_index = class_idx
        return interpret

    def test_binary_uses_positive_class_column(self):
        proba = np.array([[0.2, 0.8], [0.7, 0.3]])
        interpret = self._make_interpret([0, 1], proba)
        out = interpret._predict_for_shap(interpret.X_test)
        np.testing.assert_allclose(out, proba[:, 1])

    def test_multiclass_default_first_class(self):
        proba = np.array([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
        interpret = self._make_interpret([0, 1, 2], proba)
        out = interpret._predict_for_shap(interpret.X_test)
        np.testing.assert_allclose(out, proba[:, 0])

    def test_multiclass_selected_class(self):
        proba = np.array([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
        interpret = self._make_interpret([0, 1, 2], proba, class_idx=2)
        out = interpret._predict_for_shap(interpret.X_test)
        np.testing.assert_allclose(out, proba[:, 2])

    def test_regression_mode_uses_predict(self):
        proba = np.array([[0.2, 0.8], [0.7, 0.3]])
        interpret = self._make_interpret([0, 1], proba, gui_mode='regression')
        out = interpret._predict_for_shap(interpret.X_test)
        np.testing.assert_array_equal(out, interpret.model.predict(interpret.X_test))


if __name__ == '__main__':
    unittest.main()
