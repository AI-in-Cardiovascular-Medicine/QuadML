# -*- coding: utf-8 -*-
"""Balanced Accuracy is stored for binary and multiclass splits."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestBalancedAccuracyColumns(unittest.TestCase):
    def test_sklearn_binary_and_multiclass(self):
        y_true_bin = np.array([0, 0, 0, 0, 1, 1])
        y_pred_bin = np.array([0, 0, 0, 1, 1, 0])
        ba_bin = balanced_accuracy_score(y_true_bin, y_pred_bin)
        # Mean of per-class recalls.
        self.assertAlmostEqual(ba_bin, (3 / 4 + 1 / 2) / 2)

        y_true_mc = np.array([0, 0, 1, 1, 2, 2])
        y_pred_mc = np.array([0, 1, 1, 1, 2, 0])
        ba_mc = balanced_accuracy_score(y_true_mc, y_pred_mc)
        self.assertGreater(ba_mc, 0.0)
        self.assertLessEqual(ba_mc, 1.0)

    def test_search_writes_balanced_accuracy_keys(self):
        from classification import search_classification as mod
        import inspect

        src = inspect.getsource(mod.SearchMethod.evaluate_on_train)
        self.assertIn('Balanced Accuracy Train', src)
        self.assertIn('balanced_accuracy_score', src)

        src_test = inspect.getsource(mod.SearchMethod.evaluate_on_test)
        self.assertIn('Balanced Accuracy Test', src_test)

        src_ext = inspect.getsource(mod.SearchMethod.evaluate_on_external)
        self.assertIn('Balanced Accuracy External', src_ext)

    def test_results_format_lists_balanced_accuracy(self):
        from shared.results.results_format import (
            FINAL_RESULTS_COLUMN_PRIORITY,
            classification_split_metrics_for_row,
        )

        self.assertIn('Balanced Accuracy Train', FINAL_RESULTS_COLUMN_PRIORITY)
        self.assertIn('Balanced Accuracy Test', FINAL_RESULTS_COLUMN_PRIORITY)
        rows = classification_split_metrics_for_row(
            {'Balanced Accuracy Train': 0.8, 'Accuracy Train': 0.9},
            'Train',
        )
        labels = [label for label, _ in rows]
        self.assertIn('Balanced Accuracy (train)', labels)


if __name__ == '__main__':
    unittest.main()
