# -*- coding: utf-8 -*-
"""Classification eval-set bootstrap CIs (no refit, frozen p_t)."""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestClassificationBootstrapCi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def _binary_probe(self, *, enabled=True, n_boot=30):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = 'binary'
        probe.class_names = [0, 1]
        probe.n_classes = 2
        probe.bootstrap_ci = enabled
        probe.bootstrap_iterations = n_boot
        probe.y_train = np.array([0, 1] * 10)
        probe.y_test = np.array([0, 1] * 5)
        probe._combo_decision_threshold = 0.5
        probe._combo_decision_threshold_rule = 'manual'
        return probe

    def _multiclass_probe(self, *, enabled=True, n_boot=25):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = 'multiclass'
        probe.class_names = [0, 1, 2]
        probe.n_classes = 3
        probe.bootstrap_ci = enabled
        probe.bootstrap_iterations = n_boot
        probe.y_train = np.array([0, 1, 2] * 8)
        probe.y_test = np.array([0, 1, 2] * 4)
        return probe

    @staticmethod
    def _binary_split(n=24, seed=0):
        rng = np.random.RandomState(seed)
        y_true = rng.randint(0, 2, size=n)
        scores = np.clip(y_true.astype(float) * 0.6 + rng.rand(n) * 0.4, 0.0, 1.0)
        y_proba = np.column_stack([1.0 - scores, scores])
        y_pred = (scores >= 0.5).astype(int)
        return y_true, y_pred, y_proba

    @staticmethod
    def _multiclass_split(n=30, seed=1):
        rng = np.random.RandomState(seed)
        y_true = rng.randint(0, 3, size=n)
        logits = rng.randn(n, 3) + np.eye(3)[y_true]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        y_proba = exp / exp.sum(axis=1, keepdims=True)
        y_pred = np.argmax(y_proba, axis=1)
        return y_true, y_pred, y_proba

    def test_off_returns_empty(self):
        probe = self._binary_probe(enabled=False)
        y_true, y_pred, y_proba = self._binary_split()
        self.assertEqual(
            probe._bootstrap_classification_metric_cis(y_true, y_pred, y_proba),
            {},
        )

    def test_too_few_rows_returns_empty(self):
        probe = self._binary_probe(enabled=True)
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1])
        y_proba = np.array([[0.8, 0.2], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
        self.assertEqual(
            probe._bootstrap_classification_metric_cis(y_true, y_pred, y_proba),
            {},
        )

    def test_binary_compact_ci_columns(self):
        probe = self._binary_probe(enabled=True, n_boot=40)
        y_true, y_pred, y_proba = self._binary_split()
        row = {}
        probe._attach_bootstrap_ci_columns(
            row, y_true, y_pred, y_proba, 'Test', random_state=1,
        )
        for metric in (
            'Accuracy', 'ROC-AUC', 'Precision', 'Recall', 'F1-score',
            'Specificity', 'NPV', 'Log Loss', 'Brier Score',
        ):
            key = f'{metric} 95% CI Test'
            self.assertIn(key, row, msg=key)
            text = row[key]
            self.assertTrue(str(text).startswith('['), msg=text)
            self.assertIn(',', str(text))

    def test_multiclass_includes_ovo_not_specificity(self):
        probe = self._multiclass_probe()
        y_true, y_pred, y_proba = self._multiclass_split()
        scalars = probe._scalar_metrics_for_split(y_true, y_pred, y_proba)
        self.assertIn('ROC-AUC OvO', scalars)
        self.assertIn('Average Precision', scalars)
        self.assertNotIn('Specificity', scalars)
        self.assertNotIn('NPV', scalars)
        row = {}
        probe._attach_bootstrap_ci_columns(
            row, y_true, y_pred, y_proba, 'Train', random_state=0,
        )
        self.assertIn('ROC-AUC OvO 95% CI Train', row)
        self.assertNotIn('Specificity 95% CI Train', row)

    def test_bootstrap_does_not_retune_or_reapply_threshold(self):
        probe = self._binary_probe(enabled=True, n_boot=20)
        y_true, y_pred, y_proba = self._binary_split()
        with mock.patch.object(
            probe, '_apply_binary_hard_labels', side_effect=AssertionError('retuned p_t'),
        ):
            ci = probe._bootstrap_classification_metric_cis(y_true, y_pred, y_proba)
        self.assertIn('Accuracy 95% CI low', ci)
        self.assertLessEqual(ci['Accuracy 95% CI low'], ci['Accuracy 95% CI high'])

    def test_evaluate_methods_attach_cis(self):
        for name in ('evaluate_on_train', 'evaluate_on_test', 'evaluate_on_external'):
            src = inspect.getsource(getattr(self.mod.SearchMethod, name))
            self.assertIn('_attach_bootstrap_ci_columns', src, msg=name)

    def test_column_priority_includes_compact_ci(self):
        from shared.results.results_format import FINAL_RESULTS_COLUMN_PRIORITY

        self.assertIn('Accuracy 95% CI Train', FINAL_RESULTS_COLUMN_PRIORITY)
        self.assertIn('Accuracy 95% CI Test', FINAL_RESULTS_COLUMN_PRIORITY)
        self.assertIn('NPV 95% CI Test', FINAL_RESULTS_COLUMN_PRIORITY)
        acc_train = FINAL_RESULTS_COLUMN_PRIORITY.index('Accuracy Train')
        acc_ci = FINAL_RESULTS_COLUMN_PRIORITY.index('Accuracy 95% CI Train')
        self.assertEqual(acc_ci, acc_train + 1)

    def test_results_table_keeps_point_only_when_ci_present(self):
        from shared.results.results_format import (
            classification_split_metrics_for_row,
            format_metric_for_results_table,
        )

        row = {
            'Accuracy Test': 0.70,
            'Accuracy 95% CI Test': '[0.6100, 0.7800]',
            'Recall Test': 0.65,
        }
        values = dict(classification_split_metrics_for_row(row, 'Test'))
        self.assertEqual(values['Accuracy (test)'], 0.70)
        self.assertEqual(values['Recall (Sensitivity) (test)'], 0.65)
        self.assertNotIn('[', format_metric_for_results_table(values['Accuracy (test)']))
        self.assertEqual(row['Accuracy 95% CI Test'], '[0.6100, 0.7800]')

        combined_row = {
            'Balanced Accuracy Test': '0.95 [0.9219, 0.9661]',
            'Balanced Accuracy 95% CI Test': '[0.9219, 0.9661]',
        }
        combined = dict(classification_split_metrics_for_row(combined_row, 'Test'))
        self.assertEqual(combined['Balanced Accuracy (test)'], 0.95)
        self.assertEqual(
            format_metric_for_results_table('0.95 [0.9219, 0.9661]'),
            '0.95',
        )

    def test_results_details_append_ci_beside_point(self):
        from shared.results.results_format import format_classification_csv_details_text

        row = {
            'Accuracy Test': 0.70,
            'Accuracy 95% CI Test': '[0.6100, 0.7800]',
            'Recall Test': 0.65,
        }
        details = format_classification_csv_details_text(row)
        self.assertIn('0.70 [0.6100, 0.7800]', details)
        self.assertIn('eval-set resample', details)

    def test_results_card_old_csv_keeps_point_only(self):
        from shared.results.results_format import (
            classification_split_metrics_for_row,
            format_classification_csv_details_text,
        )

        row = {'Accuracy Train': 0.85, 'Recall Train': 0.70}
        values = dict(classification_split_metrics_for_row(row, 'Train'))
        self.assertEqual(values['Accuracy (train)'], 0.85)
        self.assertEqual(values['Recall (Sensitivity) (train)'], 0.70)
        details = format_classification_csv_details_text(row)
        self.assertNotIn('[', details)
        self.assertNotIn('eval-set resample', details)


if __name__ == '__main__':
    unittest.main()
