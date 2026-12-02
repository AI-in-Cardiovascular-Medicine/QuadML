# -*- coding: utf-8 -*-
"""Multiclass ROC-AUC OvO and Micro scalars."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestMulticlassRocAucOvoMicro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def _probe(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.class_names = [0, 1, 2]
        probe.n_classes = 3
        return probe

    def test_ovo_and_micro_match_sklearn(self):
        probe = self._probe()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_proba = np.array([
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.1, 0.7],
        ], dtype=float)
        auc_ovo, auc_micro = probe._multiclass_roc_auc_ovo_micro(y_true, y_proba)
        expected_ovo = roc_auc_score(
            y_true, y_proba, labels=probe.class_names,
            multi_class='ovo', average='macro',
        )
        expected_micro = roc_auc_score(
            y_true, y_proba, labels=probe.class_names,
            multi_class='ovr', average='micro',
        )
        self.assertAlmostEqual(auc_ovo, float(expected_ovo))
        self.assertAlmostEqual(auc_micro, float(expected_micro))

    def test_result_dict_includes_columns(self):
        probe = self._probe()
        probe.problem_type = 'multiclass'
        d = probe._get_multiclass_result_dict(
            [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5],
            None, None, None,
            suffix='Test',
            auc_ovo=0.91,
            auc_micro=0.88,
        )
        self.assertEqual(d['ROC-AUC OvO Test'], 0.91)
        self.assertEqual(d['ROC-AUC Micro Test'], 0.88)

    def test_results_format_lists_metrics(self):
        from shared.results.results_format import (
            FINAL_RESULTS_COLUMN_PRIORITY,
            classification_split_metrics_for_row,
        )

        self.assertIn('ROC-AUC OvO Test', FINAL_RESULTS_COLUMN_PRIORITY)
        self.assertIn('ROC-AUC Micro Test', FINAL_RESULTS_COLUMN_PRIORITY)
        rows = classification_split_metrics_for_row(
            {'ROC-AUC OvO Test': 0.9, 'ROC-AUC Micro Test': 0.85},
            'Test',
        )
        labels = [label for label, _ in rows]
        self.assertIn('ROC-AUC OvO (test)', labels)
        self.assertIn('ROC-AUC Micro (test)', labels)


if __name__ == '__main__':
    unittest.main()
