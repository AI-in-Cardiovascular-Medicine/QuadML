# -*- coding: utf-8 -*-
"""Binary Precision/Recall/F1 scalars must be hard-label, not PR-curve means."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_curve

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestBinaryHardLabelPrf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def _probe(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.class_names = [0, 1]
        return probe

    def test_hard_label_matches_sklearn_binary(self):
        probe = self._probe()
        y_true = np.array([0, 0, 1, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        p, r, f = probe._binary_hard_label_prf(y_true, y_pred)
        self.assertAlmostEqual(
            p, precision_score(y_true, y_pred, average='binary', pos_label=1),
        )
        self.assertAlmostEqual(
            r, recall_score(y_true, y_pred, average='binary', pos_label=1),
        )
        self.assertAlmostEqual(
            f, f1_score(y_true, y_pred, average='binary', pos_label=1),
        )

    def test_hard_label_differs_from_pr_curve_mean(self):
        probe = self._probe()
        y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0])
        # Scores that yield a non-trivial PR curve.
        y_score = np.array([0.1, 0.6, 0.9, 0.8, 0.4, 0.2, 0.7, 0.3])
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)
        curve_mean_p = float(np.mean(prec_curve))
        hard_p, _, _ = probe._binary_hard_label_prf(y_true, y_pred)
        self.assertNotAlmostEqual(hard_p, curve_mean_p, places=5)

    def test_pr_curve_f1_values_shape(self):
        p = np.array([1.0, 0.5, 0.0])
        r = np.array([0.0, 0.5, 1.0])
        f1 = self.mod.SearchMethod._pr_curve_f1_values(p, r)
        self.assertEqual(len(f1), 3)
        self.assertAlmostEqual(float(f1[1]), 0.5)

    def test_binary_curves_accept_labels_1_and_2(self):
        """ROC/PR curves must pass pos_label when y is {1, 2} (not {0, 1})."""
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.class_names = [1, 2]
        pos = probe._binary_positive_label()
        self.assertEqual(pos, 2)

        y_true = np.array([1, 1, 2, 2, 2, 1])
        y_score = np.array([0.1, 0.4, 0.9, 0.8, 0.7, 0.2])
        # Would raise ValueError without pos_label.
        fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=pos)
        prec, rec, _ = precision_recall_curve(y_true, y_score, pos_label=pos)
        self.assertGreater(len(fpr), 0)
        self.assertGreater(len(prec), 0)
        p, r, f = probe._binary_hard_label_prf(
            y_true, np.array([1, 2, 2, 2, 1, 1]),
        )
        self.assertTrue(np.isfinite(p) and np.isfinite(r) and np.isfinite(f))


if __name__ == '__main__':
    unittest.main()
