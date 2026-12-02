# -*- coding: utf-8 -*-
"""Per-class metrics must stay aligned with Class Names when a class is missing."""
from __future__ import annotations

import sys
import math
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestMulticlassPerClassLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def test_missing_class_keeps_full_vector(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.class_names = [0, 1, 2]
        # Class 1 absent from both y_true and y_pred.
        y_true = [0, 0, 2, 2]
        y_pred = [0, 2, 2, 2]
        precision, recall, f1 = probe._calculate_multiclass_metrics(y_true, y_pred)
        self.assertEqual(len(precision), 3)
        self.assertEqual(len(recall), 3)
        self.assertEqual(len(f1), 3)
        # Missing class is undefined (NaN), so macro means cover the classes present
        self.assertTrue(math.isnan(precision[1]))
        self.assertTrue(math.isnan(recall[1]))
        self.assertTrue(math.isnan(f1[1]))

if __name__ == '__main__':
    unittest.main()
