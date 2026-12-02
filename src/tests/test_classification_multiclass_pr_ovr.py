# -*- coding: utf-8 -*-
"""Multiclass OvR PR curves + XGBoost imbalance fit params."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestMulticlassPrOvrAndXgbImbalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as search_mod
        from classification import classification_imbalance as imb
        from classification import classification_visualization as viz

        cls.search_mod = search_mod
        cls.imb = imb
        cls.viz = viz

    def test_xgboost_scale_pos_weight_binary_only(self):
        y_bin = [0] * 90 + [1] * 10
        y_multi = [0] * 70 + [1] * 20 + [2] * 10
        grid_bin = {}
        self.imb.extend_classifier_param_grid(
            'XGBoost', grid_bin, y_bin, problem_type='binary',
        )
        self.assertIn('classifier__scale_pos_weight', grid_bin)

        grid_multi = {}
        self.imb.extend_classifier_param_grid(
            'XGBoost', grid_multi, y_multi, problem_type='multiclass',
        )
        self.assertNotIn('classifier__scale_pos_weight', grid_multi)

    def test_xgboost_multiclass_balanced_weights_rule(self):
        uses = self.imb.xgboost_uses_balanced_weights
        self.assertTrue(uses('XGBoost', problem_type='multiclass', imbalance_handling_active=True))
        # SMOTE already rebalances; binary uses scale_pos_weight in the grid.
        self.assertFalse(uses(
            'XGBoost', problem_type='multiclass', imbalance_handling_active=True,
            balance_strategy=self.imb.BALANCE_STRATEGY_SMOTE,
        ))
        self.assertFalse(uses('XGBoost', problem_type='binary', imbalance_handling_active=True))
        self.assertFalse(uses('Random Forest', problem_type='multiclass', imbalance_handling_active=True))

    def test_calculate_multiclass_pr_ovr(self):
        probe = self.search_mod.SearchMethod.__new__(self.search_mod.SearchMethod)
        probe.class_names = [0, 1, 2]
        probe.n_classes = 3
        y_true = np.array([0, 0, 1, 1, 2, 2])
        # Confident scores on diagonal.
        y_proba = np.array([
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.1, 0.8],
            [0.1, 0.2, 0.7],
        ], dtype=float)
        precision_ovr, recall_ovr, ap_ovr = probe._calculate_multiclass_pr_ovr(y_true, y_proba)
        self.assertEqual(len(precision_ovr), 3)
        self.assertEqual(len(recall_ovr), 3)
        self.assertEqual(len(ap_ovr), 3)
        for ap in ap_ovr:
            self.assertIsNotNone(ap)
            self.assertGreater(float(ap), 0.5)

    def test_result_dict_includes_ap(self):
        probe = self.search_mod.SearchMethod.__new__(self.search_mod.SearchMethod)
        probe.problem_type = 'multiclass'
        d = probe._get_multiclass_result_dict(
            [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5],
            None, None, None,
            suffix='Test',
            precision_ovr=[[1, 0], [1, 0], [1, 0]],
            recall_ovr=[[0, 1], [0, 1], [0, 1]],
            ap_ovr=[0.6, 0.7, 0.8],
        )
        self.assertEqual(d['AP OVR Test'], [0.6, 0.7, 0.8])
        self.assertAlmostEqual(d['Average Precision Test'], 0.7)

    def test_extract_pr_ovr_from_row(self):
        data = {
            'Precision OVR Test': [[1.0, 0.5], [1.0, 0.4]],
            'Recall OVR Test': [[0.0, 1.0], [0.0, 1.0]],
            'AP OVR Test': [0.9, 0.8],
            'Average Precision Test': 0.85,
            'Class Labels': ['A', 'B'],
            'Problem Type': 'multiclass',
        }
        payload = self.viz.extract_pr_ovr_payload(data, 'test')
        self.assertIsNotNone(payload)
        self.assertTrue(payload.get('pr_curves'))
        self.assertAlmostEqual(payload['macro_ap'], 0.85)


if __name__ == '__main__':
    unittest.main()
