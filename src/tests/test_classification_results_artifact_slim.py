# -*- coding: utf-8 -*-
"""Slim Final_Results.csv and combo JSON; curve arrays live in the plot-cache NPZ."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestClassificationResultsArtifactSlimming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod
        from shared.plots.plotting import Plotting

        cls.mod = mod
        cls.Plotting = Plotting

    def _probe(self, problem_type='binary'):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = problem_type
        probe.selected_plots = []
        probe.external_folder = tempfile.mkdtemp()
        return probe

    def test_curve_array_key_detection(self):
        self.assertTrue(self.mod.is_results_curve_array_key('TPR Train'))
        self.assertTrue(self.mod.is_results_curve_array_key('FPR Test'))
        self.assertTrue(self.mod.is_results_curve_array_key('Precision Values Train'))
        self.assertTrue(self.mod.is_results_curve_array_key('Recall Values External'))
        self.assertTrue(self.mod.is_results_curve_array_key('Confusion_matrix Train'))
        self.assertTrue(self.mod.is_results_curve_array_key('FPR OVR Train'))
        self.assertTrue(self.mod.is_results_curve_array_key('TPR OVR Test'))
        self.assertTrue(self.mod.is_results_curve_array_key('Thresholds FPR_TPR Train'))
        # Scalars / small multiclass lists stay in CSV
        self.assertFalse(self.mod.is_results_curve_array_key('Accuracy Train'))
        self.assertFalse(self.mod.is_results_curve_array_key('ROC-AUC Test'))
        self.assertFalse(self.mod.is_results_curve_array_key('Precision Test'))
        self.assertFalse(self.mod.is_results_curve_array_key('AUC OVR Train'))
        self.assertFalse(self.mod.is_results_curve_array_key('Precision per class Train'))
        self.assertFalse(self.mod.is_results_curve_array_key('F1-score Values Train'))

    def test_csv_export_excludes_curve_arrays_binary(self):
        probe = self._probe('binary')
        excluded = set(probe._csv_export_exclude_keys('Test'))
        self.assertIn('TPR Test', excluded)
        self.assertIn('FPR Test', excluded)
        self.assertIn('Precision Values Test', excluded)
        self.assertIn('Recall Values Test', excluded)
        self.assertIn('Confusion_matrix Test', excluded)
        self.assertIn('F1-score Values Test', excluded)
        self.assertIn('Thresholds FPR_TPR Test', excluded)
        self.assertIn('Thresholds Precision Recall Test', excluded)
        self.assertIn('Thresholds Precision_Recall Test', excluded)

    def test_merge_keeps_single_problem_type_and_class_labels(self):
        probe = self._probe('binary')
        probe.train_results_csv_list = [{
            'Classifier': 'DT',
            'Cleaning Method': 'IQR',
            'Feature Selection': 'Lasso',
            'Dimensionality Reduction': 'None',
            'Feature Pipeline': 'Lasso',
            'Imputation Algorithm': 'med',
            'Scaling Method': 'Std',
            'Accuracy Train': 0.9,
            'Problem Type': 'binary',
            'Class Names': [0, 1],
            'Class Labels': ['a', 'b'],
            'Total Run Time (s)': 1.0,
        }]
        probe.test_results_csv_list = [{
            'Classifier': 'DT',
            'Cleaning Method': 'IQR',
            'Feature Selection': 'Lasso',
            'Dimensionality Reduction': 'None',
            'Feature Pipeline': 'Lasso',
            'Imputation Algorithm': 'med',
            'Scaling Method': 'Std',
            'Accuracy Test': 0.8,
            'Problem Type': 'binary',
            'Class Names': [0, 1],
            'Class Labels': ['a', 'b'],
            'Thresholds Precision_Recall Test': [0.1, 0.2, 0.3],
        }]
        probe.external_results_csv_list = []
        probe.imbalance_mode = 'auto'
        probe.imbalance_handling_active = False
        probe.search_scoring = 'f1'
        probe.cv_method = 'Stratified K Fold'
        probe.has_internal_test_split = True
        probe.train_on_all_data = False
        probe.balance_strategy = 'none'
        probe.class_balance_report = None
        probe.output_folder = tempfile.mkdtemp()
        probe.should_generate_plot = lambda _name: False
        probe.merge_and_save_to_csv()
        out = os.path.join(probe.output_folder, 'Final_Results.csv')
        self.assertTrue(os.path.isfile(out))
        df = pd.read_csv(out)
        self.assertIn('Problem Type', df.columns)
        self.assertNotIn('Problem Type_train', df.columns)
        self.assertNotIn('Problem Type_test', df.columns)
        self.assertNotIn('Class Names_train', df.columns)
        self.assertNotIn('Class Labels_test', df.columns)
        self.assertNotIn('Thresholds Precision_Recall Test', df.columns)
        self.assertNotIn('Thresholds Precision Recall Test', df.columns)

    def test_csv_export_keeps_multiclass_per_class_f1(self):
        probe = self._probe('multiclass')
        excluded = set(probe._csv_export_exclude_keys('Train'))
        self.assertIn('FPR OVR Train', excluded)
        self.assertIn('TPR OVR Train', excluded)
        self.assertIn('Confusion_matrix Train', excluded)
        self.assertNotIn('F1-score Values Train', excluded)
        self.assertNotIn('AUC OVR Train', excluded)

    def test_persist_curve_cache_writes_npz_without_pngs(self):
        probe = self._probe('binary')
        plotting = self.Plotting()
        with tempfile.TemporaryDirectory() as tmp:
            plot_data = {
                'clf_key': 'DT_demo',
                'clf_name': 'Decision Tree',
                'output_folder': tmp,
                'problem_type': 'binary',
                'class_names': ['0', '1'],
                'cm_train': np.array([[5, 1], [2, 4]], dtype=float),
                'cm_test': np.array([[3, 1], [1, 3]], dtype=float),
                'roc_train_data': (
                    np.array([0.0, 0.2, 1.0]),
                    np.array([0.0, 0.8, 1.0]),
                    0.9,
                ),
                'roc_test_data': (
                    np.array([0.0, 0.3, 1.0]),
                    np.array([0.0, 0.7, 1.0]),
                    0.8,
                ),
                'pr_train_data': (
                    np.array([1.0, 0.8, 0.5]),
                    np.array([0.0, 0.5, 1.0]),
                ),
                'pr_test_data': (
                    np.array([1.0, 0.7, 0.4]),
                    np.array([0.0, 0.4, 1.0]),
                ),
                'cm_external': None,
                'roc_external_data': None,
                'pr_external_data': None,
            }
            plotting.begin_classification_plot_cache_batch()
            try:
                probe._persist_combination_curve_cache(plot_data, plotting)
            finally:
                plotting.flush_classification_plot_cache_batch()

            cache_path = self.Plotting._classification_plot_cache_path(tmp, 'DT_demo')
            self.assertTrue(os.path.isfile(cache_path))
            with np.load(cache_path, allow_pickle=True) as loaded:
                keys = set(loaded.files)
            self.assertIn('train::roc_curve::fpr', keys)
            self.assertIn('train::roc_curve::tpr', keys)
            self.assertIn('test::precision_recall::precision', keys)
            self.assertIn('train::confusion_matrix::cm', keys)
            pngs = [n for n in os.listdir(tmp) if n.lower().endswith('.png')]
            self.assertEqual(pngs, [])

    def test_generate_plots_persists_cache_when_no_pngs_requested(self):
        probe = self._probe('multiclass')
        probe.selected_plots = []
        plotting = self.Plotting()
        with tempfile.TemporaryDirectory() as tmp:
            plot_data = {
                'clf_key': 'RF_mc',
                'clf_name': 'Random Forest',
                'output_folder': tmp,
                'problem_type': 'multiclass',
                'class_names': ['a', 'b', 'c'],
                'cm_train': np.eye(3),
                'cm_test': np.eye(3),
                'roc_train_data': (None, None, 0.7),
                'roc_test_data': (None, None, 0.65),
                'roc_train_ovr': (
                    [np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])],
                    [np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])],
                    [0.5, 0.6, 0.7],
                ),
                'roc_test_ovr': (
                    [np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])],
                    [np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])],
                    [0.4, 0.5, 0.6],
                ),
                'pr_train_data': (None, None),
                'pr_test_data': (None, None),
                'cm_external': None,
                'roc_external_data': None,
                'pr_external_data': None,
                'roc_external_ovr': None,
            }
            with mock.patch.object(probe, '_generate_combination_plots_body') as body:
                probe._generate_combination_plots(plot_data, plotting)
                body.assert_not_called()
            cache_path = self.Plotting._classification_plot_cache_path(tmp, 'RF_mc')
            self.assertTrue(os.path.isfile(cache_path))
            with np.load(cache_path, allow_pickle=True) as loaded:
                self.assertIn('train::roc_curve_ovr::fpr_ovr', loaded.files)
                self.assertIn('test::confusion_matrix::cm', loaded.files)


if __name__ == '__main__':
    unittest.main()
