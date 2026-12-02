# -*- coding: utf-8 -*-
"""Unit tests for classification imbalance helpers."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

# Load module directly: classification/__init__.py pulls in heavy search/shap deps.
_MODULE_PATH = _CODE_DIR / 'classification' / 'classification_imbalance.py'
_spec = importlib.util.spec_from_file_location('classification_imbalance_under_test', _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
_ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ci)

analyze_class_balance = _ci.analyze_class_balance
extend_classifier_param_grid = _ci.extend_classifier_param_grid
format_imbalance_status_message = _ci.format_imbalance_status_message
get_search_scoring = _ci.get_search_scoring
IMBALANCE_MODE_AUTO = _ci.IMBALANCE_MODE_AUTO
IMBALANCE_MODE_OFF = _ci.IMBALANCE_MODE_OFF
IMBALANCE_MODE_ON = _ci.IMBALANCE_MODE_ON
BALANCE_STRATEGY_NONE = _ci.BALANCE_STRATEGY_NONE
BALANCE_STRATEGY_SMOTE = _ci.BALANCE_STRATEGY_SMOTE
normalize_imbalance_mode = _ci.normalize_imbalance_mode
normalize_balance_strategy = _ci.normalize_balance_strategy
resolve_effective_cv_method = _ci.resolve_effective_cv_method
should_apply_imbalance_handling = _ci.should_apply_imbalance_handling
write_imbalance_run_config = _ci.write_imbalance_run_config
xgboost_scale_pos_weight = _ci.xgboost_scale_pos_weight


class TestClassificationImbalance(unittest.TestCase):
    def test_balanced_binary(self):
        y = [0, 1] * 50
        report = analyze_class_balance(y)
        self.assertTrue(report['applicable'])
        self.assertFalse(report['is_imbalanced'])
        self.assertAlmostEqual(report['minority_proportion'], 0.5)

    def test_imbalanced_binary(self):
        y = [0] * 95 + [1] * 5
        report = analyze_class_balance(y)
        self.assertTrue(report['is_imbalanced'])
        self.assertAlmostEqual(report['minority_proportion'], 0.05)
        self.assertAlmostEqual(report['imbalance_ratio'], 19.0)

    def test_single_class_not_applicable(self):
        report = analyze_class_balance([1, 1, 1])
        self.assertFalse(report['applicable'])
        self.assertIsNone(format_imbalance_status_message(report))

    def test_format_imbalance_message(self):
        y = [0] * 90 + [1] * 10
        report = analyze_class_balance(y)
        message = format_imbalance_status_message(report)
        self.assertIsNotNone(message)
        self.assertIn('⚠ Imbalanced classes detected', message)
        self.assertIn('Class Imbalance Handling to Auto in Hyperparameter Tuning', message)
        self.assertIn('F1 / MCC on the test split', message)

    def test_format_balanced_message(self):
        report = analyze_class_balance(pd.Series(['A'] * 40 + ['B'] * 60))
        message = format_imbalance_status_message(report)
        self.assertIsNotNone(message)
        self.assertIn('looks balanced', message)

    def test_should_apply_auto_mode(self):
        balanced = analyze_class_balance([0, 1] * 50)
        imbalanced = analyze_class_balance([0] * 90 + [1] * 10)
        self.assertFalse(should_apply_imbalance_handling(IMBALANCE_MODE_AUTO, balanced))
        self.assertTrue(should_apply_imbalance_handling(IMBALANCE_MODE_AUTO, imbalanced))
        self.assertFalse(should_apply_imbalance_handling(IMBALANCE_MODE_OFF, imbalanced))
        self.assertTrue(should_apply_imbalance_handling(IMBALANCE_MODE_ON, balanced))

    def test_resolve_effective_cv_method(self):
        self.assertEqual(
            resolve_effective_cv_method('Shuffle Split'),
            'Stratified Shuffle Split',
        )
        self.assertEqual(
            resolve_effective_cv_method('K-Fold'),
            'Stratified K Fold',
        )
        self.assertEqual(
            resolve_effective_cv_method('Stratified K Fold'),
            'Stratified K Fold',
        )
        self.assertEqual(
            resolve_effective_cv_method('Leave One Out'),
            'Stratified K Fold',
        )

    def test_get_search_scoring(self):
        self.assertEqual(get_search_scoring('binary'), 'roc_auc')
        self.assertEqual(get_search_scoring('multiclass'), 'roc_auc_ovr')

    def test_extend_classifier_param_grid(self):
        grid = {}
        y = [0] * 90 + [1] * 10
        extend_classifier_param_grid('Logistic Regression', grid, y, problem_type='binary')
        self.assertEqual(grid['classifier__class_weight'], [None, 'balanced'])

        xgb_grid = {}
        extend_classifier_param_grid('XGBoost', xgb_grid, y, problem_type='binary')
        self.assertIn('classifier__scale_pos_weight', xgb_grid)
        self.assertEqual(xgb_grid['classifier__scale_pos_weight'], [1, 9.0])

    def test_xgboost_scale_pos_weight(self):
        self.assertAlmostEqual(xgboost_scale_pos_weight([0] * 90 + [1] * 10), 9.0)
        self.assertIsNone(xgboost_scale_pos_weight([0, 1, 0, 1]))

    def test_xgboost_scale_pos_weight_positive_majority(self):
        # Positive (code 1) is the majority, so the weight must be below 1.
        self.assertAlmostEqual(xgboost_scale_pos_weight([0] * 20 + [1] * 80), 0.25)
        self.assertAlmostEqual(xgboost_scale_pos_weight(pd.Series([1] * 80 + [0] * 20 + [np.nan])), 0.25)
        grid = {}
        extend_classifier_param_grid('XGBoost', grid, [0] * 20 + [1] * 80, problem_type='binary')
        self.assertEqual(grid['classifier__scale_pos_weight'], [1, 0.25])

    def test_xgboost_scale_pos_weight_non_01_labels_use_larger_label(self):
        self.assertAlmostEqual(xgboost_scale_pos_weight([2] * 30 + [5] * 10), 3.0)

    def test_write_imbalance_run_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_imbalance_run_config(tmp, {'is_imbalanced': True})
            self.assertTrue(path and Path(path).is_file())
            with open(path, encoding='utf-8') as handle:
                payload = json.load(handle)
            self.assertTrue(payload['is_imbalanced'])

    def test_normalize_imbalance_mode(self):
        self.assertEqual(normalize_imbalance_mode('on'), IMBALANCE_MODE_ON)
        self.assertEqual(normalize_imbalance_mode('Auto (recommended)'), IMBALANCE_MODE_AUTO)

    def test_format_class_distribution_short(self):
        report = analyze_class_balance([0] * 90 + [1] * 10)
        text = _ci.format_class_distribution_short(report)
        self.assertIn('10.0%', text)

    def test_imbalance_run_metadata_columns(self):
        report = analyze_class_balance([0] * 90 + [1] * 10)
        meta = _ci.imbalance_run_metadata_columns(
            imbalance_mode=IMBALANCE_MODE_AUTO,
            imbalance_handling_active=True,
            search_scoring='f1',
            effective_cv_method='Stratified K Fold',
            balance_strategy=BALANCE_STRATEGY_NONE,
            class_balance_report=report,
        )
        self.assertEqual(meta['Search scoring'], 'f1')
        self.assertEqual(meta['Imbalance handling active'], 'Yes')
        self.assertEqual(meta['Class balance strategy'], BALANCE_STRATEGY_NONE)

    def test_format_imbalance_results_banner(self):
        report = analyze_class_balance([0] * 90 + [1] * 10)
        text = _ci.format_imbalance_results_banner({
            'imbalance_mode': IMBALANCE_MODE_AUTO,
            'imbalance_handling_active': True,
            'search_scoring': 'f1',
            'effective_cv_method': 'Stratified K Fold',
            'balance_strategy': BALANCE_STRATEGY_SMOTE,
            'class_balance': report,
        })
        self.assertIn('handling was active', text)
        self.assertIn('f1', text)
        self.assertIn('SMOTE', text)

    def test_load_class_balance_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _ci.write_imbalance_run_config(tmp, {'imbalance_handling_active': True})
            self.assertTrue(path)
            loaded = _ci.load_class_balance_report(tmp)
            self.assertTrue(loaded.get('imbalance_handling_active'))

    def test_normalize_balance_strategy(self):
        self.assertEqual(normalize_balance_strategy('smote'), BALANCE_STRATEGY_SMOTE)
        self.assertEqual(normalize_balance_strategy('off'), BALANCE_STRATEGY_NONE)

    def test_imbalance_handling_active_from_row(self):
        self.assertTrue(_ci.imbalance_handling_active_from_row({'Imbalance handling active': 'Yes'}))
        self.assertFalse(_ci.imbalance_handling_active_from_row({'Imbalance handling active': 'No'}))

    def test_sort_pipeline_results_for_display(self):
        """Cards are ordered by CV Score (the actual selection score), not
        by Test/External metrics."""
        results = [
            {
                'type': 'csv',
                'data': {'CV Score': 0.80, 'Accuracy Test': 0.95},
            },
            {
                'type': 'csv',
                'data': {'CV Score': 0.90, 'Accuracy Test': 0.70},
            },
        ]
        sorted_results = _ci.sort_pipeline_results_for_display(results)
        self.assertEqual(sorted_results[0]['data']['CV Score'], 0.90)

    def test_sort_pipeline_results_for_display_keeps_order_without_cv_score(self):
        """Older saved results (no CV Score anywhere) keep their original order."""
        results = [
            {'type': 'csv', 'data': {'Accuracy Test': 0.70}},
            {'type': 'csv', 'data': {'Accuracy Test': 0.95}},
        ]
        sorted_results = _ci.sort_pipeline_results_for_display(results)
        self.assertEqual([r['data']['Accuracy Test'] for r in sorted_results], [0.70, 0.95])

    def test_format_classification_ranking_note(self):
        note = _ci.format_classification_ranking_note(uses_cv_rank=False)
        self.assertIn('not ranked', note)
        self.assertNotIn('F1', note)


if __name__ == '__main__':
    unittest.main()
