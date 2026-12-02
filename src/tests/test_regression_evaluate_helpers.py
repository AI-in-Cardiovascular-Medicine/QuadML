# -*- coding: utf-8 -*-
"""Shared regression evaluate helpers (metrics + result rows)."""
from __future__ import annotations

import unittest

import numpy as np

from regression.search_regression import (
    attach_regression_bootstrap_ci_columns,
    bootstrap_regression_metric_cis,
    build_regression_result_row,
    compute_regression_metrics,
)


class TestRegressionEvaluateHelpers(unittest.TestCase):
    def test_compute_regression_metrics_keys_and_perfect_fit(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        metrics = compute_regression_metrics(y, y)
        self.assertEqual(
            set(metrics),
            {
                'MAE', 'MedAE', 'Max Error',
                'MSE', 'RMSE', 'MSLE', 'RMSLE',
                'R²', 'Adjusted R²', 'Explained Variance',
                'Pearson Corr', 'Spearman Corr',
                'CCC', 'Mean Residual (Bias)',
                'MAPE', 'sMAPE',
            },
        )
        self.assertAlmostEqual(metrics['MAE'], 0.0)
        self.assertAlmostEqual(metrics['MedAE'], 0.0)
        self.assertAlmostEqual(metrics['Max Error'], 0.0)
        self.assertAlmostEqual(metrics['MSE'], 0.0)
        self.assertAlmostEqual(metrics['RMSE'], 0.0)
        self.assertAlmostEqual(metrics['MSLE'], 0.0)
        self.assertAlmostEqual(metrics['RMSLE'], 0.0)
        self.assertAlmostEqual(metrics['R²'], 1.0)
        self.assertAlmostEqual(metrics['Adjusted R²'], 1.0)
        self.assertAlmostEqual(metrics['Explained Variance'], 1.0)
        self.assertAlmostEqual(metrics['Pearson Corr'], 1.0)
        self.assertAlmostEqual(metrics['Spearman Corr'], 1.0)
        self.assertAlmostEqual(metrics['CCC'], 1.0)
        self.assertAlmostEqual(metrics['Mean Residual (Bias)'], 0.0)
        self.assertAlmostEqual(metrics['MAPE'], 0.0)
        self.assertAlmostEqual(metrics['sMAPE'], 0.0)

    def test_mape_is_percent_not_fraction(self):
        # 10% relative error on every sample gives MAPE = 10 (percent), not 0.1.
        y = np.array([1.0, 2.0, 3.0])
        pred = np.array([1.1, 2.2, 3.3])
        metrics = compute_regression_metrics(y, pred)
        self.assertAlmostEqual(metrics['MAPE'], 10.0, places=6)

    def test_mape_ignores_near_zero_targets(self):
        # A tiny true value must not produce an astronomical MAPE.
        y = np.array([1e-15, 1.0, 2.0])
        pred = np.array([0.5, 1.1, 2.1])
        metrics = compute_regression_metrics(y, pred)
        self.assertLess(metrics['MAPE'], 100.0)
        self.assertGreater(metrics['MAPE'], 0.0)

    def test_mape_nan_when_all_targets_near_zero(self):
        y = np.array([0.0, 0.0, 1e-20])
        pred = np.array([0.1, 0.2, 0.3])
        metrics = compute_regression_metrics(y, pred)
        self.assertTrue(np.isnan(metrics['MAPE']))

    def test_build_regression_result_row_splits_metric_names(self):
        metrics = {
            'MAE': 0.1, 'MedAE': 0.08, 'Max Error': 0.5,
            'MSE': 0.2, 'RMSE': 0.3, 'MSLE': 0.01, 'RMSLE': 0.1,
            'R²': 0.9, 'Adjusted R²': 0.88, 'Explained Variance': 0.91,
            'Pearson Corr': 0.94, 'Spearman Corr': 0.93,
            'CCC': 0.92, 'Mean Residual (Bias)': -0.03,
            'MAPE': 5.0, 'sMAPE': 4.7,
        }
        row = build_regression_result_row(
            reg_name='Ridge Regression',
            cleaning_method='None',
            feature_selection='Select K Best',
            imputation_label='mean_columns',
            scaling_method='StandardScaler',
            split='Test',
            metrics=metrics,
        )
        self.assertEqual(row['Regressor'], 'Ridge Regression')
        self.assertEqual(row['MAE Test'], 0.1)
        self.assertEqual(row['MedAE Test'], 0.08)
        self.assertEqual(row['Max Error Test'], 0.5)
        self.assertEqual(row['R² Test'], 0.9)
        self.assertEqual(row['Adjusted R² Test'], 0.88)
        self.assertEqual(row['Explained Variance Test'], 0.91)
        self.assertEqual(row['Pearson Corr Test'], 0.94)
        self.assertEqual(row['Spearman Corr Test'], 0.93)
        self.assertEqual(row['CCC Test'], 0.92)
        self.assertEqual(row['Mean Residual (Bias) Test'], -0.03)
        self.assertEqual(row['sMAPE Test'], 4.7)
        self.assertNotIn('Best parameters Test', row)
        self.assertNotIn('MAE Train', row)

    def test_compute_regression_metrics_msle_nan_for_negative_targets(self):
        y_true = np.array([-2.0, -1.0, 1.0, 2.0])
        y_pred = np.array([-1.5, -0.5, 1.2, 2.2])
        metrics = compute_regression_metrics(y_true, y_pred)
        self.assertTrue(np.isnan(metrics['MSLE']))
        self.assertTrue(np.isnan(metrics['RMSLE']))

    def test_build_regression_result_row_note_without_metrics(self):
        row = build_regression_result_row(
            reg_name='SVR',
            cleaning_method=None,
            feature_selection='None',
            imputation_label='None',
            scaling_method='None',
            split='External',
            note='No true labels',
        )
        self.assertEqual(row['Note'], 'No true labels')
        self.assertNotIn('MAE External', row)

    def test_bootstrap_ci_off_is_noop(self):
        y = np.linspace(1.0, 5.0, 20)
        pred = y + 0.1
        row = {'MAE Test': 0.1}
        out = attach_regression_bootstrap_ci_columns(
            row, y, pred, 'Test', n_features=2, bootstrap_ci=False, bootstrap_iterations=40,
        )
        self.assertIs(out, row)
        self.assertNotIn('MAE 95% CI Test', row)

    def test_bootstrap_ci_too_few_rows(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        pred = y + 0.2
        self.assertEqual(
            bootstrap_regression_metric_cis(y, pred, n_features=1, n_bootstrap=20),
            {},
        )

    def test_bootstrap_ci_compact_columns(self):
        rng = np.random.RandomState(0)
        y = np.linspace(1.0, 10.0, 30)
        pred = y + rng.normal(0.0, 0.4, size=30)
        row = {}
        attach_regression_bootstrap_ci_columns(
            row, y, pred, 'Train',
            n_features=2,
            bootstrap_ci=True,
            bootstrap_iterations=40,
            random_state=0,
        )
        for metric in ('MAE', 'RMSE', 'R²', 'MAPE', 'CCC'):
            key = f'{metric} 95% CI Train'
            self.assertIn(key, row, msg=key)
            self.assertTrue(str(row[key]).startswith('['), msg=row[key])

    def test_bootstrap_does_not_call_predict(self):
        y = np.linspace(1.0, 8.0, 24)
        pred = y + 0.15
        with unittest.mock.patch(
            'regression.search_regression.compute_regression_metrics',
            wraps=compute_regression_metrics,
        ) as wrapped:
            bootstrap_regression_metric_cis(y, pred, n_features=3, n_bootstrap=8)
        self.assertGreaterEqual(wrapped.call_count, 8)

    def test_evaluate_helpers_attach_cis(self):
        import inspect
        from regression import search_regression as mod

        src_internal = inspect.getsource(mod.SearchMethod._evaluate_internal_split)
        src_ext = inspect.getsource(mod.SearchMethod.evaluate_on_external)
        self.assertIn('attach_regression_bootstrap_ci_columns', src_internal)
        self.assertIn('attach_regression_bootstrap_ci_columns', src_ext)

    def test_column_priority_includes_compact_ci(self):
        from regression.regression_results_format import FINAL_RESULTS_COLUMN_PRIORITY

        self.assertIn('MAE 95% CI Train', FINAL_RESULTS_COLUMN_PRIORITY)
        self.assertIn('R² 95% CI Test', FINAL_RESULTS_COLUMN_PRIORITY)
        self.assertIn('MAPE 95% CI External', FINAL_RESULTS_COLUMN_PRIORITY)
        mae = FINAL_RESULTS_COLUMN_PRIORITY.index('MAE Train')
        mae_ci = FINAL_RESULTS_COLUMN_PRIORITY.index('MAE 95% CI Train')
        self.assertEqual(mae_ci, mae + 1)

    def test_results_table_keeps_point_only_when_ci_present(self):
        from regression.regression_results_format import regression_split_metrics_for_row
        from shared.results.results_format import format_metric_for_results_table

        row = {
            'MAE Test': 1.25,
            'MAE 95% CI Test': '[1.0100, 1.4800]',
            'RMSE Test': 1.80,
        }
        values = dict(regression_split_metrics_for_row(row, 'Test'))
        self.assertEqual(values['MAE (test)'], 1.25)
        self.assertEqual(values['RMSE (test)'], 1.80)
        self.assertNotIn('[', format_metric_for_results_table(values['MAE (test)']))
        self.assertEqual(row['MAE 95% CI Test'], '[1.0100, 1.4800]')

    def test_results_details_append_ci_beside_point(self):
        from regression.regression_results_format import format_regression_csv_details_text

        row = {
            'MAE Test': 1.25,
            'MAE 95% CI Test': '[1.0100, 1.4800]',
            'RMSE Test': 1.80,
        }
        details = format_regression_csv_details_text(row)
        self.assertIn('1.25 [1.0100, 1.4800]', details)
        self.assertIn('eval-set resample', details)

    def test_results_card_old_csv_keeps_point_only(self):
        from regression.regression_results_format import (
            format_regression_csv_details_text,
            regression_split_metrics_for_row,
        )

        row = {'MAE Train': 0.40, 'RMSE Train': 0.55}
        values = dict(regression_split_metrics_for_row(row, 'Train'))
        self.assertEqual(values['MAE (train)'], 0.40)
        details = format_regression_csv_details_text(row)
        self.assertNotIn('[', details)
        self.assertNotIn('eval-set resample', details)


if __name__ == '__main__':
    unittest.main()
