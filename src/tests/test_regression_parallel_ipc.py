# -*- coding: utf-8 -*-
"""Unit tests for Regression Parallel IPC slimming and search-end plot skips."""
from __future__ import annotations

import unittest

from regression.search_regression import (
    REGRESSION_CSV_REBUILDABLE_PLOT_TYPES,
    SearchMethod,
    build_slim_plot_ipc_payload,
    slim_regression_result_for_ipc,
)


class TestRegressionParallelIpcSlimming(unittest.TestCase):
    def test_slim_result_drops_best_parameters(self):
        raw = {
            'Regressor': 'Ridge Regression',
            'MAE Train': 0.12,
            'R² Train': 0.85,
            'Best parameters Train': {'regressor__alpha': 1.0, 'estimator': object()},
        }
        slim = slim_regression_result_for_ipc(raw)
        self.assertEqual(slim['MAE Train'], 0.12)
        self.assertEqual(slim['R² Train'], 0.85)
        self.assertEqual(slim['Regressor'], 'Ridge Regression')
        self.assertNotIn('Best parameters Train', slim)

    def test_slim_none_passthrough(self):
        self.assertIsNone(slim_regression_result_for_ipc(None))
        self.assertEqual(slim_regression_result_for_ipc({}), {})

    def test_slim_plot_payload_has_no_prediction_arrays(self):
        payload = build_slim_plot_ipc_payload(
            reg_key='stem',
            reg_name='Random Forest',
            output_folder='/tmp/out',
            plots_written=True,
            external_csv_res={
                'MAE External': 0.2,
                'Best parameters External': {'regressor__n_estimators': 100},
            },
            external_res={
                'RMSE External': 0.3,
                'Best parameters External': {'regressor__n_estimators': 100},
            },
        )
        self.assertEqual(payload['reg_key'], 'stem')
        self.assertEqual(payload['reg_name'], 'Random Forest')
        self.assertTrue(payload['plots_written'])
        self.assertNotIn('regression_plot_data_train', payload)
        self.assertNotIn('regression_plot_data_test', payload)
        self.assertNotIn('selected_features_by_values_train', payload)
        self.assertEqual(payload['external_csv_res']['MAE External'], 0.2)
        self.assertNotIn('Best parameters External', payload['external_csv_res'])
        self.assertNotIn('Best parameters External', payload['external_res'])


class TestRegressionSearchEndPlotSkip(unittest.TestCase):
    """Metrics comparison and heatmaps are CSV-rebuildable, so they are never drawn at search end."""

    def test_metrics_comparison_is_csv_rebuildable(self):
        self.assertIn('Metrics Comparison', REGRESSION_CSV_REBUILDABLE_PLOT_TYPES)
        self.assertIn('Heatmaps of Results', REGRESSION_CSV_REBUILDABLE_PLOT_TYPES)

    def test_should_generate_plot_blocks_rebuildable_types(self):
        search = SearchMethod.__new__(SearchMethod)
        search.selected_plots = [
            'Metrics Comparison',
            'Heatmaps of Results',
            'Residuals vs Predicted',
        ]
        self.assertFalse(search.should_generate_plot('Metrics Comparison'))
        self.assertFalse(search.should_generate_plot('Heatmaps of Results'))
        self.assertTrue(search.should_generate_plot('Residuals vs Predicted'))

    def test_csv_rebuildable_plot_helpers_removed_from_search(self):
        self.assertFalse(hasattr(SearchMethod, 'generate_combined_metrics_comparison_plots'))
        self.assertFalse(hasattr(SearchMethod, 'generate_external_heatmaps'))
        self.assertFalse(hasattr(SearchMethod, 'results_train_list'))


if __name__ == '__main__':
    unittest.main()
