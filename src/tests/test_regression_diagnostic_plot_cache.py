# -*- coding: utf-8 -*-
"""Regression diagnostic NPZ cache is written once per subset."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from regression.regression_plots import RegressionPlots


class TestRegressionDiagnosticPlotCacheOnce(unittest.TestCase):
    def test_save_diagnostic_plot_cache_skips_identical_rewrite(self):
        plots = RegressionPlots()
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        with tempfile.TemporaryDirectory() as tmp:
            path1 = plots.save_diagnostic_plot_cache(tmp, 'stem_demo', 'train', y_true, y_pred)
            self.assertIsNotNone(path1)
            self.assertTrue(os.path.isfile(path1))
            with np.load(path1) as loaded:
                self.assertIn('train::y_true', loaded.files)
                self.assertIn('train::y_pred', loaded.files)

            with patch.object(np, 'savez', wraps=np.savez) as savez_mock:
                path2 = plots.save_diagnostic_plot_cache(tmp, 'stem_demo', 'train', y_true, y_pred)
                self.assertEqual(path1, path2)
                savez_mock.assert_not_called()

    def test_second_subset_merges_without_dropping_first(self):
        plots = RegressionPlots()
        with tempfile.TemporaryDirectory() as tmp:
            plots.save_diagnostic_plot_cache(
                tmp, 'stem_demo', 'train', np.array([1.0]), np.array([1.5]),
            )
            plots.save_diagnostic_plot_cache(
                tmp, 'stem_demo', 'test', np.array([2.0]), np.array([2.5]),
            )
            cache = os.path.join(tmp, 'stem_demo_plot_cache.npz')
            with np.load(cache) as loaded:
                self.assertEqual(set(loaded.files), {
                    'train::y_true', 'train::y_pred', 'test::y_true', 'test::y_pred',
                })

    def test_plot_methods_do_not_call_savez(self):
        plots = RegressionPlots()
        y_true = np.linspace(0, 1, 20)
        y_pred = y_true + 0.05
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(np, 'savez') as savez_mock:
                plots.plot_residuals_vs_predicted(y_true, y_pred, 'stem', tmp, subset='train')
                plots.plot_residual_distribution(
                    y_true, y_pred, 'stem', tmp, subset='train', plot_type='histogram',
                )
                plots.plot_residual_distribution(
                    y_true, y_pred, 'stem', tmp, subset='train', plot_type='qq',
                )
                plots.plot_prediction_error_distribution(
                    y_true, y_pred, 'stem', tmp, subset='train',
                )
                savez_mock.assert_not_called()

    def test_empty_selected_plots_still_writes_npz_for_live_viz(self):
        """Default GUI selected_plots=[] must still persist NPZ for Pipeline Plots."""
        from regression.search_regression import SearchMethod

        search = SearchMethod.__new__(SearchMethod)
        search.selected_plots = []
        search.external_folder = None
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 2.8])
        with tempfile.TemporaryDirectory() as tmp:
            wrote_png = search._generate_combination_diagnostic_plots(
                reg_key='stem_live',
                reg_name='AdaBoost',
                output_folder=tmp,
                regression_plot_data_train={'y_true': y_true, 'y_pred': y_pred},
                regression_plot_data_test={'y_true': y_true, 'y_pred': y_pred},
                regression_plot_data_external=None,
            )
            self.assertFalse(wrote_png)
            cache = os.path.join(tmp, 'stem_live_plot_cache.npz')
            self.assertTrue(os.path.isfile(cache), 'NPZ required for Visualization live redraw')
            with np.load(cache) as loaded:
                self.assertIn('train::y_true', loaded.files)
                self.assertIn('test::y_pred', loaded.files)
            pngs = [n for n in os.listdir(tmp) if n.endswith('.png')]
            self.assertEqual(pngs, [])


if __name__ == '__main__':
    unittest.main()
