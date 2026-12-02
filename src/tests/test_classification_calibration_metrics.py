# -*- coding: utf-8 -*-
"""Classification calibration metrics: Brier Score and ECE."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestClassificationCalibrationMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def _binary_probe(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = 'binary'
        probe.class_names = [0, 1]
        return probe

    def _multiclass_probe(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = 'multiclass'
        probe.class_names = [0, 1, 2]
        return probe

    def test_brier_binary_perfect_is_zero(self):
        probe = self._binary_probe()
        y_true = np.array([0, 1, 0, 1])
        y_proba = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=float)
        self.assertAlmostEqual(probe._brier_score_for_split(y_true, y_proba), 0.0, places=12)

    def test_ece_binary_perfect_is_zero(self):
        probe = self._binary_probe()
        y_true = np.array([0, 1, 0, 1])
        y_proba = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=float)
        self.assertAlmostEqual(probe._ece_for_split(y_true, y_proba, n_bins=10), 0.0, places=12)

    def test_multiclass_brier_and_ece_reasonable(self):
        probe = self._multiclass_probe()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_proba = np.array([
            [0.75, 0.20, 0.05],
            [0.60, 0.30, 0.10],
            [0.15, 0.70, 0.15],
            [0.20, 0.65, 0.15],
            [0.10, 0.20, 0.70],
            [0.20, 0.20, 0.60],
        ], dtype=float)
        brier = probe._brier_score_for_split(y_true, y_proba)
        ece = probe._ece_for_split(y_true, y_proba, n_bins=10)
        self.assertIsNotNone(brier)
        self.assertIsNotNone(ece)
        self.assertGreaterEqual(brier, 0.0)
        self.assertLessEqual(brier, 1.0)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_calibration_curve_points_are_valid(self):
        probe = self._multiclass_probe()
        y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2])
        y_proba = np.array([
            [0.80, 0.10, 0.10],
            [0.55, 0.35, 0.10],
            [0.10, 0.75, 0.15],
            [0.20, 0.65, 0.15],
            [0.10, 0.20, 0.70],
            [0.20, 0.20, 0.60],
            [0.45, 0.30, 0.25],
            [0.30, 0.40, 0.30],
            [0.25, 0.35, 0.40],
        ], dtype=float)
        x, y, ci_lower, ci_upper = probe._calibration_curve_points_for_split(
            y_true, y_proba, n_bins=5,
        )
        self.assertIsNotNone(x)
        self.assertIsNotNone(y)
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(x), len(ci_lower))
        self.assertEqual(len(x), len(ci_upper))
        self.assertGreater(len(x), 0)
        self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in x))
        self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in y))
        self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in ci_lower))
        self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in ci_upper))
        for lo, mid, hi in zip(ci_lower, y, ci_upper):
            self.assertLessEqual(lo, mid + 1e-9)
            self.assertLessEqual(mid, hi + 1e-9)

    def test_n_bins_depends_on_dataset_size(self):
        cls = self.mod.SearchMethod
        self.assertEqual(cls._calibration_n_bins_for_n_samples(999), 5)
        self.assertEqual(cls._calibration_n_bins_for_n_samples(1000), 10)
        self.assertEqual(cls._calibration_n_bins_for_n_samples(0), 5)
        probe = self._binary_probe()
        probe.y_train = np.zeros(800)
        probe.y_test = np.zeros(100)
        self.assertEqual(probe._calibration_n_bins(), 5)
        probe.y_test = np.zeros(200)
        self.assertEqual(probe._calibration_n_bins(), 10)

    def test_quantile_bins_are_equal_mass(self):
        scores = np.linspace(0.01, 0.99, 100)
        ids = self.mod.SearchMethod._quantile_bin_ids(scores, n_bins=5)
        counts = [int(np.sum(ids == i)) for i in range(5)]
        self.assertEqual(sum(counts), 100)
        self.assertTrue(all(c == 20 for c in counts))

    def test_tied_scores_collapse_quantile_bins(self):
        ids = self.mod.SearchMethod._quantile_bin_ids(np.full(50, 0.4), n_bins=10)
        self.assertEqual(len(set(int(i) for i in ids.tolist())), 1)

    def test_ece_matches_curve_quantile_bins(self):
        probe = self._binary_probe()
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=40)
        p_pos = rng.uniform(0.05, 0.95, size=40)
        y_proba = np.column_stack([1.0 - p_pos, p_pos])
        x, y, _ci_lower, _ci_upper = probe._calibration_curve_points_for_split(
            y_true, y_proba, n_bins=5,
        )
        ece = probe._ece_for_split(y_true, y_proba, n_bins=5)
        conf, obs = probe._calibration_scores_and_outcomes(y_true, y_proba)
        stats = probe._binned_calibration_stats(conf, obs, 5)
        expected = sum(
            abs(mp - fr) * (cnt / float(len(conf))) for mp, fr, cnt, _lo, _hi in stats
        )
        self.assertEqual(len(x), len(stats))
        self.assertAlmostEqual(ece, expected, places=12)

    def test_wilson_score_interval_matches_statsmodels(self):
        from statsmodels.stats.proportion import proportion_confint

        lo, hi = self.mod.SearchMethod._wilson_score_interval(0.4, 20.0)
        ref_lo, ref_hi = proportion_confint(8, 20, method='wilson')
        self.assertAlmostEqual(lo, ref_lo, places=4)
        self.assertAlmostEqual(hi, ref_hi, places=4)

    def test_wilson_score_interval_widens_as_n_shrinks(self):
        lo_big, hi_big = self.mod.SearchMethod._wilson_score_interval(0.5, 1000.0)
        lo_small, hi_small = self.mod.SearchMethod._wilson_score_interval(0.5, 10.0)
        self.assertGreater(hi_small - lo_small, hi_big - lo_big)

    def test_wilson_score_interval_handles_zero_n(self):
        lo, hi = self.mod.SearchMethod._wilson_score_interval(0.5, 0.0)
        self.assertTrue(np.isnan(lo))
        self.assertTrue(np.isnan(hi))

    def test_binned_calibration_stats_ci_bracket_observed_rate(self):
        probe = self._binary_probe()
        rng = np.random.default_rng(1)
        y_true = rng.integers(0, 2, size=200)
        p_pos = rng.uniform(0.02, 0.98, size=200)
        y_proba = np.column_stack([1.0 - p_pos, p_pos])
        conf, obs = probe._calibration_scores_and_outcomes(y_true, y_proba)
        stats = probe._binned_calibration_stats(conf, obs, 5)
        self.assertGreater(len(stats), 0)
        for _mean_pred, observed_rate, count, ci_lower, ci_upper in stats:
            self.assertGreaterEqual(count, 1)
            self.assertLessEqual(ci_lower, observed_rate + 1e-9)
            self.assertLessEqual(observed_rate, ci_upper + 1e-9)
            self.assertGreaterEqual(ci_lower, 0.0)
            self.assertLessEqual(ci_upper, 1.0)

    def test_calibration_lowess_curve_is_sorted_and_bounded(self):
        probe = self._binary_probe()
        rng = np.random.default_rng(2)
        y_true = rng.integers(0, 2, size=150)
        p_pos = rng.uniform(0.01, 0.99, size=150)
        y_proba = np.column_stack([1.0 - p_pos, p_pos])
        x, y = probe._calibration_lowess_curve(y_true, y_proba)
        self.assertIsNotNone(x)
        self.assertIsNotNone(y)
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(x), 150)
        self.assertTrue(all(a <= b for a, b in zip(x, x[1:])))
        self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in y))

    def test_calibration_lowess_curve_needs_min_samples(self):
        probe = self._binary_probe()
        y_true = np.array([0, 1, 0])
        y_proba = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
        x, y = probe._calibration_lowess_curve(y_true, y_proba)
        self.assertIsNone(x)
        self.assertIsNone(y)

    def test_search_methods_include_columns(self):
        import inspect

        src_train = inspect.getsource(self.mod.SearchMethod.evaluate_on_train)
        self.assertIn('Brier Score Train', src_train)
        self.assertIn('ECE Train', src_train)

        src_test = inspect.getsource(self.mod.SearchMethod.evaluate_on_test)
        self.assertIn('Brier Score Test', src_test)
        self.assertIn('ECE Test', src_test)

        src_ext = inspect.getsource(self.mod.SearchMethod.evaluate_on_external)
        self.assertIn('Brier Score External', src_ext)
        self.assertIn('ECE External', src_ext)

    def test_coerce_curve_array_handles_ndarrays(self):
        from classification.classification_visualization import coerce_curve_array

        arr = np.array([0.1, 0.5, 0.9], dtype=float)
        out = coerce_curve_array(arr)
        np.testing.assert_array_equal(out, arr)
        self.assertEqual(coerce_curve_array(None).size, 0)

    def test_results_format_lists_calibration_metrics(self):
        from shared.results.results_format import (
            FINAL_RESULTS_COLUMN_PRIORITY,
            classification_split_metrics_for_row,
        )

        self.assertIn('Brier Score Train', FINAL_RESULTS_COLUMN_PRIORITY)
        self.assertIn('ECE Test', FINAL_RESULTS_COLUMN_PRIORITY)
        rows = classification_split_metrics_for_row(
            {'Brier Score Train': 0.12, 'ECE Train': 0.03},
            'Train',
        )
        labels = [label for label, _ in rows]
        self.assertIn('Brier score (train)', labels)
        self.assertIn('ECE (train)', labels)


if __name__ == '__main__':
    unittest.main()
