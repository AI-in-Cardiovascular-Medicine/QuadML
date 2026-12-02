# -*- coding: utf-8 -*-
"""Classification decision curve analysis (Vickers net benefit)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestClassificationDecisionCurveMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def _binary_probe(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = 'binary'
        probe.class_names = [0, 1]
        return probe

    def test_thresholds_exclude_one(self):
        t = self.mod.SearchMethod._decision_curve_thresholds(0.01)
        self.assertAlmostEqual(float(t[0]), 0.0, places=10)
        self.assertLess(float(t[-1]), 1.0)
        self.assertEqual(t.size, 100)

    def test_treat_none_is_always_zero(self):
        scores = np.array([0.1, 0.4, 0.8, 0.9])
        outcomes = np.array([0.0, 0.0, 1.0, 1.0])
        payload = self.mod.SearchMethod._net_benefit_at_thresholds(
            scores, outcomes, np.array([0.0, 0.2, 0.5]),
        )
        self.assertTrue(all(abs(v) < 1e-12 for v in payload['nb_none']))

    def test_treat_all_at_prevalence_is_zero(self):
        outcomes = np.array([0.0, 0.0, 1.0, 1.0])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        payload = self.mod.SearchMethod._net_benefit_at_thresholds(
            scores, outcomes, np.array([0.5]),
        )
        self.assertAlmostEqual(payload['prevalence'], 0.5, places=12)
        self.assertAlmostEqual(payload['nb_all'][0], 0.0, places=12)

    def test_perfect_scores_match_treat_all_at_zero(self):
        y_true = np.array([0, 0, 0, 1, 1])
        y_proba = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ], dtype=float)
        probe = self._binary_probe()
        payload = probe._decision_curve_points_for_split(
            y_true, y_proba, thresholds=np.array([0.0, 0.2, 0.8]),
        )
        self.assertIsNotNone(payload)
        self.assertAlmostEqual(payload['nb_model'][0], payload['nb_all'][0], places=12)
        self.assertAlmostEqual(payload['nb_model'][0], payload['prevalence'], places=12)
        # Perfect ranking: at 0.2 and 0.8 the model should beat treat-all.
        self.assertGreater(payload['nb_model'][1], payload['nb_all'][1])
        self.assertGreater(payload['nb_model'][2], payload['nb_all'][2])

    def test_multiclass_returns_none(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = 'multiclass'
        probe.class_names = [0, 1, 2]
        y_true = np.array([0, 1, 2])
        y_proba = np.eye(3, dtype=float)
        self.assertIsNone(probe._decision_curve_points_for_split(y_true, y_proba))

    def test_empty_or_nan_scores_return_none(self):
        self.assertIsNone(
            self.mod.SearchMethod._net_benefit_at_thresholds(
                np.array([]), np.array([]), np.array([0.1]),
            )
        )
        self.assertIsNone(
            self.mod.SearchMethod._net_benefit_at_thresholds(
                np.array([np.nan, np.nan]), np.array([0.0, 1.0]), np.array([0.1]),
            )
        )

    def test_nia_zero_at_threshold_zero(self):
        payload = self.mod.SearchMethod._net_benefit_at_thresholds(
            np.array([0.2, 0.8]), np.array([0.0, 1.0]), np.array([0.0, 0.25]),
        )
        self.assertAlmostEqual(payload['nb_intervention_avoided'][0], 0.0, places=12)
        self.assertTrue(np.isfinite(payload['nb_intervention_avoided'][1]))

    def test_evaluate_methods_compute_decision_curve(self):
        import inspect

        src_train = inspect.getsource(self.mod.SearchMethod.evaluate_on_train)
        self.assertIn('_decision_curve_points_for_split', src_train)
        self.assertIn('Decision Curve Train', src_train)

        src_test = inspect.getsource(self.mod.SearchMethod.evaluate_on_test)
        self.assertIn('_decision_curve_points_for_split', src_test)
        self.assertIn('Decision Curve Test', src_test)

        src_ext = inspect.getsource(self.mod.SearchMethod.evaluate_on_external)
        self.assertIn('_decision_curve_points_for_split', src_ext)
        self.assertIn('Decision Curve External', src_ext)

    def test_decision_curve_excluded_from_csv(self):
        probe = self._binary_probe()
        keys = probe._csv_export_exclude_keys('Train')
        self.assertIn('Decision Curve Train', keys)

class TestClassificationDecisionCurveViz(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import classification_visualization as viz
        from classification.classification_plots import ClassificationPlots
        from shared.plots.plotting import Plotting

        cls.viz = viz
        cls.Plots = ClassificationPlots
        cls.Plotting = Plotting

    def test_decision_curve_is_binary_only_category(self):
        self.assertIn('decision_curve', self.viz.CLASSIFICATION_PLOT_CATEGORIES)
        self.assertIn('decision_curve', self.viz.BINARY_ONLY_CATEGORIES)
        cats = [spec[1] for spec in self.viz.CLASSIFICATION_PLOT_BUTTON_SPECS]
        self.assertIn('decision_curve', cats)

    def test_normalize_and_extract_from_dict(self):
        raw = {
            'Decision Curve Test': {
                'threshold': [0.0, 0.2, 0.4],
                'nb_model': [0.2, 0.1, 0.0],
                'nb_all': [0.2, 0.0, -0.3],
                'nb_none': [0.0, 0.0, 0.0],
                'nb_intervention_avoided': [0.0, 0.4, 0.5],
                'prevalence': 0.2,
            }
        }
        payload = self.viz.extract_decision_curve_payload(raw, 'test')
        self.assertIsNotNone(payload)
        self.assertEqual(len(payload['threshold']), 3)
        self.assertAlmostEqual(payload['prevalence'], 0.2)

    def test_plot_cache_roundtrip(self):
        import tempfile
        import os

        plotting = self.Plotting()
        payload = {
            'threshold': [0.0, 0.1, 0.2],
            'nb_model': [0.3, 0.2, 0.1],
            'nb_all': [0.3, 0.22, 0.12],
            'nb_none': [0.0, 0.0, 0.0],
            'nb_intervention_avoided': [0.0, 0.1, 0.2],
            'prevalence': 0.3,
        }
        with tempfile.TemporaryDirectory() as tmp:
            plotting._save_classification_plot_arrays(
                tmp, 'decision_curve', 'stem_demo', 'test',
                threshold=np.asarray(payload['threshold'], dtype=float),
                nb_model=np.asarray(payload['nb_model'], dtype=float),
                nb_all=np.asarray(payload['nb_all'], dtype=float),
                nb_none=np.asarray(payload['nb_none'], dtype=float),
                nb_intervention_avoided=np.asarray(
                    payload['nb_intervention_avoided'], dtype=float,
                ),
                prevalence=np.array([payload['prevalence']]),
            )
            cache = os.path.join(tmp, 'stem_demo_plot_cache.npz')
            loaded = self.viz.load_decision_curve_payload_from_npz(
                cache, subset='test',
            )
            self.assertIsNotNone(loaded)
            np.testing.assert_allclose(loaded['nb_model'], payload['nb_model'])
            self.assertAlmostEqual(loaded['prevalence'], 0.3)

    def test_clip_respects_max_threshold(self):
        t = np.array([0.0, 0.25, 0.5, 0.75, 0.99])
        y = np.array([0.2, 0.15, 0.1, 0.05, 0.0])
        t2, y2 = self.Plots._clip_decision_curve_arrays(t, y, 0.5)
        self.assertTrue(np.all(t2 <= 0.5 + 1e-12))
        self.assertEqual(t2.size, 3)
        t3, y3 = self.Plots._clip_decision_curve_arrays(
            t, y, max_threshold=0.5, min_threshold=0.25,
        )
        self.assertTrue(np.all(t3 >= 0.25 - 1e-12))
        self.assertTrue(np.all(t3 <= 0.5 + 1e-12))
        self.assertEqual(t3.size, 2)

    def test_smooth_frac_off_is_identity(self):
        t = np.linspace(0.0, 0.5, 20)
        y = np.linspace(0.2, -0.05, 20)
        t2, y2 = self.Plots._smooth_decision_curve_arrays(t, y, 0.0)
        np.testing.assert_allclose(t2, t)
        np.testing.assert_allclose(y2, y)

    def test_smooth_frac_lowess_returns_finite(self):
        rng = np.random.default_rng(0)
        t = np.linspace(0.0, 0.5, 40)
        y = 0.15 - 0.4 * t + rng.normal(0.0, 0.01, size=t.size)
        t2, y2 = self.Plots._smooth_decision_curve_arrays(t, y, 0.5)
        self.assertGreaterEqual(t2.size, 4)
        self.assertTrue(np.all(np.isfinite(t2)))
        self.assertTrue(np.all(np.isfinite(y2)))

    def test_live_available_false_for_multiclass(self):
        data = {'Problem Type': 'multiclass', 'Class Names': [0, 1, 2]}
        self.assertFalse(
            self.viz.classification_live_available(data, 'decision_curve', 'test'),
        )

    def test_combo_paging_includes_decision_curve(self):
        from shared.gui.visualization_gui import VisualizationGUI

        self.assertTrue(VisualizationGUI._chart_supports_combo_paging('decision_curve'))
        viz = VisualizationGUI.__new__(VisualizationGUI)
        results = [{'type': 'csv', 'data': {'Pipeline': f'P{i}'}} for i in range(1, 12)]
        style = {'font_size': 6, 'show_values': False}
        viz._init_combo_page_style_state(
            style, results, 'decision_curve',
            data_type=VisualizationGUI._CHART_DATA_TRAIN_TEST,
        )
        self.assertEqual(style['combo_page_size'], 5)
        self.assertEqual(style['combo_total'], 11)
        self.assertEqual(style['combo_sort_key'], 'ECE | Test')

    def test_render_decision_curve_smoke(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        payload = {
            'threshold': np.linspace(0.0, 0.99, 20),
            'nb_model': np.linspace(0.2, -0.05, 20),
            'nb_all': np.linspace(0.2, -0.4, 20),
            'nb_none': np.zeros(20),
            'nb_intervention_avoided': np.linspace(0.0, 0.3, 20),
            'prevalence': 0.2,
        }
        plots = self.Plots()
        fig = plt.figure()
        ax = fig.add_subplot(111)
        plots._render_decision_curve_axes(
            ax, payload, subset='test',
            min_threshold=0.05, max_threshold=0.5, smooth_frac=0.5,
        )
        self.assertGreater(len(ax.lines), 1)
        self.assertAlmostEqual(ax.get_xlim()[0], 0.05, places=6)
        self.assertAlmostEqual(ax.get_xlim()[1], 0.5, places=6)
        self.assertAlmostEqual(ax.get_ylim()[0], -0.01, places=6)
        self.assertGreaterEqual(ax.get_ylim()[1], 0.05)
        plt.close(fig)

    def test_ylim_crops_large_negatives_and_honors_ymax(self):
        y0, y1 = self.Plots._resolve_decision_curve_ylim(
            -0.01, None, [np.array([0.2, 0.1, -2.0]), np.zeros(3)],
        )
        self.assertAlmostEqual(y0, -0.01)
        self.assertGreater(y1, 0.2)
        y0b, y1b = self.Plots._resolve_decision_curve_ylim(-0.05, 0.15, [])
        self.assertAlmostEqual(y0b, -0.05)
        self.assertAlmostEqual(y1b, 0.15)

    def test_nia_treat_all_is_zero_treat_none_derived(self):
        threshold = np.array([0.0, 0.2, 0.5])
        nb_all = np.array([0.4, 0.25, 0.0])
        nb_none = np.zeros(3)
        nia_all = self.Plots._nia_from_net_benefit(threshold, nb_all, nb_all)
        nia_none = self.Plots._nia_from_net_benefit(threshold, nb_none, nb_all)
        self.assertTrue(np.allclose(nia_all, 0.0))
        self.assertAlmostEqual(nia_none[0], 0.0, places=12)
        self.assertAlmostEqual(nia_none[1], -0.25 / (0.2 / 0.8), places=12)

    def test_render_nia_includes_treat_all_and_treat_none(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        payload = {
            'threshold': np.linspace(0.0, 0.99, 20),
            'nb_model': np.linspace(0.2, -0.05, 20),
            'nb_all': np.linspace(0.2, -0.4, 20),
            'nb_none': np.zeros(20),
            'nb_intervention_avoided': np.linspace(0.0, 0.3, 20),
            'prevalence': 0.2,
        }
        plots = self.Plots()
        fig = plt.figure()
        ax = fig.add_subplot(111)
        plots._render_decision_curve_axes(
            ax, payload, subset='test', graph_type='net_intervention_avoided',
            max_threshold=0.5,
        )
        labels = [line.get_label() for line in ax.lines]
        self.assertIn('Treat All', labels)
        self.assertIn('Treat None', labels)
        plt.close(fig)

    def test_dark_mode_treat_none_uses_theme_text_not_navy(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.colors import to_hex
        import matplotlib.pyplot as plt
        from shared.gui import gui_theme

        payload = {
            'threshold': np.linspace(0.0, 0.99, 20),
            'nb_model': np.linspace(0.2, -0.05, 20),
            'nb_all': np.linspace(0.2, -0.4, 20),
            'nb_none': np.zeros(20),
            'nb_intervention_avoided': np.linspace(0.0, 0.3, 20),
            'prevalence': 0.2,
        }
        prev = gui_theme.is_dark_mode()
        gui_theme.set_dark_mode(True)
        fig = plt.figure()
        try:
            ax = fig.add_subplot(111)
            self.Plots()._render_decision_curve_axes(
                ax, payload, subset='test', max_threshold=0.5,
            )
            t = gui_theme.matplotlib_theme_tokens(dark=True)
            by_label = {line.get_label(): line for line in ax.lines}
            none_hex = to_hex(by_label['Treat None'].get_color()).lower()
            all_hex = to_hex(by_label['Treat All'].get_color()).lower()
            self.assertEqual(none_hex, t['text'].lower())
            self.assertNotEqual(none_hex, '#2c3e50')
            self.assertEqual(all_hex, '#ff6b6b')
            self.assertEqual(to_hex(fig.get_facecolor()).lower(), t['figure'].lower())
            self.assertEqual(to_hex(ax.get_facecolor()).lower(), t['axes'].lower())
            legend = ax.get_legend()
            self.assertIsNotNone(legend)
            legend_text = to_hex(legend.get_texts()[0].get_color()).lower()
            self.assertEqual(legend_text, t['text'].lower())
        finally:
            gui_theme.set_dark_mode(prev)
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
