# -*- coding: utf-8 -*-
"""Pipeline plot categories: multi-class ROC / PR must not be treated as binary-only."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestMulticlassPipelinePlotCategories(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import classification_visualization as mod

        cls.mod = mod

    def test_roc_and_pr_not_binary_only(self):
        binary_only = self.mod.BINARY_ONLY_CATEGORIES
        self.assertNotIn('roc_curve', binary_only)
        self.assertIn('precision_recall', binary_only)
        self.assertNotIn('confusion_matrix', binary_only)
        self.assertNotIn('separation_plot', binary_only)
        self.assertIn('cumulative_gains_lift', binary_only)
        self.assertIn('decision_curve', binary_only)

    def test_single_pipeline_hides_binary_only_buttons_for_multiclass(self):
        """Multi-class Single Pipeline must skip Gains/Lift, Decision Curve, and PR Curve."""
        import inspect

        from shared.gui.visualization_gui import VisualizationGUI

        source = inspect.getsource(VisualizationGUI._rebuild_classification_plot_buttons)
        self.assertIn('BINARY_ONLY_CATEGORIES', source)
        self.assertIn('continue', source)
        self.assertNotIn("btn.setToolTip('Binary classification only.')", source)
        self.assertNotIn('btn.setEnabled(False)', source)
        binary_only = self.mod.BINARY_ONLY_CATEGORIES
        self.assertIn('precision_recall', binary_only)

    def test_multiclass_hides_pr_curve_buttons(self):
        """Combined Plot / Side by Side PR Curve controls are hidden for multi-class."""
        import inspect

        from shared.gui.visualization_gui import VisualizationGUI

        self.assertIn(
            'precision_recall_curve',
            VisualizationGUI._CLASSIFICATION_BINARY_ONLY_CHART_TYPES,
        )
        self.assertIn(
            'precision_recall_curve_selected',
            VisualizationGUI._CLASSIFICATION_BINARY_ONLY_CHART_TYPES,
        )
        refresh_src = inspect.getsource(VisualizationGUI._refresh_classification_binary_only_ui)
        self.assertIn('combined_curves_pr_btn', refresh_src)

    def test_multiclass_single_pipeline_uses_legend_curve_colors(self):
        """Multiclass ROC/PR Single Pipeline colors follow legend classes, not Train/Test."""
        import inspect

        from classification.classification_plots import ClassificationPlots
        from shared.gui.visualization_gui import VisualizationGUI

        roc_params = inspect.signature(ClassificationPlots._render_multiclass_roc_axes).parameters
        pr_params = inspect.signature(ClassificationPlots._render_multiclass_pr_axes).parameters
        for params in (roc_params, pr_params):
            self.assertIn('class_colors', params)
            self.assertIn('class_linestyles', params)
            self.assertIn('pale_other_curves', params)
            self.assertIn('active_class_index', params)
        show_src = inspect.getsource(VisualizationGUI._show_classification_pipeline_plot)
        self.assertIn('_append_multiclass_class_curve_color_toolbar', show_src)
        toolbar_src = inspect.getsource(
            VisualizationGUI._append_multiclass_class_curve_color_toolbar,
        )
        self.assertIn('Pale other curves', toolbar_src)
        self.assertIn('Line style:', toolbar_src)
        draw_src = inspect.getsource(VisualizationGUI._draw_live_classification_pipeline_plot)
        self.assertIn('_multiclass_pipeline_class_plot_kwargs', draw_src)
        viz = VisualizationGUI.__new__(VisualizationGUI)
        state = {}
        viz._seed_multiclass_pipeline_class_curve_colors(state, ['A', 'B'])
        state['class_curve_colors']['0'] = '#aabbcc'
        state['class_linestyles']['1'] = '--'
        state['pale_other_curves'] = True
        state['active_class_index'] = 1
        colors = viz._multiclass_pipeline_class_colors_list(state, 2)
        self.assertEqual(colors[0], '#aabbcc')
        self.assertEqual(len(colors), 2)
        kwargs = viz._multiclass_pipeline_class_plot_kwargs(state, 2)
        self.assertEqual(kwargs['class_linestyles'][1], '--')
        self.assertTrue(kwargs['pale_other_curves'])
        self.assertEqual(kwargs['active_class_index'], 1)

    def test_multiclass_confusion_matrix_rotates_xticks_and_keeps_ylabel(self):
        """Multiclass CM uses 90° x ticks and keeps the Actual Label ylabel."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np

        from classification.classification_plots import ClassificationPlots

        plots = ClassificationPlots()
        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_subplot(111)
        cm = np.eye(5) * 10
        names = [
            'Neutral', 'Unsatisfied', 'Satisfied',
            'Very satisfied', 'Very unsatisfied',
        ]
        plots._render_confusion_matrix_axes(
            ax, cm, subset='train', class_names=names, font_size=6,
        )
        plots._adjust_multiclass_confusion_matrix_layout(fig, 5)
        rotations = [t.get_rotation() for t in ax.get_xticklabels()]
        self.assertTrue(all(abs(r - 90) < 1e-6 for r in rotations))
        self.assertEqual(ax.get_ylabel(), 'Actual Label')
        self.assertTrue(ax.yaxis.get_label().get_visible())
        self.assertGreaterEqual(fig.subplotpars.left, 0.10)
        self.assertGreaterEqual(fig.subplotpars.bottom, 0.16)
        plt.close(fig)

        # Binary stays horizontal.
        fig2 = plt.figure()
        ax2 = fig2.add_subplot(111)
        plots._render_confusion_matrix_axes(
            ax2, np.array([[5, 1], [2, 8]], dtype=float),
            subset='train', class_names=['Neg', 'Pos'], font_size=6,
        )
        rotations2 = [t.get_rotation() for t in ax2.get_xticklabels()]
        self.assertTrue(all(abs(r) < 1e-6 for r in rotations2))
        plt.close(fig2)

    def test_side_by_side_multiclass_roc_uses_legend_class_colors(self):
        """Side by Side multiclass ROC colors follow legend classes, not Train/Test."""
        import inspect

        from shared.gui.visualization_gui import VisualizationGUI

        create_sig = inspect.signature(VisualizationGUI._create_single_roc_curve).parameters
        for name in (
            'class_colors', 'class_linestyles', 'pale_other_curves', 'active_class_index',
        ):
            self.assertIn(name, create_sig)
        show_src = inspect.getsource(VisualizationGUI._show_classification_side_by_side_compare)
        self.assertIn('_append_multiclass_class_curve_color_toolbar', show_src)
        self.assertIn('use_multiclass_roc_class_toolbar', show_src)
        dialog_src = inspect.getsource(
            VisualizationGUI.create_classification_roc_curve_chart_for_dialog,
        )
        self.assertIn('_multiclass_pipeline_class_plot_kwargs', dialog_src)

    def test_live_available_multiclass_roc_pr(self):
        # Minimal CSV-like row with OvR / per-class fields present.
        data = {
            'Problem Type': 'multiclass',
            'Class Names': [0, 1, 2],
            'Precision per class Train': [0.8, 0.7, 0.6],
            'Recall per class Train': [0.9, 0.5, 0.4],
            'F1-score Values Train': [0.85, 0.58, 0.48],
            'AUC OVR Train': [0.9, 0.8, 0.7],
        }
        # Without NPZ, ROC needs fpr/tpr ovr in row or cache; mark as multiclass detection only.
        self.assertFalse(self.mod.is_binary_classification(data))
        # Per-class PR/F1 bars should be available from CSV fields alone.
        self.assertTrue(
            self.mod.classification_live_available(data, 'precision_recall', 'train'),
        )

    def test_separation_ovr_round_trip_and_binarize(self):
        """Multiclass Class Probability Distribution: raw OvR data saved during
        search must round-trip through extraction and binarize correctly for
        one chosen class (that class vs. every other class, pooled)."""
        import shutil
        import tempfile

        import numpy as np

        from shared.plots.plotting import Plotting

        results_root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, results_root, ignore_errors=True)

        data = {
            'Classifier': 'RF', 'Feature Selection': 'None', 'Scaling Method': 'None',
            'Cleaning Method': 'None', 'Imputation Algorithm': 'None',
            'Dimensionality Reduction': 'None', 'Problem Type': 'multiclass',
            'Class Labels': "['A', 'B', 'C']",
        }
        clf_key = self.mod.clf_key_from_row(data)
        folder = self.mod.classifier_output_dir(results_root, data, 'train')

        plotting = Plotting()
        y_true = np.array([0.0, 1.0, 2.0, 1.0, 0.0, 2.0])
        y_proba = np.array([
            [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8],
            [0.2, 0.6, 0.2], [0.6, 0.3, 0.1], [0.2, 0.2, 0.6],
        ])
        plotting.begin_classification_plot_cache_batch()
        plotting._save_classification_plot_arrays(
            folder, 'separation_plot_ovr', clf_key, 'train',
            y_true=y_true, y_proba_ovr=y_proba,
            class_names=np.array(['A', 'B', 'C'], dtype=object),
        )
        plotting.flush_classification_plot_cache_batch()

        ovr_payload = self.mod.extract_separation_ovr_payload(data, 'train', results_root=results_root)
        self.assertIsNotNone(ovr_payload)
        self.assertEqual(ovr_payload['y_proba_ovr'].shape, (6, 3))
        self.assertEqual(ovr_payload['class_names'], ['A', 'B', 'C'])

        binary_payload = self.mod.separation_payload_for_class(ovr_payload, 1)  # class "B"
        self.assertEqual(binary_payload['class_label'], 'B')
        # class B's own probability column, and y_true is now "is B" (1) vs "not B" (0).
        np.testing.assert_allclose(binary_payload['y_scores'], y_proba[:, 1])
        np.testing.assert_array_equal(binary_payload['y_true'], [0, 1, 0, 1, 0, 0])


if __name__ == '__main__':
    unittest.main()
