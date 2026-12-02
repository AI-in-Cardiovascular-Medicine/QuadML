# -*- coding: utf-8 -*-
"""Binary decision-threshold settings and Train-locked hard-label cut."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.classification_threshold import (
    DECISION_THRESHOLD_HALF,
    DECISION_THRESHOLD_MANUAL,
    DECISION_THRESHOLD_MODE_DEFAULT,
    DECISION_THRESHOLD_PREVALENCE,
    DECISION_THRESHOLD_YOUDEN,
    format_decision_threshold_settings,
    normalize_decision_threshold_mode,
    parse_manual_decision_threshold,
    validate_decision_threshold_settings,
)


class TestDecisionThresholdSettings(unittest.TestCase):
    def test_default_is_youden_train(self):
        self.assertEqual(DECISION_THRESHOLD_MODE_DEFAULT, DECISION_THRESHOLD_YOUDEN)
        self.assertEqual(normalize_decision_threshold_mode(None), DECISION_THRESHOLD_YOUDEN)
        self.assertEqual(normalize_decision_threshold_mode(''), DECISION_THRESHOLD_YOUDEN)
        self.assertEqual(normalize_decision_threshold_mode('unknown-mode'), DECISION_THRESHOLD_YOUDEN)

    def test_normalize_aliases(self):
        self.assertEqual(normalize_decision_threshold_mode('Youden (Train)'), DECISION_THRESHOLD_YOUDEN)
        self.assertEqual(normalize_decision_threshold_mode('prevalence'), DECISION_THRESHOLD_PREVALENCE)
        self.assertEqual(normalize_decision_threshold_mode('Manual'), DECISION_THRESHOLD_MANUAL)
        self.assertEqual(normalize_decision_threshold_mode('0.5'), DECISION_THRESHOLD_HALF)
        self.assertEqual(normalize_decision_threshold_mode('sklearn'), DECISION_THRESHOLD_HALF)

    def test_parse_manual_open_unit_interval(self):
        self.assertEqual(parse_manual_decision_threshold(0.31), 0.31)
        self.assertEqual(parse_manual_decision_threshold('0.50'), 0.5)
        self.assertIsNone(parse_manual_decision_threshold(0.0))
        self.assertIsNone(parse_manual_decision_threshold(1.0))
        self.assertIsNone(parse_manual_decision_threshold(-0.1))
        self.assertIsNone(parse_manual_decision_threshold(1.2))
        self.assertIsNone(parse_manual_decision_threshold(''))
        self.assertIsNone(parse_manual_decision_threshold('abc'))

    def test_validate_manual_only(self):
        ok, msg = validate_decision_threshold_settings(DECISION_THRESHOLD_YOUDEN, None)
        self.assertTrue(ok)
        self.assertEqual(msg, '')
        ok, msg = validate_decision_threshold_settings(DECISION_THRESHOLD_MANUAL, 0.35)
        self.assertTrue(ok)
        ok, msg = validate_decision_threshold_settings(DECISION_THRESHOLD_MANUAL, 0.0)
        self.assertFalse(ok)
        self.assertIn('between 0 and 1', msg)

    def test_format_summary(self):
        self.assertEqual(format_decision_threshold_settings(DECISION_THRESHOLD_YOUDEN), 'Youden (Train)')
        self.assertEqual(
            format_decision_threshold_settings(DECISION_THRESHOLD_PREVALENCE),
            'Prevalence (Train)',
        )
        self.assertEqual(
            format_decision_threshold_settings(DECISION_THRESHOLD_HALF),
            '0.5',
        )
        self.assertIn('0.31', format_decision_threshold_settings(DECISION_THRESHOLD_MANUAL, 0.31))
        self.assertIn(
            'enter a probability',
            format_decision_threshold_settings(DECISION_THRESHOLD_MANUAL, None).lower(),
        )

    def test_selected_configuration_line_binary_only(self):
        from shared.gui.selected_configuration_summary import (
            format_decision_threshold_summary_line,
        )

        class _Binary:
            current_mode = 'classification'

            def _classification_decision_threshold_ui_visible(self):
                return True

            def get_classification_decision_threshold_settings(self):
                return {
                    'decision_threshold_mode': 'youden_train',
                    'decision_threshold_manual': 0.5,
                }

        class _Multiclass:
            current_mode = 'classification'

            def _classification_decision_threshold_ui_visible(self):
                return False

            def get_classification_decision_threshold_settings(self):
                return {
                    'decision_threshold_mode': 'youden_train',
                    'decision_threshold_manual': 0.5,
                }

        class _Survival:
            current_mode = 'survival'

            def _classification_decision_threshold_ui_visible(self):
                return True

            def get_classification_decision_threshold_settings(self):
                return {
                    'decision_threshold_mode': 'youden_train',
                    'decision_threshold_manual': 0.5,
                }

        self.assertEqual(
            format_decision_threshold_summary_line(_Binary()),
            'Youden (Train)',
        )
        self.assertEqual(format_decision_threshold_summary_line(_Multiclass()), '')
        self.assertEqual(format_decision_threshold_summary_line(_Survival()), '')

    def test_info_text_covers_selected_and_other_modes(self):
        from classification.classification_threshold import (
            DECISION_THRESHOLD_HALF,
            DECISION_THRESHOLD_MANUAL,
            DECISION_THRESHOLD_PREVALENCE,
            DECISION_THRESHOLD_YOUDEN,
            decision_threshold_info_text,
        )

        youden = decision_threshold_info_text(DECISION_THRESHOLD_YOUDEN)
        self.assertTrue(youden.startswith('Youden (Train)'))
        self.assertIn('Sensitivity + Specificity', youden)
        self.assertNotIn('Prevalence (Train)', youden)
        self.assertNotIn('\nManual\n', youden)

        manual = decision_threshold_info_text(DECISION_THRESHOLD_MANUAL, 0.31)
        self.assertTrue(manual.startswith('Manual'))
        self.assertIn('0.31', manual)
        self.assertNotIn('Youden (Train)', manual)
        self.assertNotIn('Prevalence (Train)', manual)

        half = decision_threshold_info_text(DECISION_THRESHOLD_HALF)
        self.assertTrue(half.startswith('0.5'))
        self.assertIn('comparability', half.lower())
        self.assertNotIn('Prevalence (Train)', half)

        prev = decision_threshold_info_text(DECISION_THRESHOLD_PREVALENCE)
        self.assertTrue(prev.startswith('Prevalence (Train)'))
        self.assertIn('positive-class fraction', prev)
        self.assertIn('effective prior', prev.lower())
        self.assertNotIn('Youden (Train)', prev)
        self.assertNotIn('\nManual\n', prev)


class TestDecisionThresholdResolve(unittest.TestCase):
    def test_clip_roc_threshold(self):
        from classification.classification_threshold import clip_roc_threshold

        self.assertEqual(clip_roc_threshold(0.31), 0.31)
        self.assertEqual(clip_roc_threshold(1.4), 1.0)
        self.assertEqual(clip_roc_threshold(-0.2), 0.0)
        self.assertEqual(clip_roc_threshold(float('inf')), 0.5)
        self.assertEqual(clip_roc_threshold(None), 0.5)

    def test_prevalence_and_manual_and_half(self):
        import numpy as np
        from classification.classification_threshold import (
            DECISION_THRESHOLD_HALF,
            DECISION_THRESHOLD_MANUAL,
            DECISION_THRESHOLD_PREVALENCE,
            resolve_train_decision_threshold,
        )

        y_true = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        y_score = np.linspace(0.05, 0.95, 10)
        p, rule = resolve_train_decision_threshold(
            DECISION_THRESHOLD_PREVALENCE, y_true=y_true, y_score=y_score, pos_label=1,
        )
        self.assertEqual(rule, DECISION_THRESHOLD_PREVALENCE)
        self.assertAlmostEqual(p, 0.3)
        # Rebalanced scores: use mean P(pos), not raw 0.3 prevalence.
        p_eff, rule_eff = resolve_train_decision_threshold(
            DECISION_THRESHOLD_PREVALENCE,
            y_true=y_true,
            y_score=np.full(10, 0.46),
            pos_label=1,
            probabilities_rebalanced=True,
        )
        self.assertEqual(rule_eff, DECISION_THRESHOLD_PREVALENCE)
        self.assertAlmostEqual(p_eff, 0.46)
        p, rule = resolve_train_decision_threshold(
            DECISION_THRESHOLD_MANUAL, y_true=y_true, y_score=y_score, pos_label=1,
            manual_value=0.31,
        )
        self.assertEqual(rule, DECISION_THRESHOLD_MANUAL)
        self.assertAlmostEqual(p, 0.31)
        p, rule = resolve_train_decision_threshold(
            DECISION_THRESHOLD_HALF, y_true=y_true, y_score=y_score, pos_label=1,
        )
        self.assertEqual(rule, DECISION_THRESHOLD_HALF)
        self.assertAlmostEqual(p, 0.5)

    def test_youden_matches_sklearn_argmax_j(self):
        import numpy as np
        from sklearn.metrics import roc_curve
        from classification.classification_threshold import (
            DECISION_THRESHOLD_YOUDEN,
            clip_roc_threshold,
            resolve_train_decision_threshold,
        )

        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.10, 0.20, 0.30, 0.40, 0.60, 0.70, 0.80, 0.90])
        fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
        expected = clip_roc_threshold(thresholds[int(np.argmax(tpr - fpr))])
        p, rule = resolve_train_decision_threshold(
            DECISION_THRESHOLD_YOUDEN, y_true=y_true, y_score=y_score, pos_label=1,
        )
        self.assertEqual(rule, DECISION_THRESHOLD_YOUDEN)
        self.assertAlmostEqual(p, expected)

    def test_binary_labels_from_proba_uses_threshold(self):
        import numpy as np
        from classification.classification_threshold import binary_labels_from_proba

        y_proba = np.array([
            [0.80, 0.20],
            [0.60, 0.40],
            [0.50, 0.50],
            [0.20, 0.80],
        ])
        labels = binary_labels_from_proba(y_proba, [0, 1], 0.5)
        np.testing.assert_array_equal(labels, np.array([0, 0, 1, 1]))
        labels = binary_labels_from_proba(y_proba, [0, 1], 0.35)
        np.testing.assert_array_equal(labels, np.array([0, 1, 1, 1]))

    def test_search_freezes_train_cut_on_later_split(self):
        import numpy as np
        from classification.search_classification import SearchMethod

        probe = SearchMethod.__new__(SearchMethod)
        probe.problem_type = 'binary'
        probe.class_names = [0, 1]
        probe.decision_threshold_mode = 'manual'
        probe.decision_threshold_manual = 0.4
        probe._combo_decision_threshold = None
        probe._combo_decision_threshold_rule = None

        y_proba_train = np.array([[0.7, 0.3], [0.5, 0.5], [0.2, 0.8]])
        y_true_train = np.array([0, 0, 1])
        y_pred_argmax = np.array([0, 1, 1])
        train_pred = probe._apply_binary_hard_labels(
            y_pred_argmax, y_proba_train, y_true=y_true_train, freeze_from_train=False,
        )
        np.testing.assert_array_equal(train_pred, np.array([0, 1, 1]))
        self.assertAlmostEqual(probe._combo_decision_threshold, 0.4)
        self.assertEqual(probe._combo_decision_threshold_rule, 'manual')

        y_proba_test = np.array([[0.65, 0.35], [0.55, 0.45], [0.9, 0.1]])
        test_pred = probe._apply_binary_hard_labels(
            np.array([0, 0, 0]), y_proba_test, freeze_from_train=True,
        )
        np.testing.assert_array_equal(test_pred, np.array([0, 1, 0]))
        self.assertAlmostEqual(probe._combo_decision_threshold, 0.4)

    def test_multiclass_leaves_argmax_labels(self):
        import numpy as np
        from classification.search_classification import SearchMethod

        probe = SearchMethod.__new__(SearchMethod)
        probe.problem_type = 'multiclass'
        probe.class_names = [0, 1, 2]
        y_pred = np.array([2, 0, 1])
        y_proba = np.eye(3)
        out = probe._apply_binary_hard_labels(y_pred, y_proba, freeze_from_train=False)
        np.testing.assert_array_equal(out, y_pred)

    def test_specificity_from_confusion_counts(self):
        from classification.classification_threshold import specificity_from_confusion_counts

        self.assertAlmostEqual(specificity_from_confusion_counts(80, 20), 0.8)
        self.assertTrue(math.isnan(specificity_from_confusion_counts(0, 0)))  # no negatives
        self.assertEqual(specificity_from_confusion_counts('x', 1), 0.0)

    def test_npv_from_confusion_counts(self):
        from classification.classification_threshold import npv_from_confusion_counts

        self.assertAlmostEqual(npv_from_confusion_counts(80, 20), 0.8)
        self.assertTrue(math.isnan(npv_from_confusion_counts(0, 0)))  # undefined
        self.assertTrue(math.isnan(npv_from_confusion_counts('x', 1)))

    def test_hard_metrics_share_cut_and_omit_youden_family(self):
        import numpy as np
        from sklearn.metrics import confusion_matrix, recall_score
        from classification.classification_threshold import (
            binary_labels_from_proba,
            npv_from_confusion_counts,
            specificity_from_confusion_counts,
        )
        from classification.search_classification import SearchMethod

        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_proba = np.array([
            [0.90, 0.10],
            [0.80, 0.20],
            [0.70, 0.30],
            [0.55, 0.45],
            [0.50, 0.50],
            [0.40, 0.60],
            [0.20, 0.80],
            [0.10, 0.90],
        ])
        p_t = 0.4
        y_pred = binary_labels_from_proba(y_proba, [0, 1], p_t)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        spec = specificity_from_confusion_counts(tn, fp)
        npv = npv_from_confusion_counts(tn, fn)
        rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
        self.assertAlmostEqual(spec, tn / (tn + fp))
        self.assertAlmostEqual(npv, tn / (tn + fn))
        self.assertAlmostEqual(rec, tp / (tp + fn))

        probe = SearchMethod.__new__(SearchMethod)
        probe.problem_type = 'multiclass'
        probe.class_names = [0, 1, 2]
        fields = probe._get_multiclass_result_dict(
            [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5],
            None, None, None, suffix='Train',
        )
        for banned in (
            'Sensitivity Train',
            'Accuracy (youden) Train',
            'Youden Index Train',
            'Optimal Threshold Train',
            'ROC-AUC (youden index) Train',
        ):
            self.assertNotIn(banned, fields)

    def test_results_card_shows_shared_cut_and_ppv_labels(self):
        from shared.results.results_format import (
            classification_decision_threshold_card_line,
            classification_split_metrics_for_row,
            format_classification_csv_details_text,
        )

        row = {
            'Precision Train': 0.8,
            'Recall Train': 0.7,
            'Specificity Train': 0.9,
            'NPV Train': 0.85,
            'Decision Threshold': 0.31,
            'Decision Threshold Rule': 'youden_train',
        }
        labels = [label for label, _ in classification_split_metrics_for_row(row, 'Train')]
        self.assertIn('Precision (PPV) (train)', labels)
        self.assertIn('Recall (Sensitivity) (train)', labels)
        self.assertIn('Specificity (train)', labels)
        self.assertIn('Negative Predictive Value (NPV) (train)', labels)
        self.assertNotIn('Precision (train)', labels)
        self.assertNotIn('Recall (train)', labels)
        self.assertEqual(
            classification_decision_threshold_card_line(row),
            'Decision threshold: 0.31 (Youden (Train))',
        )
        details = format_classification_csv_details_text(row)
        self.assertIn('Decision threshold: 0.31 (Youden (Train))', details)
        self.assertIn('Rec Trn: 0.70', details)
        self.assertIn('Prec Trn: 0.80', details)
        self.assertIn('Spec Trn: 0.90', details)
        self.assertIn('NPV Trn: 0.85', details)

    def test_roc_curve_index_for_frozen_threshold(self):
        """Marker index follows frozen p_t on sklearn's decreasing threshold array."""
        import numpy as np
        from classification.classification_threshold import roc_curve_index_for_threshold

        # sklearn-style: first entry is max(score)+1 (no positives), then decreasing.
        thresholds = np.array([1.9, 0.8, 0.5, 0.3, 0.1])
        self.assertEqual(roc_curve_index_for_threshold(thresholds, 0.5), 2)
        self.assertEqual(roc_curve_index_for_threshold(thresholds, 0.4), 2)
        self.assertEqual(roc_curve_index_for_threshold(thresholds, 0.3), 3)
        self.assertEqual(roc_curve_index_for_threshold(thresholds, 0.05), 4)
        # p_t above every curve threshold gives the last index (all scores predict positive).
        self.assertEqual(roc_curve_index_for_threshold(thresholds, 2.0), 4)
        self.assertEqual(roc_curve_index_for_threshold(np.array([]), 0.5), 0)

    def test_roc_marker_prefers_frozen_pt_over_split_youden(self):
        """Test/External ROC marker must use Train p_t, not this split's Youden."""
        import numpy as np
        from classification.search_classification import SearchMethod

        # Youden (tpr - fpr) peaks at index 1; frozen p_t=0.3 maps to index 3.
        thresholds = np.array([1.9, 0.8, 0.5, 0.3, 0.1])
        tpr = np.array([0.0, 0.9, 0.7, 0.6, 1.0])
        fpr = np.array([0.0, 0.1, 0.4, 0.5, 0.8])
        youden_idx = int(np.argmax(tpr - fpr))
        self.assertEqual(youden_idx, 1)

        probe = SearchMethod.__new__(SearchMethod)
        probe._combo_decision_threshold = 0.3
        frozen_idx = probe._roc_marker_index_for_frozen_pt(thresholds, tpr, fpr)
        self.assertEqual(frozen_idx, 3)
        self.assertNotEqual(frozen_idx, youden_idx)

        probe._combo_decision_threshold = None
        self.assertEqual(
            probe._roc_marker_index_for_frozen_pt(thresholds, tpr, fpr),
            youden_idx,
        )

    def test_plot_roc_marker_label_train_vs_holdout(self):
        """Train keeps 'Optimal Threshold'; Test/External cite frozen Train p_t."""
        import tempfile
        import matplotlib.pyplot as plt
        import numpy as np
        from shared.plots.plotting import Plotting

        fpr = np.array([0.0, 0.2, 0.5, 1.0])
        tpr = np.array([0.0, 0.6, 0.8, 1.0])
        plotting = Plotting()
        captured = {}

        def _capture_labels(output_folder, filename):
            ax = plt.gcf().axes[0]
            _, labels = ax.get_legend_handles_labels()
            captured[filename] = list(labels)
            plt.close('all')
            return None

        plotting._save_plot = _capture_labels
        plotting._save_classification_plot_arrays = lambda *a, **k: None

        with tempfile.TemporaryDirectory() as tmp:
            plotting.plot_roc_curve(fpr, tpr, 'Clf', tmp, optimal_thresh_index=1, subset='train')
            plotting.plot_roc_curve(fpr, tpr, 'Clf', tmp, optimal_thresh_index=1, subset='test')
            plotting.plot_roc_curve(fpr, tpr, 'Clf', tmp, optimal_thresh_index=1, subset='external')

        train_labels = next(v for k, v in captured.items() if 'train' in k.lower())
        test_labels = next(v for k, v in captured.items() if 'test' in k.lower())
        external_labels = next(v for k, v in captured.items() if 'external' in k.lower())
        self.assertIn('Optimal Threshold', train_labels)
        self.assertIn('Decision threshold p_t (from Train)', test_labels)
        self.assertIn('Decision threshold p_t (from Train)', external_labels)
        self.assertNotIn('Optimal Threshold', test_labels)
        self.assertNotIn('Optimal Threshold', external_labels)


if __name__ == '__main__':
    unittest.main()
