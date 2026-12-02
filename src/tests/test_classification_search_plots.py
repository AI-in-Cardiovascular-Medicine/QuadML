# -*- coding: utf-8 -*-
"""Search-time plot policy: CSV-rebuildable skipped; gains/separation always for binary."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


def _load_search_module():
    from classification import search_classification as mod
    return mod


class TestClassificationSearchPlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_search_module()

    def _probe(self, selected_plots, problem_type='binary'):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.selected_plots = list(selected_plots)
        probe.problem_type = problem_type
        return probe

    def test_catalogs_disjoint(self):
        rebuildable = self.mod.CLASSIFICATION_CSV_REBUILDABLE_PLOT_TYPES
        saved = self.mod.CLASSIFICATION_SEARCH_SAVED_PLOT_TYPES
        required = self.mod.CLASSIFICATION_REQUIRED_SEARCH_PLOT_TYPES
        optional = self.mod.CLASSIFICATION_OPTIONAL_SEARCH_PLOT_TYPES
        self.assertTrue(rebuildable)
        self.assertTrue(saved)
        self.assertTrue(rebuildable.isdisjoint(saved))
        self.assertEqual(saved, optional | required)
        self.assertTrue(optional.isdisjoint(required))

    def test_empty_selected_plots_writes_required_binary_only(self):
        probe = self._probe([], problem_type='binary')
        self.assertTrue(probe.should_generate_plot('Cumulative Gains & Lift Charts'))
        self.assertTrue(
            probe.should_generate_plot(
                'Class Probability Distributions (Separation Plot)',
            )
        )
        for name in (
            'Confusion Matrices',
            'ROC Curves',
            'Precision-Recall Curves',
            'Combined ROC Curves',
            'Combined Precision-Recall Curves',
            'Heatmaps of Results',
        ):
            self.assertFalse(
                probe.should_generate_plot(name),
                msg=f'expected skip for {name!r} when selected_plots is empty',
            )
        self.assertTrue(probe._any_search_saved_plots_requested())

    def test_empty_selected_plots_skips_required_for_multiclass(self):
        probe = self._probe([], problem_type='multiclass')
        self.assertFalse(probe.should_generate_plot('Cumulative Gains & Lift Charts'))
        self.assertFalse(
            probe.should_generate_plot(
                'Class Probability Distributions (Separation Plot)',
            )
        )
        # PNGs skipped for multiclass default; NPZ curve cache must still be written.
        self.assertFalse(probe._any_search_saved_plots_requested())

    def test_run_single_combination_always_persists_plot_cache(self):
        """Multiclass/binary must write *_plot_cache.npz even when PNG plots are off."""
        src = Path(self.mod.__file__).read_text(encoding='utf-8')
        # Gate on PNG request must not wrap the NPZ persist call.
        idx_persist = src.index('self._generate_combination_plots(plot_data, plotting)')
        before = src[max(0, idx_persist - 400):idx_persist]
        self.assertNotIn(
            'if self._any_search_saved_plots_requested():\n            plot_data',
            before,
        )
        self.assertIn('_persist_combination_curve_cache', src)

    def test_csv_rebuildable_always_skipped(self):
        probe = self._probe([
            'Heatmaps of Results',
            'Combined ROC Curves',
            'Combined Precision-Recall Curves',
            'Confusion Matrices',
        ])
        self.assertFalse(probe.should_generate_plot('Heatmaps of Results'))
        self.assertFalse(probe.should_generate_plot('Combined ROC Curves'))
        self.assertFalse(probe.should_generate_plot('Combined Precision-Recall Curves'))
        self.assertTrue(probe.should_generate_plot('Confusion Matrices'))
        self.assertTrue(probe._any_search_saved_plots_requested())

    def test_opt_in_search_saved_only(self):
        probe = self._probe(['ROC Curves', 'Precision-Recall Curves'])
        self.assertTrue(probe.should_generate_plot('ROC Curves'))
        self.assertTrue(probe.should_generate_plot('Precision-Recall Curves'))
        self.assertFalse(probe.should_generate_plot('Confusion Matrices'))
        self.assertFalse(probe.should_generate_plot('Heatmaps of Results'))
        self.assertTrue(probe._any_search_saved_plots_requested())


if __name__ == '__main__':
    unittest.main()
