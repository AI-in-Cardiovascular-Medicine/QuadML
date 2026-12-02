# -*- coding: utf-8 -*-
"""Train-on-all-data extra option (Survival): default remains Train/Test."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classification.classification_split import (
    DEFAULT_TEST_PCT,
    DEFAULT_TRAIN_PCT,
    MISSING_EXTERNAL_SURVIVAL_OUTCOMES_FOR_TRAIN_ON_ALL_MESSAGE,
    default_visualization_split_key,
    has_internal_test_split,
    holdout_split_name,
    holdout_split_name_from_metrics,
    resolve_split_percentages,
    row_has_external,
    row_has_internal_test,
    train_on_all_data_enabled,
    visualization_split_options,
)
from search_survival import SearchMethodSurvival
from shared.plots.plot_analyzer import plot_analyzer_split_options, survival_split_options_for_plot
from survival_results_format import (
    format_survival_csv_details_text,
    survival_metrics_card_rows,
)
from survival_validation import SurvivalColumnRoles, train_duration_for_eval_horizons
from survival_visualization import (
    _atomic_splits_from_subset_key,
    ordered_splits_from_subset_key,
    resolve_survival_category_for_split,
)


class TestSurvivalSplitHelpers(unittest.TestCase):
    def test_default_is_internal_test_split(self):
        self.assertFalse(train_on_all_data_enabled(False))
        self.assertTrue(has_internal_test_split(False))
        train, test = resolve_split_percentages(False, 80, 20)
        self.assertEqual(train, DEFAULT_TRAIN_PCT)
        self.assertEqual(test, DEFAULT_TEST_PCT)
        self.assertEqual(holdout_split_name(False), 'Test')

    def test_extra_option_forces_100_0(self):
        self.assertTrue(train_on_all_data_enabled(True))
        self.assertFalse(has_internal_test_split(True))
        train, test = resolve_split_percentages(True, 80, 20)
        self.assertEqual(train, 100.0)
        self.assertEqual(test, 0.0)
        self.assertEqual(holdout_split_name(True), 'External')

    def test_holdout_from_metrics_uses_survival_columns(self):
        self.assertEqual(
            holdout_split_name_from_metrics({
                'Harrell C-index | Test': 0.71,
                'Uno C-index | Test': 0.68,
            }),
            'Test',
        )
        self.assertEqual(
            holdout_split_name_from_metrics({
                'Harrell C-index | External': 0.66,
                'Uno C-index | External': 0.64,
            }),
            'External',
        )
        self.assertTrue(row_has_internal_test({'C-index | Test': 0.7}))
        self.assertFalse(row_has_internal_test({'Harrell C-index | External': 0.7}))
        self.assertTrue(row_has_external({'Uno C-index | External': 0.6}))

    def test_visualization_options_hide_test_when_train_on_all(self):
        keys = {key for _, key in visualization_split_options(
            has_internal_test=False, has_external=True,
        )}
        self.assertEqual(keys, {'train', 'external', 'train_external'})
        self.assertEqual(
            default_visualization_split_key(
                has_internal_test=False, has_external=True,
            ),
            'external',
        )


class TestEvalHorizonsUseFullTrainWhenNoTest(unittest.TestCase):
    def test_train_duration_for_eval_horizons_uses_all_rows_at_100_0(self):
        duration = np.array([10.0, 20.0, 30.0, 40.0])
        event = np.array([1, 0, 1, 0])
        out = train_duration_for_eval_horizons(duration, event, 100, 0)
        np.testing.assert_array_equal(out, duration)


def _search_stub():
    search = SearchMethodSurvival.__new__(SearchMethodSurvival)
    search.train_on_all_data = True
    search.has_internal_test_split = False
    search.skip_prepared_validation = True
    search.output_folder = os.path.join(_CODE_DIR, 'tests')
    search.cv_method = 'ShuffleSplit'
    search.cv_splits = 5
    search._cv_policy_notes = []
    search.roles = SurvivalColumnRoles(
        duration_column='duration',
        event_column='event',
        event_positive=1,
    )
    search.prepared_data = pd.DataFrame({
        'a': [1.0, 2.0, 3.0, 4.0],
        'duration': [10.0, 20.0, 15.0, 30.0],
        'event': [1, 0, 1, 1],
    })
    search._write_shared_censoring_timeline_train = lambda: None
    search._write_shared_censoring_timeline_test = lambda: None
    return search


class TestSearchSplitDataTrainOnAll(unittest.TestCase):
    def test_split_data_skips_internal_test_when_train_on_all(self):
        search = _search_stub()
        search.duration_external = pd.Series([12.0, 18.0])
        search.event_external = pd.Series([1, 0])
        search.split_data()
        self.assertEqual(len(search.X_train), 4)
        self.assertIsNone(search.X_test)
        self.assertIsNone(search.y_test)
        self.assertIsNone(search.duration_test)
        self.assertIsNone(search.event_test)

    def test_split_data_requires_external_duration_and_event(self):
        search = _search_stub()
        search.duration_external = None
        search.event_external = None
        with self.assertRaises(ValueError) as ctx:
            search.split_data()
        self.assertEqual(
            str(ctx.exception),
            MISSING_EXTERNAL_SURVIVAL_OUTCOMES_FOR_TRAIN_ON_ALL_MESSAGE,
        )


class TestResultsCardsPairTrainWithExternal(unittest.TestCase):
    def test_cards_pair_train_with_external_when_no_test(self):
        rows = survival_metrics_card_rows({
            'Harrell C-index | Train': 0.82,
            'Uno C-index | Train': 0.80,
            'Harrell C-index | External': 0.71,
            'Uno C-index | External': 0.69,
        })
        self.assertGreater(len(rows), 0)
        labels = []
        for left, right in rows:
            labels.append(left[0])
            if right is not None:
                labels.append(right[0])
        joined = ' '.join(labels).lower()
        self.assertIn('train', joined)
        self.assertIn('external', joined)
        self.assertNotIn('| test', joined)

    def test_details_omit_empty_test_section(self):
        text = format_survival_csv_details_text({
            'Survival Model': 'Cox Proportional Hazards',
            'Harrell C-index | Train': 0.82,
            'Harrell C-index | External': 0.71,
        })
        self.assertIn('Training Metrics', text)
        self.assertIn('External Metrics', text)
        self.assertNotIn('Test Metrics', text)


class TestTrainExternalPlotSelection(unittest.TestCase):
    def test_atomic_splits_include_train_external(self):
        self.assertEqual(
            _atomic_splits_from_subset_key('train_external'),
            frozenset({'train', 'external'}),
        )
        self.assertEqual(
            ordered_splits_from_subset_key('train_external'),
            ('train', 'external'),
        )
        self.assertEqual(
            resolve_survival_category_for_split('km', 'train_external'),
            'km_train_external',
        )
        self.assertEqual(
            resolve_survival_category_for_split('risk_distribution', 'train_external'),
            'risk_hist_train_external',
        )
        self.assertEqual(
            resolve_survival_category_for_split('calibration_horizon', 'train_external'),
            'calibration_horizon_train_external',
        )

    def test_plot_analyzer_options_hide_test_when_train_on_all(self):
        keys = {key for _, key in plot_analyzer_split_options(
            has_internal_test=False, has_external=True,
        )}
        self.assertEqual(keys, {'train', 'external', 'train_external'})
        surv_keys = {key for _, key in survival_split_options_for_plot(
            'km', external_available=True, has_internal_test=False,
        )}
        self.assertEqual(surv_keys, {'train', 'external', 'train_external'})


if __name__ == '__main__':
    unittest.main()
