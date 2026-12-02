# -*- coding: utf-8 -*-
"""Train-on-all-data extra option (Classification): default remains Train/Test."""
from __future__ import annotations

import unittest

import pandas as pd

from classification.classification_split import (
    DEFAULT_TEST_PCT,
    DEFAULT_TRAIN_PCT,
    default_visualization_split_key,
    has_internal_test_split,
    holdout_split_name,
    holdout_split_name_from_metrics,
    resolve_split_percentages,
    row_has_internal_test,
    train_on_all_data_enabled,
    visualization_split_options,
)


class TestClassificationSplitHelpers(unittest.TestCase):
    def test_default_is_internal_test_split(self):
        self.assertFalse(train_on_all_data_enabled(False))
        self.assertFalse(train_on_all_data_enabled(None))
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

    def test_normal_split_never_reaches_100_train(self):
        train, test = resolve_split_percentages(False, 100, 0)
        self.assertLess(train, 100.0)
        self.assertGreater(test, 0.0)

    def test_holdout_from_metrics_prefers_test(self):
        self.assertEqual(
            holdout_split_name_from_metrics({'Accuracy Test': 0.8}),
            'Test',
        )
        self.assertEqual(
            holdout_split_name_from_metrics({'Accuracy External': 0.7}),
            'External',
        )
        self.assertTrue(row_has_internal_test({'Accuracy Test': 0.9}))
        self.assertFalse(row_has_internal_test({'Accuracy External': 0.9}))

    def test_visualization_options_hide_test_when_train_on_all(self):
        keys = {key for _, key in visualization_split_options(
            has_internal_test=False, has_external=True,
        )}
        self.assertIn('train', keys)
        self.assertIn('external', keys)
        self.assertIn('train_external', keys)
        self.assertNotIn('test', keys)
        self.assertNotIn('train_test', keys)
        self.assertEqual(
            default_visualization_split_key(
                has_internal_test=False, has_external=True,
            ),
            'external',
        )
        self.assertEqual(
            default_visualization_split_key(has_internal_test=True, has_external=False),
            'test',
        )

    def test_visualization_options_omit_train_external_when_test_exists(self):
        keys = {key for _, key in visualization_split_options(
            has_internal_test=True, has_external=True,
        )}
        self.assertIn('test', keys)
        self.assertIn('train_test', keys)
        self.assertIn('test_external', keys)
        self.assertNotIn('train_external', keys)

    def test_plot_analyzer_options_hide_test_when_train_on_all(self):
        from shared.plots.plot_analyzer import plot_analyzer_split_options

        keys = {key for _, key in plot_analyzer_split_options(
            has_internal_test=False, has_external=True,
        )}
        self.assertEqual(keys, {'train', 'external', 'train_external'})


class TestSearchSplitDataTrainOnAll(unittest.TestCase):
    def test_split_data_skips_sklearn_when_train_on_all(self):
        from classification.search_classification import SearchMethod

        search = SearchMethod.__new__(SearchMethod)
        search.train_on_all_data = True
        search.has_internal_test_split = False
        search.target_column = 'label'
        search.problem_type = 'binary'
        search.output_folder = '.'
        search.prepared_data = pd.DataFrame({
            'a': [1, 2, 3, 4],
            'label': [0, 1, 0, 1],
        })
        search.X_external = pd.DataFrame({'a': [5, 6]})
        search.y_external = pd.Series([0, 1])
        search.split_data()
        self.assertEqual(len(search.X_train), 4)
        self.assertIsNone(search.X_test)
        self.assertIsNone(search.y_test)

    def test_split_data_requires_labeled_external(self):
        from classification.classification_split import (
            MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE,
        )
        from classification.search_classification import SearchMethod

        search = SearchMethod.__new__(SearchMethod)
        search.train_on_all_data = True
        search.has_internal_test_split = False
        search.target_column = 'label'
        search.problem_type = 'binary'
        search.output_folder = '.'
        search.prepared_data = pd.DataFrame({
            'a': [1, 2, 3, 4],
            'label': [0, 1, 0, 1],
        })
        search.X_external = None
        search.y_external = None
        with self.assertRaises(ValueError) as ctx:
            search.split_data()
        self.assertIn('External', str(ctx.exception))
        self.assertEqual(str(ctx.exception), MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE)


class TestRankingFallsBackToExternal(unittest.TestCase):
    def test_ranking_note_mentions_external_when_no_test(self):
        from classification.classification_imbalance import format_classification_ranking_note

        note = format_classification_ranking_note(holdout='External')
        self.assertIn('External', note)
        self.assertIn('not ranked', note)

    def test_sort_pipeline_results_for_display_uses_cv_score_from_external_only_row(self):
        from classification.classification_imbalance import sort_pipeline_results_for_display

        results = [
            {'type': 'csv', 'data': {'CV Score': 0.70, 'Accuracy External': 0.8}},
            {'type': 'csv', 'data': {'CV Score': 0.85, 'Accuracy External': 0.75}},
        ]
        sorted_results = sort_pipeline_results_for_display(results)
        self.assertEqual(sorted_results[0]['data']['CV Score'], 0.85)


class TestResultsCardsPairTrainWithExternal(unittest.TestCase):
    def test_cards_pair_train_with_external_when_no_test(self):
        from shared.results.results_format import classification_metrics_card_rows

        rows = classification_metrics_card_rows({
            'Accuracy Train': 0.9,
            'F1-score Train': 0.88,
            'Accuracy External': 0.7,
            'F1-score External': 0.65,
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
        self.assertNotIn('(test)', joined)


class TestTrainExternalPlotSelection(unittest.TestCase):
    def test_subsets_and_plot_paths_use_train_and_external(self):
        from classification.classification_visualization import (
            _subsets_for_choice,
            plot_paths_for_selection,
        )

        self.assertEqual(
            _subsets_for_choice('train_external'),
            ('train', 'external'),
        )
        pairs = plot_paths_for_selection({}, '.', 'roc_curve', 'train_external')
        self.assertEqual([label for label, _path in pairs], ['Train', 'External'])

    def test_chart_helpers_treat_train_external_as_dual(self):
        from shared.gui.visualization_gui import VisualizationGUI

        self.assertEqual(
            VisualizationGUI._viz_split_to_chart_data_type('train_external'),
            VisualizationGUI._CHART_DATA_TRAIN_EXTERNAL,
        )
        self.assertEqual(
            VisualizationGUI._viz_chart_dual_subsets(
                VisualizationGUI._CHART_DATA_TRAIN_EXTERNAL,
            ),
            [('train', 'Train'), ('external', 'External')],
        )
        self.assertTrue(
            VisualizationGUI._viz_chart_is_dual(
                VisualizationGUI._CHART_DATA_TRAIN_EXTERNAL,
            )
        )
        self.assertFalse(
            VisualizationGUI._viz_chart_is_train_test(
                VisualizationGUI._CHART_DATA_TRAIN_EXTERNAL,
            )
        )


if __name__ == '__main__':
    unittest.main()
