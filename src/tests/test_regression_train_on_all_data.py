# -*- coding: utf-8 -*-
"""Train-on-all-data extra option (Regression): default remains Train/Test."""
from __future__ import annotations

import unittest

import pandas as pd

from classification.classification_split import (
    MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE,
    holdout_split_name_from_metrics,
    row_has_external,
    row_has_internal_test,
)


class TestRegressionSplitHelpers(unittest.TestCase):
    def test_holdout_from_metrics_uses_regression_columns(self):
        self.assertEqual(
            holdout_split_name_from_metrics({'MAE Test': 1.2, 'R² Test': 0.8}),
            'Test',
        )
        self.assertEqual(
            holdout_split_name_from_metrics({'MAE External': 1.4, 'R² External': 0.7}),
            'External',
        )
        self.assertTrue(row_has_internal_test({'MAE Test': 1.1}))
        self.assertFalse(row_has_internal_test({'MAE External': 1.1}))
        self.assertTrue(row_has_external({'R² External': 0.6}))

class TestSearchSplitDataTrainOnAll(unittest.TestCase):
    def test_split_data_skips_sklearn_when_train_on_all(self):
        from regression.search_regression import SearchMethod

        search = SearchMethod.__new__(SearchMethod)
        search.train_on_all_data = True
        search.has_internal_test_split = False
        search.target_column = 'y'
        search.output_folder = '.'
        search.prepared_data = pd.DataFrame({
            'a': [1.0, 2.0, 3.0, 4.0],
            'y': [10.0, 20.0, 30.0, 40.0],
        })
        search.X_external = pd.DataFrame({'a': [5.0, 6.0]})
        search.y_external = pd.Series([50.0, 60.0])
        search.split_data()
        self.assertEqual(len(search.X_train), 4)
        self.assertIsNone(search.X_test)
        self.assertIsNone(search.y_test)

    def test_split_data_requires_labeled_external(self):
        from regression.search_regression import SearchMethod

        search = SearchMethod.__new__(SearchMethod)
        search.train_on_all_data = True
        search.has_internal_test_split = False
        search.target_column = 'y'
        search.output_folder = '.'
        search.prepared_data = pd.DataFrame({
            'a': [1.0, 2.0, 3.0, 4.0],
            'y': [10.0, 20.0, 30.0, 40.0],
        })
        search.X_external = None
        search.y_external = None
        with self.assertRaises(ValueError) as ctx:
            search.split_data()
        self.assertEqual(str(ctx.exception), MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE)


class TestResultsCardsPairTrainWithExternal(unittest.TestCase):
    def test_cards_pair_train_with_external_when_no_test(self):
        from regression.regression_results_format import regression_metrics_card_rows

        rows = regression_metrics_card_rows({
            'MAE Train': 0.4,
            'R² Train': 0.9,
            'MAE External': 0.8,
            'R² External': 0.7,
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

    def test_details_omit_empty_test_section(self):
        from regression.regression_results_format import format_regression_csv_details_text

        text = format_regression_csv_details_text({
            'Regressor': 'Ridge',
            'MAE Train': 0.4,
            'MAE External': 0.8,
        })
        self.assertIn('Training Metrics', text)
        self.assertIn('External Metrics', text)
        self.assertNotIn('Test Metrics', text)


class TestTrainExternalPlotSelection(unittest.TestCase):
    def test_subsets_and_plot_paths_use_train_and_external(self):
        from regression.regression_visualization import (
            _subsets_for_choice,
            plot_paths_for_selection,
        )

        self.assertEqual(
            _subsets_for_choice('train_external'),
            ('train', 'external'),
        )
        pairs = plot_paths_for_selection({}, '.', 'residuals_vs_predicted', 'train_external')
        self.assertEqual([label for label, _path in pairs], ['Train', 'External'])

    def test_plot_analyzer_options_hide_test_when_train_on_all(self):
        from shared.plots.plot_analyzer import plot_analyzer_split_options

        keys = {key for _, key in plot_analyzer_split_options(
            has_internal_test=False, has_external=True,
        )}
        self.assertEqual(keys, {'train', 'external', 'train_external'})


if __name__ == '__main__':
    unittest.main()
