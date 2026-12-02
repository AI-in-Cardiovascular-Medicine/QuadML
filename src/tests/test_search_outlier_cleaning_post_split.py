# -*- coding: utf-8 -*-
"""Integration tests for each SearchMethod's run_outlier_cleaning().

For classification, regression and survival, train is left unchanged
so CV can fit cleaning inside each fold; this method only drops held-out
high-missing rows and writes cleaning_report.json.
"""
import unittest

import numpy as np
import pandas as pd


def _frame(n=40, p=3, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    return pd.DataFrame(X, columns=[f'f{i}' for i in range(p)])


class TestClassificationOutlierCleaningPostSplit(unittest.TestCase):
    def test_sample_level_leaves_train_intact_but_records_report(self):
        from classification.search_classification import SearchMethod

        X_train = _frame(seed=0)
        X_train.iloc[0] = 30.0
        X_train.iloc[1] = -30.0
        X_test = _frame(seed=1)
        n_test_before = len(X_test)
        y_train = pd.Series(
            np.random.RandomState(0).randint(0, 2, len(X_train)), index=X_train.index,
        )

        search = SearchMethod.__new__(SearchMethod)
        search.output_folder = None
        search.X_train = X_train.copy()
        search.X_test = X_test
        search.X_external = None
        search.y_train = y_train
        search.sample_id_train = None
        search.cleaning_feature_level_method = 'None'
        search.cleaning_run_kwargs = {'sample_level_method': 'Isolation Forest', 'contamination': 0.05}

        search.run_outlier_cleaning()

        # Train stays full for CV; drops happen inside the pipeline.
        self.assertEqual(len(search.X_train), len(X_train))
        self.assertEqual(len(search.y_train), len(X_train))
        self.assertEqual(len(search.X_test), n_test_before)
        self.assertIsNotNone(search.cleaning_report)
        self.assertIn('sample_level', search.cleaning_report)
        self.assertTrue(search.cleaning_report.get('fitted_inside_cv'))
        self.assertGreater(search.cleaning_report['sample_level']['rows_dropped'], 0)

    def test_feature_level_report_without_mutating_holdout_frames(self):
        from classification.search_classification import SearchMethod
        from shared.data.data_clean import FeatureOutlierTransformer

        X_train = _frame(seed=2)
        X_test = pd.DataFrame([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], columns=['f0', 'f1', 'f2'])
        X_external = X_test.copy()

        search = SearchMethod.__new__(SearchMethod)
        search.output_folder = None
        search.X_train = X_train
        search.X_test = X_test.copy()
        search.X_external = X_external.copy()
        search.y_train = pd.Series(
            np.random.RandomState(0).randint(0, 2, len(X_train)), index=X_train.index,
        )
        search.sample_id_train = None
        search.cleaning_feature_level_method = 'Interquartile Range'
        search.cleaning_run_kwargs = {}

        search.run_outlier_cleaning()

        self.assertEqual(len(search.X_train), len(X_train))
        # Holdout frames stay raw; pipeline transform applies bounds at predict.
        self.assertFalse(np.isnan(search.X_test.loc[1, 'f0']))
        self.assertIn('feature_level', search.cleaning_report)
        tr = FeatureOutlierTransformer(method='Interquartile Range')
        tr.fit(X_train)
        masked = tr.transform(X_test)
        self.assertTrue(np.isnan(masked.loc[1, 'f0']))
        self.assertFalse(np.isnan(masked.loc[0, 'f0']))

    def test_no_method_no_threshold_is_a_no_op(self):
        from classification.search_classification import SearchMethod

        X_train = _frame(seed=3)
        X_test = _frame(seed=4)
        search = SearchMethod.__new__(SearchMethod)
        search.output_folder = None
        search.X_train = X_train
        search.X_test = X_test
        search.X_external = None
        search.y_train = pd.Series(range(len(X_train)), index=X_train.index)
        search.sample_id_train = None
        search.cleaning_feature_level_method = 'None'
        search.cleaning_run_kwargs = {}
        search.cleaning_report = None  # __init__ normally sets this before run_outlier_cleaning()

        search.run_outlier_cleaning()

        pd.testing.assert_frame_equal(search.X_train, X_train)
        pd.testing.assert_frame_equal(search.X_test, X_test)
        self.assertIsNone(search.cleaning_report)

    def test_missing_threshold_row_drop_realigns_test_and_external_labels(self):
        # Train row drops are deferred to the CV pipeline sampler; held-out
        # frames still drop high-missing rows here (fixed per-row rule).
        from classification.search_classification import SearchMethod

        X_train = pd.DataFrame({'a': [1.0, np.nan], 'b': [1.0, np.nan]})
        X_test = pd.DataFrame({'a': [1.0, np.nan], 'b': [1.0, np.nan]}, index=[10, 11])
        X_external = pd.DataFrame({'a': [1.0, np.nan], 'b': [1.0, np.nan]}, index=[20, 21])

        search = SearchMethod.__new__(SearchMethod)
        search.output_folder = None
        search.X_train = X_train
        search.X_test = X_test
        search.X_external = X_external
        search.y_train = pd.Series([0, 1], index=X_train.index)
        search.y_test = pd.Series([0, 1], index=X_test.index)
        search.y_external = pd.Series([0, 1], index=X_external.index)
        search.sample_id_train = pd.Series(['t0', 't1'], index=X_train.index)
        search.sample_id_test = pd.Series(['s10', 's11'], index=X_test.index)
        search.sample_id_external = pd.Series(['e20', 'e21'], index=X_external.index)
        search.cleaning_feature_level_method = 'None'
        search.cleaning_run_kwargs = {'row_missing_pct_enabled': True, 'row_missing_pct': 50.0}

        search.run_outlier_cleaning()

        self.assertEqual(len(search.X_train), 2)  # train drops deferred to pipeline
        self.assertEqual(len(search.X_test), 1)
        self.assertEqual(len(search.X_external), 1)
        self.assertTrue(search.y_test.index.equals(search.X_test.index))
        self.assertTrue(search.y_external.index.equals(search.X_external.index))
        self.assertTrue(search.sample_id_test.index.equals(search.X_test.index))
        self.assertTrue(search.sample_id_external.index.equals(search.X_external.index))

    def test_get_pipeline_inserts_outlier_steps_before_imputation(self):
        from classification.search_classification import MainPipeline
        from sklearn.linear_model import LogisticRegression

        pipe = MainPipeline.get_pipeline(
            'mean', 'Simple Imputation', {},
            'Standard Scaler', {},
            'None', {},
            LogisticRegression(max_iter=100),
            'max',
            cleaning_feature_level_method='Interquartile Range',
            cleaning_run_kwargs={'sample_level_method': 'Isolation Forest', 'contamination': 0.05},
        )
        names = [n for n, _ in pipe.steps]
        self.assertEqual(names[0], 'outlier_feature')
        self.assertEqual(names[1], 'outlier_sampler')
        self.assertEqual(names[2], 'imputation_method')
        self.assertTrue(type(pipe).__module__.startswith('imblearn'))



class TestOutlierCleaningExternalAndErrors(unittest.TestCase):
    """Cleaning report is saved; failures stop the run; holdout frames stay raw."""

    def _search(self, X_external, output_folder=None):
        from classification.search_classification import SearchMethod

        X_train = _frame(n=100, seed=4)
        X_train.loc[0, 'f0'] = 50.0
        search = SearchMethod.__new__(SearchMethod)
        search.X_train = X_train
        search.X_test = None
        search.X_external = X_external
        search.y_train = pd.Series(np.zeros(len(X_train)), index=X_train.index)
        search.y_external = pd.Series(np.zeros(len(X_external)), index=X_external.index)
        search.sample_id_train = None
        search.output_folder = output_folder
        search.cleaning_feature_level_method = 'Interquartile Range'
        search.cleaning_run_kwargs = {}
        return search

    def test_external_report_saved_without_mutating_frames(self):
        import json
        import os
        import tempfile

        from shared.data.data_clean import FeatureOutlierTransformer

        external = pd.DataFrame({'f0': [0.0, 60.0], 'f1': [0.0, 0.0]})  # no f2
        with tempfile.TemporaryDirectory() as folder:
            search = self._search(external, folder)
            X_train_before = search.X_train.copy()
            search.run_outlier_cleaning()
            pd.testing.assert_frame_equal(search.X_train, X_train_before)
            # External stays raw pre-predict; transformer would mask using train bounds.
            self.assertFalse(np.isnan(search.X_external.loc[1, 'f0']))
            tr = FeatureOutlierTransformer(method='Interquartile Range')
            tr.fit(X_train_before)
            masked = tr.transform(external)
            self.assertTrue(np.isnan(masked.loc[1, 'f0']))
            with open(os.path.join(folder, 'cleaning_report.json')) as handle:
                report = json.load(handle)
        self.assertEqual(report['feature_level']['method'], 'Interquartile Range')
        self.assertTrue(report.get('fitted_inside_cv'))

    def test_cleaning_error_stops_the_run(self):
        from unittest import mock

        search = self._search(pd.DataFrame({'f0': [0.0], 'f1': [0.0], 'f2': [0.0]}))
        with mock.patch(
            'shared.data.data_clean.make_outlier_cleaning_estimators',
            side_effect=ValueError('boom'),
        ):
            with self.assertRaisesRegex(RuntimeError, 'Outlier cleaning failed: boom'):
                search.run_outlier_cleaning()


class TestAlignExternalToTraining(unittest.TestCase):
    def test_missing_added_empty_extra_dropped_order_matches(self):
        import os
        import tempfile

        from shared.data.external_columns import align_external_to_training

        with tempfile.TemporaryDirectory() as folder:
            train = os.path.join(folder, 'final_file.csv')
            ext = os.path.join(folder, 'final_file_external.csv')
            pd.DataFrame({'a': [1.0], 'site_B': [0.0], 'b': [2.0], 'y': [1]}).to_csv(train, index=False)
            pd.DataFrame({'y': [0, 1], 'b': [5.0, 6.0], 'a': [3.0, 4.0], 'extra': [9, 9]}).to_csv(ext, index=False)
            result = align_external_to_training(ext, train)
            out = pd.read_csv(ext)
        self.assertEqual(result, {'added': ['site_B'], 'dropped': ['extra']})
        self.assertEqual(list(out.columns), ['a', 'site_B', 'b', 'y'])
        self.assertTrue(out['site_B'].isna().all())
        self.assertEqual(list(out['a']), [3.0, 4.0])


class TestRegressionOutlierCleaningPostSplit(unittest.TestCase):
    def test_sample_level_leaves_train_intact_but_records_report(self):
        from regression.search_regression import SearchMethod

        X_train = _frame(seed=0)
        X_train.iloc[0] = 30.0
        X_train.iloc[1] = -30.0
        X_test = _frame(seed=1)
        n_test_before = len(X_test)

        search = SearchMethod.__new__(SearchMethod)
        search.output_folder = None
        search.X_train = X_train.copy()
        search.X_test = X_test
        search.X_external = None
        search.y_train = pd.Series(
            np.random.RandomState(0).randn(len(X_train)), index=X_train.index,
        )
        search.sample_id_train = None
        search.cleaning_feature_level_method = 'None'
        search.cleaning_run_kwargs = {'sample_level_method': 'Isolation Forest', 'contamination': 0.05}

        search.run_outlier_cleaning()

        self.assertEqual(len(search.X_train), len(X_train))
        self.assertEqual(len(search.X_test), n_test_before)
        self.assertEqual(len(search.y_train), len(X_train))
        self.assertIn('sample_level', search.cleaning_report)
        self.assertTrue(search.cleaning_report.get('fitted_inside_cv'))


class TestSurvivalOutlierCleaningPostSplit(unittest.TestCase):
    def test_sample_level_leaves_train_intact_but_records_report(self):
        from importlib import import_module
        search_survival = import_module('survival_analysis.search_survival')
        SearchMethodSurvival = search_survival.SearchMethodSurvival

        X_train = _frame(seed=0)
        X_train.iloc[0] = 30.0
        X_train.iloc[1] = -30.0
        X_test = _frame(seed=1)
        n_test_before = len(X_test)
        duration_train = pd.Series(
            np.random.RandomState(0).uniform(1, 100, len(X_train)), index=X_train.index,
        )
        event_train = pd.Series(
            np.random.RandomState(0).randint(0, 2, len(X_train)), index=X_train.index,
        )

        search = SearchMethodSurvival.__new__(SearchMethodSurvival)
        search.output_folder = None
        search.X_train = X_train.copy()
        search.X_test = X_test
        search.X_external = None
        search.duration_train = duration_train
        search.event_train = event_train
        search.sample_id_train = None
        search.cleaning_feature_level_method = 'None'
        search.cleaning_run_kwargs = {'sample_level_method': 'Isolation Forest', 'contamination': 0.05}

        search.run_outlier_cleaning()

        self.assertEqual(len(search.X_train), len(X_train))
        self.assertEqual(len(search.X_test), n_test_before)
        self.assertTrue(search.duration_train.index.equals(search.X_train.index))
        self.assertTrue(search.event_train.index.equals(search.X_train.index))
        self.assertIn('sample_level', search.cleaning_report)
        self.assertTrue(search.cleaning_report.get('fitted_inside_cv'))

    def test_missing_threshold_row_drop_realigns_test_duration_event(self):
        from importlib import import_module
        search_survival = import_module('survival_analysis.search_survival')
        SearchMethodSurvival = search_survival.SearchMethodSurvival

        X_train = pd.DataFrame({'a': [1.0, np.nan], 'b': [1.0, np.nan]})
        X_test = pd.DataFrame({'a': [1.0, np.nan], 'b': [1.0, np.nan]}, index=[10, 11])

        search = SearchMethodSurvival.__new__(SearchMethodSurvival)
        search.output_folder = None
        search.X_train = X_train
        search.X_test = X_test
        search.X_external = None
        search.duration_train = pd.Series([5.0, 6.0], index=X_train.index)
        search.event_train = pd.Series([1, 0], index=X_train.index)
        search.duration_test = pd.Series([7.0, 8.0], index=X_test.index)
        search.event_test = pd.Series([1, 0], index=X_test.index)
        search.sample_id_train = None
        search.sample_id_test = None
        search.cleaning_feature_level_method = 'None'
        search.cleaning_run_kwargs = {'row_missing_pct_enabled': True, 'row_missing_pct': 50.0}

        search.run_outlier_cleaning()

        self.assertEqual(len(search.X_train), 2)  # train drops deferred to pipeline
        self.assertEqual(len(search.X_test), 1)
        self.assertTrue(search.duration_test.index.equals(search.X_test.index))
        self.assertTrue(search.event_test.index.equals(search.X_test.index))
        self.assertEqual(len(search.y_test), len(search.X_test))


if __name__ == '__main__':
    unittest.main()
