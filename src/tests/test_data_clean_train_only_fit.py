# -*- coding: utf-8 -*-
"""Tests for shared.data.data_clean.apply_train_fitted_outlier_cleaning: the
post-split, fit-on-train/apply-to-test-and-external outlier cleaning step
used instead of whole-file-before-split cleaning for Classification,
Regression and Survival."""
import unittest

import numpy as np
import pandas as pd

from shared.data.data_clean import apply_train_fitted_outlier_cleaning


def _frame(values, columns=('f0', 'f1'), index=None):
    return pd.DataFrame(values, columns=list(columns), index=index)


class TestFeatureLevelBoundsReusedOnTestAndExternal(unittest.TestCase):
    def test_iqr_bounds_fit_on_train_reused_verbatim_on_test(self):
        rng = np.random.RandomState(0)
        train = _frame(rng.randn(200, 2))
        # A value that would NOT be an outlier judged by its own (identical)
        # distribution, but IS an outlier judged by train's tight IQR bounds.
        test = _frame([[0.0, 0.0], [50.0, 0.0]])

        X_train, X_test, X_external, report = apply_train_fitted_outlier_cleaning(
            train, test, None, method='Interquartile Range',
        )
        self.assertIn('feature_level', report)
        self.assertTrue(np.isnan(X_test.loc[1, 'f0']))
        self.assertFalse(np.isnan(X_test.loc[0, 'f0']))
        self.assertIsNone(X_external)

    def test_zscore_bounds_reused_not_recomputed_from_test_distribution(self):
        rng = np.random.RandomState(1)
        train = _frame(rng.normal(loc=0.0, scale=1.0, size=(200, 2)))
        # If Z-Score were refit on `test` alone (mean=100, std near 0), both rows
        # would look "normal" relative to each other. Using train's bounds,
        # both should be flagged as extreme.
        test = _frame([[100.0, 0.0], [100.1, 0.0]])

        _, X_test, _, _ = apply_train_fitted_outlier_cleaning(
            train, test, None, method='Z-Score', threshold=3,
        )
        self.assertTrue(np.isnan(X_test.loc[0, 'f0']))
        self.assertTrue(np.isnan(X_test.loc[1, 'f0']))

    def test_external_gets_same_bounds_as_test(self):
        rng = np.random.RandomState(2)
        train = _frame(rng.randn(200, 2))
        probe = _frame([[0.0, 0.0], [50.0, 0.0]])

        X_train, X_test, X_external, _ = apply_train_fitted_outlier_cleaning(
            train, probe.copy(), probe.copy(), method='Modified Z-Score',
        )
        pd.testing.assert_frame_equal(X_test, X_external)

    def test_method_none_skips_feature_level_entirely(self):
        rng = np.random.RandomState(3)
        train = _frame(rng.randn(50, 2))
        test = _frame([[500.0, 0.0]])
        X_train, X_test, _, report = apply_train_fitted_outlier_cleaning(
            train, test, None, method='None',
        )
        self.assertNotIn('feature_level', report)
        self.assertFalse(np.isnan(X_test.loc[0, 'f0']))


class TestSampleLevelOnlyDropsTrainRows(unittest.TestCase):
    def _frame_with_row_outliers(self, n=60, p=4, seed=0):
        rng = np.random.RandomState(seed)
        X = rng.randn(n, p)
        X[0] = 30.0
        X[1] = -30.0
        return _frame(X, columns=[f'f{i}' for i in range(p)])

    def test_isolation_forest_drops_only_from_train(self):
        train = self._frame_with_row_outliers(seed=0)
        test = self._frame_with_row_outliers(seed=1)  # also has 2 "outlier" rows
        external = self._frame_with_row_outliers(seed=2)
        n_test_before, n_external_before = len(test), len(external)

        X_train, X_test, X_external, report = apply_train_fitted_outlier_cleaning(
            train, test, external,
            method='Isolation Forest', contamination=0.05,
        )
        self.assertLess(len(X_train), len(train))
        self.assertEqual(len(X_test), n_test_before)
        self.assertEqual(len(X_external), n_external_before)
        pd.testing.assert_frame_equal(X_test, test)
        pd.testing.assert_frame_equal(X_external, external)
        self.assertIn('sample_level', report)
        self.assertEqual(report['sample_level']['method'], 'Isolation Forest')

    def test_additional_sample_level_layered_on_feature_level_still_train_only(self):
        train = self._frame_with_row_outliers(seed=0)
        test = self._frame_with_row_outliers(seed=1)
        n_test_before = len(test)

        X_train, X_test, _, report = apply_train_fitted_outlier_cleaning(
            train, test, None,
            method='Z-Score', sample_level_method='Isolation Forest',
            threshold=3, contamination=0.05,
        )
        self.assertIn('feature_level', report)
        self.assertIn('sample_level', report)
        self.assertEqual(len(X_test), n_test_before)
        self.assertLess(len(X_train), len(train))


class TestExcessiveMissingThreshold(unittest.TestCase):
    def test_columns_decided_from_train_dropped_identically_everywhere(self):
        train = pd.DataFrame({
            'keep': np.random.RandomState(0).randn(40),
            'mostly_missing': [np.nan] * 30 + list(range(10)),
        })
        # Fully populated in test/external, so it would NOT be flagged if decided
        # from test/external's own missingness.
        test = pd.DataFrame({'keep': range(5), 'mostly_missing': range(5)})
        external = pd.DataFrame({'keep': range(3), 'mostly_missing': range(3)})

        X_train, X_test, X_external, report = apply_train_fitted_outlier_cleaning(
            train, test, external, method='None',
            col_missing_pct_enabled=True, col_missing_pct=50.0,
        )
        self.assertEqual(report.get('excessive_missing_columns_dropped'), ['mostly_missing'])
        self.assertNotIn('mostly_missing', X_train.columns)
        self.assertNotIn('mostly_missing', X_test.columns)
        self.assertNotIn('mostly_missing', X_external.columns)
        self.assertIn('keep', X_test.columns)

    def test_rows_dropped_independently_from_train_test_and_external(self):
        # The row threshold is a fixed, user-set percentage judged on each
        # row's own missingness (not a rule fit from train's distribution),
        # so it applies to test/external rows too, independently of train.
        train = pd.DataFrame({
            'a': [1.0, np.nan, 3.0],
            'b': [1.0, np.nan, 3.0],
        })
        test = pd.DataFrame({'a': [np.nan, 1.0], 'b': [np.nan, 1.0]})
        external = pd.DataFrame({'a': [np.nan, 2.0], 'b': [np.nan, 2.0]})

        X_train, X_test, X_external, report = apply_train_fitted_outlier_cleaning(
            train, test, external, method='None',
            row_missing_pct_enabled=True, row_missing_pct=50.0,
        )
        self.assertEqual(report.get('excessive_missing_rows_dropped_train'), 1)
        self.assertEqual(report.get('excessive_missing_rows_dropped_test'), 1)
        self.assertEqual(report.get('excessive_missing_rows_dropped_external'), 1)
        self.assertEqual(len(X_train), 2)
        self.assertEqual(len(X_test), 1)
        self.assertEqual(len(X_external), 1)

    def test_row_threshold_never_empties_a_frame(self):
        # The "never empty the table" safety guard applies per-frame.
        test = pd.DataFrame({'a': [np.nan, np.nan], 'b': [np.nan, np.nan]})
        train = pd.DataFrame({'a': [1.0, 2.0], 'b': [1.0, 2.0]})

        _, X_test, _, report = apply_train_fitted_outlier_cleaning(
            train, test, None, method='None',
            row_missing_pct_enabled=True, row_missing_pct=50.0,
        )
        self.assertEqual(len(X_test), 2)
        self.assertNotIn('excessive_missing_rows_dropped_test', report)


class TestNoneInputsHandledGracefully(unittest.TestCase):
    def test_test_and_external_none_is_fine(self):
        rng = np.random.RandomState(0)
        train = _frame(rng.randn(50, 2))
        X_train, X_test, X_external, _ = apply_train_fitted_outlier_cleaning(
            train, None, None, method='Interquartile Range',
        )
        self.assertIsNone(X_test)
        self.assertIsNone(X_external)
        self.assertIsInstance(X_train, pd.DataFrame)


if __name__ == '__main__':
    unittest.main()


class TestFeatureLevelSkipsEncodedCategoricals(unittest.TestCase):
    """Rare one-hot / binary / factorized levels must not be masked as outliers."""

    @staticmethod
    def _encoded(n, seed):
        rng = np.random.RandomState(seed)
        site = rng.choice(['A', 'B', 'C', 'D'], size=n, p=[0.55, 0.25, 0.12, 0.08])
        df = pd.DataFrame({
            'age': rng.normal(60, 10, size=n),
            'smoker': (rng.rand(n) < 0.08).astype(float),          # binary-encoded text
            'flag01': (rng.rand(n) < 0.05).astype(int),            # raw numeric 0/1
            'icd_code': rng.choice([0, 1, 2, 3, 40], size=n, p=[0.5, 0.3, 0.1, 0.07, 0.03]).astype(float),
        })
        for level in 'ABCD':
            df[f'site_{level}'] = (site == level).astype(float)
        return df

    GROUPS = {
        'site': {'columns': ['site_A', 'site_B', 'site_C', 'site_D'], 'missing_column': None},
        'icd': {'columns': ['icd_code'], 'missing_value': None},
    }
    ENCODED = ['smoker', 'flag01', 'icd_code', 'site_A', 'site_B', 'site_C', 'site_D']

    def _run(self, method, **kwargs):
        train, test, ext = self._encoded(300, 0), self._encoded(80, 1), self._encoded(60, 2)
        test.loc[test.index[0], 'age'] = 500.0
        out = apply_train_fitted_outlier_cleaning(
            train, test, ext, method=method, categorical_groups=self.GROUPS,
            row_missing_pct_enabled=True, row_missing_pct=30.0, **kwargs,
        )
        return (train, test, ext), out

    def test_rare_levels_never_masked_and_no_rows_dropped(self):
        for method in ('Interquartile Range', 'Z-Score', 'Modified Z-Score'):
            with self.subTest(method=method):
                inputs, (X_train, X_test, X_ext, report) = self._run(method)
                for before, after in zip(inputs, (X_train, X_test, X_ext)):
                    self.assertEqual(len(before), len(after))
                    pd.testing.assert_frame_equal(after[self.ENCODED], before[self.ENCODED])
                self.assertEqual(report['feature_level']['bounds_columns'], ['age'])
                self.assertCountEqual(
                    report['feature_level']['skipped_columns'], self.ENCODED,
                )

    def test_continuous_outlier_still_masked(self):
        _, (_, X_test, _, _) = self._run('Interquartile Range')
        self.assertTrue(np.isnan(X_test['age'].iloc[0]))

    def test_binary_missing_still_counts_for_column_threshold(self):
        train = self._encoded(100, 3)
        train.loc[train.index[:70], 'smoker'] = np.nan
        X_train, _, _, report = apply_train_fitted_outlier_cleaning(
            train, None, None, method='Interquartile Range',
            categorical_groups=self.GROUPS, col_missing_pct_enabled=True, col_missing_pct=50.0,
        )
        self.assertNotIn('smoker', X_train.columns)
        self.assertIn('smoker', report['excessive_missing_columns_dropped'])


class TestFeatureLevelSkipsZeroSpread(unittest.TestCase):
    """A mostly-zero count has IQR = 0: IQR would mask every non-zero value."""

    @staticmethod
    def _frame(n, seed):
        rng = np.random.RandomState(seed)
        # > 10 levels, so it is not skipped as a low-cardinality ordinal code.
        visits = np.where(rng.rand(n) < 0.8, 0, rng.randint(1, 30, n)).astype(float)
        return pd.DataFrame({'age': rng.normal(60, 10, n), 'visits': visits})

    def test_iqr_skips_zero_iqr_column(self):
        train, test = self._frame(300, 0), self._frame(80, 1)
        X_train, X_test, _, report = apply_train_fitted_outlier_cleaning(
            train, test, None, method='Interquartile Range',
        )
        pd.testing.assert_series_equal(X_train['visits'], train['visits'])
        pd.testing.assert_series_equal(X_test['visits'], test['visits'])
        self.assertIn('visits', report['feature_level']['skipped_columns'])
        self.assertEqual(report['feature_level']['bounds_columns'], ['age'])

    def test_zscore_still_checks_column_with_nonzero_std(self):
        _, _, _, report = apply_train_fitted_outlier_cleaning(
            self._frame(300, 0), None, None, method='Z-Score',
        )
        self.assertIn('visits', report['feature_level']['bounds_columns'])


class TestClusteringWholeDataCleaning(unittest.TestCase):
    """Clustering cleans the whole encoded dataset with the same function and skip rules."""

    def _search(self, X, y_true=None, **cleaning):
        from clustering.search_clustering import SearchMethodClustering

        search = SearchMethodClustering.__new__(SearchMethodClustering)
        search.output_folder = None
        search.X = X.copy()
        search.prepared_data = X.assign(benchmark=y_true) if y_true is not None else X.copy()
        search.y_true = pd.Series(y_true) if y_true is not None else None
        search.cleaning_feature_level_method = cleaning.pop('method', 'None')
        search.cleaning_run_kwargs = cleaning
        search.cleaning_report = {}
        search.run_outlier_cleaning()
        return search

    def _frame(self, n=200):
        rng = np.random.RandomState(0)
        df = pd.DataFrame({
            'age': rng.normal(60, 10, n),
            'flag01': (rng.rand(n) < 0.05).astype(int),
            'visits': np.where(rng.rand(n) < 0.8, 0, rng.randint(1, 6, n)).astype(float),
        })
        df.loc[0, 'age'] = 500.0
        return df

    def test_same_skip_rules_as_supervised(self):
        df = self._frame()
        for method in ('Interquartile Range', 'Z-Score', 'Modified Z-Score'):
            with self.subTest(method=method):
                search = self._search(df, method=method)
                pd.testing.assert_series_equal(search.X['flag01'], df['flag01'])
                if method != 'Z-Score':
                    pd.testing.assert_series_equal(search.X['visits'], df['visits'])
                self.assertTrue(np.isnan(search.X.loc[0, 'age']))

    def test_row_drop_keeps_data_and_benchmark_aligned(self):
        df = self._frame()
        df.loc[[3, 7], ['age', 'visits']] = np.nan
        y = np.arange(len(df))
        search = self._search(df, y_true=y, row_missing_pct_enabled=True, row_missing_pct=50.0)
        self.assertEqual(len(search.X), len(df) - 2)
        self.assertEqual(len(search.prepared_data), len(search.X))
        self.assertNotIn(3, list(search.y_true))
        self.assertNotIn(7, list(search.y_true))
        self.assertEqual(list(search.y_true), list(search.prepared_data['benchmark']))

    def test_nothing_selected_leaves_data_unchanged(self):
        df = self._frame()
        search = self._search(df)
        pd.testing.assert_frame_equal(search.X, df)


class TestModifiedZScoreWithMissingValues(unittest.TestCase):
    """Median/MAD ignore missing values, so a column with NaNs is still checked."""

    def test_outlier_masked_despite_missing_values(self):
        rng = np.random.RandomState(0)
        train = _frame(rng.randn(200, 2))
        train.loc[[3, 7], 'f0'] = np.nan
        train.loc[10, 'f0'] = 50.0
        test = _frame([[0.0, 0.0], [50.0, 0.0], [np.nan, 0.0]])
        X_train, X_test, _, report = apply_train_fitted_outlier_cleaning(
            train, test, None, method='Modified Z-Score',
        )
        self.assertTrue(np.isnan(X_train.loc[10, 'f0']))
        self.assertTrue(np.isnan(X_test.loc[1, 'f0']))
        self.assertFalse(np.isnan(X_test.loc[0, 'f0']))
        self.assertIn('f0', report['feature_level']['bounds_columns'])
