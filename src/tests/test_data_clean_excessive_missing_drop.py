# -*- coding: utf-8 -*-
"""
Excessive-missing row/column drop (row_missing_pct / col_missing_pct).

Percentage-based (means the same thing regardless of table size), off by
default, and never auto-overridden: whatever the caller passes is exactly
what gets used, on tables of any size including a 15-row x 14-feature table.
Runs in apply_train_fitted_outlier_cleaning after feature-level masking, so an
outlier-masked cell counts as missing. Hygiene cleaning (run_data_cleaning)
never applies these thresholds.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_clean import apply_train_fitted_outlier_cleaning, run_data_cleaning  # noqa: E402


def _fifteen_row_features(n=15, seed=0):
    """A table with < 20 rows AND < 20 feature columns."""
    rng = np.random.RandomState(seed)
    return pd.DataFrame({f'f{i}': rng.normal(size=n) for i in range(14)})


def _with_row0_outliers(df):
    for col in list(df.columns)[:8]:  # 8/14 = 57% of row 0's cells will be flagged
        df.loc[0, col] = 1000.0
    return df


def _clean(X, **kwargs):
    X_out, _, _, report = apply_train_fitted_outlier_cleaning(X, None, None, **kwargs)
    return X_out, report


class TestExcessiveMissingDrop(unittest.TestCase):
    def test_disabled_by_default_even_on_tiny_table(self):
        df = _with_row0_outliers(_fifteen_row_features())
        out, _ = _clean(df, method='Interquartile Range', constant_value=1.5)
        self.assertEqual(len(out), len(df))
        self.assertIn(0, out.index)
        self.assertEqual(len(out.columns), len(df.columns))

    def test_row_threshold_drops_only_above_the_set_percentage(self):
        df = _with_row0_outliers(_fifteen_row_features())
        out, _ = _clean(
            df, method='Interquartile Range', constant_value=1.5,
            row_missing_pct_enabled=True, row_missing_pct=50.0,
        )
        self.assertNotIn(0, out.index)
        self.assertEqual(len(out), len(df) - 1)

    def test_explicit_user_threshold_is_never_overridden_by_table_size(self):
        df = _with_row0_outliers(_fifteen_row_features())
        out, _ = _clean(
            df, method='Interquartile Range', constant_value=1.5,
            row_missing_pct_enabled=True, row_missing_pct=90.0,
        )
        self.assertIn(0, out.index)
        self.assertEqual(len(out), len(df))

    def test_column_threshold_applies_when_method_is_none(self):
        df = _fifteen_row_features()
        df['bad_col'] = [np.nan] * 13 + [1.0, 2.0]  # 13/15 = 87% missing
        out, report = _clean(
            df, method='None', col_missing_pct_enabled=True, col_missing_pct=50.0,
        )
        self.assertNotIn('bad_col', out.columns)
        self.assertIn('f0', out.columns)
        self.assertEqual(report['excessive_missing_columns_dropped'], ['bad_col'])

    def test_would_drop_every_row_keeps_all_rows_instead(self):
        df = _fifteen_row_features(n=10)
        df.iloc[:, 0] = np.nan
        out, _ = _clean(df, method='None', row_missing_pct_enabled=True, row_missing_pct=1.0)
        self.assertEqual(len(out), len(df))

    def test_rows_dropped_reported(self):
        df = _with_row0_outliers(_fifteen_row_features())
        _, report = _clean(
            df, method='Interquartile Range', constant_value=1.5,
            row_missing_pct_enabled=True, row_missing_pct=40.0,
        )
        self.assertEqual(report['excessive_missing_rows_dropped_train'], 1)


class TestHygieneNeverAppliesThresholds(unittest.TestCase):
    """run_data_cleaning (hygiene) leaves outliers and mostly-missing columns alone."""

    def test_run_data_cleaning_keeps_outliers_and_sparse_columns(self):
        df = _with_row0_outliers(_fifteen_row_features())
        df['bad_col'] = [np.nan] * 13 + [1.0, 2.0]
        df['class'] = np.random.RandomState(1).randint(0, 2, len(df))
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'tiny.csv')
            df.to_csv(path, index=False)
            out = run_data_cleaning(
                path, output_path=os.path.join(root, 'cleaned.csv'),
                label_columns=['class'], columns_to_auto_remove=[],
            )
            cleaned = pd.read_csv(out)
        self.assertEqual(len(cleaned), len(df))
        self.assertIn('bad_col', cleaned.columns)
        self.assertEqual(cleaned.loc[0, 'f0'], 1000.0)


if __name__ == '__main__':
    unittest.main()
