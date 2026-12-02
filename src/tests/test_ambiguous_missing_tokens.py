# -*- coding: utf-8 -*-
"""Ambiguous missing tokens must not wipe targets at read time."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_reading import DataLoader  # noqa: E402
from shared.data.missing_values import (  # noqa: E402
    _AMBIGUOUS_MISSING_STRINGS,
    _READ_NA_VALUES,
    _STRONG_AMBIGUOUS_MISSING_STRINGS,
    _UNAMBIGUOUS_MISSING_STRINGS,
    _WEAK_AMBIGUOUS_MISSING_STRINGS,
    normalize_missing_values,
    prepare_matrix_for_imputation,
    read_csv_normalized,
    split_features_and_target,
)


class TestAmbiguousMissingTokens(unittest.TestCase):
    def test_read_na_values_exclude_ambiguous_tokens(self):
        for token in ('none', 'unknown', '-', '?', '.'):
            self.assertNotIn(token, {str(v).lower() for v in _READ_NA_VALUES})
            self.assertIn(token, _AMBIGUOUS_MISSING_STRINGS)
        for token in ('unknown', '?', 'missing'):
            self.assertIn(token, _STRONG_AMBIGUOUS_MISSING_STRINGS)
        for token in ('none', '-', '--', '.'):
            self.assertIn(token, _WEAK_AMBIGUOUS_MISSING_STRINGS)
        self.assertIn('na', _UNAMBIGUOUS_MISSING_STRINGS)
        self.assertTrue(any(str(v).lower() == 'null' for v in _READ_NA_VALUES))

    def test_target_none_survives_normalize_when_excluded(self):
        df = pd.DataFrame({
            'feat': ['unknown', 'a', 'b'],
            'class': ['none', 'yes', 'no'],
        })
        out, counts = normalize_missing_values(
            df,
            exclude_columns=['class'],
            apply_ambiguous=True,
            return_counts=True,
        )
        self.assertEqual(list(out['class']), ['none', 'yes', 'no'])
        self.assertTrue(pd.isna(out.loc[0, 'feat']))
        self.assertEqual(counts.get('feat'), 1)
        self.assertNotIn('class', counts)

    def test_dataloader_protects_target_with_protected_columns(self):
        df = pd.DataFrame({
            'x': ['unknown', '1', '2'],
            'label': ['none', 'pos', 'neg'],
        })
        loaded = DataLoader(
            df, clean_unwanted_columns=False, protected_columns=['label'],
        )()
        self.assertIsNotNone(loaded)
        self.assertEqual(str(loaded.loc[0, 'label']), 'none')
        self.assertTrue(pd.isna(loaded.loc[0, 'x']))

    def test_read_csv_without_exclude_keeps_ambiguous_until_features_split(self):
        df = pd.DataFrame({
            'x': ['a', 'b'],
            'y': ['none', 'yes'],
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 't.csv')
            df.to_csv(path, index=False)
            loaded = read_csv_normalized(path)
            self.assertEqual(str(loaded.loc[0, 'y']), 'none')
            X, y, _report = split_features_and_target(loaded, 'y', task_type='classification')
            self.assertEqual(str(y.iloc[0]), 'none')
            self.assertEqual(len(X), 2)

    def test_prepare_matrix_applies_ambiguous_on_features(self):
        X = pd.DataFrame({'a': ['unknown', '1.0'], 'b': ['2.0', '3.0']})
        out = prepare_matrix_for_imputation(X)
        self.assertTrue(pd.isna(out.loc[0, 'a']))

    def test_unambiguous_na_still_becomes_nan_everywhere(self):
        df = pd.DataFrame({
            'x': ['NA', '1'],
            'y': ['null', 'yes'],
        })
        out = normalize_missing_values(
            df, exclude_columns=['y'], apply_ambiguous=False,
        )
        self.assertTrue(pd.isna(out.loc[0, 'x']))
        # exclude_columns skips string sentinel wipe on y
        self.assertEqual(str(out.loc[0, 'y']).lower(), 'null')

    def test_empty_exclude_applies_ambiguous_on_all_features(self):
        """Clustering without benchmark: with an empty protect set, ambiguous tokens are wiped in all features."""
        df = pd.DataFrame({
            'a': ['unknown', '1.0'],
            'b': ['?', '2.0'],
        })
        out = normalize_missing_values(df, exclude_columns=[], apply_ambiguous=True)
        self.assertTrue(pd.isna(out.loc[0, 'a']))
        self.assertTrue(pd.isna(out.loc[0, 'b']))

    def test_dataloader_empty_protected_applies_ambiguous(self):
        df = pd.DataFrame({
            'x': ['unknown', '1', '2'],
            'z': ['3', '-', '4'],
        })
        loaded = DataLoader(
            df, clean_unwanted_columns=False, protected_columns=[],
        )()
        self.assertIsNotNone(loaded)
        self.assertTrue(pd.isna(loaded.loc[0, 'x']))
        self.assertTrue(pd.isna(loaded.loc[1, 'z']))

    def test_dataloader_none_protected_keeps_ambiguous(self):
        """Target not yet known: do not wipe possible label tokens."""
        # Keep feature mostly non-numeric so to_numeric coercion does not
        # turn 'unknown' into NaN on its own.
        df = pd.DataFrame({
            'x': ['unknown', 'cat_a', 'cat_b'],
            'label': ['none', 'yes', 'no'],
        })
        loaded = DataLoader(df, clean_unwanted_columns=False)()
        self.assertEqual(str(loaded.loc[0, 'label']), 'none')
        self.assertEqual(str(loaded.loc[0, 'x']), 'unknown')

    def test_read_csv_empty_exclude_applies_ambiguous(self):
        df = pd.DataFrame({'feat': ['unknown', '1.0'], 'y': ['a', 'b']})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 't.csv')
            df.to_csv(path, index=False)
            loaded = read_csv_normalized(path, exclude_columns=[])
            self.assertTrue(pd.isna(loaded.loc[0, 'feat']))

    def test_clustering_feature_matrix_maps_ambiguous(self):
        clustering_dir = os.path.join(_CODE_DIR, 'clustering')
        if clustering_dir not in sys.path:
            sys.path.insert(0, clustering_dir)
        import search_clustering as sc

        df = pd.DataFrame({
            'a': [1.0, np.nan, 3.0],
            'b': [4.0, 5.0, 6.0],
            'mark': ['unknown', '1.0', '2.0'],
        })
        # Force object column with a numeric-looking ambiguous hole.
        df.loc[0, 'b'] = 'unknown'
        X = sc.build_feature_matrix(df)
        self.assertIn('b', X.columns)
        self.assertTrue(pd.isna(X.loc[0, 'b']))

    def test_categorical_none_feature_is_kept(self):
        """Smoking-style none/former/current must not lose the reference level."""
        df = pd.DataFrame({
            'smoking': ['none', 'former', 'current', 'none'],
            'label': [0, 1, 1, 0],
        })
        out = normalize_missing_values(
            df, exclude_columns=['label'], apply_ambiguous=True,
        )
        self.assertEqual(list(out['smoking']), ['none', 'former', 'current', 'none'])

    def test_dash_still_missing_on_mostly_numeric_feature(self):
        df = pd.DataFrame({
            'age': ['40', '-', '55'],
            'label': [0, 1, 0],
        })
        out = normalize_missing_values(
            df, exclude_columns=['label'], apply_ambiguous=True,
        )
        self.assertTrue(pd.isna(out.loc[1, 'age']))
        self.assertEqual(str(out.loc[0, 'age']), '40')


if __name__ == '__main__':
    unittest.main()
