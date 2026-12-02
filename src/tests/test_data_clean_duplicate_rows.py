# -*- coding: utf-8 -*-
"""Duplicate rows: exact matches (ID included) are removed; rows identical except
for their ID are kept and reported (number, %, continuous columns)."""
import unittest

import numpy as np
import pandas as pd

from shared.data.data_clean import (
    DUPLICATE_COLLAPSE_WARN_FRACTION,
    DataCleaner,
    assess_exact_duplicate_collapse,
)
from shared.data.sample_id import NO_ID_COLUMN_OPTION


def _clean_with_cleaner(df, **kwargs):
    cleaner = DataCleaner(df=df)
    options = dict(
        label_columns=['target'],
        columns_to_auto_remove=[],
        record_id_column='patient_id',
    )
    options.update(kwargs)
    cleaned = cleaner.clean_data(**options)
    return cleaned, cleaner


def _clean(df, **kwargs):
    return _clean_with_cleaner(df, **kwargs)[0]


class TestDuplicateRowsKeepDistinctIds(unittest.TestCase):
    def test_same_features_and_target_with_different_ids_are_kept(self):
        df = pd.DataFrame({
            'patient_id': ['a', 'b', 'c'],
            'f1': [1.0, 1.0, 2.0],
            'f2': [3.0, 3.0, 4.0],
            'target': [0, 0, 1],
        })
        cleaned, cleaner = _clean_with_cleaner(df)
        self.assertEqual(list(cleaned['patient_id']), ['a', 'b', 'c'])
        report = cleaner.last_id_only_duplicates
        self.assertEqual(report['rows'], 2)
        self.assertEqual(report['groups'], 1)
        self.assertAlmostEqual(report['percent'], 66.67, places=2)

    def test_same_features_with_different_targets_are_kept(self):
        df = pd.DataFrame({
            'patient_id': ['a', 'b'],
            'f1': [1.0, 1.0],
            'f2': [3.0, 3.0],
            'target': [0, 1],
        })
        cleaned = _clean(df)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(list(cleaned['target']), [0, 1])

    def test_fully_identical_rows_collapse(self):
        df = pd.DataFrame({
            'patient_id': ['a', 'a', 'b'],
            'f1': [1.0, 1.0, 9.0],
            'f2': [3.0, 3.0, 8.0],
            'target': [0, 0, 1],
        })
        cleaned = _clean(df)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(list(cleaned['patient_id']), ['a', 'b'])


class TestIdOnlyDuplicateReport(unittest.TestCase):
    @staticmethod
    def _frame(n=40, seed=0):
        rng = np.random.RandomState(seed)
        return pd.DataFrame({
            'patient_id': [f'P{i:03d}' for i in range(n)],
            'age': rng.normal(60, 12, n),
            'smoker': rng.choice(['yes', 'no'], n),
            'target': rng.randint(0, 2, n),
        })

    def test_categorical_only_match_reported_without_continuous_flag(self):
        df = self._frame().drop(columns='age')
        df['stage'] = np.random.RandomState(1).choice(['I', 'II'], len(df))
        _, cleaner = _clean_with_cleaner(df)
        report = cleaner.last_id_only_duplicates
        self.assertGreater(report['rows'], 0)
        self.assertEqual(report['continuous_columns'], [])

    def test_continuous_match_flags_columns(self):
        df = self._frame()
        clone = df.iloc[:3].copy()
        clone['patient_id'] = ['X1', 'X2', 'X3']
        df = pd.concat([df, clone], ignore_index=True)
        cleaned, cleaner = _clean_with_cleaner(df)
        self.assertEqual(len(cleaned), len(df))
        report = cleaner.last_id_only_duplicates
        self.assertEqual(report['rows'], 6)
        self.assertEqual(report['groups'], 3)
        self.assertAlmostEqual(report['percent'], round(100 * 6 / len(df), 2))
        self.assertEqual(report['continuous_columns'], ['age'])

    def test_no_report_when_no_id_only_duplicates(self):
        _, cleaner = _clean_with_cleaner(self._frame())
        self.assertIsNone(cleaner.last_id_only_duplicates)


class TestExactDuplicateCollapseWithoutId(unittest.TestCase):
    def test_assess_reports_prevalence_shift_on_discrete_table(self):
        # 20 negatives that share one feature pattern; 20 unique positives.
        rows = [{'f1': 0, 'f2': 0, 'f3': 0, 'target': 0} for _ in range(20)]
        rows.extend(
            {'f1': i % 2, 'f2': (i // 2) % 2, 'f3': 1, 'target': 1}
            for i in range(20)
        )
        df = pd.DataFrame(rows)
        report = assess_exact_duplicate_collapse(df, label_columns=['target'])
        self.assertGreaterEqual(report['fraction'], DUPLICATE_COLLAPSE_WARN_FRACTION)
        self.assertEqual(report['prevalence_before'], 0.5)
        self.assertGreater(report['prevalence_after'], report['prevalence_before'])

    def test_remove_duplicate_rows_false_keeps_all_rows(self):
        df = pd.DataFrame({
            'f1': [1, 1, 2],
            'f2': [3, 3, 4],
            'target': [0, 0, 1],
        })
        cleaned, cleaner = _clean_with_cleaner(
            df,
            record_id_column=NO_ID_COLUMN_OPTION,
            remove_duplicate_rows=False,
        )
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaner.last_cleaning_config['duplicate_rows_removed'], 0)
        self.assertEqual(cleaner.last_cleaning_config['duplicate_rows_detected'], 1)
        self.assertFalse(cleaner.last_cleaning_config['remove_duplicate_rows'])
        self.assertFalse(cleaner.last_cleaning_config['had_record_id'])

    def test_no_id_collapse_records_hygiene_stats(self):
        df = pd.DataFrame({
            'f1': [0, 0, 0, 1],
            'f2': [0, 0, 0, 1],
            'target': [0, 0, 0, 1],
        })
        cleaned, cleaner = _clean_with_cleaner(
            df,
            record_id_column=NO_ID_COLUMN_OPTION,
            remove_duplicate_rows=True,
        )
        self.assertEqual(len(cleaned), 2)
        cfg = cleaner.last_cleaning_config
        self.assertEqual(cfg['duplicate_rows_removed'], 2)
        self.assertGreaterEqual(cfg['duplicate_rows_percent'], 50.0)
        self.assertFalse(cfg['had_record_id'])
        self.assertEqual(cfg['outcome_prevalence_before'], 0.25)
        self.assertEqual(cfg['outcome_prevalence_after'], 0.5)


class TestEmptyFeatureRows(unittest.TestCase):
    def test_rows_with_all_features_missing_are_dropped(self):
        df = pd.DataFrame({
            'patient_id': ['a', 'b', 'c', 'd'],
            'f1': [1.0, np.nan, 2.0, np.nan],
            'f2': [3.0, np.nan, np.nan, np.nan],
            'target': [0, 1, 1, np.nan],
        })
        cleaned, cleaner = _clean_with_cleaner(df)
        self.assertEqual(list(cleaned['patient_id']), ['a', 'c'])
        self.assertEqual(cleaner.last_cleaning_config['empty_feature_rows_removed'], 2)
        self.assertEqual(len(cleaner._sample_id_by_index), len(cleaned))

    def test_partly_missing_rows_kept(self):
        df = pd.DataFrame({
            'patient_id': ['a', 'b'],
            'f1': [1.0, np.nan],
            'f2': [np.nan, 4.0],
            'target': [0, 1],
        })
        cleaned, _ = _clean_with_cleaner(df)
        self.assertEqual(len(cleaned), 2)

    def test_all_zero_rows_kept(self):
        df = pd.DataFrame({
            'patient_id': ['a', 'b'],
            'f1': [0.0, 1.0],
            'f2': [0.0, 2.0],
            'target': [0, 1],
        })
        cleaned, _ = _clean_with_cleaner(df)
        self.assertEqual(len(cleaned), 2)


if __name__ == '__main__':
    unittest.main()
