# -*- coding: utf-8 -*-
"""Duplicate-named columns are dropped by content, not by name alone."""
import os
import sys
import tempfile
import unittest

import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_reading import DataLoader  # noqa: E402


def _load_csv(text):
    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.csv', delete=False, encoding='utf-8', newline='',
    )
    try:
        tmp.write(text)
        tmp.close()
        return DataLoader(tmp.name, clean_unwanted_columns=True)()
    finally:
        os.remove(tmp.name)


class TestRepeatedFileHeaders(unittest.TestCase):
    def test_duplicate_header_with_identical_content_is_dropped(self):
        loaded = _load_csv('age,age,bmi\n1,1,3\n2,2,4\n')
        self.assertEqual(list(loaded.columns), ['age', 'bmi'])
        self.assertEqual(loaded['age'].tolist(), [1, 2])
        self.assertEqual(loaded['bmi'].tolist(), [3, 4])

    def test_three_identical_copies_of_one_header_keep_one_column(self):
        loaded = _load_csv('age,age,age\n1,1,1\n2,2,2\n')
        self.assertEqual(list(loaded.columns), ['age'])
        self.assertEqual(loaded['age'].tolist(), [1, 2])

    def test_duplicate_header_with_different_content_is_kept(self):
        loaded = _load_csv('age,age,bmi\n1,9,3\n2,8,4\n')
        self.assertEqual(list(loaded.columns), ['age', 'age.1', 'bmi'])
        self.assertEqual(loaded['age'].tolist(), [1, 2])
        self.assertEqual(loaded['age.1'].tolist(), [9, 8])

    def test_three_copies_with_different_content_are_all_kept(self):
        loaded = _load_csv('age,age,age\n1,9,7\n2,8,6\n')
        self.assertEqual(list(loaded.columns), ['age', 'age.1', 'age.2'])
        self.assertEqual(loaded['age'].tolist(), [1, 2])
        self.assertEqual(loaded['age.1'].tolist(), [9, 8])
        self.assertEqual(loaded['age.2'].tolist(), [7, 6])

    def test_literal_suffix_header_is_kept(self):
        loaded = _load_csv('age,age.1\n1,9\n2,8\n')
        self.assertEqual(list(loaded.columns), ['age', 'age.1'])
        self.assertEqual(loaded['age'].tolist(), [1, 2])
        self.assertEqual(loaded['age.1'].tolist(), [9, 8])

    def test_different_named_columns_with_identical_content_are_deduped(self):
        loaded = _load_csv('age,years,bmi\n1,1,3\n2,2,4\n')
        self.assertEqual(list(loaded.columns), ['age', 'bmi'])
        self.assertEqual(loaded['age'].tolist(), [1, 2])
        self.assertEqual(loaded['bmi'].tolist(), [3, 4])

    def test_columns_matching_only_after_missing_marker_normalization_are_deduped(self):
        # 'age' uses the text marker '?' for a missing value, 'years' uses an
        # actual empty cell for the same row. They are identical once both become
        # NaN, so the duplicate-content check must run after normalization.
        # Values are not changed here: ambiguous markers like '?' become missing
        # later, on feature columns only, once the target is known.
        loaded = _load_csv('age,years,bmi\n1,1,3\n?,,4\n5,5,6\n')
        self.assertEqual(list(loaded.columns), ['age', 'bmi'])

    def test_duplicate_labels_on_a_directly_provided_dataframe_are_disambiguated(self):
        df = pd.concat(
            [pd.DataFrame({'age': [1, 2]}), pd.DataFrame({'age': [9, 8]})],
            axis=1,
        )
        loaded = DataLoader(df, clean_unwanted_columns=True)()
        self.assertEqual(list(loaded.columns), ['age', 'age_1'])
        self.assertEqual(loaded['age'].tolist(), [1, 2])
        self.assertEqual(loaded['age_1'].tolist(), [9, 8])

    def test_directly_provided_dataframe_dedupes_after_marker_normalization(self):
        df = pd.DataFrame({'age': [1, '?', 5], 'years': [1, None, 5], 'bmi': [3, 4, 6]})
        loaded = DataLoader(df, clean_unwanted_columns=True)()
        self.assertEqual(list(loaded.columns), ['age', 'bmi'])

    def test_target_value_none_is_not_erased_and_not_a_duplicate_marker(self):
        loaded = _load_csv('dx,x\nNone,1\nMild,2\nNone,3\n')
        self.assertEqual(loaded['dx'].tolist(), ['None', 'Mild', 'None'])

    def test_protected_float_target_drops_earlier_int_copy(self):
        df = pd.DataFrame({
            'proxy': pd.Series([1, 2, 3], dtype='int64'),
            'outcome': pd.Series([1.0, 2.0, 3.0], dtype='float64'),
            'bmi': [3, 4, 6],
        })
        loaded = DataLoader(df, protected_columns=['outcome'])()
        self.assertEqual(list(loaded.columns), ['outcome', 'bmi'])
        self.assertEqual(loaded['outcome'].tolist(), [1.0, 2.0, 3.0])

    def test_protected_target_drops_earlier_copy_that_differs_only_by_marker(self):
        df = pd.DataFrame({
            'proxy': [1, None, 5],
            'outcome': [1, '?', 5],
            'bmi': [3, 4, 6],
        })
        loaded = DataLoader(df, protected_columns=['outcome'])()
        self.assertEqual(list(loaded.columns), ['outcome', 'bmi'])
        self.assertEqual(str(loaded.loc[1, 'outcome']), '?')

        df = pd.DataFrame({
            'proxy': [1, None, 5],
            'outcome': [1, 'unknown', 5],
            'bmi': [3, 4, 6],
        })
        loaded = DataLoader(df, protected_columns=['outcome'])()
        self.assertEqual(list(loaded.columns), ['outcome', 'bmi'])
        self.assertEqual(str(loaded.loc[1, 'outcome']), 'unknown')

    def test_preview_load_keeps_content_copies_and_still_drops_junk(self):
        df = pd.DataFrame({
            'age': [1, 2],
            'years': [1, 2],
            'Unnamed: 0': [float('nan'), float('nan')],
        })
        loaded = DataLoader(df, drop_duplicate_content=False)()
        self.assertEqual(list(loaded.columns), ['age', 'years'])


if __name__ == '__main__':
    unittest.main()
