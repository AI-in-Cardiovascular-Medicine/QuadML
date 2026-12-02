# -*- coding: utf-8 -*-
"""Constant-column screen must count NaN so yes/blank flags are kept."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_reading import DataLoader  # noqa: E402


class TestConstantColumnsKeepNanFlags(unittest.TestCase):
    def test_yes_blank_presence_flag_is_kept(self):
        df = pd.DataFrame({
            'age': [40.0, 50.0, 60.0],
            'flag': ['yes', np.nan, 'yes'],
            'target': [0, 1, 0],
        })
        loaded = DataLoader(df, clean_unwanted_columns=True)()
        self.assertIsNotNone(loaded)
        self.assertIn('flag', loaded.columns)

    def test_one_blank_numeric_flag_is_kept(self):
        df = pd.DataFrame({
            'age': [1.0, 2.0, 3.0],
            'flag': [1.0, np.nan, 1.0],
        })
        loaded = DataLoader(df, clean_unwanted_columns=True)()
        self.assertIsNotNone(loaded)
        self.assertIn('flag', loaded.columns)

    def test_truly_constant_column_still_removed(self):
        df = pd.DataFrame({
            'age': [1.0, 2.0, 3.0],
            'const': ['yes', 'yes', 'yes'],
        })
        loaded = DataLoader(df, clean_unwanted_columns=True)()
        self.assertIsNotNone(loaded)
        self.assertNotIn('const', loaded.columns)
        self.assertIn('age', loaded.columns)

    def test_all_nan_column_still_removed(self):
        df = pd.DataFrame({
            'age': [1.0, 2.0, 3.0],
            'empty': [np.nan, np.nan, np.nan],
        })
        loaded = DataLoader(df, clean_unwanted_columns=True)()
        self.assertIsNotNone(loaded)
        self.assertNotIn('empty', loaded.columns)


if __name__ == '__main__':
    unittest.main()
