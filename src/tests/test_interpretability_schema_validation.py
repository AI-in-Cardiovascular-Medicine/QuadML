# -*- coding: utf-8 -*-
"""Tests for strict schema validation in shared.interpretability.interpretability_session.DataLoader."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.interpretability.interpretability_session import (  # noqa: E402
    DataLoader,
    InterpretabilitySchemaMismatchError,
)


def _write_csv(path: str, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False)


class TestInterpretabilitySchemaValidation(unittest.TestCase):
    def test_strict_mode_exact_match_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            train_path = os.path.join(td, 'train.csv')
            test_path = os.path.join(td, 'test.csv')
            _write_csv(
                train_path,
                pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'target': [10, 20]}),
            )
            _write_csv(
                test_path,
                pd.DataFrame({'a': [5, 6], 'b': [7, 8], 'target': [30, 40]}),
            )

            loader = DataLoader(
                train_path,
                test_path,
                strict_schema_validation=True,
                allow_schema_auto_align=False,
            )
            loader.load()

            self.assertEqual(list(loader.X_train.columns), ['a', 'b'])
            self.assertEqual(list(loader.X_test.columns), ['a', 'b'])

    def test_strict_mode_missing_feature_raises(self):
        with tempfile.TemporaryDirectory() as td:
            train_path = os.path.join(td, 'train.csv')
            test_path = os.path.join(td, 'test.csv')
            _write_csv(
                train_path,
                pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'target': [10, 20]}),
            )
            _write_csv(
                test_path,
                pd.DataFrame({'a': [5, 6], 'target': [30, 40]}),
            )

            loader = DataLoader(
                train_path,
                test_path,
                strict_schema_validation=True,
                allow_schema_auto_align=False,
            )
            with self.assertRaises(InterpretabilitySchemaMismatchError) as ctx:
                loader.load()
            self.assertIn('Interpretability input schema mismatch detected', str(ctx.exception))
            self.assertIn('Missing in test', str(ctx.exception))

    def test_strict_mode_with_explicit_auto_align_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            train_path = os.path.join(td, 'train.csv')
            test_path = os.path.join(td, 'test.csv')
            _write_csv(
                train_path,
                pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'c': [9, 8], 'target': [10, 20]}),
            )
            _write_csv(
                test_path,
                pd.DataFrame({'a': [5, 6], 'c': [7, 8], 'target': [30, 40]}),
            )

            loader = DataLoader(
                train_path,
                test_path,
                strict_schema_validation=True,
                allow_schema_auto_align=True,
            )
            loader.load()

            # Auto-align keeps only common columns and preserves train order.
            self.assertEqual(list(loader.X_train.columns), ['a', 'c'])
            self.assertEqual(list(loader.X_test.columns), ['a', 'c'])

    def test_order_mismatch_only_blocked_in_strict_mode(self):
        with tempfile.TemporaryDirectory() as td:
            train_path = os.path.join(td, 'train.csv')
            test_path = os.path.join(td, 'test.csv')
            _write_csv(
                train_path,
                pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'target': [10, 20]}),
            )
            _write_csv(
                test_path,
                pd.DataFrame({'a': [5, 6], 'b': [7, 8], 'target': [30, 40]}),
            )

            # Force split output to have same set but swapped order in X_test.
            X_train = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
            X_test = pd.DataFrame({'b': [7, 8], 'a': [5, 6]})
            y_train = pd.Series([10, 20])
            y_test = pd.Series([30, 40])

            loader = DataLoader(
                train_path,
                test_path,
                strict_schema_validation=True,
                allow_schema_auto_align=False,
            )
            with patch(
                'shared.interpretability.interpretability_session.split_features_and_outcomes',
                return_value=(X_train, y_train, X_test, y_test, 'target'),
            ):
                with self.assertRaises(InterpretabilitySchemaMismatchError) as ctx:
                    loader.load()
            self.assertIn('Order mismatch only: Yes', str(ctx.exception))

    def test_zero_common_columns_with_override_still_fails(self):
        with tempfile.TemporaryDirectory() as td:
            train_path = os.path.join(td, 'train.csv')
            test_path = os.path.join(td, 'test.csv')
            _write_csv(
                train_path,
                pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'target': [10, 20]}),
            )
            _write_csv(
                test_path,
                pd.DataFrame({'x': [5, 6], 'y': [7, 8], 'target': [30, 40]}),
            )

            loader = DataLoader(
                train_path,
                test_path,
                strict_schema_validation=True,
                allow_schema_auto_align=True,
            )
            with self.assertRaises(InterpretabilitySchemaMismatchError) as ctx:
                loader.load()
            self.assertIn('no common features', str(ctx.exception).lower())

    def test_optional_external_csv_aligns_to_train(self):
        with tempfile.TemporaryDirectory() as td:
            train_path = os.path.join(td, 'train.csv')
            test_path = os.path.join(td, 'test.csv')
            external_path = os.path.join(td, 'external.csv')
            _write_csv(
                train_path,
                pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'target': [10, 20]}),
            )
            _write_csv(
                test_path,
                pd.DataFrame({'a': [5, 6], 'b': [7, 8], 'target': [30, 40]}),
            )
            _write_csv(
                external_path,
                pd.DataFrame({
                    'a': [9, 10],
                    'b': [11, 12],
                    'true_label': [50, 60],
                    'prediction': [51, 61],
                }),
            )
            loader = DataLoader(
                train_path,
                test_path,
                external_path=external_path,
                strict_schema_validation=True,
                allow_schema_auto_align=False,
            )
            loader.load()
            self.assertIsNotNone(loader.X_external)
            self.assertEqual(list(loader.X_external.columns), ['a', 'b'])
            self.assertEqual(len(loader.X_external), 2)
            self.assertEqual(list(loader.y_external), [50, 60])

    def test_loads_train_and_external_without_test(self):
        with tempfile.TemporaryDirectory() as td:
            train_path = os.path.join(td, 'train.csv')
            external_path = os.path.join(td, 'external.csv')
            _write_csv(
                train_path,
                pd.DataFrame({'a': [1, 2], 'b': [3, 4], 'target': [0, 1]}),
            )
            _write_csv(
                external_path,
                pd.DataFrame({'a': [5, 6], 'b': [7, 8], 'target': [1, 0]}),
            )
            loader = DataLoader(
                train_path,
                '',
                external_path=external_path,
                strict_schema_validation=True,
                allow_schema_auto_align=False,
            )
            loader.load()
            self.assertIsNone(loader.X_test)
            self.assertIsNone(loader.y_test)
            self.assertEqual(list(loader.X_train.columns), ['a', 'b'])
            self.assertIsNotNone(loader.X_external)
            self.assertEqual(list(loader.X_external.columns), ['a', 'b'])
            self.assertEqual(len(loader.X_external), 2)
            self.assertEqual(list(loader.y_external), [1, 0])

    def test_prepare_interpretability_data_allows_missing_test(self):
        from shared.interpretability.interpretability_pipeline import prepare_interpretability_data

        class _Dummy:
            pass

        X_train = pd.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
        pipe_tr, pipe_te, shap_tr, shap_te = prepare_interpretability_data(
            _Dummy(), X_train, None,
        )
        self.assertIsNone(pipe_te)
        self.assertIsNone(shap_te)
        self.assertEqual(list(pipe_tr.columns), ['a', 'b'])
        self.assertEqual(list(shap_tr.columns), ['a', 'b'])


if __name__ == '__main__':
    unittest.main()
