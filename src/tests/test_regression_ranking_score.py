# -*- coding: utf-8 -*-
"""Regression's Test/External holdout fallback for pipeline comparison."""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from regression.regression_results_format import regression_holdout_metrics  # noqa: E402


def test_same_r2_ignores_raw_rmse_units():
    small_units = {'R² Test': 0.8, 'RMSE Test': 50}
    large_units = {'R² Test': 0.8, 'RMSE Test': 50000}
    small = regression_holdout_metrics(small_units)
    large = regression_holdout_metrics(large_units)
    assert small[0] == 'Test'
    assert large[0] == 'Test'


def test_missing_test_metrics_use_external_r2():
    row = {'R² External': 0.8, 'RMSE External': 3.0}
    holdout = regression_holdout_metrics(row)
    assert holdout is not None
    split, r2, rmse = holdout
    assert split == 'External'
    assert r2 == 0.8
    assert rmse == 3.0


def test_missing_test_and_external_is_not_scored_as_zero():
    assert regression_holdout_metrics({}) is None
    assert regression_holdout_metrics({'R² Train': 0.9, 'RMSE Train': 1.0}) is None


def test_test_metrics_take_priority_over_external():
    row = {
        'R² Test': 0.4,
        'RMSE Test': 10,
        'R² External': 0.9,
        'RMSE External': 1,
    }
    split, r2, _rmse = regression_holdout_metrics(row)
    assert split == 'Test'
    assert r2 == 0.4
