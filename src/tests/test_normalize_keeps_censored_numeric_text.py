# -*- coding: utf-8 -*-
"""Read-time missing normalize must not coerce '<5' / '>200' / '3a' to NaN."""
from __future__ import annotations

import os
import sys

import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.missing_values import (  # noqa: E402
    coerce_mostly_numeric_object_columns,
    normalize_missing_values,
)


def test_censored_and_graded_strings_survive_normalize():
    df = pd.DataFrame({
        'lab': ['10', '20', '30', '<5', '>200', '15'],
        'grade': ['1', '2', '3', '3a', '1', '2'],
        'sex': ['M', 'F', 'M', 'F', 'M', 'F'],
    })
    out = normalize_missing_values(df, apply_ambiguous=False)
    assert str(out.loc[3, 'lab']) == '<5'
    assert str(out.loc[4, 'lab']) == '>200'
    assert str(out.loc[3, 'grade']) == '3a'
    assert out['lab'].dtype == object
    assert out['grade'].dtype == object
    # Below the 90% bar: still not coerced by the deferred helper either.
    deferred = coerce_mostly_numeric_object_columns(out)
    assert str(deferred.loc[3, 'lab']) == '<5'
    assert str(deferred.loc[3, 'grade']) == '3a'


def test_deferred_coerce_at_90_percent_logs_loss():
    # 9/10 parseable, so promote; the one censored cell becomes NaN (logged).
    df = pd.DataFrame({
        'lab': ['1', '2', '3', '4', '5', '6', '7', '8', '9', '<5'],
    })
    out = coerce_mostly_numeric_object_columns(
        normalize_missing_values(df, apply_ambiguous=False),
    )
    assert pd.api.types.is_numeric_dtype(out['lab'])
    assert pd.isna(out.loc[9, 'lab'])


def test_missing_tokens_still_become_nan():
    df = pd.DataFrame({
        'lab': ['10', 'NA', '<5', '20'],
        'feat': ['a', '?', 'b', 'c'],
    })
    out = normalize_missing_values(
        df, exclude_columns=[], apply_ambiguous=True,
    )
    assert pd.isna(out.loc[1, 'lab'])
    assert pd.isna(out.loc[1, 'feat'])
    assert str(out.loc[2, 'lab']) == '<5'


def test_protected_target_not_coerced_when_mostly_numeric_text():
    df = pd.DataFrame({
        'x': [1, 2, 3, 4],
        'label': ['0', '1', '0', '3a'],
    })
    out = normalize_missing_values(
        df, exclude_columns=['label'], apply_ambiguous=True,
    )
    assert str(out.loc[3, 'label']) == '3a'
