# -*- coding: utf-8 -*-
"""Missing text labels stay NaN (dropped later), never an extra class."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402
from shared.data.missing_values import split_features_and_target  # noqa: E402


def _binary_frame():
    return pd.DataFrame({
        'x': range(8),
        'class': ['ckd', 'notckd', 'ckd', np.nan, 'notckd', 'ckd', None, 'notckd'],
    })


def test_binary_text_label_with_missing_stays_binary():
    out, report = prepare_dataframe_for_ml(_binary_frame(), ['class'], drop_identifiers=False)
    assert report['protected_encoded'] == [{'class': {'ckd': 0, 'notckd': 1}}]
    assert out['class'].isna().sum() == 2
    _X, y, split_report = split_features_and_target(out, 'class', 'classification')
    assert sorted(y.unique()) == [0, 1]
    assert split_report['rows_dropped_invalid_target'] == 2


def test_multiclass_text_label_with_missing_has_no_nan_class():
    df = pd.DataFrame({'x': range(6), 'grade': ['low', 'mid', 'high', np.nan, 'mid', 'low']})
    out, report = prepare_dataframe_for_ml(df, ['grade'], drop_identifiers=False)
    assert report['protected_encoded'] == [{'grade': {'low': 0, 'mid': 1, 'high': 2}}]
    assert np.isnan(out['grade'].iloc[3])


def test_complete_label_stays_integer():
    df = pd.DataFrame({'x': range(4), 'class': ['ckd', 'notckd', 'ckd', 'notckd']})
    out, _ = prepare_dataframe_for_ml(df, ['class'], drop_identifiers=False)
    assert out['class'].tolist() == [0, 1, 0, 1]
    assert pd.api.types.is_integer_dtype(out['class'])


def test_reused_binary_map_keeps_missing_as_nan():
    _out, report = prepare_dataframe_for_ml(_binary_frame(), ['class'], drop_identifiers=False)
    ext = pd.DataFrame({'x': range(3), 'class': ['notckd', np.nan, 'ckd']})
    out, ext_report = prepare_dataframe_for_ml(
        ext, ['class'], drop_identifiers=False,
        reuse_encoding_spec=report['encoding_spec'],
    )
    assert out['class'].iloc[0] == 1 and out['class'].iloc[2] == 0
    assert np.isnan(out['class'].iloc[1])
    assert 'class' not in ext_report['unseen_categories']
