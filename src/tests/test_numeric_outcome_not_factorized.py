# -*- coding: utf-8 -*-
"""Text durations / regression targets raise instead of becoming factorized codes."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402


def _frame(target):
    n = len(target)
    return pd.DataFrame({'x': np.arange(n, dtype=float), 'y': target})


def test_text_target_with_units_raises_naming_column():
    df = _frame(['12 mo', '36', '7 mo', '48', '24 mo', '5'])
    with pytest.raises(ValueError, match='"y".*12 mo'):
        prepare_dataframe_for_ml(df, protected_columns=['y'], numeric_columns=['y'])


def test_text_numbers_and_missing_markers_are_parsed():
    df = _frame(['12', '36.5', '?', '', 'unknown', '5'])
    out, _ = prepare_dataframe_for_ml(df, protected_columns=['y'], numeric_columns=['y'])
    assert out['y'].tolist()[:2] == [12.0, 36.5]
    assert out['y'].isna().sum() == 3 and out['y'].iloc[5] == 5.0


def test_numeric_target_unchanged_and_labels_still_factorized():
    df = _frame([1.5, 2.0, 3.25, 4.0])
    out, _ = prepare_dataframe_for_ml(df, protected_columns=['y'], numeric_columns=['y'])
    np.testing.assert_allclose(out['y'], [1.5, 2.0, 3.25, 4.0])
    # Classification labels (not in numeric_columns) keep the label encoding.
    labels, _ = prepare_dataframe_for_ml(_frame(['a', 'b', 'c', 'a']), protected_columns=['y'])
    assert sorted(labels['y'].unique()) == [0, 1, 2]


def test_external_file_also_checked():
    _, report = prepare_dataframe_for_ml(_frame(['1', '2', '3', '4']), protected_columns=['y'], numeric_columns=['y'])
    with pytest.raises(ValueError, match='"y"'):
        prepare_dataframe_for_ml(
            _frame(['1', '2 yrs', '3', '4']), protected_columns=['y'], numeric_columns=['y'],
            reuse_encoding_spec=report['encoding_spec'],
        )


def test_survival_validation_rejects_unparseable_duration():
    from survival_validation import validate_survival_dataframe

    n = 20
    df = pd.DataFrame({
        'time': [str(10 + i) for i in range(n - 1)] + ['36 mo'],
        'event': [i % 2 for i in range(n)],
    })
    ok, msg = validate_survival_dataframe(df, 'time', 'event')
    assert not ok and '36 mo' in msg
    df.loc[n - 1, 'time'] = '?'
    ok, _ = validate_survival_dataframe(df, 'time', 'event')
    assert ok
