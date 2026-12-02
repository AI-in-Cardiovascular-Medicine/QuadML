# -*- coding: utf-8 -*-
"""'+'/'-' labels code '+' as the positive class (not alphabetically '-'=1), and a
survival +/- event column follows the column name like pos/neg."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.data.categorical_preprocessing import (  # noqa: E402
    prepare_dataframe_for_ml,
    resolve_binary_label_encoding_preview,
)
from survival_validation import (  # noqa: E402
    _coerce_binary_event_series,
    infer_event_positive_for_column,
)


def test_plus_is_positive_class():
    df = pd.DataFrame({'x': np.arange(4, dtype=float), 'y': ['+', '-', '+', '-']})
    out, _ = prepare_dataframe_for_ml(df, ['y'], drop_identifiers=False)
    assert out['y'].tolist() == [1, 0, 1, 0]
    assert resolve_binary_label_encoding_preview(df['y'])['one'] == '+'


def test_plus_minus_event_follows_column_name():
    assert _coerce_binary_event_series(pd.Series(['+', '-', '+']))[0].tolist() == [1.0, 0.0, 1.0]
    assert infer_event_positive_for_column('status', ['+', '-']) == 1
    assert infer_event_positive_for_column('censored', ['+', '-']) == 0


def test_plus_minus_with_positive_negative_words_stay_binary():
    df = pd.DataFrame({'x': np.arange(4, dtype=float), 'y': ['+', 'negative', 'positive', '-']})
    out, _ = prepare_dataframe_for_ml(df, ['y'], drop_identifiers=False)
    assert out['y'].tolist() == [1, 0, 1, 0]
