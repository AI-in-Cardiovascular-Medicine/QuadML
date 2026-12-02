# -*- coding: utf-8 -*-
"""File Selection preview of binary target 0/1 mapping."""
from __future__ import annotations

import os
import sys

import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.categorical_preprocessing import (  # noqa: E402
    format_binary_label_encoding_message,
    resolve_binary_label_encoding_preview,
)


def test_ckd_notckd_alphabetical_mapping_preview():
    # "ckd" < "not ckd" alphabetically, so ckd=0, not ckd=1
    series = pd.Series(['ckd', 'not ckd', 'ckd', 'not ckd'])
    preview = resolve_binary_label_encoding_preview(series)
    assert preview is not None
    assert preview['zero'] == 'ckd'
    assert preview['one'] == 'not ckd'
    message = format_binary_label_encoding_message(series, column_name='class')
    assert message is not None
    assert "'ckd' → 0" in message
    assert "'not ckd' → 1" in message
    assert 'positive class' in message


def test_ckd_trailing_tabs_still_preview():
    # UCI CKD CSV often stores 'ckd\\t' / 'notckd\\t'; strip before counting levels.
    series = pd.Series(['ckd', 'ckd\t', 'notckd', 'notckd\t', 'ckd', 'notckd'])
    assert series.nunique() == 4
    preview = resolve_binary_label_encoding_preview(series)
    assert preview is not None
    assert preview['zero'] == 'ckd'
    assert preview['one'] == 'notckd'
    message = format_binary_label_encoding_message(series, column_name='class')
    assert message is not None
    assert "'ckd' → 0" in message
    assert "'notckd' → 1" in message


def test_dictionary_yes_no_mapping_preview():
    series = pd.Series(['yes', 'no', 'yes', 'no'])
    preview = resolve_binary_label_encoding_preview(series)
    assert preview is not None
    assert preview['zero'] == 'no'
    assert preview['one'] == 'yes'


def test_numeric_01_hides_preview():
    series = pd.Series([0, 1, 0, 1])
    assert resolve_binary_label_encoding_preview(series) is None
    assert format_binary_label_encoding_message(series) is None


def test_multiclass_hides_preview():
    series = pd.Series(['a', 'b', 'c'])
    assert resolve_binary_label_encoding_preview(series) is None


def test_preview_matches_encoder_for_one_dictionary_word():
    # The encoder orients these by the dictionary word; the preview must say the same.
    import numpy as np
    from shared.data.categorical_preprocessing import prepare_dataframe_for_ml

    for labels, positive in (
        (['Death', 'Discharged'], 'death'),
        (['Malignant', 'Normal'], 'malignant'),
        (['Dead', 'Lost'], 'dead'),
    ):
        ser = pd.Series(labels * 3)
        preview = resolve_binary_label_encoding_preview(ser)
        assert preview['mapping'][positive] == 1
        df = pd.DataFrame({'x': np.arange(len(ser), dtype=float), 'y': ser})
        _, rep = prepare_dataframe_for_ml(df, ['y'], drop_identifiers=False)
        encoded = next(e['y'] for e in rep['protected_encoded'] if 'y' in e)
        assert encoded == preview['mapping']
