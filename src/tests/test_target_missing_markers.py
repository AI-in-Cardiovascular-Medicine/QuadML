# -*- coding: utf-8 -*-
"""A missing marker in a label/event column becomes missing (not a class) when the
other values are numeric or dictionary binary codes; real word classes are kept."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402


def _encode(target):
    df = pd.DataFrame({'x': np.arange(len(target), dtype=float), 'y': pd.Series(target, dtype=object)})
    out, _ = prepare_dataframe_for_ml(df, ['y'], drop_identifiers=False)
    return out['y']


def test_binary_label_with_question_mark():
    y = _encode(['1', '0', '?', '1', '0'])
    assert y.tolist()[:2] == [1, 0] and np.isnan(y.iloc[2])


def test_event_column_with_dash():
    y = _encode(['0', '1', '-', '1'])
    assert y.dropna().tolist() == [0, 1, 1] and y.isna().sum() == 1


def test_numeric_multiclass_with_unknown():
    y = _encode(['1', '2', '3', 'unknown', '2'])
    assert y.dropna().tolist() == [1, 2, 3, 2] and y.isna().sum() == 1


def test_yes_no_with_question_mark():
    y = _encode(['yes', 'no', '?', 'yes'])
    assert y.dropna().tolist() == [1, 0, 1] and y.isna().sum() == 1


def test_word_classes_keep_none_as_class():
    y = _encode(['A', 'B', 'none', 'A', 'B'])
    assert y.notna().all() and y.nunique() == 3


def test_none_class_beside_dictionary_words_is_kept():
    # Weak token 'none' is a real class here, not a missing marker.
    labels = ['none', 'present', 'absent'] * 4
    df = pd.DataFrame({'x': np.arange(len(labels), dtype=float), 'y': labels})
    out, _ = prepare_dataframe_for_ml(df, ['y'], drop_identifiers=False)
    assert out['y'].notna().all()
    assert out['y'].nunique() == 3


def test_weak_dash_beside_numeric_codes_is_still_missing():
    df = pd.DataFrame({'x': np.arange(5, dtype=float), 'y': ['1', '0', '-', '1', '0']})
    out, _ = prepare_dataframe_for_ml(df, ['y'], drop_identifiers=False)
    assert out['y'].isna().tolist() == [False, False, True, False, False]


def test_strong_markers_in_word_labels_are_missing():
    # ckd/notckd/? is binary with one missing target, not three classes.
    y = _encode(['ckd', 'notckd', '?', 'ckd', 'unknown', 'notckd', 'missing'])
    assert y.isna().tolist() == [False, False, True, False, True, False, True]
    assert y.dropna().nunique() == 2


def test_strong_marker_masked_in_external_file_and_preview():
    from shared.data.categorical_preprocessing import resolve_binary_label_encoding_preview

    train = pd.DataFrame({'x': np.arange(4, dtype=float), 'y': ['case', 'control', '?', 'case']})
    _, rep = prepare_dataframe_for_ml(train, ['y'], drop_identifiers=False)
    ext = pd.DataFrame({'x': np.arange(3, dtype=float), 'y': ['control', 'unknown', 'case']})
    out, _ = prepare_dataframe_for_ml(ext, ['y'], drop_identifiers=False,
                                      reuse_encoding_spec=rep['encoding_spec'])
    assert out['y'].isna().tolist() == [False, True, False]
    preview = resolve_binary_label_encoding_preview(pd.Series(['case', 'control', '?']))
    assert preview is not None and set(preview['mapping']) == {'case', 'control'}


def test_survival_event_word_with_unknown():
    out, _ = prepare_dataframe_for_ml(
        pd.DataFrame({'x': np.arange(4, dtype=float), 'e': ['dead', 'alive', 'unknown', 'dead']}),
        ['e'], drop_identifiers=False, event_columns=['e'],
    )
    assert out['e'].tolist()[:2] == [1, 0] and np.isnan(out['e'].iloc[2])


def test_survival_validation_accepts_event_words_with_unknown():
    sys.path.insert(0, str(_CODE_DIR / 'survival_analysis'))
    from survival_validation import _coerce_binary_event_series

    event, ok = _coerce_binary_event_series(pd.Series(['dead', 'alive', 'unknown', 'dead']))
    assert ok
    assert event.tolist()[:2] == [1.0, 0.0] and np.isnan(event.iloc[2])
