# -*- coding: utf-8 -*-
"""A label of distinct dictionary words (relapse / progression / remission) stays
multiclass instead of being pooled into 0/1; spellings of one answer (yes / y) and a
survival event's pooled event words still encode as 0/1."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import (  # noqa: E402
    dictionary_codes_are_synonyms,
    prepare_dataframe_for_ml,
    resolve_binary_label_encoding_preview,
)


def _frame(labels):
    return pd.DataFrame({'x': np.arange(len(labels), dtype=float), 'y': pd.Series(labels, dtype=object)})


def test_three_dictionary_words_stay_multiclass():
    labels = ['relapse', 'progression', 'remission'] * 4
    out, rep = prepare_dataframe_for_ml(_frame(labels), ['y'], drop_identifiers=False)
    assert out['y'].nunique() == 3
    assert 'y' in rep['encoding_spec']['protected_multiclass_factorize']
    assert 'y' not in rep['encoding_spec']['protected_binary_dictionary']
    assert resolve_binary_label_encoding_preview(pd.Series(labels)) is None


def test_external_file_replays_the_multiclass_map():
    _, rep = prepare_dataframe_for_ml(
        _frame(['relapse', 'progression', 'remission'] * 4), ['y'], drop_identifiers=False,
    )
    out, _ = prepare_dataframe_for_ml(
        _frame(['remission', 'relapse', 'progression']), ['y'], drop_identifiers=False,
        reuse_encoding_spec=rep['encoding_spec'],
    )
    assert out['y'].nunique() == 3


def test_synonyms_still_encode_as_binary():
    out, rep = prepare_dataframe_for_ml(_frame(['yes', 'y', 'no', 'no']), ['y'], drop_identifiers=False)
    assert out['y'].tolist() == [1, 1, 0, 0]
    assert 'y' in rep['encoding_spec']['protected_binary_dictionary']
    preview = resolve_binary_label_encoding_preview(pd.Series(['yes', 'no']))
    assert preview is not None and preview['one'] == 'yes'


def test_survival_event_may_pool_event_words():
    out, _ = prepare_dataframe_for_ml(
        _frame(['dead', 'relapse', 'alive', 'alive']), ['y'], drop_identifiers=False,
        event_columns=['y'],
    )
    assert out['y'].tolist() == [1, 1, 0, 0]


def test_synonym_check():
    assert dictionary_codes_are_synonyms({'yes': 1, 'y': 1, 'no': 0})
    assert not dictionary_codes_are_synonyms({'relapse': 1, 'progression': 1, 'remission': 0})
    assert not dictionary_codes_are_synonyms({'remission': 0, 'stable': 0, 'relapse': 1})
