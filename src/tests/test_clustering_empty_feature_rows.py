# -*- coding: utf-8 -*-
"""Clustering / unsupervised hygiene must not drop rows that still have features.

When label_columns is None and detect_label_columns marks binary/low-card
columns as labels, empty-feature-row removal that ignores them would drop
rows whose remaining continuous columns are all NaN. Clustering with no
benchmark passes []; None must also keep those rows (explicit protect
only for empty-row logic).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_clean import DataCleaner, detect_label_columns  # noqa: E402


def _clustering_like_frame(n: int = 50):
    # Binary covariates look like "labels" to detect_label_columns when
    # unique_ratio < 0.1; continuous labs have holes on rows that still have
    # sex/site filled.
    return pd.DataFrame({
        'sex': (['M', 'F'] * (n // 2))[:n],
        'site': (['A', 'B'] * (n // 2))[:n],
        'lab1': [float(i) if i % 2 == 0 else np.nan for i in range(n)],
        'lab2': [np.nan if i % 2 == 0 else float(i) for i in range(n)],
    })


def test_detect_label_columns_would_mark_binary_covariates():
    df = _clustering_like_frame()
    detected = detect_label_columns(df)
    assert 'sex' in detected or 'site' in detected


def test_empty_protect_keeps_rows_with_covariates_when_labs_missing():
    df = _clustering_like_frame()
    cleaner = DataCleaner(df=df.copy())
    cleaned = cleaner.clean_data(
        label_columns=[],
        columns_to_auto_remove=[],
        record_id_column=None,
    )
    assert cleaned is not None
    assert len(cleaned) == len(df)
    assert cleaner.last_cleaning_config['empty_feature_rows_removed'] == 0


def test_none_protect_no_longer_drops_via_false_auto_labels():
    """Default None still auto-detects for ambiguous tokens, but not empty rows."""
    df = _clustering_like_frame()
    cleaner = DataCleaner(df=df.copy())
    cleaned = cleaner.clean_data(
        label_columns=None,
        columns_to_auto_remove=[],
        record_id_column=None,
    )
    assert cleaned is not None
    assert len(cleaned) == len(df)
    assert cleaner.last_cleaning_config['empty_feature_rows_removed'] == 0


def test_explicit_benchmark_still_excluded_from_empty_feature_check():
    df = _clustering_like_frame()
    n = len(df)
    df['class'] = (['a', 'b'] * (n // 2))[:n]
    # All real features missing; only class filled, so drop that row.
    df.loc[0, ['sex', 'site', 'lab1', 'lab2']] = np.nan
    cleaner = DataCleaner(df=df.copy())
    cleaned = cleaner.clean_data(
        label_columns=['class'],
        columns_to_auto_remove=[],
        record_id_column=None,
    )
    assert cleaned is not None
    assert 0 not in cleaned.index
    assert cleaner.last_cleaning_config['empty_feature_rows_removed'] >= 1
