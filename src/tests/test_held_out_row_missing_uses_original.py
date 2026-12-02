# -*- coding: utf-8 -*-
"""Held-out row-missing uses original missingness, not outlier-masked cells.

CV validation folds keep extreme-but-complete rows (sampler has no transform);
test/external must match that population. Train may still apply the row %
after masking inside fit_resample.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_clean import (  # noqa: E402
    drop_held_out_rows_by_original_missing,
    drop_held_out_rows_by_transformed_missing,
    make_outlier_cleaning_estimators,
    summarize_held_out_row_drops,
)


def _train_with_tight_iqr():
    """Train matrix where IQR on each column is narrow around 0..1."""
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        f'f{i}': rng.uniform(0.0, 1.0, size=40) for i in range(4)
    })


def test_extreme_complete_held_out_row_is_kept():
    train = _train_with_tight_iqr()
    # Row 0: all four cells are extreme outliers but fully observed.
    # Post-IQR masking would make them 100% "missing"; original-missing keeps it.
    test = pd.DataFrame(
        {f'f{i}': [1000.0 if r == 0 else 0.5 for r in range(3)] for i in range(4)},
        index=[10, 11, 12],
    )

    feat, samp = make_outlier_cleaning_estimators(
        method='Interquartile Range',
        row_missing_pct_enabled=True,
        row_missing_pct=50.0,
    )
    feat.fit(train)
    samp.fit(train)

    kept = drop_held_out_rows_by_original_missing(feat, samp, test)
    assert len(kept) == 3
    assert 10 in kept.index
    assert list(kept.columns) == list(test.columns)
    assert kept.loc[10, 'f0'] == 1000.0


def test_alias_matches_original_missing_behavior():
    train = _train_with_tight_iqr()
    test = pd.DataFrame(
        {f'f{i}': [1000.0 if r == 0 else 0.5 for r in range(3)] for i in range(4)},
        index=[10, 11, 12],
    )
    feat, samp = make_outlier_cleaning_estimators(
        method='Interquartile Range',
        row_missing_pct_enabled=True,
        row_missing_pct=50.0,
    )
    feat.fit(train)
    samp.fit(train)
    a = drop_held_out_rows_by_original_missing(feat, samp, test)
    b = drop_held_out_rows_by_transformed_missing(feat, samp, test)
    assert list(a.index) == list(b.index)


def test_originally_sparse_held_out_row_is_still_dropped():
    train = _train_with_tight_iqr()
    test = pd.DataFrame({
        'f0': [np.nan, 0.5, 0.5],
        'f1': [np.nan, 0.5, 0.5],
        'f2': [np.nan, 0.5, 0.5],
        'f3': [0.5, 0.5, 0.5],
    }, index=[10, 11, 12])
    feat, samp = make_outlier_cleaning_estimators(
        method='Interquartile Range',
        row_missing_pct_enabled=True,
        row_missing_pct=50.0,
    )
    feat.fit(train)
    samp.fit(train)
    kept = drop_held_out_rows_by_original_missing(feat, samp, test)
    assert len(kept) == 2
    assert 10 not in kept.index
    summary = summarize_held_out_row_drops(test, kept, sample_ids=pd.Series(
        ['A', 'B', 'C'], index=[10, 11, 12],
    ))
    assert summary['count'] == 1
    assert summary['ids'] == ['A']
