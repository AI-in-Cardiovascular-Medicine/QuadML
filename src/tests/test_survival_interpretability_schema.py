# -*- coding: utf-8 -*-
"""Survival interpretability rejects Test/External tables that lack training features
(no silent drop or NaN-padding) unless auto-align is enabled."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.interpretability.interpretability_session import InterpretabilitySchemaMismatchError  # noqa: E402
from survival_interpretability import load_survival_interpretability_tables  # noqa: E402


def _csv(tmp_path, name, cols, n=20):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(size=n) for c in cols})
    df['time'] = rng.exponential(100, n)
    df['event'] = rng.integers(0, 2, n)
    path = tmp_path / name
    df.to_csv(path, index=False)
    return str(path)


def test_matching_tables_load(tmp_path):
    t = load_survival_interpretability_tables(
        _csv(tmp_path, 'tr.csv', ['a', 'b']), _csv(tmp_path, 'te.csv', ['a', 'b']),
        duration_column='time', event_column='event',
    )
    assert list(t['X_train'].columns) == ['a', 'b'] == list(t['X_test'].columns)


def test_test_missing_feature_raises(tmp_path):
    with pytest.raises(InterpretabilitySchemaMismatchError, match='Missing in test'):
        load_survival_interpretability_tables(
            _csv(tmp_path, 'tr.csv', ['a', 'b']), _csv(tmp_path, 'te.csv', ['a']),
            duration_column='time', event_column='event',
        )


def test_external_missing_feature_raises(tmp_path):
    with pytest.raises(InterpretabilitySchemaMismatchError, match='Missing in external'):
        load_survival_interpretability_tables(
            _csv(tmp_path, 'tr.csv', ['a', 'b']), _csv(tmp_path, 'te.csv', ['a', 'b']),
            duration_column='time', event_column='event',
            external_path=_csv(tmp_path, 'ex.csv', ['a']),
        )


def test_auto_align_keeps_previous_behaviour(tmp_path):
    t = load_survival_interpretability_tables(
        _csv(tmp_path, 'tr.csv', ['a', 'b']), _csv(tmp_path, 'te.csv', ['a']),
        duration_column='time', event_column='event',
        external_path=_csv(tmp_path, 'ex.csv', ['b']), allow_schema_auto_align=True,
    )
    assert list(t['X_train'].columns) == ['a']
    assert t['X_external']['a'].isna().all()
