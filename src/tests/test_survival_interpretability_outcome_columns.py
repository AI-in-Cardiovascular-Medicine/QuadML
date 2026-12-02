# -*- coding: utf-8 -*-
"""Outcome-column resolution for survival interpretability CSVs."""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_resolve_uses_meta_json(tmp_path):
    from survival_interpretability import load_survival_interpretability_tables

    train = pd.DataFrame({
        'age': [60, 70],
        'time_to_censor': [100.0, 200.0],
        'mace': [1, 0],
    })
    test = pd.DataFrame({
        'age': [65],
        'time_to_censor': [150.0],
        'mace': [0],
    })
    train_path = tmp_path / 'combo selected features train.csv'
    test_path = tmp_path / 'combo selected features test.csv'
    meta_path = tmp_path / 'combo selected features meta.json'
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    meta_path.write_text(json.dumps({
        'duration_column': 'time_to_censor',
        'event_column': 'mace',
    }), encoding='utf-8')

    tables = load_survival_interpretability_tables(str(train_path), str(test_path))
    assert tables['duration_column'] == 'time_to_censor'
    assert tables['event_column'] == 'mace'
    assert list(tables['X_train'].columns) == ['age']


def test_resolve_uses_explicit_names(tmp_path):
    from survival_interpretability import load_survival_interpretability_tables

    train = pd.DataFrame({
        'feat': [1.0, 2.0],
        'DaysUntilEvent': [30.0, 40.0],
        'Died': [0, 1],
    })
    test = train.copy()
    train_path = tmp_path / 'x selected features train.csv'
    test_path = tmp_path / 'x selected features test.csv'
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    tables = load_survival_interpretability_tables(
        str(train_path),
        str(test_path),
        duration_column='DaysUntilEvent',
        event_column='Died',
    )
    assert tables['duration_column'] == 'DaysUntilEvent'
    assert tables['event_column'] == 'Died'


def test_resolve_autodetect_without_meta(tmp_path):
    from survival_interpretability import load_survival_interpretability_tables

    train = pd.DataFrame({
        'age': [50.0, 60.0, 55.0],
        'duration': [10.0, 20.0, 15.0],
        'event': [1, 0, 1],
    })
    test = train.copy()
    train_path = tmp_path / 'y selected features train.csv'
    test_path = tmp_path / 'y selected features test.csv'
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    tables = load_survival_interpretability_tables(str(train_path), str(test_path))
    assert tables['duration_column'] == 'duration'
    assert tables['event_column'] == 'event'


def test_load_tables_without_test_uses_external(tmp_path):
    from survival_interpretability import load_survival_interpretability_tables

    train = pd.DataFrame({
        'age': [50.0, 60.0, 55.0],
        'duration': [10.0, 20.0, 15.0],
        'event': [1, 0, 1],
    })
    external = pd.DataFrame({
        'age': [55.0, 58.0, 61.0],
        'duration': [12.0, 18.0, 22.0],
        'event': [1, 0, 1],
    })
    train_path = tmp_path / 'combo selected features train.csv'
    ext_path = tmp_path / 'combo selected features external.csv'
    train.to_csv(train_path, index=False)
    external.to_csv(ext_path, index=False)

    tables = load_survival_interpretability_tables(
        str(train_path),
        None,
        external_path=str(ext_path),
    )
    assert tables['X_test'] is None
    assert tables['duration_test'] is None
    assert list(tables['X_train'].columns) == ['age']
    assert list(tables['X_external'].columns) == ['age']
    assert float(tables['duration_external'].iloc[0]) == 12.0


def test_load_tables_without_test_or_external_raises(tmp_path):
    import pytest
    from survival_interpretability import load_survival_interpretability_tables

    train = pd.DataFrame({
        'age': [50.0, 60.0, 55.0],
        'duration': [10.0, 20.0, 15.0],
        'event': [1, 0, 1],
    })
    train_path = tmp_path / 'combo selected features train.csv'
    train.to_csv(train_path, index=False)

    with pytest.raises(ValueError, match='external selected-features'):
        load_survival_interpretability_tables(str(train_path), '')
