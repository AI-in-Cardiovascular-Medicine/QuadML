# -*- coding: utf-8 -*-
"""The external file skips the import screen and drops exactly the columns the
training screen removed."""
import json
import os

import numpy as np
import pandas as pd

from shared.data.data_reading import REMOVED_COLUMNS_FILENAME, load_removed_columns, run_data_reading


def _write(df, path):
    df.to_csv(path, index=False)
    return str(path)


def test_external_drops_training_removals_only(tmp_path):
    n = 30
    rng = np.random.RandomState(0)
    age = rng.normal(60, 10, n)
    train = pd.DataFrame({
        'Unnamed: 0': range(n),
        'age': age,
        'age_copy': age,
        'site': rng.choice(['A', 'B'], n),
        'empty': np.nan,
        'const': 1.0,
        'target': rng.randint(0, 2, n),
    })
    external = pd.DataFrame({
        'Unnamed: 0': range(10),
        'age': rng.normal(60, 10, 10),
        'age_copy': rng.normal(0, 1, 10),   # differs from age here, still dropped
        'site': 'C',                        # constant in external only: kept
        'empty': np.nan,
        'const': rng.normal(size=10),       # varies in external, dropped as in train
        'target': rng.randint(0, 2, 10),
    })
    train_out = run_data_reading(_write(train, tmp_path / 'train.csv'), output_folder=str(tmp_path / 'out'))
    removed = load_removed_columns(train_out)
    assert set(removed) == {'Unnamed: 0', 'age_copy', 'empty', 'const'}
    assert json.loads((tmp_path / 'out' / REMOVED_COLUMNS_FILENAME).read_text()) == removed

    ext_dir = tmp_path / 'out' / 'external_folder'
    ext_out = run_data_reading(
        _write(external, tmp_path / 'external.csv'),
        output_path=str(ext_dir / 'first_checked_external.csv'),
        drop_columns=removed,
    )
    assert list(pd.read_csv(ext_out).columns) == list(pd.read_csv(train_out).columns)
    assert not (ext_dir / REMOVED_COLUMNS_FILENAME).exists()


def test_missing_removals_file_returns_none(tmp_path):
    assert load_removed_columns(str(tmp_path / 'first_checked.csv')) is None


def test_target_never_dropped_by_screen(tmp_path):
    rng = np.random.RandomState(1)
    y = rng.randint(0, 2, 30)
    train = pd.DataFrame({
        'leak_copy': y,           # identical to the target, earlier column
        'age': rng.normal(60, 10, 30),
        'target': y,
        'event': 1,               # constant outcome column
    })
    path = _write(train, tmp_path / 'train.csv')
    out = run_data_reading(path, output_folder=str(tmp_path / 'out'), protected_columns=['target', 'event'])
    cols = list(pd.read_csv(out).columns)
    assert 'target' in cols and 'event' in cols
    assert 'leak_copy' not in cols
    assert 'leak_copy' in load_removed_columns(out)


def test_without_protection_later_duplicate_dropped(tmp_path):
    y = np.random.RandomState(2).randint(0, 2, 30)
    path = _write(pd.DataFrame({'a': y, 'b': np.arange(30), 'c': y}), tmp_path / 't.csv')
    out = run_data_reading(path, output_folder=str(tmp_path / 'o'))
    assert list(pd.read_csv(out).columns) == ['a', 'b']
