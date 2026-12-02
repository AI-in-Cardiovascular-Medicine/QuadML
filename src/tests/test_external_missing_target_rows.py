# -*- coding: utf-8 -*-
"""External rows with a missing or non-finite target are dropped (with X and sample
IDs kept aligned), so they do not make every External metric fail."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.missing_values import drop_external_rows_without_target  # noqa: E402


def test_helper_drops_nan_and_inf_and_keeps_alignment():
    X = pd.DataFrame({'a': range(5)}, index=[10, 11, 12, 13, 14])
    y = pd.Series([1.0, np.nan, 0.0, np.inf, 1.0], index=X.index)
    ids = pd.Series(['p0', 'p1', 'p2', 'p3', 'p4'], index=X.index)
    X2, y2, ids2, n = drop_external_rows_without_target(X, y, ids)
    assert n == 2
    assert list(X2.index) == list(y2.index) == list(ids2.index) == [10, 12, 14]
    assert ids2.tolist() == ['p0', 'p2', 'p4']


def test_helper_text_labels_only_drop_missing():
    y = pd.Series(['yes', None, 'no'])
    _, y2, _, n = drop_external_rows_without_target(pd.DataFrame({'a': [1, 2, 3]}), y)
    assert n == 1 and y2.tolist() == ['yes', 'no']


def test_classification_search_drops_external_rows_without_target(tmp_path, monkeypatch):
    import classification.search_classification as sc

    rng = np.random.RandomState(0)
    train = pd.DataFrame({'x1': rng.normal(size=40), 'x2': rng.normal(size=40), 'class': [0, 1] * 20})
    train.to_csv(tmp_path / 'final_file.csv', index=False)
    ext = pd.DataFrame({'x1': rng.normal(size=10), 'x2': rng.normal(size=10), 'class': [0, 1] * 5})
    ext.loc[[2, 7], 'class'] = np.nan
    ext_dir = tmp_path / 'ext'
    ext_dir.mkdir()
    ext.to_csv(ext_dir / 'final_file.csv', index=False)
    monkeypatch.setattr(sc.SearchMethod, 'search_algorithm', lambda self: None)
    search = sc.SearchMethod(
        str(tmp_path), [('Simple Imputation', 'mean', {})], [('Standard Scaler', {})],
        [('None', {})], {'Logistic Regression': {}}, target_column='class',
        external_path=str(ext_dir / 'final_file.csv'),
    )
    assert len(search.y_external) == len(search.X_external) == 8
    assert search.y_external.notna().all()
