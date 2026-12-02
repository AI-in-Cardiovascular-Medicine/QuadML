# -*- coding: utf-8 -*-
"""Rows with a missing target do not add NaN to class_names."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import classification.search_classification as sc  # noqa: E402


def _search(tmp_path, monkeypatch, target):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({'x1': rng.normal(size=len(target)), 'x2': rng.normal(size=len(target)), 'class': target})
    df.to_csv(tmp_path / 'final_file.csv', index=False)
    cls = sc.SearchMethod
    monkeypatch.setattr(cls, 'search_algorithm', lambda self: None)
    return cls(
        str(tmp_path), [('Simple Imputation', 'mean', {})], [('Standard Scaler', {})],
        [('None', {})], {'Logistic Regression': {}}, target_column='class',
    )


def test_class_names_ignore_missing_target(tmp_path, monkeypatch):
    target = [0, 1] * 20
    target[3] = np.nan
    target[10] = np.nan
    search = _search(tmp_path, monkeypatch, target)
    assert search.class_names == [0, 1]
    assert not any(pd.isna(c) for c in search.class_names)
    assert search.y_train.notna().all()


def test_string_labels_with_missing_target_are_encoded(tmp_path, monkeypatch):
    target = ['no', 'yes', 'maybe'] * 14
    target[5] = np.nan
    search = _search(tmp_path, monkeypatch, target)
    assert search.class_names == [0, 1, 2]
