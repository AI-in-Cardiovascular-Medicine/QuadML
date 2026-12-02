# -*- coding: utf-8 -*-
"""Selected-features export should impute each matrix only once."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_model_export import (  # noqa: E402
    build_selected_features_table,
    get_selected_feature_names,
)


class _CountingImputer:
    def __init__(self):
        self.n_transform = 0

    def transform(self, X):
        self.n_transform += 1
        return X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


class _FakeFS:
    def get_selected_features(self, X):
        return list(X.columns)[:2]


def _fake_pipeline(imputer):
    return SimpleNamespace(
        named_steps={
            'imputation_method': imputer,
            'feature_selection': _FakeFS(),
        },
    )


def test_build_selected_features_table_imputes_once():
    imputer = _CountingImputer()
    pipe = _fake_pipeline(imputer)
    X = pd.DataFrame({'a': [1.0, np.nan], 'b': [2.0, 3.0], 'c': [4.0, 5.0]})
    duration = np.array([10.0, 20.0])
    event = np.array([1, 0])

    table = build_selected_features_table(
        pipe, X, duration, event,
        duration_column='time',
        event_column='status',
    )

    assert imputer.n_transform == 1
    assert list(table.columns) == ['a', 'b', 'time', 'status']
    assert list(table['time']) == [10.0, 20.0]


def test_get_selected_feature_names_reuses_imputed_df():
    imputer = _CountingImputer()
    pipe = _fake_pipeline(imputer)
    X = pd.DataFrame({'a': [1.0], 'b': [2.0], 'c': [3.0]})
    imputed = imputer.transform(X)
    assert imputer.n_transform == 1

    names = get_selected_feature_names(pipe, X, imputed_df=imputed)
    assert names == ['a', 'b']
    assert imputer.n_transform == 1
