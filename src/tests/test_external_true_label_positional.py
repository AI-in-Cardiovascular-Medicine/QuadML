# -*- coding: utf-8 -*-
"""External selected-features export pairs true_label with rows by position, so
index gaps left by dropped external rows do not shift or blank it."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from regression.search_regression import build_selected_features_export  # noqa: E402


class _SelectAll:
    def get_selected_features(self, X):
        return list(X.columns)


def _estimator():
    return SimpleNamespace(named_steps={'feature_selection': _SelectAll(), 'scaling_method': None})


def _gapped_external():
    # Rows 0-4 dropped upstream (e.g. missing target); index starts at 5.
    index = pd.RangeIndex(5, 15)
    imputed = pd.DataFrame({'a': np.arange(10.0), 'b': np.arange(10.0) * 2}, index=index)
    y = pd.Series(np.arange(100.0, 110.0), index=index)
    ids = pd.Series([f's{i}' for i in index], index=index)
    return imputed, y, ids


def test_true_label_follows_rows_after_dropped_external_rows():
    imputed, y, ids = _gapped_external()
    out, _ = build_selected_features_export(
        _estimator(), imputed, sample_ids=ids, prediction=np.zeros(10), true_label=y,
    )
    assert not out['true_label'].isna().any()
    assert out['true_label'].tolist() == y.tolist()
    assert out['a'].tolist() == imputed['a'].tolist()
    assert out['sample_id'].tolist() == ids.tolist()


def test_true_label_length_mismatch_raises():
    imputed, y, ids = _gapped_external()
    with pytest.raises(ValueError, match='true_label length'):
        build_selected_features_export(
            _estimator(), imputed, sample_ids=ids, true_label=y.iloc[:-1],
        )
