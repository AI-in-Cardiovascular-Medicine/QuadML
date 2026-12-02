# -*- coding: utf-8 -*-
"""PCA / ICA / LDA / kernel PCA output columns get neutral component names (PC1, IC1, LD1, KPC1)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.pipeline.feature_selector import FeatureSelector  # noqa: E402
from shared.interpretability.interpretability_pipeline import _feature_selection_dataframe  # noqa: E402


def _data(n=500, seed=0):
    rng = np.random.RandomState(seed)
    a = rng.normal(0, 10, n)
    b = rng.normal(0, 1, n)
    c = rng.normal(0, 0.1, n)
    X = pd.DataFrame({'a': a, 'b': b, 'c': c})
    return X, (a + 5 * b > 0).astype(int)


def _fit(method, k):
    X, y = _data()
    fs = FeatureSelector(method, k)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fs.fit(X, y)
    return fs, X


@pytest.mark.parametrize('method, k, tag', [
    ('Principal Component Analysis', 2, 'PC'),
    ('Independent Component Analysis', 2, 'IC'),
    ('Linear Discriminant Analysis', 1, 'LD'),
    ('Kernel Principal Component Analysis', 2, 'KPC'),
])
def test_component_columns_have_neutral_names(method, k, tag):
    fs, X = _fit(method, k)
    expected = [f'{tag}{j + 1}' for j in range(k)]
    assert fs.get_output_feature_names(X) == expected
    assert fs.get_output_feature_names(X.iloc[:0]) == expected
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = _feature_selection_dataframe(fs, X)
    assert list(out.columns) == expected


def test_export_ranking_most_important_first():
    fs, X = _fit('Principal Component Analysis', 2)
    assert fs.get_selected_features(X)[0] == 'a'


def test_non_component_methods_unchanged():
    X, y = _data()
    fs = FeatureSelector('Select K Best', 2)
    fs.fit(X, y)
    assert fs.get_output_feature_names(X) == fs.get_selected_features(X)
