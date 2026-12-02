# -*- coding: utf-8 -*-
"""Feature-level outlier rules leave low-cardinality integer codes alone, so a rare
severe level (e.g. NYHA class 4) is not masked and imputed."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.data_clean import FeatureOutlierTransformer, _feature_level_outlier_columns  # noqa: E402


def _frame(n=200, seed=0):
    rng = np.random.RandomState(seed)
    nyha = rng.choice([1, 2, 3], size=n, p=[0.5, 0.35, 0.15]).astype(float)
    nyha[:6] = 4  # rare severe class (3%)
    X = pd.DataFrame({
        'nyha': nyha,
        'age': rng.normal(60, 10, n),
        'count': rng.poisson(8, n).astype(float) + np.arange(n) % 15,  # integer, many levels
    })
    X.loc[0, 'age'] = 400.0  # real outlier in a continuous column
    return X


@pytest.mark.parametrize('method', ['Interquartile Range', 'Z-Score'])
def test_rare_ordinal_level_kept(method):
    X = _frame()
    out = FeatureOutlierTransformer(method=method).fit(X).transform(X)
    assert (out['nyha'] == 4).sum() == 6
    assert np.isnan(out.loc[0, 'age'])


def test_column_selection():
    X = _frame()
    continuous, skipped = _feature_level_outlier_columns(X, list(X.columns), method_key='Interquartile Range')
    assert 'nyha' in skipped
    assert continuous == ['age', 'count']


def test_non_integer_low_cardinality_still_checked():
    X = pd.DataFrame({'dose': np.tile([0.5, 1.5, 2.5, 3.5, 10.25], 40)})
    continuous, _ = _feature_level_outlier_columns(X, ['dose'], method_key='Interquartile Range')
    assert continuous == ['dose']
