# -*- coding: utf-8 -*-
"""Adjusted R² uses the number of columns the regressor receives (after DR), not the
selected or exported feature count."""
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

from sklearn.linear_model import LinearRegression  # noqa: E402

import regression.search_regression as sr  # noqa: E402


def _fit(scaling, dr, dr_n=None):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=list('abcdef'))
    y = X['a'] * 2 + rng.normal(size=len(X))
    cls = next(c for c in vars(sr).values() if isinstance(c, type) and hasattr(c, 'get_pipeline'))
    pipe = cls.get_pipeline(
        'median', 'Simple Imputation', {}, scaling, {}, 'Select K Best', {}, LinearRegression(), 4,
        dimensionality_reduction=dr, dr_n_features=dr_n,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
    return pipe, X, y


@pytest.mark.parametrize('scaling, dr, dr_n, expected', [
    ('Standard Scaler', 'None', None, 4),
    ('Standard Scaler', 'Principal Component Analysis', 2, 2),
    ('Normalizer', 'None', None, 4),
])
def test_model_input_feature_count(scaling, dr, dr_n, expected):
    pipe, X, y = _fit(scaling, dr, dr_n)
    assert sr.model_input_feature_count(pipe, fallback=-1) == expected
    if scaling == 'Normalizer':
        # The Normalizer export holds every pre-scale column, but p stays 4.
        imputed = sr.impute_feature_frame(pipe, X)
        export_df, _ = sr.build_selected_features_export(pipe, imputed, y)
        assert set('abcdef') <= set(export_df.columns)


def test_adjusted_r2_with_dr_uses_component_count():
    pipe, X, y = _fit('Standard Scaler', 'Principal Component Analysis', 2)
    y_pred = pipe.predict(X)
    p = sr.model_input_feature_count(pipe, fallback=-1)
    metrics = sr.compute_regression_metrics(y, y_pred, n_features=p)
    r2 = metrics['R²'] if 'R²' in metrics else metrics['R2']
    n = len(y)
    adj = next(v for k, v in metrics.items() if 'adj' in k.lower())
    assert adj == pytest.approx(1 - (1 - r2) * (n - 1) / (n - 2 - 1))
