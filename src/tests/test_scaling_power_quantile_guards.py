# -*- coding: utf-8 -*-
"""Yeo-Johnson does not collapse large-offset columns; quantile keeps binary columns 0/1."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.scaling import ScalingTransformer  # noqa: E402

RNG = np.random.RandomState(0)
X_PT = np.c_[
    RNG.randint(1990, 2021, 200).astype(float),  # year: raw YJ collapses to SD about 1e-15
    1e5 + RNG.normal(0, 50, 200),                  # extreme lambda, overflows on new data
    RNG.normal(50, 10, 200),
    RNG.exponential(5, 200),
]


def test_power_transformer_keeps_large_offset_columns():
    st = clone(ScalingTransformer(method='Power Transformer')).fit(X_PT)
    Z = st.transform(X_PT)
    np.testing.assert_allclose(Z.std(axis=0), 1.0, atol=1e-3)
    assert np.isfinite(st.transform(X_PT * 1.02)).all()
    assert np.corrcoef(Z[:, 0], X_PT[:, 0])[0, 1] > 0.9


def test_power_transformer_unchanged_for_typical_columns():
    st = ScalingTransformer(method='Power Transformer').fit(X_PT[:, 2:])
    expected = PowerTransformer(method='yeo-johnson').fit(X_PT[:, 2:]).transform(X_PT[:, 2:])
    np.testing.assert_allclose(st.transform(X_PT[:, 2:]), expected)


def test_quantile_normal_keeps_binary_and_constant_columns():
    X = np.c_[RNG.normal(size=300), RNG.randint(0, 2, 300), np.full(300, 3.0), RNG.normal(size=300)]
    for dist in ('normal', 'uniform'):
        st = clone(ScalingTransformer(method='Quantile Transformer', output_distribution=dist)).fit(X)
        Z = st.transform(X)
        np.testing.assert_array_equal(Z[:, 1], X[:, 1])
        assert (Z[:, 2] == 0).all()
        expected = QuantileTransformer(
            output_distribution=dist, n_quantiles=300, random_state=st.scaler.random_state,
        ).fit(X[:, [0, 3]]).transform(X[:, [0, 3]])
        np.testing.assert_allclose(Z[:, [0, 3]], expected)
