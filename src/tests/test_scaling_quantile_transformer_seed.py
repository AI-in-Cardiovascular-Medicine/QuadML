# -*- coding: utf-8 -*-
"""Quantile Transformer is seeded, including its row subsampling above 10,000 rows.

QuantileTransformer estimates quantiles from a random subsample once
n_samples exceeds its ``subsample`` default (10,000), so without a fixed
random_state, two otherwise-identical fits on the same large dataset produce
slightly different transforms.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.scaling import ScalingTransformer  # noqa: E402
from shared.app.random_seed import SEED  # noqa: E402


def _toy_frame(n):
    rng = np.random.RandomState(0)
    return pd.DataFrame({'a': rng.normal(size=n), 'b': rng.exponential(size=n)})


def test_quantile_transformer_defaults_to_shared_seed():
    transformer = ScalingTransformer(method='Quantile Transformer')
    transformer.fit(_toy_frame(50))
    assert transformer.scaler.get_params()['random_state'] == SEED


def test_quantile_transformer_respects_explicit_random_state():
    transformer = ScalingTransformer(method='Quantile Transformer', random_state=7)
    transformer.fit(_toy_frame(50))
    assert transformer.scaler.get_params()['random_state'] == 7


def test_quantile_transformer_reproducible_above_subsample_threshold():
    X = _toy_frame(12000)  # above QuantileTransformer's default subsample=10000
    a = ScalingTransformer(method='Quantile Transformer')
    b = ScalingTransformer(method='Quantile Transformer')
    a.fit(X)
    b.fit(X)
    out_a = a.transform(X)
    out_b = b.transform(X)
    assert np.array_equal(out_a, out_b)
