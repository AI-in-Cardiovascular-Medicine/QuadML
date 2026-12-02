# -*- coding: utf-8 -*-
"""
Power Transformer must always use Yeo-Johnson.

Box-Cox needs strictly positive input. If chosen from a positive training fold,
it would raise at transform() on a held-out, test or external value <= 0.
Yeo-Johnson (sklearn's default) accepts zero and negatives.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.scaling import ScalingTransformer, SCALING_OPTIMIZATION_GRIDS  # noqa: E402


def test_power_transformer_always_uses_yeo_johnson():
    transformer = ScalingTransformer(method='Power Transformer')
    transformer.fit(pd.DataFrame({'a': [1.0, 2.0, 3.0, 4.0]}))
    assert transformer.scaler.method == 'yeo-johnson'


def test_power_transformer_ignores_explicit_box_cox_request():
    """power_method is accepted (old saved configs may still carry it) but
    never changes the fitted method: no check, no fallback, just Yeo-Johnson."""
    transformer = ScalingTransformer(method='Power Transformer', power_method='box-cox')
    transformer.fit(pd.DataFrame({'a': [1.0, 2.0, 3.0, 4.0]}))
    assert transformer.scaler.method == 'yeo-johnson'


def test_power_transformer_has_no_tunable_search_grid():
    """Nothing left to search: method is fixed, so Power Transformer must not
    appear in SCALING_OPTIMIZATION_GRIDS (same as Standard/Min-Max/Robust/
    Max Absolute, which also have no backend-tuned hyperparameters)."""
    assert 'Power Transformer' not in SCALING_OPTIMIZATION_GRIDS
