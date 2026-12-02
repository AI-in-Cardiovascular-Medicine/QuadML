# -*- coding: utf-8 -*-
"""SSVM fit_intercept / rank_ratio search constraints."""
from __future__ import annotations

import os
import sys

from sklearn.model_selection import ParameterGrid

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_config import (  # noqa: E402
    SSVM_FIT_INTERCEPT_KEY,
    SSVM_RANK_RATIO_KEY,
    adaptive_survival_model_grid,
    constrain_ssvm_param_grid,
    sanitize_ssvm_best_params,
)
from survival_models import SurvivalModels, count_param_grid_combinations  # noqa: E402


def test_constrain_ssvm_param_grid_splits_invalid_product():
    grid = {
        SSVM_RANK_RATIO_KEY: [0.5, 1.0],
        SSVM_FIT_INTERCEPT_KEY: [False, True],
        'survival_model__alpha': [0.1, 1.0],
    }
    out = constrain_ssvm_param_grid(grid)
    assert isinstance(out, list)
    assert len(out) == 2
    combos = list(ParameterGrid(out))
    assert all(
        not (float(c[SSVM_RANK_RATIO_KEY]) >= 1.0 and bool(c[SSVM_FIT_INTERCEPT_KEY]))
        for c in combos
    )
    # Valid intercept=True only with rank_ratio 0.5 still present
    assert any(
        float(c[SSVM_RANK_RATIO_KEY]) == 0.5 and bool(c[SSVM_FIT_INTERCEPT_KEY])
        for c in combos
    )


def test_constrain_ssvm_param_grid_noop_when_already_valid():
    grid = {
        SSVM_RANK_RATIO_KEY: [0.5, 1.0],
        SSVM_FIT_INTERCEPT_KEY: [False],
        'survival_model__alpha': [1.0],
    }
    out = constrain_ssvm_param_grid(grid)
    assert isinstance(out, dict)
    assert out[SSVM_FIT_INTERCEPT_KEY] == [False]


def test_sanitize_ssvm_best_params_forces_intercept_false():
    raw = {
        SSVM_RANK_RATIO_KEY: 1.0,
        SSVM_FIT_INTERCEPT_KEY: True,
        'survival_model__alpha': 0.1,
    }
    out = sanitize_ssvm_best_params(raw)
    assert out[SSVM_FIT_INTERCEPT_KEY] is False
    assert out[SSVM_RANK_RATIO_KEY] == 1.0


def test_adaptive_ssvm_grid_has_no_invalid_combos():
    base = SurvivalModels._ssvm_param_grid()
    for n in (100, 800, 2000):
        grid = adaptive_survival_model_grid(
            'Survival Support Vector Machine (SSVM)',
            base,
            n_subjects=n,
        )
        combos = list(ParameterGrid(grid if isinstance(grid, list) else [grid]))
        assert combos
        assert all(
            not (float(c[SSVM_RANK_RATIO_KEY]) >= 1.0 and bool(c[SSVM_FIT_INTERCEPT_KEY]))
            for c in combos
        )
        # Constrained space is smaller than naive Cartesian product
        naive = count_param_grid_combinations({
            k: v for k, v in base.items()
            if k.startswith('survival_model__')
        })
        assert count_param_grid_combinations(grid) < naive
