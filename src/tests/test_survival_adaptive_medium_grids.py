# -*- coding: utf-8 -*-
"""Medium adaptive grids match survival_config baseline constants."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_config import (  # noqa: E402
    COX_AFT_L1_RATIO,
    COX_AFT_PENALIZER,
    DEEPSURV_BATCH_SIZES,
    DEEPSURV_EPOCHS,
    DEEPSURV_HIDDEN_DIMS,
    DEEPSURV_LEARNING_RATES,
    DEEPSURV_MODEL_NAME,
    EXTRA_SURVIVAL_TREES_MAX_DEPTH,
    EXTRA_SURVIVAL_TREES_MAX_FEATURES,
    EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF,
    EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT,
    EXTRA_SURVIVAL_TREES_N_ESTIMATORS,
    RSF_MAX_DEPTH,
    RSF_MAX_FEATURES,
    RSF_MIN_SAMPLES_LEAF,
    RSF_MIN_SAMPLES_SPLIT,
    RSF_N_ESTIMATORS,
    SGBM_LEARNING_RATES,
    SGBM_MAX_DEPTH,
    SGBM_MAX_FEATURES,
    SGBM_MIN_SAMPLES_LEAF,
    SGBM_MIN_SAMPLES_SPLIT,
    SGBM_MODEL_NAME,
    SGBM_N_ESTIMATORS,
    SGBM_SUBSAMPLE,
    SSVM_ALPHA,
    SSVM_FIT_INTERCEPT,
    SSVM_MAX_ITER,
    SSVM_MODEL_NAME,
    SSVM_RANK_RATIO,
    adaptive_survival_model_grid,
    constrain_ssvm_param_grid,
)
from survival_models import SurvivalModels  # noqa: E402


def _medium_n() -> int:
    return 800  # medium bucket (301-1500)


def test_cox_medium_matches_config_constants():
    base = {
        'survival_model__penalizer': list(COX_AFT_PENALIZER),
        'survival_model__l1_ratio': list(COX_AFT_L1_RATIO),
    }
    grid = adaptive_survival_model_grid('Cox Proportional Hazards', base, n_subjects=_medium_n())
    assert grid['survival_model__penalizer'] == list(COX_AFT_PENALIZER)
    assert grid['survival_model__l1_ratio'] == list(COX_AFT_L1_RATIO)


def test_cox_base_grid_no_logspace():
    models = SurvivalModels()
    base = models.param_grids['Cox Proportional Hazards']
    assert list(base['survival_model__penalizer']) == list(COX_AFT_PENALIZER)
    assert len(base['survival_model__penalizer']) == 6  # not 12-point logspace


def test_rsf_medium_matches_config_constants():
    base = SurvivalModels._rsf_param_grid()
    grid = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)', base, n_subjects=_medium_n(),
    )
    assert grid['survival_model__n_estimators'] == list(RSF_N_ESTIMATORS)
    assert grid['survival_model__max_depth'] == list(RSF_MAX_DEPTH)
    assert 50 not in grid['survival_model__n_estimators']
    assert 500 not in grid['survival_model__n_estimators']


def test_rsf_large_differs_from_medium_constants():
    base = SurvivalModels._rsf_param_grid()
    grid = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)', base, n_subjects=2000,
    )
    # Large cohorts keep the tree counts; they differ in max_features / max_depth.
    assert grid['survival_model__n_estimators'] == list(RSF_N_ESTIMATORS)
    assert None not in grid['survival_model__max_features']
    assert None not in grid['survival_model__max_depth']


def test_rsf_thorough_large_restores_expensive_corners():
    from shared.gui.hyperparameter_tuning_gui import SEARCH_BUDGET_THOROUGH
    base = SurvivalModels._rsf_param_grid()
    grid = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)',
        base,
        n_subjects=2000,
        search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    assert 500 in grid['survival_model__n_estimators']
    assert None in grid['survival_model__max_features']
    assert None not in grid['survival_model__max_depth']
    assert 10 in grid['survival_model__max_depth']
    assert max(grid['survival_model__max_depth']) <= 10


def test_rsf_balanced_medium_omits_unlimited_corners():
    base = SurvivalModels._rsf_param_grid()
    grid = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)', base, n_subjects=_medium_n(),
    )
    assert None not in grid['survival_model__max_features']
    assert None not in grid['survival_model__max_depth']
    assert grid['survival_model__n_estimators'] == list(RSF_N_ESTIMATORS)


def test_est_sgbm_deepsurv_medium_match_constants():
    cases = [
        (
            'Extra Survival Trees',
            SurvivalModels._extra_survival_trees_param_grid(),
            {
                'survival_model__n_estimators': list(EXTRA_SURVIVAL_TREES_N_ESTIMATORS),
                'survival_model__max_depth': list(EXTRA_SURVIVAL_TREES_MAX_DEPTH),
                'survival_model__min_samples_split': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF),
                'survival_model__max_features': list(EXTRA_SURVIVAL_TREES_MAX_FEATURES),
            },
        ),
        (
            SGBM_MODEL_NAME,
            SurvivalModels._sgbm_param_grid(),
            {
                'survival_model__n_estimators': list(SGBM_N_ESTIMATORS),
                'survival_model__learning_rate': list(SGBM_LEARNING_RATES),
                'survival_model__max_depth': list(SGBM_MAX_DEPTH),
                'survival_model__min_samples_split': list(SGBM_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(SGBM_MIN_SAMPLES_LEAF),
                'survival_model__max_features': list(SGBM_MAX_FEATURES),
                'survival_model__subsample': list(SGBM_SUBSAMPLE),
            },
        ),
        (
            DEEPSURV_MODEL_NAME,
            SurvivalModels._deepsurv_param_grid(),
            {
                'survival_model__learning_rate': list(DEEPSURV_LEARNING_RATES),
                'survival_model__epochs': list(DEEPSURV_EPOCHS),
                'survival_model__batch_size': list(DEEPSURV_BATCH_SIZES),
                'survival_model__hidden_dim': list(DEEPSURV_HIDDEN_DIMS),
            },
        ),
    ]
    for name, base, expected in cases:
        grid = adaptive_survival_model_grid(name, base, n_subjects=_medium_n())
        for key, vals in expected.items():
            assert grid[key] == vals, f'{name} {key}'


def test_ssvm_medium_matches_constrained_constants():
    base = SurvivalModels._ssvm_param_grid()
    expected = constrain_ssvm_param_grid({
        'survival_model__alpha': list(SSVM_ALPHA),
        'survival_model__rank_ratio': list(SSVM_RANK_RATIO),
        'survival_model__max_iter': list(SSVM_MAX_ITER),
        'survival_model__fit_intercept': list(SSVM_FIT_INTERCEPT),
    })
    grid = adaptive_survival_model_grid(SSVM_MODEL_NAME, base, n_subjects=_medium_n())
    assert grid == expected


def test_sgbm_ssvm_grids_omit_singleton_fixed_params():
    sgbm = SurvivalModels._sgbm_param_grid()
    ssvm = SurvivalModels._ssvm_param_grid()
    assert 'survival_model__loss' not in sgbm
    assert 'survival_model__optimizer' not in ssvm
