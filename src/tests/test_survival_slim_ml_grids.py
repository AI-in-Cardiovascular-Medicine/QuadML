# -*- coding: utf-8 -*-
"""Search Budget Fast/Thorough slim or expand expensive ML grids."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    SEARCH_BUDGET_BALANCED,
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_THOROUGH,
)
from survival_models import SurvivalModels, count_param_grid_combinations  # noqa: E402
from survival_config import (  # noqa: E402
    DEEPSURV_MODEL_NAME,
    SGBM_MODEL_NAME,
    adaptive_survival_model_grid,
)


def _medium_n() -> int:
    return 800


def test_fast_rsf_grid_smaller_than_balanced():
    base = SurvivalModels._rsf_param_grid()
    balanced = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)',
        base,
        n_subjects=_medium_n(),
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    fast = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)',
        base,
        n_subjects=_medium_n(),
        search_budget_profile=SEARCH_BUDGET_FAST,
    )
    assert count_param_grid_combinations(fast) < count_param_grid_combinations(balanced)
    assert fast['survival_model__max_features'] == ['sqrt']
    assert None not in fast['survival_model__max_depth']


def test_thorough_rsf_grid_larger_than_balanced():
    base = SurvivalModels._rsf_param_grid()
    balanced = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)',
        base,
        n_subjects=_medium_n(),
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    thorough = adaptive_survival_model_grid(
        'Random Survival Forest (RSF)',
        base,
        n_subjects=_medium_n(),
        search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    assert count_param_grid_combinations(thorough) > count_param_grid_combinations(balanced)
    assert None in thorough['survival_model__max_features']
    assert None not in thorough['survival_model__max_depth']
    assert 6 in thorough['survival_model__max_depth']
    assert 10 in thorough['survival_model__max_depth']
    assert max(thorough['survival_model__max_depth']) <= 10


def test_fast_deepsurv_uses_single_epoch_and_batch():
    base = SurvivalModels._deepsurv_param_grid()
    fast = adaptive_survival_model_grid(
        DEEPSURV_MODEL_NAME,
        base,
        n_subjects=_medium_n(),
        search_budget_profile=SEARCH_BUDGET_FAST,
    )
    assert fast['survival_model__epochs'] == [30]
    assert fast['survival_model__batch_size'] == [64]


def test_thorough_sgbm_restores_deeper_trees_and_none_features():
    base = SurvivalModels._sgbm_param_grid()
    thorough = adaptive_survival_model_grid(
        SGBM_MODEL_NAME,
        base,
        n_subjects=_medium_n(),
        search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    assert 5 in thorough['survival_model__max_depth']
    assert None in thorough['survival_model__max_features']
    assert 300 in thorough['survival_model__n_estimators']


def test_balanced_deepsurv_omits_heavy_batch_and_hidden():
    base = SurvivalModels._deepsurv_param_grid()
    balanced = adaptive_survival_model_grid(
        DEEPSURV_MODEL_NAME,
        base,
        n_subjects=_medium_n(),
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    assert 256 not in balanced['survival_model__batch_size']
    assert 128 not in balanced['survival_model__hidden_dim']
    assert 0.05 not in balanced['survival_model__learning_rate']
