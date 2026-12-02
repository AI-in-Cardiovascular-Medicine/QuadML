# -*- coding: utf-8 -*-
"""Cox/AFT grid polish: small-n stability, large/Thorough coverage, profile."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_THOROUGH,
    SEARCH_METHOD_RANDOM,
)
from survival_config import (  # noqa: E402
    COX_AFT_L1_RATIO,
    COX_AFT_LARGE_PENALIZER,
    COX_AFT_MODEL_NAMES,
    COX_AFT_PENALIZER,
    COX_AFT_SMALL_L1_RATIO,
    COX_AFT_SMALL_PENALIZER,
    adaptive_survival_model_grid,
)
from survival_gui import SurvivalGUI  # noqa: E402


def _base():
    return {
        'survival_model__penalizer': list(COX_AFT_PENALIZER),
        'survival_model__l1_ratio': list(COX_AFT_L1_RATIO),
    }


def test_small_bucket_drops_weak_penalizers():
    grid = adaptive_survival_model_grid(
        'Cox Proportional Hazards', _base(), n_subjects=100,
    )
    assert grid['survival_model__penalizer'] == list(COX_AFT_SMALL_PENALIZER)
    assert grid['survival_model__l1_ratio'] == list(COX_AFT_SMALL_L1_RATIO)
    assert 1e-4 not in grid['survival_model__penalizer']
    assert 1e-3 not in grid['survival_model__penalizer']
    assert min(grid['survival_model__penalizer']) >= 1e-2
    # 4 x 3 = 12 model-only combinations
    assert len(grid['survival_model__penalizer']) * len(grid['survival_model__l1_ratio']) == 12


def test_large_bucket_includes_penalizer_100():
    grid = adaptive_survival_model_grid(
        'Weibull AFT', _base(), n_subjects=2000,
    )
    assert grid['survival_model__penalizer'] == list(COX_AFT_LARGE_PENALIZER)
    assert 100.0 in grid['survival_model__penalizer']
    assert grid['survival_model__penalizer'][0] == 1e-4
    assert grid['survival_model__l1_ratio'] == list(COX_AFT_L1_RATIO)


def test_thorough_medium_includes_penalizer_100():
    grid = adaptive_survival_model_grid(
        'Log-Normal AFT',
        _base(),
        n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    assert 100.0 in grid['survival_model__penalizer']
    assert grid['survival_model__penalizer'] == list(COX_AFT_LARGE_PENALIZER)


def test_fast_medium_uses_small_bucket_grid():
    grid = adaptive_survival_model_grid(
        'Log-Logistic AFT',
        _base(),
        n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_FAST,
    )
    assert grid['survival_model__penalizer'] == list(COX_AFT_SMALL_PENALIZER)
    assert grid['survival_model__l1_ratio'] == list(COX_AFT_SMALL_L1_RATIO)


def test_all_cox_aft_names_share_adaptive_grids():
    assert 'Cox Proportional Hazards' in COX_AFT_MODEL_NAMES
    for name in COX_AFT_MODEL_NAMES:
        small = adaptive_survival_model_grid(name, _base(), n_subjects=80)
        assert small['survival_model__penalizer'] == list(COX_AFT_SMALL_PENALIZER)


def test_adaptive_profile_shows_cox_aft_combo_counts():
    class _Parent:
        search_algorithm_choice = SEARCH_METHOD_RANDOM
        search_budget_profile = SEARCH_BUDGET_FAST
        search_budget_combo = None
        hyperparameter_config = {}

    gui = SurvivalGUI.__new__(SurvivalGUI)
    gui.parent = _Parent()
    gui._models = type('M', (), {
        'get_param_grid': staticmethod(lambda name, n_subjects=None, search_budget_profile=None: {
            'survival_model__penalizer': list(COX_AFT_SMALL_PENALIZER),
            'survival_model__l1_ratio': list(COX_AFT_SMALL_L1_RATIO),
        }),
    })()
    gui._read_prepared_survival_row_count = lambda: 800
    gui._current_train_percent = lambda: 70.0
    text = gui._format_adaptive_search_profile('Cox Proportional Hazards')
    assert 'Cox/AFT model-only combinations: ~12 (4 penalizer × 3 l1_ratio)' in text
    assert '  • Model-only combinations:' not in text
