# -*- coding: utf-8 -*-
"""Fast / Balanced / Thorough search budget scales Random Search n_iter."""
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
    SEARCH_METHOD_GRID,
    SEARCH_METHOD_RANDOM,
    normalize_search_budget_profile,
    recommended_cv_splits_for_search_budget,
)
from survival_config import (  # noqa: E402
    DEFAULT_RANDOM_SEARCH_N_ITER,
    SKSURV_TREE_RANDOM_SEARCH_N_ITER,
    adaptive_survival_random_search_n_iter,
)


def test_normalize_search_budget_aliases():
    assert normalize_search_budget_profile('fast') == SEARCH_BUDGET_FAST
    assert normalize_search_budget_profile('Thorough') == SEARCH_BUDGET_THOROUGH
    assert normalize_search_budget_profile(None) == SEARCH_BUDGET_BALANCED
    assert normalize_search_budget_profile('unknown') == SEARCH_BUDGET_BALANCED


def test_recommended_cv_splits_by_budget():
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_FAST) == 3
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_BALANCED) == 5
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_THOROUGH) == 10


def test_balanced_medium_matches_legacy_defaults():
    n = adaptive_survival_random_search_n_iter(
        'Random Survival Forest (RSF)',
        SEARCH_METHOD_RANDOM,
        n_subjects=500,
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    assert n == SKSURV_TREE_RANDOM_SEARCH_N_ITER

    n_cox = adaptive_survival_random_search_n_iter(
        'Cox Proportional Hazards',
        SEARCH_METHOD_RANDOM,
        n_subjects=500,
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    assert n_cox == DEFAULT_RANDOM_SEARCH_N_ITER


def test_fast_medium_uses_fewer_draws_than_balanced():
    model = 'Random Survival Forest (RSF)'
    balanced = adaptive_survival_random_search_n_iter(
        model, SEARCH_METHOD_RANDOM, n_subjects=500, search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    fast = adaptive_survival_random_search_n_iter(
        model, SEARCH_METHOD_RANDOM, n_subjects=500, search_budget_profile=SEARCH_BUDGET_FAST,
    )
    assert fast < balanced
    # Fast medium maps to small-bucket draws (10 for trees)
    assert fast == 10


def test_thorough_medium_uses_more_draws_than_balanced():
    model = 'Random Survival Forest (RSF)'
    balanced = adaptive_survival_random_search_n_iter(
        model, SEARCH_METHOD_RANDOM, n_subjects=500, search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    thorough = adaptive_survival_random_search_n_iter(
        model, SEARCH_METHOD_RANDOM, n_subjects=500, search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    assert thorough > balanced
    # Thorough is about 1.25x Balanced (20 to 25 for trees)
    assert thorough == 25
    assert thorough == max(balanced + 1, int(round(balanced * 1.25)))


def test_grid_search_ignores_budget_for_n_iter_return():
    n = adaptive_survival_random_search_n_iter(
        'Random Survival Forest (RSF)',
        SEARCH_METHOD_GRID,
        n_subjects=500,
        search_budget_profile=SEARCH_BUDGET_FAST,
    )
    assert n == DEFAULT_RANDOM_SEARCH_N_ITER


def test_adaptive_profile_shows_search_budget():
    from survival_gui import SurvivalGUI
    from shared.gui.hyperparameter_tuning_gui import SEARCH_METHOD_RANDOM as _R
    from scipy.stats import loguniform, uniform

    class _Parent:
        search_algorithm_choice = _R
        search_budget_profile = SEARCH_BUDGET_FAST
        search_budget_combo = None
        hyperparameter_config = {}
        random_search_n_iter = 10

    gui = SurvivalGUI.__new__(SurvivalGUI)
    gui.parent = _Parent()
    gui._models = type('M', (), {
        'get_param_grid': staticmethod(lambda name, n_subjects=None, search_budget_profile=None: {
            'survival_model__penalizer': [0.01, 0.1],
            'survival_model__l1_ratio': [0.0, 1.0],
        }),
        'param_distributions': {
            'Cox Proportional Hazards': {
                'survival_model__penalizer': loguniform(1e-4, 10.0),
                'survival_model__l1_ratio': uniform(0.0, 1.0),
            },
        },
    })()
    gui._read_prepared_survival_row_count = lambda: 800
    gui._current_train_percent = lambda: 70.0
    text = gui._format_adaptive_search_profile('Cox Proportional Hazards')
    assert 'Search budget: Fast' in text
    assert 'Suggested CV folds for this budget: 3' in text
    assert 'Random Search draws: 10' in text
    assert 'Random Search distributions' in text
    assert 'Cohort profile: medium' in text
