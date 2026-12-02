# -*- coding: utf-8 -*-
"""Search Budget shared across Classification / Regression / Clustering / Survival UI."""
from shared.gui.hyperparameter_tuning_gui import (
    DEFAULT_SEARCH_BUDGET_PROFILE,
    SEARCH_BUDGET_BALANCED,
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_THOROUGH,
    apply_search_budget_to_param_grid,
    normalize_search_budget_profile,
    recommended_cv_splits_for_search_budget,
    recommended_random_search_n_iter_for_budget,
)
from shared.gui.selected_configuration_summary import format_search_budget_summary_line


def test_normalize_and_cv_suggestions():
    assert normalize_search_budget_profile('fast') == SEARCH_BUDGET_FAST
    assert normalize_search_budget_profile(None) == SEARCH_BUDGET_BALANCED
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_FAST) == 3
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_BALANCED) == 5
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_THOROUGH) == 10


def test_default_profile_is_balanced_and_matches_its_own_suggestions():
    """The Search Budget combo starts on Balanced, so the Iterations and
    CV Splits spins must start at Balanced's own suggested values (100, 4),
    not some other profile's; otherwise the displayed default profile lies
    about the actual starting configuration."""
    assert DEFAULT_SEARCH_BUDGET_PROFILE == SEARCH_BUDGET_BALANCED
    assert recommended_random_search_n_iter_for_budget(DEFAULT_SEARCH_BUDGET_PROFILE) == 100
    assert recommended_cv_splits_for_search_budget(DEFAULT_SEARCH_BUDGET_PROFILE) == 5


def test_apply_search_budget_fast_shrinks_lists():
    grid = {
        'classifier__C': [0.01, 0.1, 1.0, 10.0, 100.0],
        'classifier__penalty': ['l2'],
    }
    fast = apply_search_budget_to_param_grid(grid, SEARCH_BUDGET_FAST)
    assert len(fast['classifier__C']) <= 2
    assert fast['classifier__penalty'] == ['l2']
    # Original unchanged
    assert len(grid['classifier__C']) == 5


def test_apply_search_budget_balanced_unchanged():
    grid = {'classifier__C': [0.01, 0.1, 1.0, 10.0, 100.0]}
    balanced = apply_search_budget_to_param_grid(grid, SEARCH_BUDGET_BALANCED)
    assert balanced['classifier__C'] == [0.01, 0.1, 1.0, 10.0, 100.0]


def test_apply_search_budget_thorough_expands_numeric():
    grid = {'classifier__C': [0.1, 1.0, 10.0]}
    thorough = apply_search_budget_to_param_grid(grid, SEARCH_BUDGET_THOROUGH)
    assert thorough['classifier__C'][0] == 0.1
    assert thorough['classifier__C'][-1] == 10.0
    assert len(thorough['classifier__C']) > len(grid['classifier__C'])


def test_format_search_budget_summary_all_modes():
    class _P:
        current_mode = 'classification'
        search_budget_profile = SEARCH_BUDGET_FAST
        search_budget_combo = None
        hyperparameter_config = {}

    for mode in ('classification', 'regression', 'clustering', 'survival'):
        _P.current_mode = mode
        assert format_search_budget_summary_line(_P()) == SEARCH_BUDGET_FAST
