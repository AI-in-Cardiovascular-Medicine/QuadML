# -*- coding: utf-8 -*-
"""Survival Random Search uses scipy distributions (not discrete lists)."""
from __future__ import annotations

import os
import sys

from sklearn.model_selection import ParameterSampler

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_config import (  # noqa: E402
    SSVM_FIT_INTERCEPT_KEY,
    SSVM_MODEL_NAME,
    SSVM_RANK_RATIO_KEY,
    constrain_ssvm_param_grid,
)
from survival_models import (  # noqa: E402
    SURVIVAL_IMPUTATION_RANDOM_DISTRIBUTIONS,
    SurvivalModels,
    apply_search_budget_to_param_distributions,
    is_distributional_search_space,
    summarize_param_distributions,
)


def test_param_distributions_keys_match_grids():
    models = SurvivalModels()
    assert set(models.param_grids) == set(models.param_distributions)


def test_param_grids_remain_discrete_lists_only():
    models = SurvivalModels()
    for name, grid in models.param_grids.items():
        assert isinstance(grid, dict), name
        assert not is_distributional_search_space(grid), name
        for key, values in grid.items():
            assert isinstance(values, (list, tuple)), f'{name}.{key}'


def test_searchable_spaces_are_distributional_when_deps_present():
    models = SurvivalModels()
    for name in models.list_searchable_models():
        space = models.param_distributions[name]
        ok, _hint = models.is_available(name)
        if not ok or not space:
            assert space == {} or not is_distributional_search_space(space)
            continue
        assert is_distributional_search_space(space), name


def test_descriptive_models_have_empty_spaces():
    models = SurvivalModels()
    assert models.param_distributions['Kaplan-Meier'] == {}
    assert models.param_distributions['Nelson-Aalen'] == {}


def test_tree_distributions_never_include_none_depth():
    models = SurvivalModels()
    for name in ('Random Survival Forest (RSF)', 'Extra Survival Trees'):
        space = models.param_distributions.get(name) or {}
        if not space:
            continue
        depth = space['survival_model__max_depth']
        samples = list(ParameterSampler({
            'survival_model__max_depth': depth,
        }, n_iter=20, random_state=42))
        assert all(s['survival_model__max_depth'] is not None for s in samples)


def test_ssvm_list_of_dicts_samples_without_invalid_products():
    space = SurvivalModels()._ssvm_param_distributions()
    assert isinstance(space, list)
    assert is_distributional_search_space(space)
    constrained = constrain_ssvm_param_grid(space)
    samples = list(ParameterSampler(constrained, n_iter=24, random_state=42))
    assert len(samples) == 24
    for sample in samples:
        rank = float(sample[SSVM_RANK_RATIO_KEY])
        intercept = bool(sample[SSVM_FIT_INTERCEPT_KEY])
        assert not (rank >= 1.0 and intercept)
        assert 'survival_model__alpha' in sample
        assert 'survival_model__max_iter' in sample


def test_constrain_preserves_scipy_alpha_on_discrete_split():
    from scipy.stats import loguniform

    grid = {
        SSVM_RANK_RATIO_KEY: [0.5, 1.0],
        SSVM_FIT_INTERCEPT_KEY: [False, True],
        'survival_model__alpha': loguniform(0.01, 10.0),
    }
    out = constrain_ssvm_param_grid(grid)
    assert isinstance(out, list)
    for branch in out:
        assert is_distributional_search_space(branch)
        assert hasattr(branch['survival_model__alpha'], 'rvs')


def test_parameter_sampler_reproducible_with_seed():
    models = SurvivalModels()
    space = models.param_distributions['Cox Proportional Hazards']
    a = list(ParameterSampler(space, n_iter=8, random_state=42))
    b = list(ParameterSampler(space, n_iter=8, random_state=42))
    c = list(ParameterSampler(space, n_iter=8, random_state=0))
    assert a == b
    assert a != c


def test_summarize_param_distributions_is_json_friendly():
    summary = summarize_param_distributions(
        SurvivalModels().param_distributions['Cox Proportional Hazards']
    )
    assert 'loguniform(' in summary['survival_model__penalizer']
    assert isinstance(summary['survival_model__l1_ratio'], str)


def test_budget_normalize_does_not_change_bounds():
    base = SurvivalModels().param_distributions['Cox Proportional Hazards']
    fast = apply_search_budget_to_param_distributions(base, 'Fast')
    thorough = apply_search_budget_to_param_distributions(base, 'Thorough')
    assert float(fast['survival_model__penalizer'].args[0]) == float(
        base['survival_model__penalizer'].args[0]
    )
    assert float(thorough['survival_model__penalizer'].args[1]) == float(
        base['survival_model__penalizer'].args[1]
    )


def test_get_param_distributions_deepcopy_and_budget_noop():
    models = SurvivalModels()
    a = models.get_param_distributions('Cox Proportional Hazards', 'Fast')
    b = models.get_param_distributions('Cox Proportional Hazards', 'Thorough')
    assert float(a['survival_model__penalizer'].args[0]) == float(
        b['survival_model__penalizer'].args[0]
    )


def test_imputation_random_distributions_are_survival_only():
    assert 'K-Nearest Neighbors Imputation' in SURVIVAL_IMPUTATION_RANDOM_DISTRIBUTIONS
    knn = SURVIVAL_IMPUTATION_RANDOM_DISTRIBUTIONS['K-Nearest Neighbors Imputation']
    assert is_distributional_search_space(knn)
    samples = list(ParameterSampler(knn, n_iter=5, random_state=42))
    assert len(samples) == 5


def test_ssvm_model_name_distribution_matches_helper():
    models = SurvivalModels()
    if not models.param_distributions.get(SSVM_MODEL_NAME):
        return
    space = models.get_param_distributions(SSVM_MODEL_NAME)
    assert isinstance(space, list)
    assert is_distributional_search_space(space)
