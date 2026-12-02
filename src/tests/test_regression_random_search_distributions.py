# -*- coding: utf-8 -*-
"""Regression Random Search uses scipy distributions (not discrete lists)."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_REG_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _REG_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from sklearn.base import clone
from sklearn.datasets import make_regression
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from regressors import (  # noqa: E402
    REGRESSION_IMPUTATION_RANDOM_DISTRIBUTIONS,
    Regressors,
    apply_search_budget_to_param_distributions,
    is_distributional_search_space,
    summarize_param_distributions,
)
from regressors_gui import RegressorsGUI  # noqa: E402


def test_param_distributions_keys_match_grids():
    reg = Regressors()
    assert set(reg.param_grids) == set(reg.param_distributions)


def test_param_distributions_are_distributional_where_expected():
    reg = Regressors()
    list_only = {'Linear Regression', 'Stacking'}
    for name, space in reg.param_distributions.items():
        if name in list_only:
            assert not is_distributional_search_space(space), name
        else:
            assert is_distributional_search_space(space), name


def test_param_grids_remain_discrete_lists_only():
    reg = Regressors()
    for name, grid in reg.param_grids.items():
        assert isinstance(grid, dict), name
        assert not is_distributional_search_space(grid), name
        for key, values in grid.items():
            assert isinstance(values, (list, tuple)), f'{name}.{key}'


def test_parameter_sampler_reproducible_with_seed():
    space = Regressors().param_distributions['Random Forest']
    a = list(ParameterSampler(space, n_iter=8, random_state=42))
    b = list(ParameterSampler(space, n_iter=8, random_state=42))
    c = list(ParameterSampler(space, n_iter=8, random_state=0))
    assert a == b
    assert a != c


def test_svr_list_of_dicts_samples_without_error():
    space = Regressors().param_distributions['Support Vector Regressor']
    assert isinstance(space, list)
    samples = list(ParameterSampler(space, n_iter=12, random_state=42))
    assert len(samples) == 12
    for sample in samples:
        assert 'regressor__regressor__C' in sample
        assert 'regressor__regressor__kernel' in sample
        assert 'regressor__regressor__gamma' in sample
        assert 'regressor__regressor__epsilon' in sample


def test_summarize_param_distributions_is_json_friendly():
    summary = summarize_param_distributions(
        Regressors().param_distributions['Ridge Regression']
    )
    assert 'loguniform(' in summary['regressor__alpha']
    assert isinstance(summary['regressor__fit_intercept'], str)


def test_budget_normalize_does_not_change_bounds():
    base = Regressors().param_distributions['Ridge Regression']
    fast = apply_search_budget_to_param_distributions(base, 'Fast')
    thorough = apply_search_budget_to_param_distributions(base, 'Thorough')
    assert float(fast['regressor__alpha'].args[0]) == float(base['regressor__alpha'].args[0])
    assert float(fast['regressor__alpha'].args[1]) == float(base['regressor__alpha'].args[1])
    assert float(thorough['regressor__alpha'].args[0]) == float(base['regressor__alpha'].args[0])


def test_imputation_random_distributions_are_regression_only():
    assert 'K-Nearest Neighbors Imputation' in REGRESSION_IMPUTATION_RANDOM_DISTRIBUTIONS
    knn = REGRESSION_IMPUTATION_RANDOM_DISTRIBUTIONS['K-Nearest Neighbors Imputation']
    assert is_distributional_search_space(knn)
    samples = list(ParameterSampler(knn, n_iter=5, random_state=42))
    assert len(samples) == 5


def test_regressors_gui_info_includes_random_search_bounds():
    text = RegressorsGUI(None).get_regressor_method_description('Ridge Regression')
    assert 'Grid Search values' in text
    assert 'Random Search distributions' in text
    assert 'loguniform(' in text


def test_randomized_search_fits_ridge_distributional_space():
    X, y = make_regression(n_samples=80, n_features=8, random_state=42)
    pipe = Pipeline([('regressor', clone(Regressors().regressors['Ridge Regression']))])
    space = Regressors().get_param_distributions('Ridge Regression', 'Balanced')
    search = RandomizedSearchCV(
        pipe,
        param_distributions=space,
        n_iter=4,
        cv=3,
        random_state=42,
        scoring='neg_mean_squared_error',
    )
    search.fit(X, y)
    assert search.best_params_
    assert 'regressor__alpha' in search.best_params_


def _fit_random_search(reg_name: str):
    X, y = make_regression(n_samples=100, n_features=10, n_informative=6, random_state=42)
    reg_obj = Regressors()
    pipe = Pipeline([('regressor', clone(reg_obj.regressors[reg_name]))])
    space = reg_obj.get_param_distributions(reg_name, 'Balanced')
    search = RandomizedSearchCV(
        pipe,
        param_distributions=space,
        n_iter=3,
        cv=3,
        random_state=42,
        n_jobs=1,
        scoring='neg_mean_squared_error',
    )
    search.fit(X, y)
    return search


def test_smoke_ridge_rf_svr_xgboost():
    for name in (
        'Ridge Regression',
        'Random Forest',
        'Support Vector Regressor',
        'XGBoost',
    ):
        search = _fit_random_search(name)
        assert search.best_params_, name
