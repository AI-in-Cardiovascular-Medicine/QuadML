# -*- coding: utf-8 -*-
"""Regression search grids are curated around library defaults."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_REG_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _REG_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from regressors import (  # noqa: E402
    REGRESSION_RANDOM_SEARCH_N_ITER,
    Regressors,
    count_param_grid_combinations,
    regression_random_search_n_iter,
)


_MAX_COMBOS = {
    'Linear Regression': 2,
    'Ridge Regression': 10,
    'Lasso Regression': 10,
    'Elastic Net': 15,
    'Decision Tree': 32,
    'K-Nearest Neighbors': 60,
    'Support Vector Regressor': 48,
    'Random Forest': 108,
    'AdaBoost': 36,
    'Extra Trees': 54,
    'Bagging': 27,
    'Gradient Boosting': 36,
    'XGBoost': 32,
    'Multi-Layer Perceptron': 24,
    'Stacking': 2,
}


def test_regression_grids_include_library_defaults():
    grids = Regressors().param_grids
    assert True in grids['Linear Regression']['regressor__fit_intercept']
    assert 1.0 in grids['Ridge Regression']['regressor__alpha']
    assert grids['Ridge Regression']['regressor__solver'] == ['auto']
    assert 1.0 in grids['Lasso Regression']['regressor__alpha']
    assert 0.5 in grids['Elastic Net']['regressor__l1_ratio']
    assert None in grids['Decision Tree']['regressor__max_depth']
    assert 'squared_error' in grids['Decision Tree']['regressor__criterion']
    assert 5 in grids['K-Nearest Neighbors']['regressor__n_neighbors']
    assert 'scale' in grids['Support Vector Regressor']['regressor__regressor__gamma']
    assert 0.1 in grids['Support Vector Regressor']['regressor__regressor__epsilon']
    assert 100 in grids['Random Forest']['regressor__n_estimators']
    assert 1.0 in grids['Random Forest']['regressor__max_features']
    assert None in grids['Random Forest']['regressor__max_depth']
    assert 50 in grids['AdaBoost']['regressor__n_estimators']
    assert 1.0 in grids['AdaBoost']['regressor__learning_rate']
    assert 10 in grids['Bagging']['regressor__n_estimators']
    assert 3 in grids['Gradient Boosting']['regressor__max_depth']
    assert 0.1 in grids['Gradient Boosting']['regressor__learning_rate']
    assert 6 in grids['XGBoost']['regressor__max_depth']
    assert 0.3 in grids['XGBoost']['regressor__learning_rate']
    assert (100,) in grids['Multi-Layer Perceptron']['regressor__hidden_layer_sizes']
    assert grids['Multi-Layer Perceptron']['regressor__solver'] == ['adam']


def test_regression_grid_combo_counts_are_practical():
    grids = Regressors().param_grids
    for name, expected_max in _MAX_COMBOS.items():
        n = count_param_grid_combinations(grids[name])
        assert n <= expected_max, f'{name}: {n} > {expected_max}'
        assert n >= 1


def test_regression_random_n_iter_matches_sklearn_default_cap():
    assert REGRESSION_RANDOM_SEARCH_N_ITER == 10
    grids = Regressors().param_grids
    for name, grid in grids.items():
        n = count_param_grid_combinations(grid)
        ni = regression_random_search_n_iter(grid)
        assert ni == min(n, 10), f'{name}: n_iter={ni}, grid={n}'
