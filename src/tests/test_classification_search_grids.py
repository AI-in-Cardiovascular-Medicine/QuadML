# -*- coding: utf-8 -*-
"""Classification search grids are curated around library defaults."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLF_DIR = os.path.join(_CODE_DIR, 'classification')
for _path in (_CODE_DIR, _CLF_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classifiers import (  # noqa: E402
    CLASSIFICATION_RANDOM_SEARCH_N_ITER,
    Classifiers,
    classification_random_search_n_iter,
    count_param_grid_combinations,
)


# Practical Grid Search ceilings after the library-default curation.
_MAX_COMBOS = {
    'Logistic Regression': 5,
    'Lasso Regression': 5,
    'Elastic Net': 15,
    'Decision Tree': 32,
    'K-Nearest Neighbors': 60,
    'Support Vector Classifier': 24,
    'Random Forest': 144,
    'AdaBoost': 18,
    'Extra Trees': 36,
    'Bagging': 27,
    'Gradient Boosting': 36,
    'XGBoost': 32,
    'Naive Bayes': 4,
    'Multi-Layer Perceptron': 24,
    'Stacking': 3,
}


def test_linear_classifiers_keep_sklearn_tol():
    """tol=0.1 stops lbfgs/saga before C changes the fit."""
    clfs = Classifiers().classifiers
    for name in ('Logistic Regression', 'Lasso Regression', 'Elastic Net'):
        assert clfs[name].tol == 1e-4, name


def test_classification_grids_include_library_defaults():
    grids = Classifiers().param_grids
    assert 1.0 in grids['Logistic Regression']['classifier__C']
    assert grids['Logistic Regression']['classifier__penalty'] == ['l2']
    assert 5 in grids['K-Nearest Neighbors']['classifier__n_neighbors']
    assert 'uniform' in grids['K-Nearest Neighbors']['classifier__weights']
    assert 100 in grids['Random Forest']['classifier__n_estimators']
    assert None in grids['Random Forest']['classifier__max_depth']
    assert 'sqrt' in grids['Random Forest']['classifier__max_features']
    assert 50 in grids['AdaBoost']['classifier__n_estimators']
    assert 1.0 in grids['AdaBoost']['classifier__learning_rate']
    assert 10 in grids['Bagging']['classifier__n_estimators']
    assert 3 in grids['Gradient Boosting']['classifier__max_depth']
    assert 0.1 in grids['Gradient Boosting']['classifier__learning_rate']
    assert 6 in grids['XGBoost']['classifier__max_depth']
    assert 0.3 in grids['XGBoost']['classifier__learning_rate']
    assert 1e-9 in grids['Naive Bayes']['classifier__var_smoothing']
    assert (100,) in grids['Multi-Layer Perceptron']['classifier__hidden_layer_sizes']


def test_classification_grid_combo_counts_are_practical():
    grids = Classifiers().param_grids
    for name, expected_max in _MAX_COMBOS.items():
        n = count_param_grid_combinations(grids[name])
        assert n <= expected_max, f'{name}: {n} > {expected_max}'
        assert n >= 1


def test_classification_random_n_iter_matches_sklearn_default_cap():
    assert CLASSIFICATION_RANDOM_SEARCH_N_ITER == 10
    grids = Classifiers().param_grids
    for name, grid in grids.items():
        n = count_param_grid_combinations(grid)
        ni = classification_random_search_n_iter(grid)
        assert ni == min(n, 10), f'{name}: n_iter={ni}, grid={n}'
