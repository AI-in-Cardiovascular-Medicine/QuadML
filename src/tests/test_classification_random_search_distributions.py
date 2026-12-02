# -*- coding: utf-8 -*-
"""Classification Random Search uses scipy distributions (not discrete lists)."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLF_DIR = os.path.join(_CODE_DIR, 'classification')
for _path in (_CODE_DIR, _CLF_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from classifiers import (  # noqa: E402
    CLASSIFICATION_IMPUTATION_RANDOM_DISTRIBUTIONS,
    Classifiers,
    apply_search_budget_to_param_distributions,
    is_distributional_search_space,
    summarize_param_distributions,
)
from classification_imbalance import extend_classifier_param_grid  # noqa: E402
from classifiers_gui import ClassifiersGUI  # noqa: E402


def test_param_distributions_keys_match_grids():
    clf = Classifiers()
    assert set(clf.param_grids) == set(clf.param_distributions)


def test_param_distributions_are_distributional():
    clf = Classifiers()
    for name, space in clf.param_distributions.items():
        assert is_distributional_search_space(space), name


def test_param_grids_remain_discrete_lists_only():
    clf = Classifiers()
    for name, grid in clf.param_grids.items():
        assert isinstance(grid, dict), name
        assert not is_distributional_search_space(grid), name
        for key, values in grid.items():
            assert isinstance(values, (list, tuple)), f'{name}.{key}'


def test_parameter_sampler_reproducible_with_seed():
    space = Classifiers().param_distributions['Random Forest']
    a = list(ParameterSampler(space, n_iter=8, random_state=42))
    b = list(ParameterSampler(space, n_iter=8, random_state=42))
    c = list(ParameterSampler(space, n_iter=8, random_state=0))
    assert a == b
    assert a != c


def test_svc_list_of_dicts_samples_without_error():
    space = Classifiers().param_distributions['Support Vector Classifier']
    assert isinstance(space, list)
    samples = list(ParameterSampler(space, n_iter=12, random_state=42))
    assert len(samples) == 12
    for sample in samples:
        assert 'classifier__C' in sample
        assert 'classifier__kernel' in sample
        assert 'classifier__gamma' in sample


def test_extend_imbalance_supports_svc_list_of_dicts():
    space = Classifiers().get_param_distributions('Support Vector Classifier')
    y = [0, 0, 0, 1, 1, 0, 1, 0]
    out = extend_classifier_param_grid('Support Vector Classifier', space, y)
    assert isinstance(out, list)
    for branch in out:
        assert branch['classifier__class_weight'] == [None, 'balanced']


def test_summarize_param_distributions_is_json_friendly():
    summary = summarize_param_distributions(
        Classifiers().param_distributions['Logistic Regression']
    )
    assert 'loguniform(' in summary['classifier__C']
    assert isinstance(summary['classifier__penalty'], str)


def test_randomized_search_fits_logistic_distributional_space():
    from sklearn.linear_model import LogisticRegression

    X, y = make_classification(n_samples=80, n_features=8, random_state=42)
    pipe = Pipeline([('classifier', LogisticRegression(max_iter=2000, solver='lbfgs'))])
    space = Classifiers().get_param_distributions('Logistic Regression', 'Balanced')
    search = RandomizedSearchCV(
        pipe,
        param_distributions=space,
        n_iter=4,
        cv=3,
        random_state=42,
    )
    search.fit(X, y)
    assert search.best_params_
    assert 'classifier__C' in search.best_params_


def test_imputation_random_distributions_are_classification_only():
    assert 'K-Nearest Neighbors Imputation' in CLASSIFICATION_IMPUTATION_RANDOM_DISTRIBUTIONS
    knn = CLASSIFICATION_IMPUTATION_RANDOM_DISTRIBUTIONS['K-Nearest Neighbors Imputation']
    assert is_distributional_search_space(knn)
    fast = apply_search_budget_to_param_distributions(knn, 'Fast')
    samples = list(ParameterSampler(fast, n_iter=5, random_state=42))
    assert len(samples) == 5
    assert all('imputation_method__n_neighbors' in s for s in samples)


def test_classifiers_gui_info_includes_random_search_bounds():
    text = ClassifiersGUI(None).get_classifier_method_description('Logistic Regression')
    assert 'Grid Search values' in text
    assert 'Random Search distributions' in text
    assert 'loguniform(' in text


def _fit_random_search(clf_name: str, budget: str, *, imbalance: bool = False):
    X, y = make_classification(
        n_samples=100,
        n_features=10,
        n_informative=6,
        weights=[0.8, 0.2],
        random_state=42,
    )
    clf_obj = Classifiers()
    pipe = Pipeline([('classifier', clone(clf_obj.classifiers[clf_name]))])
    space = clf_obj.get_param_distributions(clf_name, budget)
    if imbalance:
        space = extend_classifier_param_grid(clf_name, space, y, problem_type='binary')
    search = RandomizedSearchCV(
        pipe,
        param_distributions=space,
        n_iter=3,
        cv=3,
        random_state=42,
        n_jobs=1,
    )
    search.fit(X, y)
    return search


def test_smoke_logistic_rf_svc_xgboost_fast_and_thorough():
    for name in (
        'Logistic Regression',
        'Random Forest',
        'Support Vector Classifier',
        'XGBoost',
    ):
        for budget in ('Fast', 'Thorough'):
            search = _fit_random_search(name, budget, imbalance=False)
            assert search.best_params_, f'{name}/{budget}'


def test_smoke_imbalance_on_logistic_and_svc():
    for name in ('Logistic Regression', 'Support Vector Classifier'):
        search = _fit_random_search(name, 'Balanced', imbalance=True)
        assert any('class_weight' in k for k in search.best_params_), name
