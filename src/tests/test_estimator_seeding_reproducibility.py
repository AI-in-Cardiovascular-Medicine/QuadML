# -*- coding: utf-8 -*-
"""Stochastic estimators and feature-selection backbones are seeded.

Covers AdaBoost, Extra Trees, Bagging, Gradient Boosting, XGBoost, MLP and
Stacking (classification); AdaBoost, XGBoost and Stacking (regression); and the
random-forest / gradient-boosting backbones of RFE, Select from Model, Tree
Based Feature Selection and Boruta (including its shadow permutations).

The test asserts the random_state parameter rather than run-to-run equality,
because on an easily separable toy dataset unseeded ensembles and rankings can
match by coincidence (verified empirically). Boruta's shadow permutation, which
is sensitive on toy data, also gets a run-to-run check.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.app.random_seed import SEED

_CLASSIFICATION_MODELS_TO_CHECK = (
    'AdaBoost', 'Extra Trees', 'Bagging', 'Gradient Boosting', 'XGBoost',
    'Multi-Layer Perceptron',
)
_REGRESSION_MODELS_TO_CHECK = ('AdaBoost', 'XGBoost')


def _toy_classification(n=80, p=5, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({f'x{i}': rng.normal(size=n) for i in range(p)})
    logit = 0.8 * X['x0'] - 0.5 * X['x1'] + 0.3 * X['x2']
    prob = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(size=n) < prob).astype(int)
    return X, pd.Series(y)


def test_classifiers_have_fixed_random_state():
    from classification.classifiers import Classifiers

    classifiers = Classifiers().classifiers
    for name in _CLASSIFICATION_MODELS_TO_CHECK:
        params = classifiers[name].get_params()
        assert params.get('random_state') == SEED, (
            f"'{name}' classifier must set random_state={SEED}"
        )

    stacking_params = classifiers['Stacking'].get_params()
    for sub_name in ('rf', 'gb', 'svc'):
        sub_est = stacking_params[sub_name]
        assert sub_est.get_params().get('random_state') == SEED, (
            f"Stacking's '{sub_name}' sub-estimator must set random_state={SEED}"
        )
    assert stacking_params['final_estimator'].get_params().get('random_state') == SEED


def test_regressors_have_fixed_random_state():
    from regression.regressors import Regressors

    regressors = Regressors().regressors
    for name in _REGRESSION_MODELS_TO_CHECK:
        params = regressors[name].get_params()
        assert params.get('random_state') == SEED, (
            f"'{name}' regressor must set random_state={SEED}"
        )

    stacking_params = regressors['Stacking'].get_params()
    for sub_name in ('rf', 'gb'):
        sub_est = stacking_params[sub_name]
        assert sub_est.get_params().get('random_state') == SEED, (
            f"Regression Stacking's '{sub_name}' sub-estimator must set random_state={SEED}"
        )


def test_feature_selection_backbones_have_fixed_random_state():
    from shared.pipeline.feature_selector import FeatureSelector

    for method in (
        'Recursive Feature Elimination',
        'Select from Model',
        'Tree Based Feature Selection',
        'Boruta',
    ):
        selector = FeatureSelector(
            method, n_features=4, task_type='classification',
        ).initialize_selector()
        est = selector.estimator
        assert est.get_params().get('random_state') == SEED, (
            f"'{method}' backbone estimator must set random_state={SEED}"
        )

    boruta_selector = FeatureSelector(
        'Boruta', n_features=4, task_type='classification',
    ).initialize_selector()
    assert boruta_selector.random_state == SEED


def test_survival_seed_derives_from_the_same_shared_constant():
    _SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
    if _SURV_DIR not in sys.path:
        sys.path.insert(0, _SURV_DIR)
    from survival_config import SURVIVAL_RANDOM_STATE

    assert SURVIVAL_RANDOM_STATE == SEED


def test_boruta_shadow_permutation_is_seeded():
    from shared.pipeline.feature_selector import BorutaSelector
    from sklearn.ensemble import RandomForestClassifier

    X, y = _toy_classification()
    X_arr = X.to_numpy()
    y_arr = y.to_numpy()

    boruta_a = BorutaSelector(
        estimator=RandomForestClassifier(n_estimators=50, random_state=SEED),
        max_iter=10,
    )
    boruta_b = BorutaSelector(
        estimator=RandomForestClassifier(n_estimators=50, random_state=SEED),
        max_iter=10,
    )
    # Deterministic guard: the attribute itself must be the fixed seed (this
    # alone fails on a class that has no random_state at all).
    assert boruta_a.random_state == SEED
    boruta_a.fit(X_arr, y_arr)
    boruta_b.fit(X_arr, y_arr)
    # Behavioral confirmation (best-effort: on an easy toy dataset with few
    # iterations this can coincidentally match even when unseeded, so it is
    # a secondary signal, not the sole guard).
    assert np.array_equal(boruta_a.support_, boruta_b.support_)
