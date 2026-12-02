# -*- coding: utf-8 -*-
"""Config cleanup: catalog honesty, adaptive n_iter/warn, help text."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import survival_config as sc  # noqa: E402
from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    SEARCH_BUDGET_BALANCED,
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_THOROUGH,
    SEARCH_METHOD_RANDOM,
    recommended_cv_splits_for_search_budget,
)
from survival_gui import SurvivalGUI, _ADAPTIVE_SEARCH_HELP  # noqa: E402


def test_legacy_non_adaptive_n_iter_helper_removed():
    assert not hasattr(sc, 'survival_random_search_n_iter')
    assert not hasattr(sc, 'PIPELINE_FILES')
    assert hasattr(sc, 'adaptive_survival_random_search_n_iter')


def test_catalog_libraries_match_fit_backends():
    assert sc.SURVIVAL_MODEL_CATALOG['Kaplan-Meier']['libraries'] == ('lifelines',)
    assert sc.SURVIVAL_MODEL_CATALOG['Nelson-Aalen']['libraries'] == ('lifelines',)
    assert sc.SURVIVAL_MODEL_CATALOG['Cox Proportional Hazards']['libraries'] == ('lifelines',)
    for aft in ('Weibull AFT', 'Log-Normal AFT', 'Log-Logistic AFT'):
        assert sc.SURVIVAL_MODEL_CATALOG[aft]['libraries'] == ('lifelines',)
        assert 'statsmodels' not in sc.SURVIVAL_MODEL_CATALOG[aft]['libraries']
    assert sc.SURVIVAL_MODEL_CATALOG['Random Survival Forest (RSF)']['libraries'] == (
        'scikit-survival',
    )
    assert sc.SURVIVAL_MODEL_CATALOG['DeepSurv']['libraries'] == ('pycox',)


def test_adaptive_n_iter_by_budget_and_cohort():
    cox = 'Cox Proportional Hazards'
    rsf = 'Random Survival Forest (RSF)'
    # Medium Balanced Cox baseline
    assert sc.adaptive_survival_random_search_n_iter(
        cox, SEARCH_METHOD_RANDOM, n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    ) == sc.DEFAULT_RANDOM_SEARCH_N_ITER
    # Fast medium uses small-bucket draws for Cox
    fast_med = sc.adaptive_survival_random_search_n_iter(
        cox, SEARCH_METHOD_RANDOM, n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_FAST,
    )
    bal_small = sc.adaptive_survival_random_search_n_iter(
        cox, SEARCH_METHOD_RANDOM, n_subjects=100,
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    assert fast_med == bal_small
    # Thorough > Balanced for same cohort
    bal_rsf = sc.adaptive_survival_random_search_n_iter(
        rsf, SEARCH_METHOD_RANDOM, n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_BALANCED,
    )
    thr_rsf = sc.adaptive_survival_random_search_n_iter(
        rsf, SEARCH_METHOD_RANDOM, n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    assert thr_rsf > bal_rsf


def test_gridsearch_warn_thresholds_use_named_medium_constants():
    rsf = 'Random Survival Forest (RSF)'
    assert sc.adaptive_survival_gridsearch_warn_combos(rsf, 800) == (
        sc.SKSURV_TREE_GRIDSEARCH_WARN_COMBOS
    )
    assert sc.adaptive_survival_gridsearch_warn_combos(sc.SGBM_MODEL_NAME, 800) == (
        sc.SGBM_GRIDSEARCH_WARN_COMBOS
    )
    assert sc.adaptive_survival_gridsearch_warn_combos(sc.SSVM_MODEL_NAME, 800) == (
        sc.SSVM_GRIDSEARCH_WARN_COMBOS
    )
    assert sc.adaptive_survival_gridsearch_warn_combos(sc.DEEPSURV_MODEL_NAME, 800) == (
        sc.DEEPSURV_GRIDSEARCH_WARN_COMBOS
    )
    assert sc.adaptive_survival_gridsearch_warn_combos(rsf, 100) < (
        sc.adaptive_survival_gridsearch_warn_combos(rsf, 2000)
    )


def test_adaptive_search_help_covers_budget_horizons_cv():
    text = _ADAPTIVE_SEARCH_HELP.lower()
    assert 'fast' in text and 'balanced' in text and 'thorough' in text
    assert 'horizon' in text
    assert 'stratified' in text or 'cross-validation' in text or 'cv' in text
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_FAST) < (
        recommended_cv_splits_for_search_budget(SEARCH_BUDGET_THOROUGH)
    )


def test_adaptive_profile_mentions_horizons_cv_guidance():
    class _Parent:
        search_algorithm_choice = SEARCH_METHOD_RANDOM
        search_budget_profile = SEARCH_BUDGET_BALANCED
        search_budget_combo = None
        hyperparameter_config = {}

    gui = SurvivalGUI.__new__(SurvivalGUI)
    gui.parent = _Parent()
    gui._models = type('M', (), {
        'get_param_grid': staticmethod(lambda name, n_subjects=None, search_budget_profile=None: {
            'survival_model__penalizer': [0.01, 0.1],
            'survival_model__l1_ratio': [0.0, 1.0],
        }),
    })()
    gui._read_prepared_survival_row_count = lambda: 800
    gui._current_train_percent = lambda: 70.0
    text = gui._format_adaptive_search_profile('Cox Proportional Hazards')
    assert 'Horizons / CV:' in text
    assert 'Auto horizons' in text or 'Stratified K Fold' in text
