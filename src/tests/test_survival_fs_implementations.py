# -*- coding: utf-8 -*-
"""Unit tests for survival feature-selection implementations (minor item 6)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (
    _CODE_DIR,
    os.path.join(_CODE_DIR, 'shared'),
    os.path.join(_CODE_DIR, 'survival_analysis'),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _toy_survival(n=50, p=4, seed=0):
    from survival_estimator import build_survival_y_frame

    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        {f'x{i}': rng.normal(size=n) for i in range(p)}
    )
    risk = 0.4 * X['x0'].values
    time = rng.exponential(scale=np.exp(-risk))
    event = np.ones(n, dtype=int)
    event[n // 2 :] = 0
    y = build_survival_y_frame(pd.Series(time), pd.Series(event))
    return X, y


def test_allowlist_single_source_matches_gui_derived_excluded():
    from shared.pipeline.feature_selector import (
        FEATURE_SELECTION_PARAM_GRIDS,
        SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS,
    )
    from shared.gui.feature_selection_gui import (
        SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS as GUI_ALLOWED,
        SURVIVAL_EXCLUDED_FEATURE_SELECTION_METHODS,
    )

    assert GUI_ALLOWED is SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
    excluded = frozenset(
        m for m in FEATURE_SELECTION_PARAM_GRIDS if m not in GUI_ALLOWED
    )
    assert SURVIVAL_EXCLUDED_FEATURE_SELECTION_METHODS == excluded
    assert 'Lasso' in GUI_ALLOWED
    assert 'None' in GUI_ALLOWED
    assert 'Select Percentile' in SURVIVAL_EXCLUDED_FEATURE_SELECTION_METHODS


def test_survival_display_name_cox_lasso():
    from shared.pipeline.feature_selector import (
        FeatureSelector,
        survival_feature_selection_display_name,
    )

    assert survival_feature_selection_display_name('Lasso') == 'Cox-LASSO'
    assert survival_feature_selection_display_name('Select K Best') == 'Select K Best'
    assert FeatureSelector._normalize_method_name('Cox-LASSO') == 'Lasso'
    assert FeatureSelector._normalize_method_name('cox lasso') == 'Lasso'


def test_survival_sequential_cv_folds_scale_with_n():
    from shared.pipeline.feature_selector import survival_sequential_cv_folds

    assert survival_sequential_cv_folds(20) == 2
    assert survival_sequential_cv_folds(50) == 3
    assert survival_sequential_cv_folds(120) == 5


def test_select_k_best_survival_selects_features():
    from shared.pipeline.feature_selector import FeatureSelector, _SurvivalUnivariateCoxScoreFunc

    X, y = _toy_survival()
    fs = FeatureSelector('Select K Best', n_features=2, task_type='survival')
    fs.fit(X, y)
    assert isinstance(fs.selector.score_func, _SurvivalUnivariateCoxScoreFunc)
    assert int(fs.selector.get_support().sum()) == 2


def test_rfe_survival_uses_coxph():
    from shared.pipeline.feature_selector import FeatureSelector

    pytest.importorskip('sksurv')
    from sksurv.linear_model import CoxPHSurvivalAnalysis

    X, y = _toy_survival()
    fs = FeatureSelector(
        'Recursive Feature Elimination', n_features=2, task_type='survival',
    )
    fs.fit(X, y)
    # CoxPH ranked on standardised columns.
    assert isinstance(fs.selector.estimator.named_steps['coxph'], CoxPHSurvivalAnalysis)
    assert int(fs.selector.get_support().sum()) == 2


def test_cox_lasso_survival_selects_nonzero_features():
    from shared.pipeline.feature_selector import FeatureSelector, SurvivalCoxLassoSelector

    X, y = _toy_survival(n=60, p=5, seed=1)
    fs = FeatureSelector('Lasso', n_features=3, task_type='survival')
    fs.fit(X, y)
    assert isinstance(fs.selector, SurvivalCoxLassoSelector)
    assert fs.selector.cv_mode_ == 'event_stratified'
    assert int(fs.selector.get_support().sum()) >= 1
    assert int(fs.selector.get_support().sum()) <= 3


def test_sfs_survival_reduces_cv_and_warns_on_small_cohort(capsys):
    from shared.pipeline.feature_selector import FeatureSelector

    X, y = _toy_survival(n=36, p=3, seed=2)
    fs = FeatureSelector(
        'Sequential Forward Selection', n_features=1, task_type='survival',
    )
    fs.fit(X, y)
    assert int(fs.selector.get_support().sum()) == 1
    assert len(fs.selector.cv) == 2  # 2 event-stratified splits
    out = capsys.readouterr().out
    assert 'small cohort' in out.lower() or 'Sequential Forward' in out
