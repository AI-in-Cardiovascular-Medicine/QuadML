# -*- coding: utf-8 -*-
"""CV policy: Stratified K Fold recommendation + stronger event warnings."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_should_recommend_stratified_when_events_scarce():
    from shared.gui.hyperparameter_tuning_gui import (
        CV_METHOD_K_FOLD,
        CV_METHOD_SHUFFLE_SPLIT,
        CV_METHOD_STRATIFIED_K_FOLD,
    )
    from survival_config import should_recommend_stratified_kfold

    assert should_recommend_stratified_kfold(
        20, 200, cv_method=CV_METHOD_SHUFFLE_SPLIT, cv_splits=5,
    ) is True
    assert should_recommend_stratified_kfold(
        20, 200, cv_method=CV_METHOD_STRATIFIED_K_FOLD, cv_splits=5,
    ) is False
    assert should_recommend_stratified_kfold(
        80, 200, cv_method=CV_METHOD_K_FOLD, cv_splits=5,
    ) is False
    # Low event rate even with many events
    assert should_recommend_stratified_kfold(
        40, 400, cv_method=CV_METHOD_SHUFFLE_SPLIT, cv_splits=5,
    ) is True
    # Too few events for folds x min-events threshold
    assert should_recommend_stratified_kfold(
        12, 100, cv_method=CV_METHOD_SHUFFLE_SPLIT, cv_splits=5,
    ) is True


def test_format_stratified_recommendation_includes_counts():
    from survival_config import format_stratified_kfold_recommendation

    text = format_stratified_kfold_recommendation(18, 120)
    assert 'Stratified K Fold' in text
    assert '18' in text
    assert '120' in text


def test_log_survival_split_warnings_returns_notes():
    from survival_validation import log_survival_split_warnings

    notes = log_survival_split_warnings(
        {
            'n_train': 100,
            'n_test': 40,
            'events_train': 3,
            'events_test': 2,
            'censoring_pct_train': 97.0,
            'censoring_pct_test': 95.0,
        },
        min_events=5,
    )
    assert len(notes) == 2
    assert any('train' in n and '3' in n for n in notes)
    assert any('WARNING' not in n for n in notes)  # message body without prefix


def test_collect_cv_fold_event_warnings_for_kfold():
    from sklearn.model_selection import KFold
    from survival_validation import collect_cv_fold_event_warnings

    # 20 subjects, only 4 events, so some folds will have < 5 events
    events = np.array([1, 1, 1, 1] + [0] * 16)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    notes = collect_cv_fold_event_warnings(cv, events, min_events=5)
    assert notes
    assert any('CV fold' in n for n in notes)


def test_enrich_adds_cv_policy_notes():
    from survival_results_format import enrich_survival_results_dataframe

    df = pd.DataFrame([{'Survival Model': 'Cox Proportional Hazards'}])
    out = enrich_survival_results_dataframe(
        df,
        cv_policy_notes=[
            'train/test split train set has only 3 observed event(s)',
            'Recommendation: use Stratified K Fold',
        ],
    )
    assert 'CV policy notes' in out.columns
    assert 'Stratified K Fold' in str(out.iloc[0]['CV policy notes'])


def test_recommended_cv_splits_fast_fewer_than_thorough():
    from shared.gui.hyperparameter_tuning_gui import (
        SEARCH_BUDGET_FAST,
        SEARCH_BUDGET_THOROUGH,
        recommended_cv_splits_for_search_budget,
    )

    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_FAST) == 3
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_THOROUGH) == 10
    assert recommended_cv_splits_for_search_budget(SEARCH_BUDGET_FAST) < (
        recommended_cv_splits_for_search_budget(SEARCH_BUDGET_THOROUGH)
    )
