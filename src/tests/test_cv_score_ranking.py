# -*- coding: utf-8 -*-
"""Configurations are ranked by their cross-validated score, not Test/External.

Each search module's per-combination row carries the ``best_score_`` used to
tune it, so the champion is picked on a validation signal. A full search is too
heavy for a unit test, so this checks the source directly, as
test_classification_external_json_once.py does.
"""
from __future__ import annotations

import inspect
import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_cv_metric_display_name_per_mode():
    from shared.results.results_format import cv_metric_display_name

    assert cv_metric_display_name('classification', 'f1_macro') == 'f1 macro'
    # Rows without 'Search scoring' (rebuilt results) were still tuned on ROC-AUC.
    assert cv_metric_display_name('classification', None) == 'ROC AUC'
    assert cv_metric_display_name('classification', 'roc_auc') == 'ROC AUC'
    assert cv_metric_display_name('classification', 'roc_auc_ovr') == 'ROC AUC (macro OvR)'
    assert cv_metric_display_name('regression') == 'negative mean squared error'
    assert cv_metric_display_name('survival') == 'Harrell C-index'


def test_cv_rank_scan_finds_first_row_with_cv_score():
    from shared.results.results_format import cv_rank_scan

    results = [
        {'type': 'csv', 'data': {'Accuracy Test': 0.8}},
        {'type': 'csv', 'data': {'CV Score': 0.77, 'Search scoring': 'f1'}},
    ]
    uses_cv, scoring = cv_rank_scan(results, 'classification')
    assert uses_cv is True
    assert scoring == 'f1'

    uses_cv_none, scoring_none = cv_rank_scan(
        [{'type': 'csv', 'data': {'Accuracy Test': 0.8}}], 'classification',
    )
    assert uses_cv_none is False
    assert scoring_none is None


def test_ranking_note_describes_cv_ranking_when_active():
    from classification.classification_imbalance import format_classification_ranking_note

    note = format_classification_ranking_note(
        holdout='Test', uses_cv_rank=True, cv_metric_name='f1',
    )
    assert 'cross-validated f1' in note
    assert 'Test metrics are shown for reference only' in note

    note_external = format_classification_ranking_note(
        holdout='External', uses_cv_rank=True, cv_metric_name='accuracy',
    )
    assert 'cross-validated accuracy' in note_external
    assert 'External metrics are shown for reference only' in note_external


def test_cv_score_for_result_row_classification_and_regression():
    from shared.results.results_format import cv_score_for_result_row

    assert cv_score_for_result_row({'CV Score': 0.82}, 'classification') == 0.82
    assert cv_score_for_result_row({'CV Score': -123.4}, 'regression') == -123.4
    assert cv_score_for_result_row({}, 'classification') is None
    assert cv_score_for_result_row({'CV Score': float('nan')}, 'classification') is None


def test_cv_score_for_result_row_survival_uses_its_own_column():
    from survival_config import CV_HARRELL_C_INDEX_COLUMN
    from shared.results.results_format import cv_score_for_result_row

    assert cv_score_for_result_row({CV_HARRELL_C_INDEX_COLUMN: 0.7}, 'survival') == 0.7
    assert cv_score_for_result_row({'CV Score': 0.7}, 'survival') is None


def test_cv_score_for_result_row_clustering_is_always_none():
    from shared.results.results_format import cv_score_for_result_row

    assert cv_score_for_result_row({'CV Score': 0.9}, 'clustering') is None


def test_classification_row_captures_best_score():
    from classification.search_classification import SearchMethod

    src = inspect.getsource(SearchMethod.evaluate_on_train)
    assert "'CV Score'" in src or '"CV Score"' in src
    assert 'best_score_' in src


def test_regression_row_captures_best_score():
    from regression.search_regression import SearchMethod

    src = inspect.getsource(SearchMethod._evaluate_internal_split)
    assert "'CV Score'" in src or '"CV Score"' in src
    assert 'best_score_' in src


def test_survival_row_captures_best_score():
    from search_survival import SearchMethodSurvival

    src = inspect.getsource(SearchMethodSurvival._run_single_ml_combination)
    assert 'CV_HARRELL_C_INDEX_COLUMN' in src
    assert 'cv_scores_over_defined_folds' in src


def test_survival_cv_column_survives_final_results_formatting():
    from survival_config import CV_HARRELL_C_INDEX_COLUMN
    from survival_results_format import format_final_results_dataframe
    import pandas as pd

    df = pd.DataFrame([{
        'Survival Model': 'Cox Proportional Hazards',
        CV_HARRELL_C_INDEX_COLUMN: 0.7,
        'Harrell C-index | Test': 0.65,
    }])
    out = format_final_results_dataframe(df)
    assert CV_HARRELL_C_INDEX_COLUMN in out.columns


def test_survival_combination_fails_without_defined_cv_score():
    """No candidate with a defined CV C-index gives a failed combination, not candidate 0."""
    from search_survival import SearchMethodSurvival

    src = inspect.getsource(SearchMethodSurvival._run_single_ml_combination)
    assert 'if not np.isfinite(cv_best_score):' in src
    assert 'No hyperparameter candidate has a defined CV C-index' in src
