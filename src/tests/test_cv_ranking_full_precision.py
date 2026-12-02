# -*- coding: utf-8 -*-
"""CV ranking scores keep full precision through Final_Results.csv, and ties
are broken by the lower fold-to-fold SD (never by Test/External metrics)."""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classification.classification_imbalance import sort_pipeline_results_for_display  # noqa: E402
from regression.regression_results_format import format_final_results_dataframe  # noqa: E402
from shared.results.results_format import (  # noqa: E402
    add_best_parameters_column,
    cv_rank_key,
    cv_score_sd_from_search,
    metric_value_for_storage,
)


def _csv_round_trip(df):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'Final_Results.csv')
        df.to_csv(path, index=False)
        return pd.read_csv(path)


def _ranked(df, mode):
    rows = [r.to_dict() for _, r in df.iterrows()]
    return [r['name'] for r in sorted(rows, key=lambda r: cv_rank_key(r, mode), reverse=True)]


def test_classification_scores_kept_and_ranked():
    df = pd.DataFrame({'name': ['A', 'B', 'C'], 'CV Score': [0.8312, 0.8349, 0.8251]})
    out = _csv_round_trip(add_best_parameters_column(df))
    assert list(out['CV Score']) == [0.8312, 0.8349, 0.8251]
    assert _ranked(out, 'classification') == ['B', 'A', 'C']


def test_small_scale_regression_scores_kept_and_ranked():
    df = pd.DataFrame({
        'name': ['A', 'B', 'C'],
        'Regressor': ['Ridge Regression'] * 3,
        'CV Score': [-0.0149, -0.0051, -0.0102],
    })
    out = _csv_round_trip(format_final_results_dataframe(df))
    assert list(out['CV Score']) == [-0.0149, -0.0051, -0.0102]
    assert _ranked(out, 'regression') == ['B', 'C', 'A']


def test_tie_broken_by_lower_sd_missing_sd_last():
    df = pd.DataFrame({
        'name': ['A', 'B', 'C', 'D'],
        'CV Score': [0.80, 0.80, 0.80, 0.70],
        'CV Score SD': [0.03, 0.01, np.nan, 0.0],
    })
    assert _ranked(df, 'classification') == ['B', 'A', 'C', 'D']


def test_survival_uses_its_cv_columns():
    df = pd.DataFrame({
        'name': ['A', 'B'],
        'Harrell C-index | CV': [0.71, 0.71],
        'Harrell C-index | CV SD': [0.05, 0.02],
    })
    assert _ranked(df, 'survival') == ['B', 'A']


def test_cards_sorted_with_same_key():
    results = [
        {'type': 'csv', 'data': {'CV Score': 0.80, 'CV Score SD': 0.03, 'id': 'A'}},
        {'type': 'csv', 'data': {'CV Score': 0.80, 'CV Score SD': 0.01, 'id': 'B'}},
        {'type': 'csv', 'data': {'CV Score': 0.81, 'id': 'C'}},
    ]
    assert [r['data']['id'] for r in sort_pipeline_results_for_display(results)] == ['C', 'B', 'A']


def test_cv_score_sd_from_search_matches_cv_results():
    X, y = make_classification(n_samples=80, random_state=0)
    search = GridSearchCV(
        LogisticRegression(), {'C': [0.1, 1.0]}, cv=StratifiedKFold(4), scoring='roc_auc',
    ).fit(X, y)
    assert cv_score_sd_from_search(search) == search.cv_results_['std_test_score'][search.best_index_]
    assert np.isnan(cv_score_sd_from_search(object()))


def test_storage_value_full_precision_native_types():
    assert metric_value_for_storage(np.float64(0.123456789)) == 0.123456789
    assert isinstance(metric_value_for_storage(np.int64(3)), int)
