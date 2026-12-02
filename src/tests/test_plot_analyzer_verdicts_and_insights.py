# -*- coding: utf-8 -*-
"""Plot Analyzer: no threshold retune for multiclass, split-correct survival
insights, all verdict reasons shown, higher-is-better regression
insights, bias ranked by magnitude."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.plots.plot_analyzer import (  # noqa: E402
    _analyze_metric,
    _metric_key_insights,
    _survival_key_insights,
    build_guided_recommendation,
    peer_rank,
)

_RETUNE_ROW = {'Accuracy Test': 0.70, 'ROC-AUC Test': 0.85, 'Recall Test': 0.55, 'F1-score Test': 0.6}


def _verdict(text):
    return text.split('Verdict: ')[1].splitlines()[0]


def test_multiclass_never_gets_retune_threshold():
    binary = build_guided_recommendation(
        mode='classification', plot_type='accuracy', kind='metric', split_key='test',
        row=_RETUNE_ROW, dataset_context={'is_binary': True},
    )
    multi = build_guided_recommendation(
        mode='classification', plot_type='accuracy', kind='metric', split_key='test',
        row=_RETUNE_ROW, dataset_context={'is_binary': False},
    )
    assert _verdict(binary) == 'RETUNE THRESHOLD'
    assert _verdict(multi) != 'RETUNE THRESHOLD'
    assert 'Decision Threshold' not in multi


def test_survival_external_insight_labels_split_and_skips_train_only():
    row = {'C-index Train': 0.80, 'C-index External': 0.79}
    text = ' '.join(_survival_key_insights('c_index', row, 'train_external', []))
    assert 'Train/External discrimination looks stable' in text
    train_only = ' '.join(_survival_key_insights('c_index', row, 'train', []))
    assert 'stable' not in train_only


def test_gap_reason_is_shown_with_verdict():
    row = {'Accuracy Train': 1.0, 'Accuracy Test': 0.80, 'ROC-AUC Test': 0.80, 'F1-score Test': 0.8,
           'MCC Test': 0.6}
    text = build_guided_recommendation(
        mode='classification', plot_type='accuracy', kind='metric', split_key='train_test', row=row,
    )
    assert _verdict(text) == 'TRY ANOTHER PIPELINE'
    assert 'Train−Test Accuracy gap' in text


def _insights(plot_type, values):
    return ' '.join(_metric_key_insights(
        mode='regression', plot_type=plot_type, values=values, primary_split='test',
        row={}, all_rows=[], dataset_context={},
    ))


def test_higher_is_better_regression_metrics():
    assert 'overfit' not in _insights('ccc', {'train': 0.4, 'test': 0.7}).lower()
    assert 'Large Train→Test drop' in _insights('pearson_corr', {'train': 0.95, 'test': 0.30})
    assert 'Test error is' in _insights('rmse', {'train': 1.0, 'test': 2.0})


def test_bias_ranked_by_magnitude():
    rows = [{'Mean Residual (Bias) Test': v} for v in (-5.0, 0.01, 2.0)]
    assert peer_rank(rows, 'Mean Residual (Bias)', 'test', 0.01, higher_is_better=False, magnitude=True) == (1, 3)
    assert peer_rank(rows, 'Mean Residual (Bias)', 'test', -5.0, higher_is_better=False, magnitude=True) == (3, 3)
    text = _analyze_metric(
        mode='regression', plot_type='mean_residual_bias', split_key='test',
        row=rows[0], all_rows=rows, dataset_context={},
    )
    assert 'Mean Residual (Bias) (Test) = -5.00' in text
    assert 'ranks #3 of 3' in text
    assert 'matches the best' not in text
