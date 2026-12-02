# -*- coding: utf-8 -*-
"""Plot Analyzer text follows the analysed held-out split and keeps signs."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.plots.plot_analyzer import analyze_plot  # noqa: E402


def test_bias_sign_flip_reported():
    row = {'Mean Residual (Bias) Train': 1.5, 'Mean Residual (Bias) Test': -1.5}
    text = analyze_plot(mode='regression', plot_type='mean_residual_bias', kind='metric',
                        split_key='train_test', row=row)
    assert 'Train +1.50 (over-predicts)' in text
    assert 'Test -1.50 (under-predicts)' in text
    assert 'Sign flip' in text
    assert 'Mean Residual (Bias) on Test = -1.50' in text


def test_external_survival_text_uses_external_cindex():
    row = {
        'Harrell C-index | Train': 0.85, 'C-index | Train': 0.85,
        'Harrell C-index | Test': 0.78, 'C-index | Test': 0.78,
        'Harrell C-index | External': 0.52, 'C-index | External': 0.52,
    }
    text = analyze_plot(mode='survival', plot_type='risk_km', kind='diagnostic',
                        split_key='external', row=row)
    assert 'Test C-index=0.78' not in text
    assert 'Train−Test' not in text
    assert 'External C-index=0.52' in text


def test_test_selection_unchanged():
    row = {'Harrell C-index | Train': 0.82, 'C-index | Train': 0.82,
           'Harrell C-index | Test': 0.71, 'C-index | Test': 0.71}
    text = analyze_plot(mode='survival', plot_type='risk_km', kind='diagnostic',
                        split_key='train_test', row=row)
    assert 'Train−Test Harrell gap = +0.11' in text


def test_train_external_gap_reported():
    row = {'Accuracy Train': 0.99, 'Accuracy External': 0.60}
    text = analyze_plot(mode='classification', plot_type='accuracy', kind='metric',
                        split_key='train_external', row=row)
    assert '--- Train vs External ---' in text
    assert 'Large optimistic Train–External gap' in text


def test_negative_lift_below_baseline():
    row = {'Accuracy Test': 0.60}
    text = analyze_plot(mode='classification', plot_type='accuracy', kind='metric',
                        split_key='test', row=row,
                        dataset_context={'majority_class_fraction': 0.80, 'is_binary': True,
                                         'majority_source': 'training class distribution'})
    assert '20.00 percentage points below' in text
    assert 'above that baseline' not in text
    assert 'training class distribution' in text
