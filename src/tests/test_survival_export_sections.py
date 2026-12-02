# -*- coding: utf-8 -*-
"""Survival Export Result keeps full External metric names and puts training-only
model-fit metrics under Training Metrics."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from survival_results_format import survival_export_metric_sections  # noqa: E402
from shared.gui.results_gui import _EXPORT_OPTIONAL_CONFIG_COLUMNS  # noqa: E402


def _row():
    return {
        'Survival Model': 'Cox Proportional Hazards',
        'Harrell C-index | Train': 0.75,
        'Harrell C-index | Test': 0.71,
        'Harrell C-index | External': 0.69,
        'Cox AIC (partial)': 1234.5,
        'Weibull AFT BIC': 999.0,
        'RSF OOB C-index': 0.7,
        'Harrell C-index | CV': 0.72,
        'Log-Normal AFT AIC': float('nan'),
    }


def test_external_names_not_truncated():
    _, test_m, ext_m = survival_export_metric_sections(_row())
    assert ext_m['Harrell C-index'] == 0.69
    assert test_m['Harrell C-index'] == 0.71
    assert not any(k.endswith('inde') for k in ext_m)


def test_fit_metrics_under_training():
    train_m, test_m, ext_m = survival_export_metric_sections(_row())
    assert train_m['Cox AIC (partial)'] == 1234.5
    assert train_m['Weibull AFT BIC'] == 999.0
    assert train_m['RSF OOB C-index'] == 0.7
    assert 'Cox AIC (partial)' not in test_m and 'Cox AIC (partial)' not in ext_m
    assert 'Log-Normal AFT AIC' not in train_m  # other model's empty fit column


def test_survival_cv_columns_exported_with_configuration():
    for col in ('Harrell C-index | CV', 'Harrell C-index | CV SD',
                'Harrell C-index | CV undefined folds'):
        assert col in _EXPORT_OPTIONAL_CONFIG_COLUMNS
