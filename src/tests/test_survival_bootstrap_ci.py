# -*- coding: utf-8 -*-
"""Bootstrap confidence intervals for survival metrics."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _cohort(n=80, seed=0):
    rng = np.random.RandomState(seed)
    duration = rng.uniform(50.0, 1500.0, size=n)
    event = (rng.rand(n) < 0.55).astype(int)
    risk = 1.0 / (1.0 + duration / 700.0)
    return duration, event, risk


def test_bootstrap_ci_bounds_basic():
    from shared.results.bootstrap_ci import bootstrap_ci_bounds

    vals = np.linspace(0.4, 0.8, 50)
    low, high = bootstrap_ci_bounds(vals, ci_level=0.95)
    assert low < high
    assert low >= 0.4 - 1e-9
    assert high <= 0.8 + 1e-9


def test_bootstrap_survival_metric_cis_harrell():
    from survival_metrics import bootstrap_survival_metric_cis, evaluate_survival_predictions

    d_tr, e_tr, risk_tr = _cohort(n=60, seed=1)
    d_te, e_te, risk_te = _cohort(n=50, seed=2)
    point = evaluate_survival_predictions(
        d_tr, e_tr, d_te, e_te, risk_te,
        duration_train_for_ipcw=d_tr,
        event_train_for_ipcw=e_tr,
        survival_probs_eval=None,
        eval_times=[365.0, 730.0],
    )
    cis = bootstrap_survival_metric_cis(
        d_tr, e_tr, d_te, e_te, risk_te,
        survival_probs_eval=None,
        eval_times=[365.0, 730.0],
        n_bootstrap=30,
        random_state=0,
    )
    assert 'Harrell C-index 95% CI low' in cis
    assert 'Harrell C-index 95% CI high' in cis
    low = cis['Harrell C-index 95% CI low']
    high = cis['Harrell C-index 95% CI high']
    assert np.isfinite(low) and np.isfinite(high)
    assert low <= high
    # Point estimate should typically sit inside a wide 95% CI
    harrell = point['Harrell C-index']
    if np.isfinite(harrell):
        assert low - 0.15 <= harrell <= high + 0.15


def test_metrics_to_result_columns_formats_ci_string():
    from survival_metrics import metrics_to_result_columns

    metrics = {
        'Harrell C-index': 0.7,
        'Harrell C-index 95% CI low': 0.61,
        'Harrell C-index 95% CI high': 0.78,
    }
    row = metrics_to_result_columns(metrics, 'Test')
    assert row['Harrell C-index | Test'] == 0.7 or abs(float(row['Harrell C-index | Test']) - 0.7) < 1e-6
    assert 'Harrell C-index 95% CI | Test' in row
    assert row['Harrell C-index 95% CI | Test'].startswith('[')
    assert '0.6100' in row['Harrell C-index 95% CI | Test'] or '0.61' in row['Harrell C-index 95% CI | Test']


def test_format_bootstrap_ci_note():
    from shared.results.bootstrap_ci import format_bootstrap_ci_note

    assert 'off' in format_bootstrap_ci_note(enabled=False, n_bootstrap=100).lower()
    note = format_bootstrap_ci_note(enabled=True, n_bootstrap=50)
    assert '50' in note
    assert '95' in note


def test_format_bootstrap_ci_summary_line():
    from shared.gui.selected_configuration_summary import format_bootstrap_ci_summary_line

    class _Parent:
        current_mode = 'survival'
        bootstrap_ci_checkbox = type('CB', (), {'isChecked': lambda self: True})()
        bootstrap_iterations_spin = type('SP', (), {'value': lambda self: 80})()
        hyperparameter_config = {}

    line = format_bootstrap_ci_summary_line(_Parent())
    assert 'on' in line.lower()
    assert '80' in line

    class _ClassParent:
        current_mode = 'classification'
        bootstrap_ci_checkbox = type('CB', (), {'isChecked': lambda self: False})()
        bootstrap_iterations_spin = type('SP', (), {'value': lambda self: 25})()
        hyperparameter_config = {}

    assert format_bootstrap_ci_summary_line(_ClassParent()) == 'off'

    class _RegParent:
        current_mode = 'regression'
        bootstrap_ci_checkbox = type('CB', (), {'isChecked': lambda self: True})()
        bootstrap_iterations_spin = type('SP', (), {'value': lambda self: 30})()
        hyperparameter_config = {}

    reg_line = format_bootstrap_ci_summary_line(_RegParent())
    assert 'on' in reg_line.lower()
    assert '30' in reg_line

    class _ClusterParent:
        current_mode = 'clustering'
        bootstrap_ci_checkbox = type('CB', (), {'isChecked': lambda self: True})()
        bootstrap_iterations_spin = type('SP', (), {'value': lambda self: 80})()
        hyperparameter_config = {}

    assert format_bootstrap_ci_summary_line(_ClusterParent()) == ''

    class _MissingControls:
        current_mode = 'classification'
        hyperparameter_config = {}

    assert format_bootstrap_ci_summary_line(_MissingControls()) == 'off'
