# -*- coding: utf-8 -*-
"""Shared percentile-bootstrap CI helpers."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.results.bootstrap_ci import (  # noqa: E402
    BOOTSTRAP_CI_RESULTS_NOTE,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    MIN_BOOTSTRAP_ITERATIONS,
    asymmetric_ci_errors,
    bootstrap_ci_bounds,
    bootstrap_ci_bounds_from_row,
    bootstrap_ci_bounds_or_none,
    ci_error_matrix,
    compact_bootstrap_ci_column,
    compact_ci_columns_from_low_high,
    compact_ci_text_from_row,
    format_bootstrap_ci_bracket,
    format_bootstrap_ci_note,
    metric_display_with_ci,
    mode_shows_bootstrap_ci,
    normalize_bootstrap_iterations,
    numeric_point_from_display,
    parse_bootstrap_ci_bracket,
    percentile_ci_from_replicates,
    row_has_bootstrap_ci,
)


def test_bootstrap_ci_bounds_basic():
    vals = np.linspace(0.4, 0.8, 50)
    low, high = bootstrap_ci_bounds(vals, ci_level=0.95)
    assert low < high
    assert low >= 0.4 - 1e-9
    assert high <= 0.8 + 1e-9
    nan_low, nan_high = bootstrap_ci_bounds(np.array([0.5]), ci_level=0.95)
    assert np.isnan(nan_low) and np.isnan(nan_high)


def test_parse_and_format_bracket():
    text = format_bootstrap_ci_bracket(0.61, 0.78)
    assert text == '[0.6100, 0.7800]'
    low, high = parse_bootstrap_ci_bracket(text)
    assert abs(low - 0.61) < 1e-6
    assert abs(high - 0.78) < 1e-6
    assert format_bootstrap_ci_bracket(float('nan'), 0.8) is None
    assert all(np.isnan(x) for x in parse_bootstrap_ci_bracket(''))
    assert all(np.isnan(x) for x in parse_bootstrap_ci_bracket(None))


def test_compact_column_names_pipe_and_space():
    assert compact_bootstrap_ci_column(
        'Harrell C-index', 'Test', use_pipe=True,
    ) == 'Harrell C-index 95% CI | Test'
    assert compact_bootstrap_ci_column(
        'Accuracy', 'Test', use_pipe=False,
    ) == 'Accuracy 95% CI Test'
    assert compact_bootstrap_ci_column(
        'MAE', 'train', use_pipe=False,
    ) == 'MAE 95% CI Train'


def test_compact_ci_columns_from_low_high_both_styles():
    metrics = {
        'Accuracy': 0.8,
        'Accuracy 95% CI low': 0.70,
        'Accuracy 95% CI high': 0.88,
    }
    survival = compact_ci_columns_from_low_high(metrics, 'Test', use_pipe=True)
    assert survival['Accuracy 95% CI | Test'] == '[0.7000, 0.8800]'
    classification = compact_ci_columns_from_low_high(metrics, 'Test', use_pipe=False)
    assert classification['Accuracy 95% CI Test'] == '[0.7000, 0.8800]'


def test_bounds_from_row_space_and_pipe():
    pipe_row = {
        'Harrell C-index | Test': 0.70,
        'Harrell C-index 95% CI | Test': '[0.6100, 0.7800]',
    }
    low, high = bootstrap_ci_bounds_from_row(pipe_row, 'Harrell C-index', 'Test')
    assert abs(low - 0.61) < 1e-6
    assert abs(high - 0.78) < 1e-6

    space_row = {
        'Accuracy Test': 0.80,
        'Accuracy 95% CI Test': '[0.7000, 0.8800]',
    }
    low2, high2 = bootstrap_ci_bounds_from_row(space_row, 'Accuracy', 'Test')
    assert abs(low2 - 0.70) < 1e-6
    assert abs(high2 - 0.88) < 1e-6
    assert bootstrap_ci_bounds_or_none(space_row, 'Accuracy', 'Train') is None


def test_percentile_ci_from_replicates():
    collected = {'MAE': [1.0, 1.2, 0.8, 1.1, 0.9]}
    out = percentile_ci_from_replicates(collected, ci_level=0.95)
    assert 'MAE 95% CI low' in out
    assert 'MAE 95% CI high' in out
    assert out['MAE 95% CI low'] <= out['MAE 95% CI high']


def test_asymmetric_errors_and_note():
    errs = asymmetric_ci_errors(0.70, 0.61, 0.78)
    assert errs is not None
    assert abs(errs[0] - 0.09) < 1e-9
    assert abs(errs[1] - 0.08) < 1e-9
    mat = ci_error_matrix([0.7, 0.6], [(0.61, 0.78), None])
    assert mat is not None and mat.shape == (2, 2)
    assert 'off' in format_bootstrap_ci_note(enabled=False, n_bootstrap=100).lower()
    note = format_bootstrap_ci_note(enabled=True, n_bootstrap=50)
    assert '50' in note and '95' in note


def test_mode_shows_bootstrap_ci():
    assert mode_shows_bootstrap_ci('classification')
    assert mode_shows_bootstrap_ci('Regression')
    assert mode_shows_bootstrap_ci('survival')
    assert not mode_shows_bootstrap_ci('clustering')
    assert not mode_shows_bootstrap_ci(None)


def test_normalize_bootstrap_iterations():
    assert normalize_bootstrap_iterations(1500) == 1500
    assert normalize_bootstrap_iterations(0) == MIN_BOOTSTRAP_ITERATIONS
    assert normalize_bootstrap_iterations('12') == MIN_BOOTSTRAP_ITERATIONS
    assert normalize_bootstrap_iterations('nope') == DEFAULT_BOOTSTRAP_ITERATIONS


def test_procedure_report_includes_bootstrap_for_classification():
    from shared.results.procedure_report import (
        collect_procedure_report_data,
        format_procedure_report_text,
    )

    class _Parent:
        current_mode = 'classification'
        bootstrap_ci_checkbox = type('CB', (), {'isChecked': lambda self: True})()
        bootstrap_iterations_spin = type('SP', (), {'value': lambda self: 40})()
        hyperparameter_config = {}

    data = collect_procedure_report_data(_Parent())
    tuning = data['parameter_tuning']
    assert tuning['show_bootstrap_ci'] is True
    assert tuning['bootstrap_ci'] is True
    assert tuning['bootstrap_iterations'] == 40
    text = format_procedure_report_text(data)
    assert 'Bootstrap metric CIs: on' in text
    assert 'n=40' in text


def test_metric_display_with_ci_appends_when_present():
    row = {'Accuracy Test': 0.70, 'Accuracy 95% CI Test': '[0.6100, 0.7800]'}
    assert compact_ci_text_from_row(row, 'Accuracy', 'Test') == '[0.6100, 0.7800]'
    shown = metric_display_with_ci(
        0.70, row, 'Accuracy', 'Test', format_point=lambda v: f'{v:.2f}',
    )
    assert shown == '0.70 [0.6100, 0.7800]'
    assert metric_display_with_ci(
        0.70, {'Accuracy Test': 0.70}, 'Accuracy', 'Test',
        format_point=lambda v: f'{v:.2f}',
    ) == 0.70
    assert row_has_bootstrap_ci(row)
    assert not row_has_bootstrap_ci({'Accuracy Test': 0.70})
    assert 'eval-set resample' in BOOTSTRAP_CI_RESULTS_NOTE
    assert numeric_point_from_display(shown) == 0.70
    assert numeric_point_from_display(0.85) == 0.85
    assert np.isnan(numeric_point_from_display('N/A'))


def test_results_table_formatter_hides_ci_range():
    from shared.results.results_format import format_metric_for_results_table

    assert format_metric_for_results_table('0.95 [0.9219, 0.9661]') == '0.95'
    assert format_metric_for_results_table(0.99) == '0.99'
    assert format_metric_for_results_table('N/A') == 'N/A'


def test_procedure_report_hides_bootstrap_for_clustering():
    from shared.results.procedure_report import collect_procedure_report_data

    class _Parent:
        current_mode = 'clustering'
        bootstrap_ci_checkbox = type('CB', (), {'isChecked': lambda self: True})()
        bootstrap_iterations_spin = type('SP', (), {'value': lambda self: 40})()
        hyperparameter_config = {}

    data = collect_procedure_report_data(_Parent())
    tuning = data['parameter_tuning']
    assert tuning['show_bootstrap_ci'] is False
    assert tuning['bootstrap_ci'] is None
