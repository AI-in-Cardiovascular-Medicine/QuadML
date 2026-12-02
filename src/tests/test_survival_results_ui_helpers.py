# -*- coding: utf-8 -*-
"""Survival Results UI helpers."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_config import CV_HARRELL_C_INDEX_COLUMN  # noqa: E402
from survival_results_format import (  # noqa: E402
    is_descriptive_survival_result_row,
    survival_metrics_layout_for_row,
    survival_results_context_lines,
)
from survival_validation import split_event_summary_result_columns, survival_split_event_summary  # noqa: E402
import numpy as np  # noqa: E402


def test_descriptive_row_skips_discrimination_metrics():
    row = {
        'Survival Model': 'Kaplan-Meier',
        'Median survival | Train': 1493.0,
        'Median survival | Test': 1547.0,
        'Harrell C-index | Test': 0.27,
    }
    train_metrics, test_metrics = survival_metrics_layout_for_row(row)
    labels = [lbl for lbl, _ in test_metrics]
    assert not any('Harrell' in lbl for lbl in labels)
    assert any('Median survival' in lbl for lbl in labels)


def test_searchable_row_includes_discrimination_metrics():
    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Harrell C-index | Test': 0.72,
        'Uno C-index | Test': 0.71,
        'C-index | Test': 0.72,
    }
    _, test_metrics = survival_metrics_layout_for_row(row)
    labels = [lbl for lbl, _ in test_metrics]
    assert any('Harrell' in lbl for lbl in labels)
    assert any('Uno' in lbl for lbl in labels)


def test_survival_results_context_lines_searchable():
    row = {
        'Survival Model': 'Random Survival Forest (RSF)',
        'C-index | Test': 0.64,
        'Primary C-index source': 'Harrell C-index',
        'Eval horizons (days)': '365; 730',
        'AUC 1y | Test': 0.70,
        'N subjects | Test': 45,
    }
    lines = survival_results_context_lines(row)
    text = '\n'.join(lines)
    assert 'feature-based' in text
    assert '0.64' in text
    assert '365; 730' in text


def test_survival_results_context_lines_include_cv_harrell():
    """The CV score actually used for ranking is shown, and the Test value
    is labeled 'Test performance' instead of the (inaccurate)
    'Primary ranking metric (test)'."""
    row = {
        'Survival Model': 'Cox Proportional Hazards',
        CV_HARRELL_C_INDEX_COLUMN: 0.745,
        'C-index | Test': 0.71,
        'Primary C-index source': 'Harrell C-index',
    }
    lines = survival_results_context_lines(row)
    text = '\n'.join(lines)
    assert 'Ranking metric (CV Harrell C-index): 0.74' in text
    assert 'Test performance: 0.71' in text
    assert 'Primary ranking metric (test)' not in text


def test_survival_results_context_lines_legacy_row_without_cv_score():
    """Results saved before ranking used the CV score (no CV column) keep the old label."""
    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'C-index | Test': 0.71,
        'Primary C-index source': 'Harrell C-index',
    }
    lines = survival_results_context_lines(row)
    text = '\n'.join(lines)
    assert 'Primary ranking metric (test): 0.71' in text
    assert 'Ranking metric (CV' not in text


def test_survival_metrics_layout_omits_cv_harrell_selection_label():
    row = {
        'Survival Model': 'Random Survival Forest (RSF)',
        CV_HARRELL_C_INDEX_COLUMN: 0.69,
        'Harrell C-index | Train': 0.82,
        'Harrell C-index | Test': 0.64,
    }
    train_metrics, test_metrics = survival_metrics_layout_for_row(row)
    train_labels = [lbl for lbl, _ in train_metrics]
    test_labels = [lbl for lbl, _ in test_metrics]
    assert not any('CV Harrell' in lbl for lbl in train_labels)
    assert not any('(selection)' in lbl for lbl in train_labels + test_labels)


def test_horizon_labels_sorted_smallest_to_largest():
    from survival_results_format import (
        _eval_time_labels,
        survival_calibration_horizon_metrics_for_row,
        survival_td_auc_metrics_for_row,
    )

    row = {
        'AUC 284d | Test': 0.61,
        'AUC 30d | Test': 0.70,
        'AUC 124d | Test': 0.66,
        'AUC 90d | Test': 0.68,
        'Mean Calibration 284d | Test': 1.01,
        'Mean Calibration 30d | Test': 0.95,
        'Mean Calibration 124d | Test': 0.99,
        'Calibration Slope 30d | Test': 1.05,
        'Calibration Slope 124d | Test': 0.98,
        'Integrated Calibration Index 30d | Test': 0.03,
        'Integrated Calibration Index 124d | Test': 0.05,
    }
    assert list(_eval_time_labels(row)) == ['30d', '90d', '124d', '284d']

    td_labels = [lbl for lbl, _ in survival_td_auc_metrics_for_row(row, 'Test')]
    assert td_labels == [
        'td-AUC 30d (test)',
        'td-AUC 90d (test)',
        'td-AUC 124d (test)',
        'td-AUC 284d (test)',
    ]

    cal_labels = [lbl for lbl, _ in survival_calibration_horizon_metrics_for_row(row, 'Test')]
    assert cal_labels == [
        'Mean Calibration 30d (test)',
        'Mean Calibration 124d (test)',
        'Mean Calibration 284d (test)',
        'Calibration Slope 30d (test)',
        'Calibration Slope 124d (test)',
        'Integrated Calibration Index 30d (test)',
        'Integrated Calibration Index 124d (test)',
    ]


def test_survival_metrics_layout_includes_per_horizon_calibration():
    from survival_results_format import survival_metrics_layout_for_row

    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Harrell C-index | Test': 0.72,
        'Mean Calibration | Test': 0.99,
        'Mean Calibration 30d | Test': 0.95,
        'Mean Calibration 90d | Test': 1.02,
        'Calibration Slope 30d | Test': 1.01,
        'AUC 30d | Test': 0.71,
        'AUC 90d | Test': 0.69,
    }
    _train, test_metrics = survival_metrics_layout_for_row(row)
    labels = [lbl for lbl, _ in test_metrics]
    assert 'Mean Calibration (test)' not in labels
    assert labels.index('Mean Calibration 30d (test)') < labels.index('Mean Calibration 90d (test)')
    assert labels.index('Calibration Slope 30d (test)') < labels.index('td-AUC 30d (test)')
    assert labels.index('td-AUC 30d (test)') < labels.index('td-AUC 90d (test)')


def test_discrimination_metrics_table_keeps_point_only():
    from shared.results.results_format import format_metric_for_results_table
    from survival_results_format import survival_discrimination_metrics_for_row

    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Harrell C-index | Test': 0.70,
        'Harrell C-index 95% CI | Test': '[0.6100, 0.7800]',
        'Uno C-index | Test': 0.68,
    }
    values = dict(survival_discrimination_metrics_for_row(row, 'Test'))
    assert values['Harrell C-index (test)'] == 0.70
    assert values['Uno C-index (test)'] == 0.68
    assert '[' not in format_metric_for_results_table(values['Harrell C-index (test)'])
    assert row['Harrell C-index 95% CI | Test'] == '[0.6100, 0.7800]'


def test_discrimination_metrics_details_append_ci_when_present():
    from survival_results_format import (
        format_survival_csv_details_text,
        survival_calibration_horizon_metrics_for_row,
        survival_discrimination_metrics_for_row,
        survival_td_auc_metrics_for_row,
    )

    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Harrell C-index | Test': 0.70,
        'Harrell C-index 95% CI | Test': '[0.6100, 0.7800]',
        'Uno C-index | Test': 0.68,
        'Mean Calibration 1y | Test': 0.98,
        'Mean Calibration 1y 95% CI | Test': '[0.90, 1.05]',
        'AUC 1y | Test': 0.72,
        'AUC 1y 95% CI | Test': '[0.6000, 0.8000]',
    }
    values = dict(survival_discrimination_metrics_for_row(row, 'Test', include_ci=True))
    assert values['Harrell C-index (test)'] == '0.70 [0.6100, 0.7800]'
    assert values['Uno C-index (test)'] == 0.68
    assert 'Mean Calibration (test)' not in values
    cal = dict(survival_calibration_horizon_metrics_for_row(row, 'Test', include_ci=True))
    assert cal['Mean Calibration 1y (test)'] == '0.98 [0.9000, 1.0500]'
    td = dict(survival_td_auc_metrics_for_row(row, 'Test', include_ci=True))
    assert td['td-AUC 1y (test)'] == '0.72 [0.6000, 0.8000]'
    details = format_survival_csv_details_text(row)
    assert '0.70 [0.6100, 0.7800]' in details
    assert 'eval-set resample' in details


def test_discrimination_metrics_old_csv_keeps_point_only():
    from survival_results_format import survival_discrimination_metrics_for_row

    row = {
        'Harrell C-index | Test': 0.70,
        'Uno C-index | Test': 0.68,
    }
    values = dict(survival_discrimination_metrics_for_row(row, 'Test'))
    assert values['Harrell C-index (test)'] == 0.70
    assert values['Uno C-index (test)'] == 0.68


def test_km_export_split_summary_fields():
    summary = survival_split_event_summary(
        np.ones(275),
        np.ones(45),
    )
    summary['events_train'] = 197
    summary['events_test'] = 32
    summary['censoring_pct_train'] = 28.4
    summary['censoring_pct_test'] = 28.9
    train_cols, test_cols = split_event_summary_result_columns(summary)
    km_row = {
        'Survival Model': 'Kaplan-Meier',
        **train_cols,
        **test_cols,
    }
    assert km_row['N subjects | Train'] == 275
    assert km_row['N subjects | Test'] == 45
    assert is_descriptive_survival_result_row(km_row)


def test_results_ui_hides_descriptive_survival_pipelines():
    """Results cards / Survival Model combo hide KM/NA; CSV rows stay intact."""
    from shared.gui.results_gui import ResultsGUI

    rows = [
        {'type': 'csv', 'data': {'Survival Model': 'Kaplan-Meier'}},
        {'type': 'csv', 'data': {'Survival Model': 'Nelson-Aalen'}},
        {'type': 'csv', 'data': {'Survival Model': 'Cox Proportional Hazards'}},
    ]
    visible = ResultsGUI._filter_descriptive_survival_from_results_display(rows)
    assert [r['data']['Survival Model'] for r in visible] == ['Cox Proportional Hazards']

    items = ResultsGUI._filter_descriptive_survival_model_items(
        ['Kaplan-Meier', 'Nelson-Aalen', 'Cox Proportional Hazards', 'Weibull AFT'],
    )
    assert items == ['Cox Proportional Hazards', 'Weibull AFT']
    assert ResultsGUI._is_descriptive_survival_model_name('Kaplan-Meier')
    assert ResultsGUI._is_descriptive_survival_model_name('Nelson-Aalen')
    assert not ResultsGUI._is_descriptive_survival_model_name('Cox Proportional Hazards')


def test_results_model_ui_defaults_exclude_descriptive():
    from shared.gui.results_gui import ResultsGUI

    class _Parent:
        current_mode = 'survival'
        survival_gui = None

    label, items, col, key = ResultsGUI._model_ui_for_mode(_Parent())
    assert label == 'Survival Model:'
    assert col == 'Survival Model'
    assert key == 'survival_model'
    assert 'Kaplan-Meier' not in items
    assert 'Nelson-Aalen' not in items
    assert any('Cox' in str(name) for name in items)
