# -*- coding: utf-8 -*-
"""Final_Results.csv metadata and primary C-index policy."""
from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_config import (  # noqa: E402
    CV_HARRELL_C_INDEX_COLUMN,
    format_applicable_metrics,
)
from survival_results_format import (  # noqa: E402
    apply_primary_c_index_aliases,
    build_metric_notes_for_row,
    enrich_survival_results_dataframe,
    format_eval_horizons_days,
    format_final_results_dataframe,
)


def test_format_eval_horizons_days():
    assert format_eval_horizons_days([365.0, 730.0, 1095.0]) == '365; 730; 1095'


def test_format_applicable_metrics_uses_pipe_not_semicolon():
    text = format_applicable_metrics('Cox Proportional Hazards')
    assert 'Harrell C-index' in text
    assert 'Uno C-index' in text
    assert ';' not in text
    assert ' | ' in text


def test_apply_primary_c_index_aliases_from_harrell():
    row = {
        'Harrell C-index | Train': 0.71,
        'Harrell C-index | Test': 0.68,
        'Harrell C-index | External': 0.66,
    }
    out = apply_primary_c_index_aliases(row)
    assert out['C-index | Train'] == 0.71
    assert out['C-index | Test'] == 0.68
    assert out['C-index | External'] == 0.66
    assert out['Primary C-index source'] == 'Harrell C-index'


def test_build_metric_notes_descriptive_km():
    note = build_metric_notes_for_row({'Survival Model': 'Kaplan-Meier'})
    assert 'Descriptive' in note


def test_build_metric_notes_ssvm_ibs_na():
    row = {
        'Survival Model': 'Survival Support Vector Machine (SSVM)',
        'Harrell C-index | Test': 0.69,
        'Uno C-index | Test': 0.69,
        'N subjects | Test': 45,
    }
    note = build_metric_notes_for_row(row, eval_times=[365.0, 730.0])
    assert 'IBS N/A' in note
    assert 'td-AUC' in note


def test_enrich_survival_results_dataframe_adds_metadata():
    df = pd.DataFrame([
        {
            'Survival Model': 'Cox Proportional Hazards',
            'Harrell C-index | Test': 0.72,
            'Uno C-index | Test': 0.71,
            'N subjects | Test': 45,
        },
    ])
    out = enrich_survival_results_dataframe(df, eval_times=[365.0, 730.0])
    assert out.iloc[0]['Eval horizons (days)'] == '365; 730'
    assert out.iloc[0]['Primary C-index source'] == 'Harrell C-index'
    assert out.iloc[0]['C-index | Test'] == 0.72


def test_format_final_results_includes_metadata_columns():
    df = pd.DataFrame([
        {
            'Survival Model': 'Weibull AFT',
            'Harrell C-index | Test': 0.55,
            'Eval horizons (days)': '365; 730',
            'Primary C-index source': 'Harrell C-index',
            'Metric notes': 'legacy note to drop',
        },
    ])
    out = format_final_results_dataframe(df)
    assert 'Eval horizons (days)' in out.columns
    assert 'Metric notes' not in out.columns
    assert out.iloc[0]['C-index | Test'] == 0.55


def test_format_final_results_keeps_cv_harrell_column():
    """The cross-validated score used for configuration ranking must
    survive into Final_Results.csv, distinct from post-refit Harrell C-index."""
    df = pd.DataFrame([
        {
            'Survival Model': 'Cox Proportional Hazards',
            CV_HARRELL_C_INDEX_COLUMN: 0.745,
            'Harrell C-index | Train': 0.78,
            'Harrell C-index | Test': 0.71,
        },
    ])
    out = format_final_results_dataframe(df)
    assert out[CV_HARRELL_C_INDEX_COLUMN].iloc[0] == pytest.approx(0.745, abs=0.01)
    assert 'Harrell C-index | Test' in out.columns
