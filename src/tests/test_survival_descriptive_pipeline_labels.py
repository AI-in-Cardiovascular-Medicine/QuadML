# -*- coding: utf-8 -*-
"""Descriptive KM/NA rows must not inherit fake imputation/scaling/FS labels."""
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


def test_descriptive_pipeline_step_labels():
    from survival_config import (
        DESCRIPTIVE_UNUSED_PIPELINE_STEP,
        descriptive_pipeline_step_labels,
    )

    labels = descriptive_pipeline_step_labels()
    assert labels['Feature Selection'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert labels['Imputation Algorithm'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert labels['Scaling Method'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert 'mean' not in labels['Imputation Algorithm'].lower()


def test_km_row_uses_na_pipeline_labels(monkeypatch, tmp_path):
    import search_survival as mod

    search = mod.SearchMethodSurvival.__new__(mod.SearchMethodSurvival)
    search.cleaning_method = 'none'
    search.output_folder = str(tmp_path)
    search.selected_plots = []
    search.duration_train = pd.Series([10.0, 20.0, 30.0])
    search.event_train = pd.Series([1, 0, 1])
    search.duration_test = pd.Series([15.0, 25.0])
    search.event_test = pd.Series([1, 0])
    search.duration_external = None
    search.event_external = None
    search.split_event_summary = {
        'n_train': 3, 'n_test': 2,
        'events_train': 2, 'events_test': 1,
        'censoring_pct_train': 33.3, 'censoring_pct_test': 50.0,
    }
    monkeypatch.setattr(search, 'should_generate_plot', lambda *_a, **_k: False)
    monkeypatch.setattr(
        search,
        '_split_summary_result_columns',
        lambda: (
            {'N subjects | Train': 3},
            {'N subjects | Test': 2},
        ),
    )

    row = search.run_kaplan_meier_combo('Simple', 'mean', 'MinMax', 'SelectKBest')
    assert row is not None
    from survival_config import DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert row['Feature Selection'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert row['Imputation Algorithm'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert row['Scaling Method'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert row['Survival Model'] == 'Kaplan-Meier'
    assert 'SelectKBest' not in row['Feature Selection']
    assert 'mean' not in row['Imputation Algorithm']
    assert 'MinMax' not in row['Scaling Method']


def test_na_row_uses_na_pipeline_labels(monkeypatch, tmp_path):
    import search_survival as mod

    search = mod.SearchMethodSurvival.__new__(mod.SearchMethodSurvival)
    search.cleaning_method = 'none'
    search.output_folder = str(tmp_path)
    search.selected_plots = []
    search.duration_train = pd.Series([10.0, 20.0, 30.0])
    search.event_train = pd.Series([1, 0, 1])
    search.duration_test = pd.Series([15.0, 25.0])
    search.event_test = pd.Series([1, 0])
    search.duration_external = None
    search.event_external = None
    monkeypatch.setattr(search, 'should_generate_plot', lambda *_a, **_k: False)
    monkeypatch.setattr(
        search,
        '_split_summary_result_columns',
        lambda: ({}, {}),
    )

    row = search.run_nelson_aalen_combo('Simple', 'median', 'Standard', 'RFE')
    assert row is not None
    from survival_config import DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert row['Feature Selection'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert row['Imputation Algorithm'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert row['Scaling Method'] == DESCRIPTIVE_UNUSED_PIPELINE_STEP
    assert 'Median survival | External' not in row
    assert 'Cumulative hazard | External' not in row


def test_km_and_na_rows_include_external_metrics(monkeypatch, tmp_path):
    import search_survival as mod

    search = mod.SearchMethodSurvival.__new__(mod.SearchMethodSurvival)
    search.cleaning_method = 'none'
    search.output_folder = str(tmp_path)
    search.selected_plots = []
    search.duration_train = pd.Series([10.0, 20.0, 30.0])
    search.event_train = pd.Series([1, 0, 1])
    search.duration_test = pd.Series([15.0, 25.0])
    search.event_test = pd.Series([1, 0])
    search.duration_external = pd.Series([12.0, 18.0, 22.0])
    search.event_external = pd.Series([1, 1, 0])
    search.split_event_summary = {
        'n_train': 3, 'n_test': 2,
        'events_train': 2, 'events_test': 1,
        'censoring_pct_train': 33.3, 'censoring_pct_test': 50.0,
    }
    monkeypatch.setattr(search, 'should_generate_plot', lambda *_a, **_k: False)
    monkeypatch.setattr(
        search,
        '_split_summary_result_columns',
        lambda: (
            {'N subjects | Train': 3},
            {'N subjects | Test': 2},
        ),
    )

    km_row = search.run_kaplan_meier_combo('Simple', 'mean', 'MinMax', 'SelectKBest')
    assert km_row is not None
    assert 'Median survival | External' in km_row
    assert km_row['Median survival | External'] is not None

    na_row = search.run_nelson_aalen_combo('Simple', 'median', 'Standard', 'RFE')
    assert na_row is not None
    assert 'Cumulative hazard | External' in na_row
    assert na_row['Cumulative hazard | External'] is not None
