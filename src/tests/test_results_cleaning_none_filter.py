# -*- coding: utf-8 -*-
"""Results Cleaning Method=None must stay as a combo option (like Feature Selection)."""
from __future__ import annotations

import io
import os
import sys

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_restore_cleaning_method_name_from_pandas_na():
    from shared.results.abbreviations import restore_cleaning_method_name

    assert restore_cleaning_method_name(None) == 'None'
    assert restore_cleaning_method_name(float('nan')) == 'None'
    assert restore_cleaning_method_name('') == 'None'
    assert restore_cleaning_method_name('Interquartile Range') == 'Interquartile Range'


def test_results_df_restore_keeps_cleaning_none_for_filter_combo():
    from shared.gui.results_gui import ResultsGUI

    csv = '''Survival Model,Cleaning Method,Imputation Algorithm,Scaling Method,Feature Selection
Cox Proportional Hazards,None,simple_median,StandardScaler,None
Cox Proportional Hazards,None,simple_mean,MinMaxScaler,None
'''
    df = pd.read_csv(io.StringIO(csv))
    assert pd.isna(df['Cleaning Method']).all()

    restored = ResultsGUI._restore_literal_none_pipeline_methods(df)
    assert list(restored['Cleaning Method']) == ['None', 'None']
    assert list(restored['Feature Selection']) == ['None', 'None']
    assert ResultsGUI._unique_column_values(restored, 'Cleaning Method') == ['None']
    assert ResultsGUI._unique_column_values(
        restored, 'Imputation Algorithm', 'Imputation',
    ) == ['simple_mean', 'simple_median']


def test_results_df_restore_preserves_real_cleaning_method():
    from shared.gui.results_gui import ResultsGUI

    csv = '''Cleaning Method,Feature Selection
Interquartile Range,Select K Best
Z-Score,None
'''
    df = pd.read_csv(io.StringIO(csv))
    restored = ResultsGUI._restore_literal_none_pipeline_methods(df)
    assert ResultsGUI._unique_column_values(restored, 'Cleaning Method') == [
        'Interquartile Range',
        'Z-Score',
    ]
    assert ResultsGUI._unique_column_values(restored, 'Feature Selection') == [
        'None',
        'Select K Best',
    ]


def test_results_filter_drops_descriptive_na_for_imputation_and_scaling():
    from shared.gui.results_gui import ResultsGUI

    items = ResultsGUI._filter_unused_pipeline_stage_items(
        ['N/A (not used)', 'simple_mean', 'N/A', 'simple_median'],
        'Imputation Algorithm',
    )
    assert items == ['simple_mean', 'simple_median']

    scaling = ResultsGUI._filter_unused_pipeline_stage_items(
        ['N/A (not used)', 'StandardScaler', 'N/A'],
        'Scaling Method',
    )
    assert scaling == ['StandardScaler']
