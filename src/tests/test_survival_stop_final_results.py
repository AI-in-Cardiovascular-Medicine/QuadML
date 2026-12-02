# -*- coding: utf-8 -*-
"""Stop Procedure writes Survival Final_Results.csv from combo_results JSON."""
from __future__ import annotations

import os
import sys
import tempfile

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_write_survival_final_results_from_combo_store(tmp_path):
    from shared.search.combo_results_store import write_combo_result
    from search_survival import write_survival_final_results_from_combo_store

    folder = str(tmp_path)
    write_combo_result(
        folder,
        'Cox_None_Std_mean',
        {
            'Survival Model': 'Cox Proportional Hazards',
            'Cleaning Method': 'None',
            'Feature Selection': 'None',
            'Imputation Algorithm': 'mean',
            'Scaling Method': 'StandardScaler',
            'C-index | Train': 0.71,
            'C-index | Test': 0.68,
        },
        mode='survival',
    )
    path = write_survival_final_results_from_combo_store(folder)
    assert path is not None
    assert os.path.isfile(os.path.join(folder, 'Final_Results.csv'))
    df = pd.read_csv(path)
    assert len(df) == 1
    assert df.iloc[0]['Survival Model'] == 'Cox Proportional Hazards'


def test_write_survival_final_results_empty_folder_returns_none():
    from search_survival import write_survival_final_results_from_combo_store

    with tempfile.TemporaryDirectory() as tmp:
        assert write_survival_final_results_from_combo_store(tmp) is None
