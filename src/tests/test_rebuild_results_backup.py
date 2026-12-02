# -*- coding: utf-8 -*-
"""Rebuild Results keeps the search-written Final_Results.csv as a backup."""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.search import combo_results_store as store  # noqa: E402


def test_rebuild_backs_up_existing_csv(tmp_path):
    folder = str(tmp_path)
    store.write_combo_result(folder, 'RF', {'Classifier': 'RF', 'Accuracy Test': 0.8}, mode='classification')
    original = pd.DataFrame({'Classifier': ['RF'], 'Accuracy Test': [0.8], 'Note': ['search metadata']})
    original.to_csv(os.path.join(folder, 'Final_Results.csv'), index=False)

    store.rebuild_final_results_csv(folder)

    backups = glob.glob(os.path.join(folder, 'Final_Results_before_rebuild_*.csv'))
    assert len(backups) == 1
    assert 'Note' in pd.read_csv(backups[0]).columns


def test_rebuild_without_existing_csv_writes_no_backup(tmp_path):
    folder = str(tmp_path)
    store.write_combo_result(folder, 'RF', {'Classifier': 'RF', 'Accuracy Test': 0.8}, mode='classification')
    store.rebuild_final_results_csv(folder)
    assert not glob.glob(os.path.join(folder, 'Final_Results_before_rebuild_*.csv'))
