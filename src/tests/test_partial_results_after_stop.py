# -*- coding: utf-8 -*-
"""After Stop or a failed search, Final_Results.csv is written from the finished
combinations (combo_results/*.json); a table the search already wrote is kept."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import main_window  # noqa: E402
from shared.search import combo_results_store as store  # noqa: E402

_write = main_window.MLPipelineGUI._write_partial_final_results


def _fake(folder, calls):
    return SimpleNamespace(
        _live_procedure_output_dir=lambda: folder,
        _completed_run_output_dir=lambda: '',
        _attach_completed_run_results=lambda f=None: calls.append(('attach', f)),
        _write_survival_final_results_after_stop=lambda: calls.append(('survival',)) or 'surv.csv',
        _mark_final_results_partial=main_window.MLPipelineGUI._mark_final_results_partial,
    )


def _combo(folder, name, acc):
    store.write_combo_result(folder, name, {'Classifier': name, 'Accuracy Test': acc}, mode='classification')


def test_classification_partial_table_written(tmp_path):
    folder, calls = str(tmp_path), []
    _combo(folder, 'RF', 0.8)
    _combo(folder, 'LR', 0.7)
    path, n = _write(_fake(folder, calls), 'classification')
    assert n == 2 and path == os.path.join(folder, 'Final_Results.csv')
    assert set(pd.read_csv(path)['Classifier']) == {'RF', 'LR'}
    assert ('attach', folder) in calls
    # Marked partial so a reopened folder is not read as a complete run.
    status = store.read_final_results_status(folder)
    assert status['status'] == 'partial' and status['configurations_finished'] == 2


def test_existing_table_is_not_overwritten(tmp_path):
    folder, calls = str(tmp_path), []
    _combo(folder, 'RF', 0.8)
    pd.DataFrame({'Classifier': ['RF'], 'Note': ['full search table']}).to_csv(
        os.path.join(folder, 'Final_Results.csv'), index=False,
    )
    assert _write(_fake(folder, calls), 'classification') == (None, 0)
    assert 'Note' in pd.read_csv(os.path.join(folder, 'Final_Results.csv')).columns
    assert store.read_final_results_status(folder) is None
    assert not [f for f in os.listdir(folder) if f.startswith('Final_Results_before_rebuild')]


def test_no_finished_combinations(tmp_path):
    assert _write(_fake(str(tmp_path), []), 'regression') == (None, 0)


def test_missing_folder():
    assert _write(_fake('', []), 'classification') == (None, 0)


def test_survival_uses_its_own_writer(tmp_path):
    folder, calls = str(tmp_path), []
    _combo(folder, 'Cox', 0.7)
    path, n = _write(_fake(folder, calls), 'survival')
    assert path == 'surv.csv' and n == 1 and ('survival',) in calls


def test_clustering_uses_clustering_postprocess(tmp_path):
    folder, calls = str(tmp_path), []
    row = {
        'Clustering Model': 'K-Means', 'Feature Selection': 'None', 'Dimensionality Reduction': 'None',
        'Imputation Algorithm': 'Simple Imputation', 'Scaling Method': 'Standard Scaler',
        'Best parameters': "{'n_clusters': 3}", 'Silhouette Score': 0.5,
    }
    store.write_combo_result(folder, 'KM', row, mode='clustering')
    path, n = _write(_fake(folder, calls), 'clustering')
    assert n == 1 and path and os.path.isfile(path)
    assert pd.read_csv(path)['Silhouette Score'].iloc[0] == 0.5
