# -*- coding: utf-8 -*-
"""Export Result writes identity/threshold/CV settings, clustering metrics, and a
tidy Category/Parameter/Value table."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from PyQt5.QtWidgets import QApplication  # noqa: E402

_APP = QApplication.instance() or QApplication(sys.argv)

import shared.gui.results_gui as rg  # noqa: E402


def _export(monkeypatch, tmp_path, mode, row):
    out = str(tmp_path / 'export.csv')
    monkeypatch.setattr(rg.QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (out, '')))
    monkeypatch.setattr(rg.QMessageBox, 'information', staticmethod(lambda *a, **k: None))
    errors = []
    monkeypatch.setattr(rg.QMessageBox, 'critical', staticmethod(lambda *a, **k: errors.append(a)))
    gui = object.__new__(rg.ResultsGUI)
    gui.parent = SimpleNamespace(current_mode=mode)
    gui.export_selected_result({'type': 'csv', 'data': row})
    assert not errors, errors
    return pd.read_csv(out, keep_default_na=False)


def test_classification_export_has_settings_and_aligned_columns(monkeypatch, tmp_path):
    row = {
        'Classifier': 'Random Forest', 'Cleaning Method': 'None', 'Feature Selection': 'Boruta',
        'Dimensionality Reduction': 'None', 'Imputation Algorithm': 'Simple Imputation',
        'Scaling Method': 'Standard Scaler', 'Decision Threshold': 0.37,
        'Decision Threshold Rule': 'Youden', 'CV Score': 0.81, 'CV Score SD': 0.03,
        'Search Candidates': 100, 'Best parameters': "{'n_estimators': 200}",
        'Accuracy Train': 0.95, 'Accuracy External': 0.77,
    }
    df = _export(monkeypatch, tmp_path, 'classification', row)
    assert list(df.columns) == ['Category', 'Parameter', 'Value']
    params = set(df.loc[df['Category'] == 'Configuration', 'Parameter'])
    for key in ('Decision Threshold', 'Decision Threshold Rule', 'CV Score', 'Search Candidates'):
        assert key in params
    assert 'Data Splitting' not in params and 'Cross Validation' not in params
    ext = df[df['Category'] == 'External Metrics']
    assert len(ext) == 1 and float(ext['Value'].iloc[0]) == 0.77


def test_clustering_export_has_metrics(monkeypatch, tmp_path):
    row = {
        'Clustering Model': 'K-Means', 'Feature Selection': 'None', 'Dimensionality Reduction': 'PCA',
        'Feature Pipeline': 'PCA', 'Imputation Algorithm': 'Simple Imputation',
        'Scaling Method': 'Standard Scaler', 'Best parameters': "{'n_clusters': 3}",
        'Silhouette Score': 0.52, 'Davies-Bouldin Index': 0.7, 'n_clusters': 3,
    }
    df = _export(monkeypatch, tmp_path, 'clustering', row)
    metrics = df[df['Category'] == 'Metrics']
    assert len(metrics) >= 3
    assert 'Dimensionality Reduction' in set(df['Parameter'])
