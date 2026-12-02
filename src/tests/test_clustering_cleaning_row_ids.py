# -*- coding: utf-8 -*-
"""Clustering cleaning that drops rows keeps cluster assignments aligned with sample IDs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'clustering', _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import search_clustering as sc  # noqa: E402
from clustering_model_export import ASSIGNMENT_ID_COLUMNS  # noqa: E402

DROPPED = [4, 9, 15]


def _probe(tmp_path, *, threshold=True):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(20, 2)), columns=['a', 'b'])
    X.loc[DROPPED, ['a', 'b']] = np.nan  # fully missing rows: dropped by the row threshold
    pd.DataFrame({'sample_id': [f'P{i:02d}' for i in range(20)]}).to_csv(tmp_path / 'sample_id.csv', index=False)
    probe = sc.SearchMethodClustering.__new__(sc.SearchMethodClustering)
    probe.X = X.copy()
    probe.prepared_data = X.copy()
    probe.y_true = None
    probe.output_folder = str(tmp_path)
    probe.cleaning_feature_level_method = None
    probe.cleaning_run_kwargs = (
        {'row_missing_pct_enabled': True, 'row_missing_pct': 50.0} if threshold else {}
    )
    return probe


def test_dropped_rows_recorded_and_ids_follow_kept_rows(tmp_path):
    probe = _probe(tmp_path)
    probe.run_outlier_cleaning()
    assert probe.X.shape == (17, 2)
    kept = [i for i in range(20) if i not in DROPPED]
    assert list(probe.kept_rows) == kept

    report = json.loads((tmp_path / 'cleaning_report.json').read_text())
    assert report['dropped_row_positions'] == DROPPED

    assignments = probe.prepared_data.copy()
    assignments['cluster'] = 0
    probe._add_assignment_id_columns(assignments)
    sample_col, row_col = ASSIGNMENT_ID_COLUMNS
    assert list(assignments.columns[:2]) == [sample_col, row_col]
    assert assignments[row_col].tolist() == kept
    assert assignments[sample_col].tolist() == [f'P{i:02d}' for i in kept]
    # Row 5 of final_file.csv (first after a dropped row) keeps its own ID.
    assert assignments.loc[assignments[row_col] == 5, sample_col].item() == 'P05'


def test_ids_without_cleaning(tmp_path):
    probe = _probe(tmp_path, threshold=False)
    probe.run_outlier_cleaning()
    assignments = probe.prepared_data.copy()
    probe._add_assignment_id_columns(assignments)
    assert assignments['final_file_row'].tolist() == list(range(20))
    assert assignments['sample_id'].tolist() == [f'P{i:02d}' for i in range(20)]


def test_no_sidecar_gives_row_column_only(tmp_path):
    probe = _probe(tmp_path)
    os.remove(tmp_path / 'sample_id.csv')
    probe.run_outlier_cleaning()
    assignments = probe.prepared_data.copy()
    probe._add_assignment_id_columns(assignments)
    assert 'sample_id' not in assignments.columns
    assert assignments['final_file_row'].tolist()[:5] == [0, 1, 2, 3, 5]


def test_assignments_use_cleaned_features_not_pre_cleaning(tmp_path):
    """Feature-level cleaning must land in prepared_data / assignments columns."""
    rng = np.random.RandomState(1)
    X = pd.DataFrame({
        'a': rng.normal(size=30),
        'b': rng.normal(size=30),
        'almost_empty': [1.0] + [np.nan] * 29,
    })
    # Extreme outlier in a continuous column the IQR rule should mask.
    X.loc[0, 'a'] = 1e6
    probe = sc.SearchMethodClustering.__new__(sc.SearchMethodClustering)
    probe.X = X.copy()
    probe.prepared_data = X.copy()
    probe.y_true = None
    probe.output_folder = str(tmp_path)
    probe.cleaning_feature_level_method = 'Interquartile Range'
    probe.cleaning_run_kwargs = {
        'col_missing_pct_enabled': True,
        'col_missing_pct': 50.0,
    }
    probe.run_outlier_cleaning()

    assert 'almost_empty' not in probe.X.columns
    assert 'almost_empty' not in probe.prepared_data.columns
    assert pd.isna(probe.X.loc[0, 'a'])
    assert pd.isna(probe.prepared_data.loc[0, 'a'])

    assignments = probe.X.copy()
    assignments['cluster'] = 0
    assert 'almost_empty' not in assignments.columns
    assert pd.isna(assignments.loc[0, 'a'])


def test_plot_loader_keeps_id_columns_out_of_features(tmp_path):
    import clustering_pipeline_visualization as viz
    from clustering_model_export import assignments_csv_path

    data = {
        'Clustering Model': 'K-Means', 'Feature Selection': 'None', 'Scaling Method': 'None',
        'Imputation Algorithm': 'Simple Imputation_mean', 'Dimensionality Reduction': 'None',
    }
    model_dir = viz.clustering_model_output_dir(str(tmp_path), data)
    os.makedirs(model_dir)
    rng = np.random.RandomState(0)
    assignments = pd.DataFrame(rng.normal(size=(17, 2)), columns=['a', 'b'])
    assignments.insert(0, 'final_file_row', [i for i in range(20) if i not in DROPPED])
    assignments.insert(0, 'sample_id', [f'P{i:02d}' for i in range(20) if i not in DROPPED])
    assignments['cluster'] = [0, 1] * 8 + [0]
    assignments.to_csv(assignments_csv_path(model_dir, viz.storage_id_from_row(data)), index=True)

    inputs = viz.load_clustering_plot_inputs(data, str(tmp_path), cache={})
    assert list(inputs['X_raw'].columns) == ['a', 'b']
    assert list(inputs['row_ids'].columns) == ['sample_id', 'final_file_row']
    assert inputs['row_ids']['sample_id'].iloc[4] == 'P05'
