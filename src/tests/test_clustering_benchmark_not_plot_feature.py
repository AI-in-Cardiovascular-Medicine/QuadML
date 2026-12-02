# -*- coding: utf-8 -*-
"""The benchmark (ground-truth) column stays in assignments.csv but never becomes a
plot feature; real features with label-like names (e.g. 'time') stay."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'clustering'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from clustering.clustering_pipeline_visualization import (  # noqa: E402
    _sample_heatmap_feature_frame,
    benchmark_columns_to_exclude,
    load_clustering_plot_inputs,
)


def test_search_records_benchmark_and_plots_exclude_it(tmp_path):
    from clustering.search_clustering import main_search

    rng = np.random.RandomState(0)
    centers = np.repeat([[0, 0], [6, 6], [0, 6]], 30, axis=0)
    df = pd.DataFrame(centers + rng.normal(size=(90, 2)), columns=['a', 'b'])
    df['time'] = rng.uniform(1, 100, 90)  # a real feature with a label-like name
    df['subtype'] = np.repeat([1, 2, 3], 30)  # numeric benchmark with an arbitrary name
    df.to_csv(tmp_path / 'final_file.csv', index=False)
    main_search(
        output_folder=str(tmp_path), imputation_methods=[('mean', 'Simple Imputation', {})],
        scaling_methods=[('Standard Scaler', {})], feature_selection_algorithms=[('None', {})],
        dimensionality_reduction_algorithms=[('None', {})], clustering_models_to_use={'K-Means': {}},
        ground_truth_column='subtype', search_budget_profile='Fast', random_search_n_iter=2,
        global_cluster_count_config={'mode': 'fixed', 'fixed_value': 3},
    )
    row = pd.read_csv(tmp_path / 'Final_Results.csv').iloc[0].to_dict()
    assert row['Benchmark Column'] == 'subtype'
    inputs = load_clustering_plot_inputs(row, str(tmp_path), cache={})
    assert 'subtype' not in inputs['X_raw'].columns
    assert {'a', 'b', 'time'} <= set(inputs['X_raw'].columns)
    import clustering_pipeline_visualization as viz
    from clustering_model_export import assignments_csv_path

    model_dir = viz.clustering_model_output_dir(str(tmp_path), row)
    assignments = pd.read_csv(assignments_csv_path(model_dir, viz.storage_id_from_row(row)), index_col=0)
    assert 'subtype' in assignments.columns


def test_heatmap_keeps_real_features_with_label_like_names():
    X = pd.DataFrame({'time': [1.0, 2.0, 3.0], 'status': [0.0, 1.0, 0.0], 'id': [5.0, 6.0, 7.0], 'cluster': [0, 1, 0]})
    assert list(_sample_heatmap_feature_frame(X).columns) == ['time', 'status', 'id']


def test_older_results_fallback_only_when_a_benchmark_was_used():
    cols = ['a', 'label', 'time']
    assert benchmark_columns_to_exclude({'Adjusted Rand Index': 0.8}, cols) == ['label']
    assert benchmark_columns_to_exclude({'Adjusted Rand Index': float('nan')}, cols) == []
    assert benchmark_columns_to_exclude({}, cols) == []
    assert benchmark_columns_to_exclude({'Benchmark Column': 'time', 'Adjusted Rand Index': 0.8}, cols) == ['time']


def test_clustering_config_describes_the_search_actually_run(tmp_path):
    # No Random Search n_iter / registry distributions that the search never used.
    import json

    from clustering.search_clustering import main_search

    rng = np.random.RandomState(1)
    df = pd.DataFrame(rng.normal(size=(60, 2)), columns=['a', 'b'])
    df.to_csv(tmp_path / 'final_file.csv', index=False)
    main_search(
        output_folder=str(tmp_path), imputation_methods=[('mean', 'Simple Imputation', {})],
        scaling_methods=[('Standard Scaler', {})], feature_selection_algorithms=[('None', {})],
        dimensionality_reduction_algorithms=[('None', {})], clustering_models_to_use={'DBSCAN': {}},
        search_budget_profile='Fast', random_search_n_iter=2,
    )
    config = json.loads((tmp_path / 'clustering_config.json').read_text())
    assert 'param_distributions' not in config and 'random_search_n_iter' not in config
    assert config['search_budget_profile'] == 'Fast'
    assert any('k-distance knee' in note for note in config['search_notes'])
