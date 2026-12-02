# -*- coding: utf-8 -*-
"""Benchmark label column support for clustering evaluation metrics."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLUST_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUST_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_metrics import compute_external_metrics  # noqa: E402
from clustering_config import (  # noqa: E402
    CLUSTERING_BENCHMARK_NONE_OPTION,
    format_applicable_metrics,
    normalize_ground_truth_column,
)
from search_clustering import (  # noqa: E402
    build_feature_matrix,
    resolve_ground_truth_column,
)


def test_normalize_ground_truth_column():
    assert normalize_ground_truth_column('class') == 'class'
    assert normalize_ground_truth_column('  species  ') == 'species'
    assert normalize_ground_truth_column(None) is None
    assert normalize_ground_truth_column('None') is None
    assert normalize_ground_truth_column('(None)') is None
    assert normalize_ground_truth_column('') is None


def test_build_feature_matrix_excludes_benchmark_column():
    df = pd.DataFrame({
        'f1': [1.0, 2.0, 3.0],
        'f2': [4.0, 5.0, 6.0],
        'label': [0, 1, 0],
    })
    X = build_feature_matrix(df, exclude_columns=['label'])
    assert 'label' not in X.columns
    assert list(X.columns) == ['f1', 'f2']


def test_resolve_ground_truth_column():
    df = pd.DataFrame({'a': [1, 2], 'label': ['x', 'y']})
    col, y = resolve_ground_truth_column(df, 'label')
    assert col == 'label'
    assert list(y) == ['x', 'y']
    col2, y2 = resolve_ground_truth_column(df, None)
    assert col2 is None
    assert y2 is None


def test_compute_external_metrics_perfect_match():
    y_true = [0, 0, 1, 1, 2, 2]
    labels = [10, 10, 20, 20, 30, 30]
    metrics = compute_external_metrics(y_true, labels)
    assert metrics['Adjusted Rand Index'] == 1.0
    assert metrics['Normalized Mutual Information'] == 1.0


def test_compute_external_metrics_categorical_strings():
    y_true = ['cat', 'cat', 'dog', 'dog']
    labels = [0, 0, 1, 1]
    metrics = compute_external_metrics(y_true, labels)
    assert metrics['Adjusted Rand Index'] == 1.0
    assert metrics['Normalized Mutual Information'] == 1.0
    assert metrics['Fowlkes-Mallows Index'] == 1.0


def test_compute_external_metrics_fowlkes_mallows_partial_agreement():
    y_true = [0, 0, 0, 1, 1, 1]
    labels = [0, 1, 0, 1, 0, 1]
    metrics = compute_external_metrics(y_true, labels)
    assert 0.0 < metrics['Fowlkes-Mallows Index'] < 1.0


def test_compute_external_metrics_ignores_missing_labels():
    y_true = [0, None, 1, 1]
    labels = [0, 1, 1, 1]
    metrics = compute_external_metrics(y_true, labels)
    assert metrics['Adjusted Rand Index'] == 1.0


def test_clustering_benchmark_none_option_normalized():
    assert CLUSTERING_BENCHMARK_NONE_OPTION == '(None)'
    assert normalize_ground_truth_column(CLUSTERING_BENCHMARK_NONE_OPTION) is None


def test_format_applicable_metrics_includes_benchmark_suffix():
    base = format_applicable_metrics('K-Means')
    with_benchmark = format_applicable_metrics('K-Means', include_external=True)
    assert 'Benchmark: ARI, NMI, FM' in with_benchmark
    assert with_benchmark.startswith(base.split(' | ')[0])
