# -*- coding: utf-8 -*-
"""Regression Feature Selection vs Dimensionality Reduction config."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REGRESSION_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _REGRESSION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from regression_config import (  # noqa: E402
    FEATURE_PIPELINE_METHOD_NONE,
    REGRESSION_AND_CLUSTERING_DIM_REDUCTION_METHODS,
    REGRESSION_DIM_REDUCTION_METHODS,
    REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS,
    REGRESSION_FEATURE_PIPELINE_METHODS,
    REGRESSION_FEATURE_SELECTION_METHODS,
    coerce_dr_for_feature_selection,
    filter_regression_dim_reduction_algorithms,
    filter_regression_feature_selection_algorithms,
    filter_regression_fs_dr_pairs,
    format_feature_pipeline,
    is_regression_dim_reduction_method,
    is_regression_feature_selection_method,
    is_valid_fs_dr_pair,
    split_legacy_mixed_feature_algorithms,
)


def test_fs_and_dr_allowlists_are_split():
    assert FEATURE_PIPELINE_METHOD_NONE in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Select K Best' in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Variance Threshold' in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Lasso' in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' not in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Independent Component Analysis' not in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Kernel Principal Component Analysis' not in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Linear Discriminant Analysis' not in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Laplacian Score' not in REGRESSION_FEATURE_SELECTION_METHODS

    assert FEATURE_PIPELINE_METHOD_NONE in REGRESSION_DIM_REDUCTION_METHODS
    assert 'Principal Component Analysis' in REGRESSION_DIM_REDUCTION_METHODS
    assert 'Independent Component Analysis' in REGRESSION_DIM_REDUCTION_METHODS
    assert 'Kernel Principal Component Analysis' in REGRESSION_DIM_REDUCTION_METHODS
    assert 'Select K Best' not in REGRESSION_DIM_REDUCTION_METHODS
    assert 'Variance Threshold' not in REGRESSION_DIM_REDUCTION_METHODS
    assert 'Linear Discriminant Analysis' not in REGRESSION_DIM_REDUCTION_METHODS


def test_kernel_pca_is_regression_and_clustering_dr():
    assert 'Kernel Principal Component Analysis' in REGRESSION_AND_CLUSTERING_DIM_REDUCTION_METHODS
    assert is_regression_dim_reduction_method('Kernel Principal Component Analysis')
    assert not is_regression_feature_selection_method('Kernel Principal Component Analysis')


def test_pipeline_union_covers_fs_and_dr():
    assert set(REGRESSION_FEATURE_PIPELINE_METHODS) == set(
        REGRESSION_FEATURE_SELECTION_METHODS
    ) | set(REGRESSION_DIM_REDUCTION_METHODS)


def test_excluded_covers_lda_clustering_only_and_dr():
    assert 'Linear Discriminant Analysis' in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Correlation Thresholding' in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Feature Agglomeration' in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Laplacian Score' in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS
    overlap = set(REGRESSION_FEATURE_SELECTION_METHODS) & set(
        REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS
    )
    assert not overlap


def test_filter_selection_drops_pca_lda_and_clustering_only():
    incoming = [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Select K Best', {'k': 3}),
        ('Linear Discriminant Analysis', {'n_components': 2}),
        ('Correlation Thresholding', {'threshold': 0.9}),
        ('Kernel Principal Component Analysis', {'kernel': 'rbf'}),
    ]
    filtered = filter_regression_feature_selection_algorithms(incoming)
    assert filtered == [
        ('None', {}),
        ('Select K Best', {'k': 3}),
    ]


def test_filter_dim_reduction_keeps_pca_ica_kpca_drops_fs():
    incoming = [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Independent Component Analysis', {'n_components': 4}),
        ('Kernel Principal Component Analysis', {'kernel': 'rbf', 'n_components': 3}),
        ('Select K Best', {'k': 8}),
        ('Variance Threshold', {}),
    ]
    filtered = filter_regression_dim_reduction_algorithms(incoming)
    assert filtered == [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Independent Component Analysis', {'n_components': 4}),
        ('Kernel Principal Component Analysis', {'kernel': 'rbf', 'n_components': 3}),
    ]


def test_all_fs_dr_pairs_are_legal():
    assert is_valid_fs_dr_pair('Select K Best', 'Principal Component Analysis')
    assert is_valid_fs_dr_pair('Lasso', 'Kernel Principal Component Analysis')
    assert is_valid_fs_dr_pair('None', 'None')
    assert not is_valid_fs_dr_pair('Select K Best', 'Select K Best')
    assert not is_valid_fs_dr_pair('Principal Component Analysis', 'None')
    assert coerce_dr_for_feature_selection(
        'Select K Best', 'Independent Component Analysis',
    ) == 'Independent Component Analysis'


def test_filter_fs_dr_pairs_cartesian_and_empty_defaults_to_none():
    pairs = filter_regression_fs_dr_pairs(
        [
            ('Select K Best', {'k': 8}),
            ('Lasso', {'max_features': 5}),
        ],
        [
            ('None', {}),
            ('Principal Component Analysis', {'n_components': 5}),
            ('Kernel Principal Component Analysis', {'kernel': 'rbf'}),
        ],
    )
    rendered = {(fs, dr) for (fs, _fs_p), (dr, _dr_p) in pairs}
    assert rendered == {
        ('Select K Best', 'None'),
        ('Select K Best', 'Principal Component Analysis'),
        ('Select K Best', 'Kernel Principal Component Analysis'),
        ('Lasso', 'None'),
        ('Lasso', 'Principal Component Analysis'),
        ('Lasso', 'Kernel Principal Component Analysis'),
    }

    empty = filter_regression_fs_dr_pairs([], [])
    assert empty == [
        ((FEATURE_PIPELINE_METHOD_NONE, {}), (FEATURE_PIPELINE_METHOD_NONE, {})),
    ]


def test_split_legacy_mixed_feature_algorithms():
    fs, dr = split_legacy_mixed_feature_algorithms([
        ('Variance Threshold', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Select K Best', {'k': 8}),
        ('Kernel Principal Component Analysis', {'kernel': 'poly'}),
        ('Linear Discriminant Analysis', {}),
        ('None', {}),
    ])
    assert [m for m, _ in fs] == ['Variance Threshold', 'Select K Best', 'None']
    assert [m for m, _ in dr] == [
        'Principal Component Analysis',
        'Kernel Principal Component Analysis',
    ]


def test_format_feature_pipeline_order_string():
    assert format_feature_pipeline(
        'Select K Best',
        {'k': 8},
        'Principal Component Analysis',
        {'n_components': 5},
    ) == 'Raw → Select K Best(8) → Principal Component Analysis(5)'
    assert format_feature_pipeline(
        'None',
        {},
        'Kernel Principal Component Analysis',
        {'kernel': 'rbf', 'n_components': 4},
    ) == 'Raw → None → Kernel Principal Component Analysis(4,rbf)'
    assert format_feature_pipeline(
        'Lasso',
        {'max_features': 6},
        'Principal Component Analysis',
        {'pca_n_components_mode': 'variance', 'n_components': 0.95},
    ) == 'Raw → Lasso(6) → Principal Component Analysis(0.95 var)'
    assert format_feature_pipeline('None', {}, 'None', {}) == 'Raw → None → None'
