# -*- coding: utf-8 -*-
"""Classification Feature Selection vs Dimensionality Reduction config."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLASSIFICATION_DIR = os.path.join(_CODE_DIR, 'classification')
for _path in (_CODE_DIR, _CLASSIFICATION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classification_config import (  # noqa: E402
    CLASSIFICATION_DIM_REDUCTION_METHODS,
    CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS,
    CLASSIFICATION_FEATURE_PIPELINE_METHODS,
    CLASSIFICATION_FEATURE_SELECTION_METHODS,
    CLASSIFICATION_ONLY_DIM_REDUCTION_METHODS,
    FEATURE_PIPELINE_METHOD_NONE,
    coerce_dr_for_feature_selection,
    filter_classification_dim_reduction_algorithms,
    filter_classification_feature_selection_algorithms,
    filter_classification_fs_dr_pairs,
    format_feature_pipeline,
    is_classification_dim_reduction_method,
    is_classification_feature_selection_method,
    is_valid_fs_dr_pair,
    split_legacy_mixed_feature_algorithms,
)


def test_fs_and_dr_allowlists_are_split():
    assert FEATURE_PIPELINE_METHOD_NONE in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Select K Best' in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Variance Threshold' in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Lasso' in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' not in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Independent Component Analysis' not in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Kernel Principal Component Analysis' not in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Linear Discriminant Analysis' not in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Laplacian Score' not in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Correlation Thresholding' not in CLASSIFICATION_FEATURE_SELECTION_METHODS

    assert FEATURE_PIPELINE_METHOD_NONE in CLASSIFICATION_DIM_REDUCTION_METHODS
    assert 'Principal Component Analysis' in CLASSIFICATION_DIM_REDUCTION_METHODS
    assert 'Independent Component Analysis' in CLASSIFICATION_DIM_REDUCTION_METHODS
    assert 'Kernel Principal Component Analysis' in CLASSIFICATION_DIM_REDUCTION_METHODS
    assert 'Linear Discriminant Analysis' in CLASSIFICATION_DIM_REDUCTION_METHODS
    assert 'Select K Best' not in CLASSIFICATION_DIM_REDUCTION_METHODS
    assert 'Variance Threshold' not in CLASSIFICATION_DIM_REDUCTION_METHODS


def test_kernel_pca_is_classification_dr():
    assert is_classification_dim_reduction_method('Kernel Principal Component Analysis')
    assert not is_classification_feature_selection_method(
        'Kernel Principal Component Analysis',
    )
    assert 'Kernel Principal Component Analysis' not in CLASSIFICATION_ONLY_DIM_REDUCTION_METHODS


def test_lda_is_classification_only_dr():
    assert is_classification_dim_reduction_method('Linear Discriminant Analysis')
    assert not is_classification_feature_selection_method('Linear Discriminant Analysis')
    assert 'Linear Discriminant Analysis' in CLASSIFICATION_ONLY_DIM_REDUCTION_METHODS


def test_pipeline_union_covers_fs_and_dr():
    assert set(CLASSIFICATION_FEATURE_PIPELINE_METHODS) == set(
        CLASSIFICATION_FEATURE_SELECTION_METHODS
    ) | set(CLASSIFICATION_DIM_REDUCTION_METHODS)


def test_excluded_covers_dr_and_clustering_only():
    assert 'Linear Discriminant Analysis' in CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' in CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Independent Component Analysis' in CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Kernel Principal Component Analysis' in CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Correlation Thresholding' in CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Feature Agglomeration' in CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert 'Laplacian Score' in CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    overlap = set(CLASSIFICATION_FEATURE_SELECTION_METHODS) & set(
        CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS
    )
    assert not overlap


def test_filter_selection_drops_pca_lda_kpca_and_clustering_only():
    incoming = [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Select K Best', {'k': 3}),
        ('Linear Discriminant Analysis', {'n_components': 2}),
        ('Correlation Thresholding', {'threshold': 0.9}),
        ('Kernel Principal Component Analysis', {'kernel': 'rbf'}),
    ]
    filtered = filter_classification_feature_selection_algorithms(incoming)
    assert filtered == [
        ('None', {}),
        ('Select K Best', {'k': 3}),
    ]


def test_filter_dim_reduction_keeps_pca_ica_kpca_lda_drops_fs():
    incoming = [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Independent Component Analysis', {'n_components': 4}),
        ('Kernel Principal Component Analysis', {'kernel': 'rbf', 'n_components': 3}),
        ('Linear Discriminant Analysis', {'n_components': 1}),
        ('Select K Best', {'k': 8}),
        ('Variance Threshold', {}),
    ]
    filtered = filter_classification_dim_reduction_algorithms(incoming)
    assert filtered == [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Independent Component Analysis', {'n_components': 4}),
        ('Kernel Principal Component Analysis', {'kernel': 'rbf', 'n_components': 3}),
        ('Linear Discriminant Analysis', {'n_components': 1}),
    ]


def test_all_fs_dr_pairs_are_legal():
    assert is_valid_fs_dr_pair('Select K Best', 'Principal Component Analysis')
    assert is_valid_fs_dr_pair('Lasso', 'Kernel Principal Component Analysis')
    assert is_valid_fs_dr_pair('None', 'Linear Discriminant Analysis')
    assert is_valid_fs_dr_pair('None', 'None')
    assert not is_valid_fs_dr_pair('Select K Best', 'Select K Best')
    assert not is_valid_fs_dr_pair('Principal Component Analysis', 'None')
    assert not is_valid_fs_dr_pair('Linear Discriminant Analysis', 'None')
    assert coerce_dr_for_feature_selection(
        'Select K Best', 'Independent Component Analysis',
    ) == 'Independent Component Analysis'


def test_filter_fs_dr_pairs_cartesian_and_empty_defaults_to_none():
    pairs = filter_classification_fs_dr_pairs(
        [
            ('Select K Best', {'k': 8}),
            ('Lasso', {'max_features': 5}),
        ],
        [
            ('None', {}),
            ('Principal Component Analysis', {'n_components': 5}),
            ('Kernel Principal Component Analysis', {'kernel': 'rbf'}),
            ('Linear Discriminant Analysis', {'n_components': 1}),
        ],
    )
    rendered = {(fs, dr) for (fs, _fs_p), (dr, _dr_p) in pairs}
    assert rendered == {
        ('Select K Best', 'None'),
        ('Select K Best', 'Principal Component Analysis'),
        ('Select K Best', 'Kernel Principal Component Analysis'),
        ('Select K Best', 'Linear Discriminant Analysis'),
        ('Lasso', 'None'),
        ('Lasso', 'Principal Component Analysis'),
        ('Lasso', 'Kernel Principal Component Analysis'),
        ('Lasso', 'Linear Discriminant Analysis'),
    }

    empty = filter_classification_fs_dr_pairs([], [])
    assert empty == [
        ((FEATURE_PIPELINE_METHOD_NONE, {}), (FEATURE_PIPELINE_METHOD_NONE, {})),
    ]


def test_split_legacy_mixed_feature_algorithms():
    fs, dr = split_legacy_mixed_feature_algorithms([
        ('Variance Threshold', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Select K Best', {'k': 8}),
        ('Kernel Principal Component Analysis', {'kernel': 'poly'}),
        ('Linear Discriminant Analysis', {'n_components': 1}),
        ('Independent Component Analysis', {'n_components': 3}),
        ('None', {}),
    ])
    assert [m for m, _ in fs] == ['Variance Threshold', 'Select K Best', 'None']
    assert [m for m, _ in dr] == [
        'Principal Component Analysis',
        'Kernel Principal Component Analysis',
        'Linear Discriminant Analysis',
        'Independent Component Analysis',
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
        'Linear Discriminant Analysis',
        {'n_components': 1},
    ) == 'Raw → Lasso(6) → Linear Discriminant Analysis(1)'
    assert format_feature_pipeline(
        'Select K Best',
        {'k': 8},
        'Principal Component Analysis',
        {'pca_n_components_mode': 'variance', 'n_components': 0.95},
    ) == 'Raw → Select K Best(8) → Principal Component Analysis(0.95 var)'
    assert format_feature_pipeline('None', {}, 'None', {}) == 'Raw → None → None'
