# -*- coding: utf-8 -*-
"""Regression search FS x DR combination expansion."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REGRESSION_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _REGRESSION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.results.abbreviations import (  # noqa: E402
    pipeline_row_from_search_combo,
    safe_pipeline_filename_stem,
)
from search_regression import resolve_regression_fs_dr_algorithms  # noqa: E402


def test_resolve_mixed_fs_list_splits_to_sequential_product():
    fs, dr = resolve_regression_fs_dr_algorithms([
        ('Select K Best', {'k': 8}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('None', {}),
    ])
    assert [m for m, _ in fs] == ['Select K Best', 'None']
    assert [m for m, _ in dr] == ['Principal Component Analysis']


def test_resolve_explicit_dr_list_ignores_pca_in_fs():
    fs, dr = resolve_regression_fs_dr_algorithms(
        [
            ('Lasso', {'max_features': 6}),
            ('Principal Component Analysis', {'n_components': 3}),
        ],
        dimensionality_reduction_algorithms=[
            ('None', {}),
            ('Kernel Principal Component Analysis', {'kernel': 'rbf'}),
        ],
    )
    assert [m for m, _ in fs] == ['Lasso']
    assert [m for m, _ in dr] == [
        'None',
        'Kernel Principal Component Analysis',
    ]


def test_resolve_defaults_none_when_empty():
    fs, dr = resolve_regression_fs_dr_algorithms([])
    assert fs == [('None', {})]
    assert dr == [('None', {})]


def test_resolve_explicit_empty_dr_means_none_only():
    fs, dr = resolve_regression_fs_dr_algorithms(
        [('Select K Best', {'k': 5})],
        dimensionality_reduction_algorithms=[],
    )
    assert [m for m, _ in fs] == ['Select K Best']
    assert dr == [('None', {})]


def test_storage_id_includes_dr_when_not_none():
    without = safe_pipeline_filename_stem(
        pipeline_row_from_search_combo(
            'regression',
            'Ridge Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'mean',
            dimensionality_reduction='None',
        ),
        'regression',
    )
    with_dr = safe_pipeline_filename_stem(
        pipeline_row_from_search_combo(
            'regression',
            'Ridge Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'mean',
            dimensionality_reduction='Principal Component Analysis',
        ),
        'regression',
    )
    with_kpca = safe_pipeline_filename_stem(
        pipeline_row_from_search_combo(
            'regression',
            'Ridge Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'mean',
            dimensionality_reduction='Kernel Principal Component Analysis',
        ),
        'regression',
    )
    assert without != with_dr
    assert with_dr != with_kpca
    assert 'PCA' in with_dr
    assert 'KPCA' in with_kpca
    assert without.count('None') >= 1


def test_cartesian_product_counts_fs_times_dr():
    fs, dr = resolve_regression_fs_dr_algorithms(
        [('Select K Best', {}), ('Variance Threshold', {})],
        dimensionality_reduction_algorithms=[
            ('None', {}),
            ('Principal Component Analysis', {}),
            ('Independent Component Analysis', {}),
        ],
    )
    assert len(fs) == 2
    assert len(dr) == 3
    pairs = [(a, b) for a, _ in fs for b, _ in dr]
    assert len(pairs) == 6
    assert ('Select K Best', 'Kernel Principal Component Analysis') not in pairs
    assert ('Select K Best', 'Principal Component Analysis') in pairs
