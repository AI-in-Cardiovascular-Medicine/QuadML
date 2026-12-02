# -*- coding: utf-8 -*-
"""Classification search FS x DR combination expansion."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from classification.search_classification import (  # noqa: E402
    resolve_classification_fs_dr_algorithms,
)
from shared.results.abbreviations import (  # noqa: E402
    pipeline_row_from_search_combo,
    safe_pipeline_filename_stem,
)
from shared.search.search_progress import combination_label_from_combo  # noqa: E402


def test_resolve_mixed_fs_list_splits_to_sequential_product():
    fs, dr = resolve_classification_fs_dr_algorithms([
        ('Select K Best', {'k': 8}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('None', {}),
        ('Linear Discriminant Analysis', {'n_components': 1}),
    ])
    assert [m for m, _ in fs] == ['Select K Best', 'None']
    assert [m for m, _ in dr] == [
        'Principal Component Analysis',
        'Linear Discriminant Analysis',
    ]


def test_resolve_explicit_dr_list_ignores_pca_in_fs():
    fs, dr = resolve_classification_fs_dr_algorithms(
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
    fs, dr = resolve_classification_fs_dr_algorithms([])
    assert fs == [('None', {})]
    assert dr == [('None', {})]


def test_resolve_explicit_empty_dr_means_none_only():
    fs, dr = resolve_classification_fs_dr_algorithms(
        [('Select K Best', {'k': 5})],
        dimensionality_reduction_algorithms=[],
    )
    assert [m for m, _ in fs] == ['Select K Best']
    assert dr == [('None', {})]


def test_storage_id_includes_dr_when_not_none():
    without = safe_pipeline_filename_stem(
        pipeline_row_from_search_combo(
            'classification',
            'Logistic Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'mean',
            dimensionality_reduction='None',
        ),
        'classification',
    )
    with_dr = safe_pipeline_filename_stem(
        pipeline_row_from_search_combo(
            'classification',
            'Logistic Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'mean',
            dimensionality_reduction='Principal Component Analysis',
        ),
        'classification',
    )
    with_kpca = safe_pipeline_filename_stem(
        pipeline_row_from_search_combo(
            'classification',
            'Logistic Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'mean',
            dimensionality_reduction='Kernel Principal Component Analysis',
        ),
        'classification',
    )
    with_lda = safe_pipeline_filename_stem(
        pipeline_row_from_search_combo(
            'classification',
            'Logistic Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'mean',
            dimensionality_reduction='Linear Discriminant Analysis',
        ),
        'classification',
    )
    assert without != with_dr
    assert with_dr != with_kpca
    assert with_dr != with_lda
    assert 'PCA' in with_dr
    assert 'KPCA' in with_kpca
    assert 'LDA' in with_lda
    assert without.endswith('_SKB_None_LR') or '_SKB_None_LR' in without


def test_cartesian_product_counts_fs_times_dr():
    fs, dr = resolve_classification_fs_dr_algorithms(
        [('Select K Best', {}), ('Variance Threshold', {})],
        dimensionality_reduction_algorithms=[
            ('None', {}),
            ('Principal Component Analysis', {}),
            ('Kernel Principal Component Analysis', {}),
            ('Linear Discriminant Analysis', {}),
        ],
    )
    assert len(fs) == 2
    assert len(dr) == 4
    pairs = [(a, b) for a, _ in fs for b, _ in dr]
    assert len(pairs) == 8
    assert ('Select K Best', 'Kernel Principal Component Analysis') in pairs
    assert ('Select K Best', 'Linear Discriminant Analysis') in pairs


def test_progress_label_unpacks_classification_seven_tuple():
    label = combination_label_from_combo(
        'classification',
        (
            'mean',
            'Simple Imputation',
            'Standard Scaler',
            'Select K Best',
            'Principal Component Analysis',
            'Logistic Regression',
            object(),
        ),
    )
    assert 'Principal Component Analysis' in label or 'PCA' in label
    assert 'Logistic Regression' in label or 'LR' in label
    assert 'Select K Best' in label


def test_progress_label_unpacks_clustering_seven_tuple():
    label = combination_label_from_combo(
        'clustering',
        (
            'mean',
            'Simple Imputation',
            'Standard Scaler',
            'None',
            'None',
            'Spectral Clustering',
            object(),
        ),
    )
    assert 'Spectral Clustering' in label
    assert 'Clustering Model: None' not in label


def test_survival_six_tuple_progress_label_unchanged():
    label = combination_label_from_combo(
        'survival',
        (
            'mean',
            'Simple Imputation',
            'Standard Scaler',
            'Select K Best',
            'CoxPH',
            object(),
        ),
    )
    assert 'CoxPH' in label
    assert 'Principal Component Analysis' not in label
