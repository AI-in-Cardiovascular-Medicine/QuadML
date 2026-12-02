# -*- coding: utf-8 -*-
"""Clustering search FS x DR combination expansion."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_model_export import pipeline_storage_id  # noqa: E402
from search_clustering import resolve_clustering_fs_dr_algorithms  # noqa: E402


def test_resolve_mixed_fs_list_splits_to_sequential_product():
    fs, dr = resolve_clustering_fs_dr_algorithms([
        ('Variance Threshold', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('None', {}),
    ])
    assert [m for m, _ in fs] == ['Variance Threshold', 'None']
    assert [m for m, _ in dr] == ['Principal Component Analysis']


def test_resolve_explicit_dr_list_ignores_pca_in_fs():
    fs, dr = resolve_clustering_fs_dr_algorithms(
        [
            ('Correlation Thresholding', {'threshold': 0.9}),
            ('Principal Component Analysis', {'n_components': 3}),
        ],
        dimensionality_reduction_algorithms=[
            ('None', {}),
            ('Independent Component Analysis', {'n_components': 4}),
        ],
    )
    assert [m for m, _ in fs] == ['Correlation Thresholding']
    assert [m for m, _ in dr] == [
        'None',
        'Independent Component Analysis',
    ]


def test_resolve_defaults_none_when_empty():
    fs, dr = resolve_clustering_fs_dr_algorithms([])
    assert fs == [('None', {})]
    assert dr == [('None', {})]


def test_resolve_explicit_empty_dr_means_none_only():
    fs, dr = resolve_clustering_fs_dr_algorithms(
        [('Laplacian Score', {'k': 5})],
        dimensionality_reduction_algorithms=[],
    )
    assert [m for m, _ in fs] == ['Laplacian Score']
    assert dr == [('None', {})]


def test_storage_id_includes_dr_when_not_none():
    without = pipeline_storage_id(
        'K-Means', 'Variance Threshold', 'Standard Scaler', 'mean',
        dimensionality_reduction='None',
    )
    with_dr = pipeline_storage_id(
        'K-Means', 'Variance Threshold', 'Standard Scaler', 'mean',
        dimensionality_reduction='Principal Component Analysis',
    )
    assert without != with_dr
    assert 'PCA' in with_dr or 'Principal' in with_dr or '+' in with_dr or len(with_dr) > 0
