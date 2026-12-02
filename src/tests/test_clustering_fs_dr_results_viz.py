# -*- coding: utf-8 -*-
"""Clustering results normalize FS/DR + effective component method."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import (  # noqa: E402
    clustering_component_space_kind,
    clustering_effective_component_method,
)
from clustering_results_format import (  # noqa: E402
    clustering_configuration_params_for_row,
    normalize_clustering_result_row,
)


def test_normalize_legacy_pca_in_feature_selection():
    row = normalize_clustering_result_row({
        'Clustering Model': 'K-Means',
        'Feature Selection': 'Principal Component Analysis',
        'Imputation Algorithm': 'mean',
        'Scaling Method': 'Standard Scaler',
    })
    assert row['Feature Selection'] == 'None'
    assert row['Dimensionality Reduction'] == 'Principal Component Analysis'
    assert 'Feature Pipeline' in row
    assert 'Principal Component Analysis' in row['Feature Pipeline']


def test_normalize_keeps_explicit_fs_dr():
    row = normalize_clustering_result_row({
        'Feature Selection': 'Correlation Thresholding',
        'Dimensionality Reduction': 'Independent Component Analysis',
    })
    assert row['Feature Selection'] == 'Correlation Thresholding'
    assert row['Dimensionality Reduction'] == 'Independent Component Analysis'


def test_configuration_params_include_dr_and_pipeline():
    params = dict(clustering_configuration_params_for_row({
        'Clustering Model': 'DBSCAN',
        'Feature Selection': 'Laplacian Score',
        'Dimensionality Reduction': 'None',
    }))
    assert 'Dimensionality Reduction' in params
    assert 'Feature Pipeline' in params


def test_effective_component_method_prefers_dr():
    assert clustering_effective_component_method(
        'Variance Threshold', 'Principal Component Analysis',
    ) == 'Principal Component Analysis'
    assert clustering_component_space_kind(
        clustering_effective_component_method('Variance Threshold', 'None')
    ) == 'features'
    assert clustering_component_space_kind(
        clustering_effective_component_method('None', 'Independent Component Analysis')
    ) == 'ica'
    assert clustering_component_space_kind(
        clustering_effective_component_method('None', 'Kernel Principal Component Analysis')
    ) == 'kpca'
