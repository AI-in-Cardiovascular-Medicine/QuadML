# -*- coding: utf-8 -*-
"""GMM (selected by BIC) does not search imputer/scaler variants; other models do."""
import os
import sys

import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering'), os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import search_clustering as sc  # noqa: E402


@pytest.mark.parametrize('scaling, key', [
    ('Quantile Transformer', 'scaling_method__output_distribution'),
    ('Normalizer', 'scaling_method__norm'),
])
def test_gmm_keeps_scaler_defaults(scaling, key):
    assert key not in sc.clustering_preprocessing_grid('Gaussian Mixture Model', 'Simple Imputation', scaling)
    assert key in sc.clustering_preprocessing_grid('K-Means', 'Simple Imputation', scaling)


@pytest.mark.parametrize('impute, key', [
    ('K-Nearest Neighbors Imputation', 'imputation_method__n_neighbors'),
    ('K-Nearest Neighbors Imputation', 'imputation_method__weights'),
    ('Iterative Imputation', 'imputation_method__max_iter'),
    ('Matrix Completion', 'imputation_method__max_iters'),
])
def test_gmm_keeps_imputer_defaults(impute, key):
    assert key not in sc.clustering_preprocessing_grid(
        'Gaussian Mixture Model', impute, 'Quantile Transformer',
    )
    assert key in sc.clustering_preprocessing_grid('K-Means', impute, 'Quantile Transformer')
