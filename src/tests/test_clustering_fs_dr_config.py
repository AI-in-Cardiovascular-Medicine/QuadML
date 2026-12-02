# -*- coding: utf-8 -*-
"""Clustering Feature Selection vs Dimensionality Reduction config."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_config import (  # noqa: E402
    CLUSTERING_DIM_REDUCTION_METHODS,
    CLUSTERING_FEATURE_PIPELINE_METHODS,
    CLUSTERING_FEATURE_SELECTION_METHODS,
    CLUSTERING_UNSUPERVISED_FEATURE_METHODS,
    coerce_dr_for_feature_selection,
    dimensionality_reduction_forced_none,
    filter_clustering_dim_reduction_algorithms,
    filter_clustering_feature_selection_algorithms,
    filter_clustering_fs_dr_pairs,
    format_feature_pipeline,
    is_laplacian_feature_selection,
    is_valid_fs_dr_pair,
)


def test_fs_and_dr_allowlists_are_split():
    assert 'None' in CLUSTERING_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' not in CLUSTERING_FEATURE_SELECTION_METHODS
    assert 'Independent Component Analysis' not in CLUSTERING_FEATURE_SELECTION_METHODS
    assert 'Laplacian Score' in CLUSTERING_FEATURE_SELECTION_METHODS

    assert 'None' in CLUSTERING_DIM_REDUCTION_METHODS
    assert 'Principal Component Analysis' in CLUSTERING_DIM_REDUCTION_METHODS
    assert 'Independent Component Analysis' in CLUSTERING_DIM_REDUCTION_METHODS
    assert 'Kernel Principal Component Analysis' in CLUSTERING_DIM_REDUCTION_METHODS
    assert 'Laplacian Score' not in CLUSTERING_DIM_REDUCTION_METHODS
    assert 'Variance Threshold' not in CLUSTERING_DIM_REDUCTION_METHODS


def test_pipeline_union_covers_fs_and_dr():
    assert set(CLUSTERING_FEATURE_PIPELINE_METHODS) == set(
        CLUSTERING_FEATURE_SELECTION_METHODS
    ) | set(CLUSTERING_DIM_REDUCTION_METHODS)
    assert CLUSTERING_UNSUPERVISED_FEATURE_METHODS == frozenset(
        CLUSTERING_FEATURE_PIPELINE_METHODS
    )


def test_filter_selection_drops_pca():
    incoming = [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Select K Best', {'k': 3}),
        ('Correlation Thresholding', {'threshold': 0.9}),
    ]
    filtered = filter_clustering_feature_selection_algorithms(incoming)
    assert filtered == [
        ('None', {}),
        ('Correlation Thresholding', {'threshold': 0.9}),
    ]


def test_filter_dim_reduction_keeps_pca_drops_fs():
    incoming = [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
        ('Variance Threshold', {}),
    ]
    filtered = filter_clustering_dim_reduction_algorithms(incoming)
    assert filtered == [
        ('None', {}),
        ('Principal Component Analysis', {'n_components': 5}),
    ]


def test_laplacian_forces_dr_none():
    assert is_laplacian_feature_selection('Laplacian Score')
    assert dimensionality_reduction_forced_none('Laplacian Score')
    assert not is_valid_fs_dr_pair('Laplacian Score', 'Principal Component Analysis')
    assert not is_valid_fs_dr_pair('Laplacian Score', 'Kernel Principal Component Analysis')
    assert is_valid_fs_dr_pair('Laplacian Score', 'None')
    assert is_valid_fs_dr_pair('Correlation Thresholding', 'Principal Component Analysis')
    assert is_valid_fs_dr_pair('Correlation Thresholding', 'Kernel Principal Component Analysis')
    assert coerce_dr_for_feature_selection(
        'Laplacian Score', 'Independent Component Analysis',
    ) == 'None'


def test_variance_and_laplacian_with_none_and_pca_yield_three_pairs():
    """Laplacian must not wipe DR for the other selectors in the same run."""
    from types import SimpleNamespace

    from shared.gui.feature_selection_gui import FeatureSelectionGUI

    class _Toggle:
        def __init__(self, checked=False):
            self._checked = bool(checked)

        def isChecked(self):
            return self._checked

    checked = {
        'Variance Threshold',
        'Laplacian Score',
        'Principal Component Analysis',
    }
    parent = SimpleNamespace(
        current_mode='clustering',
        feature_method_checkboxes={
            name: _Toggle(name in checked)
            for name in (
                'Variance Threshold',
                'Laplacian Score',
                'Principal Component Analysis',
                'Independent Component Analysis',
                'Kernel Principal Component Analysis',
            )
        },
        feature_selection_configs={},
    )
    gui = FeatureSelectionGUI(parent)
    gui.clustering_dr_none_checkbox = _Toggle(True)

    fs = gui.get_feature_selection_config()
    dr = gui.get_dimensionality_reduction_config()
    assert [name for name, _ in fs] == ['Variance Threshold', 'Laplacian Score']
    assert [name for name, _ in dr] == ['None', 'Principal Component Analysis']

    pairs = filter_clustering_fs_dr_pairs(fs, dr)
    rendered = {(fs_method, dr_method) for (fs_method, _), (dr_method, _) in pairs}
    assert rendered == {
        ('Variance Threshold', 'None'),
        ('Variance Threshold', 'Principal Component Analysis'),
        ('Laplacian Score', 'None'),
    }
    assert len(pairs) == 3


def test_select_all_names_are_selection_only_in_clustering():
    """FS Select All must not include PCA/ICA/KPCA DR cards."""
    from types import SimpleNamespace

    from shared.gui.feature_selection_gui import FeatureSelectionGUI

    parent = SimpleNamespace(
        current_mode='clustering',
        feature_method_checkboxes={},
        feature_selection_configs={},
        # Deliberately DR-inclusive (legacy main_window list); Select All must ignore it.
        CLUSTERING_FEATURE_SELECTION_METHODS=CLUSTERING_FEATURE_PIPELINE_METHODS,
        CLUSTERING_FEATURE_SELECTION_ONLY_METHODS=CLUSTERING_FEATURE_SELECTION_METHODS,
    )
    gui = FeatureSelectionGUI(parent)
    names = gui._feature_select_all_names_for_mode()
    assert 'Principal Component Analysis' not in names
    assert 'Independent Component Analysis' not in names
    assert 'Kernel Principal Component Analysis' not in names
    assert 'None' in names
    assert set(names) <= set(CLUSTERING_FEATURE_SELECTION_METHODS)
    assert 'Variance Threshold' in names
    assert 'Laplacian Score' in names


def test_filter_fs_dr_pairs_skips_laplacian_with_pca():
    pairs = filter_clustering_fs_dr_pairs(
        [
            ('Correlation Thresholding', {'threshold': 0.95}),
            ('Laplacian Score', {'k': 5}),
        ],
        [
            ('None', {}),
            ('Principal Component Analysis', {'n_components': 5}),
        ],
    )
    rendered = {
        (fs, dr): (fs_p, dr_p)
        for (fs, fs_p), (dr, dr_p) in pairs
    }
    assert ('Correlation Thresholding', 'None') in rendered
    assert ('Correlation Thresholding', 'Principal Component Analysis') in rendered
    assert ('Laplacian Score', 'None') in rendered
    assert ('Laplacian Score', 'Principal Component Analysis') not in rendered


def test_format_feature_pipeline_order_string():
    assert format_feature_pipeline(
        'Correlation Thresholding',
        {'threshold': 0.95},
        'Principal Component Analysis',
        {'n_components': 5},
    ) == (
        'Raw → Correlation Thresholding(0.95) → Principal Component Analysis(5)'
    )
    assert format_feature_pipeline(
        'Laplacian Score',
        {'k': 8},
        'Principal Component Analysis',
        {'n_components': 5},
    ) == 'Raw → Laplacian Score(8) → None'
    assert format_feature_pipeline('None', {}, 'None', {}) == 'Raw → None → None'
