# -*- coding: utf-8 -*-
"""Classification/Regression Feature Selection 2-column grid stays gap-free."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.gui.feature_selection_gui import (  # noqa: E402
    FEATURE_SELECTION_GRID_TAIL,
    compute_feature_selection_grid_positions,
)
from shared.pipeline.feature_selector import FEATURE_SELECTION_PARAM_GRIDS  # noqa: E402


def _classification_regression_fs_methods():
    return [
        method
        for method in FEATURE_SELECTION_PARAM_GRIDS.keys()
        if method not in (
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Kernel Principal Component Analysis',
            'Linear Discriminant Analysis',
            'Correlation Thresholding',
            'Feature Agglomeration',
            'Laplacian Score',
        )
    ]


def test_grid_has_no_empty_cells():
    methods = _classification_regression_fs_methods()
    positions = compute_feature_selection_grid_positions(methods)
    assert set(positions) == set(methods)
    occupied = set(positions.values())
    assert len(occupied) == len(methods)
    max_row = max(r for r, _ in occupied)
    for row in range(max_row + 1):
        assert (row, 0) in occupied
        assert (row, 1) in occupied


def test_clustering_only_methods_are_omitted_from_grid():
    from shared.gui.feature_selection_gui import CLUSTERING_ONLY_FEATURE_SELECTION_METHODS

    all_methods = [
        method
        for method in FEATURE_SELECTION_PARAM_GRIDS.keys()
        if method not in (
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Kernel Principal Component Analysis',
            'Linear Discriminant Analysis',
        )
    ]
    positions = compute_feature_selection_grid_positions(all_methods)
    for method in CLUSTERING_ONLY_FEATURE_SELECTION_METHODS:
        assert method not in positions
    assert set(positions) == set(_classification_regression_fs_methods())


def test_sfs_sbs_share_a_row_and_treefs_beside_varthr():
    methods = _classification_regression_fs_methods()
    positions = compute_feature_selection_grid_positions(methods)
    sfs = positions['Sequential Forward Selection']
    sbs = positions['Sequential Backward Selection']
    treefs = positions['Tree Based Feature Selection']
    varthr = positions['Variance Threshold']
    assert sfs[0] == sbs[0]
    assert sfs == (sfs[0], 0)
    assert sbs == (sfs[0], 1)
    assert treefs == (sfs[0] + 1, 0)
    assert varthr == (sfs[0] + 1, 1)


def test_none_is_first_main_cell():
    methods = _classification_regression_fs_methods()
    positions = compute_feature_selection_grid_positions(methods)
    assert positions['None'] == (0, 0)
    assert positions['Select K Best'] == (0, 1)


def test_grid_tail_order():
    assert FEATURE_SELECTION_GRID_TAIL == (
        'Sequential Forward Selection',
        'Sequential Backward Selection',
        'Tree Based Feature Selection',
        'Variance Threshold',
    )
