# -*- coding: utf-8 -*-
"""t-SNE/UMAP views from a precomputed sweep colour points with the displayed
(k/eps override) labels, not the saved ones, matching the export."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import _manifold_override_coords  # noqa: E402


def _inputs():
    sample_idx = np.array([0, 2, 4, 6])
    return {
        'X_transformed': np.zeros((8, 3)),
        'labels': np.zeros(8, dtype=int),
        'tsne_sweep': {30.0: np.arange(8, dtype=float).reshape(4, 2)},
        'tsne_sweep_sample_idx': sample_idx,
    }


def test_override_labels_are_used_for_sweep_coords():
    override = np.arange(8)
    coords, labels = _manifold_override_coords(
        _inputs(), {'manifold_override_value': 30}, 'tsne_cluster_scatter', override,
    )
    assert coords.shape == (4, 2)
    assert labels.tolist() == [0, 2, 4, 6]


def test_saved_labels_without_override():
    _, labels = _manifold_override_coords(
        _inputs(), {'manifold_override_value': 30}, 'tsne_cluster_scatter',
    )
    assert labels.tolist() == [0, 0, 0, 0]
