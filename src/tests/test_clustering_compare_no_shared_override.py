# -*- coding: utf-8 -*-
"""Compare must not apply pipeline 0's k/eps override to every panel."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.datasets import make_blobs

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_pipeline_visualization import (  # noqa: E402
    _override_labels_for_style,
    clustering_effective_labels_for_style,
    strip_clustering_compare_param_overrides,
)


def _kmeans_inputs(n_clusters: int, seed: int = 0):
    X, labels = make_blobs(
        n_samples=180, centers=n_clusters, cluster_std=0.45, random_state=seed,
    )
    return {
        'model_name': 'K-Means',
        'best_params': {'n_clusters': n_clusters},
        'X_transformed': X,
        'labels': labels,
    }


def test_strip_removes_override_keys_keeps_cosmetic():
    style = {
        'font_size': 9,
        'override_param_value': 6,
        'override_param_name': 'n_clusters',
        'manifold_override_value': 30,
        'plot_color': '#6c5ce7',
    }
    cleaned = strip_clustering_compare_param_overrides(style)
    assert cleaned['font_size'] == 9
    assert cleaned['plot_color'] == '#6c5ce7'
    assert 'override_param_value' not in cleaned
    assert 'override_param_name' not in cleaned
    assert 'manifold_override_value' not in cleaned


def test_shared_pipeline0_override_would_refit_other_pipeline():
    """Shows why Compare must not share the override: style from k=6 refits a k=3 panel."""
    inputs_k3 = _kmeans_inputs(3, seed=1)
    leaked_style = {'override_param_value': 6}
    refit = _override_labels_for_style(inputs_k3, leaked_style)
    assert refit is not None
    assert len(np.unique(refit)) == 6


def test_stripped_compare_style_keeps_each_pipelines_labels():
    inputs_k3 = _kmeans_inputs(3, seed=1)
    inputs_k6 = _kmeans_inputs(6, seed=2)
    # Style built like Compare from pipeline 0 (k=6), then stripped.
    shared = strip_clustering_compare_param_overrides({'override_param_value': 6})

    assert _override_labels_for_style(inputs_k3, shared) is None
    assert _override_labels_for_style(inputs_k6, shared) is None
    assert len(np.unique(clustering_effective_labels_for_style(inputs_k3, shared))) == 3
    assert len(np.unique(clustering_effective_labels_for_style(inputs_k6, shared))) == 6
