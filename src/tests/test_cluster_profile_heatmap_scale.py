# -*- coding: utf-8 -*-
"""Cluster-profile heatmap colours per-feature z-scores, not raw means on one scale."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'clustering'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from clustering_metrics import build_cluster_profiles  # noqa: E402
from clustering_visualization import (  # noqa: E402
    ClusteringPlots,
    annotate_profile_heatmap,
    limit_profiles_for_heatmap,
    profile_heatmap_values,
)


def _data():
    rng = np.random.RandomState(0)
    labels = np.repeat([0, 1], 50)
    # Same separation in SD units, very different raw scales.
    X = pd.DataFrame({
        'small': rng.normal(size=100) + labels,
        'large': (rng.normal(size=100) + labels) * 1000 + 50000,
    })
    return X, labels


def test_z_column_is_comparable_across_units():
    X, labels = _data()
    profiles = build_cluster_profiles(X, labels)
    mean_cols = [c for c in profiles.columns if c.endswith(' | mean')]
    z, raw = profile_heatmap_values(profiles, mean_cols)
    np.testing.assert_allclose(raw, profiles[mean_cols].to_numpy(dtype=float))
    assert np.all(np.sign(z[0]) == -1) and np.all(np.sign(z[1]) == 1)
    np.testing.assert_allclose(z[:, 0], z[:, 1], atol=0.15)
    sd = X['large'].std()
    np.testing.assert_allclose(
        profiles['large | z_vs_global'], profiles['large | delta_vs_global'] / sd,
    )


def test_constant_feature_gives_zero_and_old_profiles_fall_back():
    X, labels = _data()
    X['const'] = 7.0
    profiles = build_cluster_profiles(X, labels)
    assert (profiles['const | z_vs_global'] == 0.0).all()
    old = profiles[[c for c in profiles.columns if not c.endswith(' | z_vs_global')]]
    mean_cols = [c for c in old.columns if c.endswith(' | mean')]
    z, _ = profile_heatmap_values(old, mean_cols)
    assert np.all(np.isfinite(z)) and np.all(np.abs(z) <= 3.0)
    np.testing.assert_allclose(z[:, mean_cols.index('const | mean')], 0.0)


def test_aggregated_row_keeps_z_column():
    rng = np.random.RandomState(1)
    X = pd.DataFrame({'a': rng.normal(size=200)})
    labels = rng.randint(0, 40, size=200)
    profiles = build_cluster_profiles(X, labels)
    limited, truncated = limit_profiles_for_heatmap(profiles, max_clusters=5)
    assert truncated and limited['a | z_vs_global'].notna().all()


def test_annotation_and_saved_plot(tmp_path):
    X, labels = _data()
    profiles = build_cluster_profiles(X, labels)
    mean_cols = [c for c in profiles.columns if c.endswith(' | mean')]
    _, raw = profile_heatmap_values(profiles, mean_cols)
    fig, ax = plt.subplots()
    annotate_profile_heatmap(ax, raw, 6)
    assert len(ax.texts) == raw.size
    plt.close(fig)
    fig, ax = plt.subplots()
    annotate_profile_heatmap(ax, np.zeros((20, 20)), 6)
    assert len(ax.texts) == 0
    plt.close(fig)
    assert ClusteringPlots().plot_cluster_profile_heatmap(profiles, 'K-Means', str(tmp_path), 'x')
