# -*- coding: utf-8 -*-
"""Capped box/violin/parallel views keep the features that separate the clusters,
not the largest raw-variance (unit-dependent) ones."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_visualization import _feature_frame  # noqa: E402
from clustering_pipeline_visualization import _draw_clustering_plot_on_figure  # noqa: E402


def _wide_data():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 50)
    noise = pd.DataFrame(rng.normal(scale=1000, size=(100, 12)), columns=[f'big{i}' for i in range(12)])
    noise['marker'] = labels * 0.01  # perfectly discriminating, tiny units
    noise.loc[3, 'marker'] = np.nan
    return noise, labels


def test_separating_small_unit_feature_is_kept():
    df, labels = _wide_data()
    kept = _feature_frame(df, max_features=6, labels=labels)
    assert 'marker' in kept.columns
    assert list(kept.columns)[0] == 'marker'


def test_without_labels_falls_back_to_variance():
    df, _ = _wide_data()
    assert 'marker' not in _feature_frame(df, max_features=6).columns


def test_boxplot_shows_separating_feature():
    df, labels = _wide_data()
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, 'feature_boxplot', labels=labels, X_transformed=df.fillna(0).to_numpy(),
        X_features=df, title_base='K-Means',
    )
    assert ok
    assert 'marker' in [ax.get_ylabel() for ax in fig.axes]
    assert all(not ax.get_title() for ax in fig.axes)
