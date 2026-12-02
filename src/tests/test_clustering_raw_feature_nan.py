# -*- coding: utf-8 -*-
"""Raw-feature clustering views tolerate NaN (pre-imputation values): the
original-feature scatter draws, box/violin keep every cluster."""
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

from clustering_pipeline_visualization import (  # noqa: E402
    _draw_clustering_plot_on_figure,
    _scatter_axis_limits,
)


def _data():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1, 2], 20)
    raw = pd.DataFrame({'a': rng.normal(size=60), 'b': rng.normal(size=60)})
    raw.loc[[0, 25, 45], 'a'] = np.nan   # one NaN in every cluster
    raw.loc[40:59, 'b'] = np.nan          # cluster 2 all-NaN in 'b'
    pcs = pd.DataFrame(rng.normal(size=(60, 2)), columns=['PC1', 'PC2'])
    return labels, raw, pcs


def _draw(category, style=None):
    labels, raw, pcs = _data()
    fig = Figure()
    ok = _draw_clustering_plot_on_figure(
        fig, category, labels=labels, X_transformed=pcs.to_numpy(),
        X_transformed_df=pcs, X_features=raw,
        feature_selection='Principal Component Analysis', title_base='K-Means',
        style=style,
    )
    return ok, fig


def test_scatter_axis_limits_ignore_nan():
    xlim, ylim = _scatter_axis_limits(np.array([1.0, np.nan, 3.0]), np.array([0.0, 2.0, np.nan]))
    assert np.all(np.isfinite(xlim)) and np.all(np.isfinite(ylim))


def test_original_features_scatter_with_nan_draws():
    ok, _ = _draw('original_features_scatter')
    assert ok


def test_boxplot_keeps_clusters_with_some_nan():
    ok, fig = _draw('feature_boxplot')
    assert ok
    ax_a = fig.axes[0]
    medians = [line.get_ydata()[0] for line in ax_a.lines if len(line.get_ydata()) == 2
               and line.get_ydata()[0] == line.get_ydata()[1]]
    assert medians and np.all(np.isfinite(medians))


def test_violin_with_all_nan_cluster_draws_the_others():
    ok, fig = _draw('feature_violin')
    assert ok
    ax_b = fig.axes[1]
    assert len(ax_b.collections) > 0


def test_violin_solo_cluster_draws():
    ok, _ = _draw('feature_violin', style={'solo_cluster': True, 'solo_cluster_name': 'Cluster 1'})
    assert ok
