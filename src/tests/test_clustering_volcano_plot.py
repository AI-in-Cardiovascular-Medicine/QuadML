# -*- coding: utf-8 -*-
"""Unit tests for Clustering volcano plot helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from clustering.clustering_pipeline_visualization import (
    CLUSTERING_PLOT_CATEGORY_TO_GROUP,
    clustering_plot_group_for_category,
    clustering_plot_supports_volcano_controls,
    compare_plot_button_specs,
    group_clustering_plot_button_specs,
)
from clustering.clustering_visualization import (
    _VOLCANO_CLASS_BOTH,
    _VOLCANO_CLASS_EFFECT,
    _VOLCANO_CLASS_NS,
    _VOLCANO_CLASS_PADJ,
    compute_cluster_volcano_table,
    draw_volcano_scatter,
)


def test_volcano_table_detects_separating_feature():
    rng = np.random.default_rng(0)
    n = 40
    labels = np.array([0] * (n // 2) + [1] * (n // 2))
    noise = rng.normal(size=(n, 3))
    # Strong positive shift in C1 gives a large positive Cohen's d.
    signal = np.where(labels == 0, 8.0, 0.5) + rng.normal(scale=0.05, size=n)
    X = pd.DataFrame(
        {
            'marker': signal,
            'noise_a': noise[:, 0],
            'noise_b': noise[:, 1],
            'noise_c': noise[:, 2],
        },
    )
    table, comparison = compute_cluster_volcano_table(
        X,
        labels,
        group_a='C1',
        mode='one_vs_rest',
        p_cutoff=0.05,
        effect_cutoff=1.0,
    )
    assert table is not None and not table.empty
    assert 'C1 vs rest' in comparison
    assert {
        'feature', 'effect', 'p_value', 'p_adj',
        'neg_log10_p_adj', 'sig_class', 'significant',
    } <= set(table.columns)
    top = table.iloc[0]
    assert top['feature'] == 'marker'
    assert top['sig_class'] == _VOLCANO_CLASS_BOTH
    assert bool(top['significant']) is True
    assert float(top['effect']) > 1.0


def test_volcano_a_vs_b_mode():
    rng = np.random.default_rng(1)
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20)
    X = pd.DataFrame({
        'f1': np.concatenate([
            rng.normal(8.0, 0.2, 20),
            rng.normal(0.5, 0.2, 20),
            rng.normal(0.5, 0.2, 20),
        ]),
    })
    table, comparison = compute_cluster_volcano_table(
        X,
        labels,
        group_a='C1',
        group_b='C2',
        mode='one_vs_one',
        effect_cutoff=1.0,
    )
    assert table is not None and not table.empty
    assert comparison == 'C1 vs C2'
    assert float(table.loc[table['feature'] == 'f1', 'effect'].iloc[0]) > 1.0


def test_volcano_a_vs_selected_mode():
    rng = np.random.default_rng(2)
    labels = np.array([0] * 15 + [1] * 15 + [2] * 15 + [3] * 15)
    X = pd.DataFrame({
        'marker': np.concatenate([
            rng.normal(10.0, 0.2, 15),
            rng.normal(0.4, 0.2, 15),
            rng.normal(0.5, 0.2, 15),
            rng.normal(0.6, 0.2, 15),
        ]),
    })
    table, comparison = compute_cluster_volcano_table(
        X,
        labels,
        group_a='C4',
        group_b=['C1', 'C2', 'C3'],
        mode='one_vs_selected',
        effect_cutoff=1.0,
    )
    assert table is not None and not table.empty
    assert comparison == 'C4 vs C1, C2, C3'
    # C4 is low vs C1-C3, so d is negative when A=C4; use C1 as A for a positive d.
    table2, comparison2 = compute_cluster_volcano_table(
        X,
        labels,
        group_a='C1',
        group_b=['C2', 'C3'],
        mode='one_vs_selected',
        effect_cutoff=1.0,
    )
    assert comparison2 == 'C1 vs C2, C3'
    assert float(table2.loc[table2['feature'] == 'marker', 'effect'].iloc[0]) > 1.0


def test_volcano_draw_four_way_classes():
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    table = pd.DataFrame({
        'feature': ['a', 'b', 'c', 'd'],
        'effect': [2.0, 1.5, 0.2, 0.1],
        'p_value': [1e-4, 0.4, 1e-4, 0.5],
        'p_adj': [1e-3, 0.5, 1e-3, 0.6],
        'neg_log10_p_adj': [3.0, 0.3, 3.0, 0.22],
        'sig_class': [
            _VOLCANO_CLASS_BOTH,
            _VOLCANO_CLASS_EFFECT,
            _VOLCANO_CLASS_PADJ,
            _VOLCANO_CLASS_NS,
        ],
        'significant': [True, False, False, False],
    })
    fig, ax = plt.subplots()
    handles = draw_volcano_scatter(
        ax, table, comparison_label='C0 vs C1, C2', effect_cutoff=1.0,
    )
    assert len(handles) == 4
    labels = [h.get_label() for h in handles]
    assert labels == ['NS', "Cohen's d", 'padj', "padj & Cohen's d"]
    assert ax.get_xlabel()
    assert "Cohen's d" in ax.get_xlabel()
    plt.close(fig)


def test_volcano_registered_in_cluster_profiling_group():
    assert clustering_plot_supports_volcano_controls('volcano_plot')
    assert not clustering_plot_supports_volcano_controls('feature_boxplot')
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['volcano_plot'] == 'Cluster Profiling'
    assert clustering_plot_group_for_category('volcano_plot') == 'Cluster Profiling'
    grouped = dict(group_clustering_plot_button_specs([
        ('Volcano Plot', 'volcano_plot', '#e84393', 'tip'),
    ]))
    assert 'Cluster Profiling' in grouped
    cats = [item[1] for item in grouped['Cluster Profiling']]
    assert 'volcano_plot' in cats
    compare_cats = {spec[1] for spec in compare_plot_button_specs()}
    assert 'volcano_plot' not in compare_cats


def test_cohens_d_for_zero_negative_and_binary_features():
    # Effect size is Cohen's d, since log2 fold change gives about +/-20-25 for zero or negative means.
    from clustering.clustering_visualization import _cohens_d

    rng = np.random.default_rng(3)
    z_a, z_b = rng.normal(-0.3, 1.0, 200), rng.normal(0.3, 1.0, 200)
    assert -0.9 < _cohens_d(z_a, z_b) < -0.3  # about -0.6, not -24.8
    flag_a, flag_b = np.zeros(50), np.r_[np.ones(15), np.zeros(35)]  # 0% vs 30%
    assert -1.0 < _cohens_d(flag_a, flag_b) < -0.5
    assert _cohens_d(np.full(5, 2.0), np.full(5, 2.0)) == 0.0
    assert _cohens_d(np.ones(5), np.zeros(5)) == pytest.approx(10.0)  # constant, separated: capped


def test_volcano_zero_mean_features_not_flagged_as_large_effects():
    rng = np.random.default_rng(4)
    labels = np.array([0] * 60 + [1] * 60)
    X = pd.DataFrame({
        'zscore_noise': rng.normal(0.0, 1.0, 120),
        'rare_flag': np.r_[np.zeros(60), (rng.random(60) < 0.05).astype(float)],
    })
    table, _ = compute_cluster_volcano_table(X, labels, group_a='C1', mode='one_vs_rest')
    assert table['effect'].abs().max() < 0.5
    assert not table['sig_class'].isin([_VOLCANO_CLASS_EFFECT, _VOLCANO_CLASS_BOTH]).any()


def test_volcano_tests_all_features_not_only_high_variance():
    # A strong low-variance marker among many high-variance noise columns is still tested.
    rng = np.random.RandomState(0)
    labels = np.repeat([0, 1], 60)
    X = pd.DataFrame(rng.normal(scale=100.0, size=(120, 200)), columns=[f'noise_{i}' for i in range(200)])
    X['marker'] = labels.astype(float)
    table, _ = compute_cluster_volcano_table(X, labels, group_a='C1', mode='one_vs_rest')
    assert len(table) == 201
    assert table.loc[table['feature'] == 'marker', 'significant'].item()
