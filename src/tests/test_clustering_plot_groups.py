# -*- coding: utf-8 -*-
"""Clustering plot UI group mapping."""
from __future__ import annotations

import os
import sys

import pytest

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_plot_button_groups import (  # noqa: E402
    CLUSTERING_GROUP_PLOT_BTN_MAX_WIDTH,
    _clustering_button_layout,
)
from clustering_pipeline_visualization import (  # noqa: E402
    CLUSTERING_PLOT_BUTTON_SPECS,
    CLUSTERING_PLOT_CATEGORY_TO_GROUP,
    CLUSTERING_PLOT_GROUP_ORDER,
    clustering_plot_button_specs_for_model,
    clustering_plot_group_for_category,
    group_clustering_plot_button_specs,
)
from PyQt5.QtWidgets import QApplication, QPushButton  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_clustering_button_layout_wraps_long_labels(qapp):
    btn = QPushButton()
    display, width, height = _clustering_button_layout(
        'Parallel Coordinates Plot',
        btn,
    )
    assert '\n' in display or width <= CLUSTERING_GROUP_PLOT_BTN_MAX_WIDTH
    assert width >= 112
    assert height >= 42


def test_every_plot_category_has_a_group():
    for _label, category, _color, _tip in CLUSTERING_PLOT_BUTTON_SPECS:
        assert clustering_plot_group_for_category(category) in CLUSTERING_PLOT_GROUP_ORDER


def test_group_mapping_matches_agreed_structure():
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['pca_cluster_scatter'] == 'Cluster Visualization'
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['elbow_plot'] == 'Parameter Selection'
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['silhouette_hist'] == 'Cluster Quality Diagnostics'
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['cluster_sizes'] == 'Cluster Profiling'
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['kdistance_graph'] == 'Parameter Selection'
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['density_param_dependence'] == 'Parameter Selection'
    assert CLUSTERING_PLOT_CATEGORY_TO_GROUP['density_roles_scatter'] == 'Cluster Quality Diagnostics'


def test_group_clustering_plot_button_specs_omits_empty_groups_for_dbscan():
    specs = clustering_plot_button_specs_for_model('DBSCAN')
    grouped = group_clustering_plot_button_specs(specs)
    titles = [title for title, _items in grouped]
    assert 'Parameter Selection' in titles
    assert 'Cluster Visualization' in titles
    assert 'Cluster Profiling' in titles
    partition_only = {'elbow_plot', 'calinski_harabasz_plot', 'davies_bouldin_plot'}
    grouped_cats = {item[1] for _title, items in grouped for item in items}
    assert partition_only.isdisjoint(grouped_cats)


def test_group_order_follows_clustering_plot_group_order():
    specs = clustering_plot_button_specs_for_model('K-Means')
    grouped = group_clustering_plot_button_specs(specs)
    titles = [title for title, _items in grouped]
    order_index = {title: idx for idx, title in enumerate(CLUSTERING_PLOT_GROUP_ORDER)}
    assert titles == sorted(titles, key=lambda t: order_index[t])


@pytest.mark.parametrize('model', ['DBSCAN', 'K-Means'])
def test_parameter_selection_group_contents(model):
    grouped = dict(group_clustering_plot_button_specs(
        clustering_plot_button_specs_for_model(model),
    ))
    assert 'Parameter Selection' in grouped
    param_cats = {item[1] for item in grouped['Parameter Selection']}
    if model == 'DBSCAN':
        assert 'kdistance_graph' in param_cats
        assert 'density_param_dependence' in param_cats
        assert 'elbow_plot' not in param_cats
    else:
        assert 'elbow_plot' in param_cats
        assert 'kdistance_graph' not in param_cats
