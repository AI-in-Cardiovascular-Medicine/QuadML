# -*- coding: utf-8 -*-
"""
"Reduced Components" is hidden entirely (not shown as not-applicable) for a
selected pipeline that did not use dimensionality reduction: only
"Feature Space" is relevant there.
"""
from __future__ import annotations

import os
import sys

import pytest

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from PyQt5.QtWidgets import QApplication, QComboBox, QVBoxLayout  # noqa: E402

from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_gui(qapp, selected_rows):
    gui = VisualizationGUI.__new__(VisualizationGUI)
    gui.parent = None
    gui.clustering_plot_buttons_host_layout = QVBoxLayout()
    gui.clustering_plot_buttons_list = []
    gui.clustering_plot_section_widgets = []
    gui.clustering_viz_pipeline_combo = QComboBox()
    gui.clustering_viz_pipeline_combo.addItem('row', 'pid1')
    gui._get_selected_clustering_pipeline_results = lambda: selected_rows
    gui._brand_clustering_group_plot_button_style = lambda *a, **k: ''
    gui._clustering_plot_section_group_style = lambda: ''
    gui._discard_child_widget = lambda *a, **k: None
    gui._show_clustering_pipeline_plot = lambda *a, **k: None
    return gui


def _button_labels(gui) -> list:
    return [b.text() for b in gui.clustering_plot_buttons_list]


def test_dr_components_button_hidden_without_dimensionality_reduction(qapp):
    rows = [{
        'data': {
            'Clustering Model': 'K-Means',
            'Feature Selection': 'None',
            'Dimensionality Reduction': 'None',
        },
    }]
    gui = _make_gui(qapp, rows)
    gui._rebuild_clustering_plot_buttons()
    labels = _button_labels(gui)
    assert not any('Reduced Components' in t for t in labels)
    assert any('Feature Space' in t for t in labels)


def test_dr_components_button_shown_with_dimensionality_reduction(qapp):
    rows = [{
        'data': {
            'Clustering Model': 'K-Means',
            'Feature Selection': 'None',
            'Dimensionality Reduction': 'Principal Component Analysis',
        },
    }]
    gui = _make_gui(qapp, rows)
    gui._rebuild_clustering_plot_buttons()
    labels = _button_labels(gui)
    assert any('Reduced Components' in t for t in labels)
    assert any('Feature Space' in t for t in labels)


def test_switching_selection_updates_dr_button_visibility(qapp):
    no_dr_rows = [{
        'data': {'Clustering Model': 'K-Means', 'Feature Selection': 'None', 'Dimensionality Reduction': 'None'},
    }]
    dr_rows = [{
        'data': {
            'Clustering Model': 'K-Means', 'Feature Selection': 'None',
            'Dimensionality Reduction': 'Independent Component Analysis',
        },
    }]
    gui = _make_gui(qapp, no_dr_rows)
    gui._rebuild_clustering_plot_buttons()
    assert not any('Reduced Components' in t for t in _button_labels(gui))

    gui._get_selected_clustering_pipeline_results = lambda: dr_rows
    gui._rebuild_clustering_plot_buttons()
    assert any('Reduced Components' in t for t in _button_labels(gui))
