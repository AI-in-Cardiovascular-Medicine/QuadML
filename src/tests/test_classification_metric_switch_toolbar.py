# -*- coding: utf-8 -*-
"""Performance metrics collapse to 4 launcher buttons + a Metric: dropdown."""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import pytest

pytest.importorskip('PyQt5')

from PyQt5.QtWidgets import QApplication, QComboBox, QVBoxLayout, QWidget  # noqa: E402

from classification.classification_visualization import (  # noqa: E402
    CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE,
    CLASSIFICATION_METRIC_COMPARISON_ALL_METRICS_CHART_TYPE,
    CLASSIFICATION_METRIC_HEATMAP_GRID_TITLE,
    classification_chart_buttons_as_plot_specs,
    group_classification_chart_button_specs,
)
from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402

_APP = QApplication.instance() or QApplication([])


def _performance_metric_specs():
    buttons = [
        ('Accuracy', 'accuracy', '#28a745', 'tip'),
        ('ROC-AUC', 'roc_auc', '#6f42c1', 'tip'),
        ('ROC-AUC OvO', 'roc_auc_ovo', '#8e44ad', 'tip'),
        ('ROC-AUC Micro', 'roc_auc_micro', '#16a085', 'tip'),
        ('MCC', 'mcc', '#6610f2', 'tip'),
        ('F1-Score', 'f1', '#20c997', 'tip'),
        ('Recall (Sensitivity)', 'recall', '#0dcaf0', 'tip'),
        ('Precision (PPV)', 'precision', '#e67e22', 'tip'),
        ('Specificity', 'specificity', '#e83e8c', 'tip'),
        ('NPV', 'npv', '#6c3483', 'tip'),
        ('Accuracy\nHeatmap', 'heatmap_accuracy', '#2471a3', 'tip'),
        ('ROC-AUC\nHeatmap', 'heatmap_roc_auc', '#d35400', 'tip'),
        ('ROC-AUC OvO\nHeatmap', 'heatmap_roc_auc_ovo', '#8e44ad', 'tip'),
        ('ROC-AUC Micro\nHeatmap', 'heatmap_roc_auc_micro', '#16a085', 'tip'),
        ('MCC\nHeatmap', 'heatmap_mcc', '#6610f2', 'tip'),
        ('F1-Score\nHeatmap', 'heatmap_f1', '#20c997', 'tip'),
        ('Recall (Sensitivity)\nHeatmap', 'heatmap_recall', '#0dcaf0', 'tip'),
        ('Precision (PPV)\nHeatmap', 'heatmap_precision', '#fd7e14', 'tip'),
        ('Specificity\nHeatmap', 'heatmap_specificity', '#1e8449', 'tip'),
        ('NPV\nHeatmap', 'heatmap_npv', '#6c3483', 'tip'),
    ]
    specs = classification_chart_buttons_as_plot_specs(buttons)
    grouped = dict(group_classification_chart_button_specs(specs))
    return grouped[CLASSIFICATION_METRIC_HEATMAP_GRID_TITLE]


class _FakeParent:
    current_mode = 'classification'


def _new_viz(*, multiclass: bool) -> VisualizationGUI:
    vg = VisualizationGUI.__new__(VisualizationGUI)
    vg.parent = _FakeParent()
    vg._classification_results_are_multiclass = lambda: multiclass
    return vg


def test_performance_metrics_group_collapses_to_four_buttons():
    vg = _new_viz(multiclass=False)
    clicked = []
    button_list = []
    section, _ = vg._make_classification_plot_section(
        CLASSIFICATION_METRIC_HEATMAP_GRID_TITLE,
        _performance_metric_specs(),
        on_click=lambda ct: clicked.append(ct),
        button_list=button_list,
        btn_index_start=0,
        metric_heatmap_grid=True,
    )
    assert [b.text() for b in button_list] == [
        'Single metric\nComparison',
        'All metrics\nComparison',
        'Heatmap\nOne metric',
        'Heatmap\nAll metrics',
    ]
    assert [b.property('chart_type') for b in button_list] == [
        'accuracy',
        CLASSIFICATION_METRIC_COMPARISON_ALL_METRICS_CHART_TYPE,
        'heatmap_accuracy',
        CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE,
    ]
    for b in button_list:
        b.click()
    assert clicked == [
        'accuracy',
        CLASSIFICATION_METRIC_COMPARISON_ALL_METRICS_CHART_TYPE,
        'heatmap_accuracy',
        CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE,
    ]


def test_side_by_side_group_collapses_to_one_button_no_heatmap():
    # Side by Side has no heatmap concept: only bar-metric specs are ever passed in.
    vg = _new_viz(multiclass=False)
    bar_only_specs = [s for s in _performance_metric_specs() if not s[1].startswith('heatmap_')]
    button_list = []
    section, _ = vg._make_classification_plot_section(
        CLASSIFICATION_METRIC_HEATMAP_GRID_TITLE,
        bar_only_specs,
        on_click=lambda ct: None,
        button_list=button_list,
        btn_index_start=0,
        metric_heatmap_grid=True,
    )
    assert [b.text() for b in button_list] == ['Single metric\nComparison']


def test_metric_switch_combo_binary_includes_roc_auc_hides_multiclass_only():
    vg = _new_viz(multiclass=False)
    host = QWidget()
    layout = QVBoxLayout(host)
    seen = []
    vg._append_classification_metric_switch_toolbar(
        layout, is_heatmap=False, current_chart_type='accuracy',
        on_change=lambda base: seen.append(base),
    )
    combo = host.findChildren(QComboBox)[0]
    labels = [combo.itemText(i) for i in range(combo.count())]
    # MCC is hidden from Metric Comparison (is_heatmap=False); it stays
    # available in the Heatmap - One metric dropdown (is_heatmap=True).
    assert labels == [
        'Accuracy', 'ROC-AUC', 'F1-Score', 'Recall (Sensitivity)',
        'Precision (PPV)', 'Specificity', 'NPV',
    ]
    combo.setCurrentText('ROC-AUC')
    assert seen == ['roc_auc']


def test_metric_switch_combo_heatmap_still_includes_mcc():
    vg = _new_viz(multiclass=False)
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_metric_switch_toolbar(
        layout, is_heatmap=True, current_chart_type='heatmap_accuracy',
        on_change=lambda base: None,
    )
    combo = host.findChildren(QComboBox)[0]
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert 'MCC' in labels


def test_metric_switch_combo_multiclass_hides_binary_only_shows_ovo_micro():
    vg = _new_viz(multiclass=True)
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_metric_switch_toolbar(
        layout, is_heatmap=True, current_chart_type='heatmap_accuracy',
        on_change=lambda base: None,
    )
    combo = host.findChildren(QComboBox)[0]
    labels = {combo.itemText(i) for i in range(combo.count())}
    assert 'Specificity' not in labels
    assert 'NPV' not in labels
    assert 'ROC-AUC OvO' in labels
    assert 'ROC-AUC Micro' in labels
    assert 'Accuracy' in labels
