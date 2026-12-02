# -*- coding: utf-8 -*-
"""'Metric Comparison': per-dimension checkbox-dropdown filter, short x-tick
labels (only currently-varying pipeline stages), and MCC hidden from the
Metric: dropdown.
"""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import matplotlib
matplotlib.use('Agg')

import pytest

pytest.importorskip('PyQt5')

import matplotlib.pyplot as plt  # noqa: E402
from PyQt5.QtWidgets import QApplication, QComboBox, QPushButton, QVBoxLayout, QWidget  # noqa: E402

from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402

_APP = QApplication.instance() or QApplication([])


class _FakeParent:
    current_mode = 'classification'


def _new_viz() -> VisualizationGUI:
    vg = VisualizationGUI.__new__(VisualizationGUI)
    vg.parent = _FakeParent()
    return vg


def _row(classifier, fs, split_value=0.9):
    return {
        'type': 'csv',
        'data': {
            'Classifier': classifier,
            'Feature Selection': fs,
            'Scaling Method': 'StdSc',
            'Accuracy Test': split_value,
        },
    }


def _mixed_pipeline_results():
    return [
        _row('LR', 'SKB', 0.80),
        _row('LR', 'RFE', 0.81),
        _row('RF', 'SKB', 0.90),
        _row('RF', 'RFE', 0.91),
    ]


def test_varying_dims_excludes_constant_scaling():
    vg = _new_viz()
    varying, constant, dim_values = vg._classification_bar_chart_varying_dims(
        _mixed_pipeline_results(),
    )
    assert varying == ['Feature Selection', 'Classifier']
    assert constant == {'Scaling Method': 'StdSc'}
    assert dim_values['Classifier'] == ['LR', 'RF']


def test_short_label_map_shows_only_varying_dims():
    vg = _new_viz()
    results = _mixed_pipeline_results()
    varying, _constant, _dv = vg._classification_bar_chart_varying_dims(results)
    short_map = vg._classification_bar_chart_short_label_map(results, varying)
    full_lr_skb = vg._pipeline_display_from_data(results[0]['data'])
    # Scaling never varies here, so it must not appear in the short label.
    assert 'StdSc' not in short_map[full_lr_skb]
    assert 'SKB' in short_map[full_lr_skb]
    assert 'LR' in short_map[full_lr_skb]


def test_filter_keeps_only_checked_dimension_values():
    vg = _new_viz()
    results = _mixed_pipeline_results()
    filter_state = {'Classifier': {'RF'}}
    filtered = vg._classification_bar_chart_filter_pipeline_results(results, filter_state)
    assert len(filtered) == 2
    assert all(r['data']['Classifier'] == 'RF' for r in filtered)


def test_filter_toolbar_builds_one_button_per_varying_dim_and_hides_constant():
    vg = _new_viz()
    results = _mixed_pipeline_results()
    filter_state = {}
    redraws = []
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_bar_dimension_filter_toolbar(
        layout, filter_state=filter_state, pipeline_results=results,
        redraw_fn=lambda: redraws.append(1),
    )
    buttons = host.findChildren(QPushButton)
    button_texts = {b.text() for b in buttons}
    assert any(t.startswith('Model:') for t in button_texts)
    assert any(t.startswith('Feature Selection:') for t in button_texts)
    # Scaling Method never varies, so no button for it.
    assert not any(t.startswith('Scaling:') for t in button_texts)
    # Every value starts checked (no filtering yet).
    assert filter_state['Classifier'] == {'LR', 'RF'}


def test_metric_comparison_dropdown_hides_mcc():
    vg = _new_viz()
    vg._classification_results_are_multiclass = lambda: False
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_metric_switch_toolbar(
        layout, is_heatmap=False, current_chart_type='accuracy',
        on_change=lambda base: None,
    )
    combo = host.findChildren(QComboBox)[0]
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert 'MCC' not in labels


def test_accuracy_chart_applies_xtick_label_map_and_subtitle():
    vg = _new_viz()
    results = _mixed_pipeline_results()
    varying, _constant, _dv = vg._classification_bar_chart_varying_dims(results)
    xtick_label_map = vg._classification_bar_chart_short_label_map(results, varying)

    fig = plt.figure()
    vg.create_accuracy_comparison_chart_for_dialog(
        fig, results, data_type='Train & Test',
        xtick_label_map=xtick_label_map, subtitle='Model: RF',
    )
    ax = fig.axes[0]
    assert 'Model: RF' in ax.get_title()
    tick_texts = [t.get_text() for t in ax.get_xticklabels()]
    full_lr_skb = vg._pipeline_display_from_data(results[0]['data'])
    assert xtick_label_map[full_lr_skb] in tick_texts
    # The short label must not contain the never-varying Scaling Method.
    assert not any('StdSc' in t for t in tick_texts)
    plt.close(fig)
