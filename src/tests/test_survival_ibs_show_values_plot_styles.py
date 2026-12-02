# -*- coding: utf-8 -*-
"""IBS / calibration metric Show values must work for Dot / Lollipop / Step."""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib.figure import Figure

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402


def _viz():
    gui = VisualizationGUI.__new__(VisualizationGUI)
    gui._pipeline_display_from_data = (
        lambda data, mode=None: data.get('Pipeline', 'P')
    )
    return gui


def _ibs_rows():
    return [
        {
            'type': 'csv',
            'data': {
                'Pipeline': 'CoxPH',
                'Integrated Brier Score | Train': 0.08,
                'Integrated Brier Score | Test': 0.11,
            },
        },
        {
            'type': 'csv',
            'data': {
                'Pipeline': 'DeepSurv',
                'Integrated Brier Score | Train': 0.06,
                'Integrated Brier Score | Test': 0.09,
            },
        },
    ]


def _value_label_texts(ax):
    out = []
    for t in ax.texts:
        s = (t.get_text() or '').strip()
        try:
            float(s)
        except ValueError:
            continue
        out.append(s)
    return out


def test_ibs_show_values_for_non_bar_plot_styles():
    viz = _viz()
    rows = _ibs_rows()
    data_type = VisualizationGUI._CHART_DATA_TRAIN_TEST
    for style in ('Dot', 'Lollipop', 'Step', 'Bar'):
        fig = Figure()
        viz.create_survival_multi_combo_calibration_chart_for_dialog(
            fig, rows, data_type,
            category='ibs',
            show_values=True,
            plot_style=style,
            show_ci=False,
            font_size=8,
        )
        ax = fig.axes[0]
        labels = _value_label_texts(ax)
        assert labels, f'expected Show values labels for plot_style={style}'
        # Two pipelines x Train/Test
        assert len(labels) >= 4, f'style={style} labels={labels}'
        fig.clf()


def test_survival_split_metric_label_points_train_test():
    viz = _viz()
    points = viz._survival_split_metric_label_points(
        VisualizationGUI._CHART_DATA_TRAIN_TEST,
        [0.08, 0.06],
        [0.11, 0.09],
        [],
    )
    assert len(points) == 4
    xs = sorted({round(p[0], 5) for p in points})
    assert xs == [-0.07, 0.07, 0.93, 1.07]
