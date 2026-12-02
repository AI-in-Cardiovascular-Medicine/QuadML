# -*- coding: utf-8 -*-
"""Bootstrap CI whiskers on classification / regression metric charts."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402


def _viz():
    gui = VisualizationGUI.__new__(VisualizationGUI)
    gui._pipeline_display_from_data = lambda data, mode=None: data.get('Pipeline', 'P')
    return gui


def _csv(**metrics):
    data = {'Pipeline': 'P1'}
    data.update(metrics)
    return {'type': 'csv', 'data': data}


def _errorbar_count(ax) -> int:
    from matplotlib.container import ErrorbarContainer
    return sum(1 for c in ax.containers if isinstance(c, ErrorbarContainer))


def test_collect_classification_split_metric_reads_compact_ci():
    viz = _viz()
    results = [_csv(
        **{
            'Accuracy Train': 0.80,
            'Accuracy Test': 0.70,
            'Accuracy 95% CI Train': '[0.7200, 0.8600]',
            'Accuracy 95% CI Test': '[0.6100, 0.7800]',
        }
    )]
    _ids, _tr, test, _ext, _tr_ci, test_ci, _ext_ci = viz._collect_classification_split_metric(
        results, 'Accuracy Train', 'Accuracy Test', VisualizationGUI._CHART_DATA_TEST_ONLY,
    )
    assert test == [0.70]
    assert test_ci[0] is not None
    assert abs(test_ci[0][0] - 0.61) < 1e-6
    assert abs(test_ci[0][1] - 0.78) < 1e-6


def test_collect_regression_split_metric_reads_compact_ci():
    viz = _viz()
    results = [_csv(
        **{
            'MAE Train': 1.2,
            'MAE Test': 1.5,
            'MAE 95% CI Test': '[1.1000, 2.0000]',
        }
    )]
    _ids, _tr, test, _ext, _tr_ci, test_ci, _ext_ci = viz._collect_regression_split_metric(
        results, 'MAE Train', 'MAE Test', VisualizationGUI._CHART_DATA_TEST_ONLY,
    )
    assert test == [1.5]
    assert test_ci[0] is not None
    assert abs(test_ci[0][0] - 1.1) < 1e-6
    assert abs(test_ci[0][1] - 2.0) < 1e-6


def test_metric_bars_draw_ci_whiskers_when_enabled():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    viz = _viz()
    fig, ax = plt.subplots()
    try:
        viz._plot_classification_train_test_bars(
            ax, ['P1'], [], [0.70],
            VisualizationGUI._CHART_DATA_TEST_ONLY,
            train_label='Train Accuracy',
            test_label='Test Accuracy',
            ylabel='Accuracy',
            title='Accuracy',
            show_values=False,
            test_ci=[(0.61, 0.78)],
            show_ci=True,
        )
        assert _errorbar_count(ax) >= 1
    finally:
        plt.close(fig)


def test_ci_whiskers_legend_uses_plot_font_size():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    viz = _viz()
    font_size = 8
    expected = viz._metric_legend_fontsize(font_size)
    fig, ax = plt.subplots()
    try:
        viz._plot_classification_train_test_bars(
            ax, ['P1'], [0.80], [0.70],
            VisualizationGUI._CHART_DATA_TRAIN_TEST,
            train_label='Train Accuracy',
            test_label='Test Accuracy',
            ylabel='Accuracy',
            title='Accuracy',
            show_values=False,
            font_size=font_size,
            train_ci=[(0.72, 0.86)],
            test_ci=[(0.61, 0.78)],
            show_ci=True,
        )
        legend = ax.get_legend()
        assert legend is not None
        sizes = [round(t.get_fontsize()) for t in legend.get_texts()]
        assert sizes
        assert all(size == expected for size in sizes)
    finally:
        plt.close(fig)


def test_metric_bars_hide_ci_whiskers_when_toggled_off():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    viz = _viz()
    fig, ax = plt.subplots()
    try:
        viz._plot_classification_train_test_bars(
            ax, ['P1'], [], [0.70],
            VisualizationGUI._CHART_DATA_TEST_ONLY,
            train_label='Train Accuracy',
            test_label='Test Accuracy',
            ylabel='Accuracy',
            title='Accuracy',
            show_values=False,
            test_ci=[(0.61, 0.78)],
            show_ci=False,
        )
        assert _errorbar_count(ax) == 0
    finally:
        plt.close(fig)


def test_metric_bars_without_ci_columns_have_no_whiskers():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    viz = _viz()
    results = [_csv(**{'Accuracy Train': 0.80, 'Accuracy Test': 0.70})]
    _ids, _tr, test, _ext, _tr_ci, test_ci, _ext_ci = viz._collect_classification_split_metric(
        results, 'Accuracy Train', 'Accuracy Test', VisualizationGUI._CHART_DATA_TEST_ONLY,
    )
    assert test_ci == [None]
    fig, ax = plt.subplots()
    try:
        viz._plot_classification_train_test_bars(
            ax, _ids, _tr, test,
            VisualizationGUI._CHART_DATA_TEST_ONLY,
            train_label='Train Accuracy',
            test_label='Test Accuracy',
            ylabel='Accuracy',
            title='Accuracy',
            show_values=False,
            test_ci=test_ci,
            show_ci=True,
        )
        assert _errorbar_count(ax) == 0
    finally:
        plt.close(fig)


def test_heatmap_render_kwargs_omit_show_ci():
    viz = _viz()
    style = {'font_size': 8, 'show_values': True, 'show_ci': True, 'plot_style': 'Bar'}
    heat = viz._classification_chart_render_kwargs({}, style, 'heatmap_accuracy')
    acc = viz._classification_chart_render_kwargs({}, style, 'accuracy')
    mae = viz._regression_chart_render_kwargs({}, style, 'mae')
    heat_reg = viz._regression_chart_render_kwargs({}, style, 'heatmap_mae')
    assert 'heatmap_accuracy' not in VisualizationGUI._CLASSIFICATION_METRIC_PLOT_STYLE_CHART_TYPES
    assert 'heatmap_mae' not in VisualizationGUI._REGRESSION_METRIC_PLOT_STYLE_CHART_TYPES
    assert 'show_ci' not in heat
    assert 'show_ci' not in heat_reg
    assert acc.get('show_ci') is True
    assert mae.get('show_ci') is True


def test_survival_bar_toolbar_exposes_ci_whiskers_toggle():
    viz = _viz()
    discrimination = viz._survival_toolbar_style_state('discrimination_metrics')
    cal = viz._survival_toolbar_style_state('mean_calibration')
    median = viz._survival_toolbar_style_state('median_survival')
    assert discrimination is not None and 'show_ci' in discrimination
    assert discrimination is not None and 'show_values' in discrimination
    assert discrimination.get('show_values') is True
    assert cal is not None and 'show_ci' in cal
    assert median is not None
    assert 'show_ci' not in median
    assert median.get('show_values') is True
    assert median.get('plot_style') == VisualizationGUI._CLASSIFICATION_METRIC_PLOT_STYLE_DEFAULT
    kwargs = viz._survival_chart_render_kwargs({}, discrimination, 'discrimination_metrics')
    assert kwargs.get('show_ci') is True
    assert kwargs.get('show_values') is True
    median_kwargs = viz._survival_chart_render_kwargs({}, median, 'median_survival')
    assert median_kwargs.get('show_values') is True
    assert median_kwargs.get('plot_style') == VisualizationGUI._CLASSIFICATION_METRIC_PLOT_STYLE_DEFAULT


def test_evaluate_pipeline_splits_bootstraps_train_by_default():
    """Train C-index CI columns must be produced so C-indices Summary can whisker Train."""
    import inspect
    from survival_metrics import evaluate_pipeline_splits

    params = inspect.signature(evaluate_pipeline_splits).parameters
    assert params['bootstrap_include_train'].default is True
