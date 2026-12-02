# -*- coding: utf-8 -*-
"""td-AUC vs time: live plot at File Selection evaluation horizons."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_td_auc_horizon_labels_from_auc_columns():
    from survival_plots import SurvivalPlots

    row = {
        'AUC 1y | Test': 0.72,
        'AUC 2y | Test': 0.70,
        'AUC 3y | Test': 0.68,
        'AUC 1y 95% CI | Test': '[0.6, 0.8]',
        'AUC 1y | Train': 0.80,
    }
    labels = SurvivalPlots._horizon_labels_from_metrics(row, 'Test', prefixes=('AUC',))
    assert labels == ['1y', '2y', '3y']
    ys = SurvivalPlots._td_auc_values_for_split(row, 'Test', labels)
    assert ys == [0.72, 0.70, 0.68]


def test_draw_td_auc_horizon_profile_xticks_and_mean_line():
    from survival_plots import SurvivalPlots

    row = {
        'AUC 1y | Test': 0.80,
        'AUC 2y | Test': 0.70,
        'AUC 3y | Test': 0.60,
        'AUC 4y | Test': 0.62,
        'AUC 5y | Test': 0.64,
    }
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_profile_on_figure(
        fig, row, split='Test', show_values=True, font_size=10,
    )
    assert ok
    ax = fig.axes[0]
    tick_labels = [t.get_text() for t in ax.get_xticklabels()]
    assert tick_labels == ['1y', '2y', '3y', '4y', '5y']
    assert ax.get_ylabel() == 'Time-dependent AUC'
    legend = ' '.join(t.get_text() for t in ax.get_legend().get_texts()).lower()
    assert 'mean td-auc' in legend
    assert '0.5' in legend or 'chance' in legend
    plt.close(fig)


def test_td_auc_horizon_buttons_and_toolbar():
    from survival_visualization import plot_button_specs_for_model, TD_AUC_HORIZON_CATEGORIES
    from shared.gui.visualization_gui import VisualizationGUI
    from survival_config import SSVM_MODEL_NAME

    specs = plot_button_specs_for_model('Cox PH')
    cats = {s[4] for s in specs}
    assert 'td_auc_horizon' in cats
    assert 'td_auc_horizon_test' not in cats
    assert 'td_auc_horizon_train' not in cats
    ssvm_specs = plot_button_specs_for_model(SSVM_MODEL_NAME)
    ssvm_cats = {s[4] for s in ssvm_specs}
    assert 'td_auc_horizon' in ssvm_cats
    assert 'calibration_horizon' not in ssvm_cats

    for cat in TD_AUC_HORIZON_CATEGORIES:
        assert cat in VisualizationGUI._SURVIVAL_BAR_COLOR_CATEGORIES
        assert cat in VisualizationGUI._SURVIVAL_STYLE_TOOLBAR_CATEGORIES
        assert VisualizationGUI._survival_toolbar_show_horizon_series_options(cat)
    assert VisualizationGUI._default_survival_subset_key('td_auc_horizon_test') == 'test'
    assert VisualizationGUI._default_survival_subset_key('td_auc_horizon_train') == 'train'
    assert (
        VisualizationGUI._survival_chart_data_type('td_auc_horizon_test')
        == VisualizationGUI._CHART_DATA_TEST_ONLY
    )


def test_survival_models_plots_follow_results_to_display():
    from survival_visualization import (
        plot_button_specs_for_model,
        resolve_survival_category_for_split,
        survival_plot_supported_for_subset,
    )

    km_cats = {s[4] for s in plot_button_specs_for_model('Kaplan-Meier')}
    assert km_cats == {'km'}
    na_cats = {s[4] for s in plot_button_specs_for_model('Nelson-Aalen')}
    assert na_cats == {'na'}

    cox_cats = {s[4] for s in plot_button_specs_for_model('Cox PH')}
    assert 'risk_distribution' in cox_cats
    assert 'calibration_horizon' in cox_cats
    assert 'td_auc_horizon' in cox_cats
    assert 'risk_hist_train' not in cox_cats
    assert 'km_test' not in cox_cats
    assert 'calibration_horizon_test' not in cox_cats

    assert resolve_survival_category_for_split('km', 'train') == 'km_train'
    assert resolve_survival_category_for_split('km', 'train_test') == 'km_both'
    assert resolve_survival_category_for_split('km', 'external') == 'km_external'
    assert resolve_survival_category_for_split('km', 'test_external') == 'km_test_external'
    assert resolve_survival_category_for_split('km', 'train_test_external') == 'km_all'
    assert resolve_survival_category_for_split('na', 'train_test_external') == 'na_all'
    assert resolve_survival_category_for_split('na', 'external') == 'na_external'
    assert resolve_survival_category_for_split('risk_distribution', 'test') == 'risk_hist_test'
    assert resolve_survival_category_for_split(
        'risk_distribution', 'external',
    ) == 'risk_hist_external'
    assert resolve_survival_category_for_split(
        'risk_distribution', 'test_external',
    ) == 'risk_hist_test_external'
    assert resolve_survival_category_for_split(
        'risk_distribution', 'train_test_external',
    ) == 'risk_hist_all'
    assert resolve_survival_category_for_split('td_auc_horizon', 'train_test') == 'td_auc_horizon_both'
    assert resolve_survival_category_for_split('td_auc_horizon', 'external') == 'td_auc_horizon_external'
    assert resolve_survival_category_for_split('calibration_horizon', 'external') == 'calibration_horizon_external'
    assert resolve_survival_category_for_split(
        'calibration_horizon', 'test_external',
    ) == 'calibration_horizon_test_external'
    assert resolve_survival_category_for_split(
        'calibration_horizon', 'train_test_external',
    ) == 'calibration_horizon_all'
    assert resolve_survival_category_for_split(
        'td_auc_horizon', 'train_test_external',
    ) == 'td_auc_horizon_all'

    assert survival_plot_supported_for_subset('calibration', 'train') is True
    assert survival_plot_supported_for_subset('calibration', 'test') is True
    assert survival_plot_supported_for_subset('calibration_horizon', 'external') is True
    assert survival_plot_supported_for_subset('ici', 'external') is True
    assert survival_plot_supported_for_subset('aft_qq', 'test') is True
    assert survival_plot_supported_for_subset('aft_qq', 'external') is True
    assert survival_plot_supported_for_subset('aft_qq', 'train') is True
    assert survival_plot_supported_for_subset('km', 'external') is True
    assert survival_plot_supported_for_subset('km', 'train_test_external') is True
    assert survival_plot_supported_for_subset('na', 'external') is True
    assert survival_plot_supported_for_subset('censoring_timeline', 'train') is True
    assert survival_plot_supported_for_subset('censoring_timeline', 'train_test') is True
    assert survival_plot_supported_for_subset('risk_km', 'train_test') is True
    assert survival_plot_supported_for_subset('risk_km', 'train_test_external') is True
    assert survival_plot_supported_for_subset('risk_distribution', 'external') is True
    assert survival_plot_supported_for_subset('risk_distribution', 'test_external') is True


def test_draw_td_auc_horizon_compare_overlays_pipelines():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {'AUC 1y | Test': 0.80, 'AUC 2y | Test': 0.70, 'AUC 3y | Test': 0.60}),
        ('#2', {'AUC 1y | Test': 0.75, 'AUC 2y | Test': 0.72, 'AUC 3y | Test': 0.68}),
    ]
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_compare_on_figure(
        fig, rows, splits=('Test',), footnote='Pipelines: #1 a   ·   #2 b',
    )
    assert ok
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    tick_labels = [t.get_text() for t in ax.get_xticklabels()]
    assert tick_labels == ['1y', '2y', '3y']
    line_labels = [ln.get_label() for ln in ax.get_lines() if ln.get_label() in ('#1', '#2')]
    assert line_labels == ['#1', '#2']
    plt.close(fig)


def test_draw_td_auc_horizon_compare_pales_other_pipeline():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {'AUC 1y | Test': 0.80, 'AUC 2y | Test': 0.70}),
        ('#2', {'AUC 1y | Test': 0.75, 'AUC 2y | Test': 0.72}),
    ]
    styles = [
        {'pale': False, 'alpha': 0.95, 'linewidth': 2.0, 'zorder': 4},
        {'pale': True, 'alpha': 0.30, 'linewidth': 1.3, 'zorder': 2},
    ]
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_compare_on_figure(
        fig, rows, splits=('Test',),
        colors_by_split={'Test': ['#e74c3c', '#27ae60']},
        pipeline_styles=styles,
    )
    assert ok
    lines = [ln for ln in fig.axes[0].get_lines() if ln.get_label() in ('#1', '#2')]
    by_label = {ln.get_label(): ln for ln in lines}
    assert abs(by_label['#1'].get_alpha() - 0.95) < 1e-6
    assert abs(by_label['#2'].get_alpha() - 0.30) < 1e-6
    assert by_label['#1'].get_zorder() > by_label['#2'].get_zorder()
    plt.close(fig)


def test_draw_td_auc_horizon_compare_show_values_respects_pale():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {'AUC 1y | Test': 0.80, 'AUC 2y | Test': 0.70, 'AUC 3y | Test': 0.60}),
        ('#2', {'AUC 1y | Test': 0.75, 'AUC 2y | Test': 0.72, 'AUC 3y | Test': 0.68}),
    ]
    styles = [
        {'pale': False, 'alpha': 0.95, 'linewidth': 2.0, 'zorder': 4},
        {'pale': True, 'alpha': 0.30, 'linewidth': 1.3, 'zorder': 2},
    ]
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_compare_on_figure(
        fig, rows, splits=('Test',), show_values=True, pipeline_styles=styles,
    )
    assert ok
    ax = fig.axes[0]
    value_labels = [
        t.get_text() for t in ax.texts
        if t.get_text().replace('.', '').replace('-', '').isdigit()
    ]
    assert len(value_labels) == 3
    plt.close(fig)


def test_draw_td_auc_horizon_compare_train_test_one_axes():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {
            'AUC 1y | Train': 0.85, 'AUC 2y | Train': 0.80,
            'AUC 1y | Test': 0.78, 'AUC 2y | Test': 0.70,
        }),
        ('#2', {
            'AUC 1y | Train': 0.82, 'AUC 2y | Train': 0.76,
            'AUC 1y | Test': 0.74, 'AUC 2y | Test': 0.68,
        }),
    ]
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_compare_on_figure(
        fig, rows, splits=('Train', 'Test', 'External'),
    )
    assert ok
    assert len(fig.axes) == 1
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert '#1 Train' in legend
    assert '#1 Test' in legend
    assert '#2 Train' in legend
    assert '#2 Test' in legend
    assert not any('External' in text for text in legend)
    plt.close(fig)


def test_compare_pipelines_registers_td_auc_horizon_chart():
    from shared.gui.visualization_gui import VisualizationGUI

    assert 'td_auc_horizon' in VisualizationGUI._SURVIVAL_PERFORMANCE_METRIC_CHART_TYPES
    assert 'td_auc_horizon' in VisualizationGUI._SURVIVAL_PERFORMANCE_LEGEND_CHART_TYPES
    assert 'td_auc_horizon' not in VisualizationGUI._SURVIVAL_PERFORMANCE_PLOT_STYLE_CHART_TYPES
    assert 'td_auc_horizon' in VisualizationGUI._COMBO_PAGE_CHART_TYPES
    assert 'td_auc_horizon' in VisualizationGUI._COMBO_PAGE_CURVE_CHART_TYPES


def _errorbar_count(ax) -> int:
    from matplotlib.container import ErrorbarContainer
    return sum(1 for c in ax.containers if isinstance(c, ErrorbarContainer))


def test_horizon_ci_bounds_from_compact_column():
    from survival_plots import SurvivalPlots

    row = {
        'AUC 1y | Test': 0.72,
        'AUC 1y 95% CI | Test': '[0.60, 0.80]',
        'AUC 2y | Test': 0.70,
        'AUC 2y 95% CI low | Test': 0.55,
        'AUC 2y 95% CI high | Test': 0.82,
    }
    bounds = SurvivalPlots._horizon_ci_bounds_for_split(row, 'AUC', 'Test', ['1y', '2y', '3y'])
    assert bounds[0] is not None
    assert abs(bounds[0][0] - 0.60) < 1e-9
    assert abs(bounds[0][1] - 0.80) < 1e-9
    assert bounds[1] is not None
    assert abs(bounds[1][0] - 0.55) < 1e-9
    assert bounds[2] is None


def test_draw_td_auc_profile_errorbars_when_ci_present():
    from survival_plots import SurvivalPlots, BOOTSTRAP_CI_LEGEND_LABEL

    row = {
        'AUC 1y | Test': 0.80,
        'AUC 2y | Test': 0.70,
        'AUC 3y | Test': 0.60,
        'AUC 1y 95% CI | Test': '[0.70, 0.88]',
        'AUC 2y 95% CI | Test': '[0.60, 0.78]',
        'AUC 3y 95% CI | Test': '[0.50, 0.70]',
    }
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_profile_on_figure(fig, row, split='Test')
    assert ok
    ax = fig.axes[0]
    assert _errorbar_count(ax) >= 1
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert BOOTSTRAP_CI_LEGEND_LABEL in legend
    plt.close(fig)


def test_draw_td_auc_profile_no_errorbars_without_ci():
    from survival_plots import SurvivalPlots, BOOTSTRAP_CI_LEGEND_LABEL

    row = {
        'AUC 1y | Test': 0.80,
        'AUC 2y | Test': 0.70,
        'AUC 3y | Test': 0.60,
    }
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_profile_on_figure(fig, row, split='Test')
    assert ok
    ax = fig.axes[0]
    assert _errorbar_count(ax) == 0
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert BOOTSTRAP_CI_LEGEND_LABEL not in legend
    plt.close(fig)


def test_draw_td_auc_compare_dodges_when_ci_present():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {
            'AUC 1y | Test': 0.80, 'AUC 2y | Test': 0.70,
            'AUC 1y 95% CI | Test': '[0.72, 0.86]',
            'AUC 2y 95% CI | Test': '[0.62, 0.76]',
        }),
        ('#2', {
            'AUC 1y | Test': 0.75, 'AUC 2y | Test': 0.72,
            'AUC 1y 95% CI | Test': '[0.68, 0.81]',
            'AUC 2y 95% CI | Test': '[0.64, 0.78]',
        }),
    ]
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_compare_on_figure(fig, rows, splits=('Test',))
    assert ok
    ax = fig.axes[0]
    assert _errorbar_count(ax) >= 2
    labeled = [ln for ln in ax.get_lines() if ln.get_label() in ('#1', '#2')]
    assert len(labeled) == 2
    x1 = labeled[0].get_xdata()
    x2 = labeled[1].get_xdata()
    assert abs(float(x1[0]) - float(x2[0])) > 0.01
    plt.close(fig)


def test_draw_td_auc_profile_connect_points_can_be_disabled():
    from survival_plots import SurvivalPlots

    row = {
        'AUC 1y | Test': 0.80,
        'AUC 2y | Test': 0.70,
        'AUC 3y | Test': 0.60,
        'AUC 1y 95% CI | Test': '[0.70, 0.88]',
        'AUC 2y 95% CI | Test': '[0.60, 0.78]',
        'AUC 3y 95% CI | Test': '[0.50, 0.70]',
    }
    plots = SurvivalPlots()
    fig = plt.figure(figsize=(8, 5))
    assert plots.draw_td_auc_horizon_profile_on_figure(
        fig, row, split='Test', connect_points=True,
    )
    series = [ln for ln in fig.axes[0].get_lines() if (ln.get_label() or '').endswith('td-AUC')]
    assert series
    assert all(ln.get_linestyle() not in ('None', '') for ln in series)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    assert plots.draw_td_auc_horizon_profile_on_figure(
        fig, row, split='Test', connect_points=False,
    )
    ax = fig.axes[0]
    series = [ln for ln in ax.get_lines() if (ln.get_label() or '').endswith('td-AUC')]
    assert series
    assert all(
        str(ln.get_linestyle()).lower() in ('none', '') or ln.get_linewidth() == 0
        for ln in series
    )
    assert _errorbar_count(ax) >= 1
    plt.close(fig)


def test_td_auc_horizon_toolbar_exposes_connect_points():
    from shared.gui.visualization_gui import VisualizationGUI

    assert VisualizationGUI._survival_toolbar_show_horizon_series_options('td_auc_horizon_both')
    assert VisualizationGUI._survival_toolbar_show_horizon_series_options('td_auc_horizon')
    assert not VisualizationGUI._survival_toolbar_show_horizon_series_options('km_test')
    assert not VisualizationGUI._survival_toolbar_show_horizon_series_options('discrimination_metrics')


def test_survival_models_plot_dialog_keeps_triple_split_categories():
    from shared.gui.visualization_gui import VisualizationGUI

    cats = VisualizationGUI._SURVIVAL_CALIBRATION_HORIZON_CATEGORIES
    assert 'calibration_horizon_all' in cats
    assert 'td_auc_horizon_all' in cats
    assert 'calibration_horizon_test_external' in cats
    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py')
    text = open(path, encoding='utf-8').read()
    show = text.split('def _show_survival_model_plot')[1].split('def ')[0]
    assert '_SURVIVAL_CALIBRATION_HORIZON_CATEGORIES' in show
    assert "'calibration'" in show.split('risk_km')[1].split('canvas = FigureCanvas')[0]


def test_draw_td_auc_profile_show_ci_can_be_disabled():
    from survival_plots import SurvivalPlots, BOOTSTRAP_CI_LEGEND_LABEL

    row = {
        'AUC 1y | Test': 0.80,
        'AUC 2y | Test': 0.70,
        'AUC 3y | Test': 0.60,
        'AUC 1y 95% CI | Test': '[0.70, 0.88]',
        'AUC 2y 95% CI | Test': '[0.60, 0.78]',
        'AUC 3y 95% CI | Test': '[0.50, 0.70]',
    }
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_td_auc_horizon_profile_on_figure(
        fig, row, split='Test', show_ci=False,
    )
    assert ok
    ax = fig.axes[0]
    assert _errorbar_count(ax) == 0
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert BOOTSTRAP_CI_LEGEND_LABEL not in legend
    series = [ln for ln in ax.get_lines() if (ln.get_label() or '').endswith('td-AUC')]
    assert series
    plt.close(fig)


def test_km_both_draws_train_and_test_side_by_side(tmp_path):
    from survival_plots import SurvivalPlots
    from survival_visualization import draw_live_line_ci_plot

    SurvivalPlots.persist_outcome_cache(
        str(tmp_path),
        np.array([5.0, 8.0, 12.0, 15.0], dtype=float),
        np.array([1, 0, 1, 0], dtype=int),
        np.array([4.0, 7.0, 10.0], dtype=float),
        np.array([1, 1, 0], dtype=int),
    )
    fig = plt.figure(figsize=(12, 5))
    ok = draw_live_line_ci_plot(
        fig, {}, str(tmp_path), 'km_both', subset_key='train_test',
    )
    assert ok
    assert len(fig.axes) >= 2
    titles = ' '.join(ax.get_title() or '' for ax in fig.axes)
    assert 'Train' in titles
    assert 'Test' in titles
    plt.close(fig)


def test_km_external_and_all_draw_from_outcome_cache(tmp_path):
    from survival_plots import SurvivalPlots
    from survival_visualization import draw_live_line_ci_plot

    SurvivalPlots.persist_outcome_cache(
        str(tmp_path),
        np.array([5.0, 8.0, 12.0, 15.0], dtype=float),
        np.array([1, 0, 1, 0], dtype=int),
        np.array([4.0, 7.0, 10.0], dtype=float),
        np.array([1, 1, 0], dtype=int),
        duration_external=np.array([6.0, 9.0, 14.0], dtype=float),
        event_external=np.array([1, 0, 1], dtype=int),
    )
    loaded = SurvivalPlots.load_outcome_cache(str(tmp_path))
    assert loaded is not None
    assert 'duration_external' in loaded
    assert len(loaded['duration_external']) == 3

    fig = plt.figure(figsize=(8, 5))
    ok = draw_live_line_ci_plot(
        fig, {}, str(tmp_path), 'km_external', subset_key='external',
    )
    assert ok
    titles = ' '.join(ax.get_title() or '' for ax in fig.axes)
    assert 'External' in titles
    plt.close(fig)

    fig = plt.figure(figsize=(16, 5))
    ok = draw_live_line_ci_plot(
        fig, {}, str(tmp_path), 'km_all', subset_key='train_test_external',
    )
    assert ok
    titles = ' '.join(ax.get_title() or '' for ax in fig.axes)
    assert 'Train' in titles
    assert 'Test' in titles
    assert 'External' in titles
    plt.close(fig)


def test_km_overlay_draws_splits_on_one_axes(tmp_path):
    from survival_plots import SurvivalPlots

    SurvivalPlots.persist_outcome_cache(
        str(tmp_path),
        np.array([5.0, 8.0, 12.0, 15.0], dtype=float),
        np.array([1, 0, 1, 0], dtype=int),
        np.array([4.0, 7.0, 10.0], dtype=float),
        np.array([1, 1, 0], dtype=int),
        duration_external=np.array([6.0, 9.0, 14.0], dtype=float),
        event_external=np.array([1, 0, 1], dtype=int),
    )
    outcomes = SurvivalPlots.load_outcome_cache(str(tmp_path))
    fig = plt.figure(figsize=(8, 5))
    ok = SurvivalPlots().draw_descriptive_split_overlay_on_figure(
        fig, outcomes, ('train', 'test', 'external'), kind='km',
    )
    assert ok
    legend = fig.axes[0].get_legend()
    labels = [t.get_text() for t in legend.get_texts()] if legend else []
    assert 'Train' in labels
    assert 'Test' in labels
    assert 'External' in labels
    plt.close(fig)
