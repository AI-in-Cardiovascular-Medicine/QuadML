# -*- coding: utf-8 -*-
"""Calibration vs Time profile: readable x-axis labels + Visualization style toolbar."""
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


def test_horizon_labels_ignore_ci_and_overall_columns():
    from survival_plots import SurvivalPlots

    row = {
        'Mean Calibration | Test': -0.01,
        'Mean Calibration 95% CI | Test': '[ -0.1, 0.1 ]',
        'Mean Calibration 1y | Test': -0.05,
        'Mean Calibration 2y | Test': 0.02,
        'Mean Calibration 3y | Test': 0.01,
        'Mean Calibration 1y 95% CI | Test': '[ -0.2, 0.1 ]',
        'Calibration Slope 1y | Test': 0.9,
        'Calibration Slope 2y | Test': 1.1,
        'Calibration Slope 3y | Test': 1.0,
        'Integrated Calibration Index 1y | Test': 0.05,
        'Integrated Calibration Index 2y | Test': 0.04,
        'Integrated Calibration Index 3y | Test': 0.03,
        'Integrated Calibration Index 95% CI | Test': '[0, 0.1]',
    }
    labels = SurvivalPlots._horizon_labels_from_metrics(row, 'Test')
    assert labels == ['1y', '2y', '3y']


def test_draw_calibration_horizon_profile_readable_xticks():
    from survival_plots import SurvivalPlots

    row = {
        'Mean Calibration 1y | Test': -0.05,
        'Mean Calibration 2y | Test': 0.02,
        'Mean Calibration 3y | Test': 0.01,
        'Mean Calibration 4y | Test': -0.02,
        'Mean Calibration 5y | Test': 0.03,
        'Mean Calibration 95% CI | Test': '[0, 1]',
        'Calibration Slope 1y | Test': 0.8,
        'Calibration Slope 2y | Test': 0.9,
        'Calibration Slope 3y | Test': 1.0,
        'Calibration Slope 4y | Test': 1.1,
        'Calibration Slope 5y | Test': 0.95,
        'Integrated Calibration Index 1y | Test': 0.1,
        'Integrated Calibration Index 2y | Test': 0.08,
        'Integrated Calibration Index 3y | Test': 0.07,
        'Integrated Calibration Index 4y | Test': 0.06,
        'Integrated Calibration Index 5y | Test': 0.05,
    }
    fig = plt.figure(figsize=(12, 4))
    ok = SurvivalPlots().draw_calibration_horizon_profile_on_figure(
        fig, row, split='Test', show_values=True, font_size=10,
    )
    assert ok
    axes = fig.axes
    assert len(axes) == 3
    tick_labels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert tick_labels == ['1y', '2y', '3y', '4y', '5y']
    plt.close(fig)


def test_draw_calibration_horizon_crowded_xticks_thin_day_labels():
    """Many mixed day/year horizons must not paint every label in a narrow panel."""
    from survival_plots import SurvivalPlots

    horizons = ['30d', '90d', '180d', '1y', '1240d', '2170d', '3100d', '4030d', '4960d']
    row = {}
    for lb in horizons:
        row[f'Mean Calibration {lb} | Test'] = 1.0
        row[f'Calibration Slope {lb} | Test'] = 1.0
        row[f'Integrated Calibration Index {lb} | Test'] = 0.01
    # Side-by-Side style narrow figure with 3 metric panels
    fig = plt.figure(figsize=(6.2, 4.0))
    ok = SurvivalPlots().draw_calibration_horizon_profile_on_figure(
        fig, row, split='Test', font_size=7,
    )
    assert ok
    tick_labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert tick_labels[0] == '30d'
    assert tick_labels[-1] == '4960d'
    assert '1y' in tick_labels
    # Odd-indexed day-only labels are cleared when crowded
    assert tick_labels.count('') >= 2
    visible = [t for t in tick_labels if t]
    assert len(visible) < len(horizons)
    rotations = [t.get_rotation() for t in fig.axes[0].get_xticklabels() if t.get_text()]
    assert rotations and max(rotations) >= 45
    plt.close(fig)


def test_side_by_side_single_c_index_bar_is_not_wall_to_wall():
    """One combo / one split should keep a slender bar with padded x-limits."""
    import pandas as pd
    from survival_plots import SurvivalPlots

    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Imputation Algorithm': 'Simple Imputation_mean',
        'Scaling Method': 'Standard Scaler',
        'Harrell C-index | Test': 0.70,
        'Harrell C-index 95% CI | Test': '[0.61, 0.78]',
    }
    fig = plt.figure(figsize=(5.2, 4.4))
    ok = SurvivalPlots().draw_model_c_index_comparison_on_figure(
        fig, pd.DataFrame([row]), 'Cox Proportional Hazards',
        grouped=True, metric='harrell', show_values=True,
        splits=('Test',),
    )
    assert ok
    ax = fig.axes[0]
    bars = [p for p in ax.patches if getattr(p, 'get_width', None)]
    assert bars
    assert bars[0].get_width() <= 0.35
    lo, hi = ax.get_xlim()
    assert hi - lo >= 1.5
    plt.close(fig)


def test_draw_calibration_horizon_profile_external_split():
    from survival_plots import SurvivalPlots

    row = {
        'Mean Calibration 1y | External': 0.95,
        'Mean Calibration 2y | External': 1.02,
        'Calibration Slope 1y | External': 0.9,
        'Calibration Slope 2y | External': 1.05,
        'Integrated Calibration Index 1y | External': 0.04,
        'Integrated Calibration Index 2y | External': 0.03,
    }
    fig = plt.figure(figsize=(10, 4))
    ok = SurvivalPlots().draw_calibration_horizon_profile_on_figure(
        fig, row, split='External',
    )
    assert ok
    title = fig._suptitle.get_text().lower() if fig._suptitle is not None else ''
    assert 'external' in title
    plt.close(fig)


def test_cal_horizon_categories_in_style_toolbar():
    from shared.gui.visualization_gui import VisualizationGUI

    for cat in ('calibration_horizon_test', 'calibration_horizon_train'):
        assert cat in VisualizationGUI._SURVIVAL_BAR_COLOR_CATEGORIES
        assert cat in VisualizationGUI._SURVIVAL_STYLE_TOOLBAR_CATEGORIES
        assert VisualizationGUI._survival_toolbar_show_legend(cat)
        assert VisualizationGUI._survival_toolbar_show_values(cat)
        assert VisualizationGUI._survival_toolbar_show_horizon_series_options(cat)
        assert VisualizationGUI._survival_chart_supports_color_toolbar(cat, live_curve=False)

    assert (
        VisualizationGUI._survival_chart_data_type('calibration_horizon_test')
        == VisualizationGUI._CHART_DATA_TEST_ONLY
    )
    assert (
        VisualizationGUI._survival_chart_data_type('calibration_horizon_external')
        == VisualizationGUI._CHART_DATA_EXTERNAL_ONLY
    )
    assert VisualizationGUI._viz_chart_includes_external(
        VisualizationGUI._survival_chart_data_type('calibration_horizon_external')
    )
    assert not VisualizationGUI._viz_chart_includes_train(
        VisualizationGUI._survival_chart_data_type('calibration_horizon_test')
    )
    assert not VisualizationGUI._viz_chart_includes_test(
        VisualizationGUI._survival_chart_data_type('calibration_horizon_train')
    )


def test_draw_calibration_horizon_compare_overlays_pipelines():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {
            'Mean Calibration 1y | Test': -0.05,
            'Mean Calibration 2y | Test': 0.02,
            'Calibration Slope 1y | Test': 0.9,
            'Calibration Slope 2y | Test': 1.1,
            'Integrated Calibration Index 1y | Test': 0.05,
            'Integrated Calibration Index 2y | Test': 0.04,
        }),
        ('#2', {
            'Mean Calibration 1y | Test': 0.01,
            'Mean Calibration 2y | Test': 0.03,
            'Calibration Slope 1y | Test': 1.0,
            'Calibration Slope 2y | Test': 0.95,
            'Integrated Calibration Index 1y | Test': 0.02,
            'Integrated Calibration Index 2y | Test': 0.03,
        }),
    ]
    fig = plt.figure(figsize=(12, 4.5))
    ok = SurvivalPlots().draw_calibration_horizon_compare_on_figure(
        fig, rows, splits=('Test',),
    )
    assert ok
    assert len(fig.axes) == 3
    first = fig.axes[0]
    tick_labels = [t.get_text() for t in first.get_xticklabels()]
    assert tick_labels == ['1y', '2y']
    line_labels = [ln.get_label() for ln in first.get_lines() if ln.get_label() in ('#1', '#2')]
    assert line_labels == ['#1', '#2']
    plt.close(fig)


def test_draw_calibration_horizon_compare_train_test_one_row():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {
            'Mean Calibration 1y | Train': 0.02,
            'Mean Calibration 2y | Train': 0.01,
            'Mean Calibration 1y | Test': -0.05,
            'Mean Calibration 2y | Test': 0.02,
            'Calibration Slope 1y | Train': 1.1,
            'Calibration Slope 2y | Train': 1.05,
            'Calibration Slope 1y | Test': 0.9,
            'Calibration Slope 2y | Test': 1.1,
            'Integrated Calibration Index 1y | Train': 0.03,
            'Integrated Calibration Index 2y | Train': 0.02,
            'Integrated Calibration Index 1y | Test': 0.05,
            'Integrated Calibration Index 2y | Test': 0.04,
        }),
        ('#2', {
            'Mean Calibration 1y | Train': 0.00,
            'Mean Calibration 2y | Train': 0.01,
            'Mean Calibration 1y | Test': 0.01,
            'Mean Calibration 2y | Test': 0.03,
            'Calibration Slope 1y | Train': 1.0,
            'Calibration Slope 2y | Train': 0.98,
            'Calibration Slope 1y | Test': 1.0,
            'Calibration Slope 2y | Test': 0.95,
            'Integrated Calibration Index 1y | Train': 0.01,
            'Integrated Calibration Index 2y | Train': 0.02,
            'Integrated Calibration Index 1y | Test': 0.02,
            'Integrated Calibration Index 2y | Test': 0.03,
        }),
    ]
    fig = plt.figure(figsize=(12, 4.5))
    ok = SurvivalPlots().draw_calibration_horizon_compare_on_figure(
        fig, rows, splits=('Train', 'Test', 'External'),
    )
    assert ok
    assert len(fig.axes) == 3
    legend = [t.get_text() for t in fig.axes[-1].get_legend().get_texts()]
    assert '#1 Train' in legend
    assert '#1 Test' in legend
    assert '#2 Train' in legend
    assert '#2 Test' in legend
    assert not any('External' in text for text in legend)
    plt.close(fig)


def test_compare_pipelines_registers_calibration_horizon_chart():
    from shared.gui.visualization_gui import VisualizationGUI

    assert 'calibration_horizon' in VisualizationGUI._SURVIVAL_PERFORMANCE_METRIC_CHART_TYPES
    assert 'calibration_horizon' in VisualizationGUI._SURVIVAL_PERFORMANCE_LEGEND_CHART_TYPES
    assert 'calibration_horizon' not in VisualizationGUI._SURVIVAL_PERFORMANCE_PLOT_STYLE_CHART_TYPES
    assert 'calibration_horizon' in VisualizationGUI._COMBO_PAGE_CHART_TYPES


def _errorbar_count(ax) -> int:
    from matplotlib.container import ErrorbarContainer
    return sum(1 for c in ax.containers if isinstance(c, ErrorbarContainer))


def test_draw_calibration_horizon_profile_errorbars_when_ci_present():
    from survival_plots import SurvivalPlots, BOOTSTRAP_CI_LEGEND_LABEL

    row = {
        'Mean Calibration 1y | Test': -0.05,
        'Mean Calibration 2y | Test': 0.02,
        'Mean Calibration 3y | Test': 0.01,
        'Mean Calibration 1y 95% CI | Test': '[-0.12, 0.04]',
        'Mean Calibration 2y 95% CI | Test': '[-0.03, 0.08]',
        'Mean Calibration 3y 95% CI | Test': '[-0.04, 0.06]',
        'Calibration Slope 1y | Test': 0.8,
        'Calibration Slope 2y | Test': 0.9,
        'Calibration Slope 3y | Test': 1.0,
        'Calibration Slope 1y 95% CI | Test': '[0.6, 1.0]',
        'Calibration Slope 2y 95% CI | Test': '[0.7, 1.1]',
        'Calibration Slope 3y 95% CI | Test': '[0.8, 1.2]',
        'Integrated Calibration Index 1y | Test': 0.1,
        'Integrated Calibration Index 2y | Test': 0.08,
        'Integrated Calibration Index 3y | Test': 0.07,
        'Integrated Calibration Index 1y 95% CI | Test': '[0.04, 0.16]',
        'Integrated Calibration Index 2y 95% CI | Test': '[0.03, 0.14]',
        'Integrated Calibration Index 3y 95% CI | Test': '[0.02, 0.12]',
    }
    fig = plt.figure(figsize=(12, 4))
    ok = SurvivalPlots().draw_calibration_horizon_profile_on_figure(fig, row, split='Test')
    assert ok
    assert len(fig.axes) == 3
    assert all(_errorbar_count(ax) >= 1 for ax in fig.axes)
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert BOOTSTRAP_CI_LEGEND_LABEL in legend
    plt.close(fig)


def test_calibration_horizon_ylim_starts_at_zero_for_slope_and_ici():
    """Slope must not autoscale into about [0.92, 1.06]; ICI floor stays at 0."""
    from survival_plots import SurvivalPlots

    row = {
        'Mean Calibration 1y | Test': 1.01,
        'Mean Calibration 2y | Test': 1.02,
        'Mean Calibration 1y 95% CI | Test': '[0.95, 1.08]',
        'Mean Calibration 2y 95% CI | Test': '[0.96, 1.09]',
        'Calibration Slope 1y | Test': 0.99,
        'Calibration Slope 2y | Test': 0.99,
        'Calibration Slope 1y 95% CI | Test': '[0.92, 1.06]',
        'Calibration Slope 2y 95% CI | Test': '[0.92, 1.06]',
        'Integrated Calibration Index 1y | Test': 0.0,
        'Integrated Calibration Index 2y | Test': 0.01,
        'Integrated Calibration Index 1y 95% CI | Test': '[0.0, 0.03]',
        'Integrated Calibration Index 2y 95% CI | Test': '[0.0, 0.02]',
    }
    fig = plt.figure(figsize=(12, 4))
    ok = SurvivalPlots().draw_calibration_horizon_profile_on_figure(fig, row, split='Test')
    assert ok
    # Panel order: Mean Cal, Slope, ICI
    slope_lo, slope_hi = fig.axes[1].get_ylim()
    ici_lo, ici_hi = fig.axes[2].get_ylim()
    plt.close(fig)
    assert abs(slope_lo) < 1e-9
    assert slope_hi > 1.0
    assert abs(ici_lo) < 1e-9
    assert ici_hi > 0.03


def test_draw_calibration_horizon_compare_dodges_when_ci_present():
    from survival_plots import SurvivalPlots

    rows = [
        ('#1', {
            'Mean Calibration 1y | Test': -0.05,
            'Mean Calibration 2y | Test': 0.02,
            'Mean Calibration 1y 95% CI | Test': '[-0.12, 0.04]',
            'Mean Calibration 2y 95% CI | Test': '[-0.03, 0.08]',
            'Calibration Slope 1y | Test': 0.9,
            'Calibration Slope 2y | Test': 1.1,
            'Integrated Calibration Index 1y | Test': 0.05,
            'Integrated Calibration Index 2y | Test': 0.04,
        }),
        ('#2', {
            'Mean Calibration 1y | Test': 0.01,
            'Mean Calibration 2y | Test': 0.03,
            'Mean Calibration 1y 95% CI | Test': '[-0.04, 0.06]',
            'Mean Calibration 2y 95% CI | Test': '[-0.02, 0.07]',
            'Calibration Slope 1y | Test': 1.0,
            'Calibration Slope 2y | Test': 0.95,
            'Integrated Calibration Index 1y | Test': 0.02,
            'Integrated Calibration Index 2y | Test': 0.03,
        }),
    ]
    fig = plt.figure(figsize=(12, 4.5))
    ok = SurvivalPlots().draw_calibration_horizon_compare_on_figure(
        fig, rows, splits=('Test',),
    )
    assert ok
    first = fig.axes[0]
    assert _errorbar_count(first) >= 1
    labeled = [ln for ln in first.get_lines() if ln.get_label() in ('#1', '#2')]
    assert len(labeled) == 2
    assert abs(float(labeled[0].get_xdata()[0]) - float(labeled[1].get_xdata()[0])) > 0.01
    plt.close(fig)


def test_draw_calibration_horizon_profile_connect_points_can_be_disabled():
    from survival_plots import SurvivalPlots

    row = {
        'Mean Calibration 1y | Test': -0.05,
        'Mean Calibration 2y | Test': 0.02,
        'Mean Calibration 1y 95% CI | Test': '[-0.12, 0.04]',
        'Mean Calibration 2y 95% CI | Test': '[-0.03, 0.08]',
        'Calibration Slope 1y | Test': 0.8,
        'Calibration Slope 2y | Test': 0.9,
        'Calibration Slope 1y 95% CI | Test': '[0.6, 1.0]',
        'Calibration Slope 2y 95% CI | Test': '[0.7, 1.1]',
        'Integrated Calibration Index 1y | Test': 0.1,
        'Integrated Calibration Index 2y | Test': 0.08,
        'Integrated Calibration Index 1y 95% CI | Test': '[0.04, 0.16]',
        'Integrated Calibration Index 2y 95% CI | Test': '[0.03, 0.14]',
    }
    fig = plt.figure(figsize=(12, 4))
    ok = SurvivalPlots().draw_calibration_horizon_profile_on_figure(
        fig, row, split='Test', connect_points=False,
    )
    assert ok
    assert all(_errorbar_count(ax) >= 1 for ax in fig.axes)
    for ax in fig.axes:
        series = [ln for ln in ax.get_lines() if 'values' in (ln.get_label() or '')]
        assert series
        assert all(
            str(ln.get_linestyle()).lower() in ('none', '') or ln.get_linewidth() == 0
            for ln in series
        )
    plt.close(fig)


def test_draw_calibration_horizon_profile_show_ci_can_be_disabled():
    from survival_plots import SurvivalPlots, BOOTSTRAP_CI_LEGEND_LABEL

    row = {
        'Mean Calibration 1y | Test': -0.05,
        'Mean Calibration 2y | Test': 0.02,
        'Mean Calibration 1y 95% CI | Test': '[-0.12, 0.04]',
        'Mean Calibration 2y 95% CI | Test': '[-0.03, 0.08]',
        'Calibration Slope 1y | Test': 0.8,
        'Calibration Slope 2y | Test': 0.9,
        'Calibration Slope 1y 95% CI | Test': '[0.6, 1.0]',
        'Calibration Slope 2y 95% CI | Test': '[0.7, 1.1]',
        'Integrated Calibration Index 1y | Test': 0.1,
        'Integrated Calibration Index 2y | Test': 0.08,
        'Integrated Calibration Index 1y 95% CI | Test': '[0.04, 0.16]',
        'Integrated Calibration Index 2y 95% CI | Test': '[0.03, 0.14]',
    }
    fig = plt.figure(figsize=(12, 4))
    ok = SurvivalPlots().draw_calibration_horizon_profile_on_figure(
        fig, row, split='Test', show_ci=False,
    )
    assert ok
    assert all(_errorbar_count(ax) == 0 for ax in fig.axes)
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert BOOTSTRAP_CI_LEGEND_LABEL not in legend
    plt.close(fig)


def test_calibration_horizon_both_draws_train_and_test_live():
    from survival_visualization import draw_live_calibration_horizon_profile

    row = {
        'Survival Model': 'Cox PH',
        'Mean Calibration 1y | Train': 1.02,
        'Mean Calibration 2y | Train': 0.98,
        'Mean Calibration 1y | Test': 0.90,
        'Mean Calibration 2y | Test': 0.88,
        'Calibration Slope 1y | Train': 1.05,
        'Calibration Slope 2y | Train': 1.01,
        'Calibration Slope 1y | Test': 0.92,
        'Calibration Slope 2y | Test': 0.85,
        'Integrated Calibration Index 1y | Train': 0.04,
        'Integrated Calibration Index 2y | Train': 0.05,
        'Integrated Calibration Index 1y | Test': 0.08,
        'Integrated Calibration Index 2y | Test': 0.09,
    }
    fig = plt.figure(figsize=(12, 4))
    ok = draw_live_calibration_horizon_profile(
        fig, [{'type': 'csv', 'data': row}], '', row,
        category='calibration_horizon_both',
    )
    assert ok
    legend_texts = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            legend_texts.extend(t.get_text().strip() for t in legend.get_texts())
    assert any('Train' in t for t in legend_texts)
    assert any('Test' in t for t in legend_texts)
    plt.close(fig)
