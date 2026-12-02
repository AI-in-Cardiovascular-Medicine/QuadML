# -*- coding: utf-8 -*-
"""Survival Compare Pipelines metric charts (Visualization section A)."""
from __future__ import annotations

import os
import sys

_CODE_DIR = __file__.replace('\\', '/').rsplit('/tests/', 1)[0]
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_survival_selected_chart_buttons_include_cindex_and_calibration():
    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py')
    text = open(path, encoding='utf-8').read()
    assert "('performance_charts_btn', ('classification', 'regression', 'survival'))" in text
    assert "VIZ_STACK_PERFORMANCE" in text
    assert 'c_index_selected' in text
    assert 'uno_c_index_selected' in text
    assert 'discrimination_metrics_selected' in text
    assert 'mean_calibration_selected' in text
    assert 'ibs_selected' in text
    assert 'td_auc_selected' in text
    assert 'td_auc_horizon_selected' in text
    assert 'calibration_horizon_selected' in text
    assert 'create_survival_multi_combo_c_index_chart_for_dialog' in text
    assert 'create_survival_multi_combo_calibration_chart_for_dialog' in text
    assert 'create_survival_multi_combo_td_auc_chart_for_dialog' in text
    assert 'create_survival_multi_combo_td_auc_horizon_chart_for_dialog' in text
    assert 'create_survival_multi_combo_calibration_horizon_chart_for_dialog' in text
    # Compare-metric charts share Survival C-index bar helper + colors.
    assert '_plot_classification_train_test_bars' in text
    assert "_REGRESSION_BAR_TRAIN_COLOR" in text.split('def create_survival_multi_combo_c_index_chart_for_dialog')[1].split('def create_survival_multi_combo_calibration')[0]
    assert "_REGRESSION_BAR_TEST_COLOR" in text.split('def create_survival_multi_combo_calibration_chart_for_dialog')[1].split('def create_survival_multi_combo_td_auc')[0]
    cal = text.split('def create_survival_multi_combo_calibration_chart_for_dialog')[1].split('def create_survival_multi_combo_td_auc')[0]
    assert 'ax.axhline' in cal
    assert 'Ideal (' in cal
    assert '_annotate_regression_bar_values' in cal
    # Survival may open Performance Charts; only clustering mode is blocked.
    assert "if getattr(self.parent, 'current_mode', '') == 'clustering':" in text
    assert "in ('survival', 'clustering')" not in text.split('def _toggle_performance_charts_section')[1].split('def _toggle_')[0]

    selected = text.split('def _get_selected_chart_buttons_for_mode')[1].split('def _update_selected_chart_buttons_for_mode')[0]
    survival_block = selected.split("if current_mode == 'survival':")[1].split("if current_mode == 'clustering':")[0]
    assert 'median_survival_selected' not in survival_block
    assert 'correlation_selected' not in survival_block
    assert 'c_index_selected' in survival_block
    assert 'discrimination_metrics_selected' in survival_block
    assert 'td_auc_horizon_selected' in survival_block
    assert 'calibration_horizon_selected' in survival_block
    assert 'risk_vs_duration_selected' in survival_block
    assert 'aft_qq_selected' in survival_block
    assert 'aft_probability_selected' in survival_block
    assert 'aft_timeline_selected' in survival_block
    assert 'create_survival_multi_combo_risk_vs_duration_chart_for_dialog' in text
    assert 'create_survival_multi_combo_aft_chart_for_dialog' in text
    assert '_append_survival_overlay_pipeline_toolbar' in text
    assert "QCheckBox('Show selected only')" in text.split('def _append_survival_overlay_pipeline_toolbar')[1].split('def _append_classification_chart_font_toolbar')[0]
    assert 'apply_solo_pipeline_filter' in text
    assert '_append_chart_combo_page_inline' in text.split('def _append_survival_overlay_pipeline_toolbar')[1].split('def _append_classification_chart_font_toolbar')[0]
    assert 'start_index' in text.split('def _survival_compare_horizon_combo_rows')[1].split('def _survival_compare_horizon_colors')[0]
    assert 'survival_metrics_selected' not in survival_block
    assert 'create_survival_metrics_comparison_chart_for_dialog' not in text
    assert 'distribution_selected' not in survival_block
    assert '_render_survival_performance_chart_figure' in text
    assert '_SURVIVAL_PERFORMANCE_METRIC_CHART_TYPES' in text
    assert 'survival_perf_color_state' in text
    assert '_PALE_OTHER_OVERLAY_CHART_TYPES' in text
    assert "'decision_curve'" in text.split('_PALE_OTHER_OVERLAY_CHART_TYPES')[1].split('}')[0]
    assert "'td_auc_horizon'" in text.split('_PALE_OTHER_OVERLAY_CHART_TYPES')[1].split('}')[0]
    assert 'Pale other curves' in text
    assert 'show_pipeline_colors' in text.split('def _append_regression_color_palette_toolbar')[1].split('def _append_auc_fill_palette_toolbar')[0]
    # Multi-combo Calibration: Time/Bins on top; Whiskers/Shadow on bottom color row.
    redraw = text.split('def _redraw_survival_performance_chart():')[1].split(
        'if current_mode == \'survival\':',
    )[0]
    assert "base_chart_type == 'calibration'" in redraw
    assert 'calibration_horizon_state_legacy' in redraw
    assert 'show_curve_ci' in redraw
    cal_setup = text.split("elif base_chart_type == 'calibration':")[1].split(
        'self._render_survival_performance_chart_figure',
    )[0]
    assert 'include_overlay_toggles=False' in cal_setup
    assert "survival_perf_style_state.pop('show_values'" in text.split(
        "if base_chart_type == 'calibration':",
    )[1].split('if base_chart_type in (')[0]


def test_survival_mode_stack_allows_performance():
    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py')
    text = open(path, encoding='utf-8').read()
    # survival stack includes PERFORMANCE between WELCOME and SURVIVAL
    start = text.find("'survival': {")
    assert start > 0
    block = text[start:start + 200]
    assert 'VIZ_STACK_PERFORMANCE' in block


def test_performance_charts_combo_includes_descriptive_models_in_lists():
    """KM/NA stay in Compare / Side by Side lists; metric overlays still skip them."""
    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py')
    text = open(path, encoding='utf-8').read()
    assert 'def _filter_survival_metric_compare_results' in text
    populate = text.split('def _populate_pipeline_combo')[1].split('def _add_pipeline_to_comparison')[0]
    assert '_filter_survival_metric_compare_results' not in populate
    show_selected = text.split('def _show_selected_chart_by_type')[1].split('def ')[0]
    assert '_filter_survival_metric_compare_results' in show_selected
    assert "base_chart_type not in ('km', 'na')" in show_selected
    get_compare = text.split('def _get_survival_compare_pipeline_results')[1].split('def ')[0]
    assert '_filter_survival_metric_compare_results' not in get_compare
    assert '_all_survival_pipeline_csv_results' in get_compare


def test_compare_pipelines_enables_charts_with_one_combo():
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    assert viz._min_pipeline_comparisons_required() == 1
    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py')
    text = open(path, encoding='utf-8').read()
    sync = text.split('def _sync_selected_chart_buttons_enabled')[1].split('def ')[0]
    show = text.split('def _show_selected_chart_by_type')[1].split('def ')[0]
    assert '_min_pipeline_comparisons_required()' in sync
    assert '_min_pipeline_comparisons_required()' in show
    assert '>= 2' not in sync
    assert 'len(filtered_results) < 2' not in show
