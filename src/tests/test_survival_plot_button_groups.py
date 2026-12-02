# -*- coding: utf-8 -*-
"""Survival Models / Compare plot buttons are grouped by analysis purpose."""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
if _SURVIVAL_DIR not in sys.path:
    sys.path.insert(0, _SURVIVAL_DIR)


def test_survival_plot_groups_for_cox():
    from survival_visualization import (
        group_plot_button_specs,
        plot_button_specs_for_model,
        survival_plot_group_for_category,
    )

    specs = plot_button_specs_for_model('Cox Proportional Hazards')
    grouped = group_plot_button_specs(specs)
    titles = [title for title, _ in grouped]
    assert titles == [
        'Discrimination',
        'Calibration',
        'Clinical Utility',
        'Risk Stratification',
        'Cohort & Model Output Description',
    ]
    by_group = {title: {s[4] for s in items} for title, items in grouped}
    assert by_group['Discrimination'] == {
        'td_auc_horizon', 'discrimination_metrics', 'risk_vs_duration',
    }
    assert by_group['Calibration'] == {
        'calibration', 'calibration_slope', 'mean_calibration', 'ici', 'calibration_horizon',
    }
    assert by_group['Clinical Utility'] == {'decision_curve'}
    assert by_group['Risk Stratification'] == {'risk_km'}
    assert by_group['Cohort & Model Output Description'] == {
        'censoring_timeline', 'risk_distribution',
    }
    assert 'aft_qq' not in {s[4] for s in specs}
    assert survival_plot_group_for_category('calibration_slope') == 'Calibration'


def test_survival_plot_groups_place_aft_in_existing_sections():
    from survival_visualization import group_plot_button_specs, plot_button_specs_for_model

    specs = plot_button_specs_for_model('Weibull AFT')
    by_group = {
        title: {s[4] for s in items}
        for title, items in group_plot_button_specs(specs)
    }
    assert 'aft_qq' in by_group['Calibration']
    assert 'aft_probability' in by_group['Calibration']
    assert 'aft_timeline' in by_group['Risk Stratification']
    assert 'Baseline Curves' not in by_group


def test_survival_plot_groups_for_kaplan_meier():
    from survival_visualization import group_plot_button_specs, plot_button_specs_for_model

    specs = plot_button_specs_for_model('Kaplan-Meier')
    grouped = group_plot_button_specs(specs)
    assert [title for title, _ in grouped] == ['Baseline Curves']
    assert {s[4] for s in grouped[0][1]} == {'km'}


def test_group_plot_button_specs_preserves_all_categories():
    from survival_visualization import group_plot_button_specs, plot_button_specs_for_model

    specs = plot_button_specs_for_model('Log-Normal AFT')
    flat = [s[4] for s in specs]
    grouped_cats = [
        s[4]
        for _title, items in group_plot_button_specs(specs)
        for s in items
    ]
    assert sorted(grouped_cats) == sorted(flat)


def test_compare_pipeline_chart_buttons_group_like_models_plots():
    from survival_visualization import (
        chart_buttons_as_plot_specs,
        group_plot_button_specs,
        survival_plot_group_for_category,
    )

    buttons = [
        ('Kaplan-Meier', 'km_selected', '#00b894', ''),
        ('Nelson-Aalen', 'na_selected', '#00cec9', ''),
        ('Harrell C-index', 'c_index_selected', '#4a90d9', ''),
        ('Uno C-index', 'uno_c_index_selected', '#e67e22', ''),
        ('td-AUC', 'td_auc_selected', '#2980b9', ''),
        ('td-AUC vs Time', 'td_auc_horizon_selected', '#0984e3', ''),
        ('IBS', 'ibs_selected', '#c0392b', ''),
        ('Mean Calibration', 'mean_calibration_selected', '#27ae60', ''),
        ('Calibration Slope', 'calibration_slope_selected', '#16a085', ''),
        ('ICI', 'ici_selected', '#8e44ad', ''),
        ('Calibration vs Time', 'calibration_horizon_selected', '#6c5ce7', ''),
        ('Decision Curve', 'decision_curve_selected', '#1a7a4c', ''),
        ('Risk vs Duration', 'risk_vs_duration_selected', '#20c997', ''),
        ('AFT QQ Plot', 'aft_qq_selected', '#9b59b6', ''),
        ('AFT Probability P–P', 'aft_probability_selected', '#8e44ad', ''),
        ('AFT Accelerated Timeline', 'aft_timeline_selected', '#6c5ce7', ''),
    ]
    assert survival_plot_group_for_category('c_index_selected') == 'Discrimination'
    assert survival_plot_group_for_category('ibs_selected') == 'Discrimination'
    assert survival_plot_group_for_category('aft_qq_selected') == 'Calibration'
    assert survival_plot_group_for_category('aft_timeline_selected') == 'Risk Stratification'
    assert survival_plot_group_for_category('km_selected') == 'Baseline Curves'

    by_group = {
        title: {s[1] for s in items}
        for title, items in group_plot_button_specs(chart_buttons_as_plot_specs(buttons))
    }
    assert 'c_index_selected' in by_group['Discrimination']
    assert 'ibs_selected' in by_group['Discrimination']
    assert 'mean_calibration_selected' in by_group['Calibration']
    assert 'aft_qq_selected' in by_group['Calibration']
    assert 'decision_curve_selected' in by_group['Clinical Utility']
    assert 'aft_timeline_selected' in by_group['Risk Stratification']
    assert 'km_selected' in by_group['Baseline Curves']
    assert 'na_selected' in by_group['Baseline Curves']
