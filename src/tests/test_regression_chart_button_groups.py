# -*- coding: utf-8 -*-
"""Regression Charts tab collapses metrics into Performance metrics launchers."""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def _regression_all_chart_buttons():
    """Mirror VisualizationGUI._get_chart_buttons_for_mode (regression branch)."""
    return [
        ("MAE", "mae", "#e74c3c", "tip"),
        ("MedAE", "medae", "#c0392b", "tip"),
        ("Max Error", "max_error", "#ff7675", "tip"),
        ("RMSE", "rmse", "#3498db", "tip"),
        ("MSLE", "msle", "#8e44ad", "tip"),
        ("RMSLE", "rmsle", "#9b59b6", "tip"),
        ("R²", "r2", "#27ae60", "tip"),
        ("Adjusted R²", "adjusted_r2", "#00796b", "tip"),
        ("Explained Variance", "explained_variance", "#26a69a", "tip"),
        ("Pearson Corr", "pearson_corr", "#2980b9", "tip"),
        ("Spearman Corr", "spearman_corr", "#5dade2", "tip"),
        ("CCC", "ccc", "#34495e", "tip"),
        ("Bias", "mean_residual_bias", "#7f8c8d", "tip"),
        ("MAPE", "mape", "#f39c12", "tip"),
        ("sMAPE", "smape", "#f1c40f", "tip"),
        ("MAE\nHeatmap", "heatmap_mae", "#e74c3c", "tip"),
        ("MedAE\nHeatmap", "heatmap_medae", "#c0392b", "tip"),
        ("Max Error\nHeatmap", "heatmap_max_error", "#ff7675", "tip"),
        ("RMSE\nHeatmap", "heatmap_rmse", "#6A1B9A", "tip"),
        ("MSLE\nHeatmap", "heatmap_msle", "#8e44ad", "tip"),
        ("RMSLE\nHeatmap", "heatmap_rmsle", "#9b59b6", "tip"),
        ("R²\nHeatmap", "heatmap_r2", "#00695C", "tip"),
        ("Adjusted R²\nHeatmap", "heatmap_adjusted_r2", "#00796b", "tip"),
        ("Expl. Var\nHeatmap", "heatmap_explained_variance", "#26a69a", "tip"),
        ("Pearson\nHeatmap", "heatmap_pearson_corr", "#2980b9", "tip"),
        ("Spearman\nHeatmap", "heatmap_spearman_corr", "#5dade2", "tip"),
        ("CCC\nHeatmap", "heatmap_ccc", "#34495e", "tip"),
        ("Bias\nHeatmap", "heatmap_mean_residual_bias", "#7f8c8d", "tip"),
        ("MAPE\nHeatmap", "heatmap_mape", "#E65100", "tip"),
        ("sMAPE\nHeatmap", "heatmap_smape", "#f39c12", "tip"),
    ]


def _regression_selected_chart_buttons():
    """Mirror VisualizationGUI._get_selected_chart_buttons_for_mode (regression)."""
    return [
        ("MAE", "mae_selected", "#e74c3c", "tip"),
        ("MedAE", "medae_selected", "#c0392b", "tip"),
        ("Max Error", "max_error_selected", "#ff7675", "tip"),
        ("RMSE", "rmse_selected", "#3498db", "tip"),
        ("MSLE", "msle_selected", "#8e44ad", "tip"),
        ("RMSLE", "rmsle_selected", "#9b59b6", "tip"),
        ("R²", "r2_selected", "#27ae60", "tip"),
        ("Adjusted R²", "adjusted_r2_selected", "#00796b", "tip"),
        ("Explained Var", "explained_variance_selected", "#26a69a", "tip"),
        ("Pearson Corr", "pearson_corr_selected", "#2980b9", "tip"),
        ("Spearman Corr", "spearman_corr_selected", "#5dade2", "tip"),
        ("CCC", "ccc_selected", "#34495e", "tip"),
        ("Bias", "mean_residual_bias_selected", "#7f8c8d", "tip"),
        ("MAPE", "mape_selected", "#f39c12", "tip"),
        ("sMAPE", "smape_selected", "#f1c40f", "tip"),
    ]


def test_regression_chart_groups_all_pipelines():
    from regression.regression_visualization import (
        REGRESSION_CHART_GROUP_ORDER,
        REGRESSION_METRIC_HEATMAP_GRID_TITLE,
        REGRESSION_METRIC_SWITCH_METRICS,
        group_regression_chart_button_specs,
        regression_chart_buttons_as_plot_specs,
        regression_chart_group_for_type,
    )

    buttons = _regression_all_chart_buttons()
    specs = regression_chart_buttons_as_plot_specs(buttons)
    grouped = group_regression_chart_button_specs(specs)
    titles = [title for title, _ in grouped]
    assert titles == [REGRESSION_METRIC_HEATMAP_GRID_TITLE]
    by_group = {title: [s[4] for s in items] for title, items in grouped}
    metrics = by_group[REGRESSION_METRIC_HEATMAP_GRID_TITLE]
    assert metrics[:15] == list(REGRESSION_METRIC_SWITCH_METRICS)
    assert metrics[15:] == [
        'heatmap_mae', 'heatmap_medae', 'heatmap_max_error', 'heatmap_rmse',
        'heatmap_msle', 'heatmap_rmsle', 'heatmap_r2', 'heatmap_adjusted_r2',
        'heatmap_explained_variance', 'heatmap_pearson_corr',
        'heatmap_spearman_corr', 'heatmap_ccc', 'heatmap_mean_residual_bias',
        'heatmap_mape', 'heatmap_smape',
    ]
    assert regression_chart_group_for_type('heatmap_rmse') == REGRESSION_METRIC_HEATMAP_GRID_TITLE
    assert titles == list(REGRESSION_CHART_GROUP_ORDER)


def test_regression_chart_groups_selected_pipelines():
    from regression.regression_visualization import (
        REGRESSION_METRIC_HEATMAP_GRID_TITLE,
        group_regression_chart_button_specs,
        regression_chart_buttons_as_plot_specs,
        regression_chart_group_for_type,
    )

    buttons = _regression_selected_chart_buttons()
    specs = regression_chart_buttons_as_plot_specs(buttons)
    grouped = group_regression_chart_button_specs(specs)
    by_group = {title: [s[4] for s in items] for title, items in grouped}
    assert list(by_group.keys()) == [REGRESSION_METRIC_HEATMAP_GRID_TITLE]
    assert by_group[REGRESSION_METRIC_HEATMAP_GRID_TITLE] == [
        'mae_selected', 'medae_selected', 'max_error_selected', 'rmse_selected',
        'msle_selected', 'rmsle_selected', 'r2_selected', 'adjusted_r2_selected',
        'explained_variance_selected', 'pearson_corr_selected',
        'spearman_corr_selected', 'ccc_selected', 'mean_residual_bias_selected',
        'mape_selected', 'smape_selected',
    ]
    assert regression_chart_group_for_type('r2_selected') == REGRESSION_METRIC_HEATMAP_GRID_TITLE
    assert regression_chart_group_for_type('mape_selected') == REGRESSION_METRIC_HEATMAP_GRID_TITLE


def test_group_regression_chart_button_specs_preserves_all_categories():
    from regression.regression_visualization import (
        group_regression_chart_button_specs,
        regression_chart_buttons_as_plot_specs,
    )

    buttons = _regression_all_chart_buttons()
    specs = regression_chart_buttons_as_plot_specs(buttons)
    flat = [s[4] for s in specs]
    grouped_cats = [
        s[4]
        for _title, items in group_regression_chart_button_specs(specs)
        for s in items
    ]
    assert sorted(grouped_cats) == sorted(flat)


def test_regression_metric_switch_and_heatmap_helpers():
    from regression.regression_visualization import (
        REGRESSION_HEATMAP_ALL_METRICS_CHART_TYPE,
        REGRESSION_HEATMAP_DEFAULT_ROW_DIM,
        REGRESSION_METRIC_SWITCH_LABELS,
        REGRESSION_METRIC_SWITCH_METRICS,
        regression_all_metrics_heatmap_default_axis_state,
        regression_heatmap_default_axis_state,
        regression_heatmap_dimension_values,
    )
    import pandas as pd

    assert REGRESSION_HEATMAP_ALL_METRICS_CHART_TYPE == 'heatmap_all_metrics'
    assert 'mae' in REGRESSION_METRIC_SWITCH_METRICS
    assert REGRESSION_METRIC_SWITCH_LABELS['rmse'] == 'RMSE'

    df = pd.DataFrame({
        'Regressor': ['Ridge', 'Lasso', 'Ridge'],
        'Feature Selection': ['None', 'None', 'RFE'],
        'Scaling Method': ['Standard', 'Standard', 'Standard'],
        'Imputation Algorithm': ['Mean', 'Mean', 'Mean'],
        'Cleaning Method': ['None', 'None', 'None'],
        'Dimensionality Reduction': ['None', 'None', 'None'],
    })
    dims = regression_heatmap_dimension_values(df)
    assert 'Regressor' in dims
    assert len(dims['Regressor']) == 2
    axis = regression_heatmap_default_axis_state(dims)
    assert axis['row_dim'] == REGRESSION_HEATMAP_DEFAULT_ROW_DIM
    all_axis = regression_all_metrics_heatmap_default_axis_state(dims)
    assert REGRESSION_HEATMAP_DEFAULT_ROW_DIM in all_axis['row_dims']
