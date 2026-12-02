# -*- coding: utf-8 -*-
"""
Load and resolve regression diagnostic plots for VisualizationGUI.

Data layer between saved regression run outputs and the Visualization tab: finds
the results root and per-regressor folders (including ``external_folder``),
resolves pipeline stems used during ML search, and loads PNGs or
``y_true``/``y_pred`` arrays from ``*_plot_cache.npz`` (with legacy per-plot NPZ
and filename-stem fallbacks).

Categories: ``residuals_vs_predicted``, ``residual_distribution_hist``,
``residual_distribution_qq``, ``prediction_error_distribution``. When interactive
caches are missing, ``draw_saved_regression_plots`` shows the saved PNGs; live
redraw uses ``regression_plots.RegressionPlots``.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared.results.abbreviations import (
    format_pipeline_component_display,
    format_results_pipeline_header,
    prepare_pipeline_row_data,
    safe_pipeline_filename_stem,
)

REGRESSION_DIAGNOSTIC_CATEGORIES = frozenset({
    'residuals_vs_predicted',
    'residual_distribution_hist',
    'residual_distribution_qq',
    'prediction_error_distribution',
    'actual_vs_predicted',
    'scale_location',
})

# Residuals vs Feature needs per-sample feature values, not just y_true/y_pred, so it
# reads the "selected features {split}.csv" export instead of the shared plot cache and
# is handled separately from REGRESSION_DIAGNOSTIC_CATEGORIES (no npz-based live redraw).
REGRESSION_RESIDUALS_VS_FEATURE_CATEGORY = 'residuals_vs_feature'

REGRESSION_SUBSET_CHOICES = ('train', 'test', 'external', 'both')

REGRESSION_PLOT_BUTTON_SPECS = (
    (
        'Residuals vs Predicted',
        'residuals_vs_predicted',
        '#e74c3c',
        'Scatter of residuals against predicted values for the selected split.',
    ),
    (
        'Residual Distribution (Histogram)',
        'residual_distribution_hist',
        '#3498db',
        'Histogram of residuals with fitted normal curve.',
    ),
    (
        'Q-Q Plot of Residuals',
        'residual_distribution_qq',
        '#9b59b6',
        'Normal probability plot of residuals vs N(0,1) quantiles; compare to the fitted normal line.',
    ),
    (
        'Absolute Error Distribution',
        'prediction_error_distribution',
        '#16a085',
        'Histogram of absolute prediction errors.',
    ),
    (
        'True vs Predicted',
        'actual_vs_predicted',
        '#2ecc71',
        'Scatter of actual vs. predicted values with a 45° reference line — shows '
        'overall fit quality and bias at the high/low ends.',
    ),
    (
        'Scale-Location',
        'scale_location',
        '#f39c12',
        '√|standardized residuals| vs. predicted, with a LOWESS trend — highlights '
        'heteroscedasticity more clearly than residuals vs. predicted.',
    ),
    (
        'Residuals vs Feature',
        REGRESSION_RESIDUALS_VS_FEATURE_CATEGORY,
        '#8e44ad',
        'Residuals against a feature you pick — catches feature-specific miscalibration '
        'that residuals vs. predicted can miss.',
    ),
)

# Colors for the collapsed Metric Comparison / Heatmap launcher buttons.
REGRESSION_METRIC_COMPARISON_COLOR = '#2A6F97'
REGRESSION_HEATMAP_ONE_METRIC_COLOR = '#014F86'
REGRESSION_HEATMAP_ALL_METRICS_COLOR = '#52796F'

# Collapsed group: 3 launchers + Metric: dropdown (mirrors Classification).
REGRESSION_METRIC_HEATMAP_GRID_TITLE = 'Performance metrics'

REGRESSION_CHART_GROUP_ORDER: Tuple[str, ...] = (
    REGRESSION_METRIC_HEATMAP_GRID_TITLE,
)

# Empty: launchers are flat and no code reads paired rows.
REGRESSION_COMPARE_PAIRED_ROW_GROUPS: Tuple[Tuple[str, str], ...] = ()

REGRESSION_METRIC_SWITCH_LABELS: Dict[str, str] = {
    'mae': 'MAE',
    'medae': 'MedAE',
    'max_error': 'Max Error',
    'rmse': 'RMSE',
    'msle': 'MSLE',
    'rmsle': 'RMSLE',
    'r2': 'R²',
    'adjusted_r2': 'Adjusted R²',
    'explained_variance': 'Explained Variance',
    'pearson_corr': 'Pearson Corr',
    'spearman_corr': 'Spearman Corr',
    'ccc': 'CCC',
    'mean_residual_bias': 'Bias',
    'mape': 'MAPE',
    'smape': 'sMAPE',
}

REGRESSION_CHART_TYPE_TO_GROUP: Dict[str, str] = {
    'mae': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_mae': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'medae': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_medae': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'max_error': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_max_error': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'rmse': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_rmse': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'msle': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_msle': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'rmsle': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_rmsle': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'r2': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_r2': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'adjusted_r2': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_adjusted_r2': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'explained_variance': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_explained_variance': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'pearson_corr': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_pearson_corr': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'spearman_corr': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_spearman_corr': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'ccc': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_ccc': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'mean_residual_bias': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_mean_residual_bias': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'mape': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_mape': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'smape': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    'heatmap_smape': REGRESSION_METRIC_HEATMAP_GRID_TITLE,
}

# Display order: every metric bar first, then matching heatmaps (like Classification).
REGRESSION_CHART_TYPE_ORDER: Tuple[str, ...] = (
    'mae',
    'medae',
    'max_error',
    'rmse',
    'msle',
    'rmsle',
    'r2',
    'adjusted_r2',
    'explained_variance',
    'pearson_corr',
    'spearman_corr',
    'ccc',
    'mean_residual_bias',
    'mape',
    'smape',
    'heatmap_mae',
    'heatmap_medae',
    'heatmap_max_error',
    'heatmap_rmse',
    'heatmap_msle',
    'heatmap_rmsle',
    'heatmap_r2',
    'heatmap_adjusted_r2',
    'heatmap_explained_variance',
    'heatmap_pearson_corr',
    'heatmap_spearman_corr',
    'heatmap_ccc',
    'heatmap_mean_residual_bias',
    'heatmap_mape',
    'heatmap_smape',
)

# Base metrics behind the "Metric:" switcher combo.
REGRESSION_METRIC_SWITCH_METRICS: Tuple[str, ...] = tuple(
    ct for ct in REGRESSION_CHART_TYPE_ORDER
    if not ct.startswith('heatmap_')
    and REGRESSION_CHART_TYPE_TO_GROUP.get(ct) == REGRESSION_METRIC_HEATMAP_GRID_TITLE
)

REGRESSION_HEATMAP_DIMENSIONS: Tuple[Tuple[str, str], ...] = (
    ('Regressor', 'Model'),
    ('Feature Selection', 'Feature Selection'),
    ('Dimensionality Reduction', 'Dimensionality Reduction'),
    ('Scaling Method', 'Scaling'),
    ('Imputation Algorithm', 'Imputation'),
    ('Cleaning Method', 'Cleaning'),
)
REGRESSION_HEATMAP_DIMENSION_LABELS: Dict[str, str] = dict(REGRESSION_HEATMAP_DIMENSIONS)
REGRESSION_HEATMAP_DEFAULT_ROW_DIM = 'Regressor'
REGRESSION_HEATMAP_DEFAULT_COL_DIM = 'Feature Selection'
REGRESSION_HEATMAP_CAPTION_DIMENSION_ORDER: Tuple[str, ...] = (
    'Cleaning Method',
    'Imputation Algorithm',
    'Scaling Method',
    'Feature Selection',
    'Dimensionality Reduction',
    'Regressor',
)
REGRESSION_HEATMAP_NO_OP_DISPLAY_VALUES: Dict[str, str] = {
    'Cleaning Method': 'No cleaning',
    'Scaling Method': 'No scaling',
    'Feature Selection': 'No selection',
    'Dimensionality Reduction': 'No DR',
}
REGRESSION_HEATMAP_ALL_METRICS_CHART_TYPE = 'heatmap_all_metrics'

_REGRESSION_CHART_TYPE_ORDER_INDEX = {
    chart_type: index for index, chart_type in enumerate(REGRESSION_CHART_TYPE_ORDER)
}


def _normalize_regression_chart_type(chart_type: str) -> str:
    return (chart_type or '').strip().lower().replace('_selected', '')


def regression_chart_group_for_type(chart_type: str) -> str:
    """Return the Visualization UI group title for a regression chart id."""
    return REGRESSION_CHART_TYPE_TO_GROUP.get(
        _normalize_regression_chart_type(chart_type),
        REGRESSION_METRIC_HEATMAP_GRID_TITLE,
    )


def regression_heatmap_dimension_values(df) -> Dict[str, List[str]]:
    """Distinct display-formatted values per regression pipeline dimension."""
    values: Dict[str, List[str]] = {}
    if df is None or getattr(df, 'empty', True):
        return values
    for column, _label in REGRESSION_HEATMAP_DIMENSIONS:
        if column not in df.columns:
            continue
        seen: List[str] = []
        seen_set = set()
        for raw in df[column]:
            display = format_pipeline_component_display(
                raw, column=column, mode='regression',
            )
            if not display or display == 'N/A':
                continue
            if display not in seen_set:
                seen_set.add(display)
                seen.append(display)
        if seen:
            values[column] = seen
    return values


def regression_heatmap_constant_dimensions(
    dim_values: Dict[str, List[str]],
) -> Dict[str, str]:
    return {dim: values[0] for dim, values in dim_values.items() if len(values) == 1}


def regression_heatmap_default_axis_state(dim_values: Dict[str, List[str]]) -> Dict[str, Any]:
    constant = regression_heatmap_constant_dimensions(dim_values)
    non_constant = [
        column for column, _label in REGRESSION_HEATMAP_DIMENSIONS
        if column in dim_values and column not in constant
    ]
    row_dim = (
        REGRESSION_HEATMAP_DEFAULT_ROW_DIM
        if REGRESSION_HEATMAP_DEFAULT_ROW_DIM in non_constant
        else (non_constant[0] if non_constant else None)
    )
    remaining = [column for column in non_constant if column != row_dim]
    col_dim = (
        REGRESSION_HEATMAP_DEFAULT_COL_DIM
        if REGRESSION_HEATMAP_DEFAULT_COL_DIM in remaining
        else (remaining[0] if remaining else None)
    )
    fixed = {
        column: dim_values[column][0]
        for column in non_constant
        if column not in (row_dim, col_dim)
    }
    return {'row_dim': row_dim, 'col_dim': col_dim, 'fixed': fixed}


def regression_all_metrics_heatmap_default_axis_state(
    dim_values: Dict[str, List[str]],
) -> Dict[str, Any]:
    constant = regression_heatmap_constant_dimensions(dim_values)
    non_constant = [
        column for column, _label in REGRESSION_HEATMAP_DIMENSIONS
        if column in dim_values and column not in constant
    ]
    row_dims = [
        REGRESSION_HEATMAP_DEFAULT_ROW_DIM
        if REGRESSION_HEATMAP_DEFAULT_ROW_DIM in non_constant
        else (non_constant[0] if non_constant else None)
    ]
    row_dims = [d for d in row_dims if d]
    fixed = {
        column: dim_values[column][0]
        for column in non_constant
        if column not in row_dims
    }
    return {'row_dims': row_dims, 'fixed': fixed}


def regression_heatmap_constant_dimensions_caption(
    constant: Dict[str, str],
) -> Optional[str]:
    if not constant:
        return None
    parts = []
    for column in REGRESSION_HEATMAP_CAPTION_DIMENSION_ORDER:
        if column not in constant:
            continue
        value = constant[column]
        no_op = REGRESSION_HEATMAP_NO_OP_DISPLAY_VALUES.get(column)
        label = REGRESSION_HEATMAP_DIMENSION_LABELS.get(column, column)
        if no_op and value == no_op:
            parts.append(no_op)
        else:
            parts.append(f'{label}: {value}')
    return ', '.join(parts) if parts else None


def regression_chart_buttons_as_plot_specs(
    buttons: Sequence[Tuple[str, str, str, str]],
) -> List[Tuple[str, str, str, str, str]]:
    """Adapt ``(label, chart_type, color, tip)`` rows to grouped plot specs."""
    specs: List[Tuple[str, str, str, str, str]] = []
    for row in buttons or ():
        if not row or len(row) < 4:
            continue
        text, chart_type, color, tooltip = row[0], row[1], row[2], row[3]
        specs.append(
            (str(text), str(chart_type), str(color), str(tooltip), str(chart_type)),
        )
    return specs


def group_regression_chart_button_specs(
    specs: Sequence[Tuple[str, str, str, str, str]],
) -> List[Tuple[str, List[Tuple[str, str, str, str, str]]]]:
    """
    Bucket regression chart-button specs into ordered UI groups.

    Empty groups are omitted. Spec order within each group follows
    ``REGRESSION_CHART_TYPE_ORDER`` (metric bar then heatmap pairs).
    """
    buckets: Dict[str, List[Tuple[str, str, str, str, str]]] = {
        title: [] for title in REGRESSION_CHART_GROUP_ORDER
    }
    extras: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for spec in specs:
        if not spec or len(spec) < 5:
            continue
        group = regression_chart_group_for_type(spec[4])
        item = tuple(spec)  # type: ignore[arg-type]
        if group in buckets:
            buckets[group].append(item)
        else:
            extras.setdefault(group, []).append(item)

    def _sort_key(entry: Tuple[str, str, str, str, str]) -> int:
        return _REGRESSION_CHART_TYPE_ORDER_INDEX.get(
            _normalize_regression_chart_type(entry[4]),
            len(_REGRESSION_CHART_TYPE_ORDER_INDEX),
        )

    grouped: List[Tuple[str, List[Tuple[str, str, str, str, str]]]] = []
    for title in REGRESSION_CHART_GROUP_ORDER:
        items = buckets.get(title) or []
        if items:
            items.sort(key=_sort_key)
            grouped.append((title, items))
    for title, items in extras.items():
        if items:
            items.sort(key=_sort_key)
            grouped.append((title, items))
    return grouped


def results_root_from_gui(parent) -> Optional[str]:
    """Directory containing Final_Results.csv and per-regressor pipeline folders."""
    path = getattr(parent, 'results_file_path', None)
    if path and os.path.isfile(path):
        return os.path.dirname(os.path.abspath(path))
    out = getattr(parent, 'output_dir', None) or ''
    if out and os.path.isdir(out):
        return os.path.abspath(out)
    return None


def pipeline_id_from_csv_row(data: Dict[str, Any]) -> str:
    return safe_pipeline_filename_stem(prepare_pipeline_row_data(data), 'regression')


def regression_reg_key_from_row(data: Dict[str, Any]) -> str:
    """Same abbreviated stem used when saving plots during regression search."""
    return pipeline_id_from_csv_row(data)


def regression_safe_reg_key(reg_key: str) -> str:
    return (reg_key or '').replace(' ', '_')


def _regression_stems(data: Dict[str, Any]) -> List[str]:
    """Exact file stems of this pipeline (current, then pre-cleaning-prefix results)."""
    from shared.results.abbreviations import pipeline_filename_stem_candidates

    return pipeline_filename_stem_candidates(data, 'regression')


def _first_existing(folder: str, names: List[str]) -> Optional[str]:
    for name in names:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def regression_model_output_dir(results_root: str, data: Dict[str, Any]) -> str:
    regressor = str(data.get('Regressor', '') or '').strip()
    return os.path.join(results_root, regressor)


def _regression_external_model_output_dir(results_root: str, data: Dict[str, Any]) -> str:
    """Return the external_folder sub-directory that holds external plots/caches."""
    regressor = str(data.get('Regressor', '') or '').strip()
    return os.path.join(results_root, 'external_folder', regressor)


def pipeline_display_label(data: Dict[str, Any]) -> str:
    """Single-line label for pipeline configuration combos (matches comparison charts)."""
    return format_results_pipeline_header(data, 'regression')


def regression_plot_cache_path(data: Dict[str, Any], results_root: str) -> str:
    folder = regression_model_output_dir(results_root, data)
    safe = regression_safe_reg_key(regression_reg_key_from_row(data))
    return os.path.join(folder, f'{safe}_plot_cache.npz')


def regression_plot_data_npz_path(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset: str,
) -> Optional[str]:
    """Path to saved y_true/y_pred arrays for live redraw of diagnostic plots."""
    category = (category or '').strip().lower()
    subset = (subset or 'train').strip().lower()
    if category not in REGRESSION_DIAGNOSTIC_CATEGORIES or subset not in ('train', 'test', 'external'):
        return None
    # External plots are saved under external_folder/{regressor}/ not {regressor}/
    if subset == 'external':
        folder = _regression_external_model_output_dir(results_root, data)
    else:
        folder = regression_model_output_dir(results_root, data)
    stems = [regression_safe_reg_key(stem) for stem in _regression_stems(data)]
    # Only this pipeline's own files (never another pipeline's in the same folder).
    cache_path = _first_existing(folder, [f'{stem}_plot_cache.npz' for stem in stems])
    if cache_path:
        try:
            with np.load(cache_path, allow_pickle=True) as loaded:
                if f'{subset}::y_true' in loaded and f'{subset}::y_pred' in loaded:
                    return cache_path
        except Exception:
            pass
    return _first_existing(folder, [f'{category}_{stem}_{subset}_data.npz' for stem in stems])


def load_regression_plot_arrays(npz_path: str, subset: Optional[str] = None) -> Tuple[Any, Any]:
    """
    Load ``(y_true, y_pred)`` from a saved regression plot NPZ for live redraw.

    Consolidated ``*_plot_cache.npz`` files use ``train::y_true``-style keys and
    need ``subset``; older per-plot files use plain ``y_true`` / ``y_pred``. Raises
    if the path is missing or ``subset`` is omitted for a consolidated cache.
    """
    if not npz_path:
        raise FileNotFoundError('Regression plot cache path is missing')
    loaded = np.load(npz_path, allow_pickle=True)
    if npz_path.endswith('_plot_cache.npz'):
        if not subset:
            raise ValueError('subset is required when loading a consolidated regression plot cache')
        return loaded[f'{subset}::y_true'], loaded[f'{subset}::y_pred']
    return loaded['y_true'], loaded['y_pred']


_REGRESSION_FEATURE_CSV_METADATA_COLUMNS = frozenset({'sample_id', 'prediction', 'true_label'})


def regression_selected_features_csv_path(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[str]:
    """Path to the "{stem} selected features {subset}.csv" export (features + target)."""
    subset = (subset or 'train').strip().lower()
    if subset not in ('train', 'test', 'external'):
        return None
    folder = (
        _regression_external_model_output_dir(results_root, data) if subset == 'external'
        else regression_model_output_dir(results_root, data)
    )
    return _first_existing(folder, [f'{stem} selected features {subset}.csv' for stem in _regression_stems(data)])


def regression_feature_options_for_residual_plot(csv_path: Optional[str]) -> List[str]:
    """Feature column names for the Residuals vs Feature picker (header read only)."""
    if not csv_path or not os.path.isfile(csv_path):
        return []
    try:
        columns = list(pd.read_csv(csv_path, nrows=0).columns)
    except Exception:
        return []
    features = [c for c in columns if c not in _REGRESSION_FEATURE_CSV_METADATA_COLUMNS]
    has_prediction_cols = 'prediction' in columns or 'true_label' in columns
    if not has_prediction_cols and features:
        # Train/Test exports have no 'prediction'/'true_label' columns; they end with
        # the raw target column instead (see build_selected_features_export), so drop it.
        features = features[:-1]
    return features


def load_regression_residuals_vs_feature_arrays(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
    feature_name: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(feature_values, y_true, y_pred)`` aligned by row order, or None if unavailable.

    Feature values come from the selected-features CSV; y_true/y_pred come from the
    shared plot cache. Both are written once per evaluate call from the same X/y, in
    the same row order, so aligning positionally (not by an explicit join key) is safe.
    """
    csv_path = regression_selected_features_csv_path(data, results_root, subset)
    if not csv_path:
        return None
    # Any registered category resolves to the same shared plot_cache.npz.
    npz_path = regression_plot_data_npz_path(data, results_root, 'residuals_vs_predicted', subset)
    if not npz_path:
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    if feature_name not in df.columns:
        return None
    try:
        y_true, y_pred = load_regression_plot_arrays(npz_path, subset)
    except Exception:
        return None
    y_true = np.asarray(y_true, dtype=float).flatten()
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    feature_values = pd.to_numeric(df[feature_name], errors='coerce').to_numpy(dtype=float)
    if not (len(feature_values) == len(y_true) == len(y_pred)) or len(y_true) == 0:
        # Files do not describe the same rows: refuse rather than pair them by position.
        print(
            f'[REGRESSION] Residuals vs feature not drawn: {len(feature_values)} feature rows '
            f'vs {len(y_true)} predictions for {subset}.'
        )
        return None
    return feature_values, y_true, y_pred


def _resolve_png_in_folder(folder: str, names: List[str]) -> Optional[str]:
    """This pipeline's saved diagnostic PNG (exact names only), or None."""
    return _first_existing(folder, names)


def regression_plot_path(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset: str,
) -> Optional[str]:
    """Return absolute path to one saved diagnostic PNG, or None if missing."""
    category = (category or '').strip().lower()
    subset = (subset or 'train').strip().lower()
    if category not in REGRESSION_DIAGNOSTIC_CATEGORIES:
        return None
    if subset not in ('train', 'test', 'external'):
        return None
    # External plots are saved under external_folder/{regressor}/ not {regressor}/
    if subset == 'external':
        folder = _regression_external_model_output_dir(results_root, data)
    else:
        folder = regression_model_output_dir(results_root, data)
    names = [f'{category}_{regression_safe_reg_key(stem)}_{subset}.png' for stem in _regression_stems(data)]
    return _resolve_png_in_folder(folder, names)


def _normalize_subset_choice(subset_choice: str) -> str:
    """Map GUI combo keys (train_test, test_external, legacy both) to plot subsets."""
    key = (subset_choice or 'train').strip().lower()
    if key in ('both', 'train_test'):
        return 'train_test'
    if key == 'test_external':
        return 'test_external'
    if key == 'train_external':
        return 'train_external'
    if key == 'train_test_external':
        return 'train_test_external'
    return key


def plot_paths_for_selection(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset_choice: str,
) -> List[Tuple[str, Optional[str]]]:
    """
    Return ordered (label, path) pairs for display.
    subset_choice: train | test | external | train_test | test_external | train_external | train_test_external | both (legacy)
    """
    key = _normalize_subset_choice(subset_choice)
    if key == 'train_test':
        return [
            ('Train', regression_plot_path(data, results_root, category, 'train')),
            ('Test', regression_plot_path(data, results_root, category, 'test')),
        ]
    if key == 'test_external':
        return [
            ('Test', regression_plot_path(data, results_root, category, 'test')),
            ('External', regression_plot_path(data, results_root, category, 'external')),
        ]
    if key == 'train_external':
        return [
            ('Train', regression_plot_path(data, results_root, category, 'train')),
            ('External', regression_plot_path(data, results_root, category, 'external')),
        ]
    if key == 'train_test_external':
        return [
            ('Train', regression_plot_path(data, results_root, category, 'train')),
            ('Test', regression_plot_path(data, results_root, category, 'test')),
            ('External', regression_plot_path(data, results_root, category, 'external')),
        ]
    labels = {'train': 'Train', 'test': 'Test', 'external': 'External'}
    label = labels.get(key, key.title())
    return [(label, regression_plot_path(data, results_root, category, key))]


def draw_saved_regression_plots(
    fig,
    labeled_paths: Sequence[Tuple[str, Optional[str]]],
) -> None:
    """Render one or more saved PNG plots on a matplotlib figure."""
    fig.clear()
    valid = [(label, path) for label, path in labeled_paths if path and os.path.isfile(path)]
    if not valid:
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5,
            'Plot file not found.\n\n'
            'Run a regression ML search with Output Directory set, then load '
            'Final_Results.csv from that folder.',
            ha='center', va='center', transform=ax.transAxes, fontsize=11,
        )
        ax.axis('off')
        return

    n = len(valid)
    for idx, (label, path) in enumerate(valid, start=1):
        ax = fig.add_subplot(1, n, idx) if n > 1 else fig.add_subplot(111)
        try:
            img = plt.imread(path)
            ax.imshow(img)
        except Exception:
            ax.text(
                0.5, 0.5, f'Could not load:\n{os.path.basename(path)}',
                ha='center', va='center', transform=ax.transAxes, fontsize=10,
            )
        ax.axis('off')
        if n > 1 and label:
            ax.set_title(label, fontsize=10, pad=6)

    fig.tight_layout()


def _subsets_for_choice(subset_choice: str) -> Tuple[str, ...]:
    key = _normalize_subset_choice(subset_choice)
    if key == 'train_test':
        return ('train', 'test')
    if key == 'test_external':
        return ('test', 'external')
    if key == 'train_external':
        return ('train', 'external')
    if key == 'train_test_external':
        return ('train', 'test', 'external')
    if key in ('train', 'test', 'external'):
        return (key,)
    return (key,)


def regression_diagnostic_live_available(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset_choice: str,
) -> bool:
    """True when saved plot arrays exist for interactive diagnostic redraw."""
    return all(
        regression_plot_data_npz_path(data, results_root, category, sub)
        for sub in _subsets_for_choice(subset_choice)
    )


def residuals_vs_predicted_live_available(
    data: Dict[str, Any],
    results_root: str,
    subset_choice: str,
) -> bool:
    """Backward-compatible alias."""
    return regression_diagnostic_live_available(
        data, results_root, 'residuals_vs_predicted', subset_choice,
    )
