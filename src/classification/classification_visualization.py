# -*- coding: utf-8 -*-
"""
Load and resolve classification plot data for VisualizationGUI.

Data layer between saved run outputs and live redraw in
``classification_plots.ClassificationPlots``. Locates result folders, decides
binary vs multiclass, resolves class labels (including external-to-train code
remapping), and builds payloads from ``Final_Results.csv``, ``*_plot_cache.npz``,
legacy per-plot NPZ and ``class_balance_report.json``. PR, gains/lift and
decision curve are binary-only. Falls back to saved PNGs when arrays are missing.
"""
from __future__ import annotations

import ast
import json
import re
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from shared.results.abbreviations import (
    format_pipeline_component_display,
    format_results_pipeline_header,
    prepare_pipeline_row_data,
    safe_pipeline_filename_stem,
)

from shared.data.categorical_preprocessing import labels_by_code_from_encoding

CLASSIFICATION_PLOT_CATEGORIES = frozenset({
    'confusion_matrix',
    'roc_curve',
    'precision_recall',
    'calibration_curve',
    'decision_curve',
    'class_distribution',
    'separation_plot',
    'cumulative_gains_lift',
})

BINARY_ONLY_CATEGORIES = frozenset({
    # ROC OvR and per-class separation plots are live-rendered for multi-class;
    # do not list them here. PR Curve is hidden for multi-class.
    'precision_recall',
    'cumulative_gains_lift',
    'decision_curve',
})

CLASSIFICATION_SUBSET_CHOICES = ('train', 'test', 'external', 'both')

CLASSIFICATION_PLOT_BUTTON_SPECS = (
    (
        'Label Distribution',
        'class_distribution',
        '#2A6F97',
        'True-label class counts as bar charts for the selected pipeline and data split.',
    ),
    (
        'Class Probability Distribution',
        'separation_plot',
        '#014F86',
        'Distribution of predicted positive-class probabilities by true class '
        '(multi-class: pick a class to view one-vs-rest).',
    ),
    (
        'ROC Curve',
        'roc_curve',
        '#2F3E46',
        'ROC curve with AUC (binary) or one-vs-rest ROC curves (multi-class). '
        'Y-axis is True Positive Rate (Sensitivity).',
    ),
    (
        'PR Curve',
        'precision_recall',
        '#356B85',
        'Precision (PPV)–Recall (Sensitivity) curve (binary) or per-class PPV/recall/F1 chart (multi-class).',
    ),
    (
        'Confusion Matrix',
        'confusion_matrix',
        '#4682A9',
        'Confusion matrix heatmap for the selected pipeline and data split.',
    ),
    (
        'Cumulative Gains && Lift',
        'cumulative_gains_lift',
        '#52796F',
        'Cumulative gains and lift charts for ranking quality (binary only).',
    ),
    (
        'Calibration Curve',
        'calibration_curve',
        '#1A303A',
        'Reliability diagram: predicted probability vs observed frequency.',
    ),
    (
        'Decision Curve',
        'decision_curve',
        '#3D8AB5',
        'Net benefit vs threshold probability vs treat-all and treat-none (binary only).',
    ),
)

# Chart types whose Pipelines Comparison button should use the exact same
# color as their Single Pipeline button. 'precision_recall_curve' is the
# Pipelines Comparison chart type for what Single Pipeline calls
# 'precision_recall'. Metric bars/heatmaps aren't included here; they keep
# the index-based palette so a metric and its heatmap counterpart still
# share one color (see classification_chart_color_index).
_CLASSIFICATION_SHARED_PLOT_COLOR_ALIASES: Dict[str, str] = {
    'precision_recall_curve': 'precision_recall',
}
_CLASSIFICATION_SHARED_PLOT_COLORS: Dict[str, str] = {
    category: color for _text, category, color, _tooltip in CLASSIFICATION_PLOT_BUTTON_SPECS
}


def classification_shared_plot_color(chart_type: str) -> Optional[str]:
    """Single Pipeline's color for this chart type, or None if it has no
    Single Pipeline button (e.g. a metric bar or heatmap)."""
    ct = _normalize_classification_chart_type(chart_type)
    ct = _CLASSIFICATION_SHARED_PLOT_COLOR_ALIASES.get(ct, ct)
    return _CLASSIFICATION_SHARED_PLOT_COLORS.get(ct)


# Colors for the collapsed "Metric Comparison" / "Heatmap" launcher buttons
# (Plots of All Combinations, Compare Selected Pipeline Combinations, and
# the Selected Pipelines checklist), same muted palette as the rest of the
# chart buttons, one fixed color per launcher so repeats across panels match.
CLASSIFICATION_METRIC_COMPARISON_COLOR = '#2A6F97'
CLASSIFICATION_HEATMAP_ONE_METRIC_COLOR = '#014F86'
CLASSIFICATION_HEATMAP_ALL_METRICS_COLOR = '#52796F'
CLASSIFICATION_METRIC_COMPARISON_ALL_METRICS_COLOR = '#7C4A6E'


# UI grouping for the Classification Charts section of Pipeline Comparison (all pipelines tab).
CLASSIFICATION_CHART_GROUP_ORDER: Tuple[str, ...] = (
    'Performance metrics',
    'Calibration',
    'Clinical utility',
    'Cohort description',
    'Diagnostic plots',
)

# This group collapses to 2 launcher buttons ("Metric Comparison" / "Heatmap"),
# each opening a dialog with a "Metric:" dropdown instead of one button per metric.
CLASSIFICATION_METRIC_HEATMAP_GRID_TITLE = 'Performance metrics'

CLASSIFICATION_METRIC_SWITCH_LABELS: Dict[str, str] = {
    'accuracy': 'Accuracy',
    'roc_auc': 'ROC-AUC',
    'roc_auc_ovo': 'ROC-AUC OvO',
    'roc_auc_micro': 'ROC-AUC Micro',
    'mcc': 'MCC',
    'f1': 'F1-Score',
    'recall': 'Recall (Sensitivity)',
    'precision': 'Precision (PPV)',
    'specificity': 'Specificity',
    'npv': 'NPV',
}

# Side by Side Comparison with one pipeline: require a multi-split choice.
CLASSIFICATION_SIDE_BY_SIDE_SINGLE_COMBO_SPLIT_KEYS = frozenset({
    'train_test',
    'test_external',
    'train_test_external',
})

CLASSIFICATION_CHART_TYPE_TO_GROUP: Dict[str, str] = {
    'accuracy': 'Performance metrics',
    'heatmap_accuracy': 'Performance metrics',
    'roc_auc': 'Performance metrics',
    'heatmap_roc_auc': 'Performance metrics',
    'roc_auc_ovo': 'Performance metrics',
    'heatmap_roc_auc_ovo': 'Performance metrics',
    'roc_auc_micro': 'Performance metrics',
    'heatmap_roc_auc_micro': 'Performance metrics',
    'mcc': 'Performance metrics',
    'heatmap_mcc': 'Performance metrics',
    'f1': 'Performance metrics',
    'heatmap_f1': 'Performance metrics',
    'recall': 'Performance metrics',
    'heatmap_recall': 'Performance metrics',
    'precision': 'Performance metrics',
    'heatmap_precision': 'Performance metrics',
    'specificity': 'Performance metrics',
    'heatmap_specificity': 'Performance metrics',
    'npv': 'Performance metrics',
    'heatmap_npv': 'Performance metrics',
    'calibration_curve': 'Calibration',
    'decision_curve': 'Clinical utility',
    'class_distribution': 'Cohort description',
    'roc_curve': 'Diagnostic plots',
    'precision_recall_curve': 'Diagnostic plots',
    'confusion_matrix': 'Diagnostic plots',
}

# Display order within and across groups: every metric button first (row 1,
# column order), then every heatmap button (row 2, matched by name).
CLASSIFICATION_CHART_TYPE_ORDER: Tuple[str, ...] = (
    'accuracy',
    'roc_auc',
    'roc_auc_ovo',
    'roc_auc_micro',
    'mcc',
    'f1',
    'recall',
    'precision',
    'specificity',
    'npv',
    'heatmap_accuracy',
    'heatmap_roc_auc',
    'heatmap_roc_auc_ovo',
    'heatmap_roc_auc_micro',
    'heatmap_mcc',
    'heatmap_f1',
    'heatmap_recall',
    'heatmap_precision',
    'heatmap_specificity',
    'heatmap_npv',
    'calibration_curve',
    'decision_curve',
    'class_distribution',
    'roc_curve',
    'precision_recall_curve',
    'confusion_matrix',
)

def _normalize_classification_chart_type(chart_type: str) -> str:
    return (chart_type or '').strip().lower().replace('_selected', '')


# Stable color identity: a metric bar and its heatmap counterpart share a color.
def classification_chart_color_key(chart_type: str) -> str:
    ct = _normalize_classification_chart_type(chart_type)
    return ct[len('heatmap_'):] if ct.startswith('heatmap_') else ct


CLASSIFICATION_CHART_COLOR_ORDER: Tuple[str, ...] = tuple(dict.fromkeys(
    classification_chart_color_key(ct) for ct in CLASSIFICATION_CHART_TYPE_ORDER
))

_CLASSIFICATION_CHART_COLOR_INDEX = {
    key: index for index, key in enumerate(CLASSIFICATION_CHART_COLOR_ORDER)
}


def classification_chart_color_index(chart_type: str) -> int:
    """Color-cycle index for a chart type; a metric and its heatmap match."""
    return _CLASSIFICATION_CHART_COLOR_INDEX.get(
        classification_chart_color_key(chart_type),
        len(_CLASSIFICATION_CHART_COLOR_INDEX),
    )


_CLASSIFICATION_CHART_TYPE_ORDER_INDEX = {
    chart_type: index for index, chart_type in enumerate(CLASSIFICATION_CHART_TYPE_ORDER)
}

# Base metrics (no heatmap_ prefix) behind the "Metric:" switcher combo, in
# dropdown/column order.
CLASSIFICATION_METRIC_SWITCH_METRICS: Tuple[str, ...] = tuple(
    ct for ct in CLASSIFICATION_CHART_TYPE_ORDER
    if not ct.startswith('heatmap_')
    and CLASSIFICATION_CHART_TYPE_TO_GROUP.get(ct) == CLASSIFICATION_METRIC_HEATMAP_GRID_TITLE
)

# Pipeline "degrees of freedom" a heatmap can put on its axes: (CSV column,
# display label), in the order they're offered in the axis/fix pickers.
CLASSIFICATION_HEATMAP_DIMENSIONS: Tuple[Tuple[str, str], ...] = (
    ('Classifier', 'Model'),
    ('Feature Selection', 'Feature Selection'),
    ('Dimensionality Reduction', 'Dimensionality Reduction'),
    ('Scaling Method', 'Scaling'),
    ('Imputation Algorithm', 'Imputation'),
    ('Cleaning Method', 'Cleaning'),
)
CLASSIFICATION_HEATMAP_DIMENSION_LABELS: Dict[str, str] = dict(CLASSIFICATION_HEATMAP_DIMENSIONS)
CLASSIFICATION_HEATMAP_DEFAULT_ROW_DIM = 'Classifier'
CLASSIFICATION_HEATMAP_DEFAULT_COL_DIM = 'Feature Selection'

# Pipeline processing order for the "All pipelines used ..." caption.
CLASSIFICATION_HEATMAP_CAPTION_DIMENSION_ORDER: Tuple[str, ...] = (
    'Cleaning Method',
    'Imputation Algorithm',
    'Scaling Method',
    'Feature Selection',
    'Dimensionality Reduction',
    'Classifier',
)

# Constant value meaning a stage did nothing; reads as "no X" in the caption.
CLASSIFICATION_HEATMAP_NO_OP_DISPLAY_VALUES: Dict[str, str] = {
    'Cleaning Method': 'No cleaning',
    'Scaling Method': 'No scaling',
    'Feature Selection': 'No selection',
    'Dimensionality Reduction': 'No DR',
}

# "Heatmap - All metrics": metrics fill the x-axis, pipeline dimension(s)
# fill the y-axis. MCC is excluded: the only metric outside 0-1.
CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE = 'heatmap_all_metrics'

# Grouped bar chart: one bar per chosen metric, per pipeline. Single split only.
CLASSIFICATION_METRIC_COMPARISON_ALL_METRICS_CHART_TYPE = 'metric_comparison_all_metrics'


def classification_heatmap_dimension_values(df) -> Dict[str, List[str]]:
    """Distinct display-formatted values per pipeline dimension present in ``df``.

    Missing cells are excluded. Order follows first appearance in the data.
    """
    values: Dict[str, List[str]] = {}
    if df is None or df.empty:
        return values
    for column, _label in CLASSIFICATION_HEATMAP_DIMENSIONS:
        if column not in df.columns:
            continue
        seen: List[str] = []
        seen_set = set()
        for raw in df[column]:
            display = format_pipeline_component_display(raw, column=column)
            if not display or display == 'N/A':
                continue
            if display not in seen_set:
                seen_set.add(display)
                seen.append(display)
        if seen:
            values[column] = seen
    return values


def classification_heatmap_constant_dimensions(
    dim_values: Dict[str, List[str]],
) -> Dict[str, str]:
    """Dimensions with exactly one distinct value across every loaded pipeline."""
    return {dim: values[0] for dim, values in dim_values.items() if len(values) == 1}


def classification_heatmap_default_axis_state(dim_values: Dict[str, List[str]]) -> Dict[str, Any]:
    """Default ``{row_dim, col_dim, fixed}`` state for a freshly opened heatmap.

    Constant dimensions never appear as an axis or a "fix" choice; they're
    reported in a caption instead. Y defaults to Model, X to Feature
    Selection, when those vary; every other varying dimension is fixed to
    its first available value.
    """
    constant = classification_heatmap_constant_dimensions(dim_values)
    non_constant = [
        column for column, _label in CLASSIFICATION_HEATMAP_DIMENSIONS
        if column in dim_values and column not in constant
    ]
    row_dim = (
        CLASSIFICATION_HEATMAP_DEFAULT_ROW_DIM
        if CLASSIFICATION_HEATMAP_DEFAULT_ROW_DIM in non_constant
        else (non_constant[0] if non_constant else None)
    )
    remaining = [column for column in non_constant if column != row_dim]
    col_dim = (
        CLASSIFICATION_HEATMAP_DEFAULT_COL_DIM
        if CLASSIFICATION_HEATMAP_DEFAULT_COL_DIM in remaining
        else (remaining[0] if remaining else None)
    )
    fixed = {
        column: dim_values[column][0]
        for column in non_constant
        if column not in (row_dim, col_dim)
    }
    return {'row_dim': row_dim, 'col_dim': col_dim, 'fixed': fixed}


def classification_all_metrics_heatmap_default_axis_state(
    dim_values: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Default ``{row_dims, fixed}`` state for a freshly opened all-metrics heatmap.

    Rows group by Model alone; every other varying dimension is fixed to
    its first available value.
    """
    constant = classification_heatmap_constant_dimensions(dim_values)
    non_constant = [
        column for column, _label in CLASSIFICATION_HEATMAP_DIMENSIONS
        if column in dim_values and column not in constant
    ]
    row_dims = [
        CLASSIFICATION_HEATMAP_DEFAULT_ROW_DIM
        if CLASSIFICATION_HEATMAP_DEFAULT_ROW_DIM in non_constant
        else non_constant[0]
    ] if non_constant else []
    fixed = {
        column: dim_values[column][0]
        for column in non_constant
        if column not in row_dims
    }
    return {'row_dims': row_dims, 'fixed': fixed}


def classification_heatmap_constant_dimensions_caption(constant: Dict[str, str]) -> str:
    """Gray caption sentence for dimensions that never varied, or ''."""
    if not constant:
        return ''
    ordered_dims = [
        dim for dim in CLASSIFICATION_HEATMAP_CAPTION_DIMENSION_ORDER if dim in constant
    ]
    parts = []
    for dim in ordered_dims:
        value = constant[dim]
        label = CLASSIFICATION_HEATMAP_DIMENSION_LABELS.get(dim, dim)
        if CLASSIFICATION_HEATMAP_NO_OP_DISPLAY_VALUES.get(dim) == value:
            parts.append(f'no {label}')
        else:
            parts.append(f'{value} for {label}')
    if len(parts) == 1:
        joined = parts[0]
    elif len(parts) == 2:
        joined = f'{parts[0]} and {parts[1]}'
    else:
        joined = ', '.join(parts[:-1]) + f', and {parts[-1]}'
    return f'All pipelines used {joined}.'


def classification_chart_group_for_type(chart_type: str) -> str:
    """Return the Visualization UI group title for a classification chart id."""
    return CLASSIFICATION_CHART_TYPE_TO_GROUP.get(
        _normalize_classification_chart_type(chart_type),
        'Performance metrics',
    )


def classification_chart_buttons_as_plot_specs(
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


def group_classification_chart_button_specs(
    specs: Sequence[Tuple[str, str, str, str, str]],
) -> List[Tuple[str, List[Tuple[str, str, str, str, str]]]]:
    """
    Bucket classification chart-button specs into ordered UI groups.

    Empty groups are omitted. Spec order within each group follows
    ``CLASSIFICATION_CHART_TYPE_ORDER`` (metric bar then heatmap pairs).
    """
    buckets: Dict[str, List[Tuple[str, str, str, str, str]]] = {
        title: [] for title in CLASSIFICATION_CHART_GROUP_ORDER
    }
    extras: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for spec in specs:
        if not spec or len(spec) < 5:
            continue
        group = classification_chart_group_for_type(spec[4])
        item = tuple(spec)  # type: ignore[arg-type]
        if group in buckets:
            buckets[group].append(item)
        else:
            extras.setdefault(group, []).append(item)

    def _sort_key(entry: Tuple[str, str, str, str, str]) -> int:
        return _CLASSIFICATION_CHART_TYPE_ORDER_INDEX.get(
            _normalize_classification_chart_type(entry[4]),
            len(_CLASSIFICATION_CHART_TYPE_ORDER_INDEX),
        )

    grouped: List[Tuple[str, List[Tuple[str, str, str, str, str]]]] = []
    for title in CLASSIFICATION_CHART_GROUP_ORDER:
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
    """Directory containing Final_Results.csv and per-classifier pipeline folders."""
    path = getattr(parent, 'results_file_path', None)
    if path and os.path.isfile(path):
        return os.path.dirname(os.path.abspath(path))
    out = getattr(parent, 'output_dir', None) or ''
    if out and os.path.isdir(out):
        return os.path.abspath(out)
    return None


def pipeline_id_from_csv_row(data: Dict[str, Any]) -> str:
    return safe_pipeline_filename_stem(prepare_pipeline_row_data(data), 'classification')


def clf_key_from_row(data: Dict[str, Any]) -> str:
    """Same abbreviated stem used when saving plots during classification search."""
    return pipeline_id_from_csv_row(data)


def classification_safe_clf_key(clf_key: str) -> str:
    return (clf_key or '').replace(' ', '_')


def _classification_stems(data: Dict[str, Any]) -> List[str]:
    """Exact file stems of this pipeline (current, then pre-cleaning-prefix results)."""
    from shared.results.abbreviations import pipeline_filename_stem_candidates

    return [classification_safe_clf_key(s) for s in pipeline_filename_stem_candidates(data, 'classification')]


def _first_existing(folder: str, names: List[str]) -> Optional[str]:
    for name in names:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


PLOT_CACHE_SUFFIX = '_plot_cache.npz'


def plot_cache_field_key(subset: str, category: str, name: str) -> str:
    return f'{subset}::{category}::{name}'


def classification_plot_cache_path(
    data: Dict[str, Any],
    results_root: str,
    subset: str = 'train',
) -> str:
    """Path to the single consolidated plot-cache file for one pipeline."""
    folder = classifier_output_dir(results_root, data, subset)
    safe = classification_safe_clf_key(clf_key_from_row(data))
    return os.path.join(folder, f'{safe}{PLOT_CACHE_SUFFIX}')


def read_plot_cache_fields(
    npz_path: str,
    subset: str,
    category: str,
    *field_names: str,
) -> Dict[str, Any]:
    """Read named arrays for one plot category/subset from a consolidated cache."""
    if not npz_path or not os.path.isfile(npz_path) or not field_names:
        return {}
    try:
        with np.load(npz_path, allow_pickle=True) as loaded:
            out: Dict[str, Any] = {}
            for name in field_names:
                key = plot_cache_field_key(subset, category, name)
                if key in loaded:
                    out[name] = loaded[key]
            return out
    except Exception:
        return {}


def pipeline_display_label(data: Dict[str, Any]) -> str:
    """Single-line label for pipeline configuration combos."""
    return format_results_pipeline_header(data, 'classification')


def is_binary_classification(data: Dict[str, Any]) -> bool:
    """True for binary tasks; infers multi-class from Problem Type, class count, or CM shape."""
    problem_type = str(
        data.get('Problem Type', data.get('problem_type', '')) or '',
    ).strip().lower()
    if problem_type in ('multiclass', 'multi-class', 'multi class', 'multilabel', 'multi'):
        return False
    if problem_type == 'binary':
        return True

    class_names = class_names_from_row(data)
    if len(class_names) > 2:
        return False

    for suffix in ('Train', 'Test', 'External'):
        cm_key = _find_key(
            data,
            f'Confusion_matrix {suffix}',
            f'Confusion Matrix {suffix}',
            f'confusion_matrix_{suffix.lower()}',
        )
        if not cm_key:
            continue
        cm = parse_array_value(data.get(cm_key))
        if cm is None:
            continue
        if cm.ndim >= 2 and max(cm.shape) > 2:
            return False
        if cm.ndim == 1:
            side = int(np.sqrt(cm.size))
            if side > 2 and side * side == cm.size:
                return False
    return True


def results_are_multiclass(results: Sequence[dict]) -> bool:
    """True when any loaded CSV row is from a multi-class classification task."""
    for result in results or ():
        if result.get('type') != 'csv':
            continue
        if not is_binary_classification(result.get('data') or {}):
            return True
    return False


def _subset_display(subset: str) -> str:
    return (subset or 'train').strip().lower()


def coerce_curve_array(value: Any) -> np.ndarray:
    """
    Convert a curve / count field to a flat 1-D float NumPy array.

    Accepts lists, arrays, or scalars via ``np.asarray``. ``None`` becomes an
    empty float array so callers can check ``.size`` without special-casing
    nulls. Used when normalizing plot-cache and class-distribution fields that
    may arrive in mixed shapes.
    """
    if value is None:
        return np.array([], dtype=float)
    return np.asarray(value, dtype=float).flatten()


def parse_array_value(value: Any) -> Optional[np.ndarray]:
    """
    Parse a numeric array from a ``Final_Results.csv`` cell or in-memory value.

    Accepts ``ndarray`` / ``list`` or text lists (``ast.literal_eval`` then
    ``json.loads``). Returns a float array, or ``None`` when missing or not a
    numeric list. Use ``parse_nested_list_value`` for one-vs-rest nested lists.
    """
    if value is None:
        return None
    try:
        if isinstance(value, float) and np.isnan(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=False)
    if isinstance(value, list):
        return np.asarray(value, dtype=float)
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ('nan', 'none', ''):
            return None
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return np.asarray(parsed, dtype=float)
        except (ValueError, SyntaxError):
            pass
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return np.asarray(parsed, dtype=float)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return None


def parse_nested_list_value(value: Any) -> Optional[list]:
    """Parse nested list columns (e.g. one-vs-rest FPR/TPR per class) from CSV."""
    if value is None:
        return None
    try:
        if isinstance(value, float) and np.isnan(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ('nan', 'none', ''):
            return None
        for loader in (ast.literal_eval, json.loads, _loads_with_nan):
            try:
                parsed = loader(text)
                if isinstance(parsed, list):
                    return parsed
            except (ValueError, SyntaxError, json.JSONDecodeError, TypeError):
                continue
        # Final_Results.csv stores flat numeric lists pipe-joined ("1.0 | nan | 0.5").
        if '|' in text:
            try:
                return [float(part) for part in text.split('|')]
            except ValueError:
                pass
    return None


def _loads_with_nan(text: str):
    """JSON list where undefined entries were written as Python ``nan``."""
    return json.loads(re.sub(r'\bnan\b', 'NaN', text))


def _parse_string_list_field(data: Dict[str, Any], key: str) -> List[str]:
    raw = data.get(key)
    if isinstance(raw, list):
        if raw and isinstance(raw[0], (list, tuple, np.ndarray)):
            return []
        return [str(x) for x in raw]
    if isinstance(raw, str):
        # Pipe-joined label cells stay text (a numeric parse would turn "0" into "0.0").
        parsed = None if '|' in raw and not raw.lstrip().startswith(('[', '(')) else parse_nested_list_value(raw)
        if isinstance(parsed, list) and parsed:
            if isinstance(parsed[0], (list, tuple, np.ndarray)):
                return []
            return [str(x) for x in parsed]
        # Final_Results.csv stores flat list cells pipe-joined
        # (combo_results_store._cell_for_csv), not as a Python/JSON literal.
        text = raw.strip()
        if text and text.lower() not in ('nan', 'none'):
            return [part.strip() for part in text.split('|')]
    return []


def _parse_label_map_field(data: Dict[str, Any]) -> Optional[Dict[str, int]]:
    raw = data.get('Class Label Map', data.get('class_label_map'))
    if isinstance(raw, dict):
        try:
            return {str(k): int(v) for k, v in raw.items()}
        except (TypeError, ValueError):
            return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.lower() in ('nan', 'none', ''):
            return None
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
                if isinstance(parsed, dict):
                    return {str(k): int(v) for k, v in parsed.items()}
            except (ValueError, SyntaxError, json.JSONDecodeError, TypeError):
                continue
    return None


def display_labels_for_class_codes(
    class_codes: Sequence[Any],
    *,
    labels_by_code: Optional[Sequence[str]] = None,
    encoding_map: Optional[Dict[str, int]] = None,
) -> List[str]:
    """Map encoded class codes to human-readable labels."""
    if labels_by_code is None and encoding_map:
        labels_by_code = labels_by_code_from_encoding(encoding_map)
    if not labels_by_code:
        return [str(c) for c in class_codes]
    resolved: List[str] = []
    for code in class_codes:
        try:
            idx = int(code)
            if 0 <= idx < len(labels_by_code) and labels_by_code[idx]:
                resolved.append(str(labels_by_code[idx]))
            else:
                resolved.append(str(code))
        except (TypeError, ValueError):
            resolved.append(str(code))
    return resolved


def confusion_matrix_axis_labels(
    class_names: Optional[Sequence[Any]],
    n_classes: int,
) -> List[str]:
    """Human-readable axis labels for a confusion matrix (binary or multi-class)."""
    names = list(class_names or [])
    if len(names) >= n_classes:
        return [str(names[i]) for i in range(n_classes)]
    return [f'Class {i}' for i in range(n_classes)]


def class_label_map_path(results_root: str) -> str:
    return os.path.join(os.path.abspath(results_root), 'class_label_map.json')


class ExternalLabelRemapError(ValueError):
    """External multiclass labels could not be aligned to training codes safely."""


def encoding_and_labels_from_map_payload(
    payload: Optional[Dict[str, Any]],
    target_column: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Any]]:
    """Extract ``encoding`` + ``labels_by_code`` from a class_label_map payload."""
    if not isinstance(payload, dict):
        return {}, []
    encoding = payload.get('encoding')
    labels = payload.get('labels_by_code')
    if isinstance(encoding, dict) and encoding:
        if not labels:
            labels = labels_by_code_from_encoding(encoding)
        return dict(encoding), list(labels or [])
    columns = payload.get('columns')
    if isinstance(columns, dict) and columns:
        if target_column and target_column in columns:
            return encoding_and_labels_from_map_payload(columns.get(target_column))
        if len(columns) == 1:
            return encoding_and_labels_from_map_payload(next(iter(columns.values())))
    return {}, []


def build_external_to_train_code_map(
    train_encoding: Dict[Any, Any],
    ext_labels_by_code: Sequence[Any],
) -> Dict[int, int]:
    """Map external factorization codes to training codes by shared label names."""
    train_encoding_norm = {
        str(k).strip(): int(v)
        for k, v in (train_encoding or {}).items()
        if k is not None and v is not None and str(k).strip() != ''
    }
    mapping: Dict[int, int] = {}
    for ext_code, label_name in enumerate(ext_labels_by_code or []):
        label_key = str(label_name).strip()
        if label_key in train_encoding_norm:
            mapping[int(ext_code)] = train_encoding_norm[label_key]
    return mapping


def remap_external_multiclass_labels(
    y_external: Any,
    train_map_path: str,
    ext_map_path: str,
    target_column: Optional[str] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Remap external factorized label codes onto training codes.

    Returns ``(y_mapped, valid_mask, stats)``. Raises
    :class:`ExternalLabelRemapError` when remapping cannot be done safely
    (missing/invalid maps, no label overlap, or zero remappable rows).
    """
    import pandas as pd

    if not train_map_path or not os.path.isfile(train_map_path):
        raise ExternalLabelRemapError(
            'Training class_label_map.json is required for multiclass external '
            f'evaluation (expected: {train_map_path}).'
        )
    if not ext_map_path or not os.path.isfile(ext_map_path):
        raise ExternalLabelRemapError(
            'External class_label_map.json is required beside the external file '
            f'(expected: {ext_map_path}). Re-run data identification on the '
            'external dataset.'
        )
    try:
        with open(train_map_path, encoding='utf-8') as handle:
            train_payload = json.load(handle)
        with open(ext_map_path, encoding='utf-8') as handle:
            ext_payload = json.load(handle)
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        raise ExternalLabelRemapError(
            f'Could not read class_label_map.json: {exc}'
        ) from exc

    if not isinstance(train_payload, dict) or not isinstance(ext_payload, dict):
        raise ExternalLabelRemapError(
            'class_label_map.json must contain a JSON object.'
        )

    train_encoding, _train_labels = encoding_and_labels_from_map_payload(
        train_payload, target_column,
    )
    _ext_encoding, ext_labels = encoding_and_labels_from_map_payload(
        ext_payload, target_column,
    )
    if not train_encoding:
        raise ExternalLabelRemapError(
            f'Training class_label_map.json has no usable encoding for target '
            f'{target_column!r}: {train_map_path}'
        )
    if not ext_labels:
        raise ExternalLabelRemapError(
            f'External class_label_map.json has no labels_by_code for target '
            f'{target_column!r}: {ext_map_path}'
        )

    code_map = build_external_to_train_code_map(train_encoding, ext_labels)
    if not code_map:
        raise ExternalLabelRemapError(
            'No overlapping class labels between training and external '
            'class_label_map.json files; cannot remap external codes safely.'
        )

    y_ext = y_external if hasattr(y_external, 'map') else pd.Series(y_external)
    y_ext_codes = pd.to_numeric(y_ext, errors='coerce').astype('Int64')
    mapped = y_ext_codes.map(code_map)
    valid = mapped.notna()
    n_total = int(len(mapped))
    n_mapped = int(valid.sum())
    if n_mapped == 0:
        raise ExternalLabelRemapError(
            f'None of {n_total} external label(s) could be remapped to training '
            f'codes (built code map size={len(code_map)}).'
        )
    stats = {
        'n_total': n_total,
        'n_mapped': n_mapped,
        'n_dropped': n_total - n_mapped,
        'code_map': dict(code_map),
    }
    return mapped.loc[valid].astype(int), valid, stats


def load_class_label_map(
    results_root: Optional[str],
    target_column: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load class_label_map.json saved during data identification."""
    if not results_root:
        return None
    path = class_label_map_path(results_root)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if target_column and isinstance(payload.get('columns'), dict):
        col_payload = payload['columns'].get(target_column)
        if isinstance(col_payload, dict):
            return col_payload
    if payload.get('labels_by_code'):
        return payload
    columns = payload.get('columns')
    if isinstance(columns, dict) and len(columns) == 1:
        return next(iter(columns.values()))
    return None


def class_names_from_row(
    data: Dict[str, Any],
    results_root: Optional[str] = None,
) -> List[str]:
    """Human-readable class labels for plots (prefers Class Labels from Final_Results)."""
    labels = _parse_string_list_field(data, 'Class Labels')
    if labels:
        return labels
    codes = _parse_string_list_field(data, 'Class Names')
    if not codes:
        codes = _parse_string_list_field(data, 'class_names')
    encoding = _parse_label_map_field(data)
    if codes:
        if encoding:
            return display_labels_for_class_codes(codes, encoding_map=encoding)
        return [str(c) for c in codes]
    meta = load_class_label_map(results_root)
    if meta and meta.get('labels_by_code'):
        n_classes = len(meta['labels_by_code'])
        default_codes = list(range(n_classes))
        return display_labels_for_class_codes(
            default_codes, labels_by_code=meta['labels_by_code'],
        )
    return []


def classification_ovr_npz_path(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[str]:
    """Locate this pipeline's OvR ROC arrays (plot cache, else legacy per-plot NPZ)."""
    subset = _subset_display(subset)
    cache_path = _resolve_plot_cache_file(data, results_root, subset)
    if cache_path and read_plot_cache_fields(cache_path, subset, 'roc_curve_ovr', 'fpr_ovr'):
        return cache_path
    folder = classifier_output_dir(results_root, data, subset)
    return _first_existing(folder, [f'roc_curve_ovr_{s}_{subset}_data.npz' for s in _classification_stems(data)])


def classification_pr_ovr_npz_path(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[str]:
    """
    Find the NPZ holding multiclass one-vs-rest Precision-Recall arrays.

    Tries the consolidated ``*_plot_cache.npz`` (``precision_ovr`` under
    ``precision_recall_ovr``), then legacy
    ``precision_recall_ovr_{clf}_{subset}_data.npz``; only this pipeline's files.
    Returns the absolute path or ``None``. Read it with
    ``load_pr_ovr_payload_from_npz`` / ``extract_pr_ovr_payload``.
    """
    subset = _subset_display(subset)
    cache_path = _resolve_plot_cache_file(data, results_root, subset)
    if cache_path and read_plot_cache_fields(cache_path, subset, 'precision_recall_ovr', 'precision_ovr'):
        return cache_path
    folder = classifier_output_dir(results_root, data, subset)
    return _first_existing(
        folder, [f'precision_recall_ovr_{s}_{subset}_data.npz' for s in _classification_stems(data)],
    )


def _curves_from_ovr_field(raw: Any) -> List[np.ndarray]:
    """
    Normalize OvR curve storage to a list of 1-D float arrays.

    Preferred storage is a 1-D object array of per-class curves. Equal-length
    curves may collapse to a 2-D array of shape (n_classes, n_points), including
    a 2-D object array of scalars, which must be read row-wise, not raveled.
    """
    if raw is None:
        return []
    arr = np.asarray(raw)
    if arr.ndim >= 2:
        return [np.asarray(arr[i], dtype=float).flatten() for i in range(arr.shape[0])]
    if arr.dtype == object:
        curves: List[np.ndarray] = []
        for item in arr.ravel():
            if item is None:
                continue
            curves.append(np.asarray(item, dtype=float).flatten())
        return curves
    return [np.asarray(arr, dtype=float).flatten()]


def load_roc_ovr_payload_from_npz(npz_path: str, *, subset: Optional[str] = None) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'roc_curve_ovr',
                'fpr_ovr', 'tpr_ovr', 'auc_ovr', 'macro_auc', 'class_names',
            )
            if 'fpr_ovr' in fields and 'tpr_ovr' in fields:
                fpr_ovr = _curves_from_ovr_field(fields['fpr_ovr'])
                tpr_ovr = _curves_from_ovr_field(fields['tpr_ovr'])
                auc_ovr = np.asarray(fields.get('auc_ovr', []), dtype=float).flatten().tolist()
                macro_auc = None
                if 'macro_auc' in fields:
                    macro_arr = np.asarray(fields['macro_auc'], dtype=float).flatten()
                    if macro_arr.size and np.isfinite(macro_arr[0]):
                        macro_auc = float(macro_arr[0])
                class_names = []
                if 'class_names' in fields:
                    class_names = [str(x) for x in np.asarray(fields['class_names']).tolist()]
                if not fpr_ovr or not tpr_ovr:
                    return None
                return {
                    'fpr_ovr': fpr_ovr,
                    'tpr_ovr': tpr_ovr,
                    'auc_ovr': auc_ovr,
                    'macro_auc': macro_auc,
                    'class_names': class_names,
                    'multiclass': True,
                }
        loaded = np.load(npz_path, allow_pickle=True)
        fpr_ovr = _curves_from_ovr_field(loaded['fpr_ovr'])
        tpr_ovr = _curves_from_ovr_field(loaded['tpr_ovr'])
        auc_ovr = np.asarray(loaded['auc_ovr'], dtype=float).flatten().tolist()
        macro_auc = None
        if 'macro_auc' in loaded:
            macro_arr = np.asarray(loaded['macro_auc'], dtype=float).flatten()
            if macro_arr.size and np.isfinite(macro_arr[0]):
                macro_auc = float(macro_arr[0])
        class_names = []
        if 'class_names' in loaded:
            class_names = [str(x) for x in loaded['class_names'].tolist()]
        if not fpr_ovr or not tpr_ovr:
            return None
        return {
            'fpr_ovr': fpr_ovr,
            'tpr_ovr': tpr_ovr,
            'auc_ovr': auc_ovr,
            'macro_auc': macro_auc,
            'class_names': class_names,
            'multiclass': True,
        }
    except Exception:
        return None


def extract_roc_ovr_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build a multiclass one-vs-rest ROC payload for one subset.

    Prefers ``FPR OVR {subset}`` style CSV columns; otherwise, if
    ``results_root`` is set, loads the NPZ from ``classification_ovr_npz_path``.
    Returns ``fpr_ovr``, ``tpr_ovr``, ``auc_ovr``, ``macro_auc``,
    ``class_names`` and ``multiclass=True``, or ``None`` when unavailable.
    """
    subset = _subset_display(subset)
    label = subset.capitalize()
    fpr_key = _find_key(data, f'FPR OVR {label}')
    tpr_key = _find_key(data, f'TPR OVR {label}')
    auc_key = _find_key(data, f'AUC OVR {label}')
    macro_key = _find_key(data, f'ROC-AUC {label}')
    fpr_ovr = parse_nested_list_value(data.get(fpr_key)) if fpr_key else None
    tpr_ovr = parse_nested_list_value(data.get(tpr_key)) if tpr_key else None
    if fpr_ovr and tpr_ovr:
        auc_ovr = parse_nested_list_value(data.get(auc_key)) if auc_key else None
        return {
            'fpr_ovr': fpr_ovr,
            'tpr_ovr': tpr_ovr,
            'auc_ovr': auc_ovr or [],
            'macro_auc': _scalar_value(data, macro_key) if macro_key else None,
            'class_names': class_names_from_row(data, results_root=results_root),
            'multiclass': True,
        }
    if results_root:
        npz_path = classification_ovr_npz_path(data, results_root, subset)
        if npz_path:
            payload = load_roc_ovr_payload_from_npz(npz_path, subset=subset)
            if payload and payload.get('macro_auc') is None and macro_key:
                payload['macro_auc'] = _scalar_value(data, macro_key)
            if payload and not payload.get('class_names'):
                payload['class_names'] = class_names_from_row(data, results_root=results_root)
            return payload
    return None


def load_pr_ovr_payload_from_npz(npz_path: str, *, subset: Optional[str] = None) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'precision_recall_ovr',
                'precision_ovr', 'recall_ovr', 'ap_ovr', 'macro_ap', 'class_names',
            )
            if 'precision_ovr' in fields and 'recall_ovr' in fields:
                precision_ovr = _curves_from_ovr_field(fields['precision_ovr'])
                recall_ovr = _curves_from_ovr_field(fields['recall_ovr'])
                ap_ovr = np.asarray(fields.get('ap_ovr', []), dtype=float).flatten().tolist()
                macro_ap = None
                if 'macro_ap' in fields:
                    macro_arr = np.asarray(fields['macro_ap'], dtype=float).flatten()
                    if macro_arr.size and np.isfinite(macro_arr[0]):
                        macro_ap = float(macro_arr[0])
                class_names = []
                if 'class_names' in fields:
                    class_names = [str(x) for x in np.asarray(fields['class_names']).tolist()]
                if not precision_ovr or not recall_ovr:
                    return None
                return {
                    'precision_ovr': precision_ovr,
                    'recall_ovr': recall_ovr,
                    'ap_ovr': ap_ovr,
                    'macro_ap': macro_ap,
                    'class_names': class_names,
                    'multiclass': True,
                    'pr_curves': True,
                }
        loaded = np.load(npz_path, allow_pickle=True)
        precision_ovr = _curves_from_ovr_field(loaded['precision_ovr'])
        recall_ovr = _curves_from_ovr_field(loaded['recall_ovr'])
        ap_ovr = np.asarray(loaded['ap_ovr'], dtype=float).flatten().tolist()
        macro_ap = None
        if 'macro_ap' in loaded:
            macro_arr = np.asarray(loaded['macro_ap'], dtype=float).flatten()
            if macro_arr.size and np.isfinite(macro_arr[0]):
                macro_ap = float(macro_arr[0])
        class_names = []
        if 'class_names' in loaded:
            class_names = [str(x) for x in loaded['class_names'].tolist()]
        if not precision_ovr or not recall_ovr:
            return None
        return {
            'precision_ovr': precision_ovr,
            'recall_ovr': recall_ovr,
            'ap_ovr': ap_ovr,
            'macro_ap': macro_ap,
            'class_names': class_names,
            'multiclass': True,
            'pr_curves': True,
        }
    except Exception:
        return None


def extract_pr_ovr_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build a multiclass one-vs-rest Precision-Recall payload for one subset.

    Prefers ``Precision OVR {subset}`` style CSV columns; otherwise, if
    ``results_root`` is set, loads the NPZ from ``classification_pr_ovr_npz_path``.
    Returns ``precision_ovr``, ``recall_ovr``, ``ap_ovr``, ``macro_ap``,
    ``class_names``, ``multiclass=True`` and ``pr_curves=True`` (draw curves,
    not P/R/F1 bars), or ``None`` when unavailable.
    """
    subset = _subset_display(subset)
    label = subset.capitalize()
    prec_key = _find_key(data, f'Precision OVR {label}')
    recall_key = _find_key(data, f'Recall OVR {label}')
    ap_key = _find_key(data, f'AP OVR {label}')
    macro_key = _find_key(data, f'Average Precision {label}')
    precision_ovr = parse_nested_list_value(data.get(prec_key)) if prec_key else None
    recall_ovr = parse_nested_list_value(data.get(recall_key)) if recall_key else None
    if precision_ovr and recall_ovr:
        ap_ovr = parse_nested_list_value(data.get(ap_key)) if ap_key else []
        return {
            'precision_ovr': precision_ovr,
            'recall_ovr': recall_ovr,
            'ap_ovr': ap_ovr or [],
            'macro_ap': _scalar_value(data, macro_key) if macro_key else None,
            'class_names': class_names_from_row(data, results_root=results_root),
            'multiclass': True,
            'pr_curves': True,
        }
    if results_root:
        npz_path = classification_pr_ovr_npz_path(data, results_root, subset)
        if npz_path:
            payload = load_pr_ovr_payload_from_npz(npz_path, subset=subset)
            if payload and payload.get('macro_ap') is None and macro_key:
                payload['macro_ap'] = _scalar_value(data, macro_key)
            if payload and not payload.get('class_names'):
                payload['class_names'] = class_names_from_row(data, results_root=results_root)
            return payload
    return None


def classification_separation_ovr_npz_path(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[str]:
    """Locate the raw per-class probability matrix for the multiclass
    Class Probability Distribution plot (no CSV-column fallback; this is
    only ever in the plot-cache NPZ, never Final_Results.csv)."""
    subset = _subset_display(subset)
    cache_path = _resolve_plot_cache_file(data, results_root, subset)
    if cache_path and read_plot_cache_fields(cache_path, subset, 'separation_plot_ovr', 'y_proba_ovr'):
        return cache_path
    folder = classifier_output_dir(results_root, data, subset)
    safe = classification_safe_clf_key(clf_key_from_row(data))
    legacy = os.path.join(folder, f'separation_plot_ovr_{safe}_{subset}_data.npz')
    if os.path.isfile(legacy):
        return legacy
    return None


def load_separation_ovr_payload_from_npz(
    npz_path: str, *, subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Raw one-vs-rest separation data: y_true (n_samples,) + y_proba_ovr
    (n_samples, n_classes). Pair with ``separation_payload_for_class`` to get
    a payload shaped for the existing binary separation-plot renderer."""
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'separation_plot_ovr', 'y_true', 'y_proba_ovr', 'class_names',
            )
            if 'y_true' not in fields or 'y_proba_ovr' not in fields:
                return None
            loaded = fields
        else:
            loaded = np.load(npz_path, allow_pickle=True)
        y_true = np.asarray(loaded['y_true'], dtype=float).flatten()
        y_proba_ovr = np.asarray(loaded['y_proba_ovr'], dtype=float)
        if y_true.size == 0 or y_proba_ovr.size == 0:
            return None
        class_names = []
        if 'class_names' in loaded:
            class_names = [str(x) for x in np.asarray(loaded['class_names']).tolist()]
        return {
            'y_true': y_true,
            'y_proba_ovr': y_proba_ovr,
            'class_names': class_names,
            'multiclass': True,
        }
    except Exception:
        return None


def extract_separation_ovr_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Raw one-vs-rest separation payload for one subset (multiclass only)."""
    if not results_root:
        return None
    npz_path = classification_separation_ovr_npz_path(data, results_root, subset)
    if not npz_path:
        return None
    payload = load_separation_ovr_payload_from_npz(npz_path, subset=subset)
    if payload and not payload.get('class_names'):
        payload['class_names'] = class_names_from_row(data, results_root=results_root)
    return payload


def separation_payload_for_class(
    ovr_payload: Optional[Dict[str, Any]], class_index: int,
) -> Optional[Dict[str, Any]]:
    """Binarize a raw OvR separation payload for one chosen class, in the
    exact shape the existing binary separation-plot renderer expects:
    class_index's probability column as y_scores, and y_true rebuilt as
    "this class" (1) vs "every other class, pooled" (0)."""
    if not ovr_payload:
        return None
    y_true_raw = ovr_payload.get('y_true')
    y_proba_ovr = ovr_payload.get('y_proba_ovr')
    if y_true_raw is None or y_proba_ovr is None:
        return None
    y_proba_ovr = np.asarray(y_proba_ovr, dtype=float)
    if y_proba_ovr.ndim != 2 or not (0 <= class_index < y_proba_ovr.shape[1]):
        return None
    class_names = list(ovr_payload.get('class_names') or [])
    # y_true holds the training codes 0..K-1 (same order as the probability
    # columns), also when this split lacks a class.
    y_true_binary = (np.asarray(y_true_raw, dtype=float) == float(class_index)).astype(float)
    y_scores = y_proba_ovr[:, class_index]
    class_label = class_names[class_index] if class_index < len(class_names) else str(class_index)
    return {
        'y_true': y_true_binary,
        'y_scores': y_scores,
        'class_values': np.array([0.0, 1.0]),
        'class_label': class_label,
        'class_display': ('Rest', class_label),
    }


def extract_per_class_metrics_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build a multiclass per-class Precision / Recall / F1 payload from CSV columns.

    Fallback when OvR PR curves are unavailable; the GUI then draws grouped bars.
    Missing P or R become NaN when F1 exists; missing F1 is derived from P and R.
    Returns ``None`` if no F1 can be found or derived.
    """
    subset = _subset_display(subset)
    label = subset.capitalize()
    prec_key = _find_key(data, f'Precision per class {label}')
    recall_key = _find_key(data, f'Recall per class {label}')
    f1_key = _find_key(data, f'F1-score Values {label}')
    precision = parse_nested_list_value(data.get(prec_key)) if prec_key else None
    recall = parse_nested_list_value(data.get(recall_key)) if recall_key else None
    f1_values = parse_nested_list_value(data.get(f1_key)) if f1_key else None
    if not precision and f1_values:
        precision = [np.nan] * len(f1_values)
    if not recall and f1_values:
        recall = [np.nan] * len(f1_values)
    if not f1_values and precision and recall:
        f1_values = [
            (2 * p * r / (p + r)) if p and r and (p + r) > 0 else 0.0
            for p, r in zip(precision, recall)
        ]
    if not f1_values or len(f1_values) == 0:
        return None
    n = len(f1_values)
    if precision and len(precision) != n:
        precision = None
    if recall and len(recall) != n:
        recall = None
    return {
        'precision': [float(x) for x in (precision or [np.nan] * n)],
        'recall': [float(x) for x in (recall or [np.nan] * n)],
        'f1': [float(x) for x in f1_values],
        'class_names': class_names_from_row(data, results_root=results_root),
        'macro_precision': _scalar_value(data, f'Precision {label}'),
        'macro_recall': _scalar_value(data, f'Recall {label}'),
        'macro_f1': _scalar_value(data, f'F1-score {label}'),
        'multiclass': True,
    }


def _scalar_value(data: Dict[str, Any], key: str) -> Optional[float]:
    if key not in data:
        return None
    value = data.get(key)
    if value is None:
        return None
    try:
        if isinstance(value, float) and np.isnan(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _find_key(data: Dict[str, Any], *candidates: str) -> Optional[str]:
    for candidate in candidates:
        if candidate in data:
            return candidate
    lower_map = {str(k).lower(): k for k in data.keys()}
    for candidate in candidates:
        found = lower_map.get(candidate.lower())
        if found is not None:
            return str(found)
    return None


def _resolve_plot_cache_file(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[str]:
    """
    Locate the consolidated ``*_plot_cache.npz`` of this pipeline and subset.

    Only exact stems are accepted (``classification_plot_cache_path``, or the stem of
    results saved before the cleaning method was part of it): another pipeline's
    cache in the same classifier folder is never used. Returns None if missing.
    """
    folder = classifier_output_dir(results_root, data, subset)
    return _first_existing(folder, [f'{s}{PLOT_CACHE_SUFFIX}' for s in _classification_stems(data)])


def classification_plot_data_npz_path(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset: str,
) -> Optional[str]:
    """Path to saved curve/CM arrays for live GUI redraw."""
    category = (category or '').strip().lower()
    subset = _subset_display(subset)
    if category not in CLASSIFICATION_PLOT_CATEGORIES or subset not in ('train', 'test', 'external'):
        return None
    probe_fields = {
        'roc_curve': ('fpr', 'tpr'),
        'precision_recall': ('precision', 'recall'),
        'calibration_curve': ('mean_pred', 'frac_true'),
        'decision_curve': ('threshold', 'nb_model'),
        'class_distribution': ('labels', 'counts'),
        'confusion_matrix': ('cm',),
        'cumulative_gains_lift': ('sample_pct', 'gains'),
        'separation_plot': ('y_true', 'y_scores'),
    }
    fields = probe_fields.get(category, ())

    cache_path = _resolve_plot_cache_file(data, results_root, subset)
    if cache_path and fields and read_plot_cache_fields(cache_path, subset, category, *fields):
        return cache_path

    folder = classifier_output_dir(results_root, data, subset)
    return _first_existing(folder, [f'{category}_{s}_{subset}_data.npz' for s in _classification_stems(data)])


def load_roc_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(npz_path, subset, 'roc_curve', 'fpr', 'tpr', 'auc')
            if 'fpr' in fields and 'tpr' in fields:
                fpr = np.asarray(fields['fpr'], dtype=float).flatten()
                tpr = np.asarray(fields['tpr'], dtype=float).flatten()
                if fpr.size == 0 or tpr.size == 0:
                    return None
                auc_value = None
                if 'auc' in fields:
                    auc_arr = np.asarray(fields['auc'], dtype=float).flatten()
                    if auc_arr.size:
                        auc_value = float(auc_arr[0])
                return {'fpr': fpr, 'tpr': tpr, 'auc': auc_value}
        loaded = np.load(npz_path)
        fpr = np.asarray(loaded['fpr'], dtype=float).flatten()
        tpr = np.asarray(loaded['tpr'], dtype=float).flatten()
        if fpr.size == 0 or tpr.size == 0:
            return None
        auc_value = None
        if 'auc' in loaded:
            auc_arr = np.asarray(loaded['auc'], dtype=float).flatten()
            if auc_arr.size:
                auc_value = float(auc_arr[0])
        return {'fpr': fpr, 'tpr': tpr, 'auc': auc_value}
    except Exception:
        return None


def load_pr_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(npz_path, subset, 'precision_recall', 'precision', 'recall')
            if 'precision' in fields and 'recall' in fields:
                precision = np.asarray(fields['precision'], dtype=float).flatten()
                recall = np.asarray(fields['recall'], dtype=float).flatten()
                if precision.size == 0 or recall.size == 0:
                    return None
                return {'precision': precision, 'recall': recall}
        loaded = np.load(npz_path)
        precision = np.asarray(loaded['precision'], dtype=float).flatten()
        recall = np.asarray(loaded['recall'], dtype=float).flatten()
        if precision.size == 0 or recall.size == 0:
            return None
        return {'precision': precision, 'recall': recall}
    except Exception:
        return None


def load_cm_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(npz_path, subset, 'confusion_matrix', 'cm')
            if 'cm' in fields:
                cm = np.asarray(fields['cm'], dtype=float)
                if cm.size == 0:
                    return None
                return {'cm': cm}
        loaded = np.load(npz_path)
        cm = np.asarray(loaded['cm'], dtype=float)
        if cm.size == 0:
            return None
        return {'cm': cm}
    except Exception:
        return None


def load_cumulative_gains_lift_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'cumulative_gains_lift',
                'sample_pct', 'gains', 'baseline', 'lift',
            )
            if 'sample_pct' in fields and 'gains' in fields:
                sample_pct = np.asarray(fields['sample_pct'], dtype=float).flatten()
                gains = np.asarray(fields['gains'], dtype=float).flatten()
                baseline = np.asarray(fields.get('baseline', []), dtype=float).flatten()
                lift = np.asarray(fields.get('lift', []), dtype=float).flatten()
                if sample_pct.size == 0 or gains.size == 0:
                    return None
                return {
                    'sample_pct': sample_pct,
                    'gains': gains,
                    'baseline': baseline,
                    'lift': lift,
                }
        loaded = np.load(npz_path)
        sample_pct = np.asarray(loaded['sample_pct'], dtype=float).flatten()
        gains = np.asarray(loaded['gains'], dtype=float).flatten()
        baseline = np.asarray(loaded['baseline'], dtype=float).flatten()
        lift = np.asarray(loaded['lift'], dtype=float).flatten()
        if sample_pct.size == 0 or gains.size == 0:
            return None
        return {
            'sample_pct': sample_pct,
            'gains': gains,
            'baseline': baseline,
            'lift': lift,
        }
    except Exception:
        return None


def load_calibration_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    def _optional_pair(source, x_key: str, y_key: str):
        """(x, y) from ``source`` if both keys are present and same length, else None."""
        if x_key not in source or y_key not in source:
            return None
        try:
            x = np.asarray(source[x_key], dtype=float).flatten()
            y = np.asarray(source[y_key], dtype=float).flatten()
        except (TypeError, ValueError):
            return None
        if x.size == 0 or y.size == 0 or x.size != y.size:
            return None
        return x, y

    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'calibration_curve',
                'mean_pred', 'frac_true', 'ci_lower', 'ci_upper', 'lowess_x', 'lowess_y',
                'conf', 'obs',
            )
            if 'mean_pred' in fields and 'frac_true' in fields:
                mean_pred = np.asarray(fields['mean_pred'], dtype=float).flatten()
                frac_true = np.asarray(fields['frac_true'], dtype=float).flatten()
                if (
                    mean_pred.size == 0 or frac_true.size == 0
                    or mean_pred.size != frac_true.size
                ):
                    return None
                payload = {'mean_pred': mean_pred, 'frac_true': frac_true}
                ci = _optional_pair(fields, 'ci_lower', 'ci_upper')
                if ci is not None and ci[0].size == mean_pred.size:
                    payload['ci_lower'], payload['ci_upper'] = ci
                lowess = _optional_pair(fields, 'lowess_x', 'lowess_y')
                if lowess is not None:
                    payload['lowess_x'], payload['lowess_y'] = lowess
                raw = _optional_pair(fields, 'conf', 'obs')
                if raw is not None:
                    payload['conf'], payload['obs'] = raw
                return payload
        loaded = np.load(npz_path)
        mean_pred = np.asarray(loaded['mean_pred'], dtype=float).flatten()
        frac_true = np.asarray(loaded['frac_true'], dtype=float).flatten()
        if mean_pred.size == 0 or frac_true.size == 0 or mean_pred.size != frac_true.size:
            return None
        payload = {'mean_pred': mean_pred, 'frac_true': frac_true}
        ci = _optional_pair(loaded, 'ci_lower', 'ci_upper')
        if ci is not None and ci[0].size == mean_pred.size:
            payload['ci_lower'], payload['ci_upper'] = ci
        lowess = _optional_pair(loaded, 'lowess_x', 'lowess_y')
        if lowess is not None:
            payload['lowess_x'], payload['lowess_y'] = lowess
        raw = _optional_pair(loaded, 'conf', 'obs')
        if raw is not None:
            payload['conf'], payload['obs'] = raw
        return payload
    except Exception:
        return None


CALIBRATION_LOWESS_CI_BOOTSTRAPS = 40
_CALIBRATION_LOWESS_CI_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
_CALIBRATION_LOWESS_CI_CACHE_MAX = 12


def bootstrap_calibration_lowess_ci(
    conf,
    obs,
    grid,
    *,
    frac: float = 0.7,
    n_boot: int = CALIBRATION_LOWESS_CI_BOOTSTRAPS,
    ci_level: float = 0.95,
    random_state: int = 0,
) -> Optional[Dict[str, np.ndarray]]:
    """Percentile bootstrap 95% CI band for the LOWESS calibration curve.

    Same recipe as Survival's ``bootstrap_cox_rcs_calibration_ci``: resample
    (confidence, outcome) pairs, refit, aggregate pointwise on ``grid``. Each
    resample's curve is interpolated onto ``grid`` only within its own observed
    range, because LOWESS cannot predict at x and extrapolation is unreliable.

    Call lazily (e.g. a "Shadow" toggle), not at search time. Not persisted;
    the last 12 inputs are cached in memory.
    """
    conf = np.asarray(conf, dtype=float).ravel()
    obs = np.asarray(obs, dtype=float).ravel()
    grid = np.asarray(grid, dtype=float).ravel()
    n = int(conf.size)
    if n < 15 or obs.size != n or grid.size < 3:
        return None
    n_boot = int(max(10, n_boot))
    key = (
        n,
        round(float(np.nanmean(conf)), 8), round(float(np.nanstd(conf)), 8),
        round(float(np.nanmean(obs)), 8),
        round(float(frac), 4), n_boot,
        int(grid.size), round(float(grid[0]), 8), round(float(grid[-1]), 8),
        int(random_state),
    )
    cached = _CALIBRATION_LOWESS_CI_CACHE.get(key)
    if cached is not None:
        lo_c, hi_c = cached
        if lo_c.shape == grid.shape and hi_c.shape == grid.shape:
            return {'lo': lo_c, 'hi': hi_c}

    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
    except ImportError:
        return None

    rng = np.random.RandomState(int(random_state))
    span = float(min(1.0, max(float(frac), 30.0 / float(n))))
    rows: List[np.ndarray] = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        try:
            fit = np.asarray(
                lowess(obs[idx], conf[idx], frac=span, it=0, return_sorted=True),
                dtype=float,
            )
        except Exception:
            continue
        if fit.ndim != 2 or fit.shape[0] < 2:
            continue
        fx, fy = fit[:, 0], fit[:, 1]
        within = (grid >= fx[0]) & (grid <= fx[-1])
        if not np.any(within):
            continue
        y_grid = np.full(grid.shape, np.nan, dtype=float)
        y_grid[within] = np.interp(grid[within], fx, fy)
        rows.append(y_grid)
    if len(rows) < 8:
        return None
    arr = np.vstack(rows)
    tail = 0.5 * (1.0 - float(ci_level)) * 100.0
    with np.errstate(invalid='ignore'):
        lo = np.nanpercentile(arr, tail, axis=0)
        hi = np.nanpercentile(arr, 100.0 - tail, axis=0)
    lo = np.clip(np.asarray(lo, dtype=float), 0.0, 1.0)
    hi = np.clip(np.asarray(hi, dtype=float), 0.0, 1.0)
    swap = lo > hi
    if np.any(swap):
        lo[swap], hi[swap] = hi[swap], lo[swap]
    if len(_CALIBRATION_LOWESS_CI_CACHE) >= _CALIBRATION_LOWESS_CI_CACHE_MAX:
        try:
            _CALIBRATION_LOWESS_CI_CACHE.pop(next(iter(_CALIBRATION_LOWESS_CI_CACHE)))
        except Exception:
            _CALIBRATION_LOWESS_CI_CACHE.clear()
    _CALIBRATION_LOWESS_CI_CACHE[key] = (lo, hi)
    return {'lo': lo, 'hi': hi}


def _normalize_decision_curve_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Aligned threshold / net-benefit arrays, or None if unusable."""
    if not payload:
        return None
    threshold = coerce_curve_array(payload.get('threshold'))
    nb_model = coerce_curve_array(payload.get('nb_model'))
    if threshold.size == 0 or nb_model.size == 0 or threshold.size != nb_model.size:
        return None
    nb_all = coerce_curve_array(payload.get('nb_all'))
    nb_none = coerce_curve_array(payload.get('nb_none'))
    nia = coerce_curve_array(payload.get('nb_intervention_avoided'))
    if nb_all.size != threshold.size:
        nb_all = np.full(threshold.shape, np.nan, dtype=float)
    if nb_none.size != threshold.size:
        nb_none = np.zeros(threshold.shape, dtype=float)
    if nia.size != threshold.size:
        nia = np.full(threshold.shape, np.nan, dtype=float)
    prevalence = payload.get('prevalence')
    try:
        if isinstance(prevalence, (list, tuple, np.ndarray)):
            p_arr = np.asarray(prevalence, dtype=float).flatten()
            prevalence = float(p_arr[0]) if p_arr.size else np.nan
        elif prevalence is None:
            prevalence = np.nan
        else:
            prevalence = float(prevalence)
    except (TypeError, ValueError):
        prevalence = np.nan
    return {
        'threshold': threshold.astype(float),
        'nb_model': nb_model.astype(float),
        'nb_all': nb_all.astype(float),
        'nb_none': nb_none.astype(float),
        'nb_intervention_avoided': nia.astype(float),
        'prevalence': prevalence,
    }


def load_decision_curve_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'decision_curve',
                'threshold', 'nb_model', 'nb_all', 'nb_none',
                'nb_intervention_avoided', 'prevalence',
            )
            if 'threshold' in fields and 'nb_model' in fields:
                return _normalize_decision_curve_payload(fields)
        loaded = np.load(npz_path)
        return _normalize_decision_curve_payload({
            'threshold': loaded['threshold'] if 'threshold' in loaded else None,
            'nb_model': loaded['nb_model'] if 'nb_model' in loaded else None,
            'nb_all': loaded['nb_all'] if 'nb_all' in loaded else None,
            'nb_none': loaded['nb_none'] if 'nb_none' in loaded else None,
            'nb_intervention_avoided': (
                loaded['nb_intervention_avoided']
                if 'nb_intervention_avoided' in loaded else None
            ),
            'prevalence': loaded['prevalence'] if 'prevalence' in loaded else None,
        })
    except Exception:
        return None


def _normalize_class_distribution_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Normalize a class-distribution dict into one plot-ready shape.

    Needs aligned ``labels`` and ``counts``; recomputes ``proportions`` when
    missing or mismatched and ``n_samples`` from the count sum if absent. Returns
    ``{labels, counts, proportions, n_samples, n_classes}`` or ``None`` if invalid.
    Shared by the NPZ, ``class_balance_report.json`` and CM-based loaders.
    """
    if not payload:
        return None
    labels_raw = payload.get('labels')
    counts = coerce_curve_array(payload.get('counts'))
    if labels_raw is None or counts.size == 0:
        return None
    labels = [str(x) for x in np.asarray(labels_raw, dtype=object).flatten().tolist()]
    if not labels or len(labels) != counts.size:
        return None
    proportions = coerce_curve_array(payload.get('proportions'))
    if proportions.size != counts.size:
        total = float(np.sum(counts))
        proportions = (
            counts / total if total > 0 else np.zeros_like(counts, dtype=float)
        )
    n_samples = payload.get('n_samples')
    try:
        if isinstance(n_samples, (list, tuple, np.ndarray)):
            n_arr = np.asarray(n_samples, dtype=float).flatten()
            n_samples = int(n_arr[0]) if n_arr.size else int(np.sum(counts))
        elif n_samples is None:
            n_samples = int(np.sum(counts))
        else:
            n_samples = int(n_samples)
    except (TypeError, ValueError):
        n_samples = int(np.sum(counts))
    return {
        'labels': labels,
        'counts': counts.astype(float),
        'proportions': proportions.astype(float),
        'n_samples': n_samples,
        'n_classes': len(labels),
    }


def load_class_distribution_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'class_distribution',
                'labels', 'counts', 'proportions', 'n_samples',
            )
            return _normalize_class_distribution_payload(fields)
        loaded = np.load(npz_path, allow_pickle=True)
        return _normalize_class_distribution_payload({
            'labels': loaded['labels'] if 'labels' in loaded else None,
            'counts': loaded['counts'] if 'counts' in loaded else None,
            'proportions': loaded['proportions'] if 'proportions' in loaded else None,
            'n_samples': loaded['n_samples'] if 'n_samples' in loaded else None,
        })
    except Exception:
        return None


def load_class_distribution_from_balance_report(
    results_root: str,
    subset: str,
) -> Optional[Dict[str, Any]]:
    """Load per-split distribution from ``class_balance_report.json`` when present."""
    try:
        from classification.classification_imbalance import load_class_balance_report
    except ImportError:
        try:
            from .classification_imbalance import load_class_balance_report
        except ImportError:
            return None
    report = load_class_balance_report(results_root)
    if not report:
        return None
    subset = _subset_display(subset)
    splits = report.get('class_distribution_splits') or {}
    payload = splits.get(subset)
    if payload:
        return _normalize_class_distribution_payload(payload)
    # Older reports only stored overall train balance under class_balance.
    if subset == 'train':
        balance = report.get('class_balance') or {}
        counts_map = balance.get('counts') or {}
        proportions_map = balance.get('proportions') or {}
        if not counts_map:
            return None
        labels = list(counts_map.keys())
        counts = [int(counts_map[k]) for k in labels]
        proportions = [
            float(proportions_map.get(k, 0.0)) for k in labels
        ]
        return _normalize_class_distribution_payload({
            'labels': labels,
            'counts': counts,
            'proportions': proportions,
            'n_samples': balance.get('n_samples'),
        })
    return None


def extract_roc_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    subset = _subset_display(subset)
    label = subset.capitalize()
    fpr_key = _find_key(data, f'FPR {label}', f'FPR Values {label}')
    tpr_key = _find_key(data, f'TPR {label}', f'TPR Values {label}')
    auc_key = _find_key(data, f'ROC-AUC {label}', f'AUC {label}')
    fpr = parse_array_value(data.get(fpr_key)) if fpr_key else None
    tpr = parse_array_value(data.get(tpr_key)) if tpr_key else None
    if fpr is not None and tpr is not None and len(fpr) > 0 and len(tpr) > 0:
        return {
            'fpr': fpr,
            'tpr': tpr,
            'auc': _scalar_value(data, auc_key) if auc_key else None,
        }
    if results_root:
        npz_path = classification_plot_data_npz_path(data, results_root, 'roc_curve', subset)
        if npz_path:
            payload = load_roc_payload_from_npz(
                npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
            )
            if payload is not None and payload.get('auc') is None and auc_key:
                payload['auc'] = _scalar_value(data, auc_key)
            return payload
    return None


def extract_pr_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    subset = _subset_display(subset)
    label = subset.capitalize()
    precision_key = _find_key(data, f'Precision Values {label}')
    recall_key = _find_key(data, f'Recall Values {label}')
    precision = parse_array_value(data.get(precision_key)) if precision_key else None
    recall = parse_array_value(data.get(recall_key)) if recall_key else None
    if precision is not None and recall is not None and len(precision) > 0 and len(recall) > 0:
        return {'precision': precision, 'recall': recall}
    if results_root:
        npz_path = classification_plot_data_npz_path(data, results_root, 'precision_recall', subset)
        if npz_path:
            return load_pr_payload_from_npz(
                npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
            )
    return None


def extract_calibration_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Reliability points for one split, from the CSV row (legacy) or plot-cache
    NPZ, plus, when available, the NPZ-only Wilson CI / LOWESS smooth-curve
    arrays merged in on top (the CSV never carries those, so a CSV hit alone
    must not short-circuit the NPZ lookup for them)."""
    subset = _subset_display(subset)
    label = subset.capitalize()
    mean_key = _find_key(data, f'Calibration Prob Mean {label}')
    true_key = _find_key(data, f'Calibration Prob True {label}')
    mean_pred = parse_array_value(data.get(mean_key)) if mean_key else None
    frac_true = parse_array_value(data.get(true_key)) if true_key else None
    payload = None
    if (
        mean_pred is not None and frac_true is not None
        and len(mean_pred) > 0 and len(frac_true) > 0
        and len(mean_pred) == len(frac_true)
    ):
        payload = {'mean_pred': mean_pred, 'frac_true': frac_true}

    npz_payload = None
    if results_root:
        npz_path = classification_plot_data_npz_path(
            data, results_root, 'calibration_curve', subset,
        )
        if npz_path:
            npz_payload = load_calibration_payload_from_npz(
                npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
            )
    if payload is None:
        return npz_payload
    if npz_payload:
        for key in ('ci_lower', 'ci_upper', 'lowess_x', 'lowess_y', 'conf', 'obs'):
            if key in npz_payload:
                payload[key] = npz_payload[key]
    return payload


def extract_decision_curve_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Net-benefit series for one split from CSV dict (rare) or plot-cache NPZ."""
    subset = _subset_display(subset)
    label = subset.capitalize()
    raw_key = _find_key(data, f'Decision Curve {label}')
    if raw_key:
        raw = data.get(raw_key)
        if isinstance(raw, dict):
            payload = _normalize_decision_curve_payload(raw)
            if payload:
                return payload
    if results_root:
        npz_path = classification_plot_data_npz_path(
            data, results_root, 'decision_curve', subset,
        )
        if npz_path:
            return load_decision_curve_payload_from_npz(
                npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
            )
    return None


def extract_class_distribution_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """True-label class counts for a split (NPZ, then balance report, then CM row sums)."""
    subset = _subset_display(subset)
    if results_root:
        npz_path = classification_plot_data_npz_path(
            data, results_root, 'class_distribution', subset,
        )
        if npz_path:
            payload = load_class_distribution_payload_from_npz(
                npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
            )
            if payload:
                return payload
        from_report = load_class_distribution_from_balance_report(results_root, subset)
        if from_report:
            return from_report

    cm_payload = extract_cm_payload(data, subset, results_root=results_root)
    if cm_payload and cm_payload.get('cm') is not None:
        try:
            from classification.classification_imbalance import class_distribution_from_cm
        except ImportError:
            try:
                from .classification_imbalance import class_distribution_from_cm
            except ImportError:
                class_distribution_from_cm = None
        if class_distribution_from_cm is not None:
            return _normalize_class_distribution_payload(
                class_distribution_from_cm(
                    cm_payload['cm'],
                    display_labels=cm_payload.get('class_names'),
                )
            )
    return None


def _finalize_cm_payload(
    cm: np.ndarray,
    data: Dict[str, Any],
    *,
    results_root: Optional[str] = None,
) -> Dict[str, Any]:
    return {'cm': cm, 'class_names': class_names_from_row(data, results_root=results_root)}


def extract_cm_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load the search-time confusion matrix for one split.

    Binary cells use the Train-locked decision threshold applied at search
    time (not a viz-time ``predict()`` / 0.5 cut). Multiclass stays argmax.
    """
    subset = _subset_display(subset)
    label = subset.capitalize()
    cm_key = _find_key(
        data,
        f'Confusion_matrix {label}',
        f'Confusion Matrix {label}',
        f'confusion_matrix_{subset}',
    )
    if cm_key:
        cm_value = data.get(cm_key)
        if isinstance(cm_value, list):
            cm = np.asarray(cm_value, dtype=float)
            if cm.size:
                return _finalize_cm_payload(cm, data, results_root=results_root)
        parsed = parse_array_value(cm_value)
        if parsed is not None and parsed.size:
            if parsed.ndim == 1:
                side = int(np.sqrt(parsed.size))
                if side * side == parsed.size:
                    parsed = parsed.reshape(side, side)
            return _finalize_cm_payload(parsed, data, results_root=results_root)

    if results_root:
        npz_path = classification_plot_data_npz_path(
            data, results_root, 'confusion_matrix', subset,
        )
        if npz_path:
            payload = load_cm_payload_from_npz(
                npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
            )
            if payload is not None:
                payload['class_names'] = class_names_from_row(data, results_root=results_root)
                return payload

    tp_key = _find_key(data, f'True Positive {label}', f'TP {label}')
    fp_key = _find_key(data, f'False Positive {label}', f'FP {label}')
    tn_key = _find_key(data, f'True Negative {label}', f'TN {label}')
    fn_key = _find_key(data, f'False Negative {label}', f'FN {label}')
    if not all((tp_key, fp_key, tn_key, fn_key)):
        return None
    tp = _scalar_value(data, tp_key) or 0.0
    fp = _scalar_value(data, fp_key) or 0.0
    tn = _scalar_value(data, tn_key) or 0.0
    fn = _scalar_value(data, fn_key) or 0.0
    if tp == fp == tn == fn == 0:
        return None
    return _finalize_cm_payload(
        np.array([[tn, fp], [fn, tp]], dtype=float), data, results_root=results_root,
    )


def load_separation_payload_from_npz(
    npz_path: str,
    *,
    subset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    try:
        if subset and npz_path.endswith(PLOT_CACHE_SUFFIX):
            fields = read_plot_cache_fields(
                npz_path, subset, 'separation_plot', 'y_true', 'y_scores',
            )
            if 'y_true' in fields and 'y_scores' in fields:
                y_true = np.asarray(fields['y_true'], dtype=float).flatten()
                y_scores = np.asarray(fields['y_scores'], dtype=float).flatten()
                if y_true.size == 0 or y_scores.size == 0 or y_true.size != y_scores.size:
                    return None
                payload: Dict[str, Any] = {'y_true': y_true, 'y_scores': y_scores}
                if 'class_values' in fields:
                    payload['class_values'] = np.asarray(
                        fields['class_values'], dtype=float,
                    ).flatten()
                if 'bins' in fields:
                    payload['bins'] = np.asarray(fields['bins'], dtype=float).flatten()
                return payload
        loaded = np.load(npz_path)
        y_true = np.asarray(loaded['y_true'], dtype=float).flatten()
        y_scores = np.asarray(loaded['y_scores'], dtype=float).flatten()
        if y_true.size == 0 or y_scores.size == 0 or y_true.size != y_scores.size:
            return None
        payload = {'y_true': y_true, 'y_scores': y_scores}
        if 'class_values' in loaded:
            payload['class_values'] = np.asarray(
                loaded['class_values'], dtype=float,
            ).flatten()
        if 'bins' in loaded:
            payload['bins'] = np.asarray(loaded['bins'], dtype=float).flatten()
        return payload
    except Exception:
        return None


def extract_separation_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not results_root:
        return None
    npz_path = classification_plot_data_npz_path(
        data, results_root, 'separation_plot', subset,
    )
    if npz_path:
        payload = load_separation_payload_from_npz(
            npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
        )
        names = class_names_from_row(data, results_root=results_root)
        if payload is not None and len(names) == 2:
            payload['class_display'] = (str(names[0]), str(names[1]))
        return payload
    return None


def extract_cumulative_gains_lift_payload(
    data: Dict[str, Any],
    subset: str,
    *,
    results_root: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not results_root:
        return None
    npz_path = classification_plot_data_npz_path(
        data, results_root, 'cumulative_gains_lift', subset,
    )
    if npz_path:
        return load_cumulative_gains_lift_payload_from_npz(
            npz_path, subset=subset if npz_path.endswith(PLOT_CACHE_SUFFIX) else None,
        )
    return None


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


def classification_live_available(
    data: Dict[str, Any],
    category: str,
    subset_choice: str,
    *,
    results_root: Optional[str] = None,
) -> bool:
    """True when CSV and/or saved .npz arrays support interactive redraw."""
    category = (category or '').strip().lower()
    subsets = _subsets_for_choice(subset_choice)
    binary = is_binary_classification(data)

    if category == 'roc_curve':
        if binary:
            return all(
                extract_roc_payload(data, sub, results_root=results_root) is not None
                for sub in subsets
            )
        return all(
            extract_roc_ovr_payload(data, sub, results_root=results_root) is not None
            for sub in subsets
        )
    if category == 'precision_recall':
        if binary:
            return all(
                extract_pr_payload(data, sub, results_root=results_root) is not None
                for sub in subsets
            )
        return all(
            (
                extract_pr_ovr_payload(data, sub, results_root=results_root) is not None
                or extract_per_class_metrics_payload(data, sub, results_root=results_root) is not None
            )
            for sub in subsets
        )
    if category == 'confusion_matrix':
        return all(
            extract_cm_payload(data, sub, results_root=results_root) is not None
            for sub in subsets
        )
    if category == 'separation_plot':
        if binary:
            return all(
                extract_separation_payload(data, sub, results_root=results_root) is not None
                for sub in subsets
            )
        return all(
            extract_separation_ovr_payload(data, sub, results_root=results_root) is not None
            for sub in subsets
        )
    if category == 'cumulative_gains_lift':
        return all(
            extract_cumulative_gains_lift_payload(data, sub, results_root=results_root) is not None
            for sub in subsets
        )
    if category == 'decision_curve':
        if not binary:
            return False
        return all(
            extract_decision_curve_payload(data, sub, results_root=results_root) is not None
            for sub in subsets
        )
    return False


def classifier_output_dir(
    results_root: str,
    data: Dict[str, Any],
    subset: str = 'train',
) -> str:
    classifier = str(data.get('Classifier', '') or '').strip()
    if subset == 'external':
        return os.path.join(results_root, 'external_folder', classifier)
    return os.path.join(results_root, classifier)


def _resolve_classification_png(
    folder: str,
    names: List[str],
) -> Optional[str]:
    """This pipeline's saved PNG (exact names only), or None."""
    return _first_existing(folder, names)


def classification_plot_path(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset: str,
) -> Optional[str]:
    """Return absolute path to one saved classification PNG, or None if missing."""
    category = (category or '').strip().lower()
    subset = (subset or 'train').strip().lower()
    if category not in CLASSIFICATION_PLOT_CATEGORIES:
        return None
    if subset not in ('train', 'test', 'external'):
        return None
    # Multi-class PR: live from OvR curve cache (or legacy per-class bars); no required PNG.
    if category == 'precision_recall' and not is_binary_classification(data):
        return None
    if category == 'separation_plot' and not is_binary_classification(data):
        return None
    if category == 'cumulative_gains_lift' and not is_binary_classification(data):
        return None
    if category == 'decision_curve':
        return None
    folder = classifier_output_dir(results_root, data, subset)
    from shared.results.abbreviations import pipeline_filename_stem_candidates

    names = [f'{s}_{category}_{subset}.png' for s in pipeline_filename_stem_candidates(data, 'classification')]
    return _resolve_classification_png(folder, names)


def plot_paths_for_selection(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset_choice: str,
) -> List[Tuple[str, Optional[str]]]:
    """
    Return ordered (label, path) pairs for display.
    subset_choice: train | test | external | train_test | test_external |
    train_external | train_test_external | both (legacy)
    """
    key = _normalize_subset_choice(subset_choice)
    combined = {
        'train_test': (('Train', 'train'), ('Test', 'test')),
        'test_external': (('Test', 'test'), ('External', 'external')),
        'train_external': (('Train', 'train'), ('External', 'external')),
        'train_test_external': (
            ('Train', 'train'), ('Test', 'test'), ('External', 'external'),
        ),
    }
    if key in combined:
        return [
            (label, classification_plot_path(data, results_root, category, split))
            for label, split in combined[key]
        ]
    labels = {'train': 'Train', 'test': 'Test', 'external': 'External'}
    label = labels.get(key, key.title())
    return [(label, classification_plot_path(data, results_root, category, key))]


def draw_saved_classification_plots(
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
            'Run a classification ML search with Output Directory set, then load '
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


def classification_plot_available(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset_choice: str,
) -> bool:
    """True when at least one PNG exists for the selection."""
    return any(
        path and os.path.isfile(path)
        for _, path in plot_paths_for_selection(data, results_root, category, subset_choice)
    )
