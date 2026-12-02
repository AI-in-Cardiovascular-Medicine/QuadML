# -*- coding: utf-8 -*-
"""
Column naming, normalization, and Results GUI helpers for regression
``Final_Results.csv``.

Defines the canonical schema: regressor/config columns, best parameters, run
time, and per-split metrics named ``<metric> <Split>`` (e.g. ``MAE Train``,
``R² Test``, ``MAPE External``). Maps legacy headers (ASCII ``R2``,
``MAE | Train``, pandas merge suffixes) onto canonical names, coalesces
duplicates, orders columns via ``FINAL_RESULTS_COLUMN_PRIORITY``, and builds the
Results summary card, configuration fields and View Details text. It does not
train models.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared.results.results_format import (
    format_metric_for_display,
    point_estimate_for_display,
    drop_run_time_breakdown_columns,
    coalesce_run_time_column,
    normalize_run_time_fields,
    RUN_TIME_COLUMN,
)
from shared.results.abbreviations import (
    abbreviate_results_metric_label,
    format_configuration_param_display,
)
from shared.results.bootstrap_ci import (
    BOOTSTRAP_CI_RESULTS_NOTE,
    compact_bootstrap_ci_column,
    metric_display_with_ci,
    row_has_bootstrap_ci,
)


def _metric_split_with_ci(metric: str, split: str) -> Tuple[str, str]:
    return (f'{metric} {split}', compact_bootstrap_ci_column(metric, split))


FINAL_RESULTS_COLUMN_PRIORITY: Tuple[str, ...] = (
    'Regressor',
    'Feature Selection',
    'Dimensionality Reduction',
    'Feature Pipeline',
    'Imputation Algorithm',
    'Scaling Method',
    'Best parameters',
    RUN_TIME_COLUMN,
    *_metric_split_with_ci('MAE', 'Train'),
    *_metric_split_with_ci('MedAE', 'Train'),
    *_metric_split_with_ci('Max Error', 'Train'),
    *_metric_split_with_ci('MAE', 'Test'),
    *_metric_split_with_ci('MedAE', 'Test'),
    *_metric_split_with_ci('Max Error', 'Test'),
    *_metric_split_with_ci('MSE', 'Train'),
    *_metric_split_with_ci('MSE', 'Test'),
    *_metric_split_with_ci('RMSE', 'Train'),
    *_metric_split_with_ci('RMSE', 'Test'),
    *_metric_split_with_ci('MSLE', 'Train'),
    *_metric_split_with_ci('MSLE', 'Test'),
    *_metric_split_with_ci('RMSLE', 'Train'),
    *_metric_split_with_ci('RMSLE', 'Test'),
    *_metric_split_with_ci('R²', 'Train'),
    *_metric_split_with_ci('R²', 'Test'),
    *_metric_split_with_ci('Adjusted R²', 'Train'),
    *_metric_split_with_ci('Adjusted R²', 'Test'),
    *_metric_split_with_ci('Explained Variance', 'Train'),
    *_metric_split_with_ci('Explained Variance', 'Test'),
    *_metric_split_with_ci('Pearson Corr', 'Train'),
    *_metric_split_with_ci('Pearson Corr', 'Test'),
    *_metric_split_with_ci('Spearman Corr', 'Train'),
    *_metric_split_with_ci('Spearman Corr', 'Test'),
    *_metric_split_with_ci('CCC', 'Train'),
    *_metric_split_with_ci('CCC', 'Test'),
    *_metric_split_with_ci('Mean Residual (Bias)', 'Train'),
    *_metric_split_with_ci('Mean Residual (Bias)', 'Test'),
    *_metric_split_with_ci('MAPE', 'Train'),
    *_metric_split_with_ci('MAPE', 'Test'),
    *_metric_split_with_ci('sMAPE', 'Train'),
    *_metric_split_with_ci('sMAPE', 'Test'),
    *_metric_split_with_ci('MAE', 'External'),
    *_metric_split_with_ci('MedAE', 'External'),
    *_metric_split_with_ci('Max Error', 'External'),
    *_metric_split_with_ci('MSE', 'External'),
    *_metric_split_with_ci('RMSE', 'External'),
    *_metric_split_with_ci('MSLE', 'External'),
    *_metric_split_with_ci('RMSLE', 'External'),
    *_metric_split_with_ci('R²', 'External'),
    *_metric_split_with_ci('Adjusted R²', 'External'),
    *_metric_split_with_ci('Explained Variance', 'External'),
    *_metric_split_with_ci('Pearson Corr', 'External'),
    *_metric_split_with_ci('Spearman Corr', 'External'),
    *_metric_split_with_ci('CCC', 'External'),
    *_metric_split_with_ci('Mean Residual (Bias)', 'External'),
    *_metric_split_with_ci('MAPE', 'External'),
    *_metric_split_with_ci('sMAPE', 'External'),
)

RUN_TIME_RESULT_COLUMNS: Tuple[str, ...] = (
    RUN_TIME_COLUMN,
    'Total Run Time',
    'Run Time(s)',
    'Run Time(s) Train',
    'Run Time Test(s)',
    'Run Time External(s)',
)

REGRESSION_METRIC_BASES: Tuple[str, ...] = (
    'MAE',
    'MedAE',
    'Max Error',
    'MSE',
    'RMSE',
    'MSLE',
    'RMSLE',
    'R²',
    'Adjusted R²',
    'Explained Variance',
    'Pearson Corr',
    'Spearman Corr',
    'CCC',
    'Mean Residual (Bias)',
    'MAPE',
    'sMAPE',
)

MERGE_SUFFIXES: Tuple[str, ...] = ('_train', '_test', '_external', '_x', '_y')

LEGACY_COLUMN_RENAMES: Dict[str, str] = {
    'R2 Train': 'R² Train',
    'R2 Test': 'R² Test',
    'R2 External': 'R² External',
    'R-squared Train': 'R² Train',
    'R-squared Test': 'R² Test',
    'R-squared External': 'R² External',
    'R squared Train': 'R² Train',
    'R squared Test': 'R² Test',
    'R squared External': 'R² External',
    'RSquared Train': 'R² Train',
    'RSquared Test': 'R² Test',
    'RSquared External': 'R² External',
}

BEST_PARAMETERS_ALIASES: Tuple[str, ...] = (
    'Best parameters',
    'Best parameters Train',
    'Best parameters Test',
    'Best parameters External',
    'Best parameters_train',
    'Best parameters_test',
    'Best parameters_external',
    'Best parameters_x',
    'Best parameters_y',
)

CONFIG_COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    'Regressor': ('Regressor', 'Regressor_train', 'Regressor_test', 'Regressor_external'),
    'Feature Selection': (
        'Feature Selection',
        'Feature Selection_train',
        'Feature Selection_test',
        'Feature Selection_external',
    ),
    'Dimensionality Reduction': (
        'Dimensionality Reduction',
        'Dimensionality Reduction_train',
        'Dimensionality Reduction_test',
        'Dimensionality Reduction_external',
    ),
    'Feature Pipeline': (
        'Feature Pipeline',
        'Feature Pipeline_train',
        'Feature Pipeline_test',
        'Feature Pipeline_external',
    ),
    'Imputation Algorithm': (
        'Imputation Algorithm',
        'Imputation',
        'Imputation_train',
        'Imputation_test',
    ),
    'Scaling Method': (
        'Scaling Method',
        'Scaling',
        'Scaling_train',
        'Scaling_test',
    ),
}


def format_best_parameters(params: Optional[Dict[str, Any]]) -> str:
    """Human-readable best-params string for ``Final_Results.csv``."""
    if not params:
        return ''
    parts: List[str] = []
    for key in sorted(params.keys()):
        raw = str(key)
        short = raw.split('__', 1)[-1] if '__' in raw else raw
        val = params[key]
        if isinstance(val, float):
            text = f'{val:.6g}'
        else:
            text = str(val)
        parts.append(f'{short}={text}')
    return '; '.join(parts)


def _canonical_metric_name(metric_base: str, split: str) -> str:
    return f'{metric_base} {split}'


def _pipe_variant(name: str) -> str:
    if ' | ' in name:
        return name.replace(' | ', ' ')
    parts = name.rsplit(' ', 1)
    if len(parts) == 2 and parts[1] in ('Train', 'Test', 'External'):
        return f'{parts[0]} | {parts[1]}'
    return name


def _r2_ascii_variants(name: str) -> List[str]:
    if not name.startswith('R²'):
        return []
    rest = name[2:]
    return [f'R2{rest}', f'R-squared{rest}', f'R squared{rest}']


def _all_aliases_for_canonical(canonical: str) -> List[str]:
    """
    Every known alternate header for a canonical metric column (e.g. ``MAE Train``).

    Adds the pipe form (``MAE | Train``), ASCII/legacy R² spellings and pandas
    merge suffixes (``_train``, ``_test``, ``_external``, ``_x``, ``_y``).
    Returns a de-duplicated list for coalescing and lookups.
    """
    aliases: List[str] = [canonical]
    pipe = _pipe_variant(canonical)
    if pipe != canonical:
        aliases.append(pipe)
    aliases.extend(_r2_ascii_variants(canonical))
    expanded: List[str] = []
    for alias in aliases:
        expanded.append(alias)
        for suffix in MERGE_SUFFIXES:
            expanded.append(f'{alias}{suffix}')
    return list(dict.fromkeys(expanded))


_LEGACY_FS_AS_DR = frozenset({
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
})


def apply_regression_fs_dr_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    """Split legacy PCA/ICA/Kernel PCA stored as Feature Selection into FS + DR."""
    out = dict(row)
    fs = out.get('Feature Selection', 'None')
    dr = out.get('Dimensionality Reduction')
    if _is_missing_value(dr):
        fs_text = str(fs or '').strip()
        if fs_text in _LEGACY_FS_AS_DR:
            out['Dimensionality Reduction'] = fs_text
            out['Feature Selection'] = 'None'
            fs = 'None'
            dr = fs_text
        else:
            out['Dimensionality Reduction'] = 'None'
            dr = 'None'
    if _is_missing_value(out.get('Feature Pipeline')):
        try:
            from regression.regression_config import format_feature_pipeline
        except ImportError:
            try:
                from regression_config import format_feature_pipeline
            except ImportError:
                format_feature_pipeline = None
        if format_feature_pipeline is not None:
            out['Feature Pipeline'] = format_feature_pipeline(fs, {}, dr, {})
    return out


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in ('', 'nan', 'n/a', 'none'):
        return True
    return False


def _first_present_value(data: Dict[str, Any], keys: Sequence[str], default: str = 'N/A') -> Any:
    for key in keys:
        if key not in data:
            continue
        val = data[key]
        if _is_missing_value(val):
            continue
        return val
    return default


def rename_legacy_regression_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map legacy Final_Results headers to canonical regression names."""
    if df.empty:
        return df
    out = df.copy()
    rename = {c: LEGACY_COLUMN_RENAMES[c] for c in out.columns if c in LEGACY_COLUMN_RENAMES}
    if rename:
        out = out.rename(columns=rename)
    for col in list(out.columns):
        if ' | ' in col:
            spaced = col.replace(' | ', ' ')
            if spaced not in out.columns:
                out[spaced] = out[col]
    return out


def coalesce_merge_suffix_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse ``_train`` / ``_test`` / ``_x`` / ``_y`` duplicates after pandas merges."""
    if df.empty:
        return df
    out = df.copy()
    canonical_columns = list(FINAL_RESULTS_COLUMN_PRIORITY)

    for canonical in canonical_columns:
        aliases = [c for c in _all_aliases_for_canonical(canonical) if c in out.columns]
        if not aliases:
            continue
        if canonical not in out.columns:
            out[canonical] = np.nan
        for alt in aliases:
            if alt == canonical:
                continue
            out[canonical] = out[canonical].fillna(out[alt])
        drop_cols = [c for c in aliases if c != canonical and c in out.columns]
        if drop_cols:
            out = out.drop(columns=drop_cols)

    for canonical, aliases in CONFIG_COLUMN_ALIASES.items():
        present = [c for c in aliases if c in out.columns]
        if not present:
            continue
        if canonical not in out.columns:
            out[canonical] = np.nan
        for alt in present:
            if alt == canonical:
                continue
            out[canonical] = out[canonical].fillna(out[alt])
        drop_cols = [c for c in present if c != canonical and c in out.columns]
        if drop_cols:
            out = out.drop(columns=drop_cols)

    best_present = [c for c in BEST_PARAMETERS_ALIASES if c in out.columns]
    if best_present:
        if 'Best parameters' not in out.columns:
            out['Best parameters'] = np.nan
        for alt in best_present:
            if alt == 'Best parameters':
                continue
            out['Best parameters'] = out['Best parameters'].fillna(out[alt])
        drop_cols = [c for c in best_present if c != 'Best parameters']
        if drop_cols:
            out = out.drop(columns=drop_cols)

    return out


def looks_like_regression_results(df: pd.DataFrame) -> bool:
    """
    Heuristic: whether a Results CSV is regression ``Final_Results`` output.

    True if the frame has a ``Regressor`` column or a well-known regression metric
    header (e.g. ``MAE Train``, ``R2 Train``, ``RMSE Test``); used to pick the
    regression formatter. Empty or missing frames return False.
    """
    if df is None or df.empty:
        return False
    columns = set(df.columns)
    if 'Regressor' in columns:
        return True
    regression_markers = (
        'MAE Train', 'MAE Test', 'MAE | Train', 'R² Train', 'R2 Train', 'RMSE Test',
    )
    return any(marker in columns for marker in regression_markers)


def normalize_regression_results_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bring a regression Results DataFrame to the canonical column schema.

    Renames legacy headers (e.g. ``R2 Train`` to ``R² Train``), merges duplicate
    columns, coalesces run-time fields, orders by ``FINAL_RESULTS_COLUMN_PRIORITY``
    and rounds metrics. Empty or missing frames are returned unchanged. Use after
    loading ``Final_Results.csv`` or before writing a combined results table.
    """
    if df is None or df.empty:
        return df
    out = rename_legacy_regression_columns(df.copy())
    out = coalesce_merge_suffix_columns(out)
    records = [apply_regression_fs_dr_fields(dict(r)) for r in out.to_dict('records')]
    return format_final_results_dataframe(pd.DataFrame(records))


def normalize_regression_result_row(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize one Results CSV row dict for display, filtering, and lookups.

    Maps legacy, pipe-separated and merge-suffix keys onto canonical names and
    normalizes run-time fields. Returns an empty dict when ``data`` is empty.
    Use before reading metrics or config from a single row in the Results GUI.
    """
    if not data:
        return {}
    row = dict(data)
    for old, new in LEGACY_COLUMN_RENAMES.items():
        if old in row and (_is_missing_value(row.get(new)) or new not in row):
            row[new] = row[old]

    for key, value in list(row.items()):
        if ' | ' in key:
            spaced = key.replace(' | ', ' ')
            if spaced not in row or _is_missing_value(row.get(spaced)):
                row[spaced] = value

    one_row_df = pd.DataFrame([row])
    one_row_df = coalesce_merge_suffix_columns(rename_legacy_regression_columns(one_row_df))
    return apply_regression_fs_dr_fields(
        normalize_run_time_fields(one_row_df.iloc[0].to_dict())
    )


def _column_candidates(metric_base: str, split: str) -> List[str]:
    canonical = _canonical_metric_name(metric_base, split)
    return _all_aliases_for_canonical(canonical)


def regression_metric_value(
    data: Dict[str, Any],
    metric_base: str,
    split: str,
    default: str = 'N/A',
) -> Any:
    """Read one metric using canonical and legacy column names."""
    row = normalize_regression_result_row(data)
    return _first_present_value(row, _column_candidates(metric_base, split), default=default)


def regression_holdout_metrics(data: Dict[str, Any]):
    """(split, R², RMSE) from Test, or from External when Test R² is absent."""
    for split in ('Test', 'External'):
        r2 = _ranking_metric_float(regression_metric_value(data, 'R²', split, default=None))
        if r2 is None:
            continue
        rmse = _ranking_metric_float(regression_metric_value(data, 'RMSE', split, default=None))
        return split, r2, rmse
    return None


def _ranking_metric_float(value: Any):
    if _is_missing_value(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def regression_config_value(data: Dict[str, Any], field: str, default: str = 'N/A') -> Any:
    row = normalize_regression_result_row(data)
    aliases = CONFIG_COLUMN_ALIASES.get(field, (field,))
    return _first_present_value(row, aliases, default=default)


def _metric_cell_with_ci(
    row: Dict[str, Any],
    metric_base: str,
    split: str,
    *,
    include_ci: bool = False,
) -> Any:
    point = regression_metric_value(row, metric_base, split)
    if not include_ci or not _metric_value_is_present(point):
        return point_estimate_for_display(point)
    return metric_display_with_ci(
        point, row, metric_base, split, format_point=format_metric_for_display,
    )


def _format_details_value(value: Any) -> str:
    return format_metric_for_display(value)


def _metric_value_is_present(value: Any) -> bool:
    return _format_details_value(value) != 'N/A'


def _filter_present_metrics(
    pairs: Sequence[Tuple[str, Any]],
) -> List[Tuple[str, Any]]:
    return [(label, value) for label, value in pairs if _metric_value_is_present(value)]


def _split_label(split: str) -> str:
    return split.lower()


def regression_split_metrics_for_row(
    data: Dict[str, Any],
    split: str,
    *,
    include_ci: bool = False,
) -> List[Tuple[str, Any]]:
    """Regression metrics for one split (train or test). Results table is point-only."""
    row = normalize_regression_result_row(data)
    split_lower = _split_label(split)
    cell = lambda base: _metric_cell_with_ci(row, base, split, include_ci=include_ci)
    return [
        (f'MAE ({split_lower})', cell('MAE')),
        (f'MedAE ({split_lower})', cell('MedAE')),
        (f'Max Error ({split_lower})', cell('Max Error')),
        (f'MSE ({split_lower})', cell('MSE')),
        (f'RMSE ({split_lower})', cell('RMSE')),
        (f'MSLE ({split_lower})', cell('MSLE')),
        (f'RMSLE ({split_lower})', cell('RMSLE')),
        (f'R² ({split_lower})', cell('R²')),
        (f'Adjusted R² ({split_lower})', cell('Adjusted R²')),
        (f'Explained Variance ({split_lower})', cell('Explained Variance')),
        (f'Pearson Corr ({split_lower})', cell('Pearson Corr')),
        (f'Spearman Corr ({split_lower})', cell('Spearman Corr')),
        (f'CCC ({split_lower})', cell('CCC')),
        (f'Mean Residual (Bias) ({split_lower})', cell('Mean Residual (Bias)')),
        (f'MAPE ({split_lower})', cell('MAPE')),
        (f'sMAPE ({split_lower})', cell('sMAPE')),
    ]


def regression_external_metrics_for_row(
    data: Dict[str, Any],
    *,
    include_ci: bool = False,
) -> List[Tuple[str, Any]]:
    """External-set metrics when an external evaluation was run."""
    row = normalize_regression_result_row(data)
    cell = lambda base: _metric_cell_with_ci(row, base, 'External', include_ci=include_ci)
    pairs = [
        ('MAE (external)', cell('MAE')),
        ('MedAE (external)', cell('MedAE')),
        ('Max Error (external)', cell('Max Error')),
        ('MSE (external)', cell('MSE')),
        ('RMSE (external)', cell('RMSE')),
        ('MSLE (external)', cell('MSLE')),
        ('RMSLE (external)', cell('RMSLE')),
        ('R² (external)', cell('R²')),
        ('Adjusted R² (external)', cell('Adjusted R²')),
        ('Explained Variance (external)', cell('Explained Variance')),
        ('Pearson Corr (external)', cell('Pearson Corr')),
        ('Spearman Corr (external)', cell('Spearman Corr')),
        ('CCC (external)', cell('CCC')),
        ('Mean Residual (Bias) (external)', cell('Mean Residual (Bias)')),
        ('MAPE (external)', cell('MAPE')),
        ('sMAPE (external)', cell('sMAPE')),
    ]
    return _filter_present_metrics(pairs)


def regression_configuration_params_for_row(
    data: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    """Pipeline configuration fields for Results View Details."""
    row = normalize_regression_result_row(data)
    params: List[Tuple[str, Any]] = [
        ('Regressor', regression_config_value(row, 'Regressor')),
        ('Feature Selection', row.get('Feature Selection', 'N/A')),
        ('Dimensionality Reduction', row.get('Dimensionality Reduction', 'N/A')),
        ('Feature Pipeline', row.get('Feature Pipeline', 'N/A')),
        ('Imputation Algorithm', regression_config_value(row, 'Imputation Algorithm')),
        ('Scaling Method', regression_config_value(row, 'Scaling Method')),
    ]
    for optional in ('Data Splitting', 'Cross Validation'):
        val = row.get(optional)
        if not _is_missing_value(val):
            params.append((optional, val))

    best_params = _first_present_value(row, BEST_PARAMETERS_ALIASES, default='')
    if not _is_missing_value(best_params):
        params.append(('Best parameters', best_params))
    if row_has_bootstrap_ci(row):
        params.append(('Metric notes', BOOTSTRAP_CI_RESULTS_NOTE))
    from shared.results.results_format import run_time_value_from_row, RUN_TIME_COLUMN
    run_time = run_time_value_from_row(row)
    if not _is_missing_value(run_time):
        params.append((RUN_TIME_COLUMN, run_time))
    return params


def regression_metrics_layout_for_row(
    data: Dict[str, Any],
) -> Tuple[List[Tuple[str, Any]], List[Tuple[str, Any]]]:
    """(train_metrics, test_metrics) label/value pairs for Results summary cards."""
    train_metrics = _filter_present_metrics(regression_split_metrics_for_row(data, 'Train'))
    test_metrics = _filter_present_metrics(regression_split_metrics_for_row(data, 'Test'))
    return train_metrics, test_metrics


def regression_metrics_card_rows(
    data: Dict[str, Any],
) -> List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]]:
    """
    Build two-column ``(label, value)`` rows for the Results summary metrics card.

    Each Train metric is paired with its Test metric; leftovers, then External
    metrics, are packed two per row, and the right cell may be ``None``. Same
    pattern as ``survival_metrics_card_rows``.
    """
    train_metrics, test_metrics = regression_metrics_layout_for_row(data)
    rows: List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]] = []
    external = regression_external_metrics_for_row(data)

    # Train-on-all-data runs have no Test columns: pair Train with External.
    if not test_metrics and external:
        n_shared = min(len(train_metrics), len(external))
        for i in range(n_shared):
            rows.append((train_metrics[i], external[i]))
        extras: List[Tuple[str, Any]] = list(train_metrics[n_shared:]) + list(
            external[n_shared:]
        )
        for i in range(0, len(extras), 2):
            left = extras[i]
            right = extras[i + 1] if i + 1 < len(extras) else None
            rows.append((left, right))
        return rows

    n_shared = min(len(train_metrics), len(test_metrics))
    for i in range(n_shared):
        rows.append((train_metrics[i], test_metrics[i]))

    extras: List[Tuple[str, Any]] = list(train_metrics[n_shared:]) + list(test_metrics[n_shared:])
    for i in range(0, len(extras), 2):
        left = extras[i]
        right = extras[i + 1] if i + 1 < len(extras) else None
        rows.append((left, right))

    for i in range(0, len(external), 2):
        left = external[i]
        right = external[i + 1] if i + 1 < len(external) else None
        rows.append((left, right))

    return rows


def format_regression_csv_details_text(data: Dict[str, Any]) -> str:
    """Monospace-friendly summary for the regression Results View Details dialog."""
    lines: List[str] = ['Pipeline Configuration:', '']

    for label, value in regression_configuration_params_for_row(data):
        if label == 'Best parameters':
            display_value = _format_details_value(value)
        else:
            display_value = format_configuration_param_display(label, value, 'regression')
        lines.append(f'{label}: {display_value}')

    lines.extend(['', 'Training Metrics:', '=' * 30])
    for label, value in _filter_present_metrics(
        regression_split_metrics_for_row(data, 'Train', include_ci=True),
    ):
        lines.append(
            f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
        )

    test_rows = _filter_present_metrics(
        regression_split_metrics_for_row(data, 'Test', include_ci=True),
    )
    if test_rows:
        lines.extend(['', 'Test Metrics:', '=' * 30])
        for label, value in test_rows:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    external = regression_external_metrics_for_row(data, include_ci=True)
    if external:
        lines.extend(['', 'External Metrics:', '=' * 30])
        for label, value in external:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    return '\n'.join(lines) + '\n'


def _column_sort_key(col: str) -> Tuple[int, int, str]:
    if col in FINAL_RESULTS_COLUMN_PRIORITY:
        return (0, FINAL_RESULTS_COLUMN_PRIORITY.index(col), col)
    split_rank = 2
    if re.search(r'\bTrain\b', col):
        split_rank = 0
    elif re.search(r'\bTest\b', col):
        split_rank = 1
    elif re.search(r'\bExternal\b', col):
        split_rank = 3
    return (1, split_rank, col)


def order_final_results_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    ordered = sorted(df.columns, key=_column_sort_key)
    return df[ordered]


def format_final_results_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Order columns and drop legacy per-split run-time fields."""
    if df.empty:
        return df
    out = drop_run_time_breakdown_columns(df.copy())
    out = coalesce_run_time_column(out)
    return order_final_results_columns(out)
