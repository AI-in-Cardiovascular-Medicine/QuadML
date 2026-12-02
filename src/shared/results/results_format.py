# -*- coding: utf-8 -*-
"""
Classification results formatting for Final_Results.csv and the Results GUI.

Classification counterpart of ``regression/regression_results_format.py`` and
``survival_analysis/survival_results_format.py``. It does not compute metrics; it
normalizes and presents the values written by ``search_classification.py`` for
the Results cards (train left, test right), View Details, the best-parameters
box and the ``Best parameters`` column of ``Final_Results.csv``.

Metric columns are named ``<Metric name> <Split>`` (e.g. ``ROC-AUC Test``).
Multiclass ``ROC-AUC`` is macro one-vs-rest, with ``ROC-AUC OvO`` and
``ROC-AUC Micro`` alongside. ``Specificity`` and ``NPV`` are binary only and use
the same cut as the other threshold metrics, recorded in ``Decision Threshold``
/ ``Decision Threshold Rule`` / ``Decision Threshold Source`` (locked on Train).
Best parameters come as the formatted ``Best parameters`` column or as raw
``Best parameters Train`` / ``Best parameters Test`` values (a dict or its string
form); older CSVs with only the raw columns are normalized on load.
"""
from __future__ import annotations

import ast
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared.results.abbreviations import (
    abbreviate_results_metric_label,
    format_configuration_param_display,
)
from shared.results.bootstrap_ci import (
    BOOTSTRAP_CI_RESULTS_NOTE,
    compact_bootstrap_ci_column,
    metric_display_with_ci,
    numeric_point_from_display,
    row_has_bootstrap_ci,
)

RUN_TIME_COLUMN = 'Total Run Time (s)'

CLASSIFICATION_REGRESSION_CV_SCORE_COLUMN = 'CV Score'


def cv_score_for_result_row(data: Dict[str, Any], mode: str) -> Optional[float]:
    """
    Cross-validated score (search ``best_score_``) used to pick this
    configuration's hyperparameters, if present and finite.

    Ranking by it instead of Test/External metrics avoids picking a champion on
    the data used to report its performance. Column is
    ``CLASSIFICATION_REGRESSION_CV_SCORE_COLUMN`` (classification/regression) or
    ``CV_HARRELL_C_INDEX_COLUMN`` (survival); ``None`` for clustering (no CV
    selection) or results predating the column.
    """
    if mode == 'survival':
        from survival_config import CV_HARRELL_C_INDEX_COLUMN
        val = data.get(CV_HARRELL_C_INDEX_COLUMN)
    elif mode in ('classification', 'regression'):
        val = data.get(CLASSIFICATION_REGRESSION_CV_SCORE_COLUMN)
    else:
        val = None
    return float(val) if isinstance(val, (int, float)) and np.isfinite(val) else None


CLASSIFICATION_REGRESSION_CV_SD_COLUMN = 'CV Score SD'
SURVIVAL_CV_SD_COLUMN = 'Harrell C-index | CV SD'


def cv_score_sd_from_search(search) -> float:
    """Fold-to-fold SD of the selected candidate's CV score (NaN if unavailable)."""
    try:
        return float(search.cv_results_['std_test_score'][search.best_index_])
    except Exception:
        return float('nan')


def cv_score_sd_for_result_row(data: Dict[str, Any], mode: str) -> Optional[float]:
    """Stored CV score SD for this mode's row, if present and finite."""
    if mode == 'survival':
        val = data.get(SURVIVAL_CV_SD_COLUMN)
    elif mode in ('classification', 'regression'):
        val = data.get(CLASSIFICATION_REGRESSION_CV_SD_COLUMN)
    else:
        val = None
    return float(val) if isinstance(val, (int, float)) and np.isfinite(val) else None


def cv_rank_key(data: Dict[str, Any], mode: str) -> Tuple[float, float]:
    """Descending sort key: full-precision CV score, then lower fold-to-fold SD
    (rows without a score or SD last). Never uses Test/External metrics."""
    score = cv_score_for_result_row(data, mode)
    sd = cv_score_sd_for_result_row(data, mode)
    return (
        score if score is not None else float('-inf'),
        -sd if sd is not None else float('-inf'),
    )


_CV_SCORING_DISPLAY = {
    'roc_auc': 'ROC AUC',
    'roc_auc_ovr': 'ROC AUC (macro OvR)',
}


def cv_metric_display_name(mode: str, scoring_name: Optional[str] = None) -> str:
    """Human-readable name of the metric behind a mode's CV score column."""
    if mode == 'regression':
        return 'negative mean squared error'
    if mode == 'survival':
        return 'Harrell C-index'
    # Classification always tunes on ROC-AUC; a row without 'Search scoring'
    # (e.g. rebuilt from combo records) still used it.
    scoring = scoring_name or 'roc_auc'
    return _CV_SCORING_DISPLAY.get(scoring, scoring.replace('_', ' '))


def cv_rank_scan(pipeline_results: Any, mode: str) -> Tuple[bool, Optional[str]]:
    """
    Whether any result row carries a CV score for this mode, and (classification
    only) the scoring metric name used ('Search scoring' column), read from the
    first row that has a CV score. Used to decide ranking-tab labels/notes.
    """
    for result in pipeline_results or []:
        if result.get('type') != 'csv':
            continue
        data = result.get('data') or {}
        if cv_score_for_result_row(data, mode) is not None:
            return True, data.get('Search scoring')
    return False, None

RUN_TIME_LEGACY_ALIASES: Tuple[str, ...] = (
    'Total Run Time',
    'Run Time(s)',
)

RUN_TIME_BREAKDOWN_COLUMNS: Tuple[str, ...] = (
    'Run Time(s) Train',
    'Run Time(s) Test',
    'Run Time Test(s)',
    'Run Time External(s)',
)


def combination_timer_start() -> float:
    """Monotonic wall-clock start for one pipeline combination."""
    return time.perf_counter()


def combination_run_seconds(start: float) -> float:
    """Elapsed seconds since ``combination_timer_start()``."""
    return round(time.perf_counter() - start, 3)


def drop_run_time_breakdown_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove legacy per-split run-time columns; keep total run time."""
    cols = [c for c in RUN_TIME_BREAKDOWN_COLUMNS if c in df.columns]
    if cols:
        df = df.drop(columns=cols)
    return df


def coalesce_run_time_column(df: pd.DataFrame) -> pd.DataFrame:
    """Rename legacy run-time headers to ``Total Run Time (s)`` when loading old CSVs."""
    if df.empty:
        return df
    out = df.copy()
    if RUN_TIME_COLUMN not in out.columns:
        for legacy in RUN_TIME_LEGACY_ALIASES:
            if legacy in out.columns:
                out = out.rename(columns={legacy: RUN_TIME_COLUMN})
                break
    for legacy in RUN_TIME_LEGACY_ALIASES:
        if legacy in out.columns and RUN_TIME_COLUMN in out.columns:
            out = out.drop(columns=[legacy])
    return out


def run_time_value_from_row(data: Dict[str, Any]) -> Any:
    """Read total run time from a normalized results row."""
    for key in (RUN_TIME_COLUMN,) + RUN_TIME_LEGACY_ALIASES:
        val = data.get(key)
        if val is not None and str(val).strip().lower() not in ('', 'nan', 'n/a', 'none'):
            return val
    return 'N/A'


BEST_PARAMETERS_ALIASES: Tuple[str, ...] = (
    # Formatted column created on save or by normalize_classification_result_row.
    'Best parameters',
    # Written by search_classification during evaluation (may be dict or string in CSV).
    'Best parameters Train',
    'Best parameters Test',
    'Best parameters External',
    # Possible artifacts after pandas merge of train/test DataFrames.
    'Best parameters_train',
    'Best parameters_test',
    'Best parameters_external',
    'Best parameters_x',
    'Best parameters_y',
)

# Suggested column order when exporting or reordering Final_Results.csv (optional).
def _metric_columns_with_ci(metric: str) -> Tuple[str, ...]:
    return (
        f'{metric} Train',
        compact_bootstrap_ci_column(metric, 'Train'),
        f'{metric} Test',
        compact_bootstrap_ci_column(metric, 'Test'),
    )


FINAL_RESULTS_COLUMN_PRIORITY: Tuple[str, ...] = (
    'Classifier',
    'Feature Selection',
    'Dimensionality Reduction',
    'Feature Pipeline',
    'Imputation Algorithm',
    'Scaling Method',
    'Best parameters',
    RUN_TIME_COLUMN,
    *_metric_columns_with_ci('Accuracy'),
    *_metric_columns_with_ci('Balanced Accuracy'),
    *_metric_columns_with_ci('ROC-AUC'),
    *_metric_columns_with_ci('ROC-AUC OvO'),
    *_metric_columns_with_ci('ROC-AUC Micro'),
    *_metric_columns_with_ci('Log Loss'),
    *_metric_columns_with_ci('Brier Score'),
    *_metric_columns_with_ci('ECE'),
    *_metric_columns_with_ci('MCC'),
    *_metric_columns_with_ci("Cohen's Kappa"),
    *_metric_columns_with_ci('Precision'),
    *_metric_columns_with_ci('Recall'),
    *_metric_columns_with_ci('F1-score'),
    *_metric_columns_with_ci('Specificity'),
    *_metric_columns_with_ci('NPV'),
    'Decision Threshold',
    'Decision Threshold Rule',
    'Decision Threshold Source',
)


def format_best_parameters(params: Optional[Dict[str, Any]]) -> str:
    """
    Convert a sklearn ``best_params_`` dict into a compact display string.

    Pipeline step prefixes (e.g. ``classifier__n_neighbors``) are shortened to
    ``n_neighbors``. Example output::

        n_neighbors=39; weights=uniform; metric=euclidean
    """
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


def parse_best_parameters_value(value: Any) -> Optional[Dict[str, Any]]:
    """
    Parse hyperparameters from CSV/JSON cell values.

    SEARCH may store a live dict; after ``to_csv`` the cell is often a string like
    ``"{'classifier__C': 0.01, ...}"``. This helper accepts dict or parseable string.
    """
    if value is None:
        return None
    try:
        if isinstance(value, float) and np.isnan(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ('nan', 'none', 'n/a', ''):
            return None
        for loader in (ast.literal_eval, json.loads):
            try:
                parsed = loader(text)
                if isinstance(parsed, dict):
                    return parsed
            except (ValueError, SyntaxError, json.JSONDecodeError, TypeError):
                continue
    return None


def best_parameters_display_text(value: Any) -> str:
    """
    Single string suitable for GUI labels and CSV ``Best parameters`` column.

    If *value* is already formatted text, returns it unchanged. If it is a dict or
    dict-like string, applies ``format_best_parameters``.
    """
    if value is not None and str(value).strip().lower() in ('best parameters',):
        return ''
    params = parse_best_parameters_value(value)
    if params:
        return format_best_parameters(params)
    if value is None:
        return ''
    try:
        if isinstance(value, float) and np.isnan(value):
            return ''
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text and text.lower() not in ('nan', 'none', 'n/a') else ''


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        if isinstance(value, float) and np.isnan(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, str) and value.strip().lower() in ('', 'nan', 'n/a', 'none'):
        return True
    return False


_LEGACY_FS_AS_DR = frozenset({
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
    'Linear Discriminant Analysis',
})


def apply_classification_fs_dr_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    """Split legacy PCA/ICA/Kernel PCA/LDA stored as Feature Selection into FS + DR."""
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
            from classification.classification_config import format_feature_pipeline
        except ImportError:
            try:
                from classification_config import format_feature_pipeline
            except ImportError:
                format_feature_pipeline = None
        if format_feature_pipeline is not None:
            out['Feature Pipeline'] = format_feature_pipeline(fs, {}, dr, {})
    return out


def normalize_classification_results_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply sequential FS/DR fields and the standard column order to a results table."""
    if df is None or df.empty:
        return df
    records = [apply_classification_fs_dr_fields(dict(r)) for r in df.to_dict('records')]
    out = pd.DataFrame(records)
    ordered = [c for c in FINAL_RESULTS_COLUMN_PRIORITY if c in out.columns]
    rest = [c for c in out.columns if c not in ordered]
    return out[ordered + rest]

# Decimals shown in the GUI; stored values keep full precision.
METRIC_DECIMAL_PLACES = 2


def metric_value_for_storage(value: Any) -> Any:
    """Native Python value for CSV/JSON storage, at full precision (numbers are
    rounded only for display, see format_metric_for_display)."""
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def to_json_serializable(value: Any) -> Any:
    """Recursively convert numpy/pandas values to native Python types for json.dump."""
    if value is None:
        return None
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (int, float)):
        try:
            if np.isnan(value):
                return None
        except (TypeError, ValueError):
            pass
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): to_json_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_serializable(v) for v in value]
    return value


def format_metric_for_display(value: Any, decimals: int = METRIC_DECIMAL_PLACES, missing: str = 'N/A') -> str:
    """Format a metric for GUI tables, cards, and detail dialogs (2 decimal places)."""
    if _is_missing_value(value):
        return missing
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if np.isnan(value):
            return missing
        return f'{round(value, decimals):.{decimals}f}'
    try:
        if isinstance(value, np.integer):
            return str(int(value))
        if isinstance(value, np.floating):
            if np.isnan(value):
                return missing
            fv = float(value)
            return f'{round(fv, decimals):.{decimals}f}'
    except (TypeError, ValueError):
        pass
    return str(value)


def point_estimate_for_display(value: Any) -> Any:
    """If *value* is ``0.70 [0.6100, 0.7800]``, return the leading number."""
    if value is None or isinstance(value, (bool, int, float, np.integer, np.floating)):
        return value
    num = numeric_point_from_display(value)
    if np.isfinite(num):
        return num
    return value


def format_metric_for_results_table(
    value: Any, decimals: int = METRIC_DECIMAL_PLACES, missing: str = 'N/A',
) -> str:
    """Results table cell: point estimate only. Compact CIs stay in CSV / View Details."""
    return format_metric_for_display(
        point_estimate_for_display(value), decimals=decimals, missing=missing,
    )


def _first_present_value(
    data: Dict[str, Any],
    keys: Sequence[str],
    default: str = 'N/A',
) -> Any:
    for key in keys:
        if key not in data:
            continue
        val = data.get(key)
        if not _is_missing_value(val):
            return val
    return default


def _format_details_value(value: Any) -> str:
    return format_metric_for_display(value)


def _metric_value_is_present(value: Any) -> bool:
    return _format_details_value(value) != 'N/A'


def _filter_present_metrics(
    pairs: Sequence[Tuple[str, Any]],
) -> List[Tuple[str, Any]]:
    return [(label, value) for label, value in pairs if _metric_value_is_present(value)]


def normalize_run_time_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    """Use the ``Total Run Time (s)`` key; drop legacy column names."""
    out = dict(row)
    val = run_time_value_from_row(out)
    if not _is_missing_value(val):
        out[RUN_TIME_COLUMN] = val
    for legacy in RUN_TIME_LEGACY_ALIASES:
        out.pop(legacy, None)
    return out


def normalize_classification_result_row(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepare one ``Final_Results.csv`` row for Results GUI consumption.

    Ensures ``Best parameters`` is populated from ``Best parameters Train`` (or other
    aliases) when the unified column is missing, so older result files still show
    the tuned hyperparameters box like Survival Analysis does.
    """
    if not data:
        return {}
    row = dict(data)

    if _is_missing_value(row.get('Best parameters')):
        for alt in BEST_PARAMETERS_ALIASES:
            if alt == 'Best parameters':
                continue
            text = best_parameters_display_text(row.get(alt))
            if text:
                row['Best parameters'] = text
                break
    else:
        row['Best parameters'] = best_parameters_display_text(row.get('Best parameters'))

    return apply_classification_fs_dr_fields(normalize_run_time_fields(row))


def _metric_cell_with_ci(
    row: Dict[str, Any],
    metric_base: str,
    split: str,
    default: str = 'N/A',
    *,
    include_ci: bool = False,
) -> Any:
    """Point estimate; compact bootstrap CI is appended only when *include_ci* is True."""
    point = _first_present_value(row, (f'{metric_base} {split}',), default=default)
    if not include_ci or not _metric_value_is_present(point):
        return point_estimate_for_display(point)
    return metric_display_with_ci(
        point, row, metric_base, split, format_point=format_metric_for_display,
    )


def classification_metric_value(
    data: Dict[str, Any],
    metric_base: str,
    split: str,
    default: str = 'N/A',
) -> Any:
    """Read one metric, e.g. ``classification_metric_value(row, 'MCC', 'Test')``."""
    row = normalize_classification_result_row(data)
    return _first_present_value(row, (f'{metric_base} {split}',), default=default)


def classification_split_metrics_for_row(
    data: Dict[str, Any],
    split: str,
    *,
    include_ci: bool = False,
) -> List[Tuple[str, Any]]:
    """
    Ordered (label, value) pairs for one data split.

    *split* is ``'Train'`` or ``'Test'``. Metrics with no value are still listed
    here; callers typically filter via ``_filter_present_metrics``.
    Results table/cards stay point-only; View Details passes ``include_ci=True``.
    """
    split_lower = split.lower()
    row = normalize_classification_result_row(data)
    cell = lambda base: _metric_cell_with_ci(row, base, split, include_ci=include_ci)
    return [
        (f'Accuracy ({split_lower})', cell('Accuracy')),
        (f'Balanced Accuracy ({split_lower})', cell('Balanced Accuracy')),
        (f'ROC-AUC ({split_lower})', cell('ROC-AUC')),
        (f'ROC-AUC OvO ({split_lower})', cell('ROC-AUC OvO')),
        (f'ROC-AUC Micro ({split_lower})', cell('ROC-AUC Micro')),
        (f'Precision (PPV) ({split_lower})', cell('Precision')),
        (f'Recall (Sensitivity) ({split_lower})', cell('Recall')),
        (f'Specificity ({split_lower})', cell('Specificity')),
        (f'Negative Predictive Value (NPV) ({split_lower})', cell('NPV')),
        (f'F1-score ({split_lower})', cell('F1-score')),
        (f'Log loss ({split_lower})', cell('Log Loss')),
        (f'Brier score ({split_lower})', cell('Brier Score')),
        (f'ECE ({split_lower})', cell('ECE')),
        (f'MCC ({split_lower})', cell('MCC')),
        (f"Cohen's kappa ({split_lower})", cell("Cohen's Kappa")),
    ]


def format_classification_decision_threshold_display(data: Dict[str, Any]) -> str:
    """Resolved Train-locked cut, e.g. ``0.31 (Youden (Train))``, or empty."""
    if not data:
        return ''
    row = normalize_classification_result_row(data)
    p_t = row.get('Decision Threshold')
    if _is_missing_value(p_t):
        return ''
    try:
        p_txt = f'{float(p_t):g}'
    except (TypeError, ValueError):
        p_txt = str(p_t).strip()
        if not p_txt:
            return ''
    rule = row.get('Decision Threshold Rule')
    if _is_missing_value(rule):
        return p_txt
    from classification.classification_threshold import decision_threshold_mode_label
    label = decision_threshold_mode_label(rule)
    source = row.get('Decision Threshold Source')
    if not _is_missing_value(source) and str(source).startswith('fallback'):
        return f'{p_txt} ({label}; {source})'
    return f'{p_txt} ({label})'


def classification_decision_threshold_card_line(data: Dict[str, Any]) -> str:
    """One Results-card line: ``Decision threshold: 0.31 (Youden (Train))``."""
    display = format_classification_decision_threshold_display(data)
    if not display:
        return ''
    return f'Decision threshold: {display}'


def classification_configuration_params_for_row(
    data: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    """Pipeline identity fields plus best parameters for View Details / export."""
    row = normalize_classification_result_row(data)
    params: List[Tuple[str, Any]] = [
        ('Classifier', _first_present_value(row, ('Classifier',))),
        ('Cleaning Method', _first_present_value(row, ('Cleaning Method', 'cleaning_method'))),
        ('Feature Selection', row.get('Feature Selection', 'N/A')),
        ('Dimensionality Reduction', row.get('Dimensionality Reduction', 'N/A')),
        ('Feature Pipeline', row.get('Feature Pipeline', 'N/A')),
        ('Imputation Algorithm', _first_present_value(row, ('Imputation Algorithm', 'Imputation'))),
        ('Scaling Method', _first_present_value(row, ('Scaling Method', 'Scaling'))),
    ]
    for optional in (
        'Data Splitting',
        'Cross Validation',
        'Problem Type',
        'Imbalance mode',
        'Imbalance handling active',
        'Search scoring',
        'Effective CV method',
        'Class balance strategy',
        'Class distribution',
    ):
        val = row.get(optional)
        if not _is_missing_value(val):
            params.append((optional, val))
    threshold_display = format_classification_decision_threshold_display(row)
    if threshold_display:
        params.append(('Decision threshold', threshold_display))
    best_params = row.get('Best parameters')
    if not _is_missing_value(best_params):
        params.append(('Best parameters', best_params))
    if row_has_bootstrap_ci(row):
        params.append(('Metric notes', BOOTSTRAP_CI_RESULTS_NOTE))
    run_time = run_time_value_from_row(row)
    if not _is_missing_value(run_time):
        params.append((RUN_TIME_COLUMN, run_time))
    return params


def classification_metrics_layout_for_row(
    data: Dict[str, Any],
) -> Tuple[List[Tuple[str, Any]], List[Tuple[str, Any]]]:
    """Return (train_metrics, test_metrics), omitting empty values."""
    train_metrics = _filter_present_metrics(classification_split_metrics_for_row(data, 'Train'))
    test_metrics = _filter_present_metrics(classification_split_metrics_for_row(data, 'Test'))
    return train_metrics, test_metrics


def classification_metrics_card_rows(
    data: Dict[str, Any],
) -> List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]]:
    """
    Layout for Results summary cards: pairs of (train, test) metrics per grid row.

    Example row: left ``Accuracy (train)`` / right ``Accuracy (test)``. Extra metrics
    without a train/test partner are placed on subsequent rows (same pattern as
    ``survival_metrics_card_rows``).
    When external metrics are present the card also shows an External row for each metric.
    """
    train_metrics, test_metrics = classification_metrics_layout_for_row(data)
    rows: List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]] = []
    external_metrics = _filter_present_metrics(classification_split_metrics_for_row(data, 'External'))

    # Train-on-all-data runs have no Test columns: pair Train with External.
    if not test_metrics and external_metrics:
        n_shared = min(len(train_metrics), len(external_metrics))
        for i in range(n_shared):
            rows.append((train_metrics[i], external_metrics[i]))
        extras: List[Tuple[str, Any]] = list(train_metrics[n_shared:]) + list(
            external_metrics[n_shared:]
        )
        for i in range(0, len(extras), 2):
            left = extras[i]
            right = extras[i + 1] if i + 1 < len(extras) else None
            rows.append((left, right))
        return rows

    n_shared = min(len(train_metrics), len(test_metrics))
    for i in range(n_shared):
        rows.append((train_metrics[i], test_metrics[i]))

    extras = list(train_metrics[n_shared:]) + list(test_metrics[n_shared:])
    for i in range(0, len(extras), 2):
        left = extras[i]
        right = extras[i + 1] if i + 1 < len(extras) else None
        rows.append((left, right))

    for i in range(0, len(external_metrics), 2):
        left = external_metrics[i]
        right = external_metrics[i + 1] if i + 1 < len(external_metrics) else None
        rows.append((left, right))

    return rows


def format_classification_csv_details_text(data: Dict[str, Any]) -> str:
    """
    Full monospace text for the classification **View Details** dialog in Results.

    Sections: pipeline configuration, training metrics, test metrics. Only metrics
    with computed values are included.
    """
    lines: List[str] = ['Pipeline Configuration:', '']

    for label, value in classification_configuration_params_for_row(data):
        if label == 'Best parameters':
            display_value = _format_details_value(value)
        else:
            display_value = format_configuration_param_display(label, value, 'classification')
        lines.append(f'{label}: {display_value}')

    lines.extend(['', 'Training Metrics:', '=' * 30])
    for label, value in _filter_present_metrics(
        classification_split_metrics_for_row(data, 'Train', include_ci=True),
    ):
        lines.append(
            f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
        )

    test_rows = _filter_present_metrics(
        classification_split_metrics_for_row(data, 'Test', include_ci=True),
    )
    if test_rows:
        lines.extend(['', 'Test Metrics:', '=' * 30])
        for label, value in test_rows:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    external_rows = _filter_present_metrics(
        classification_split_metrics_for_row(data, 'External', include_ci=True),
    )
    if external_rows:
        lines.extend(['', 'External Set Metrics:', '=' * 30])
        for label, value in external_rows:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    return '\n'.join(lines) + '\n'


def add_best_parameters_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add or fill ``Best parameters`` on the merged ``Final_Results`` DataFrame.

    Rows that already have ``Best parameters`` are left unchanged; others are filled
    from ``Best parameters Train`` (or related alias columns).
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    if 'Best parameters' not in out.columns:
        out['Best parameters'] = np.nan

    def _row_best_params(row) -> str:
        for col in BEST_PARAMETERS_ALIASES:
            if col not in row.index:
                continue
            text = best_parameters_display_text(row.get(col))
            if text:
                return text
        return ''

    mask = out['Best parameters'].isna() | (out['Best parameters'].astype(str).str.strip() == '')
    if mask.any():
        out.loc[mask, 'Best parameters'] = out.loc[mask].apply(_row_best_params, axis=1)
    return out
