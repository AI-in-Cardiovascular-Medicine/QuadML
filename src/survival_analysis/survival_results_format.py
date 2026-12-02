# -*- coding: utf-8 -*-
"""
Column naming and ordering for Final_Results.csv.

Per-split metrics use ``<name> | Train`` and ``<name> | Test``.
Cohort-comparison tests (log-rank family) use ``Cohort comparison | <test>``,
one value per column (not separate train/test), because each test compares
the train and test cohorts to each other.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from shared.results.results_format import (
    format_metric_for_display,
    point_estimate_for_display,
    drop_run_time_breakdown_columns,
    coalesce_run_time_column,
    normalize_run_time_fields,
    run_time_value_from_row,
    RUN_TIME_COLUMN,
)
from shared.results.bootstrap_ci import metric_display_with_ci
from shared.results.abbreviations import (
    abbreviate_results_metric_label,
    format_configuration_param_display,
)

# Legacy headers (before clarity pass) to new headers
LEGACY_COLUMN_RENAMES: Dict[str, str] = {
    'Median Survival Train': 'Median survival | Train',
    'Median Survival Test': 'Median survival | Test',
    'Cumulative Hazard Train': 'Cumulative hazard | Train',
    'Cumulative Hazard Test': 'Cumulative hazard | Test',
    'C-index Train': 'C-index | Train',
    'C-index Test': 'C-index | Test',
    'Log-Rank statistic (Train vs Test)': 'Cohort comparison | Log-rank statistic',
    'Log-Rank p-value (Train vs Test)': 'Cohort comparison | Log-rank p-value',
    'Wilcoxon statistic (Train vs Test)': 'Cohort comparison | Wilcoxon statistic',
    'Wilcoxon p-value (Train vs Test)': 'Cohort comparison | Wilcoxon p-value',
    'Tarone-Ware statistic (Train vs Test)': 'Cohort comparison | Tarone-Ware statistic',
    'Tarone-Ware p-value (Train vs Test)': 'Cohort comparison | Tarone-Ware p-value',
}

# Preferred column order (prefix / exact); unknown columns appended at end.
FINAL_RESULTS_COLUMN_PRIORITY: Tuple[str, ...] = (
    'Survival Model',
    'Applicable Metrics',
    'Feature Selection',
    'Dimensionality Reduction',
    'Imputation Algorithm',
    'Scaling Method',
    'Best parameters',
    'Eval horizons (days)',
    'Eval horizon notes',
    'CV policy notes',
    'FS notes',
    'Primary C-index source',
    RUN_TIME_COLUMN,
    'N subjects | Train',
    'N subjects | Test',
    'N subjects | External',
    'Observed events | Train',
    'Observed events | Test',
    'Observed events | External',
    'Censoring % | Train',
    'Censoring % | Test',
    'Censoring % | External',
    'Median survival | Train',
    'Median survival | Test',
    'Median survival | External',
    'Cumulative hazard | Train',
    'Cumulative hazard | Test',
    'Cumulative hazard | External',
    'C-index | Train',
    'C-index | Test',
    'C-index | External',
    'Harrell C-index | Train',
    'Harrell C-index | Test',
    'Harrell C-index | External',
    'Harrell C-index 95% CI | Train',
    'Harrell C-index 95% CI | Test',
    'Harrell C-index 95% CI | External',
    'Uno C-index | Train',
    'Uno C-index | Test',
    'Uno C-index | External',
    'Uno C-index 95% CI | Train',
    'Uno C-index 95% CI | Test',
    'Uno C-index 95% CI | External',
    'Integrated Brier Score | Train',
    'Integrated Brier Score | Test',
    'Integrated Brier Score | External',
    'Integrated Brier Score 95% CI | Train',
    'Integrated Brier Score 95% CI | Test',
    'Integrated Brier Score 95% CI | External',
    'Mean Calibration | Train',
    'Mean Calibration | Test',
    'Mean Calibration | External',
    'Mean Calibration 95% CI | Train',
    'Mean Calibration 95% CI | Test',
    'Mean Calibration 95% CI | External',
    'Calibration Slope | Train',
    'Calibration Slope | Test',
    'Calibration Slope | External',
    'Calibration Slope 95% CI | Train',
    'Calibration Slope 95% CI | Test',
    'Calibration Slope 95% CI | External',
    'Integrated Calibration Index | Train',
    'Integrated Calibration Index | Test',
    'Integrated Calibration Index | External',
    'Integrated Calibration Index 95% CI | Train',
    'Integrated Calibration Index 95% CI | Test',
    'Integrated Calibration Index 95% CI | External',
    'Cox partial likelihood ratio statistic',
    'Cox partial likelihood ratio p-value',
    'Cox AIC (partial)',
    'Cox BIC (partial)',
    'Cox Schoenfeld global p-value',
    'Weibull AFT AIC',
    'Weibull AFT BIC',
    'Log-Normal AFT AIC',
    'Log-Normal AFT BIC',
    'Log-Logistic AFT AIC',
    'Log-Logistic AFT BIC',
    'RSF OOB C-index',
    'Cohort comparison | Log-rank statistic',
    'Cohort comparison | Log-rank p-value',
    'Cohort comparison | Wilcoxon statistic',
    'Cohort comparison | Wilcoxon p-value',
    'Cohort comparison | Tarone-Ware statistic',
    'Cohort comparison | Tarone-Ware p-value',
)

RUN_TIME_RESULT_COLUMNS: Tuple[str, ...] = (
    RUN_TIME_COLUMN,
    'Total Run Time',
    'Run Time(s)',
    'Run Time(s) Train',
    'Run Time(s) Test',
    'Run Time Test(s)',
    'Run Time External(s)',
)

# Cox model-fit metrics (training data only; one value per pipeline row in Final_Results.csv)
COX_FIT_RESULT_COLUMNS: Tuple[str, ...] = (
    'Cox partial likelihood ratio statistic',
    'Cox partial likelihood ratio p-value',
    'Cox AIC (partial)',
    'Cox BIC (partial)',
    'Cox Schoenfeld global p-value',
)

AFT_FIT_RESULT_COLUMNS: Tuple[str, ...] = (
    'Weibull AFT AIC',
    'Weibull AFT BIC',
    'Log-Normal AFT AIC',
    'Log-Normal AFT BIC',
    'Log-Logistic AFT AIC',
    'Log-Logistic AFT BIC',
)

RSF_FIT_RESULT_COLUMNS: Tuple[str, ...] = (
    'RSF OOB C-index',
)

MODEL_FIT_COLUMNS_AFTER_MERGE: Tuple[str, ...] = (
    *COX_FIT_RESULT_COLUMNS,
    *AFT_FIT_RESULT_COLUMNS,
    *RSF_FIT_RESULT_COLUMNS,
)

LIFELINES_AFT_MODEL_NAMES: Tuple[str, ...] = (
    'Weibull AFT',
    'Log-Normal AFT',
    'Log-Logistic AFT',
)


def format_eval_horizons_days(eval_times: Optional[Sequence[float]]) -> str:
    """Human-readable evaluation horizons stored on each Final_Results row."""
    if not eval_times:
        return ''
    parts: List[str] = []
    for t in eval_times:
        try:
            val = float(t)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val):
            continue
        parts.append(str(int(val)) if val == int(val) else f'{val:.0f}')
    return '; '.join(parts)


def _metric_cell_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in ('', 'nan', 'n/a', 'none'):
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    return True


def apply_primary_c_index_aliases(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Set ``C-index | {split}`` from Harrell per ``PRIMARY_C_INDEX_METRIC_NAME`` policy.
    """
    try:
        from survival_config import PRIMARY_C_INDEX_METRIC_NAME
    except ImportError:
        from .survival_config import PRIMARY_C_INDEX_METRIC_NAME

    out = dict(row)
    for split in ('Train', 'Test', 'External'):
        harrell_key = f'{PRIMARY_C_INDEX_METRIC_NAME} | {split}'
        c_key = f'C-index | {split}'
        if _metric_cell_present(out.get(harrell_key)):
            out[c_key] = out[harrell_key]
    out['Primary C-index source'] = PRIMARY_C_INDEX_METRIC_NAME
    return out


def build_metric_notes_for_row(
    row: Dict[str, Any],
    eval_times: Optional[Sequence[float]] = None,
) -> str:
    """
    Short explanation of empty or N/A metrics on one results row (UI / diagnostics).

    Distinguishes catalog N/A, clipped horizons, and sparse test splits.
    Not written to ``Final_Results.csv``.
    """
    try:
        from survival_config import (
            SSVM_MODEL_NAME,
            SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
            get_model_catalog_entry,
        )
    except ImportError:
        from .survival_config import (
            SSVM_MODEL_NAME,
            SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
            get_model_catalog_entry,
        )

    model = str(row.get('Survival Model', '') or '').strip()
    if not model:
        return ''

    if model in SURVIVAL_MODELS_DESCRIPTIVE_ONLY:
        return 'Descriptive baseline model; discrimination metrics not applicable.'

    notes: List[str] = []
    entry = get_model_catalog_entry(model)
    catalog_metrics = ' '.join(str(m) for m in (entry.get('measurable_metrics') or ()))

    if model == SSVM_MODEL_NAME:
        notes.append(
            'IBS N/A: SSVM outputs risk scores only (no S(t) curves); '
            'calibration metrics also require survival probabilities'
        )

    harrell_test = row.get('Harrell C-index | Test')
    uno_test = row.get('Uno C-index | Test')
    if (
        _metric_cell_present(harrell_test)
        and _metric_cell_present(uno_test)
        and abs((float(harrell_test) + float(uno_test)) - 1.0) < 0.05
        and not (0.45 <= float(harrell_test) <= 0.55)
    ):
        notes.append('Harrell and Uno near-complements on test — check risk score orientation')

    if 'Integrated Brier Score' in catalog_metrics and not _metric_cell_present(
        row.get('Integrated Brier Score | Test'),
    ):
        if any(str(k).startswith('Brier Score ') for k in row):
            notes.append('IBS N/A: single horizon; Brier score at that horizon reported')
        elif model != SSVM_MODEL_NAME:
            notes.append('IBS N/A: survival curves unavailable or scikit-survival missing')

    if 'Mean Calibration' in catalog_metrics and not _metric_cell_present(
        row.get('Mean Calibration | Test'),
    ):
        if model != SSVM_MODEL_NAME:
            notes.append(
                'Calibration metrics N/A: need S(t) curves and enough evaluable subjects per horizon'
            )

    if 'Time-dependent AUC' in catalog_metrics or 'td-AUC' in catalog_metrics:
        labels = list(_eval_time_labels(row))
        filled_test = [lb for lb in labels if _metric_cell_present(row.get(f'AUC {lb} | Test'))]
        empty_test = [lb for lb in labels if lb not in filled_test]
        if empty_test:
            # Calibration uses the same horizons without sksurv IPCW; if MeanCal is
            # present where AUC is empty, follow-up was not the blocker.
            cal_ok_auc_empty = [
                lb for lb in empty_test
                if _metric_cell_present(row.get(f'Mean Calibration {lb} | Test'))
            ]
            if cal_ok_auc_empty:
                if filled_test:
                    notes.append(
                        f'Test td-AUC at {", ".join(filled_test)} only; '
                        f'empty at {", ".join(empty_test)} '
                        f'(not follow-up: calibration exists at '
                        f'{", ".join(cal_ok_auc_empty)}; check td-AUC / IPCW evaluation)'
                    )
                else:
                    notes.append(
                        f'Test td-AUC empty at {", ".join(empty_test)} '
                        f'(not follow-up: calibration exists at '
                        f'{", ".join(cal_ok_auc_empty)}; check td-AUC / IPCW evaluation)'
                    )
            elif filled_test:
                notes.append(
                    f'Test td-AUC at {", ".join(filled_test)} only; '
                    f'empty at {", ".join(empty_test)} '
                    f'(horizon clipped by follow-up, IPCW/censoring limits, or evaluation failed)'
                )
            else:
                n_test = row.get('N subjects | Test')
                suffix = f' (n_test={int(n_test)})' if _metric_cell_present(n_test) else ''
                notes.append(
                    f'Test td-AUC empty{suffix}: '
                    f'follow-up shorter than horizons, IPCW subset, or evaluation failed'
                )

    if 'Uno C-index' in catalog_metrics and not _metric_cell_present(uno_test):
        if _metric_cell_present(harrell_test):
            notes.append('Uno C-index N/A: scikit-survival unavailable or insufficient test follow-up')

    if any('95% CI' in str(k) for k in row.keys()):
        notes.append('Bootstrap 95% CIs: eval-set resample (predictions not refit)')

    if eval_times and 'Time-dependent AUC' in catalog_metrics:
        horizons = format_eval_horizons_days(eval_times)
        if horizons and not notes:
            pass  # horizons stored in dedicated column

    return '; '.join(notes)


def enrich_survival_results_dataframe(
    df: pd.DataFrame,
    eval_times: Optional[Sequence[float]] = None,
    eval_horizon_notes: Optional[Sequence[str]] = None,
    cv_policy_notes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Add metadata columns and primary C-index aliases for every results row."""
    if df is None or df.empty:
        return df
    out = df.copy()
    horizon_text = format_eval_horizons_days(eval_times)
    notes_text = ''
    if eval_horizon_notes:
        cleaned = [str(n).strip() for n in eval_horizon_notes if str(n).strip()]
        notes_text = '; '.join(cleaned)
    cv_notes_text = ''
    if cv_policy_notes:
        cleaned_cv = [str(n).strip() for n in cv_policy_notes if str(n).strip()]
        # De-duplicate while preserving order
        seen = set()
        uniq = []
        for n in cleaned_cv:
            if n not in seen:
                seen.add(n)
                uniq.append(n)
        cv_notes_text = '; '.join(uniq)
    enriched_rows: List[Dict[str, Any]] = []
    for _, series in out.iterrows():
        row = apply_primary_c_index_aliases(series.to_dict())
        if horizon_text:
            row['Eval horizons (days)'] = horizon_text
        if notes_text:
            row['Eval horizon notes'] = notes_text
        if cv_notes_text:
            row['CV policy notes'] = cv_notes_text
        enriched_rows.append(row)
    return pd.DataFrame(enriched_rows)


def format_best_parameters(params: Optional[Dict[str, Any]]) -> str:
    """
    Human-readable best-params string for ``Final_Results.csv``.

    Strips sklearn pipeline prefixes (e.g. ``survival_model__learning_rate`` becomes ``learning_rate``).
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


def _metric_value(data: Dict[str, Any], key: str, default: str = 'N/A') -> Any:
    val = data.get(key, default)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return val


def _harrell_c_index_value(data: Dict[str, Any], split: str, default: str = 'N/A') -> Any:
    return _metric_value(
        data,
        f'Harrell C-index | {split}',
        _metric_value(data, f'C-index | {split}', _metric_value(data, f'C-index {split}', default)),
    )


def _metric_cell_with_ci(
    data: Dict[str, Any],
    metric_name: str,
    split: str,
    point: Any = None,
    *,
    include_ci: bool = False,
) -> Any:
    """Point estimate; compact bootstrap CI is appended only when *include_ci* is True."""
    if point is None:
        point = _metric_value(data, f'{metric_name} | {split}')
    if not include_ci or not _metric_cell_present(point):
        return point_estimate_for_display(point)
    return metric_display_with_ci(
        point, data, metric_name, split, format_point=format_metric_for_display,
    )


def _td_auc_value(data: Dict[str, Any], label: str, split: str) -> Any:
    for col in (f'AUC {label} | {split}', f'AUC {label} {split}'):
        val = data.get(col)
        if val is not None and val != '' and not (isinstance(val, float) and np.isnan(val)):
            return val
    return None


_HORIZON_LABEL_RE = re.compile(r'^(\d+(?:\.\d+)?)(d|y)$', re.IGNORECASE)

_CALIBRATION_HORIZON_METRICS = (
    'Mean Calibration',
    'Calibration Slope',
    'Integrated Calibration Index',
)

_HORIZON_METRIC_PREFIXES = (
    'AUC ',
    'Mean Calibration ',
    'Calibration Slope ',
    'Integrated Calibration Index ',
)


def _horizon_label_to_days(label: str) -> float:
    """Sort key: calendar days for ``30d`` / ``1y`` style horizon labels."""
    token = str(label or '').strip()
    match = _HORIZON_LABEL_RE.match(token)
    if not match:
        return float('inf')
    amount = float(match.group(1))
    unit = match.group(2).lower()
    return amount * 365.0 if unit == 'y' else amount


def _sort_horizon_labels(labels: Sequence[str]) -> Tuple[str, ...]:
    unique = []
    seen = set()
    for label in labels:
        token = str(label or '').strip()
        if not token or token in seen:
            continue
        seen.add(token)
        unique.append(token)
    return tuple(sorted(unique, key=lambda lb: (_horizon_label_to_days(lb), lb.lower())))


def _horizon_labels_from_eval_days_column(raw: Any) -> List[str]:
    if not _metric_cell_present(raw):
        return []
    tokens = [part.strip() for part in str(raw).split(';') if part.strip()]
    if not tokens:
        return []
    try:
        days = [float(token) for token in tokens]
    except ValueError:
        return []
    try:
        from survival_metrics import _labels_for_times
        return list(_labels_for_times(days))
    except Exception:
        labels: List[str] = []
        for day in days:
            if float(day) == int(day):
                labels.append(f'{int(day)}d')
            else:
                labels.append(f'{float(day):.0f}d')
        return labels


def _discover_horizon_labels_from_row(data: Dict[str, Any]) -> List[str]:
    """Horizon labels present in one ``Final_Results.csv`` row (sorted by time)."""
    discovered: List[str] = []
    seen = set()

    def _add_label(label: str) -> None:
        token = str(label or '').strip()
        if not token or token in seen:
            return
        if not _HORIZON_LABEL_RE.match(token):
            return
        seen.add(token)
        discovered.append(token)

    for key in data.keys():
        key_s = str(key)
        for prefix in _HORIZON_METRIC_PREFIXES:
            if not key_s.startswith(prefix):
                continue
            rest = key_s[len(prefix):]
            if rest.startswith('|'):
                continue
            label = rest.split(' | ')[0].strip() if ' | ' in rest else rest.strip()
            _add_label(label)
            break

    if not discovered:
        for label in _horizon_labels_from_eval_days_column(data.get('Eval horizons (days)')):
            _add_label(label)

    if discovered:
        return list(_sort_horizon_labels(discovered))

    try:
        from survival_config import DEFAULT_EVAL_TIME_LABELS
        return list(DEFAULT_EVAL_TIME_LABELS)
    except ImportError:
        return ['1y', '2y', '3y', '4y', '5y']


def _eval_time_labels(data: Optional[Dict[str, Any]] = None) -> Tuple[str, ...]:
    """Horizon labels from a results row when possible; else clinical defaults."""
    if data:
        return tuple(_discover_horizon_labels_from_row(data))
    try:
        from survival_config import DEFAULT_EVAL_TIME_LABELS
        return tuple(DEFAULT_EVAL_TIME_LABELS)
    except ImportError:
        return ('1y', '2y', '3y', '4y', '5y')


def _calibration_horizon_value(
    data: Dict[str, Any], metric_name: str, label: str, split: str,
) -> Any:
    for col in (f'{metric_name} {label} | {split}', f'{metric_name} {label} {split}'):
        val = data.get(col)
        if val is not None and val != '' and not (isinstance(val, float) and np.isnan(val)):
            return val
    return None


def _has_per_horizon_calibration(data: Dict[str, Any], split: str) -> bool:
    for lbl in _eval_time_labels(data):
        for metric_name in _CALIBRATION_HORIZON_METRICS:
            if _calibration_horizon_value(data, metric_name, lbl, split) is not None:
                return True
    return False


def survival_td_auc_metrics_for_row(
    data: Dict[str, Any],
    split: str = 'Test',
    *,
    include_ci: bool = False,
) -> List[Tuple[str, Any]]:
    """Time-dependent AUC horizons present in a ``Final_Results.csv`` row."""
    pairs: List[Tuple[str, Any]] = []
    for lbl in _eval_time_labels(data):
        val = _td_auc_value(data, lbl, split)
        if val is not None:
            pairs.append((
                f'td-AUC {lbl} ({split.lower()})',
                _metric_cell_with_ci(
                    data, f'AUC {lbl}', split, point=val, include_ci=include_ci,
                ),
            ))
    return pairs


def survival_calibration_horizon_metrics_for_row(
    data: Dict[str, Any],
    split: str = 'Test',
    *,
    include_ci: bool = False,
) -> List[Tuple[str, Any]]:
    """Per-horizon calibration metrics (Mean Cal / Slope / ICI) for one split."""
    split_lower = split.lower()
    pairs: List[Tuple[str, Any]] = []
    for metric_name in _CALIBRATION_HORIZON_METRICS:
        for lbl in _eval_time_labels(data):
            val = _calibration_horizon_value(data, metric_name, lbl, split)
            if val is None:
                continue
            pairs.append((
                f'{metric_name} {lbl} ({split_lower})',
                _metric_cell_with_ci(
                    data, f'{metric_name} {lbl}', split, point=val, include_ci=include_ci,
                ),
            ))
    return pairs


def survival_discrimination_metrics_for_row(
    data: Dict[str, Any],
    split: str,
    *,
    include_ci: bool = False,
) -> List[Tuple[str, Any]]:
    """Harrell, Uno, IBS (or single-horizon Brier) and horizon-averaged calibration for one split."""
    split_lower = split.lower()
    cell = lambda name, point=None: _metric_cell_with_ci(
        data, name, split, point=point, include_ci=include_ci,
    )
    pairs = [
        (
            f'Harrell C-index ({split_lower})',
            cell('Harrell C-index', _harrell_c_index_value(data, split)),
        ),
        (f'Uno C-index ({split_lower})', cell('Uno C-index')),
        (f'Integrated Brier Score ({split_lower})', cell('Integrated Brier Score')),
    ]
    # Single-horizon runs report a Brier score instead of IBS.
    for lbl in _eval_time_labels(data):
        pairs.append((f'Brier Score {lbl} ({split_lower})', cell(f'Brier Score {lbl}')))
    # Averages over horizons, shown next to the per-horizon values.
    avg = ' avg' if _has_per_horizon_calibration(data, split) else ''
    pairs.extend([
        (f'Mean Calibration{avg} ({split_lower})', cell('Mean Calibration')),
        (f'Calibration Slope{avg} ({split_lower})', cell('Calibration Slope')),
        (
            f'Integrated Calibration Index{avg} ({split_lower})',
            cell('Integrated Calibration Index'),
        ),
    ])
    return pairs


def survival_descriptive_metrics_for_row(
    data: Dict[str, Any],
    split: str,
) -> List[Tuple[str, Any]]:
    """Kaplan-Meier / Nelson-Aalen style descriptive metrics for one split."""
    split_lower = split.lower()
    legacy_median = f'Median Survival {split}'
    legacy_cum = f'Cumulative Hazard {split}'
    return [
        (
            f'Median survival ({split_lower})',
            _metric_value(
                data,
                f'Median survival | {split}',
                _metric_value(data, legacy_median),
            ),
        ),
        (
            f'Cumulative hazard ({split_lower})',
            _metric_value(
                data,
                f'Cumulative hazard | {split}',
                _metric_value(data, legacy_cum),
            ),
        ),
    ]


def survival_split_summary_metrics_for_split(
    data: Dict[str, Any],
    split: str,
) -> List[Tuple[str, Any]]:
    """Cohort size, event count, and censoring for one train/test partition."""
    split_lower = split.lower()
    pairs: List[Tuple[str, Any]] = []
    for metric_name, col in (
        (f'N subjects ({split_lower})', f'N subjects | {split}'),
        (f'Observed events ({split_lower})', f'Observed events | {split}'),
        (f'Censoring % ({split_lower})', f'Censoring % | {split}'),
    ):
        val = _metric_value(data, col)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            pairs.append((metric_name, val))
    return pairs


def survival_split_summary_metrics_for_row(
    data: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    """Train/test cohort size, event count, and censoring rate for Results display."""
    pairs: List[Tuple[str, Any]] = []
    pairs.extend(survival_split_summary_metrics_for_split(data, 'Train'))
    pairs.extend(survival_split_summary_metrics_for_split(data, 'Test'))
    return pairs


def survival_cohort_comparison_metrics_for_row(
    data: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    """Log-rank family cohort-comparison columns (single value, not train/test)."""
    pairs: List[Tuple[str, Any]] = []
    for col, val in data.items():
        if not str(col).startswith('Cohort comparison |'):
            continue
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        pairs.append((str(col), val))
    return pairs


def is_descriptive_survival_result_row(data: Dict[str, Any]) -> bool:
    """True for Kaplan-Meier / Nelson-Aalen rows (no feature-based discrimination)."""
    try:
        from survival_config import SURVIVAL_MODELS_DESCRIPTIVE_ONLY
    except ImportError:
        from .survival_config import SURVIVAL_MODELS_DESCRIPTIVE_ONLY
    model = str(data.get('Survival Model', '') or '').strip()
    return model in SURVIVAL_MODELS_DESCRIPTIVE_ONLY


def survival_primary_cindex_pair(
    data: Dict[str, Any],
    split: str = 'Test',
) -> Optional[Tuple[str, Any]]:
    """Primary ranking metric for Results UI (``C-index | {split}`` aliases Harrell)."""
    split_lower = split.lower()
    for key in (f'C-index | {split}', f'Harrell C-index | {split}', f'C-index {split}'):
        val = data.get(key)
        if _metric_cell_present(val):
            return (
                f'Primary C-index ({split_lower})',
                _metric_cell_with_ci(data, 'Harrell C-index', split, point=val),
            )
    return None


def survival_results_context_lines(data: Dict[str, Any]) -> List[str]:
    """Short context lines for the survival Results summary card."""
    lines: List[str] = []
    if is_descriptive_survival_result_row(data):
        lines.append('Model type: descriptive baseline (no covariate ranking).')
        lines.append('Imputation / scaling / feature selection: not used.')
    else:
        lines.append('Model type: feature-based survival model.')
        try:
            from survival_config import CV_HARRELL_C_INDEX_COLUMN
        except ImportError:
            from .survival_config import CV_HARRELL_C_INDEX_COLUMN
        cv_val = data.get(CV_HARRELL_C_INDEX_COLUMN)
        has_cv = isinstance(cv_val, (int, float)) and _metric_cell_present(cv_val)
        if has_cv:
            lines.append(f'Ranking metric (CV Harrell C-index): {_format_details_value(cv_val)}')
        primary = survival_primary_cindex_pair(data, 'Test')
        if primary:
            _label, val = primary
            test_label = 'Test performance' if has_cv else 'Primary ranking metric (test)'
            lines.append(f'{test_label}: {_format_details_value(val)}')

    source = data.get('Primary C-index source')
    if _metric_cell_present(source):
        lines.append(f'C-index source: {source}')

    horizons = data.get('Eval horizons (days)')
    if _metric_cell_present(horizons):
        lines.append(f'Evaluation horizons (days): {horizons}')

    horizon_notes = data.get('Eval horizon notes')
    if _metric_cell_present(horizon_notes):
        lines.append(f'Horizon notes: {horizon_notes}')

    cv_notes = data.get('CV policy notes')
    if _metric_cell_present(cv_notes):
        lines.append(f'CV policy: {cv_notes}')

    fs_notes = data.get('FS notes')
    if _metric_cell_present(fs_notes):
        lines.append(f'Feature selection: {fs_notes}')

    notes = data.get('Metric notes')
    if not _metric_cell_present(notes):
        notes = build_metric_notes_for_row(data)
    if _metric_cell_present(notes):
        lines.append(f'Notes: {notes}')

    return lines


def survival_configuration_params_for_row(
    data: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    """Pipeline configuration fields for Results View Details."""
    params: List[Tuple[str, Any]] = [
        ('Survival Model', _metric_value(data, 'Survival Model')),
        ('Applicable Metrics', _metric_value(data, 'Applicable Metrics')),
        ('Feature Selection', _metric_value(data, 'Feature Selection')),
        ('Dimensionality Reduction', _metric_value(data, 'Dimensionality Reduction', 'None')),
        (
            'Imputation Algorithm',
            _metric_value(data, 'Imputation Algorithm', _metric_value(data, 'Imputation')),
        ),
        (
            'Scaling Method',
            _metric_value(data, 'Scaling Method', _metric_value(data, 'Scaling')),
        ),
    ]
    best_params = data.get('Best parameters')
    if best_params is not None and str(best_params).strip() and str(best_params) != 'N/A':
        params.append(('Best parameters', best_params))
    for meta_key in (
        'Eval horizons (days)',
        'Eval horizon notes',
        'CV policy notes',
        'Primary C-index source',
    ):
        val = data.get(meta_key)
        if _metric_cell_present(val):
            params.append((meta_key, val))
    notes = data.get('Metric notes')
    if not _metric_cell_present(notes):
        notes = build_metric_notes_for_row(data)
    if _metric_cell_present(notes):
        params.append(('Metric notes', notes))
    run_time = run_time_value_from_row(data)
    if _format_details_value(run_time) != 'N/A':
        params.append((RUN_TIME_COLUMN, run_time))
    return params


def _format_details_value(value: Any) -> str:
    if isinstance(value, str) and value.strip().lower() in ('', 'nan', 'n/a', 'none'):
        return 'N/A'
    return format_metric_for_display(value)


def _metric_value_is_present(value: Any) -> bool:
    """True when a metric should be shown in Results summary cards."""
    return _format_details_value(value) != 'N/A'


def _filter_present_metrics(
    pairs: Sequence[Tuple[str, Any]],
) -> List[Tuple[str, Any]]:
    return [(label, value) for label, value in pairs if _metric_value_is_present(value)]


def format_survival_csv_details_text(data: Dict[str, Any]) -> str:
    """Monospace-friendly summary for the survival Results View Details dialog."""
    lines: List[str] = ['Pipeline Configuration:', '']

    for label, value in survival_configuration_params_for_row(data):
        if label == 'Best parameters':
            display_value = _format_details_value(value)
        else:
            display_value = format_configuration_param_display(label, value, 'survival')
        lines.append(f'{label}: {display_value}')

    split_pairs = _filter_present_metrics(survival_split_summary_metrics_for_row(data))
    if split_pairs:
        lines.extend(['', 'Data Split:', '=' * 30])
        for label, value in split_pairs:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    lines.extend(['', 'Training Metrics:', '=' * 30])
    train_detail_pairs: List[Tuple[str, Any]] = []
    train_detail_pairs.extend(
        survival_discrimination_metrics_for_row(data, 'Train', include_ci=True),
    )
    train_detail_pairs.extend(survival_descriptive_metrics_for_row(data, 'Train'))
    train_detail_pairs.extend(
        survival_calibration_horizon_metrics_for_row(data, 'Train', include_ci=True),
    )
    train_detail_pairs.extend(
        survival_td_auc_metrics_for_row(data, 'Train', include_ci=True),
    )
    train_detail_pairs.extend(survival_fit_metrics_for_row(data))
    for label, value in _filter_present_metrics(train_detail_pairs):
        lines.append(
            f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
        )

    test_detail_pairs: List[Tuple[str, Any]] = []
    test_detail_pairs.extend(
        survival_discrimination_metrics_for_row(data, 'Test', include_ci=True),
    )
    test_detail_pairs.extend(survival_descriptive_metrics_for_row(data, 'Test'))
    test_detail_pairs.extend(
        survival_calibration_horizon_metrics_for_row(data, 'Test', include_ci=True),
    )
    test_detail_pairs.extend(
        survival_td_auc_metrics_for_row(data, 'Test', include_ci=True),
    )
    test_rows = _filter_present_metrics(test_detail_pairs)
    if test_rows:
        lines.extend(['', 'Test Metrics:', '=' * 30])
        for label, value in test_rows:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    external = survival_external_metrics_for_row(data, include_ci=True)
    if external:
        lines.extend(['', 'External Metrics:', '=' * 30])
        for label, value in external:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    cohort = survival_cohort_comparison_metrics_for_row(data)
    if cohort:
        lines.extend(['', 'Cohort Comparison (train vs test):', '=' * 30])
        for label, value in cohort:
            lines.append(
                f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
            )

    context = survival_results_context_lines(data)
    if context:
        lines.extend(['', 'Results Context:', '=' * 30])
        lines.extend(context)

    return '\n'.join(lines) + '\n'


def survival_fit_metrics_for_row(data: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Training-only model-fit columns present in a ``Final_Results.csv`` row."""
    model = str(data.get('Survival Model', '') or '').strip()
    extra: List[Tuple[str, Any]] = []
    if model == 'Cox Proportional Hazards':
        cols = COX_FIT_RESULT_COLUMNS
    elif model in LIFELINES_AFT_MODEL_NAMES:
        cols = tuple(c for c in AFT_FIT_RESULT_COLUMNS if c.startswith(model))
    elif model == 'Random Survival Forest (RSF)':
        cols = RSF_FIT_RESULT_COLUMNS
    else:
        cols = ()
    for col in cols:
        val = data.get(col)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            extra.append((col, val))
    return extra


def survival_external_metrics_for_row(
    data: Dict[str, Any],
    *,
    include_ci: bool = False,
) -> List[Tuple[str, Any]]:
    """External validation metrics when an external cohort was evaluated."""
    pairs: List[Tuple[str, Any]] = []
    pairs.extend(survival_split_summary_metrics_for_split(data, 'External'))
    pairs.extend(survival_discrimination_metrics_for_row(data, 'External', include_ci=include_ci))
    pairs.extend(survival_descriptive_metrics_for_row(data, 'External'))
    pairs.extend(
        survival_calibration_horizon_metrics_for_row(
            data, 'External', include_ci=include_ci,
        ),
    )
    pairs.extend(survival_td_auc_metrics_for_row(data, 'External', include_ci=include_ci))
    return _filter_present_metrics(pairs)


def survival_export_metric_sections(
    data: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Split one results row into train / test / external metric dicts for CSV export."""
    row = normalize_survival_result_row(data)
    train_metrics: Dict[str, Any] = {}
    test_metrics: Dict[str, Any] = {}
    external_metrics: Dict[str, Any] = {}
    fit_columns = set(COX_FIT_RESULT_COLUMNS + AFT_FIT_RESULT_COLUMNS + RSF_FIT_RESULT_COLUMNS)
    for key, value in row.items():
        col = str(key)
        if col in fit_columns:
            # Training-data fit metrics; only the fitted model's own columns have values.
            if _metric_cell_present(value):
                train_metrics[col] = value
        elif col.endswith(' | Train'):
            train_metrics[col[:-len(' | Train')]] = value
        elif col.endswith(' | Test'):
            test_metrics[col[:-len(' | Test')]] = value
        elif col.endswith(' | External'):
            external_metrics[col[:-len(' | External')]] = value
        elif col.endswith(' Train'):
            train_metrics[col[:-6]] = value
        elif col.endswith(' Test'):
            test_metrics[col[:-5]] = value
        elif col.endswith(' External'):
            external_metrics[col[:-9]] = value
    return train_metrics, test_metrics, external_metrics


def looks_like_survival_results(df: pd.DataFrame) -> bool:
    """True when a CSV appears to be survival ``Final_Results`` output."""
    if df is None or df.empty:
        return False
    columns = set(df.columns)
    if 'Survival Model' in columns:
        return True
    survival_markers = (
        'Harrell C-index | Train',
        'C-index | Train',
        'C-index Train',
        'Median survival | Train',
        'Cohort comparison | Log-rank statistic',
    )
    return any(marker in columns for marker in survival_markers)


def normalize_survival_results_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Rename legacy headers, coalesce merge artifacts, order columns."""
    if df is None or df.empty:
        return df
    return format_final_results_dataframe(df.copy())


def normalize_survival_result_row(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one CSV row dict for Results display, filtering, and export."""
    if not data:
        return {}
    row = dict(data)
    for old, new in LEGACY_COLUMN_RENAMES.items():
        if old in row and (row.get(new) in (None, '', 'N/A') or new not in row):
            row[new] = row[old]
    one_row_df = normalize_survival_results_dataframe(pd.DataFrame([row]))
    return normalize_run_time_fields(one_row_df.iloc[0].to_dict())


def survival_metrics_layout_for_row(
    data: Dict[str, Any],
) -> Tuple[List[Tuple[str, Any]], List[Tuple[str, Any]]]:
    """(train_metrics, test_metrics) label/value pairs for Results GUI summary cards.

    Only metrics with computed values are returned (e.g. KM shows median survival
  only; NA shows cumulative hazard; Cox/RSF show discrimination metrics when present).
    """
    train_pairs: List[Tuple[str, Any]] = []
    train_pairs.extend(survival_split_summary_metrics_for_split(data, 'Train'))
    if not is_descriptive_survival_result_row(data):
        train_pairs.extend(survival_discrimination_metrics_for_row(data, 'Train'))
    train_pairs.extend(survival_descriptive_metrics_for_row(data, 'Train'))
    train_pairs.extend(survival_calibration_horizon_metrics_for_row(data, 'Train'))
    train_pairs.extend(survival_td_auc_metrics_for_row(data, 'Train'))
    train_pairs.extend(survival_fit_metrics_for_row(data))
    train_metrics = _filter_present_metrics(train_pairs)

    test_pairs: List[Tuple[str, Any]] = []
    test_pairs.extend(survival_split_summary_metrics_for_split(data, 'Test'))
    if not is_descriptive_survival_result_row(data):
        test_pairs.extend(survival_discrimination_metrics_for_row(data, 'Test'))
    test_pairs.extend(survival_descriptive_metrics_for_row(data, 'Test'))
    test_pairs.extend(survival_calibration_horizon_metrics_for_row(data, 'Test'))
    test_pairs.extend(survival_td_auc_metrics_for_row(data, 'Test'))
    test_metrics = _filter_present_metrics(test_pairs)

    return train_metrics, test_metrics


def survival_metrics_card_rows(
    data: Dict[str, Any],
) -> List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]]:
    """
    Rows for the Results summary card: two metric pairs per row (4 grid columns).

    Train/test metrics at the same index share a row (e.g. Harrell train | Harrell test).
    Remaining metrics (model-fit, cohort, etc.) fill left-to-right, two per row.
    """
    train_metrics, test_metrics = survival_metrics_layout_for_row(data)
    rows: List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]] = []
    external = survival_external_metrics_for_row(data)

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
        cohort = _filter_present_metrics(survival_cohort_comparison_metrics_for_row(data))
        for i in range(0, len(cohort), 2):
            left = cohort[i]
            right = cohort[i + 1] if i + 1 < len(cohort) else None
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

    cohort = _filter_present_metrics(survival_cohort_comparison_metrics_for_row(data))
    for i in range(0, len(cohort), 2):
        left = cohort[i]
        right = cohort[i + 1] if i + 1 < len(cohort) else None
        rows.append((left, right))

    for i in range(0, len(external), 2):
        left = external[i]
        right = external[i + 1] if i + 1 < len(external) else None
        rows.append((left, right))

    return rows


def coalesce_cox_fit_columns_after_merge(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse ``*_x`` / ``*_y`` pairs from a train/test merge into single columns.

    Model-fit statistics (Cox / AFT) are training-only; keep one column each.
    """
    if df.empty:
        return df
    out = df.copy()
    for col in MODEL_FIT_COLUMNS_AFTER_MERGE:
        col_x, col_y = f'{col}_x', f'{col}_y'
        if col_x not in out.columns and col_y not in out.columns:
            continue
        if col_x in out.columns and col_y in out.columns:
            out[col] = out[col_x].fillna(out[col_y])
        elif col_x in out.columns:
            out[col] = out[col_x]
        else:
            out[col] = out[col_y]
        out.drop(columns=[c for c in (col_x, col_y) if c in out.columns], inplace=True)
    return out


def per_split_column(metric_name: str, split: str) -> str:
    """Build a per-split column name, e.g. ``Median survival | Train``."""
    return f'{metric_name} | {split}'


def cohort_comparison_column(test_name: str, value_kind: str) -> str:
    """Build a cohort-comparison column (single value, not train/test pair)."""
    return f'Cohort comparison | {test_name} {value_kind}'


def rename_legacy_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map old Final_Results headers to the new naming scheme."""
    if df.empty:
        return df
    rename = {c: LEGACY_COLUMN_RENAMES[c] for c in df.columns if c in LEGACY_COLUMN_RENAMES}
    if not rename:
        return df
    return df.rename(columns=rename)


def _column_sort_key(col: str) -> Tuple[int, int, str]:
    """Sort key: priority list, then train-before-test, then name."""
    if col in FINAL_RESULTS_COLUMN_PRIORITY:
        return (0, FINAL_RESULTS_COLUMN_PRIORITY.index(col), col)
    split_rank = 2
    if ' | Train' in col or col.endswith(' Train'):
        split_rank = 0
    elif ' | Test' in col or col.endswith(' Test'):
        split_rank = 1
    elif ' | External' in col or col.endswith(' External'):
        split_rank = 2
    elif col.startswith('Cohort comparison |'):
        split_rank = 3
    return (1, split_rank, col)


def order_final_results_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Order columns for readability in Final_Results.csv."""
    if df.empty:
        return df
    ordered = sorted(df.columns, key=_column_sort_key)
    return df[ordered]


def format_final_results_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Rename legacy headers, order columns, and drop legacy per-split run-time fields."""
    if df.empty:
        return df
    out = coalesce_cox_fit_columns_after_merge(rename_legacy_result_columns(df.copy()))
    out = drop_run_time_breakdown_columns(out)
    out = coalesce_run_time_column(out)
    # Notes are UI-only; CV_HARRELL_C_INDEX_COLUMN is kept (cross-validated
    # score used for configuration ranking, distinct from post-refit Train/Test/
    # External Harrell C-index already in Results).
    drop_cols = [c for c in ('Metric notes',) if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)
    # Harmonize Harrell C-index | Train/Test/External to C-index | {split}
    for split in ('Train', 'Test', 'External'):
        harrell = f'Harrell C-index | {split}'
        cidx = f'C-index | {split}'
        if harrell in out.columns:
            if cidx not in out.columns:
                out[cidx] = out[harrell]
            else:
                out[cidx] = out[cidx].fillna(out[harrell])
    if 'Primary C-index source' not in out.columns:
        try:
            from survival_config import PRIMARY_C_INDEX_METRIC_NAME
        except ImportError:
            from .survival_config import PRIMARY_C_INDEX_METRIC_NAME
        out['Primary C-index source'] = PRIMARY_C_INDEX_METRIC_NAME
    return order_final_results_columns(out)
