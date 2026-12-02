# -*- coding: utf-8 -*-
"""
Plain-language analysis for the Visualization plot popups.

analyze_plot writes a narrative from the Final_Results metrics and the plot
data: rank against other combinations, gaps between train, test and external
splits, and mode-specific checks. Clustering always uses the full dataset.
build_guided_recommendation gives a verdict from KEEP to REJECT.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

def plot_analyzer_split_options(
    *,
    has_internal_test: bool = True,
    has_external: bool = True,
) -> Tuple[Tuple[str, str], ...]:
    """Data-combo entries that match splits present in the current results."""
    options: List[Tuple[str, str]] = []
    if has_internal_test:
        options.append(('Test', 'test'))
    options.append(('Train', 'train'))
    if has_internal_test:
        options.append(('Test v Train', 'train_test'))
    if has_external:
        options.append(('External', 'external'))
    if has_internal_test and has_external:
        options.append(('Test v External', 'test_external'))
        options.append(('Test v Train v External', 'train_test_external'))
    elif has_external:
        options.append(('Train v External', 'train_external'))
    return tuple(options)


# Full list (Train/Test/External); filtered at runtime by plot_analyzer_split_options.
PLOT_ANALYZER_SPLIT_OPTIONS: Tuple[Tuple[str, str], ...] = plot_analyzer_split_options(
    has_internal_test=True,
    has_external=True,
)


def results_have_split_label(rows: Optional[Sequence[Any]], split_name: str) -> bool:
    """True when any results row has a non-empty ``* {split_name}`` metric."""
    suffix = f' {split_name}'.lower()
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        for key, value in row.items():
            if not str(key).lower().endswith(suffix):
                continue
            if value is None:
                continue
            try:
                if value != value:  # NaN
                    continue
            except Exception:
                pass
            text = str(value).strip().lower()
            if text in ('', 'nan', 'n/a', 'na', 'none', 'null'):
                continue
            return True
    return False

# Survival Plot Analyzer plots that use the Results-to-display combo.
SURVIVAL_SPLIT_PLOTS = frozenset({
    'risk_distribution',
    'risk_km',
    'risk_vs_duration',
    'calibration',
    'decision_curve',
    'censoring_timeline',
    'discrimination_metrics',
    'median_survival',
    'km',
    'na',
    'calibration_horizon',
    'td_auc_horizon',
    'mean_calibration',
    'calibration_slope',
    'ici',
    'aft_qq',
    'aft_probability',
    'aft_timeline',
})

SPLIT_LABELS = {
    'train': 'Train',
    'test': 'Test',
    'external': 'External',
}

CLASSIFICATION_METRIC_BASES = {
    'accuracy': 'Accuracy',
    'balanced_accuracy': 'Balanced Accuracy',
    'roc_auc': 'ROC-AUC',
    'roc_auc_ovo': 'ROC-AUC OvO',
    'roc_auc_micro': 'ROC-AUC Micro',
    'sensitivity': 'Recall',
    'specificity': 'Specificity',
    'npv': 'NPV',
    'f1': 'F1-score',
    'mcc': 'MCC',
    'recall': 'Recall',
    'precision': 'Precision',
}

_CLASSIFICATION_METRIC_BASE_ALIASES = {
    'Sensitivity': 'Recall',
    'Recall': 'Sensitivity',
}

REGRESSION_METRIC_BASES = {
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
    'mean_residual_bias': 'Mean Residual (Bias)',
    'mape': 'MAPE',
    'smape': 'sMAPE',
}

CLUSTERING_METRIC_BASES = {
    'silhouette': 'Silhouette Score',
    'calinski_harabasz': 'Calinski-Harabasz Index',
    'davies_bouldin': 'Davies-Bouldin Index',
}

METRIC_HIGHER_IS_BETTER = {
    'accuracy': True,
    'balanced_accuracy': True,
    'roc_auc': True,
    'roc_auc_ovo': True,
    'roc_auc_micro': True,
    'sensitivity': True,
    'specificity': True,
    'npv': True,
    'f1': True,
    'mcc': True,
    'recall': True,
    'precision': True,
    'mae': False,
    'medae': False,
    'max_error': False,
    'rmse': False,
    'msle': False,
    'rmsle': False,
    'r2': True,
    'adjusted_r2': True,
    'explained_variance': True,
    'pearson_corr': True,
    'spearman_corr': True,
    'ccc': True,
    'mean_residual_bias': False,
    'mape': False,
    'smape': False,
    'silhouette': True,
    'calinski_harabasz': True,
    'davies_bouldin': False,
    'c_index': True,
}

CLASSIFICATION_DIAGNOSTIC_TYPES = frozenset({
    'confusion_matrix',
    'roc_curve',
    'precision_recall',
    'separation_plot',
    'cumulative_gains_lift',
    'decision_curve',
})

REGRESSION_DIAGNOSTIC_TYPES = frozenset({
    'residuals_vs_predicted',
    'residual_distribution_hist',
    'residual_distribution_qq',
    'prediction_error_distribution',
})


def survival_plot_uses_data_split(plot_type: str) -> bool:
    """True when Plot Analyzer should show the data split combo for this survival plot."""
    return (plot_type or '').strip().lower() in SURVIVAL_SPLIT_PLOTS


def survival_split_options_for_plot(
    plot_type: str,
    *,
    external_available: bool = True,
    has_internal_test: bool = True,
) -> Tuple[Tuple[str, str], ...]:
    """Split choices for one survival plot type in Plot Analyzer.

    When there is no internal Test split (train-on-all-data), Test options are
    omitted and Train v External is offered instead.
    """
    cat = (plot_type or '').strip().lower()
    if cat not in (
        'km', 'na',
        'censoring_timeline',
        'risk_distribution', 'risk_km', 'risk_vs_duration', 'median_survival',
        'discrimination_metrics', 'decision_curve', 'calibration',
        'calibration_horizon', 'td_auc_horizon',
        'mean_calibration', 'calibration_slope', 'ici',
        'aft_qq', 'aft_probability', 'aft_timeline',
    ):
        return plot_analyzer_split_options(
            has_internal_test=has_internal_test,
            has_external=external_available,
        )
    options: List[Tuple[str, str]] = [('Train', 'train')]
    if has_internal_test:
        options.append(('Test', 'test'))
        options.append(('Train v Test', 'train_test'))
    if external_available:
        options.append(('External', 'external'))
        if has_internal_test:
            options.append(('Test v External', 'test_external'))
            options.append(('Train v Test v External', 'train_test_external'))
        else:
            options.append(('Train v External', 'train_external'))
    return tuple(options)


def resolve_survival_analyzer_category(plot_type: str, split_key: str) -> str:
    """Map Plot Analyzer plot + split selection to the survival renderer category."""
    cat = (plot_type or '').strip().lower()
    sk = (split_key or 'test').strip().lower()
    if sk in ('both',):
        sk = 'train_test'
    if cat == 'risk_distribution':
        if sk == 'train':
            return 'risk_hist_train'
        if sk == 'train_test':
            return 'risk_comparison'
        if sk == 'external':
            return 'risk_hist_external'
        if sk == 'test_external':
            return 'risk_hist_test_external'
        if sk == 'train_external':
            return 'risk_hist_train_external'
        if sk == 'train_test_external':
            return 'risk_hist_all'
        return 'risk_hist_test'
    if cat == 'km':
        if sk == 'train':
            return 'km_train'
        if sk == 'train_test':
            return 'km_both'
        if sk == 'external':
            return 'km_external'
        if sk == 'test_external':
            return 'km_test_external'
        if sk == 'train_external':
            return 'km_train_external'
        if sk == 'train_test_external':
            return 'km_all'
        return 'km_test'
    if cat == 'na':
        if sk == 'train':
            return 'na_train'
        if sk == 'train_test':
            return 'na_both'
        if sk == 'external':
            return 'na_external'
        if sk == 'test_external':
            return 'na_test_external'
        if sk == 'train_external':
            return 'na_train_external'
        if sk == 'train_test_external':
            return 'na_all'
        return 'na_test'
    if cat == 'calibration_horizon':
        if sk == 'train':
            return 'calibration_horizon_train'
        if sk == 'train_test':
            return 'calibration_horizon_both'
        if sk == 'external':
            return 'calibration_horizon_external'
        if sk == 'test_external':
            return 'calibration_horizon_test_external'
        if sk == 'train_external':
            return 'calibration_horizon_train_external'
        if sk == 'train_test_external':
            return 'calibration_horizon_all'
        return 'calibration_horizon_test'
    if cat == 'td_auc_horizon':
        if sk == 'train':
            return 'td_auc_horizon_train'
        if sk == 'train_test':
            return 'td_auc_horizon_both'
        if sk == 'external':
            return 'td_auc_horizon_external'
        if sk == 'test_external':
            return 'td_auc_horizon_test_external'
        if sk == 'train_external':
            return 'td_auc_horizon_train_external'
        if sk == 'train_test_external':
            return 'td_auc_horizon_all'
        return 'td_auc_horizon_test'
    return cat


def splits_from_key(split_key: str) -> List[str]:
    key = (split_key or 'test').strip().lower()
    mapping = {
        'train': ['train'],
        'test': ['test'],
        'external': ['external'],
        'train_test': ['train', 'test'],
        'both': ['train', 'test'],
        'test_external': ['test', 'external'],
        'train_external': ['train', 'external'],
        'train_test_external': ['train', 'test', 'external'],
        # Clustering and unsplit modes use the full fitted dataset, no hold-out splits.
        'all': [],
        'full': [],
        'none': [],
    }
    return list(mapping.get(key, ['test']))



def held_out_focus_split(splits: Sequence[str]) -> str:
    """Split a verdict is scored on: Test, else External, else Train (resubstitution)."""
    if 'test' in splits:
        return 'test'
    if 'external' in splits:
        return 'external'
    return splits[0] if splits else 'test'

def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return None
        return float(np.mean(arr))
    try:
        if isinstance(value, str):
            text = value.strip()
            if not text or text.lower() in ('nan', 'none', 'n/a', 'na', '-'):
                return None
            value = float(text)
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value


def to_float(value: Any) -> Optional[float]:
    """Public coercion helper for GUI metric extraction."""
    return _to_float(value)


def _classification_metric_label(base: str) -> str:
    """User-facing name: Recall and Sensitivity are one score; Precision is PPV."""
    if base in ('Recall', 'Sensitivity'):
        return 'Recall (Sensitivity)'
    if base == 'Precision':
        return 'Precision (PPV)'
    if base == 'NPV':
        return 'Negative Predictive Value (NPV)'
    return base


def _find_metric_value(row: Dict[str, Any], base: str, split: str) -> Optional[float]:
    split_cap = split.capitalize()
    bases = [base]
    alias = _CLASSIFICATION_METRIC_BASE_ALIASES.get(base)
    if alias:
        bases.append(alias)
    for try_base in bases:
        candidates = [
            f'{try_base} {split_cap}',
            f'{try_base} | {split_cap}',
            f'{try_base}_{split}',
            f'{try_base}_{split_cap}',
        ]
        # Harrell columns are aliases of the C-index only; a missing Uno stays missing.
        if try_base in ('C-index', 'Harrell C-index'):
            candidates.extend([
                f'C-index | {split_cap}',
                f'Harrell C-index | {split_cap}',
                f'C-index {split_cap}',
            ])
        for key in candidates:
            if key in row:
                val = _to_float(row.get(key))
                if val is not None:
                    return val
        wanted = {c.lower() for c in candidates}
        for key, raw in row.items():
            if str(key).lower() in wanted:
                val = _to_float(raw)
                if val is not None:
                    return val
    return None


def _pct(value: float) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 'n/a'
    if not np.isfinite(value):
        return 'n/a'
    if 0.0 <= value <= 1.0:
        return f'{value * 100:.2f}%'
    return f'{value:.2f}'


def _lift_text(lift: float) -> str:
    """Signed percentage-point difference from a baseline."""
    side = 'above' if lift >= 0 else 'below'
    return f'{abs(lift) * 100:.2f} percentage points {side}'


def _majority_source(dataset_context: Dict[str, Any]) -> str:
    src = dataset_context.get('majority_source')
    return f', {src}' if src else ''


def _level_band_01(value: float) -> str:
    if value < 0.55:
        return 'weak'
    if value < 0.70:
        return 'modest'
    if value < 0.85:
        return 'good'
    return 'strong'


def collect_split_values(
    row: Dict[str, Any],
    base: str,
    split_key: str,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for split in splits_from_key(split_key):
        val = _find_metric_value(row, base, split)
        if val is not None:
            out[split] = val
    return out


def peer_rank(
    all_rows: Sequence[Dict[str, Any]],
    base: str,
    split: str,
    value: float,
    *,
    higher_is_better: bool = True,
    magnitude: bool = False,
) -> Optional[Tuple[int, int]]:
    scores = _peer_scores(all_rows, base, split, magnitude=magnitude)
    if magnitude:
        value = abs(value)
    if not scores:
        return None
    if higher_is_better:
        better = sum(1 for s in scores if s > value + 1e-12)
    else:
        better = sum(1 for s in scores if s < value - 1e-12)
    return better + 1, len(scores)


def _peer_scores(
    all_rows: Sequence[Dict[str, Any]], base: str, split: str, *, magnitude: bool = False,
) -> List[float]:
    """Peer values; ``magnitude`` compares |value| (signed bias, best at 0)."""
    scores: List[float] = []
    for row in all_rows:
        v = _find_metric_value(row, base, split)
        if v is not None:
            scores.append(abs(v) if magnitude else v)
    return scores


def _peer_detail_lines(
    all_rows: Sequence[Dict[str, Any]],
    base: str,
    split: str,
    value: float,
    *,
    higher_is_better: bool = True,
    scale_01: bool = True,
    magnitude: bool = False,
) -> List[str]:
    scores = _peer_scores(all_rows, base, split, magnitude=magnitude)
    if magnitude:
        value = abs(value)
    if len(scores) < 2:
        return []
    arr = np.asarray(scores, dtype=float)
    best = float(arr.max() if higher_is_better else arr.min())
    worst = float(arr.min() if higher_is_better else arr.max())
    median = float(np.median(arr))
    rank = peer_rank(
        all_rows, base, split, value, higher_is_better=higher_is_better, magnitude=magnitude,
    )
    lines: List[str] = []
    if rank:
        r, n = rank
        pctile = 100.0 * (n - r) / max(n - 1, 1)
        lines.append(
            f'This combination ranks #{r} of {n} on {base} '
            f'({SPLIT_LABELS.get(split, split)}; ~top {100 - pctile:.0f}% / '
            f'percentile ≈ {pctile:.0f}).'
        )
    fmt = _pct if scale_01 and 0 <= best <= 1 and 0 <= value <= 1 else (
        lambda x: f'{x:.2f}'
    )
    lines.append(
        f'Peer range on this split: best={fmt(best)}, median={fmt(median)}, '
        f'worst={fmt(worst)}.'
    )
    delta_best = (best - value) if higher_is_better else (value - best)
    if abs(delta_best) <= 1e-9:
        lines.append('It matches the best combination on this metric/split.')
    else:
        lines.append(
            f'Distance to the best combination: {fmt(abs(delta_best))} '
            f'({"below best" if higher_is_better else "above best / higher error"}).'
        )
        if higher_is_better and delta_best > 0.05:
            lines.append(
                'A clearly better pipeline exists for this metric — consider switching '
                'unless another clinical constraint (e.g. Recall (Sensitivity)) favors this one.'
            )
    if higher_is_better:
        above_med = value >= median - 1e-12
    else:
        above_med = value <= median + 1e-12
    lines.append(
        'Compared with the median pipeline, this result is '
        + ('at or better than median.' if above_med else 'worse than median.')
    )
    return lines


def _pipeline_context_lines(row: Dict[str, Any]) -> List[str]:
    """Concise context: only highest-signal pipeline ingredients."""
    priority = (
        ('Classifier', 'Model'),
        ('Regressor', 'Model'),
        ('Survival Model', 'Model'),
        ('Model', 'Model'),
        ('Clustering Model', 'Model'),
        ('Feature Selection', 'FeatSel'),
        ('Scaling Method', 'Scaler'),
        ('Scaling', 'Scaler'),
        ('Scaler', 'Scaler'),
        ('Imputation Algorithm', 'Impute'),
        ('Imputation', 'Impute'),
    )
    parts = []
    seen_short = set()
    for key, short in priority:
        val = row.get(key)
        if val is None or str(val).strip() == '' or str(val).lower() == 'nan':
            continue
        if short in seen_short:
            continue
        seen_short.add(short)
        parts.append(f'{short}={val}')
        if len(parts) >= 5:
            break
    if not parts:
        return []
    return ['Pipeline context: ' + '; '.join(parts) + '.']


def build_plot_catalog(
    mode: str,
    *,
    is_binary: bool = True,
    classification_plot_specs: Sequence[Tuple] = (),
    regression_plot_specs: Sequence[Tuple] = (),
    clustering_plot_specs: Sequence[Tuple] = (),
    survival_plot_specs: Sequence[Tuple] = (),
    classification_chart_buttons: Sequence[Tuple] = (),
    regression_chart_buttons: Sequence[Tuple] = (),
    clustering_chart_buttons: Sequence[Tuple] = (),
) -> List[Dict[str, Any]]:
    """
    Build Plot Analyzer combo entries.

    Each entry: {label, plot_type, kind, group, uses_split}
    """
    mode = (mode or 'classification').lower()
    items: List[Dict[str, Any]] = []

    def _add(label: str, plot_type: str, kind: str, group: str, uses_split: bool = True):
        items.append({
            'label': label.replace('\n', ' ').strip(),
            'plot_type': plot_type,
            'kind': kind,
            'group': group,
            'uses_split': uses_split,
        })

    if mode == 'classification':
        for text, chart_type, _color, _tip in classification_chart_buttons:
            if str(chart_type).startswith('heatmap_') or chart_type == 'distribution':
                continue
            if chart_type == 'sensitivity':
                continue
            if chart_type in CLASSIFICATION_METRIC_BASES:
                _add(text, chart_type, 'metric', 'Metrics')
        for text, category, _color, _tip in classification_plot_specs:
            if (not is_binary) and category in (
                'separation_plot', 'cumulative_gains_lift', 'decision_curve',
            ):
                continue
            label = text
            if category == 'precision_recall' and not is_binary:
                label = 'Precision (PPV)–Recall (Sensitivity) F1'
            _add(label, category, 'diagnostic', 'Pipeline diagnostics')

    elif mode == 'regression':
        for text, chart_type, _color, _tip in regression_chart_buttons:
            if str(chart_type).startswith('heatmap_') or chart_type == 'distribution':
                continue
            if chart_type in REGRESSION_METRIC_BASES:
                _add(text, chart_type, 'metric', 'Metrics')
        for text, category, _color, _tip in regression_plot_specs:
            _add(text, category, 'diagnostic', 'Pipeline diagnostics')

    elif mode == 'clustering':
        # Metric bar charts (Silhouette / CH / DB) live under Performance Metric Charts.
        # Plot Analyzer lists pipeline diagnostics only (incl. CH/DB vs-k and silhouette plots).
        for text, category, _color, _tip in clustering_plot_specs:
            if category == 'all_pipeline_plots':
                continue
            _add(text, category, 'diagnostic', 'Pipeline diagnostics', uses_split=False)

    elif mode == 'survival':
        risk_dist_added = False
        km_collapsed = False
        na_collapsed = False
        for spec in survival_plot_specs:
            label = spec[0]
            chart_type = spec[1]
            if chart_type in ('all_pipeline_plots',):
                continue
            if chart_type in (
                'risk_hist_train', 'risk_hist_test', 'risk_hist_external',
                'risk_comparison', 'risk_hist_test_external', 'risk_hist_train_external',
                'risk_hist_all',
                'risk_distribution',
            ):
                if not risk_dist_added:
                    _add(
                        'Risk Distribution',
                        'risk_distribution',
                        'diagnostic',
                        'Survival plots',
                        uses_split=True,
                    )
                    risk_dist_added = True
                continue
            if chart_type in (
                'km_train', 'km_test', 'km_both', 'km',
                'km_external', 'km_test_external', 'km_all',
            ):
                if not km_collapsed:
                    _add(
                        'Kaplan–Meier',
                        'km',
                        'diagnostic',
                        'Survival plots',
                        uses_split=True,
                    )
                    km_collapsed = True
                continue
            if chart_type in (
                'na_train', 'na_test', 'na_both', 'na',
                'na_external', 'na_test_external', 'na_all',
            ):
                if not na_collapsed:
                    _add(
                        'Nelson–Aalen',
                        'na',
                        'diagnostic',
                        'Survival plots',
                        uses_split=True,
                    )
                    na_collapsed = True
                continue
            uses_split = survival_plot_uses_data_split(chart_type)
            kind = 'metric' if chart_type in (
                'discrimination_metrics', 'median_survival',
            ) else 'diagnostic'
            _add(label, chart_type, kind, 'Survival plots', uses_split=uses_split)

    return items


def analyze_plot(
    *,
    mode: str,
    plot_type: str,
    kind: str,
    split_key: str,
    row: Dict[str, Any],
    all_rows: Optional[Sequence[Dict[str, Any]]] = None,
    dataset_context: Optional[Dict[str, Any]] = None,
    plot_payload: Optional[Dict[str, Any]] = None,
    pipeline_label: str = '',
) -> str:
    """Return multi-section dynamic analysis text for the current selection."""
    mode = (mode or 'classification').lower()
    kind = (kind or 'metric').lower()
    plot_type = (plot_type or '').strip().lower()
    all_rows = list(all_rows or [])
    dataset_context = dict(dataset_context or {})
    plot_payload = dict(plot_payload or {})
    if mode == 'clustering':
        header_meta = f'Plot: {plot_type}'
    else:
        header_meta = f'Plot: {plot_type} | Split: {split_key}'
    sections: List[str] = [
        f'=== Plot Analyzer ===\n'
        f'Pipeline: {pipeline_label or "(selected combination)"}\n'
        f'{header_meta}'
    ]

    missing_splits = (
        []
        if mode == 'clustering'
        else _missing_requested_splits(
            mode=mode,
            plot_type=plot_type,
            kind=kind,
            split_key=split_key,
            row=row,
            plot_payload=plot_payload,
        )
    )
    if missing_splits:
        pretty = ', '.join(SPLIT_LABELS.get(s, s.capitalize()) for s in missing_splits)
        sections.append(
            '--- Data availability warning ---\n'
            f'Requested split data is missing: {pretty}.\n'
            'Please select available splits or re-run pipeline generation for the missing data.'
        )

    # Survival always uses the dedicated analyzer (metrics + diagnostics).
    if mode == 'survival':
        sections.append(
            _analyze_survival_plot(
                plot_type=plot_type,
                split_key=split_key,
                row=row,
                all_rows=all_rows,
                plot_payload=plot_payload,
            )
        )
    elif kind == 'metric' or plot_type in CLASSIFICATION_METRIC_BASES or plot_type in REGRESSION_METRIC_BASES:
        sections.append(
            _analyze_metric(
                mode=mode,
                plot_type=plot_type,
                split_key=split_key,
                row=row,
                all_rows=all_rows,
                dataset_context=dataset_context,
            )
        )
    elif plot_type == 'confusion_matrix':
        sections.append(
            _analyze_confusion_matrix(
                split_key=split_key,
                row=row,
                plot_payload=plot_payload,
                dataset_context=dataset_context,
            )
        )
    elif plot_type == 'roc_curve':
        sections.append(
            _analyze_roc(
                split_key=split_key,
                row=row,
                plot_payload=plot_payload,
            )
        )
    elif plot_type == 'precision_recall':
        sections.append(
            _analyze_pr(
                split_key=split_key,
                row=row,
                plot_payload=plot_payload,
            )
        )
    elif plot_type == 'separation_plot':
        sections.append(_analyze_separation(split_key=split_key, plot_payload=plot_payload))
    elif plot_type == 'cumulative_gains_lift':
        sections.append(_analyze_gains_lift(split_key=split_key, plot_payload=plot_payload))
    elif plot_type == 'decision_curve':
        sections.append(_analyze_decision_curve(split_key=split_key, plot_payload=plot_payload))
    elif plot_type in REGRESSION_DIAGNOSTIC_TYPES:
        sections.append(
            _analyze_regression_diagnostic(
                plot_type=plot_type,
                split_key=split_key,
                row=row,
                plot_payload=plot_payload,
            )
        )
    elif mode == 'clustering':
        sections.append(
            _analyze_clustering_plot(
                plot_type=plot_type,
                row=row,
                plot_payload=plot_payload,
                all_rows=all_rows,
            )
        )
    else:
        sections.append(
            'No specialized analyzer rules for this plot type yet.\n'
            + _fallback_row_metric_dump(row, split_key)
        )

    sections.append(
        build_guided_recommendation(
            mode=mode,
            plot_type=plot_type,
            kind=kind,
            split_key=split_key,
            row=row,
            all_rows=all_rows,
            dataset_context=dataset_context,
            plot_payload=plot_payload,
            pipeline_label=pipeline_label,
        )
    )

    return '\n\n'.join(s for s in sections if s)


def build_guided_recommendation(
    *,
    mode: str,
    plot_type: str,
    kind: str,
    split_key: str,
    row: Dict[str, Any],
    all_rows: Optional[Sequence[Dict[str, Any]]] = None,
    dataset_context: Optional[Dict[str, Any]] = None,
    plot_payload: Optional[Dict[str, Any]] = None,
    pipeline_label: str = '',
) -> str:
    """
    Rule-based guided recommendation.

    Verdicts: KEEP | CAUTIOUS KEEP | RETUNE THRESHOLD | TRY ANOTHER PIPELINE | REJECT
    """
    mode = (mode or 'classification').lower()
    plot_type = (plot_type or '').strip().lower()
    kind = (kind or 'metric').lower()
    all_rows = list(all_rows or [])
    dataset_context = dict(dataset_context or {})
    plot_payload = dict(plot_payload or {})

    if mode == 'classification':
        verdict, reasons, actions = _recommend_classification(
            plot_type=plot_type,
            kind=kind,
            split_key=split_key,
            row=row,
            all_rows=all_rows,
            dataset_context=dataset_context,
            plot_payload=plot_payload,
        )
    elif mode == 'regression':
        verdict, reasons, actions = _recommend_regression(
            plot_type=plot_type, split_key=split_key, row=row, all_rows=all_rows,
        )
    elif mode == 'clustering':
        verdict, reasons, actions = _recommend_clustering(
            row=row, plot_type=plot_type, all_rows=all_rows,
        )
    else:
        verdict, reasons, actions = _recommend_survival(
            plot_type=plot_type, split_key=split_key, row=row, all_rows=all_rows,
        )

    if mode != 'clustering' and held_out_focus_split(splits_from_key(split_key)) == 'train':
        reasons = [
            'Only Train shown: metrics are resubstitution (in-sample); '
            'select Test or External for a held-out verdict.',
        ] + list(reasons)
        if verdict == 'KEEP':
            verdict = 'CAUTIOUS KEEP'

    lines = [
        '--- Guided recommendation ---',
        f'Verdict: {verdict}',
        '',
        'Top reasons:',
    ]
    # List every reason: the gap, peer rank and retune reasons that decide the
    # verdict come after the metrics, so the recommenders do not truncate them.
    for reason in reasons:
        lines.append(f'- {reason}')
    lines.append('')
    lines.append('What to do next:')
    for action in actions:
        lines.append(f'- {action}')
    return '\n'.join(lines)


def _recommend_classification(
    *,
    plot_type: str,
    kind: str,
    split_key: str,
    row: Dict[str, Any],
    all_rows: Sequence[Dict[str, Any]],
    dataset_context: Dict[str, Any],
    plot_payload: Dict[str, Any],
) -> Tuple[str, List[str], List[str]]:
    splits = splits_from_key(split_key)
    focus = held_out_focus_split(splits)
    acc = _find_metric_value(row, 'Accuracy', focus)
    auc = _find_metric_value(row, 'ROC-AUC', focus)
    sens = _find_metric_value(row, 'Recall', focus)
    spec = _find_metric_value(row, 'Specificity', focus)
    f1 = _find_metric_value(row, 'F1-score', focus)
    mcc = _find_metric_value(row, 'MCC', focus)
    prec = _find_metric_value(row, 'Precision', focus)
    acc_train = _find_metric_value(row, 'Accuracy', 'train')
    auc_train = _find_metric_value(row, 'ROC-AUC', 'train')
    majority = _to_float(dataset_context.get('majority_class_fraction'))

    reasons: List[str] = []
    score = 0  # higher => keep; lower => reject

    if acc is not None:
        reasons.append(f'Accuracy ({SPLIT_LABELS.get(focus, focus)}) = {_pct(acc)}.')
        if acc >= 0.85:
            score += 3
        elif acc >= 0.75:
            score += 2
        elif acc >= 0.65:
            score += 1
        elif acc < 0.55:
            score -= 3
        else:
            score -= 1
        if majority is not None:
            lift = acc - majority
            reasons.append(
                f'Accuracy is {_lift_text(lift)} the majority baseline '
                f'({_pct(majority)}{_majority_source(dataset_context)}).'
            )
            if lift < 0:
                score -= 3
                reasons.append('Worse than always predicting the majority class.')
            elif lift < 0.02:
                score -= 3
                reasons.append('Almost no gain over guessing the majority class.')
            elif lift >= 0.10:
                score += 1

    if auc is not None:
        reasons.append(f'ROC-AUC ({SPLIT_LABELS.get(focus, focus)}) = {_pct(auc)}.')
        if auc >= 0.80:
            score += 2
        elif auc >= 0.70:
            score += 1
        elif auc < 0.60:
            score -= 2

    if f1 is not None:
        reasons.append(f'F1-score = {_pct(f1)}.')
        if f1 >= 0.75:
            score += 1
        elif f1 < 0.50:
            score -= 1

    if mcc is not None:
        reasons.append(f'MCC = {mcc:.2f}.')
        if mcc >= 0.5:
            score += 1
        elif mcc < 0.2:
            score -= 2

    gap = None
    held_out = SPLIT_LABELS.get(focus, focus)
    if focus == 'train':
        pass  # no held-out split: a Train−Train gap is meaningless
    elif acc is not None and acc_train is not None:
        gap = acc_train - acc
        reasons.append(f'Train−{held_out} Accuracy gap = {_pct(gap)}.')
        if gap > 0.15:
            score -= 3
            reasons.append(f'Large overfit gap between Train and {held_out}.')
        elif gap > 0.08:
            score -= 1
    elif auc is not None and auc_train is not None:
        gap = auc_train - auc
        reasons.append(f'Train−{held_out} ROC-AUC gap = {gap:.2f}.')
        if gap > 0.10:
            score -= 2

    rank_info = None
    if acc is not None and all_rows:
        rank_info = peer_rank(all_rows, 'Accuracy', focus, acc, higher_is_better=True)
    elif auc is not None and all_rows:
        rank_info = peer_rank(all_rows, 'ROC-AUC', focus, auc, higher_is_better=True)
    if rank_info:
        r, n = rank_info
        reasons.append(f'Peer rank on primary metric: #{r} of {n}.')
        if r == 1:
            score += 2
        elif r <= max(1, n // 5):
            score += 1
        elif r > int(n * 0.7):
            score -= 2

    # CM-specific severity
    if plot_type == 'confusion_matrix':
        matrices = plot_payload.get('matrices') or {}
        if not matrices and plot_payload.get('cm') is not None:
            matrices = {focus: plot_payload['cm']}
        if matrices:
            # Same split as the rest of the verdict (not the first shown, usually Train).
            cm_raw = matrices.get(focus)
            cm = np.asarray(cm_raw if cm_raw is not None else next(iter(matrices.values())), dtype=float)
            if cm.ndim == 2 and cm.size:
                total = float(cm.sum())
                err = 1.0 - float(np.trace(cm)) / total if total else 1.0
                reasons.append(f'Confusion-matrix error rate ≈ {_pct(err)}.')
                if err > 0.40:
                    score -= 2

    # Threshold retune signal: good ranking, weak operating-point metrics.
    # Binary only: multiclass has no decision threshold to retune.
    retune = False
    if dataset_context.get('is_binary', True) and auc is not None and auc >= 0.75:
        if sens is not None and sens < 0.60:
            retune = True
            reasons.append(
                f'Ranking is decent (AUC={_pct(auc)}) but Recall (Sensitivity) is low ({_pct(sens)}).'
            )
        if prec is not None and sens is not None and prec < 0.50 and sens >= 0.70:
            retune = True
            reasons.append(
                f'Recall (Sensitivity) is high ({_pct(sens)}) but Precision (PPV) is low ({_pct(prec)}) — '
                'the Train-locked cut may be too aggressive.'
            )
        if spec is not None and sens is not None and spec < 0.55 <= sens:
            retune = True
            reasons.append(
                'High Recall (Sensitivity) with low Specificity suggests an aggressive cut-off.'
            )

    # Decide verdict
    if score <= -4 or (
        acc is not None and acc < 0.55 and (auc is None or auc < 0.60)
    ) or (mcc is not None and mcc < 0.1 and (acc is None or acc < 0.70)):
        verdict = 'REJECT'
        actions = [
            'Do not select this combination for deployment based on the current evidence.',
            'Try another pipeline with higher Test Accuracy/F1/MCC and a smaller Train–Test gap.',
            'Inspect the confusion matrix of stronger peers before deciding.',
        ]
    elif retune and score >= 0:
        verdict = 'RETUNE THRESHOLD'
        actions = [
            'Keep this pipeline as a candidate for its ranking quality, but change File Selection → Decision Threshold and re-run search (the cut stays Train-locked).',
            'Re-check Recall (Sensitivity) / Specificity / Precision (PPV) after the new search.',
            'Confirm the new operating point on External data if available.',
        ]
    elif score <= -1 or (gap is not None and gap > 0.15):
        verdict = 'TRY ANOTHER PIPELINE'
        actions = [
            'Park this combination; better generalization likely exists among peers.',
            'Prefer pipelines with stronger Test metrics and Train–Test gap under ~8–10 points.',
            'If this model family is required, simplify features/regularization and re-run.',
        ]
    elif score >= 4 and (gap is None or gap <= 0.08):
        verdict = 'KEEP'
        actions = [
            'This combination is a solid primary choice for the selected metric/split.',
            'Still validate with confusion matrix and External (if available) before final lock-in.',
            'Export the analysis/report for documentation.',
        ]
    else:
        verdict = 'CAUTIOUS KEEP'
        actions = [
            'Acceptable shortlist candidate, but not a clear winner yet.',
            'Compare 1–2 peer pipelines on Test F1/MCC and Train–Test stability.',
            'Review error types in the confusion matrix for your clinical/operational cost.',
        ]

    if plot_type in ('sensitivity', 'recall') and sens is not None and sens < 0.65:
        if verdict == 'KEEP':
            verdict = 'CAUTIOUS KEEP'
        actions = list(actions) + [
            'Because Recall (Sensitivity) is the focus and it is limited, weigh false-negative cost carefully.',
        ]
    if not reasons:
        reasons = ['Insufficient metric values were available; recommendation is conservative.']
        verdict = 'TRY ANOTHER PIPELINE' if verdict == 'KEEP' else verdict

    return verdict, reasons, actions[:5]


def _recommend_regression(
    *,
    plot_type: str,
    split_key: str,
    row: Dict[str, Any],
    all_rows: Sequence[Dict[str, Any]],
) -> Tuple[str, List[str], List[str]]:
    splits = splits_from_key(split_key)
    focus = held_out_focus_split(splits)
    r2 = _find_metric_value(row, 'R²', focus)
    mae = _find_metric_value(row, 'MAE', focus)
    rmse = _find_metric_value(row, 'RMSE', focus)
    r2_train = _find_metric_value(row, 'R²', 'train')
    mae_train = _find_metric_value(row, 'MAE', 'train')

    reasons: List[str] = []
    score = 0
    if r2 is not None:
        reasons.append(f'R² ({SPLIT_LABELS.get(focus, focus)}) = {r2:.2f}.')
        if r2 >= 0.7:
            score += 3
        elif r2 >= 0.4:
            score += 1
        elif r2 < 0:
            score -= 3
        else:
            score -= 1
    if mae is not None:
        reasons.append(f'MAE = {mae:.2f}.')
    if rmse is not None:
        reasons.append(f'RMSE = {rmse:.2f}.')
    gap = None
    held_out = SPLIT_LABELS.get(focus, focus)
    if focus != 'train' and r2 is not None and r2_train is not None:
        gap = r2_train - r2
        reasons.append(f'Train−{held_out} R² gap = {gap:.2f}.')
        if gap > 0.15:
            score -= 2
    if focus != 'train' and mae is not None and mae_train is not None and mae_train > 0:
        inflate = mae / mae_train
        reasons.append(f'{held_out} MAE ≈ {inflate:.2f}× Train MAE.')
        if inflate > 1.5:
            score -= 2

    if r2 is not None and all_rows:
        rank = peer_rank(all_rows, 'R²', focus, r2, higher_is_better=True)
        if rank:
            r, n = rank
            reasons.append(f'Peer rank on R²: #{r} of {n}.')
            if r <= max(1, n // 5):
                score += 1
            elif r > int(n * 0.7):
                score -= 1

    if score <= -2 or (r2 is not None and r2 < 0.2):
        verdict = 'REJECT'
        actions = [
            'Do not rely on this combination; explanatory power on hold-out is too weak.',
            'Try alternate regressors / feature sets with higher Test R² and lower error.',
        ]
    elif score <= 0 or (gap is not None and gap > 0.15):
        verdict = 'TRY ANOTHER PIPELINE'
        actions = [
            'Prefer a peer with better Test R² and a smaller Train–Test gap.',
            'Inspect residual plots for bias before investing in this model.',
        ]
    elif score >= 3:
        verdict = 'KEEP'
        actions = [
            'Strong candidate — confirm residual diagnostics look acceptable.',
            'Check whether absolute MAE/RMSE is within domain tolerance.',
        ]
    else:
        verdict = 'CAUTIOUS KEEP'
        actions = [
            'Usable candidate; compare against top peers on Test MAE and R².',
            'Review residual vs predicted for systematic error before locking in.',
        ]
    if not reasons:
        reasons = ['Limited regression metrics available; treat recommendation cautiously.']
    return verdict, reasons, actions[:5]


def _recommend_clustering(
    *,
    row: Dict[str, Any],
    plot_type: str,
    all_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, List[str], List[str]]:
    all_rows = list(all_rows or [])
    sil = _clustering_metric(row, 'Silhouette Score')
    ch = _clustering_metric(row, 'Calinski-Harabasz Index')
    db = _clustering_metric(row, 'Davies-Bouldin Index')
    noise = _clustering_metric(row, 'noise_fraction')
    n_clusters = _clustering_n_clusters(row)
    reasons: List[str] = []
    score = 0
    if sil is not None:
        reasons.append(f'Silhouette = {sil:.2f} ({_silhouette_band(sil)}).')
        if sil >= 0.50:
            score += 3
        elif sil >= 0.35:
            score += 2
        elif sil >= 0.25:
            score += 1
        else:
            score -= 2
    if db is not None:
        reasons.append(f'Davies–Bouldin = {db:.2f} (lower better; {_davies_band(db)}).')
        if db <= 0.80:
            score += 2
        elif db <= 1.20:
            score += 1
        elif db > 2.00:
            score -= 2
        elif db > 1.50:
            score -= 1
    if ch is not None:
        reasons.append(f'Calinski–Harabasz = {ch:.2f} (higher usually better).')
        if all_rows:
            peer_ch = _clustering_peer_scores(all_rows, 'Calinski-Harabasz Index')
            if len(peer_ch) >= 3:
                med = float(np.median(peer_ch))
                if ch >= med * 1.15:
                    score += 1
                    reasons.append(f'CH above peer median ({med:.2f}).')
                elif ch + 1e-9 < med * 0.75:
                    score -= 1
                    reasons.append(f'CH below peer median ({med:.2f}).')
    if noise is not None:
        reasons.append(f'Noise fraction = {noise:.2f}.')
        if noise > 0.35:
            score -= 2
        elif noise > 0.20:
            score -= 1
    if n_clusters is not None:
        reasons.append(f'Reported clusters = {int(n_clusters)}.')
        if int(n_clusters) < 2:
            score -= 3

    if sil is not None and all_rows:
        rank = _clustering_peer_rank(all_rows, 'Silhouette Score', sil, higher_is_better=True)
        if rank:
            r, n = rank
            reasons.append(f'Peer silhouette rank #{r} of {n}.')
            if r <= max(1, n // 5):
                score += 1
            elif r > max(1, (4 * n) // 5):
                score -= 1

    if score <= -1 or (sil is not None and sil < 0.20):
        verdict = 'REJECT'
        actions = [
            'Do not accept this clustering solution yet.',
            'Try another k / algorithm and re-check silhouette, CH/DB vs-k, and embeddings.',
            'Inspect cluster sizes / noise before trusting labels.',
        ]
    elif score >= 4:
        verdict = 'KEEP'
        actions = [
            'Indices support this partition — confirm structure in PCA/t-SNE/UMAP.',
            'Name clusters with profile heatmap / parallel coordinates / box–violin plots.',
            f'Use the current figure ({plot_type}) as supporting visual evidence in documentation.',
        ]
    elif score >= 2:
        verdict = 'CAUTIOUS KEEP'
        actions = [
            'Treat as a provisional shortlist candidate; compare nearby k / algorithms.',
            'Require embedding + silhouette knife agreement before adopting labels.',
            f'Re-read {plot_type} for overlap, tiny clusters, or noise artefacts.',
        ]
    else:
        verdict = 'TRY ANOTHER PIPELINE'
        actions = [
            'Indices are mixed/weak — prefer another combination before interpretation work.',
            'Scan Elbow + Calinski–Harabasz + Davies–Bouldin vs k for a better operating point.',
            'If density-based, tune eps/min_samples via the k-distance graph.',
        ]
    if not reasons:
        reasons = ['Clustering indices missing; cannot strongly endorse this solution.']
        verdict = 'TRY ANOTHER PIPELINE'
        actions = ['Compute/load internal metrics, then re-run Plot Analyzer.']
    return verdict, reasons, actions[:5]


def _recommend_survival(
    *,
    plot_type: str,
    split_key: str,
    row: Dict[str, Any],
    all_rows: Sequence[Dict[str, Any]],
) -> Tuple[str, List[str], List[str]]:
    splits = splits_from_key(split_key)
    focus = held_out_focus_split(splits)
    c_test = _survival_c_index(row, focus)
    c_train = _survival_c_index(row, 'train')
    c_ext = _survival_c_index(row, 'external')
    uno = _find_metric_value(row, 'Uno C-index', focus)
    ibs = _find_metric_value(row, 'Integrated Brier Score', focus)

    reasons: List[str] = []
    score = 0
    if c_test is not None:
        reasons.append(f'C-index ({SPLIT_LABELS.get(focus, focus)}) = {_pct(c_test)}.')
        if c_test >= 0.75:
            score += 3
        elif c_test >= 0.65:
            score += 2
        elif c_test >= 0.55:
            score += 0
        else:
            score -= 3
    gap = None
    held_out = SPLIT_LABELS.get(focus, focus)
    if focus != 'train' and c_test is not None and c_train is not None:
        gap = c_train - c_test
        reasons.append(f'Train−{held_out} C-index gap = {gap:.2f}.')
        if gap > 0.08:
            score -= 2
        elif gap > 0.05:
            score -= 1

    if focus == 'test' and c_ext is not None and c_test is not None:
        egap = c_test - c_ext
        reasons.append(f'Test−External C-index gap = {egap:.2f}.')
        if egap > 0.08:
            score -= 2
        elif abs(egap) <= 0.04:
            score += 1

    if uno is not None and c_test is not None and abs(c_test - uno) >= 0.05:
        reasons.append(f'Harrell/Uno disagreement |Δ|={abs(c_test - uno):.2f}.')
        score -= 1

    if ibs is not None:
        reasons.append(f'Integrated Brier ({SPLIT_LABELS.get(focus, focus)}) = {ibs:.2f}.')
        if ibs > 0.25:
            score -= 2
        elif ibs <= 0.15:
            score += 1

    if c_test is not None and all_rows:
        rank = peer_rank(all_rows, 'C-index', focus, c_test, higher_is_better=True)
        if rank is None:
            rank = peer_rank(all_rows, 'Harrell C-index', focus, c_test, higher_is_better=True)
        if rank:
            r, n = rank
            reasons.append(f'Peer rank on C-index: #{r} of {n}.')
            if r <= max(1, n // 5):
                score += 1
            elif r > int(n * 0.7):
                score -= 1

    pt = (plot_type or '').lower()
    if pt == 'calibration':
        reasons.append('Calibration selected — absolute-risk honesty is in focus, not ranking alone.')
    elif pt == 'risk_km':
        reasons.append('Risk-group KM selected — verify visual stratum separation matches C-index claims.')
    elif pt in ('risk_distribution', 'risk_comparison') or 'risk_hist' in pt:
        reasons.append('Risk distribution selected — check score shift/spread across cohorts.')

    if score <= -2 or (c_test is not None and c_test < 0.55):
        verdict = 'REJECT'
        actions = [
            'Discrimination is too close to chance for reliable risk ranking.',
            'Try another model/pipeline with higher Test C-index and stable Train–Test gap.',
            'If External exists, require External C-index before any KEEP decision.',
        ]
    elif score <= 0:
        verdict = 'TRY ANOTHER PIPELINE'
        actions = [
            'Shortlist stronger peers before adopting this combination.',
            'Review risk-group KM / calibration for better candidates.',
            'Re-check overfitting (Train−Test gap) and IBS if available.',
        ]
    elif score >= 4 and (gap is None or gap <= 0.05):
        verdict = 'KEEP'
        actions = [
            'Solid discrimination candidate — confirm calibration if absolute risk matters.',
            'Document Test/External C-index and risk-group KM separation.',
            'Lock evaluation horizons used for IBS/calibration in the report.',
        ]
    else:
        verdict = 'CAUTIOUS KEEP'
        actions = [
            'Possible candidate; verify calibration and External C-index.',
            'Compare against top peers on Test discrimination.',
            'Inspect risk-group KM for clinically meaningful separation.',
        ]
    if pt == 'calibration' and verdict in ('KEEP', 'CAUTIOUS KEEP'):
        actions.insert(0, 'Only use absolute S(t) if calibration points hug the diagonal at target horizons.')
    if not reasons:
        reasons = ['Survival metrics incomplete; recommendation is conservative.']
    return verdict, reasons, actions[:5]


def _analyze_metric(
    *,
    mode: str,
    plot_type: str,
    split_key: str,
    row: Dict[str, Any],
    all_rows: Sequence[Dict[str, Any]],
    dataset_context: Dict[str, Any],
) -> str:
    scale_01 = True
    if mode == 'classification':
        base = CLASSIFICATION_METRIC_BASES.get(plot_type)
    elif mode == 'regression':
        base = REGRESSION_METRIC_BASES.get(plot_type)
        scale_01 = plot_type == 'r2'
    elif mode == 'clustering':
        base = CLUSTERING_METRIC_BASES.get(plot_type)
        scale_01 = plot_type == 'silhouette'
    elif mode == 'survival':
        base = 'C-index'
        plot_type = 'c_index'
        scale_01 = True
    else:
        base = None

    if not base:
        return f'Unrecognized metric plot type: {plot_type}.'

    values = collect_split_values(row, base, split_key)
    if not values and mode == 'clustering':
        v = _to_float(row.get(base))
        if v is not None:
            values = {'all': v}

    if not values and mode == 'survival':
        values = collect_split_values(row, 'Harrell C-index', split_key)

    if not values:
        shown = _classification_metric_label(base) if mode == 'classification' else base
        return (
            f'No {shown} values found in Results for the selected combination and split. '
            'Load Final_Results.csv and ensure this pipeline finished successfully.'
        )

    lines: List[str] = ['--- Numbers ---']
    shown = _classification_metric_label(base) if mode == 'classification' else base
    for split, val in values.items():
        label = SPLIT_LABELS.get(split, 'Fitted data' if split == 'all' else split.capitalize())
        if scale_01 and 0.0 <= val <= 1.0 and plot_type not in (
            'mae', 'rmse', 'mape', 'calinski_harabasz',
        ):
            lines.append(f'{shown} ({label}) = {_pct(val)} ({val:.2f})')
        else:
            lines.append(f'{shown} ({label}) = {val:.2f}')

    ctx_lines = _pipeline_context_lines(row)
    if ctx_lines:
        lines.append('')
        lines.extend(ctx_lines)

    bias_magnitude = plot_type == 'mean_residual_bias'
    signed_values = dict(values)
    if bias_magnitude:
        # Signed bias is best at 0, so compare |bias| and report the direction separately.
        values = {k: abs(v) for k, v in values.items()}
        lines.append('Comparisons below use bias magnitude |bias| (closest to 0 is best).')
        lines.extend(_bias_direction_lines(signed_values))

    lines.append('')
    lines.append('--- Interpretation ---')
    primary_split = held_out_focus_split(list(values))
    primary = values[primary_split]
    higher = METRIC_HIGHER_IS_BETTER.get(plot_type, True)

    if mode == 'classification':
        lines.extend(
            _interpret_classification_metric(
                plot_type, base, primary, primary_split, dataset_context, row,
            )
        )
        lines.extend(
            _classification_tradeoff_detail(plot_type, primary_split, row, dataset_context)
        )
    elif mode == 'regression':
        lines.extend(
            _interpret_regression_metric(
                plot_type, base, signed_values[primary_split], primary_split, values,
            )
        )
        lines.extend(_regression_metric_extra(plot_type, primary_split, row, values))
    elif mode == 'clustering':
        lines.extend(_interpret_clustering_metric(plot_type, base, primary))
        lines.extend(_clustering_metric_extra(row))
    else:
        lines.extend(_interpret_cindex(primary, primary_split, values))
        lines.extend(_survival_metric_extra(primary_split, row, values))

    if 'train' in values and primary_split in ('test', 'external'):
        held_lbl = SPLIT_LABELS[primary_split]
        lines.append('')
        lines.append(f'--- Train vs {held_lbl} ---')
        lines.extend(
            _gap_commentary(
                values['train'], values[primary_split], higher=higher, scale_01=scale_01,
                held_label=held_lbl,
            )
        )

    if 'test' in values and 'external' in values:
        lines.append('')
        lines.append('--- Test vs External ---')
        lines.extend(
            _external_commentary(
                values['test'], values['external'], higher=higher, scale_01=scale_01,
            )
        )

    if 'train' in values and 'test' in values and 'external' in values:
        lines.append('')
        lines.append('--- Three-way stability ---')
        lines.extend(
            _three_way_stability(values, higher=higher, scale_01=scale_01, base=base)
        )

    peer_base = base
    if all_rows and primary_split != 'all':
        detail = _peer_detail_lines(
            all_rows, peer_base, primary_split, primary,
            higher_is_better=higher, scale_01=scale_01, magnitude=bias_magnitude,
        )
        if not detail and mode == 'survival':
            detail = _peer_detail_lines(
                all_rows, 'Harrell C-index', primary_split, primary,
                higher_is_better=True, scale_01=True,
            )
        if detail:
            lines.append('')
            lines.append('--- Among combinations ---')
            lines.extend(detail)

    key_insights = _metric_key_insights(
        mode=mode,
        plot_type=plot_type,
        values=values,
        primary_split=primary_split,
        row=row,
        all_rows=all_rows,
        dataset_context=dataset_context,
    )
    if key_insights:
        lines.append('')
        lines.append('--- Key insights ---')
        lines.extend([f'• {item}' for item in key_insights])

    lines.append('')
    lines.append('--- Practical reading ---')
    lines.extend(
        _practical_reading(mode, plot_type, primary, primary_split, values, dataset_context, row)
    )

    lines.append('')
    lines.append('--- What you can conclude ---')
    lines.extend(_actionable_takeaways(mode, plot_type, values, dataset_context))
    lines.extend(_next_checks(mode, plot_type, values, row))
    return '\n'.join(lines)


def _gap_commentary(
    train: float, test: float, *, higher: bool, scale_01: bool, held_label: str = 'Test',
) -> List[str]:
    h = held_label
    lines: List[str] = []
    if higher:
        gap = train - test
        gap_txt = _pct(abs(gap)) if scale_01 and abs(gap) <= 1 else f'{abs(gap):.2f}'
        rel = (gap / train * 100.0) if abs(train) > 1e-12 else float('nan')
        lines.append(
            f'Train={_fmt_val(train, scale_01)}, {h}={_fmt_val(test, scale_01)}, '
            f'absolute gap={gap_txt}'
            + (f', relative drop≈{rel:.2f}% of Train.' if np.isfinite(rel) else '.')
        )
        if gap > 0.15:
            lines.append(
                f'Large optimistic Train–{h} gap. This usually indicates overfitting: '
                'the model memorized training patterns that do not generalize. Prefer simpler '
                'models, stronger regularization, or combinations with a smaller gap.'
            )
        elif gap > 0.05:
            lines.append(
                f'Moderate Train–{h} gap. Mild optimism on Train is common; still check '
                'whether Recall (Sensitivity)/F1 also drop.'
            )
        elif gap < -0.05:
            lines.append(
                f'{h} is higher than Train. This can happen with small samples, lucky splits, '
                'or heavy regularization; verify on more data before trusting the lift.'
            )
        else:
            lines.append(
                f'Train and {h} are close, supporting stable generalization for this metric.'
            )
        return lines

    gap_err = test - train
    lines.append(f'Train error={train:.2f}, {h} error={test:.2f}, Δ={gap_err:.2f}.')
    if gap_err > 0:
        lines.append(
            f'{h} error is higher than Train, suggesting overfitting or a harder {h} distribution.'
        )
    else:
        lines.append(f'{h} error is similar to or better than Train for this metric.')
    return lines


def _bias_direction_lines(signed: Dict[str, float]) -> List[str]:
    """Signed mean residual per split (y_pred - y) and a note when the direction flips."""
    parts = []
    signs = {}
    for split in ('train', 'test', 'external'):
        v = signed.get(split)
        if v is None or not np.isfinite(v):
            continue
        direction = 'over-predicts' if v > 0 else ('under-predicts' if v < 0 else 'no bias')
        parts.append(f'{SPLIT_LABELS[split]} {v:+.2f} ({direction})')
        if v != 0:
            signs[split] = v > 0
    lines = ['Direction (ŷ − y): ' + '; '.join(parts) + '.'] if parts else []
    if len(set(signs.values())) > 1:
        over = [SPLIT_LABELS[k] for k, pos in signs.items() if pos]
        under = [SPLIT_LABELS[k] for k, pos in signs.items() if not pos]
        lines.append(
            f'Sign flip: over-prediction on {", ".join(over)} but under-prediction on '
            f'{", ".join(under)}. Similar |bias| does not mean the same behaviour.'
        )
    return lines


def _fmt_val(value: float, scale_01: bool) -> str:
    if scale_01 and 0.0 <= value <= 1.0:
        return _pct(value)
    return f'{value:.2f}'


def _three_way_stability(
    values: Dict[str, float], *, higher: bool, scale_01: bool, base: str,
) -> List[str]:
    t, te, e = values['train'], values['test'], values['external']
    spread = max(t, te, e) - min(t, te, e)
    lines = [
        f'{base}: Train={_fmt_val(t, scale_01)}, Test={_fmt_val(te, scale_01)}, '
        f'External={_fmt_val(e, scale_01)} (spread={_fmt_val(spread, scale_01)}).'
    ]
    if higher:
        if spread <= 0.05:
            lines.append(
                'All three splits agree closely — this is strong evidence of stable performance.'
            )
        elif e + 0.05 < min(t, te):
            lines.append(
                'External is the weak link. Performance may not travel to new cohorts even if '
                'Train/Test look acceptable.'
            )
        elif t > te + 0.1 and te > e + 0.05:
            lines.append(
                'Scores decline from Train → Test → External, a classic overfit / shift pattern.'
            )
        else:
            lines.append(
                'Splits disagree enough to warrant caution; report the lowest clinically relevant split.'
            )
    else:
        if spread <= max(0.05 * max(abs(te), 1e-9), 0.5):
            lines.append('Error levels are fairly consistent across Train / Test / External.')
        else:
            lines.append(
                'Error varies across splits; trust External (or the hardest split) for deployment claims.'
            )
    return lines


def _classification_tradeoff_detail(
    plot_type: str,
    primary_split: str,
    row: Dict[str, Any],
    dataset_context: Dict[str, Any],
) -> List[str]:
    lines: List[str] = []
    rec = _find_metric_value(row, 'Recall', primary_split)
    spec = _find_metric_value(row, 'Specificity', primary_split)
    prec = _find_metric_value(row, 'Precision', primary_split)
    npv = _find_metric_value(row, 'NPV', primary_split)
    f1 = _find_metric_value(row, 'F1-score', primary_split)
    mcc = _find_metric_value(row, 'MCC', primary_split)
    acc = _find_metric_value(row, 'Accuracy', primary_split)
    auc = _find_metric_value(row, 'ROC-AUC', primary_split)

    lines.append('')
    lines.append('Trade-off detail:')
    if rec is not None and spec is not None:
        lines.append(
            f'Recall (Sensitivity)={_pct(rec)} vs Specificity={_pct(spec)} '
            f'(gap={_pct(abs(rec - spec))}).'
        )
        if rec < 0.6 <= spec:
            lines.append(
                'The model is conservative: it avoids false alarms more than it finds positives. '
                'Risky if missing positives is costly.'
            )
        elif spec < 0.6 <= rec:
            lines.append(
                'The model is aggressive: it catches more positives but with more false alarms.'
            )
        elif rec >= 0.75 and spec >= 0.75:
            lines.append(
                'Both Recall (Sensitivity) and Specificity are fairly high — balanced detection profile.'
            )
        elif rec < 0.6 and spec < 0.6:
            lines.append('Both rates are weak — overall class separation is limited.')

    if prec is not None and rec is not None:
        lines.append(
            f'Precision (PPV)={_pct(prec)} vs Recall (Sensitivity)={_pct(rec)}.'
        )
        if abs(prec - rec) > 0.15:
            lines.append(
                'Precision (PPV) and Recall (Sensitivity) diverge: the operating point favors '
                'one side of the false-positive / false-negative trade-off.'
            )

    if prec is not None and npv is not None:
        lines.append(
            f'Precision (PPV)={_pct(prec)} vs Negative Predictive Value (NPV)={_pct(npv)}.'
        )

    if acc is not None and f1 is not None and abs(acc - f1) > 0.1:
        lines.append(
            f'Accuracy ({_pct(acc)}) and F1 ({_pct(f1)}) disagree by {_pct(abs(acc - f1))}. '
            'Under imbalance, trust F1/MCC more than Accuracy alone.'
        )
    if mcc is not None and acc is not None and mcc < 0.3 and acc >= 0.7:
        lines.append(
            f'MCC is only {mcc:.2f} while Accuracy is {_pct(acc)} — Accuracy may be '
            'inflated by the majority class.'
        )
    if auc is not None and plot_type != 'roc_auc':
        lines.append(
            f'ROC-AUC={_pct(auc)} describes ranking quality; threshold metrics '
            f'({plot_type}) describe a specific decision cut-off.'
        )

    majority = _to_float(dataset_context.get('majority_class_fraction'))
    if plot_type == 'accuracy' and acc is not None:
        err = 1.0 - acc
        lines.append(
            f'Implied error rate ≈ {_pct(err)} (about {err * 100:.2f} wrong predictions '
            'per 100 cases on this split).'
        )
        if majority is not None:
            lines.append(
                f'If you always predicted the majority class ({_pct(majority)} correct by chance), '
                f'you would already be right that often without learning features.'
            )
    return lines


def _regression_metric_extra(
    plot_type: str,
    primary_split: str,
    row: Dict[str, Any],
    values: Dict[str, float],
) -> List[str]:
    lines = ['', 'Companion regression metrics:']
    bits = []
    for base in ('MAE', 'RMSE', 'R²', 'MAPE'):
        v = _find_metric_value(row, base, primary_split)
        if v is not None:
            bits.append(f'{base}={v:.2f}')
    if bits:
        lines.append('; '.join(bits) + '.')
    mae = _find_metric_value(row, 'MAE', primary_split)
    rmse = _find_metric_value(row, 'RMSE', primary_split)
    if mae is not None and rmse is not None and mae > 0:
        ratio = rmse / mae
        lines.append(f'RMSE/MAE ≈ {ratio:.2f}.')
        if ratio > 1.5:
            lines.append(
                'RMSE much larger than MAE suggests occasional large outliers/errors dominate loss.'
            )
        else:
            lines.append('RMSE and MAE are relatively aligned — errors look fairly homogeneous.')
    if plot_type in ('mae', 'rmse') and 'train' in values and 'test' in values:
        inflate = values['test'] / values['train'] if values['train'] > 1e-12 else float('nan')
        if np.isfinite(inflate):
            lines.append(f'Test error is ≈{inflate:.2f}× Train error.')
    return lines if len(lines) > 2 else []


def _clustering_metric_extra(row: Dict[str, Any]) -> List[str]:
    lines = ['', 'All internal indices on this combination:']
    for base in (
        'Silhouette Score', 'Calinski-Harabasz Index', 'Davies-Bouldin Index',
    ):
        v = _to_float(row.get(base))
        if v is not None:
            lines.append(f'  {base} = {v:.2f}')
    n_clusters = row.get('n_clusters') or row.get('N Clusters')
    if n_clusters is not None:
        lines.append(f'Reported clusters: {n_clusters}.')
    sil = _to_float(row.get('Silhouette Score'))
    db = _to_float(row.get('Davies-Bouldin Index'))
    if sil is not None and db is not None:
        if sil >= 0.45 and db <= 1.0:
            lines.append('Indices jointly suggest a reasonably compact/separated partition.')
        elif sil < 0.25 or (db is not None and db > 2.0):
            lines.append(
                'Indices jointly look weak — inspect embeddings before accepting cluster labels.'
            )
    return lines if len(lines) > 2 else []


def _survival_metric_extra(
    primary_split: str, row: Dict[str, Any], values: Dict[str, float],
) -> List[str]:
    lines = ['', 'Survival discrimination detail:']
    for base in ('C-index', 'Harrell C-index', 'Uno C-index'):
        v = _find_metric_value(row, base, primary_split)
        if v is not None:
            lines.append(
                f'{base} ({SPLIT_LABELS.get(primary_split, primary_split)}) = '
                f'{_pct(v)} ({v:.2f}).'
            )
    ibs = _find_metric_value(row, 'Integrated Brier Score', primary_split)
    if ibs is None:
        ibs = _to_float(row.get(f'Integrated Brier Score | {primary_split.capitalize()}'))
    if ibs is not None:
        lines.append(
            f'Integrated Brier Score ≈ {ibs:.2f} (lower is better for calibration/overall accuracy).'
        )
    if 'train' in values and primary_split in ('test', 'external'):
        gap = values['train'] - values[primary_split]
        lines.append(
            f'Train−{SPLIT_LABELS[primary_split]} C-index gap = {gap:.2f} '
            + ('(overfit signal).' if gap > 0.05 else '(stable).')
        )
    return lines if len(lines) > 2 else []


def _practical_reading(
    mode: str,
    plot_type: str,
    primary: float,
    primary_split: str,
    values: Dict[str, float],
    dataset_context: Dict[str, Any],
    row: Dict[str, Any],
) -> List[str]:
    split_lbl = SPLIT_LABELS.get(primary_split, primary_split)
    lines: List[str] = []
    if mode == 'classification':
        if plot_type == 'accuracy':
            lines.append(
                f'Out of 100 new cases like {split_lbl}, expect roughly '
                f'{primary * 100:.0f} correct and {(1 - primary) * 100:.0f} wrong with this pipeline.'
            )
            majority = _to_float(dataset_context.get('majority_class_fraction'))
            if majority is not None:
                lines.append(
                    f'A majority-class guess would get ≈{majority * 100:.0f}/100 right; '
                    f'this model gains ≈{(primary - majority) * 100:.2f} extra correct cases per 100.'
                )
        elif plot_type in ('sensitivity', 'recall'):
            lines.append(
                f'Among 100 true positives on {split_lbl}, about {primary * 100:.0f} are detected '
                f'and {(1 - primary) * 100:.0f} are missed.'
            )
        elif plot_type == 'specificity':
            lines.append(
                f'Among 100 true negatives on {split_lbl}, about {primary * 100:.0f} are correctly '
                f'cleared and {(1 - primary) * 100:.0f} become false alarms.'
            )
        elif plot_type == 'npv':
            lines.append(
                f'Among 100 negative predictions on {split_lbl}, about {primary * 100:.0f} are true '
                f'negatives and {(1 - primary) * 100:.0f} are missed positives.'
            )
        elif plot_type == 'precision':
            lines.append(
                f'Among 100 positive predictions on {split_lbl}, about {primary * 100:.0f} are true '
                f'positives and {(1 - primary) * 100:.0f} are false positives.'
            )
        elif plot_type == 'roc_auc':
            lines.append(
                f'AUC={primary:.2f} means that for a random positive/negative pair, the model '
                f'ranks the positive higher about {primary * 100:.2f}% of the time.'
            )
        elif plot_type == 'f1':
            lines.append(
                f'F1={_pct(primary)} is the harmonic mean of Precision (PPV) and Recall (Sensitivity) on {split_lbl}; '
                'low F1 means at least one of those two is weak.'
            )
        elif plot_type == 'mcc':
            lines.append(
                f'MCC={primary:.2f}: values near 0 are chance-like; values toward +1 are consistently good '
                'across the confusion matrix.'
            )
    elif mode == 'regression':
        lines.append(
            f'On {split_lbl}, {plot_type.upper()}={primary:.2f} in outcome units '
            '(or fraction for R²/MAPE). Ask whether that magnitude is tolerable clinically/operationally.'
        )
    elif mode == 'clustering':
        lines.append(
            f'{plot_type}={primary:.2f}. Use this with embedding plots; a single index alone '
            'should not decide cluster validity.'
        )
    else:
        lines.append(
            f'C-index={primary:.2f} on {split_lbl}: chance is 0.50. '
            f'Roughly {(primary - 0.5) * 200:.2f} percentage points of ranking advantage over chance.'
        )
    if not lines:
        lines.append('See Numbers and Interpretation sections above for this selection.')
    return lines


def _metric_key_insights(
    *,
    mode: str,
    plot_type: str,
    values: Dict[str, float],
    primary_split: str,
    row: Dict[str, Any],
    all_rows: Sequence[Dict[str, Any]],
    dataset_context: Dict[str, Any],
) -> List[str]:
    """Top decision-grade findings only (max 4)."""
    insights: List[str] = []

    primary = values.get(primary_split)
    if primary is not None:
        if mode == 'classification' and plot_type == 'accuracy':
            majority = _to_float(dataset_context.get('majority_class_fraction'))
            if majority is not None:
                lift = primary - majority
                tag = 'worse than baseline' if lift < 0 else ('weak' if lift < 0.05 else 'meaningful')
                insights.append(
                    f'Accuracy is {_lift_text(lift)} the majority baseline'
                    f'{_majority_source(dataset_context)} ({tag}).'
                )
            err = 1.0 - primary
            insights.append(
                f'Expected error rate on {SPLIT_LABELS.get(primary_split, primary_split)}: {_pct(err)}.'
            )
        elif mode == 'regression' and plot_type == 'r2':
            if primary < 0:
                insights.append('R² is negative: model is worse than predicting the mean target.')
            elif primary >= 0.7:
                insights.append('R² indicates strong explanatory power on the selected split.')
        elif mode == 'survival':
            insights.append(
                f'C-index advantage over chance: {(primary - 0.5) * 200:.2f} percentage points.'
            )
        elif mode == 'clustering' and plot_type == 'silhouette':
            if primary < 0.25:
                insights.append('Silhouette indicates weak cluster separation (high overlap risk).')
            elif primary >= 0.5:
                insights.append('Silhouette indicates fairly clear cluster structure.')

    if 'train' in values and primary_split in ('test', 'external'):
        train, test = values['train'], values[primary_split]
        held_lbl = SPLIT_LABELS[primary_split]
        if METRIC_HIGHER_IS_BETTER.get(plot_type, True):
            gap = train - test
            if gap > 0.15:
                insights.append(f'Large Train→{held_lbl} drop ({_pct(gap)}): high overfitting risk.')
            elif gap > 0.08:
                insights.append(f'Moderate Train→{held_lbl} drop ({_pct(gap)}): monitor generalization.')
        else:
            if train > 1e-12:
                inflate = test / train
                if inflate > 1.5:
                    insights.append(f'{held_lbl} error is {inflate:.2f}x Train: likely overfit or shift.')

    if 'test' in values and 'external' in values:
        test, ext = values['test'], values['external']
        if METRIC_HIGHER_IS_BETTER.get(plot_type, True):
            diff = test - ext
            if diff > 0.1:
                insights.append(
                    'External performance is materially below Test: deployment risk from dataset shift.'
                )
        else:
            if ext > test * 1.15 and ext > test + 0.5:
                insights.append(
                    'External error is notably higher than Test: out-of-sample robustness is weak.'
                )

    base = None
    if mode == 'classification':
        base = CLASSIFICATION_METRIC_BASES.get(plot_type, 'Accuracy')
    elif mode == 'regression':
        base = REGRESSION_METRIC_BASES.get(plot_type, 'R²')
    elif mode == 'clustering':
        base = CLUSTERING_METRIC_BASES.get(plot_type, 'Silhouette Score')
    elif mode == 'survival':
        base = 'C-index'

    if base and all_rows and primary is not None and primary_split != 'all':
        higher = METRIC_HIGHER_IS_BETTER.get(plot_type, True)
        rank = peer_rank(
            all_rows, base, primary_split, primary, higher_is_better=higher,
            magnitude=plot_type == 'mean_residual_bias',
        )
        if rank is None and mode == 'survival':
            rank = peer_rank(
                all_rows, 'Harrell C-index', primary_split, primary, higher_is_better=True,
            )
        if rank:
            r, n = rank
            if r <= max(1, n // 5):
                insights.append(f'Ranks in top tier among peers ({r}/{n}) on the selected split.')
            elif r > int(0.7 * n):
                insights.append(
                    f'Ranks in lower tier among peers ({r}/{n}); stronger alternatives likely exist.'
                )

    out: List[str] = []
    seen = set()
    for item in insights:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out[:4]


def _row_has_split_data(row: Dict[str, Any], split: str) -> bool:
    """Check whether the CSV row appears to contain any data for the split."""
    split_cap = split.capitalize()
    split_low = split.lower()
    for key, value in row.items():
        key_s = str(key)
        key_l = key_s.lower()
        if (
            f' {split_cap}' in key_s
            or f'| {split_cap}' in key_s
            or key_l.endswith(f'_{split_low}')
            or key_l.endswith(f' {split_low}')
        ):
            if _to_float(value) is not None:
                return True
            # Keep non-numeric arrays/lists as present data.
            if isinstance(value, (list, tuple, np.ndarray)) and len(value) > 0:
                return True
    return False


def _split_available_for_plot(
    *,
    mode: str,
    plot_type: str,
    kind: str,
    split: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
) -> bool:
    """Return True if the requested split has data for this plot family."""
    # Metrics: verify expected metric columns first.
    if kind == 'metric' or plot_type in CLASSIFICATION_METRIC_BASES:
        base = CLASSIFICATION_METRIC_BASES.get(plot_type)
        return _find_metric_value(row, base, split) is not None if base else _row_has_split_data(row, split)
    if plot_type in REGRESSION_METRIC_BASES:
        base = REGRESSION_METRIC_BASES.get(plot_type)
        return _find_metric_value(row, base, split) is not None if base else _row_has_split_data(row, split)
    if plot_type in CLUSTERING_METRIC_BASES:
        # Clustering usually has unsplit metrics.
        base = CLUSTERING_METRIC_BASES.get(plot_type)
        return _to_float(row.get(base)) is not None if base else True
    if mode == 'survival' and kind == 'metric':
        return (
            _find_metric_value(row, 'C-index', split) is not None
            or _find_metric_value(row, 'Harrell C-index', split) is not None
        )

    if plot_type == 'confusion_matrix':
        matrices = plot_payload.get('matrices') or {}
        if split in matrices:
            return True
        return _find_metric_value(row, 'Accuracy', split) is not None
    if plot_type == 'roc_curve':
        aucs = plot_payload.get('aucs') or {}
        return split in aucs or (_find_metric_value(row, 'ROC-AUC', split) is not None)
    if plot_type == 'precision_recall':
        return (
            _find_metric_value(row, 'Precision', split) is not None
            and _find_metric_value(row, 'Recall', split) is not None
        ) or (_find_metric_value(row, 'F1-score', split) is not None)

    # Fallback: any split-bearing data in row
    return _row_has_split_data(row, split)


def _missing_requested_splits(
    *,
    mode: str,
    plot_type: str,
    kind: str,
    split_key: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
) -> List[str]:
    # Clustering fits on the full dataset, so never request train/test/external splits.
    if (mode or '').lower() == 'clustering':
        return []
    requested = splits_from_key(split_key)
    missing: List[str] = []
    for split in requested:
        if not _split_available_for_plot(
            mode=mode,
            plot_type=plot_type,
            kind=kind,
            split=split,
            row=row,
            plot_payload=plot_payload,
        ):
            missing.append(split)
    return missing


def _next_checks(
    mode: str,
    plot_type: str,
    values: Dict[str, float],
    row: Dict[str, Any],
) -> List[str]:
    lines = ['Suggested next checks:']
    focus = held_out_focus_split(list(values))
    focus_lbl = SPLIT_LABELS.get(focus, focus)
    if mode == 'classification':
        if plot_type != 'confusion_matrix':
            lines.append('• Open Confusion Matrix for the same combination to see which classes are confused.')
        if plot_type not in ('roc_curve', 'roc_auc'):
            lines.append('• Compare ROC-AUC to see if ranking quality is stronger than the threshold metric.')
        if focus != 'train' and 'train' in values and values['train'] - values[focus] > 0.1:
            lines.append(
                f'• Prefer another combination with a smaller Train–{focus_lbl} gap, or reduce model complexity.'
            )
        rec = _find_metric_value(row, 'Recall', focus)
        if rec is not None and rec < 0.6:
            lines.append(
                f'• Recall (Sensitivity) is low on {focus_lbl}; inspect if false negatives are acceptable.'
            )
    elif mode == 'regression':
        lines.append('• Review Residuals vs Predicted, for bias or funnel-shaped variance.')
        lines.append('• Compare MAE/RMSE/R² for the same combination before selecting a winner.')
    elif mode == 'clustering':
        lines.append('• Inspect PCA/t-SNE/UMAP and silhouette knife plots for the same combination.')
        lines.append('• Re-run with nearby k / alternate algorithms if indices are weak.')
    else:
        lines.append('• Check calibration and risk-group KM plots, not only C-index.')
        lines.append(f'• Confirm Train vs {focus_lbl} discrimination does not collapse.')
    if mode != 'clustering':
        lines.append(
            '• If Bootstrap CIs were enabled, this text uses the point estimate; '
            'metric-chart whiskers are 95% percentile eval-set intervals (no refit).'
        )
    return lines


def _external_commentary(
    test: float, external: float, *, higher: bool, scale_01: bool,
) -> List[str]:
    t_txt = _pct(test) if scale_01 and 0 <= test <= 1 else f'{test:.2f}'
    e_txt = _pct(external) if scale_01 and 0 <= external <= 1 else f'{external:.2f}'
    if higher:
        diff = test - external
        if diff > 0.1:
            return [
                f'External ({e_txt}) is clearly below Test ({t_txt}). '
                'Suspect distribution shift; do not rely on Test alone for deployment claims.'
            ]
        if abs(diff) <= 0.05:
            return [
                'External performance is close to Test, strengthening claims that the model '
                'generalizes outside the original hold-out set.'
            ]
        return [f'External ({e_txt}) differs from Test ({t_txt}); review cohort differences.']
    if external > test * 1.15 and external > test + 0.5:
        return [
            f'External error ({external:.2f}) is higher than Test ({test:.2f})—'
            'possible shift or harder external data.'
        ]
    return [f'External error ({external:.2f}) vs Test ({test:.2f}).']


def _interpret_classification_metric(
    plot_type: str,
    base: str,
    primary: float,
    primary_split: str,
    dataset_context: Dict[str, Any],
    row: Dict[str, Any],
) -> List[str]:
    lines: List[str] = []
    split_lbl = SPLIT_LABELS.get(primary_split, primary_split)
    n_classes = int(dataset_context.get('n_classes') or 0) or None
    majority = _to_float(dataset_context.get('majority_class_fraction'))
    is_binary = bool(dataset_context.get('is_binary', True))

    if plot_type == 'accuracy':
        chance = 0.5 if is_binary or not n_classes else 1.0 / max(n_classes, 2)
        baseline = majority if majority is not None else chance
        lines.append(
            f'Accuracy on {split_lbl} is {_pct(primary)}. '
            f'That is a {_level_band_01(primary)} result on a 0–100% correct classification scale.'
        )
        lift = primary - baseline
        lines.append(
            f'A naive baseline (majority class / chance) is about {_pct(baseline)}'
            f'{_majority_source(dataset_context) if majority is not None else ""}. '
            f'Your model is {_lift_text(lift)} that baseline'
            + (
                ' — worse than always predicting the majority class.'
                if lift < 0
                else ' — only a small lift, so discriminative value may be limited.'
                if lift < 0.05
                else ' — a meaningful lift over guessing the majority class.'
                if lift >= 0.10
                else '.'
            )
        )
        if majority is not None and majority >= 0.7 and primary < majority + 0.02:
            lines.append(
                'Warning: the dataset looks imbalanced. Accuracy near the majority rate can look '
                'acceptable while minority classes are poorly detected — check Recall (Sensitivity) '
                'and the confusion matrix.'
            )
    elif plot_type == 'roc_auc':
        lines.append(
            f'ROC-AUC on {split_lbl} is {_pct(primary)} ({primary:.2f}). '
            '0.5 is random ranking; 1.0 is perfect separation of classes by score.'
        )
        lines.append(
            f'Discrimination is {_level_band_01(primary)} for ranking positives above negatives.'
        )
        if primary < 0.6:
            lines.append(
                'With AUC this low, predicted scores barely order risk better than chance; '
                'threshold-based decisions will be unstable.'
            )
    elif plot_type in ('sensitivity', 'recall'):
        lines.append(
            f'{_classification_metric_label(base)} on {split_lbl} is {_pct(primary)}. '
            'This is the share of actual positives correctly found (true positive rate). '
            'Recall and Sensitivity are the same number.'
        )
        if primary < 0.6:
            lines.append(
                'Many positives are being missed. If false negatives are costly, '
                'this combination is risky even if Accuracy looks fine.'
            )
        elif primary >= 0.85:
            lines.append('Most positives are recovered — useful when missing a positive case is costly.')
    elif plot_type == 'specificity':
        lines.append(
            f'Specificity on {split_lbl} is {_pct(primary)}. '
            'This is the share of actual negatives correctly ruled out.'
        )
        if primary < 0.6:
            lines.append('Many negatives are flagged as positive (false alarms).')
    elif plot_type == 'npv':
        lines.append(
            f'Negative Predictive Value (NPV) on {split_lbl} is {_pct(primary)}. '
            'Of cases predicted negative, this fraction are truly negative.'
        )
        if primary < 0.5:
            lines.append('Fewer than half of negative predictions are correct — many positives are being missed among the negatives.')
    elif plot_type == 'precision':
        lines.append(
            f'Precision (PPV) on {split_lbl} is {_pct(primary)}. '
            'Of cases predicted positive, this fraction are truly positive.'
        )
        if primary < 0.5:
            lines.append('Fewer than half of positive predictions are correct — high false-positive burden.')
    elif plot_type == 'f1':
        lines.append(
            f'F1-score on {split_lbl} is {_pct(primary)}. '
            'F1 balances Precision (PPV) and Recall (Sensitivity); prefer it over Accuracy under class imbalance.'
        )
        lines.append(f'Harmonic precision–recall trade-off looks {_level_band_01(primary)}.')
    elif plot_type == 'mcc':
        lines.append(
            f'MCC on {split_lbl} is {primary:.2f} (range −1 to +1; 0 ≈ random). '
            'MCC summarizes the whole confusion matrix with class balance in mind.'
        )
        if primary < 0.2:
            lines.append('MCC near zero means predictions are barely better than chance overall.')
        elif primary >= 0.5:
            lines.append('MCC >= 0.5 indicates solid quality across classes.')
    else:
        lines.append(f'{base} on {split_lbl} = {_pct(primary)}.')

    related_bits = []
    seen_bases = {CLASSIFICATION_METRIC_BASES.get(plot_type)}
    for other_type, other_base in CLASSIFICATION_METRIC_BASES.items():
        if other_type == plot_type or other_base in seen_bases:
            continue
        if other_type not in ('accuracy', 'f1', 'recall', 'specificity', 'npv', 'roc_auc', 'mcc', 'precision'):
            continue
        seen_bases.add(other_base)
        v = _find_metric_value(row, other_base, primary_split)
        if v is not None:
            label = _classification_metric_label(other_base)
            related_bits.append(
                f'{label}={_pct(v) if other_type != "mcc" else f"{v:.2f}"}'
            )
    if related_bits:
        lines.append('Same split, related metrics: ' + '; '.join(related_bits[:5]) + '.')
    return lines


def _interpret_regression_metric(
    plot_type: str,
    base: str,
    primary: float,
    primary_split: str,
    values: Dict[str, float],
) -> List[str]:
    split_lbl = SPLIT_LABELS.get(primary_split, primary_split)
    lines = [f'{base} on {split_lbl} = {primary:.2f}.']
    if plot_type == 'r2':
        lines.append(
            'R² is the fraction of target variance explained (1 = perfect, 0 = mean predictor, '
            'negative = worse than predicting the mean).'
        )
        if primary < 0:
            lines.append('Negative R² means the model is worse than a constant-mean baseline on this split.')
        elif primary < 0.3:
            lines.append('Low R²: little of the outcome variation is captured.')
        elif primary >= 0.7:
            lines.append('Strong R²: a large share of variance is explained on this split.')
    elif plot_type in ('mae', 'rmse'):
        lines.append(
            f'Lower {base} is better. Compare Train vs Test gaps and whether the error size '
            'is acceptable for your outcome units.'
        )
        if 'train' in values and primary_split in ('test', 'external') and \
                values[primary_split] > values['train'] * 1.5:
            lines.append(f'{split_lbl} error is much larger than Train — likely overfitting.')
    elif plot_type == 'mape':
        lines.append('MAPE is relative absolute error (%). Large MAPE often means unstable predictions near small targets.')
    return lines


def _interpret_clustering_metric(plot_type: str, base: str, primary: float) -> List[str]:
    lines = [f'{base} = {primary:.2f}.']
    if plot_type == 'silhouette':
        lines.append(
            'Silhouette near 1 = dense, well-separated clusters; near 0 = overlapping; '
            'negative = many points closer to other clusters.'
        )
        if primary < 0.25:
            lines.append('Structure looks weak — clusters may be poorly separated.')
        elif primary >= 0.5:
            lines.append('Cluster separation looks reasonably clear by silhouette.')
    elif plot_type == 'calinski_harabasz':
        lines.append('Higher Calinski–Harabasz usually means denser, better-separated clusters.')
    elif plot_type == 'davies_bouldin':
        lines.append('Lower Davies–Bouldin is better (less overlap / better compactness).')
    return lines


def _interpret_cindex(
    primary: float, primary_split: str, values: Dict[str, float],
) -> List[str]:
    split_lbl = SPLIT_LABELS.get(primary_split, primary_split)
    lines = [
        f'C-index on {split_lbl} is {_pct(primary)} ({primary:.2f}). '
        '0.5 ≈ random risk ranking; 1.0 ≈ perfect ordering of event times by risk.'
    ]
    lines.append(f'Discrimination looks {_level_band_01(primary)} for this split.')
    if primary < 0.55:
        lines.append('Barely above chance — limited clinical ranking value as configured.')
    if 'train' in values and primary_split in ('test', 'external'):
        lines.append(
            f'Train C-index {_pct(values["train"])} vs {split_lbl} {_pct(values[primary_split])}.'
        )
    return lines


def _actionable_takeaways(
    mode: str,
    plot_type: str,
    values: Dict[str, float],
    dataset_context: Dict[str, Any],
) -> List[str]:
    lines: List[str] = []
    focus = held_out_focus_split(list(values))
    focus_lbl = SPLIT_LABELS.get(focus, focus)
    if mode == 'classification':
        test = values.get(focus) if focus != 'train' else None
        train = values.get('train')
        if plot_type == 'accuracy' and test is not None:
            if test < 0.6:
                lines.append(
                    'Treat this combination as a weak classifier on the hold-out set; '
                    'inspect Recall (Sensitivity)/Specificity and the confusion matrix before selecting it.'
                )
            elif train is not None and train - test > 0.15:
                lines.append(
                    f'Prefer combinations with higher {focus_lbl} Accuracy and a smaller Train–{focus_lbl} gap, '
                    'or simplify the model / strengthen regularization.'
                )
            else:
                lines.append(
                    'You can use this Accuracy as evidence of useful predictive performance on the '
                    'selected split; still validate with F1/MCC and error types in the CM.'
                )
        elif plot_type in ('sensitivity', 'recall') and test is not None and test < 0.7:
            lines.append(
                'If your goal is catching positives, change Decision Threshold and re-run search, or prefer another combination '
                'with higher Recall (Sensitivity) even if Accuracy drops slightly.'
            )
        else:
            lines.append(
                'Use the numbers above to decide whether this combination meets your decision '
                'criteria; cross-check companion metrics before deployment.'
            )
    elif mode == 'regression':
        lines.append(
            'Judge whether error magnitude (in outcome units) is acceptable for your use case, '
            f'and prefer combinations with strong {focus_lbl} R² and small Train–{focus_lbl} degradation.'
        )
    elif mode == 'clustering':
        lines.append(
            'Prefer configurations with higher Silhouette / Calinski–Harabasz and lower '
            'Davies–Bouldin, then confirm structure visually in embedding plots.'
        )
    else:
        lines.append(
            f'Prefer combinations with higher {focus_lbl} C-index and stable Train–{focus_lbl} discrimination; '
            'review calibration if absolute risk estimates matter.'
        )
    if dataset_context.get('majority_class_fraction') is not None and mode == 'classification':
        lines.append(
            'Because class balance is known, always compare Accuracy against the majority baseline '
            'before calling a result “good”.'
        )
    return lines or ['Review the numeric levels and split gap comments above.']


def _analyze_confusion_matrix(
    *,
    split_key: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
    dataset_context: Dict[str, Any],
) -> str:
    lines = ['--- Confusion matrix analysis ---']
    matrices = plot_payload.get('matrices') or {}
    if not matrices:
        # try single cm
        cm = plot_payload.get('cm')
        if cm is not None:
            matrices = {splits_from_key(split_key)[0]: cm}

    if not matrices:
        lines.append(
            'Matrix data not available for analysis. Showing metric context from Results when present.'
        )
        for split in splits_from_key(split_key):
            acc = _find_metric_value(row, 'Accuracy', split)
            rec = _find_metric_value(row, 'Recall', split)
            spec = _find_metric_value(row, 'Specificity', split)
            npv = _find_metric_value(row, 'NPV', split)
            bits = []
            if acc is not None:
                bits.append(f'Accuracy={_pct(acc)}')
            if rec is not None:
                bits.append(f'Recall (Sensitivity)={_pct(rec)}')
            if spec is not None:
                bits.append(f'Specificity={_pct(spec)}')
            if npv is not None:
                bits.append(f'NPV={_pct(npv)}')
            if bits:
                lines.append(f'{SPLIT_LABELS.get(split, split)}: ' + ', '.join(bits))
        return '\n'.join(lines)

    labels = (
        plot_payload.get('labels')
        or plot_payload.get('class_names')
        or dataset_context.get('class_labels')
        or []
    )
    for split, cm in matrices.items():
        arr = np.asarray(cm, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            continue
        total = float(arr.sum())
        correct = float(np.trace(arr))
        acc = correct / total if total > 0 else float('nan')
        lines.append('')
        lines.append(f'{SPLIT_LABELS.get(split, split)} matrix ({int(total)} samples):')
        lines.append(
            f'  Overall accuracy from CM = {_pct(acc)} '
            f'({int(correct)}/{int(total)} correct; {int(total - correct)} errors, '
            f'{100 * (total - correct) / total:.2f}%).'
        )
        supports = arr.sum(axis=1)
        if supports.min() > 0 and supports.max() / max(supports.min(), 1e-12) >= 3:
            lines.append(
                '  Class supports look imbalanced — Accuracy can over-represent the majority class.'
            )

        f1_parts = []
        for i in range(arr.shape[0]):
            name = str(labels[i]) if i < len(labels) else f'Class {i}'
            support = float(arr[i, :].sum())
            pred_sum = float(arr[:, i].sum())
            tp = float(arr[i, i])
            recall = tp / support if support > 0 else float('nan')
            precision = tp / pred_sum if pred_sum > 0 else float('nan')
            if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0:
                f1 = 2 * precision * recall / (precision + recall)
                f1_txt = _pct(f1)
            else:
                f1_txt = 'n/a'
            f1_parts.append(f'{name}:{f1_txt}')
        if f1_parts:
            lines.append('  F1=' + ', '.join(f1_parts) + '.')

        # Binary TN/FP/FN/TP breakdown when 2x2
        if arr.shape == (2, 2):
            tn, fp, fn, tp = float(arr[0, 0]), float(arr[0, 1]), float(arr[1, 0]), float(arr[1, 1])
            lines.append(
                f'  Binary counts: TN={int(tn)}, FP={int(fp)}, FN={int(fn)}, TP={int(tp)}.'
            )
            lines.append(
                f'  False-positive rate≈{_pct(fp / (fp + tn) if (fp + tn) else float("nan"))}; '
                f'false-negative rate≈{_pct(fn / (fn + tp) if (fn + tp) else float("nan"))}.'
            )

        # Top confusions
        off = arr.copy()
        np.fill_diagonal(off, 0)
        if off.max() > 0:
            flat = off.ravel()
            order = np.argsort(-flat)
            lines.append('  Top confusions (true → predicted):')
            shown = 0
            for idx in order:
                count = float(flat[idx])
                if count <= 0 or shown >= 3:
                    break
                ti, pj = divmod(int(idx), off.shape[1])
                t_name = str(labels[ti]) if ti < len(labels) else f'Class {ti}'
                p_name = str(labels[pj]) if pj < len(labels) else f'Class {pj}'
                lines.append(
                    f'    {shown + 1}) {t_name} → {p_name}: {int(count)} cases '
                    f'({100 * count / total:.2f}% of samples).'
                )
                shown += 1
            lines.append(
                '  If the #1 confusion is clinically costly, prioritize pipelines that reduce that cell '
                'even when overall Accuracy is similar.'
            )
        else:
            lines.append('  No off-diagonal errors — perfect classification on this split.')

    return '\n'.join(lines)


def _analyze_roc(
    *,
    split_key: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
) -> str:
    lines = ['--- ROC curve analysis ---']
    aucs = plot_payload.get('aucs') or {}
    if not aucs:
        for split in splits_from_key(split_key):
            v = _find_metric_value(row, 'ROC-AUC', split)
            if v is not None:
                aucs[split] = v
    if not aucs:
        return '--- ROC curve analysis ---\nAUC values not found for the selected splits.'

    for split, auc in aucs.items():
        auc = float(auc)
        label = SPLIT_LABELS.get(split, split)
        lines.append(
            f'{label} AUC = {_pct(auc)} ({auc:.2f}) → {_level_band_01(auc)} ranking.'
        )
        lines.append(
            f'  Practical meaning: for a random positive vs negative pair, the model ranks the '
            f'positive higher ≈{auc * 100:.2f}% of the time (50% = chance).'
        )
        if auc < 0.6:
            lines.append(
                f'  Near-random on {label}: little separation possible from threshold changes.'
            )
        elif auc < 0.8:
            lines.append(
                f'  Usable but modest ranking on {label}: validate with PR/CM for your operating point.'
            )
        else:
            lines.append(
                f'  Strong ranking on {label}: many thresholds separate classes well.'
            )

    if 'train' in aucs and 'test' in aucs:
        gap = float(aucs['train']) - float(aucs['test'])
        lines.append(
            f'Train AUC={float(aucs["train"]):.2f}, Test AUC={float(aucs["test"]):.2f}, gap={gap:.2f}.'
        )
        if gap > 0.1:
            lines.append(
                'Train AUC exceeds Test substantially — the Train curve overstates deployable discrimination.'
            )
        else:
            lines.append('Train and Test AUCs are relatively aligned.')

    lines.append(
        'What you can conclude: ROC tells ranking quality independent of a single threshold; '
        'pair it with PR / CM when class imbalance or a specific operating point matters.'
    )
    return '\n'.join(lines)


def _analyze_pr(
    *,
    split_key: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
) -> str:
    lines = ['--- Precision–Recall analysis ---']
    splits = splits_from_key(split_key)
    focus = held_out_focus_split(splits)
    label = SPLIT_LABELS.get(focus, focus)

    prec = _find_metric_value(row, 'Precision', focus)
    rec = _find_metric_value(row, 'Recall', focus)
    f1 = _find_metric_value(row, 'F1-score', focus)

    bits = []
    if prec is not None:
        bits.append(f'Precision (PPV)={_pct(prec)}')
    if rec is not None:
        bits.append(f'Recall (Sensitivity)={_pct(rec)}')
    if f1 is not None:
        bits.append(f'F1={_pct(f1)}')
    if bits:
        lines.append('Focus: ' + ', '.join(bits) + f' on {label}.')

    avg_precision = plot_payload.get('average_precision')
    if avg_precision is not None:
        lines.append(f'Average precision ≈ {float(avg_precision):.2f}.')

    if prec is not None and rec is not None:
        if prec < 0.5 and rec >= 0.7:
            lines.append(
                'High Recall (Sensitivity) with low Precision (PPV): you catch many positives but with many false alarms.'
            )
        elif prec >= 0.7 and rec < 0.5:
            lines.append(
                'High Precision (PPV) with low Recall (Sensitivity): predicted positives are reliable but many true positives are missed.'
            )
        elif f1 is not None:
            lines.append(f'F1={_pct(f1)} summarizes the current precision–recall trade-off.')

    lines.append(
        'What you can conclude: under rare positives, PR is more trustworthy than ROC alone for '
        'judging practical positive predictions.'
    )
    return '\n'.join(lines)


def _analyze_separation(*, split_key: str, plot_payload: Dict[str, Any]) -> str:
    lines = ['--- Class probability separation ---']
    stats = plot_payload.get('separation_stats') or {}
    if not stats:
        lines.append(
            'Detailed separation statistics were not available. Visually, well-separated class '
            'probability peaks mean the classifier assigns distinct score ranges to each class; '
            'heavy overlap means thresholds will struggle.'
        )
        return '\n'.join(lines)
    for split, info in stats.items():
        lines.append(f'{SPLIT_LABELS.get(split, split)}: {info}')
    lines.append(
        'What you can conclude: clearer separation supports more stable operating thresholds.'
    )
    return '\n'.join(lines)


def _analyze_decision_curve(*, split_key: str, plot_payload: Dict[str, Any]) -> str:
    lines = ['--- Decision curve analysis ---']
    payload = plot_payload.get('decision_curve') or plot_payload
    threshold = payload.get('threshold') if isinstance(payload, dict) else None
    nb_model = payload.get('nb_model') if isinstance(payload, dict) else None
    nb_all = payload.get('nb_all') if isinstance(payload, dict) else None
    if threshold is None or nb_model is None:
        lines.append(
            'Decision-curve arrays were not in the analyzer payload. On the plot, the '
            'highest line is the preferred strategy at that threshold probability. '
            'Prefer the test (or external) split; training net benefit can look optimistic.'
        )
        lines.append(f'Selected split key: {split_key}.')
        return '\n'.join(lines)
    t = np.asarray(threshold, dtype=float).ravel()
    model = np.asarray(nb_model, dtype=float).ravel()
    treat_all = np.asarray(nb_all if nb_all is not None else [], dtype=float).ravel()
    if t.size and model.size == t.size:
        mid = np.argmin(np.abs(t - 0.20))
        lines.append(
            f'At a 20% threshold (nearest cached point {float(t[mid]):.2f}), '
            f'model net benefit ≈ {float(model[mid]):.3f}.'
        )
        if treat_all.size == t.size:
            if float(model[mid]) > float(treat_all[mid]):
                lines.append('At that threshold the model beats treat-all.')
            else:
                lines.append(
                    'At that threshold treat-all is at least as good as the model; '
                    'check a clinically relevant range before using predicted risk to decide.'
                )
    lines.append(
        'How to read it: net benefit of 0.03 at 20% means about 3 extra true cases per 100 '
        'patients versus treating none, without extra unnecessary treatments. Binary tasks only.'
    )
    lines.append(
        'Smooth (toolbar) is a LOWESS redraw only — Off is the raw cached curve; '
        '0.2 / 0.5 / 0.8 increase smoothing. Compare any smoothed line with Off before '
        'interpreting a region; smoothing does not change the stored net-benefit values.'
    )
    lines.append(f'Selected split key: {split_key}.')
    return '\n'.join(lines)


def _analyze_gains_lift(*, split_key: str, plot_payload: Dict[str, Any]) -> str:
    lines = ['--- Cumulative gains & lift ---']
    lift_at = plot_payload.get('lift_at_20')
    if lift_at is not None:
        lines.append(f'Approximate lift at top 20% ≈ {float(lift_at):.2f}× baseline.')
        if float(lift_at) > 1.5:
            lines.append('Strong early lift: ranking concentrates positives in the top scored patients/samples.')
        elif float(lift_at) <= 1.1:
            lines.append('Little early lift: ranking barely beats random selection in the top deciles.')
    else:
        lines.append(
            'Curve payload did not expose a lift summary. Gains above the diagonal mean the model '
            'ranks positives better than random; flat near baseline means weak ranking value.'
        )
    lines.append(
        f'Selected split key: {split_key}. Use this plot to size outreach / review lists '
        '(e.g. how many top-ranked cases to check to capture X% of positives).'
    )
    return '\n'.join(lines)


def _analyze_regression_diagnostic(
    *,
    plot_type: str,
    split_key: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
) -> str:
    lines = [f'--- Regression diagnostic: {plot_type} ---']
    for split in splits_from_key(split_key):
        bits = []
        for base in ('MAE', 'RMSE', 'R²', 'MAPE'):
            v = _find_metric_value(row, base, split)
            if v is not None:
                bits.append(f'{base}={v:.2f}')
        if bits:
            lines.append(f'{SPLIT_LABELS.get(split, split)}: ' + ', '.join(bits))

    residual_mean = _to_float(plot_payload.get('residual_mean'))
    residual_std = _to_float(plot_payload.get('residual_std'))
    if residual_mean is not None:
        lines.append(f'Residual mean ≈ {residual_mean:.2f} (far from 0 ⇒ systematic bias).')
    if residual_std is not None:
        lines.append(f'Residual std ≈ {residual_std:.2f}.')

    if plot_type == 'residuals_vs_predicted':
        lines.append(
            'Look for funnel shapes (heteroscedasticity) or curved patterns (misspecification). '
            'Random scatter around zero is the healthy pattern.'
        )
    elif plot_type == 'residual_distribution_qq':
        lines.append(
            'Points following the fitted normal reference (mean + SD × z) support roughly '
            'normal residuals; S-shapes or heavy tails warn that error assumptions and '
            'prediction intervals may be off. The identity y = x is not the check: x is '
            'standard-normal while y is in residual units.'
        )
    elif plot_type == 'residual_distribution_hist':
        lines.append(
            'A centered, roughly symmetric residual histogram supports unbiased predictions; '
            'skew suggests consistent over- or under-prediction.'
        )
    elif plot_type == 'prediction_error_distribution':
        lines.append(
            'Wide absolute-error tails mean occasional large misses — check whether those sizes are acceptable.'
        )

    lines.append(
        'What you can conclude: pair these diagnostics with Test MAE/RMSE/R² to decide if error '
        'structure (not just average error) is acceptable.'
    )
    return '\n'.join(lines)


def _clustering_metric(row: Dict[str, Any], base: str) -> Optional[float]:
    return _to_float(row.get(base))


def _clustering_n_clusters(row: Dict[str, Any], plot_payload: Optional[Dict[str, Any]] = None) -> Optional[int]:
    for key in ('n_clusters', 'N Clusters', 'n_clusters_found'):
        raw = row.get(key)
        if raw is None and plot_payload:
            raw = plot_payload.get(key)
        val = _to_float(raw)
        if val is not None and np.isfinite(val) and val >= 0:
            return int(round(val))
    return None


def _silhouette_band(sil: float) -> str:
    if sil < 0.20:
        return 'very weak / overlapping'
    if sil < 0.35:
        return 'weak structure'
    if sil < 0.50:
        return 'moderate separation'
    if sil < 0.70:
        return 'clear separation'
    return 'strong separation'


def _davies_band(db: float) -> str:
    if db <= 0.80:
        return 'compact & well separated'
    if db <= 1.20:
        return 'acceptable compactness'
    if db <= 2.00:
        return 'borderline overlap'
    return 'substantial overlap risk'


def _clustering_peer_scores(all_rows: Sequence[Dict[str, Any]], base: str) -> List[float]:
    scores: List[float] = []
    for peer in all_rows:
        v = _clustering_metric(peer, base)
        if v is not None:
            scores.append(v)
    return scores


def _clustering_peer_rank(
    all_rows: Sequence[Dict[str, Any]],
    base: str,
    value: float,
    *,
    higher_is_better: bool = True,
) -> Optional[Tuple[int, int]]:
    scores = _clustering_peer_scores(all_rows, base)
    if not scores:
        return None
    if higher_is_better:
        better = sum(1 for s in scores if s > value + 1e-12)
    else:
        better = sum(1 for s in scores if s < value - 1e-12)
    return better + 1, len(scores)


def _clustering_plot_title(plot_type: str) -> str:
    titles = {
        'pca_cluster_scatter': 'PCA cluster scatter',
        'tsne_cluster_scatter': 't-SNE cluster scatter',
        'umap_cluster_scatter': 'UMAP cluster scatter',
        'elbow_plot': 'Elbow plot (inertia vs k)',
        'calinski_harabasz_plot': 'Calinski–Harabasz vs k',
        'davies_bouldin_plot': 'Davies–Bouldin vs k',
        'kdistance_graph': 'k-distance graph',
        'cluster_sizes': 'Cluster sizes',
        'silhouette_hist': 'Silhouette histogram',
        'silhouette_knife': 'Silhouette knife plot',
        'cluster_profile_heatmap': 'Cluster profile heatmap',
        'parallel_coordinates': 'Parallel coordinates',
        'feature_boxplot': 'Feature box plot',
        'feature_violin': 'Feature violin plot',
    }
    return titles.get(plot_type, plot_type.replace('_', ' '))


def _clustering_compact_metrics(row: Dict[str, Any]) -> List[str]:
    """One short supporting block, not the main analysis."""
    bits: List[str] = []
    sil = _clustering_metric(row, 'Silhouette Score')
    ch = _clustering_metric(row, 'Calinski-Harabasz Index')
    db = _clustering_metric(row, 'Davies-Bouldin Index')
    n_clusters = _clustering_n_clusters(row)
    noise = _clustering_metric(row, 'noise_fraction')
    min_sz = _to_float(row.get('min_cluster_size'))
    max_sz = _to_float(row.get('max_cluster_size'))
    if sil is not None:
        bits.append(f'Silhouette={sil:.2f}')
    if ch is not None:
        bits.append(f'CH={ch:.2f}')
    if db is not None:
        bits.append(f'DB={db:.2f}')
    if n_clusters is not None:
        bits.append(f'k={n_clusters}')
    if noise is not None and noise > 0:
        bits.append(f'noise={noise:.2f}')
    if min_sz is not None and max_sz is not None:
        bits.append(f'sizes {min_sz:.0f}–{max_sz:.0f}')
    if not bits:
        return []
    return ['', 'Supporting metrics (from Final_Results):', '• ' + '; '.join(bits) + '.']


def _clustering_plot_reading(plot_type: str, row: Dict[str, Any]) -> List[str]:
    """Plot-first guide: what it is, how to read the shape, whether it looks good."""
    sil = _clustering_metric(row, 'Silhouette Score')
    ch = _clustering_metric(row, 'Calinski-Harabasz Index')
    db = _clustering_metric(row, 'Davies-Bouldin Index')
    n_clusters = _clustering_n_clusters(row)
    noise = _clustering_metric(row, 'noise_fraction')
    min_sz = _to_float(row.get('min_cluster_size'))
    max_sz = _to_float(row.get('max_cluster_size'))
    model = str(row.get('Clustering Model', '') or '') or 'this model'
    title = _clustering_plot_title(plot_type)

    lines: List[str] = [
        '',
        f'What this plot is ({title}):',
    ]

    # --- scatter family ---
    if plot_type in ('pca_cluster_scatter', 'tsne_cluster_scatter', 'umap_cluster_scatter') or 'scatter' in plot_type:
        which = (
            'PCA' if 'pca' in plot_type else
            ('t-SNE' if 'tsne' in plot_type else
             ('UMAP' if 'umap' in plot_type else '2D embedding'))
        )
        lines.append(
            f'This is a {which} map of every sample, coloured by the cluster label from {model}. '
            'Each point is one observation; colour = assigned group.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Good shape: each colour forms its own compact cloud with little mixing at the borders.'
        )
        lines.append(
            '• Weak shape: colours are interleaved (“rainbow soup”), or one colour wraps around others.'
        )
        lines.append(
            '• Elongated / banana-shaped clouds can still be OK if colours stay pure inside each arc '
            '(especially after nonlinear embeddings).'
        )
        if plot_type == 'pca_cluster_scatter':
            lines.append(
                '• PCA is a linear view — groups that separate on a curve can look overlapped here even when '
                'the clustering is fine. If colours mix on PCA, check t-SNE/UMAP before rejecting the solution.'
            )
        elif plot_type == 'tsne_cluster_scatter':
            lines.append(
                '• t-SNE preserves local neighbourhoods, not global distances. Do not judge “how far” blobs '
                'are from each other — judge whether each blob is colour-pure.'
            )
        elif plot_type == 'umap_cluster_scatter':
            lines.append(
                '• UMAP keeps more global layout than t-SNE. Separated islands with pure colours are a strong '
                'visual win; bridges of mixed colour between islands mean soft boundaries.'
            )
        lines.append('')
        lines.append('Is this pattern good for your pipeline?')
        if sil is not None and sil >= 0.50:
            lines.append(
                f'• Silhouette={sil:.2f} expects clear clouds. If you see clean colour islands, the figure '
                'supports the numeric result — this is a strong visual OK.'
            )
            lines.append(
                '• If colours still mix despite high silhouette, the interesting separation lives in dimensions '
                'PCA/t-SNE/UMAP compressed away — trust knife/profile plots more than this 2D view alone.'
            )
        elif sil is not None and sil < 0.30:
            lines.append(
                f'• Silhouette={sil:.2f} is weak — mixed or fuzzy colouring on this scatter is expected. '
                'Do not force a story from messy clouds; try another k/algorithm.'
            )
        else:
            lines.append(
                '• Aim for colour purity more than pretty spacing. A slightly ugly layout with pure colours '
                'is better than a neat circle of mixed colours.'
            )
        if n_clusters is not None:
            lines.append(
                f'• You should roughly see {n_clusters} colour regions (plus a noise colour if density-based). '
                'Fewer visible blobs than k usually means merged groups in this projection.'
            )

    # --- elbow ---
    elif plot_type == 'elbow_plot':
        lines.append(
            'Inertia (within-cluster sum of squares) from a K-Means scan is plotted against k. '
            'Lower inertia means tighter clusters, but inertia always falls as k grows — so “lower” alone '
            'does not mean “better k”.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Classic good elbow: steep drop for small k, then a clear bend into a flatter slope.'
        )
        lines.append(
            '• Soft elbow / smooth curve: no single k dominates — several k are similarly plausible.'
        )
        lines.append(
            '• Almost linear decline with no bend: the data do not scream a preferred k on inertia alone.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good when the bend sits near a k you can defend domain-wise, and nearby CH/DB plots agree.'
        )
        lines.append(
            '• Not good to pick the far-right smallest inertia — that always “looks best” and over-segments.'
        )
        if n_clusters is not None:
            lines.append(
                f'• Your fitted solution uses k={n_clusters}. Mentally mark that x-value on the curve: '
                'if it sits after the elbow on the flat part, inertia supports it; if it is still on the steep '
                'drop, a larger k might still reduce error a lot.'
            )

    # --- CH vs k ---
    elif plot_type == 'calinski_harabasz_plot':
        lines.append(
            'Calinski–Harabasz (variance ratio) vs k from a K-Means scan. Higher = denser clusters that are '
            'farther apart in a between/within variance sense.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append('• Good shape: a clear peak (or early plateau), then flat or declining CH.')
        lines.append(
            '• Rising forever: higher k keeps improving the ratio — often over-segmentation; stop with domain sense.'
        )
        lines.append(
            '• Noisy / multi-peak: several competing k; prefer the earliest strong peak unless domain needs more groups.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good when the preferred peak is sharp and not an extreme right-edge spike from tiny clusters.'
        )
        if ch is not None and n_clusters is not None:
            lines.append(
                f'• Your pipeline reports CH={ch:.2f} at k={n_clusters}. Ask: does that k sit at/near the '
                'curve’s peak? If the peak is elsewhere, the fitted k may not be the CH-optimal operating point.'
            )
        if sil is not None and sil >= 0.45:
            lines.append(
                f'• Silhouette={sil:.2f} is solid — if CH also peaks near your k, indices and this curve agree.'
            )

    # --- DB vs k ---
    elif plot_type == 'davies_bouldin_plot':
        lines.append(
            'Davies–Bouldin vs k from a K-Means scan. Lower = more compact clusters with less mutual overlap.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append('• Good shape: a clear valley (minimum), then DB rises again.')
        lines.append(
            '• Monotone falling DB: larger k keeps looking “better” — watch for tiny splinter clusters.'
        )
        lines.append(
            '• Flat / wiggly curve: weak guidance — combine with elbow, CH, and silhouette knife.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good when the valley is obvious and not only at an unrealistically large k.'
        )
        if db is not None and n_clusters is not None:
            lines.append(
                f'• Your pipeline reports DB={db:.2f} at k={n_clusters}. '
                f'That DB is {_davies_band(db)}. Check whether k={n_clusters} sits in/near the valley.'
            )
        if db is not None and db > 1.8:
            lines.append(
                '• Current DB is high — expect soft boundaries; do not over-trust labels even if the valley looks neat.'
            )

    # --- k-distance ---
    elif plot_type == 'kdistance_graph':
        lines.append(
            'Points sorted by distance to their k-th nearest neighbour. Used mainly to pick DBSCAN eps '
            'at the “knee” where distances suddenly jump.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Good usable knee: long flat/slow rise, then a sharp upward bend — eps ≈ height at the bend.'
        )
        lines.append(
            '• Smooth exponential rise with no knee: density varies continuously — eps will be a compromise.'
        )
        lines.append(
            '• Very steep early rise: many points are relatively isolated — expect high noise or tiny clusters.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good when the knee is unambiguous; then re-fit and check noise fraction + silhouette on non-noise.'
        )
        if noise is not None:
            lines.append(
                f'• Current noise_fraction={noise:.2f}. If noise is high, your eps is likely too small '
                '(or the data are not density-clusterable); if noise≈0 with merged groups, eps may be too large.'
            )

    # --- sizes ---
    elif plot_type == 'cluster_sizes':
        lines.append(
            'Bar chart of how many points fall in each cluster label (noise shown as its own bar when present).'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append('• Good/healthy: bars are comparable, or uneven for a known rare subtype you can name.')
        lines.append(
            '• Warning shape: one giant bar + several tiny bars — often over-clustering or density leftovers.'
        )
        lines.append(
            '• Near-empty bars: unstable labels; treat those groups as artefacts until profiles prove otherwise.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        if min_sz is not None and max_sz is not None and max_sz > 0:
            ratio = max_sz / max(min_sz, 1.0)
            lines.append(
                f'• Size range {min_sz:.0f}–{max_sz:.0f} (≈{ratio:.2f}×). '
                + (
                    'Extreme imbalance — inspect the tiny bars carefully.'
                    if ratio >= 10
                    else 'Imbalance is moderate — OK if the small groups are meaningful.'
                    if ratio >= 4
                    else 'Sizes look reasonably balanced — good for fair profile comparisons.'
                )
            )
        else:
            lines.append(
                '• Prefer bars large enough to profile. A beautiful colour on 5 points is rarely actionable.'
            )
        if noise is not None and noise > 0.15:
            lines.append(
                f'• Noise bar / fraction={noise:.2f} is material — do not ignore it when judging “cluster” quality.'
            )

    # --- silhouette hist ---
    elif plot_type == 'silhouette_hist' or (
        'silhouette' in plot_type and 'knife' not in plot_type
    ):
        lines.append(
            'Histogram of the silhouette coefficient for each point (how much closer it is to its own '
            'cluster than to the next-best cluster). Scale roughly −1…+1.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Good shape: mass piled on the positive side (e.g. 0.3–0.8) with only a thin left tail.'
        )
        lines.append(
            '• Weak shape: tall bar near 0 — many points sit on borders and are barely “owned” by a cluster.'
        )
        lines.append(
            '• Bad shape: large negative lobe — many points are closer to another cluster (mis-assignment / overlap).'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        if sil is not None:
            lines.append(
                f'• Mean silhouette={sil:.2f} ({_silhouette_band(sil)}). The histogram should centre near that; '
                'a pretty right-side mode with a long negative tail still yields a mediocre mean.'
            )
            if sil >= 0.50:
                lines.append('• Expect mostly positive bars — if you see a big negative pile, something is inconsistent.')
            elif sil < 0.30:
                lines.append(
                    '• Expect lots of mass near 0/negative — the plot is warning you, not failing to draw.'
                )
        else:
            lines.append(
                '• Prefer a right-shifted histogram. If most mass is <=0, do not accept the clustering yet.'
            )

    # --- silhouette knife ---
    elif plot_type == 'silhouette_knife':
        lines.append(
            'Per-cluster silhouette “knives”: within each cluster, points are sorted by silhouette. '
            'This shows which groups are cohesive and which drag quality down.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Good knife: thick band mostly to the right of 0 (positive), dashed mean line also clearly positive.'
        )
        lines.append(
            '• Weak knife: much of the band crosses into negatives — that cluster is poorly separated.'
        )
        lines.append(
            '• Tiny knife with wild negatives: often noise, an unstable subtype, or an empty-ish label.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good overall when every major cluster’s knife is mostly positive and similar in quality.'
        )
        lines.append(
            '• Not good when one/two knives are negative while others look fine — the mean silhouette '
            'hides which group is broken; fix or merge that group before naming clusters.'
        )
        if sil is not None:
            lines.append(
                f'• Global silhouette={sil:.2f}. If the plot shows one bad knife, that cluster is likely '
                'why the average is not higher.'
            )

    # --- heatmap ---
    elif plot_type == 'cluster_profile_heatmap':
        lines.append(
            'Heatmap of typical feature values (means / deltas) per cluster. This is the plot you use to '
            'name clusters (“high X, low Y”), not just to admire colours.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Good shape: sparse contrast — a few features light up differently per row (cluster).'
        )
        lines.append(
            '• Weak shape: almost uniform colour across rows — clusters barely differ on measured features.'
        )
        lines.append(
            '• Stripey single-feature dominance: one variable drives everything — check if that is intended.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good when contrasts are strong AND the corresponding cluster sizes are large enough to trust.'
        )
        lines.append(
            '• Not good to celebrate a dramatic row that belongs to a handful of points — confirm on size bars.'
        )
        if sil is not None and sil < 0.30:
            lines.append(
                f'• Silhouette={sil:.2f} is weak — even a pretty heatmap may be fitting noise; be sceptical.'
            )

    # --- parallel coordinates ---
    elif plot_type == 'parallel_coordinates':
        lines.append(
            'Each coloured polyline is a cluster centroid across selected features (axes). '
            'Crossing / diverging paths show how groups differ multivariately.'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Good shape: lines separate on several axes (different peaks/valleys by colour).'
        )
        lines.append(
            '• Weak shape: all colours follow nearly the same path — centroids are alike on these features.'
        )
        lines.append(
            '• Tangled crossings everywhere: features are not ordering the groups cleanly; try other features or k.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good when 2–4 axes clearly split colours — those are your naming features.'
        )
        lines.append(
            '• If lines only separate on one axis, the “clusters” may be a single-feature cut dressed up as multivariate structure.'
        )

    # --- box / violin ---
    elif plot_type in ('feature_boxplot', 'feature_violin'):
        kind = 'Box' if 'box' in plot_type else 'Violin'
        lines.append(
            f'{kind} panels show the distribution of each feature inside each cluster. '
            'This answers “which variables actually separate the groups?”'
        )
        lines.append('')
        lines.append('How to read the shape:')
        lines.append(
            '• Good separation: cluster boxes/violins sit at different centres with limited overlap.'
        )
        lines.append(
            '• Weak separation: heavy overlap for a feature — that feature does not drive the clustering.'
        )
        lines.append(
            '• Wide violins / long whiskers: high within-cluster variability — the group is heterogeneous.'
        )
        lines.append('')
        lines.append('Is this pattern good?')
        lines.append(
            '• Good when several clinically/domain-relevant features show clear location shifts by cluster.'
        )
        lines.append(
            '• Not enough if only obscure features separate while key variables overlap completely.'
        )

    else:
        lines.append(
            f'This figure ({title}) is a clustering diagnostic for {model}. '
            'Read structure (separation, compactness, sizes) rather than treating colours as ground truth.'
        )
        lines.append('')
        lines.append('How to read / quality check:')
        lines.append('• Ask what a clean version of this plot would look like, then compare.')
        lines.append('• Cross-check with silhouette knife + an embedding before accepting labels.')

    return lines


def _clustering_plot_next_checks(plot_type: str, row: Dict[str, Any]) -> List[str]:
    lines = ['', 'Suggested next checks:']
    sil = _clustering_metric(row, 'Silhouette Score')
    if plot_type in ('pca_cluster_scatter', 'tsne_cluster_scatter', 'umap_cluster_scatter'):
        lines.append('• Open Silhouette Knife — which colour/group is weak?')
        lines.append('• Open Profile Heatmap — can you name the clean clouds?')
        if 'pca' in plot_type:
            lines.append('• If PCA mixes colours, compare t-SNE/UMAP before changing k.')
    elif plot_type in ('elbow_plot', 'calinski_harabasz_plot', 'davies_bouldin_plot'):
        lines.append('• Mark your Final_Results k on this curve and see if it matches the elbow/peak/valley.')
        lines.append('• Confirm that preferred k still looks separated on PCA/UMAP + silhouette knife.')
    elif 'silhouette' in plot_type:
        lines.append('• For weak knives/negative tails, inspect those clusters on embeddings and size bars.')
        lines.append('• Only then open profile plots to name the strong groups.')
    elif plot_type == 'kdistance_graph':
        lines.append('• Set eps at the knee, re-run, then re-check noise fraction and silhouette.')
    elif plot_type == 'cluster_sizes':
        lines.append('• Tiny bars → knife + heatmap before calling them subtypes.')
    elif plot_type in ('cluster_profile_heatmap', 'parallel_coordinates', 'feature_boxplot', 'feature_violin'):
        lines.append('• Verify distinctive patterns belong to adequately sized clusters.')
        lines.append('• Re-check an embedding so the naming story matches visible separation.')
    else:
        lines.append('• Review one embedding + silhouette knife + one profile plot for this pipeline.')
    if sil is not None and sil < 0.30:
        lines.append('• Silhouette is weak — prefer trying another k/algorithm before deep naming work.')
    return lines[:7]


def _analyze_clustering_plot(
    *,
    plot_type: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
    all_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Plot-first analysis for clustering Plot Analyzer selections."""
    all_rows = list(all_rows or [])
    plot_type = (plot_type or '').strip().lower()
    plot_payload = dict(plot_payload or {})
    title = _clustering_plot_title(plot_type)

    lines: List[str] = [f'--- Clustering analysis: {title} ---']
    ctx = _pipeline_context_lines(row)
    if ctx:
        lines.extend(ctx)

    # Lead with the plot, not metric essays.
    lines.extend(_clustering_plot_reading(plot_type, row))
    lines.extend(_clustering_compact_metrics(row))

    # Short peer note only when it helps the plot decision.
    sil = _clustering_metric(row, 'Silhouette Score')
    if sil is not None and all_rows:
        rank = _clustering_peer_rank(all_rows, 'Silhouette Score', sil, higher_is_better=True)
        if rank:
            r, n = rank
            lines.append('')
            lines.append('Peer context:')
            lines.append(
                f'• Silhouette rank #{r} of {n} in this results table '
                f'(helps decide if this figure’s pipeline is a shortlist candidate).'
            )

    lines.extend(_clustering_plot_next_checks(plot_type, row))

    lines.append('')
    lines.append('Bottom line for this figure:')
    if 'scatter' in plot_type:
        if sil is not None and sil >= 0.45:
            lines.append(
                '• Want colour-pure clouds. If you have them, the scatter supports the clustering; '
                'if colours mix, check another embedding or another k before trusting labels.'
            )
        else:
            lines.append(
                '• Judge colour purity first. Mixed colours here usually mean the partition is not ready to use.'
            )
    elif plot_type in ('elbow_plot', 'calinski_harabasz_plot', 'davies_bouldin_plot'):
        lines.append(
            '• Use the bend/peak/valley as a k hint, then confirm with silhouette knife + embedding — '
            'never pick k only because the curve is extreme at the right edge.'
        )
    elif 'silhouette' in plot_type:
        lines.append(
            '• Positive, right-shifted mass (hist) or mostly-positive knives = usable structure; '
            'large negative regions = do not accept those clusters yet.'
        )
    elif plot_type in ('cluster_profile_heatmap', 'parallel_coordinates', 'feature_boxplot', 'feature_violin'):
        lines.append(
            '• This plot is for naming/interpretation. Strong contrast is useful only if sizes and '
            'embeddings also look healthy.'
        )
    else:
        lines.append(
            '• Read the shape against the “good vs weak” cues above; pair with one embedding and silhouette knife.'
        )

    if plot_payload.get('clustering_notes'):
        note = plot_payload.get('clustering_notes')
        if isinstance(note, str) and note.strip():
            lines.append(f'• Note: {note.strip()}')
    return '\n'.join(lines)


def _survival_c_index(row: Dict[str, Any], split: str) -> Optional[float]:
    for base in ('C-index', 'Harrell C-index'):
        v = _find_metric_value(row, base, split)
        if v is not None:
            return v
    return None


def _survival_discrimination_snapshot(row: Dict[str, Any], split: str) -> List[str]:
    """Compact discrimination/calibration metrics for one split."""
    lines: List[str] = []
    label = SPLIT_LABELS.get(split, split)
    harrell = _find_metric_value(row, 'Harrell C-index', split)
    if harrell is None:
        harrell = _find_metric_value(row, 'C-index', split)
    uno = _find_metric_value(row, 'Uno C-index', split)
    ibs = _find_metric_value(row, 'Integrated Brier Score', split)
    med = _find_metric_value(row, 'Median survival', split)

    if harrell is not None:
        lines.append(
            f'{label} Harrell C-index = {_pct(harrell)} ({harrell:.2f}) → '
            f'{_level_band_01(harrell)} ranking discrimination '
            f'(0.50 = chance; >=0.70 usually useful; >=0.80 strong).'
        )
        if harrell < 0.55:
            lines.append(
                f'{label}: near-chance C-index — risk ranks are barely better than coin flips for this cohort.'
            )
        elif harrell < 0.65:
            lines.append(
                f'{label}: modest discrimination — useful for screening/hypothesis generation, '
                'usually not enough alone for high-stakes triage.'
            )
        elif harrell >= 0.75:
            lines.append(
                f'{label}: strong discrimination — high- vs low-risk ordering should be visible on risk-group KM.'
            )
    if uno is not None:
        lines.append(
            f'{label} Uno C-index = {_pct(uno)} ({uno:.2f}) '
            '(IPC-weighted; more robust when censoring is informative / follow-up uneven).'
        )
        if harrell is not None:
            delta = abs(harrell - uno)
            if delta >= 0.05:
                lines.append(
                    f'{label}: Harrell−Uno |Δ|={delta:.2f} — disagreement can flag censoring '
                    'dependence or score-orientation issues; prefer Uno under heavy/late censoring.'
                )
            else:
                lines.append(
                    f'{label}: Harrell and Uno agree (|Δ|={delta:.2f}) — ranking signal is consistent across estimators.'
                )
    if ibs is not None:
        lines.append(
            f'{label} Integrated Brier Score = {ibs:.2f} '
            '(lower is better; combines discrimination + calibration of S(t) over time).'
        )
        if ibs > 0.25:
            lines.append(
                f'{label}: high IBS — predicted survival probabilities are poorly calibrated '
                'and/or weakly discriminative over the evaluation horizons.'
            )
        elif ibs <= 0.15:
            lines.append(
                f'{label}: low IBS — overall probabilistic accuracy of S(t) looks competitive.'
            )
    if med is not None and np.isfinite(med):
        lines.append(
            f'{label} median survival (observed KM) ≈ {med:.2f} time units '
            '(context for absolute follow-up scale on this cohort).'
        )
    return lines


def _survival_gap_stability(row: Dict[str, Any], split_key: str) -> List[str]:
    """Train vs the analysed held-out split, and Test vs External only when both are
    selected, so an External analysis is not described with Test values."""
    lines: List[str] = []
    splits = splits_from_key(split_key)
    focus = held_out_focus_split(splits)
    held = SPLIT_LABELS.get(focus, focus)
    train = _survival_c_index(row, 'train')
    test = _survival_c_index(row, focus) if focus != 'train' else None
    if train is not None and test is not None:
        gap = train - test
        lines.append(f'Train−{held} Harrell gap = {gap:+.2f}.')
        if gap > 0.10:
            lines.append(
                f'Large optimistic Train−{held} gap — strong overfitting / selection bias risk; '
                'do not trust Train C-index for deployment decisions.'
            )
        elif gap > 0.05:
            lines.append(
                f'Moderate Train−{held} drop — some optimism; require held-out confirmation '
                'before claiming generalizable discrimination.'
            )
        elif gap < -0.03:
            lines.append(
                f'{held} > Train C-index is unusual — check cohort mix, event rates, or score orientation; '
                'not automatically “better,” just unexpected.'
            )
        else:
            lines.append(
                f'Train and {held} C-index are close — discrimination looks stable on the held-out split.'
            )
    if 'test' in splits and 'external' in splits:
        test_c = _survival_c_index(row, 'test')
        ext = _survival_c_index(row, 'external')
        if test_c is not None and ext is not None:
            egap = test_c - ext
            lines.append(f'Test−External Harrell gap = {egap:+.2f}.')
            if egap > 0.08:
                lines.append(
                    'External discrimination weaker than Test — transportability risk '
                    '(case-mix / measurement shift). Prefer External as the decision metric when available.'
                )
            elif abs(egap) <= 0.04:
                lines.append(
                    'Test and External C-index align — promising transportability signal.'
                )
    if 'train' in splits and focus != 'train' and (train is None or test is None):
        lines.append(
            f'Incomplete Train/{held} C-index pair — stability commentary is limited for this selection.'
        )
    return lines


def _survival_peer_lines(
    row: Dict[str, Any],
    all_rows: Sequence[Dict[str, Any]],
    focus_split: str,
) -> List[str]:
    if not all_rows:
        return []
    c = _survival_c_index(row, focus_split)
    if c is None:
        return []
    lines = ['', 'Peer comparison (same results table):']
    rank = peer_rank(all_rows, 'C-index', focus_split, c, higher_is_better=True)
    if rank is None:
        rank = peer_rank(all_rows, 'Harrell C-index', focus_split, c, higher_is_better=True)
    peer_vals = []
    for peer in all_rows:
        v = _survival_c_index(peer, focus_split)
        if v is not None:
            peer_vals.append(v)
    if rank:
        r, n = rank
        pctile = 100.0 * (n - r) / max(n - 1, 1)
        lines.append(
            f'Harrell C-index on {SPLIT_LABELS.get(focus_split, focus_split)}: '
            f'#{r} of {n} pipelines (≈{pctile:.0f}th percentile).'
        )
    if peer_vals:
        arr = np.asarray(peer_vals, dtype=float)
        lines.append(
            f'Peer range on {SPLIT_LABELS.get(focus_split, focus_split)}: '
            f'best={arr.max():.2f}, median={np.median(arr):.2f}, worst={arr.min():.2f} '
            f'(this pipeline={c:.2f}).'
        )
        if c + 0.02 < float(np.median(arr)):
            lines.append(
                'Below peer median — prefer shortlisting stronger discrimination candidates first.'
            )
        elif c + 0.01 >= float(arr.max()):
            lines.append(
                'At / near the best peer C-index — strong shortlist candidate on ranking alone.'
            )
    return lines


def _survival_plot_specific_lines(
    plot_type: str,
    split_key: str,
    row: Dict[str, Any],
    plot_payload: Optional[Dict[str, Any]] = None,
) -> List[str]:
    cat = resolve_survival_analyzer_category(plot_type, split_key)
    lines = ['', f'Figure-specific reading ({plot_type} → {cat}):']
    # C-index of the analysed held-out split, which is not always Test.
    held_split = held_out_focus_split(splits_from_key(split_key))
    held = SPLIT_LABELS.get(held_split, held_split)
    c_test = _survival_c_index(row, held_split)
    c_train = _survival_c_index(row, 'train')

    if cat.startswith('km') or plot_type in ('km',):
        lines.append(
            'Kaplan–Meier shows the observed survival function S(t) under censoring for the selected cohort(s).'
        )
        lines.append(
            'Read the curve height at clinically relevant horizons (e.g. 1y/3y/5y) and the drop rate: '
            'steep early drops mean early events; flat late tails mean few remaining events or heavy censoring.'
        )
        lines.append(
            'Use the at-risk table under the x-axis: when “At risk” becomes small, '
            'late S(t) estimates are unstable — do not over-interpret the far-right tail.'
        )
        if cat in ('km_both', 'km_test_external', 'km_all'):
            lines.append(
                'Side-by-side cohorts: similar shapes support stable outcome risk; '
                'large vertical separation can mean case-mix shift or different event timing between splits.'
            )
        if c_test is not None and c_test < 0.60:
            lines.append(
                f'With modest {held} C-index, expect KM risk-group separation (if modeled) to be limited; '
                'this descriptive KM alone does not prove model usefulness.'
            )

    elif cat.startswith('na') or plot_type in ('na',):
        lines.append(
            'Nelson–Aalen estimates cumulative hazard H(t)=−log S(t). Rising H(t) means accumulating event risk.'
        )
        lines.append(
            'Compare slope changes: steeper segments = higher instantaneous risk periods. '
            'Train vs Test overlays check whether hazard accumulation rates match across cohorts.'
        )
        lines.append(
            'Unlike KM probability scale, NA is unbounded above — focus on relative shape/slope, '
            'not absolute height comparisons to a 0–1 survival curve.'
        )

    elif cat == 'risk_km' or plot_type == 'risk_km':
        lines.append(
            'Risk-group KM splits subjects by predicted risk using the training-set median '
            '(<= / > train median) and plots observed survival in each stratum. '
            'Test and External use the same training cut — not their own medians.'
        )
        lines.append(
            'Clear vertical separation between low- and high-risk curves = actionable stratification; '
            'overlapping curves = weak clinical utility even if C-index is mildly above 0.5.'
        )
        lines.append(
            'Check early vs late separation: early separation helps triage; late-only separation '
            'may be driven by sparse late data (look at at-risk counts).'
        )
        if c_test is not None:
            if c_test >= 0.70:
                lines.append(
                    f'{held} C-index={c_test:.2f} predicts visible risk-group KM separation on {held}; '
                    'if curves still overlap, inspect score orientation / ties / tiny strata.'
                )
            elif c_test < 0.60:
                lines.append(
                    f'{held} C-index={c_test:.2f} predicts limited risk-group KM separation — '
                    'do not claim strong risk stratification from this pipeline.'
                )
        if held_split != 'train' and c_train is not None and c_test is not None \
                and (c_train - c_test) > 0.08:
            lines.append(
                f'Train risk-group KM may look cleaner than {held} because of overfitting — '
                'trust held-out risk-group plots for decisions.'
            )

    elif (
        plot_type in (
            'risk_distribution', 'risk_hist_train', 'risk_hist_test',
            'risk_hist_external', 'risk_comparison', 'risk_hist_test_external',
            'risk_hist_train_external', 'risk_hist_all',
        )
        or 'risk_hist' in plot_type
    ):
        lines.append(
            'Event-risk histograms show r(T)=1−S(T) at the selected horizon (Time combo). '
            'Values are event probabilities on [0, 1] — not the model-native ranking score. '
            'A useful distribution is spread out (not a spike at one probability).'
        )
        overlay_splits = split_key in (
            'train_test', 'both', 'test_external', 'train_external', 'train_test_external',
        ) or cat in (
            'risk_comparison', 'risk_hist_test_external', 'risk_hist_train_external',
            'risk_hist_all',
        )
        if overlay_splits:
            lines.append(
                'Overlay of selected cohorts: large location/scale shift suggests covariate / '
                'score drift — C-index can stay OK while absolute risk cutoffs fail. '
                'Use External overlays to check whether Test cutoffs still apply out of sample.'
            )
            lines.append(
                'If Train is much more spread than Test/External, the model may be fitting noise '
                'on Train; if External is shifted, recalibrate thresholds on the evaluation cohort.'
            )
        else:
            lines.append(
                'Look for multimodality or extreme outliers — they can dominate risk-group medians '
                'and distort KM stratification.'
            )
        lines.append(
            'Histogram shape ≠ discrimination by itself; always pair with Test C-index and risk-group KM.'
        )

    elif plot_type == 'risk_vs_duration':
        lines.append(
            'Event risk vs Duration scatter: r(T)=1−S(T) at the Time combo vs observed follow-up. '
            'Use Results to display for Train, Test, and/or External (side-by-side when several splits).'
        )
        lines.append(
            'Event points clustering at high risk + short duration supports ranking; '
            'censored points at long duration with low risk are consistent with protective scores.'
        )
        if split_key == 'train':
            lines.append(
                'Train is in-sample: this cloud can look cleaner than Test/External because of overfitting — '
                'use Test or External for decisions.'
            )
        lines.append(
            'A cloud with no trend means weak ranking — expect C-index near 0.5 and overlapping risk-group KM.'
        )

    elif plot_type in ('td_auc_horizon_test', 'td_auc_horizon_train') or 'td_auc_horizon' in str(plot_type):
        lines.append(
            'Time-dependent AUC (sksurv cumulative/dynamic AUC) at the File Selection evaluation '
            'horizons — not a dense day-by-day curve. Higher is better; 0.5 is chance.'
        )
        lines.append(
            'The dashed line is the mean of the finite horizon AUCs shown (same average used '
            'in the td-AUC bar chart). A drop at later horizons often means weaker late ranking '
            'or too few remaining events.'
        )
        if c_test is not None:
            lines.append(
                f'{held} C-index={c_test:.2f} is a time-pooled rank score; td-AUC vs time shows '
                'whether that discrimination is stable at 1y, 2y, …'
            )
        lines.append(
            'Compare Train vs Test profiles: Train much higher than Test at every horizon '
            'suggests overfit ranking, not just a single C-index gap.'
        )

    elif plot_type == 'calibration':
        lines.append(
            'Calibration compares mean predicted event risk 1−S(t) (x) vs observed KM incidence (y) '
            'in bins at each horizon.'
        )
        lines.append(
            'Points on the diagonal = absolute risks trustworthy; above diagonal = risk underestimated '
            '(survival predictions over-optimistic); below = risk overestimated '
            '(survival predictions over-pessimistic).'
        )
        lines.append(
            'Multi-horizon panels (1y–5y): good near-term calibration can degrade at later horizons '
            'when follow-up thins — prefer horizons with adequate remaining risk sets.'
        )
        lines.append(
            'Strong C-index with poor calibration → keep for ranking/stratification, '
            'but recalibrate (or avoid) absolute survival probability claims.'
        )
        if c_test is not None and c_test >= 0.70:
            lines.append(
                f'{held} C-index={c_test:.2f} is solid — calibration is the remaining gate for absolute-risk use.'
            )

    elif plot_type == 'decision_curve':
        lines.append(
            'Survival decision curve (stdca) uses KM cumulative incidence by horizon T among '
            'patients with predicted event risk r(T)=1−S(T) at or above each threshold. '
            'It is not a naive 0/1 event DCA.'
        )
        lines.append(
            'Highest curve at a clinically relevant threshold is the preferred strategy. '
            'Treat-all is whole-cohort KM incidence at T; treat-none is 0. Prefer Test/External over Train.'
        )
        lines.append(
            'SSVM has no S(t) and cannot produce this plot. Re-run search after this feature was added '
            'so plot_cache includes decision_curve arrays. Time combo picks the evaluation horizon.'
        )
        payload = None
        if isinstance(plot_payload, dict):
            payload = plot_payload.get('decision_curve') or plot_payload
        if isinstance(payload, dict):
            t = np.asarray(payload.get('threshold'), dtype=float).ravel() if payload.get('threshold') is not None else np.array([])
            model = np.asarray(payload.get('nb_model'), dtype=float).ravel() if payload.get('nb_model') is not None else np.array([])
            treat_all = np.asarray(payload.get('nb_all'), dtype=float).ravel() if payload.get('nb_all') is not None else np.array([])
            if t.size and model.size == t.size:
                mid = int(np.argmin(np.abs(t - 0.20)))
                lines.append(
                    f'At nearest cached threshold {float(t[mid]):.2f}, '
                    f'model net benefit ≈ {float(model[mid]):.3f}.'
                )
                if treat_all.size == t.size:
                    if float(model[mid]) > float(treat_all[mid]):
                        lines.append('At that threshold the model beats treat-all.')
                    else:
                        lines.append(
                            'At that threshold treat-all is at least as good as the model; '
                            'check a clinically relevant range before using predicted risk to decide.'
                        )
        if c_test is not None and c_test < 0.60:
            lines.append(
                f'{held} C-index={c_test:.2f} is modest — expect limited regions where the model beats treat-all.'
            )

    elif plot_type == 'censoring_timeline':
        lines.append(
            'Censoring timeline shows when subjects are observed vs right-censored — '
            'critical for trusting late KM/NA estimates and Uno/IBS metrics.'
        )
        lines.append(
            'Heavy late censoring shrinks the risk set: wide confidence bands and unstable late S(t)/H(t).'
        )
        lines.append(
            'If censoring patterns differ sharply by predicted risk, discriminative metrics can be biased; '
            'prefer Uno C-index / IPCW-aware summaries when available.'
        )

    elif plot_type == 'discrimination_metrics':
        lines.append(
            'Discrimination metrics quantify ranking quality of predicted risk vs observed event times.'
        )
        lines.append(
            'Primary decision metric for model choice is usually Test (then External) Harrell/Uno C-index, '
            'not Train.'
        )
        lines.append(
            'C-indices Summary shows Harrell and Uno for the selected pipeline; prefer high Test C-index '
            'with small Train−Test gap — a high Train value with collapsed Test is a classic overfit pattern.'
        )

    elif plot_type == 'median_survival':
        lines.append(
            'Median survival is the time when KM S(t) crosses 0.5 for the cohort (not a model prediction by itself).'
        )
        lines.append(
            'Compare Train vs Test medians for outcome-scale shift. Large differences change how you read '
            'calibration horizons and clinically meaningful follow-up windows.'
        )
        med_tr = _find_metric_value(row, 'Median survival', 'train')
        med_te = _find_metric_value(row, 'Median survival', 'test')
        if med_tr is not None and med_te is not None and np.isfinite(med_tr) and np.isfinite(med_te):
            rel = abs(med_tr - med_te) / max(abs(med_tr), 1e-9)
            lines.append(
                f'Median survival Train={med_tr:.2f}, Test={med_te:.2f} '
                f'(relative |Δ|≈{rel * 100:.2f}%).'
            )
            if rel > 0.25:
                lines.append(
                    'Large median shift between splits — interpret C-index carefully; '
                    'case-mix or follow-up differences may dominate.'
                )

    elif plot_type.startswith('aft'):
        lines.append(
            'AFT diagnostics check parametric time-to-event fit (QQ / P–P / accelerated timeline).'
        )
        lines.append(
            'QQ/P–P close to the diagonal support the AFT distributional assumption on the training cohort; '
            'systematic bends mean misspecification — distrust parametric absolute-time predictions.'
        )
        lines.append(
            'Accelerated timeline (low/median/high E[T] profiles) should show ordered survival curves; '
            'crossing/unordered profiles weaken the AFT interpretation.'
        )

    else:
        lines.append(
            'Interpret this survival figure jointly with Test discrimination (C-index), '
            'calibration (if absolute risk matters), and risk-group KM (if stratification matters).'
        )
    return lines


def _survival_practical_reading(row: Dict[str, Any], focus_split: str) -> List[str]:
    lines = ['', 'Practical reading:']
    c = _survival_c_index(row, focus_split)
    label = SPLIT_LABELS.get(focus_split, focus_split)
    if c is None:
        lines.append(
            f'No C-index available on {label} — cannot quantify ranking utility from metrics alone.'
        )
        return lines
    # Approximate: among comparable pairs, fraction correctly ordered.
    lines.append(
        f'On {label}, Harrell C-index={c:.2f} means that for a random comparable patient pair, '
        f'the model orders who fails earlier correctly about {c * 100:.2f}% of the time '
        f'(vs 50% by chance).'
    )
    lift = (c - 0.5) * 2.0  # rough 0..1 “useful lift” scale
    lines.append(
        f'Relative to chance, ranking lift ≈ {lift * 100:.2f}% of the path from coin-flip (0.50) to perfect (1.00).'
    )
    if c < 0.55:
        lines.append(
            'Clinical implication: ranking is too weak for individualized risk ordering; '
            'treat as exploratory only.'
        )
    elif c < 0.70:
        lines.append(
            'Clinical implication: moderate ranking — may support group stratification research, '
            'but verify with risk-group KM and calibration before care-pathway use.'
        )
    else:
        lines.append(
            'Clinical implication: discrimination is in a practically useful range for risk ranking; '
            'still require calibration before quoting absolute survival probabilities.'
        )
    return lines


def _survival_next_checks(plot_type: str, row: Dict[str, Any], split_key: str) -> List[str]:
    lines = ['', 'Suggested next checks:']
    focus = held_out_focus_split(splits_from_key(split_key))
    held = SPLIT_LABELS.get(focus, focus)
    c_test = _survival_c_index(row, focus) if focus != 'train' else None
    c_train = _survival_c_index(row, 'train')
    c_ext = _survival_c_index(row, 'external')
    ibs = _find_metric_value(row, 'Integrated Brier Score', focus)

    if plot_type in ('km', 'na') or plot_type.startswith(('km', 'na')):
        lines.append('Open Risk Group KM for the same pipeline — does predicted risk separate observed survival?')
        lines.append('Confirm at-risk counts remain adequate at the horizons you care about.')
    elif plot_type == 'risk_km':
        lines.append('If curves separate on Train but not Test, treat as overfit stratification.')
        lines.append(f'Cross-check {held} C-index and Calibration before using risk groups clinically.')
    elif plot_type == 'calibration':
        lines.append('If off-diagonal, keep the model for ranking only or apply recalibration before absolute risk use.')
        lines.append('Focus on horizons with enough remaining subjects (see censoring timeline / at-risk tables).')
    elif 'risk' in plot_type:
        lines.append('Compare Train vs Test risk histograms for shift, then verify with risk-group KM on Test.')
    elif plot_type.startswith('aft'):
        lines.append('If QQ/P–P deviate, prefer semi-parametric Cox/RSF-style models for ranking claims.')
    else:
        lines.append('Review Risk Group KM + Calibration alongside discrimination metrics.')

    if c_test is not None and c_train is not None and (c_train - c_test) > 0.08:
        lines.append(
            f'Large Train−{held} gap: try stronger regularization / simpler feature set / another model family.'
        )
    if c_ext is None and focus == 'test' and c_test is not None:
        lines.append('If an external cohort exists, evaluate External C-index before final KEEP.')
    if ibs is not None and ibs > 0.20:
        lines.append(f'Elevated {held} IBS: prioritize calibration review even if C-index looks acceptable.')
    if len(lines) == 2:
        lines.append('Document Test (and External) discrimination + one stratification plot + one calibration plot.')
    return lines[:8]


def _survival_key_insights(
    plot_type: str,
    row: Dict[str, Any],
    split_key: str,
    all_rows: Sequence[Dict[str, Any]],
) -> List[str]:
    insights: List[str] = []
    focus = held_out_focus_split(splits_from_key(split_key))
    c = _survival_c_index(row, focus)
    c_train = _survival_c_index(row, 'train')
    if c is not None:
        insights.append(
            f'Key: {SPLIT_LABELS.get(focus, focus)} C-index={c:.2f} ({_level_band_01(c)} discrimination).'
        )
    if focus != 'train' and c is not None and c_train is not None:
        gap = c_train - c
        if gap > 0.08:
            insights.append(f'Key: Train−{SPLIT_LABELS.get(focus, focus)} gap={gap:.2f} flags overfitting risk.')
        elif abs(gap) <= 0.04:
            insights.append(f'Key: Train/{SPLIT_LABELS.get(focus, focus)} discrimination looks stable.')
    ibs = _find_metric_value(row, 'Integrated Brier Score', focus)
    if ibs is not None:
        insights.append(
            f'Key: IBS={ibs:.2f} on {SPLIT_LABELS.get(focus, focus)} '
            + ('(weak probabilistic accuracy).' if ibs > 0.20 else '(acceptable probabilistic accuracy).')
        )
    if plot_type in ('risk_km', 'calibration', 'risk_distribution'):
        insights.append(
            f'Key: this plot answers {"stratification" if plot_type == "risk_km" else ("absolute-risk honesty" if plot_type == "calibration" else "score spread/shift")} — '
            'not the same question as C-index alone.'
        )
    if all_rows and c is not None:
        rank = peer_rank(all_rows, 'C-index', focus, c, higher_is_better=True) or peer_rank(
            all_rows, 'Harrell C-index', focus, c, higher_is_better=True,
        )
        if rank:
            r, n = rank
            insights.append(f'Key: peer rank #{r}/{n} on {SPLIT_LABELS.get(focus, focus)} C-index.')
    return insights[:4]


def _analyze_survival_plot(
    *,
    plot_type: str,
    split_key: str,
    row: Dict[str, Any],
    plot_payload: Dict[str, Any],
    all_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Deep, value-driven analysis for survival Plot Analyzer selections."""
    all_rows = list(all_rows or [])
    plot_type = (plot_type or '').strip().lower()
    splits = splits_from_key(split_key)
    focus = held_out_focus_split(splits)

    lines: List[str] = [f'--- Survival analysis: {plot_type} ---']
    ctx = _pipeline_context_lines(row)
    if ctx:
        lines.extend(ctx)

    key = _survival_key_insights(plot_type, row, split_key, all_rows)
    if key:
        lines.append('')
        lines.append('Key insights:')
        lines.extend(f'• {k.replace("Key: ", "", 1)}' if k.startswith('Key: ') else f'• {k}' for k in key)

    lines.append('')
    lines.append('Discrimination & probabilistic accuracy:')
    any_metric = False
    for split in splits:
        snap = _survival_discrimination_snapshot(row, split)
        if snap:
            any_metric = True
            lines.extend(snap)
    if not any_metric:
        # Still try common focus splits even if combo omitted them.
        for split in ('test', 'train', 'external'):
            snap = _survival_discrimination_snapshot(row, split)
            if snap:
                any_metric = True
                lines.extend(snap)
                break
    if not any_metric:
        lines.append(
            'No Harrell/Uno/IBS values found on this row for the selected splits — '
            'analysis will rely on figure interpretation only.'
        )

    gap_lines = _survival_gap_stability(row, split_key)
    if gap_lines:
        lines.append('')
        lines.append('Stability across splits:')
        lines.extend(gap_lines)

    lines.extend(_survival_plot_specific_lines(plot_type, split_key, row, plot_payload))
    lines.extend(_survival_practical_reading(row, focus))
    lines.extend(_survival_peer_lines(row, all_rows, focus))
    lines.extend(_survival_next_checks(plot_type, row, split_key))

    lines.append('')
    lines.append('What you can conclude:')
    c_focus = _survival_c_index(row, focus)
    if c_focus is not None and c_focus < 0.55:
        lines.append(
            f'• Ranking on {SPLIT_LABELS.get(focus, focus)} is near chance — do not claim useful risk ordering.'
        )
    elif c_focus is not None and c_focus >= 0.70:
        lines.append(
            f'• Ranking on {SPLIT_LABELS.get(focus, focus)} is strong enough to justify inspecting '
            'risk-group KM for clinical stratification.'
        )
    else:
        lines.append(
            '• Treat discrimination as moderate: useful for research shortlisting, '
            'not automatic clinical deployment.'
        )
    lines.append(
        '• C-index answers “who fails earlier?”; risk-group KM answers “do risk strata diverge in survival?”; '
        'calibration answers “are absolute S(t) probabilities honest?” — all three are required for full claims.'
    )
    if plot_payload:
        # Keep a light hook if GUI later injects curve gaps / AUCs etc.
        extra = plot_payload.get('survival_notes')
        if isinstance(extra, str) and extra.strip():
            lines.append(f'• Payload note: {extra.strip()}')
    return '\n'.join(lines)


def _fallback_row_metric_dump(row: Dict[str, Any], split_key: str) -> str:
    lines = ['Available metrics on selected splits:']
    for split in splits_from_key(split_key):
        found = []
        for key, raw in row.items():
            if not isinstance(key, str):
                continue
            if split.capitalize() not in key and f'| {split.capitalize()}' not in key:
                continue
            val = _to_float(raw)
            if val is not None:
                found.append(f'{key}={val:.2f}')
        if found:
            lines.append(f'{SPLIT_LABELS.get(split, split)}: ' + '; '.join(found[:12]))
    if len(lines) == 1:
        lines.append('(no numeric split metrics found on this row)')
    return '\n'.join(lines)
