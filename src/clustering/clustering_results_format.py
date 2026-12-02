# -*- coding: utf-8 -*-
"""
Final_Results.csv column order and Results GUI formatting for clustering.

FINAL_RESULTS_COLUMN_PRIORITY puts pipeline fields first, then internal metrics,
size/noise stats, density roles and run time. Formatting coerces NaNs,
stringifies best_params and rounds numerics via shared.results.results_format.
Best parameters are shown without clustering_model__ prefixes (eps=0.5;
min_samples=5) and parsed back for live plots. Metrics cards always show
silhouette/CH/DB and size stats; Dunn, WCSS, GMM and core/border/noise appear
only when computed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared.results.results_format import (
    RUN_TIME_COLUMN,
    format_metric_for_display,
    normalize_run_time_fields,
    coalesce_run_time_column,
    run_time_value_from_row,
)
from shared.results.abbreviations import (
    abbreviate_results_metric_label,
    format_configuration_param_display,
)

FINAL_RESULTS_COLUMN_PRIORITY: Tuple[str, ...] = (
    'Clustering Model',
    'Applicable Metrics',
    'Feature Selection',
    'Dimensionality Reduction',
    'Feature Pipeline',
    'Imputation Algorithm',
    'Scaling Method',
    'Benchmark Column',
    'Best parameters',
    'Silhouette Score',
    'Calinski-Harabasz Index',
    'Davies-Bouldin Index',
    'Adjusted Rand Index',
    'Normalized Mutual Information',
    'Fowlkes-Mallows Index',
    'Dunn Index',
    'DISCO',
    'DISCO Rows',
    'DBCV',
    'DBCV Rows',
    'Inertia (WCSS)',
    'BIC',
    'AIC',
    'Log-Likelihood',
    'n_clusters',
    'min_cluster_size',
    'max_cluster_size',
    'largest_cluster_fraction',
    'Cluster Size Balance',
    'Cluster Size Imbalance',
    'noise_fraction',
    'Core Points',
    'Border Points',
    'Noise Points',
    'Core Fraction',
    'Border Fraction',
    RUN_TIME_COLUMN,
)

RUN_TIME_RESULT_COLUMNS: Tuple[str, ...] = (RUN_TIME_COLUMN,)


_MODEL_PREFIX = 'clustering_model__'


def format_best_parameters(params: Optional[Dict[str, Any]]) -> str:
    """``n_clusters=3; imputation_method__n_neighbors=7``: clustering-model keys are
    shortened, preprocessing keys keep their step prefix so they are not read back
    as model hyperparameters; floats keep 12 significant digits for refits."""
    if not params:
        return ''
    parts: List[str] = []
    for key in sorted(params.keys()):
        raw = str(key)
        name = raw[len(_MODEL_PREFIX):] if raw.startswith(_MODEL_PREFIX) else raw
        val = params[key]
        if isinstance(val, float):
            text = f'{val:.12g}'
        else:
            text = str(val)
        parts.append(f'{name}={text}')
    return '; '.join(parts)


def _add_param(out: Dict[str, Any], key: str, val: Any) -> None:
    """Unprefixed or clustering_model__ keys are model hyperparameters (both spellings);
    other step-prefixed keys (imputation_method__, scaling_method__, ...) stay as they are."""
    if key.startswith(_MODEL_PREFIX) or '__' not in key:
        short = key[len(_MODEL_PREFIX):] if key.startswith(_MODEL_PREFIX) else key
        out[short] = val
        out[f'{_MODEL_PREFIX}{short}'] = val
    else:
        out[key] = val


def parse_best_parameters_string(text: Any) -> Dict[str, Any]:
    """Parse ``eps=0.5; min_samples=5`` style strings from Final_Results."""
    out: Dict[str, Any] = {}
    raw = str(text or '').strip()
    if not raw or raw.upper() == 'N/A':
        return out
    for part in raw.split(';'):
        piece = part.strip()
        if not piece or '=' not in piece:
            continue
        key, val = piece.split('=', 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        parsed: Any = val
        try:
            if val.lower() in ('true', 'false'):
                parsed = val.lower() == 'true'
            elif val == 'None':
                parsed = None
            elif '.' in val or 'e' in val.lower():
                parsed = float(val)
            else:
                parsed = int(val)
        except ValueError:
            parsed = val
        _add_param(out, key, parsed)
    return out


def clustering_params_from_result_row(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Best hyper-parameters from a results row (dict or formatted string)."""
    if not isinstance(data, dict):
        return {}
    for key in ('best_params', 'best_parameters'):
        bp = data.get(key)
        if isinstance(bp, dict) and bp:
            normalized: Dict[str, Any] = {}
            for raw_key, val in bp.items():
                _add_param(normalized, str(raw_key), val)
            return normalized
    return parse_best_parameters_string(data.get('Best parameters'))


def _metric_value(data: Dict[str, Any], key: str, default: str = 'N/A') -> Any:
    val = data.get(key, default)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return val


def normalize_clustering_result_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    out['Best parameters'] = out.get('Best parameters') or format_best_parameters(
        out.get('best_params') or out.get('best_parameters')
    )
    fs = out.get('Feature Selection', 'None')
    dr = out.get('Dimensionality Reduction')
    if dr is None or (isinstance(dr, float) and np.isnan(dr)) or str(dr).strip() == '':
        # Legacy rows: PCA/ICA lived in Feature Selection.
        fs_text = str(fs or '').strip()
        if fs_text in {
            'Principal Component Analysis',
            'Independent Component Analysis',
        }:
            out['Dimensionality Reduction'] = fs_text
            out['Feature Selection'] = 'None'
            fs = 'None'
            dr = fs_text
        else:
            out['Dimensionality Reduction'] = 'None'
            dr = 'None'
    if not out.get('Feature Pipeline'):
        try:
            from clustering_config import format_feature_pipeline
        except ImportError:
            try:
                from .clustering_config import format_feature_pipeline
            except ImportError:
                format_feature_pipeline = None
        if format_feature_pipeline is not None:
            out['Feature Pipeline'] = format_feature_pipeline(fs, {}, dr, {})
    for key in (
        'Silhouette Score',
        'Calinski-Harabasz Index',
        'Davies-Bouldin Index',
        'Dunn Index',
        'Inertia (WCSS)',
        'BIC',
        'AIC',
        'Log-Likelihood',
        'n_clusters',
        'min_cluster_size',
        'max_cluster_size',
        'largest_cluster_fraction',
        'Cluster Size Balance',
        'Cluster Size Imbalance',
        'noise_fraction',
        'Core Points',
        'Border Points',
        'Noise Points',
        'Core Fraction',
        'Border Fraction',
    ):
        if key in out:
            out[key] = _metric_value(out, key, out.get(key))
    return normalize_run_time_fields(out)


def format_final_results_dataframe(rows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    normalized = [normalize_clustering_result_row(dict(r)) for r in rows]
    df = pd.DataFrame(normalized)
    df = coalesce_run_time_column(df)
    ordered = [c for c in FINAL_RESULTS_COLUMN_PRIORITY if c in df.columns]
    remainder = [c for c in df.columns if c not in ordered]
    return df[ordered + remainder]


def _format_details_value(value: Any) -> str:
    return format_metric_for_display(value)


def looks_like_clustering_results(df: pd.DataFrame) -> bool:
    """True when a CSV appears to be clustering ``Final_Results`` output."""
    if df is None or df.empty:
        return False
    columns = set(df.columns)
    if 'Clustering Model' in columns:
        return True
    clustering_markers = (
        'Silhouette Score',
        'Calinski-Harabasz Index',
        'n_clusters',
        'noise_fraction',
    )
    return any(marker in columns for marker in clustering_markers)


def normalize_clustering_results_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize each row for Results display and filtering."""
    if df is None or df.empty:
        return df
    normalized = [normalize_clustering_result_row(dict(r)) for r in df.to_dict('records')]
    return format_final_results_dataframe(normalized)


def clustering_configuration_params_for_row(
    data: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    row = normalize_clustering_result_row(data)
    return [
        ('Clustering Model', row.get('Clustering Model', 'N/A')),
        ('Feature Selection', row.get('Feature Selection', 'N/A')),
        ('Dimensionality Reduction', row.get('Dimensionality Reduction', 'N/A')),
        ('Feature Pipeline', row.get('Feature Pipeline', 'N/A')),
        ('Imputation Algorithm', row.get('Imputation Algorithm', 'N/A')),
        ('Scaling Method', row.get('Scaling Method', 'N/A')),
        ('Applicable Metrics', row.get('Applicable Metrics', 'N/A')),
    ]


def clustering_metrics_layout_for_row(row: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Label/value pairs for the Results GUI metrics card."""
    normalized = normalize_clustering_result_row(row)
    always = (
        ('Silhouette Score', 'Silhouette Score'),
        ('Calinski-Harabasz Index', 'Calinski-Harabasz Index'),
        ('Davies-Bouldin Index', 'Davies-Bouldin Index'),
        ('Clusters', 'n_clusters'),
        ('Min cluster size', 'min_cluster_size'),
        ('Max cluster size', 'max_cluster_size'),
        ('Largest cluster fraction', 'largest_cluster_fraction'),
        ('Cluster Size Balance', 'Cluster Size Balance'),
        ('Cluster Size Imbalance', 'Cluster Size Imbalance'),
        ('Noise fraction', 'noise_fraction'),
        (RUN_TIME_COLUMN, RUN_TIME_COLUMN),
    )
    # Show only when computed for this model/combo (skip plain N/A).
    optional = (
        ('Dunn Index', 'Dunn Index'),
        ('Inertia (WCSS)', 'Inertia (WCSS)'),
        ('BIC', 'BIC'),
        ('AIC', 'AIC'),
        ('Log-Likelihood', 'Log-Likelihood'),
        ('DISCO', 'DISCO'),
        ('DBCV', 'DBCV'),
        ('Adjusted Rand Index', 'Adjusted Rand Index'),
        ('Normalized Mutual Information', 'Normalized Mutual Information'),
        ('Fowlkes-Mallows Index', 'Fowlkes-Mallows Index'),
        ('Core Points', 'Core Points'),
        ('Border Points', 'Border Points'),
        ('Noise Points', 'Noise Points'),
    )
    layout = []
    for label, key in always:
        layout.append((label, format_metric_for_display(normalized.get(key, 'N/A'))))
    for label, key in optional:
        val = normalized.get(key, 'N/A')
        if val is None:
            continue
        if isinstance(val, float) and np.isnan(val):
            continue
        text = format_metric_for_display(val)
        if str(text).strip().upper() in ('N/A', 'NAN', ''):
            continue
        layout.append((label, text))
    return layout


def clustering_metrics_card_rows(
    data: Dict[str, Any],
) -> List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]]:
    """Two metric pairs per row for the Results summary card grid."""
    metrics = clustering_metrics_layout_for_row(data)
    rows: List[Tuple[Tuple[str, Any], Optional[Tuple[str, Any]]]] = []
    for i in range(0, len(metrics), 2):
        left = metrics[i]
        right = metrics[i + 1] if i + 1 < len(metrics) else None
        rows.append((left, right))
    return rows


def format_clustering_csv_details_text(data: Dict[str, Any]) -> str:
    """Monospace-friendly summary for the clustering Results View Details dialog."""
    row = normalize_clustering_result_row(data)
    lines: List[str] = ['Pipeline Configuration:', '']

    for label, value in clustering_configuration_params_for_row(row):
        if label == 'Best parameters':
            display_value = _format_details_value(value)
        elif label == 'Applicable Metrics':
            display_value = _format_details_value(value)
        else:
            display_value = format_configuration_param_display(label, value, 'clustering')
        lines.append(f'{label}: {display_value}')

    lines.extend(['', 'Clustering Metrics:', '=' * 30])
    for label, value in clustering_metrics_layout_for_row(row):
        lines.append(
            f'{abbreviate_results_metric_label(label)}: {_format_details_value(value)}',
        )

    best = row.get('Best parameters', '')
    best_str = str(best).strip() if best is not None else ''
    if best_str and best_str.lower() not in ('n/a', 'nan', 'none'):
        lines.extend(['', 'Best parameters:', best_str])

    return '\n'.join(lines) + '\n'
