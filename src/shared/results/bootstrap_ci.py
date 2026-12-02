# -*- coding: utf-8 -*-
"""Shared percentile-bootstrap CI helpers for Survival, Classification, and Regression.

Search stores a point estimate plus a compact ``[low, high]`` cell. Survival uses
pipe-separated headers (``Harrell C-index 95% CI | Test``); Classification and
Regression use space-separated headers (``Accuracy 95% CI Test``). Readers try both.

Math: eval-set resample with replacement, predictions not refit, 95% percentile
interval. This module does not run models.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_BOOTSTRAP_CI = False
DEFAULT_BOOTSTRAP_ITERATIONS = 1000
MIN_BOOTSTRAP_ITERATIONS = 100
MAX_BOOTSTRAP_ITERATIONS = 2147483647
BOOTSTRAP_CI_LEVEL = 0.95

BOOTSTRAP_CI_ERROR_KW: Dict[str, Any] = {
    'ecolor': '#2d3436',
    'capsize': 3.0,
    'elinewidth': 1.15,
    'capthick': 1.05,
    'alpha': 0.85,
}
BOOTSTRAP_CI_LEGEND_LABEL = 'Bootstrap 95% CI'

# Parameter Tuning shows the control for these modes (not clustering).
BOOTSTRAP_CI_UI_MODES = frozenset({'classification', 'regression', 'survival'})


def mode_shows_bootstrap_ci(mode: Optional[str]) -> bool:
    """True when Parameter Tuning should show Bootstrap CIs for ``mode``."""
    return str(mode or '').strip().lower() in BOOTSTRAP_CI_UI_MODES


def normalize_bootstrap_iterations(
    value: Any,
    default: int = DEFAULT_BOOTSTRAP_ITERATIONS,
) -> int:
    """Clamp bootstrap draw count to ``>= MIN_BOOTSTRAP_ITERATIONS``."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return int(default)
    return max(MIN_BOOTSTRAP_ITERATIONS, n)


def bootstrap_ci_percent(ci_level: float = BOOTSTRAP_CI_LEVEL) -> int:
    """Convert ``0.95`` to ``95``."""
    return int(round(float(ci_level) * 100))


def bootstrap_ci_bounds(
    values: np.ndarray,
    *,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
) -> Tuple[float, float]:
    """Return ``(low, high)`` percentile CI; NaN if fewer than two finite samples."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float('nan'), float('nan')
    alpha = (1.0 - float(ci_level)) / 2.0
    low = float(np.nanquantile(arr, alpha))
    high = float(np.nanquantile(arr, 1.0 - alpha))
    return low, high


MIN_VALID_REPLICATE_FRACTION = 0.95


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def percentile_ci_from_replicates(
    collected: Mapping[str, Sequence[float]],
    *,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
    n_requested: Optional[int] = None,
    point: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """Turn replicate lists into ``{metric} 95% CI low`` / ``... CI high`` keys.

    With ``n_requested``, a CI is NaN when fewer than 95% of the draws gave a
    finite value (a CI from the easier resamples only understates uncertainty).
    With ``point``, a CI is NaN when the full-sample estimate is not finite.
    """
    pct = bootstrap_ci_percent(ci_level)
    out: Dict[str, float] = {}
    for key, vals in collected.items():
        low, high = bootstrap_ci_bounds(np.asarray(vals, dtype=float), ci_level=ci_level)
        too_few = n_requested and len(vals) < MIN_VALID_REPLICATE_FRACTION * n_requested
        undefined = point is not None and not _finite(point.get(key))
        if too_few or undefined:
            low, high = float('nan'), float('nan')
        out[f'{key} {pct}% CI low'] = low
        out[f'{key} {pct}% CI high'] = high
    return out


def format_bootstrap_ci_bracket(low: Any, high: Any) -> Optional[str]:
    """Compact display ``[0.6100, 0.7800]``, or ``None`` if bounds are not finite."""
    try:
        low_f = float(low)
        high_f = float(high)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(low_f) and np.isfinite(high_f)):
        return None
    return f'[{low_f:.4f}, {high_f:.4f}]'


def parse_bootstrap_ci_bracket(value: Any) -> Tuple[float, float]:
    """Parse ``[low, high]`` display strings from Final_Results; else ``(nan, nan)``."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return float('nan'), float('nan')
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        try:
            low, high = float(value[0]), float(value[1])
            if np.isfinite(low) and np.isfinite(high):
                return low, high
        except (TypeError, ValueError):
            return float('nan'), float('nan')
    text = str(value).strip()
    if not text or text.lower() in ('nan', 'none', 'n/a', ''):
        return float('nan'), float('nan')
    if text.startswith('[') and ']' in text:
        inner = text[1:text.index(']')].strip()
        parts = [p.strip() for p in inner.replace(';', ',').split(',') if p.strip()]
        if len(parts) >= 2:
            try:
                low, high = float(parts[0]), float(parts[1])
                if np.isfinite(low) and np.isfinite(high):
                    return low, high
            except (TypeError, ValueError):
                pass
    return float('nan'), float('nan')


def compact_bootstrap_ci_column(
    metric: str,
    split: str,
    *,
    use_pipe: bool = False,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
) -> str:
    """CSV header for the compact interval cell.

    Survival: ``Harrell C-index 95% CI | Test`` (``use_pipe=True``).
    Classification / Regression: ``Accuracy 95% CI Test`` (``use_pipe=False``).
    """
    pct = bootstrap_ci_percent(ci_level)
    metric_text = str(metric).strip()
    split_text = str(split).strip().title()
    if use_pipe:
        return f'{metric_text} {pct}% CI | {split_text}'
    return f'{metric_text} {pct}% CI {split_text}'


def compact_ci_columns_from_low_high(
    metrics: Mapping[str, Any],
    split: str,
    *,
    use_pipe: bool = True,
) -> Dict[str, str]:
    """Build compact ``[low, high]`` columns from ``... 95% CI low`` / ``... CI high`` keys."""
    split_text = str(split).strip().title()
    out: Dict[str, str] = {}
    for key in metrics:
        if not str(key).endswith(' CI low'):
            continue
        base = str(key)[: -len(' CI low')]
        high_key = f'{base} CI high'
        if high_key not in metrics:
            continue
        text = format_bootstrap_ci_bracket(metrics.get(key), metrics.get(high_key))
        if text is None:
            continue
        display_key = f'{base} CI | {split_text}' if use_pipe else f'{base} CI {split_text}'
        out[display_key] = text
    return out


def attach_bootstrap_cis_to_metrics(
    metrics: Dict[str, Any],
    ci_dict: Mapping[str, Any],
) -> Dict[str, Any]:
    """Merge bootstrap CI keys into a metrics dict (in-place + return)."""
    if not ci_dict:
        return metrics
    metrics.update(ci_dict)
    return metrics


def format_bootstrap_ci_note(
    *,
    enabled: bool,
    n_bootstrap: int,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
) -> str:
    if not enabled:
        return 'Bootstrap CIs: off'
    pct = bootstrap_ci_percent(ci_level)
    return f'Bootstrap {pct}% CIs: n={int(n_bootstrap)} (eval-set resample; predictions not refit)'


def _finite_row_value(row: Mapping[str, Any], *column_names: str) -> float:
    for col in column_names:
        if col not in row:
            continue
        try:
            val = float(row[col])
        except (TypeError, ValueError):
            continue
        if np.isfinite(val):
            return val
    return float('nan')


def _row_is_missing(row: Optional[Mapping[str, Any]]) -> bool:
    """True when *row* has no metric keys. Pandas Series is truthy-ambiguous."""
    if row is None:
        return True
    try:
        return len(row) == 0
    except TypeError:
        return not bool(row)


def bootstrap_ci_bounds_from_row(
    row: Optional[Mapping[str, Any]],
    metric_name: str,
    split: str,
    *,
    ci_level: int = 95,
) -> Tuple[float, float]:
    """Read ``(low, high)`` from a Final_Results row (pipe or space headers)."""
    if _row_is_missing(row):
        return float('nan'), float('nan')
    split_text = str(split).strip().title()
    metric = str(metric_name).strip()
    pct = int(ci_level)
    compact_keys = (
        f'{metric} {pct}% CI | {split_text}',
        f'{metric} {pct}% CI {split_text}',
    )
    for key in compact_keys:
        if key not in row:
            continue
        low, high = parse_bootstrap_ci_bracket(row[key])
        if np.isfinite(low) and np.isfinite(high):
            return low, high
    low = _finite_row_value(
        row,
        f'{metric} {pct}% CI low | {split_text}',
        f'{metric} {pct}% CI low {split_text}',
    )
    high = _finite_row_value(
        row,
        f'{metric} {pct}% CI high | {split_text}',
        f'{metric} {pct}% CI high {split_text}',
    )
    if np.isfinite(low) and np.isfinite(high):
        return low, high
    return float('nan'), float('nan')


def bootstrap_ci_bounds_or_none(
    row: Optional[Mapping[str, Any]],
    metric_name: str,
    split: str,
    *,
    ci_level: int = 95,
) -> Optional[Tuple[float, float]]:
    low, high = bootstrap_ci_bounds_from_row(
        row, metric_name, split, ci_level=ci_level,
    )
    if np.isfinite(low) and np.isfinite(high):
        return low, high
    return None


def compact_ci_text_from_row(
    row: Optional[Mapping[str, Any]],
    metric_name: str,
    split: str,
    *,
    ci_level: int = 95,
) -> Optional[str]:
    """Compact ``[low, high]`` from a results row, or ``None`` if missing."""
    bound = bootstrap_ci_bounds_or_none(row, metric_name, split, ci_level=ci_level)
    if bound is None:
        return None
    return format_bootstrap_ci_bracket(bound[0], bound[1])


def metric_display_with_ci(
    point: Any,
    row: Optional[Mapping[str, Any]],
    metric_name: str,
    split: str,
    *,
    format_point,
) -> Any:
    """Keep the point estimate; append `` [low, high]`` when a CI cell exists."""
    ci = compact_ci_text_from_row(row, metric_name, split)
    if not ci:
        return point
    try:
        text = format_point(point)
    except (TypeError, ValueError):
        text = str(point)
    return f'{text} {ci}'


def numeric_point_from_display(value: Any) -> float:
    """Recover the point estimate from a raw number or ``0.70 [0.6100, 0.7800]``."""
    if value is None:
        return float('nan')
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return float('nan')
    token = text.split()[0]
    try:
        return float(token)
    except (TypeError, ValueError):
        return float('nan')


def row_has_bootstrap_ci(row: Optional[Mapping[str, Any]]) -> bool:
    if _row_is_missing(row):
        return False
    return any('95% CI' in str(key) for key in row.keys())


BOOTSTRAP_CI_RESULTS_NOTE = 'Bootstrap 95% CIs: eval-set resample (predictions not refit)'


def asymmetric_ci_errors(
    point: float,
    low: float,
    high: float,
) -> Optional[Tuple[float, float]]:
    """Return ``(err_below, err_above)`` for matplotlib error bars, or ``None``."""
    try:
        p = float(point)
        lo = float(low)
        hi = float(high)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(p) and np.isfinite(lo) and np.isfinite(hi)):
        return None
    return max(0.0, p - lo), max(0.0, hi - p)


def ci_error_matrix(
    points: Sequence[float],
    bounds: Sequence[Optional[Tuple[float, float]]],
) -> Optional[np.ndarray]:
    """Build a ``(2, n)`` asymmetric error matrix for ``ax.bar(..., yerr=...)``."""
    n = len(points)
    if n == 0 or len(bounds) != n:
        return None
    below = np.zeros(n, dtype=float)
    above = np.zeros(n, dtype=float)
    any_ci = False
    for i, (point, bound) in enumerate(zip(points, bounds)):
        if bound is None:
            continue
        errs = asymmetric_ci_errors(point, bound[0], bound[1])
        if errs is None:
            continue
        below[i], above[i] = errs
        any_ci = True
    if not any_ci:
        return None
    return np.vstack([below, above])


def series_has_bootstrap_ci(
    *series: Optional[Sequence[Optional[Tuple[float, float]]]],
) -> bool:
    for bounds in series:
        if not bounds:
            continue
        if any(b is not None for b in bounds):
            return True
    return False


def bootstrap_ci_legend_handle():
    """Legend marker that reads as error-bar whiskers (not a colored bar)."""
    from matplotlib.lines import Line2D

    return Line2D(
        [0],
        [0],
        color=BOOTSTRAP_CI_ERROR_KW['ecolor'],
        linestyle='None',
        marker='|',
        markersize=14,
        markeredgewidth=1.7,
        alpha=float(BOOTSTRAP_CI_ERROR_KW.get('alpha', 0.85)),
        label=BOOTSTRAP_CI_LEGEND_LABEL,
    )
