# -*- coding: utf-8 -*-
"""
Survival evaluation metrics.

Harrell C-index, Uno IPCW C-index, time-dependent AUC, integrated Brier score,
survival calibration (mean calibration, calibration slope, ICI), and stdca
decision curves at evaluation horizons.
Uses lifelines where possible; scikit-survival for Uno / AUC / IBS when installed.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.results.bootstrap_ci import (  # noqa: E402
    BOOTSTRAP_CI_LEVEL,
    DEFAULT_BOOTSTRAP_CI,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    attach_bootstrap_cis_to_metrics,
    compact_ci_columns_from_low_high,
    percentile_ci_from_replicates,
)

logger = logging.getLogger(__name__)

# Default evaluation horizons (days), aligned with common clinical reporting (cf. TAVI-style 1y-5y)
DEFAULT_EVAL_TIMES: np.ndarray = np.array([365.0, 730.0, 1095.0, 1460.0, 1825.0])
DEFAULT_EVAL_TIME_LABELS: Tuple[str, ...] = ('1y', '2y', '3y', '4y', '5y')


def _as_arrays(
    duration: Union[pd.Series, np.ndarray],
    event: Union[pd.Series, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    return d, e


def _weighted_logrank_p_value(
    duration_a: np.ndarray,
    event_a: np.ndarray,
    duration_b: np.ndarray,
    event_b: np.ndarray,
    weightings: Optional[str],
) -> Tuple[float, float]:
    """Run a two-sample log-rank variant; return (test_statistic, p_value)."""
    if len(duration_a) < 1 or len(duration_b) < 1:
        return float('nan'), float('nan')
    try:
        from lifelines.statistics import logrank_test
    except ImportError:
        return float('nan'), float('nan')

    try:
        result = logrank_test(
            duration_a,
            duration_b,
            event_observed_A=event_a,
            event_observed_B=event_b,
            weightings=weightings,
        )
        stat = float(getattr(result, 'test_statistic', np.nan))
        pval = float(getattr(result, 'p_value', np.nan))
        return stat, pval
    except Exception as exc:
        logger.debug('Log-rank test (weightings=%s) failed: %s', weightings, exc)
        return float('nan'), float('nan')


def kaplan_meier_group_comparison_metrics(
    duration_a: Union[pd.Series, np.ndarray],
    event_a: Union[pd.Series, np.ndarray],
    duration_b: Union[pd.Series, np.ndarray],
    event_b: Union[pd.Series, np.ndarray],
    *,
    comparison_label: str = 'Train vs Test',
) -> Dict[str, float]:
    """
    PDF metrics for descriptive Kaplan-Meier comparing two cohorts (here usually
    train vs test split).

    Uses lifelines logrank_test: standard log-rank, wilcoxon (Gehan-Wilcoxon;
    emphasizes early events) or tarone-ware (emphasizes later events).
    """
    d_a, e_a = _as_arrays(duration_a, event_a)
    d_b, e_b = _as_arrays(duration_b, event_b)

    out: Dict[str, float] = {}
    variants = (
        ('Log-rank', None),
        ('Wilcoxon', 'wilcoxon'),
        ('Tarone-Ware', 'tarone-ware'),
    )
    for label, weightings in variants:
        stat, pval = _weighted_logrank_p_value(d_a, e_a, d_b, e_b, weightings)
        out[f'Cohort comparison | {label} statistic'] = stat
        out[f'Cohort comparison | {label} p-value'] = pval

    return out


def build_kaplan_meier_combo_metrics(
    duration_train: Union[pd.Series, np.ndarray],
    event_train: Union[pd.Series, np.ndarray],
    duration_test: Union[pd.Series, np.ndarray],
    event_test: Union[pd.Series, np.ndarray],
    *,
    median_train: Optional[float] = None,
    median_test: Optional[float] = None,
    cohort_comparison_label: str = 'Train vs Test',
    median_external: Optional[float] = None,
    duration_external: Optional[Union[pd.Series, np.ndarray]] = None,
    event_external: Optional[Union[pd.Series, np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    All PDF-listed measurable metrics for a Kaplan-Meier pipeline combination.

    Per-split: median survival on train, test, and external when provided.
    Cohort comparison: one log-rank / Wilcoxon / Tarone-Ware result each (train vs test).
    """
    row: Dict[str, Any] = {
        'Median survival | Train': median_train,
        'Median survival | Test': median_test,
    }
    if median_external is not None or duration_external is not None or event_external is not None:
        row['Median survival | External'] = median_external
    row.update(
        kaplan_meier_group_comparison_metrics(
            duration_train,
            event_train,
            duration_test,
            event_test,
            comparison_label=cohort_comparison_label,
        )
    )
    return row


def nelson_aalen_group_comparison_metrics(
    duration_a: Union[pd.Series, np.ndarray],
    event_a: Union[pd.Series, np.ndarray],
    duration_b: Union[pd.Series, np.ndarray],
    event_b: Union[pd.Series, np.ndarray],
    *,
    comparison_label: str = 'Train vs Test',
) -> Dict[str, float]:
    """
    PDF metrics for descriptive Nelson-Aalen: standard log-rank only (train vs test).
    """
    d_a, e_a = _as_arrays(duration_a, event_a)
    d_b, e_b = _as_arrays(duration_b, event_b)
    stat, pval = _weighted_logrank_p_value(d_a, e_a, d_b, e_b, None)
    return {
        'Cohort comparison | Log-rank statistic': stat,
        'Cohort comparison | Log-rank p-value': pval,
    }


def build_nelson_aalen_combo_metrics(
    duration_train: Union[pd.Series, np.ndarray],
    event_train: Union[pd.Series, np.ndarray],
    duration_test: Union[pd.Series, np.ndarray],
    event_test: Union[pd.Series, np.ndarray],
    *,
    cumulative_hazard_train: Optional[float] = None,
    cumulative_hazard_test: Optional[float] = None,
    cohort_comparison_label: str = 'Train vs Test',
    cumulative_hazard_external: Optional[float] = None,
    duration_external: Optional[Union[pd.Series, np.ndarray]] = None,
    event_external: Optional[Union[pd.Series, np.ndarray]] = None,
) -> Dict[str, Any]:
    """All PDF-listed measurable metrics for a Nelson-Aalen pipeline combination."""
    row: Dict[str, Any] = {
        'Cumulative hazard | Train': cumulative_hazard_train,
        'Cumulative hazard | Test': cumulative_hazard_test,
    }
    if cumulative_hazard_external is not None or duration_external is not None or event_external is not None:
        row['Cumulative hazard | External'] = cumulative_hazard_external
    row.update(
        nelson_aalen_group_comparison_metrics(
            duration_train,
            event_train,
            duration_test,
            event_test,
            comparison_label=cohort_comparison_label,
        )
    )
    return row


def harrell_c_index(
    duration: Union[pd.Series, np.ndarray],
    event: Union[pd.Series, np.ndarray],
    risk_scores: np.ndarray,
) -> float:
    """
    Harrell concordance index from pipeline risk scores (higher = worse prognosis).

    Risk is negated before ``lifelines.utils.concordance_index``, which expects
    higher score = longer survival (as ``-predict_partial_hazard`` in the
    lifelines Cox example). NaN with fewer than 2 subjects, no events, or no
    admissible pairs. A Spearman proxy is used only when lifelines is missing.
    """
    d, e = _as_arrays(duration, event)
    risk = np.asarray(risk_scores, dtype=float).ravel()
    if len(d) < 2 or len(risk) != len(d) or not np.any(np.asarray(e) == 1):
        return float('nan')
    # lifelines: higher predicted score should align with longer event time.
    lifelines_scores = -risk
    try:
        from lifelines.utils import concordance_index
    except ImportError:
        logger.warning('lifelines not installed; Harrell C-index approximated by Spearman correlation.')
        try:
            from scipy.stats import spearmanr
            corr, _ = spearmanr(d, lifelines_scores)
            if np.isnan(corr):
                return float('nan')
            return float(max(0.0, min(1.0, (corr + 1.0) / 2.0)))
        except Exception:
            return float('nan')
    try:
        return float(concordance_index(d, lifelines_scores, event_observed=e))
    except (ZeroDivisionError, ValueError):
        return float('nan')


def harrell_c_index_defined(duration, event) -> bool:
    """True when the split has at least one admissible pair for Harrell C."""
    d, e = _as_arrays(duration, event)
    return bool(np.isfinite(harrell_c_index(d, e, np.zeros(len(d)))))


def cv_defined_fold_mask(cv, X, y, duration, event) -> np.ndarray:
    """Per CV fold: True when Harrell C is defined on that fold's validation rows."""
    d, e = _as_arrays(duration, event)
    return np.array([
        harrell_c_index_defined(d[test], e[test])
        for _train, test in cv.split(X, y)
    ], dtype=bool)


def cv_scores_over_defined_folds(cv_results, defined) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and SD of each candidate's fold scores, skipping folds where C is undefined.

    A failed fit on a defined fold keeps the candidate's mean NaN.
    """
    defined = np.asarray(defined, dtype=bool)
    scores = np.column_stack([
        np.asarray(cv_results[f'split{k}_test_score'], dtype=float)
        for k in range(defined.size)
    ])[:, defined]
    if scores.shape[1] == 0:
        nan = np.full(scores.shape[0], np.nan)
        return nan, nan
    return scores.mean(axis=1), scores.std(axis=1)


def make_cv_refit_over_defined_folds(defined):
    """``refit`` callable for GridSearchCV / RandomizedSearchCV (best mean over defined folds)."""
    def _refit(cv_results) -> int:
        means, _sd = cv_scores_over_defined_folds(cv_results, defined)
        if not np.any(np.isfinite(means)):
            return 0
        return int(np.nanargmax(means))
    return _refit


def log_harrell_uno_orientation_warning(
    harrell: float,
    uno: float,
    *,
    model_name: str = '',
    split: str = '',
) -> None:
    """Warn when Harrell and Uno look like complements (risk sign / library mismatch)."""
    if not (np.isfinite(harrell) and np.isfinite(uno)):
        return
    if abs((harrell + uno) - 1.0) >= 0.05:
        return
    if 0.45 <= harrell <= 0.55:
        return
    label = f'{model_name} {split}'.strip() or 'pipeline'
    print(
        f'[SURVIVAL] Warning: Harrell and Uno are near-complements on {label} '
        f'(Harrell={harrell:.3f}, Uno={uno:.3f}) - check risk score orientation.',
    )


def _sksurv_available() -> bool:
    try:
        from sksurv.metrics import concordance_index_ipcw  # noqa: F401
        from sksurv.metrics import cumulative_dynamic_auc  # noqa: F401
        from sksurv.metrics import integrated_brier_score  # noqa: F401
        return True
    except ImportError:
        return False


def log_survival_metrics_environment() -> None:
    """Print which Python is running and whether scikit-survival metrics can load."""
    import sys
    sk = _sksurv_available()
    print(f'[SURVIVAL] Python executable: {sys.executable}')
    print(
        '[SURVIVAL] scikit-survival metrics: '
        + ('available' if sk else 'NOT available (Uno / td-AUC / IBS will be empty)'),
    )
    if not sk:
        print(
            '[SURVIVAL] Install into this interpreter with: '
            f'"{sys.executable}" -m pip install scikit-survival',
        )


def _structured_y(duration: np.ndarray, event: np.ndarray):
    from sksurv.util import Surv
    e = np.asarray(event, dtype=int).ravel()
    d = np.asarray(duration, dtype=float).ravel()
    # True = event observed (1), False = censored (0)
    return Surv.from_arrays(e != 0, d)


def _max_followup_time(duration: np.ndarray) -> float:
    d = np.asarray(duration, dtype=float).ravel()
    return float(np.max(d)) if len(d) else 0.0


def resolve_eval_times(
    duration_train: Union[pd.Series, np.ndarray],
    eval_times: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Horizons for td-AUC, IBS, and calibration plots, clipped to cohort follow-up.

    Uses default 1y-5y (days) when enough follow-up exists; otherwise spreads
    horizons across the observed range instead of keeping invalid fixed years.
    """
    times, _notes = resolve_eval_times_with_notes(duration_train, eval_times)
    return times


def _dedupe_horizon_labels(times: np.ndarray) -> Tuple[np.ndarray, int]:
    """Sorted horizons keeping the first of any that share a display label
    (e.g. 400.2 and 400.7 d both become '400d'), whose per-horizon results would
    otherwise overwrite each other. Returns (kept, number merged)."""
    try:
        from survival_config import label_for_eval_time_days
    except ImportError:
        return np.sort(times), 0
    kept, seen = [], set()
    for t in np.sort(np.asarray(times, dtype=float)):
        label = label_for_eval_time_days(t)
        if label in seen:
            continue
        seen.add(label)
        kept.append(t)
    return np.asarray(kept, dtype=float), int(len(times) - len(kept))


def resolve_eval_times_with_notes(
    duration_train: Union[pd.Series, np.ndarray],
    eval_times: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Like ``resolve_eval_times`` but also returns user-facing warning notes."""
    notes: List[str] = []
    d = np.asarray(duration_train, dtype=float).ravel()
    d = d[np.isfinite(d) & (d > 0)]
    upper = _max_followup_time(d)
    candidates = np.asarray(
        eval_times if eval_times is not None else DEFAULT_EVAL_TIMES,
        dtype=float,
    ).ravel()
    if upper <= 0 or candidates.size == 0:
        if candidates.size == 0:
            notes.append('No evaluation horizons were provided.')
        return candidates, notes

    candidates, merged = _dedupe_horizon_labels(candidates)
    if merged:
        notes.append(
            f'Merged {merged} horizon(s) sharing a day label with another horizon.',
        )
    margin = max(1e-6, upper * 1e-9)
    limit = upper - margin
    ok = candidates[candidates < limit]
    dropped = candidates[candidates >= limit]
    if dropped.size:
        notes.append(
            f'Dropped {int(dropped.size)} horizon(s) at or beyond max train follow-up '
            f'({upper:.4g} d): {[int(t) if float(t) == int(t) else round(float(t), 1) for t in dropped]}.',
        )
    if ok.size >= 1:
        if ok.size < candidates.size:
            notes.append(
                f'Using {int(ok.size)} of {int(candidates.size)} requested horizon(s) '
                f'within follow-up: {[int(t) if float(t) == int(t) else round(float(t), 1) for t in ok]}.',
            )
        return ok, notes

    alt = suggest_eval_times_from_followup(d)
    notes.append(
        f'No requested horizon fits follow-up; '
        f'switched to auto horizons from follow-up: '
        f'{[int(t) if float(t) == int(t) else round(float(t), 1) for t in alt]}.',
    )
    return alt, notes


def _fmt_horizons(times) -> list:
    return [int(t) if float(t) == int(t) else round(float(t), 1) for t in times]


def drop_horizons_before_first_event(
    eval_times: Sequence[float],
    cohorts: Sequence[Tuple[Any, Any]],
) -> Tuple[np.ndarray, List[str]]:
    """Drop horizons earlier than the first observed event in any of ``cohorts``
    ((duration, event) pairs, e.g. train and test): with no event yet, td-AUC is
    undefined and Brier / calibration are trivial. Cohorts without events are ignored."""
    times = np.asarray(eval_times, dtype=float).ravel()
    first_events = []
    for duration, event in cohorts:
        if duration is None or event is None:
            continue
        d = np.asarray(duration, dtype=float).ravel()
        e = np.asarray(event, dtype=float).ravel()
        if d.size != e.size:
            continue
        observed = d[np.isfinite(d) & (e == 1)]
        if observed.size:
            first_events.append(float(observed.min()))
    if not first_events or times.size == 0:
        return times, []
    first = max(first_events)
    kept = times[times >= first]
    if kept.size == times.size:
        return times, []
    return kept, [
        f'Dropped {int(times.size - kept.size)} horizon(s) before the first event in train/test '
        f'({first:.4g} d): {_fmt_horizons(times[times < first])}.',
    ]


def suggest_eval_times_from_followup(
    duration: Union[pd.Series, np.ndarray],
    event: Optional[Union[pd.Series, np.ndarray]] = None,
    *,
    percentiles: Sequence[float] = (10.0, 30.0, 50.0, 70.0, 90.0),
) -> np.ndarray:
    """
    Data-driven horizons (days) as percentiles of observed event times (rows with
    an event when ``event`` is given, else all observed follow-up).

    Percentiles, rather than fixed clinical days or fractions of max follow-up,
    keep horizons away from the tail where few subjects remain at risk and
    td-AUC / IBS / calibration estimates get unstable.
    """
    d_all = np.asarray(duration, dtype=float).ravel()
    finite = np.isfinite(d_all) & (d_all > 0)
    d = d_all[finite]
    if event is not None:
        e = np.asarray(event, dtype=int).ravel()
        if e.size == d_all.size:
            event_mask = finite & (e == 1)
            if int(event_mask.sum()) >= 2:
                d = d_all[event_mask]

    if d.size == 0:
        return np.asarray(DEFAULT_EVAL_TIMES, dtype=float)

    upper = _max_followup_time(d_all[finite])
    margin = max(1e-6, upper * 1e-9)
    limit = upper - margin
    # Whole days, so tied event times and sub-day gaps cannot yield
    # duplicate horizons or colliding 'NNNd' labels.
    times = np.unique(np.round(np.percentile(d, list(percentiles))))
    times = times[(times > 1.0) & (times < limit)]
    if times.size >= 1:
        print(
            f'[SURVIVAL] Auto evaluation horizons from event-time percentiles '
            f'({percentiles[0]:g}-{percentiles[-1]:g}%): '
            f'{[int(t) for t in times]}.',
        )
        return times
    return np.array([max(limit * 0.5, 1.0), limit], dtype=float)


def resolve_eval_times_for_mode(
    duration_train: Union[pd.Series, np.ndarray],
    *,
    event_train: Optional[Union[pd.Series, np.ndarray]] = None,
    mode: Optional[str] = None,
    eval_times: Optional[Sequence[float]] = None,
    custom_text: str = '',
) -> np.ndarray:
    """Resolve horizons from GUI mode (clinical / short-term / auto / custom)."""
    times, _notes = resolve_eval_times_for_mode_with_notes(
        duration_train,
        event_train=event_train,
        mode=mode,
        eval_times=eval_times,
        custom_text=custom_text,
    )
    return times


def resolve_eval_times_for_mode_with_notes(
    duration_train: Union[pd.Series, np.ndarray],
    *,
    event_train: Optional[Union[pd.Series, np.ndarray]] = None,
    mode: Optional[str] = None,
    eval_times: Optional[Sequence[float]] = None,
    custom_text: str = '',
) -> Tuple[np.ndarray, List[str]]:
    """Resolve horizons and return clipping / auto-fallback notes.

    event_train : when given, Auto mode's percentiles are computed from
        event times only (see ``suggest_eval_times_from_followup``).
    """
    try:
        from survival_config import (
            DEFAULT_EVAL_HORIZON_MODE,
            EVAL_HORIZON_MODE_AUTO,
            eval_times_candidates_for_mode,
            format_auto_horizon_recommendation,
            should_recommend_auto_eval_horizons,
        )
    except ImportError:
        return resolve_eval_times_with_notes(duration_train, eval_times)

    mode_key = (mode or DEFAULT_EVAL_HORIZON_MODE).strip().lower()
    if mode_key == EVAL_HORIZON_MODE_AUTO:
        times = suggest_eval_times_from_followup(duration_train, event_train)
        notes = [
            f'Auto mode: horizons from event-time percentiles '
            f'{[int(t) if float(t) == int(t) else round(float(t), 1) for t in times]}.',
        ]
        return times, notes

    if eval_times is not None:
        candidates = list(eval_times)
    else:
        try:
            candidates = eval_times_candidates_for_mode(mode_key, custom_text=custom_text)
        except ValueError as exc:
            notes = [f'Custom horizons invalid ({exc}); falling back to clinical 1y–5y.']
            return resolve_eval_times_with_notes(duration_train, DEFAULT_EVAL_TIMES)
        if candidates is None:
            times = suggest_eval_times_from_followup(duration_train, event_train)
            return times, [
                f'Auto horizons from event-time percentiles: '
                f'{[int(t) if float(t) == int(t) else round(float(t), 1) for t in times]}.',
            ]

    times, notes = resolve_eval_times_with_notes(duration_train, candidates)
    notes = list(notes or [])
    # Clinical 1y-5y on short follow-up: nudge toward Auto (does not change default).
    try:
        d = np.asarray(duration_train, dtype=float).ravel()
        d = d[np.isfinite(d) & (d > 0)]
        max_fu = float(np.max(d)) if d.size else None
        clipped = any(
            key in n.lower()
            for n in notes
            for key in ('dropped', 'too few', 'switched')
        )
        if clipped and should_recommend_auto_eval_horizons(max_fu, mode_key):
            rec = format_auto_horizon_recommendation(max_fu)
            if rec not in notes:
                notes.append(rec)
    except Exception:
        pass
    return times, notes


def _censor_beyond_followup(
    cap: float,
    duration: np.ndarray,
    event: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Administratively censor subjects followed to ``cap`` or beyond (sksurv IPCW
    needs times below the training follow-up; an event exactly at ``cap`` can meet a
    zero censoring survival there). Unlike dropping them, every subject is kept,
    and contributions at evaluation times below ``cap`` are unchanged."""
    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    late = d >= cap
    return np.where(late, cap, d), np.where(late, 0, e)


def _ipcw_followup_upper_bound(
    duration_train: np.ndarray,
    duration_other: Optional[np.ndarray] = None,
) -> float:
    """Largest td-AUC / IBS horizon allowed by sksurv (strictly below min train/test follow-up)."""
    upper = _max_followup_time(duration_train)
    if duration_other is not None and len(np.asarray(duration_other).ravel()):
        upper = min(upper, _max_followup_time(duration_other))
    return upper


def _clip_eval_times_to_train(
    duration_train: np.ndarray,
    eval_times: Sequence[float],
    duration_other: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Keep horizons strictly below max observed follow-up (train, and test when provided).

    scikit-survival IPCW requires each evaluation time to be below the largest
    observed time in the training (and typically test) cohort. When no requested
    horizon fits, the result is empty and the horizon metrics stay empty (no
    substitute time is reported under a requested horizon's label).
    """
    times = np.asarray(eval_times, dtype=float).ravel()
    upper = _ipcw_followup_upper_bound(duration_train, duration_other)
    if upper <= 0 or len(times) == 0:
        return np.array([], dtype=float)
    margin = max(1e-6, upper * 1e-9)
    limit = upper - margin
    capped = times[times < limit]
    if capped.size == 0:
        logger.debug('No evaluation horizon below the follow-up limit %.4g; horizon metrics left empty.', upper)
    return capped


def _drop_horizons_before_followup(times: np.ndarray, duration_eval) -> np.ndarray:
    """Drop horizons below the shortest follow-up of the evaluated subjects (sksurv
    rejects the whole call otherwise); the remaining horizons are still computed."""
    d = np.asarray(duration_eval, dtype=float).ravel()
    d = d[np.isfinite(d)]
    if d.size == 0:
        return times
    return times[times >= d.min()]


def report_td_auc_horizons(
    duration_train: np.ndarray,
    duration_test: Optional[np.ndarray] = None,
    eval_times: Optional[Sequence[float]] = None,
) -> None:
    """Explain which 1y-5y AUC columns can be filled for this cohort."""
    times = np.asarray(eval_times if eval_times is not None else DEFAULT_EVAL_TIMES, dtype=float)
    labels = _labels_for_times(times)
    upper = _ipcw_followup_upper_bound(duration_train, duration_test)
    margin = max(1e-6, upper * 1e-9)
    limit = upper - margin
    lower = (
        float(np.nanmin(np.asarray(duration_test, dtype=float)))
        if duration_test is not None and len(np.asarray(duration_test).ravel())
        else -np.inf
    )
    ok_labels = [lb for t, lb in zip(times, labels) if lower <= t < limit]
    skip_labels = [lb for t, lb in zip(times, labels) if t >= limit]
    early_labels = [lb for t, lb in zip(times, labels) if t < lower]
    print(
        f'[SURVIVAL] Max follow-up for td-AUC: train={_max_followup_time(duration_train):.4g}'
        + (
            f', test={_max_followup_time(duration_test):.4g}'
            if duration_test is not None and len(np.asarray(duration_test).ravel())
            else ''
        )
        + f' (same unit as duration; horizons assume days: 365, 730, ...).',
    )
    if ok_labels:
        print(f'[SURVIVAL] td-AUC will be computed at: {", ".join(ok_labels)}')
    if skip_labels:
        need = {lb: int(t) for t, lb in zip(times, labels) if lb in skip_labels}
        print(
            f'[SURVIVAL] td-AUC empty for {", ".join(skip_labels)}: '
            f'horizon exceeds max follow-up ({limit:.4g}). '
            f'Need longer follow-up (e.g. {need}) or duration recorded in days.',
        )
    if early_labels:
        print(
            f'[SURVIVAL] td-AUC / Brier empty for {", ".join(early_labels)}: '
            f'horizon is before the shortest test follow-up ({lower:.4g}).',
        )


def log_survival_cohort_eval_context(
    duration_train: Union[pd.Series, np.ndarray],
    event_train: Union[pd.Series, np.ndarray],
    duration_test: Optional[Union[pd.Series, np.ndarray]],
    event_test: Optional[Union[pd.Series, np.ndarray]],
    eval_times: Sequence[float],
    *,
    search_method: str = '',
    cv_method: str = '',
    cv_splits: Optional[int] = None,
) -> None:
    """Log cohort split and search settings used for all survival model evaluations."""
    from survival_validation import survival_split_event_summary

    summary = survival_split_event_summary(event_train, event_test)
    if summary['n_test'] > 0:
        print(
            f'[SURVIVAL] Evaluation context - train: {summary["n_train"]} subjects, '
            f'{summary["events_train"]} events ({summary["censoring_pct_train"]}% censored); '
            f'test: {summary["n_test"]} subjects, '
            f'{summary["events_test"]} events ({summary["censoring_pct_test"]}% censored).',
        )
    else:
        print(
            f'[SURVIVAL] Evaluation context - train: {summary["n_train"]} subjects, '
            f'{summary["events_train"]} events ({summary["censoring_pct_train"]}% censored); '
            'no internal Test split.',
        )
    if search_method or cv_method:
        cv_part = cv_method or 'default'
        if cv_splits is not None:
            cv_part = f'{cv_part} (splits={cv_splits})'
        print(
            f'[SURVIVAL] Hyperparameter search: {search_method or "n/a"}; '
            f'CV scorer = Harrell C-index (risk-oriented); CV = {cv_part}.',
        )
    d_tr = np.asarray(duration_train, dtype=float).ravel()
    d_te = (
        np.asarray(duration_test, dtype=float).ravel()
        if duration_test is not None
        else None
    )
    report_td_auc_horizons(d_tr, d_te, eval_times)


def log_split_metric_availability(
    metrics: Dict[str, float],
    eval_times: Sequence[float],
    *,
    model_name: str,
    split: str,
    n_subjects: int,
) -> None:
    """Log which td-AUC horizons were filled vs empty for one model/split."""
    labels = _labels_for_times(eval_times)
    filled = []
    empty = []
    for lb in labels:
        key = f'AUC {lb}'
        val = metrics.get(key, float('nan'))
        if val is not None and np.isfinite(val):
            filled.append(lb)
        else:
            empty.append(lb)
    if not empty:
        return
    parts = [f'{model_name} {split}: n={n_subjects}']
    if filled:
        parts.append(f'td-AUC at {", ".join(filled)}')
    parts.append(f'empty horizons: {", ".join(empty)}')
    print(f'[SURVIVAL] {"; ".join(parts)}.')


def log_survival_cv_best_score(
    model_name: str,
    search_method: str,
    best_score: float,
) -> None:
    """Log cross-validated Harrell C-index after hyperparameter search."""
    if not np.isfinite(best_score):
        print(f'[SURVIVAL] {model_name} CV best score: unavailable ({search_method}).')
        return
    print(
        f'[SURVIVAL] {model_name} CV best Harrell C-index: {best_score:.4f} '
        f'({search_method}; higher is better).',
    )
    if best_score < 0.45:
        print(
            f'[SURVIVAL] Warning: {model_name} CV score below 0.45 - '
            'weak ranking or check duration units / risk orientation.',
        )


def uno_c_index(
    duration_train: Union[pd.Series, np.ndarray],
    event_train: Union[pd.Series, np.ndarray],
    duration_test: Union[pd.Series, np.ndarray],
    event_test: Union[pd.Series, np.ndarray],
    risk_test: np.ndarray,
) -> float:
    """Uno's concordance index (IPCW), using train for censoring distribution."""
    if not _sksurv_available():
        return float('nan')
    d_tr, e_tr = _as_arrays(duration_train, event_train)
    d_te, e_te = _as_arrays(duration_test, event_test)
    risk = np.asarray(risk_test, dtype=float).ravel()
    if len(d_te) < 2 or len(risk) != len(d_te):
        return float('nan')
    if not np.all(np.isfinite(risk)):
        print('[SURVIVAL] Uno C-index skipped: non-finite risk scores.')
        return float('nan')

    train_max = _max_followup_time(d_tr)
    if train_max <= 0:
        return float('nan')
    d_te, e_te = _censor_beyond_followup(train_max, d_te, e_te)

    try:
        from sksurv.metrics import concordance_index_ipcw
        y_train = _structured_y(d_tr, e_tr)
        y_test = _structured_y(d_te, e_te)
        tau = float(min(train_max, _max_followup_time(d_te))) * (1.0 - 1e-9)
        for tau_arg in (tau, None):
            try:
                result = concordance_index_ipcw(
                    y_train, y_test, risk, tau=tau_arg, tied_tol=1e-8,
                )
                cindex = result[0] if isinstance(result, tuple) else result
                return float(cindex)
            except ValueError:
                continue
        raise ValueError('concordance_index_ipcw failed for all tau settings')
    except Exception as exc:
        print(f'[SURVIVAL] Uno C-index failed: {exc}')
        logger.warning('Uno C-index failed: %s', exc)
        return float('nan')


LIFELINES_AFT_MODEL_NAMES = frozenset({
    'Weibull AFT',
    'Log-Normal AFT',
    'Log-Logistic AFT',
})

_AFT_FITTER_CLASS_NAMES = {
    'Weibull AFT': 'WeibullAFTFitter',
    'Log-Normal AFT': 'LogNormalAFTFitter',
    'Log-Logistic AFT': 'LogLogisticAFTFitter',
}

try:
    from survival_config import SKSURV_ML_MODEL_NAMES, SKSURV_TREE_MODEL_NAMES
except ImportError:
    from .survival_config import SKSURV_ML_MODEL_NAMES, SKSURV_TREE_MODEL_NAMES  # type: ignore

_SKSURV_FITTER_CLASS_NAMES = {
    'Random Survival Forest (RSF)': 'RandomSurvivalForest',
    'Extra Survival Trees': 'ExtraSurvivalTrees',
    'Survival Gradient Boosting Machine (SGBM)': 'GradientBoostingSurvivalAnalysis',
    'Survival Support Vector Machine (SSVM)': 'FastSurvivalSVM',
}

_SKSURV_FITTER_SUBMODULES = {
    'Random Survival Forest (RSF)': 'ensemble',
    'Extra Survival Trees': 'ensemble',
    'Survival Gradient Boosting Machine (SGBM)': 'ensemble',
    'Survival Support Vector Machine (SSVM)': 'svm',
}


def extract_cox_ph_fitter(fitted_pipeline) -> Any:
    """Return the fitted lifelines ``CoxPHFitter`` from a survival pipeline, or None."""
    if not hasattr(fitted_pipeline, 'named_steps'):
        return None
    surv_step = fitted_pipeline.named_steps.get('survival_model')
    if surv_step is None or getattr(surv_step, 'model_name', '') != 'Cox Proportional Hazards':
        return None
    fitted = getattr(surv_step, '_fitted', None)
    if fitted is None:
        return None
    try:
        from lifelines import CoxPHFitter
        if isinstance(fitted, CoxPHFitter):
            return fitted
    except ImportError:
        pass
    return None


# Outcome column names in lifelines frames: reserved so a covariate named
# 'duration' or 'event' is not overwritten by the outcome.
LIFELINES_DURATION_COL = '__qml_duration__'
LIFELINES_EVENT_COL = '__qml_event__'


def lifelines_outcome_frame(X: pd.DataFrame, duration, event) -> pd.DataFrame:
    """Covariates plus outcome under the reserved lifelines column names."""
    clash = [c for c in (LIFELINES_DURATION_COL, LIFELINES_EVENT_COL) if c in X.columns]
    if clash:
        raise ValueError(f'Feature names {clash} are reserved for the survival outcome.')
    df = X.copy()
    df[LIFELINES_DURATION_COL] = np.asarray(duration, dtype=float)
    df[LIFELINES_EVENT_COL] = np.asarray(event, dtype=int)
    return df


def build_survival_training_frame(
    fitted_pipeline,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    """Preprocessed covariates plus duration/event (training frame for fitted survival models)."""
    try:
        Xt = _transform_pipeline_features(fitted_pipeline, X_train)
        if not isinstance(Xt, pd.DataFrame):
            Xt = pd.DataFrame(np.asarray(Xt), index=X_train.index)
        return lifelines_outcome_frame(Xt, y_train['duration'], y_train['event'])
    except Exception as exc:
        logger.warning('Survival training frame build failed: %s', exc)
        return None


def build_cox_ph_training_frame(
    fitted_pipeline,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    """Alias for :func:`build_survival_training_frame` (Cox PH diagnostics)."""
    return build_survival_training_frame(fitted_pipeline, X_train, y_train)


def compute_cox_ph_fit_metrics(
    cph: Any,
    train_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    PDF / matrix metrics from a fitted Cox PH model (training data only).

    Includes partial AIC/BIC, log-likelihood ratio test vs null, and Schoenfeld PH test.
    """
    out: Dict[str, Any] = {
        'Cox partial likelihood ratio statistic': float('nan'),
        'Cox partial likelihood ratio p-value': float('nan'),
        'Cox AIC (partial)': float('nan'),
        'Cox BIC (partial)': float('nan'),
        'Cox Schoenfeld global p-value': float('nan'),
    }
    if cph is None or train_df is None or train_df.empty:
        return out

    try:
        out['Cox AIC (partial)'] = float(cph.AIC_partial_)
    except Exception as exc:
        logger.debug('Cox AIC failed: %s', exc)

    try:
        n_params = len(getattr(cph, 'params_', []))
        n_obs = len(train_df)
        ll = float(getattr(cph, 'log_likelihood_', np.nan))
        if np.isfinite(ll) and n_obs > 0:
            out['Cox BIC (partial)'] = float(-2.0 * ll + n_params * np.log(n_obs))
    except Exception as exc:
        logger.debug('Cox BIC failed: %s', exc)

    try:
        lr = cph.log_likelihood_ratio_test()
        stat = getattr(lr, 'test_statistic', None)
        pval = getattr(lr, 'p_value', None)
        if stat is not None:
            out['Cox partial likelihood ratio statistic'] = float(stat)
        if pval is not None:
            out['Cox partial likelihood ratio p-value'] = float(pval)
    except Exception as exc:
        logger.debug('Cox partial LR test failed: %s', exc)

    try:
        from lifelines.statistics import proportional_hazard_test

        ph = proportional_hazard_test(cph, train_df, time_transform='rank')
        global_p = getattr(ph, 'p_value', None)
        if global_p is not None:
            try:
                out['Cox Schoenfeld global p-value'] = float(np.asarray(global_p).ravel()[0])
            except (TypeError, ValueError, IndexError):
                pass
        if not np.isfinite(out['Cox Schoenfeld global p-value']) and hasattr(ph, 'summary'):
            summary = ph.summary
            p_cols = [c for c in summary.columns if str(c).lower() in ('p', 'p-value', '-log2(p)')]
            if p_cols:
                p_series = summary[p_cols[0]]
                p_vals = pd.to_numeric(p_series, errors='coerce').dropna()
                if len(p_vals):
                    out['Cox Schoenfeld global p-value'] = float(p_vals.min())
    except Exception as exc:
        logger.debug('Cox Schoenfeld test failed: %s', exc)

    return out


def compute_cox_ph_pipeline_fit_metrics(
    fitted_pipeline,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
) -> Dict[str, Any]:
    """Cox PH model-fit metrics for ``Final_Results.csv`` (fit on train split)."""
    return prepare_cox_ph_diagnostics(
        fitted_pipeline, X_train, y_train,
    ).get('fit_metrics') or {}


def prepare_cox_ph_diagnostics(
    fitted_pipeline,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Extract Cox fitter + training frame once for metrics / coefficients / plots.

    Returns ``{'fitter', 'train_df', 'fit_metrics'}``.
    """
    cph = extract_cox_ph_fitter(fitted_pipeline)
    if cph is None:
        return {'fitter': None, 'train_df': None, 'fit_metrics': {}}
    train_df = build_survival_training_frame(fitted_pipeline, X_train, y_train)
    metrics = (
        compute_cox_ph_fit_metrics(cph, train_df)
        if train_df is not None
        else {}
    )
    return {'fitter': cph, 'train_df': train_df, 'fit_metrics': metrics}


def _match_summary_column(columns: Sequence[Any], *needles: str) -> Optional[str]:
    """Find the first column whose lowercased name contains any *needle*."""
    for col in columns:
        cl = str(col).strip().lower()
        for needle in needles:
            if needle in cl:
                return str(col)
    return None


def cox_ph_coefficient_dataframe(cph: Any) -> pd.DataFrame:
    """
    Normalized Cox PH coefficient table from a fitted ``CoxPHFitter``.

    Columns: covariate, coef, hazard_ratio, coef_lower_95, coef_upper_95,
    hr_lower_95, hr_upper_95. No p-value: a Wald p-value would ignore the
    elastic-net shrinkage and pipeline feature selection, so it is not valid.
    """
    empty = pd.DataFrame(
        columns=[
            'covariate', 'coef', 'hazard_ratio', 'coef_lower_95', 'coef_upper_95',
            'hr_lower_95', 'hr_upper_95',
        ],
    )
    if cph is None:
        return empty

    summary = getattr(cph, 'summary', None)
    if summary is None or not isinstance(summary, pd.DataFrame) or summary.empty:
        return empty

    df = summary.copy()
    df.index = df.index.astype(str)
    df = df.reset_index().rename(columns={'index': 'covariate'})

    col_coef = _match_summary_column(df.columns, 'coef')
    col_hr = _match_summary_column(df.columns, 'exp(coef)', 'hazard ratio')
    col_coef_lo = _match_summary_column(df.columns, 'coef lower 95')
    col_coef_hi = _match_summary_column(df.columns, 'coef upper 95')
    col_hr_lo = _match_summary_column(df.columns, 'exp(coef) lower 95')
    col_hr_hi = _match_summary_column(df.columns, 'exp(coef) upper 95')

    out = pd.DataFrame({'covariate': df['covariate'].astype(str)})
    if col_coef:
        out['coef'] = pd.to_numeric(df[col_coef], errors='coerce')
        if col_hr:
            out['hazard_ratio'] = pd.to_numeric(df[col_hr], errors='coerce')
        else:
            out['hazard_ratio'] = np.exp(out['coef'])
    if col_coef_lo:
        out['coef_lower_95'] = pd.to_numeric(df[col_coef_lo], errors='coerce')
    if col_coef_hi:
        out['coef_upper_95'] = pd.to_numeric(df[col_coef_hi], errors='coerce')
    if col_hr_lo:
        out['hr_lower_95'] = pd.to_numeric(df[col_hr_lo], errors='coerce')
    elif col_coef_lo:
        out['hr_lower_95'] = np.exp(out['coef_lower_95'])
    if col_hr_hi:
        out['hr_upper_95'] = pd.to_numeric(df[col_hr_hi], errors='coerce')
    elif col_coef_hi:
        out['hr_upper_95'] = np.exp(out['coef_upper_95'])

    return out.dropna(subset=['coef'], how='all')


def extract_cox_ph_coefficient_dataframe(fitted_pipeline) -> pd.DataFrame:
    """Cox PH coefficient table from a fitted survival pipeline."""
    return cox_ph_coefficient_dataframe(extract_cox_ph_fitter(fitted_pipeline))


def build_cox_coefficients_payload(
    cph: Any,
    *,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    storage_id: str,
) -> Dict[str, Any]:
    """Structured Cox coefficient table for ``Cox_Coefficients.json``."""
    model_name = 'Cox Proportional Hazards'
    payload: Dict[str, Any] = {
        'model': model_name,
        'feature_selection': feature_selection,
        'scaling_method': scaling_method,
        'imputation': imputation,
        'storage_id': storage_id,
        'coefficients': [],
    }
    if cph is None:
        return payload

    fit_metrics: Dict[str, Any] = {}
    try:
        fit_metrics['Cox AIC (partial)'] = float(cph.AIC_partial_)
    except Exception:
        pass
    payload['aic_partial'] = fit_metrics.get('Cox AIC (partial)')

    coef_df = cox_ph_coefficient_dataframe(cph)
    for _, row in coef_df.iterrows():
        entry: Dict[str, Any] = {'covariate': str(row['covariate'])}
        for col in coef_df.columns:
            if col == 'covariate':
                continue
            val = row[col]
            entry[col] = _coerce_summary_value(val)
        payload['coefficients'].append(entry)

    return payload


def lifelines_lambda_covariate_names(fitted: Any) -> List[Any]:
    """Covariate names of the AFT location block (Weibull ``lambda_``, Log-Normal ``mu_``,
    Log-Logistic ``alpha_``), without ``Intercept`` which lifelines adds itself."""
    params = getattr(fitted, 'params_', None)
    if params is None:
        return []
    idx = params.index
    if isinstance(idx, pd.MultiIndex):
        # Keep original label types (int vs str). Lifelines matches columns by identity;
        # stringifying RangeIndex labels breaks predict after sklearn Pipeline ndarray steps.
        location = idx[0][0] if len(idx) else None
        return [
            level[1] for level in idx
            if level[0] == location and str(level[1]) != 'Intercept'
        ]
    return [c for c in idx if str(c) != 'Intercept']


def lifelines_fitted_covariate_names(fitted: Any, model_name: str) -> List[Any]:
    """Column names expected by lifelines ``predict_*`` for Cox PH or AFT.

    Labels are returned with the same types stored on the fitter (do not force ``str``).
    """
    if model_name in LIFELINES_AFT_MODEL_NAMES:
        return lifelines_lambda_covariate_names(fitted)
    if model_name == 'Cox Proportional Hazards':
        params = getattr(fitted, 'params_', None)
        if params is None:
            return []
        return list(params.index)
    return []


def align_lifelines_predictors(
    X: Union[pd.DataFrame, np.ndarray],
    fitted: Any,
    model_name: str,
) -> pd.DataFrame:
    """
    Align preprocessed features to the fitted lifelines model columns.

    Pipeline steps often return ndarray; lifelines stores integer or feature names at fit
    (AFT: sorted). Columns are matched by name (as strings); positional rename is used
    only when the counts match and no name overlaps.
    """
    expected = lifelines_fitted_covariate_names(fitted, model_name)
    if not expected:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        arr = np.atleast_2d(np.asarray(X, dtype=float))
        return pd.DataFrame(arr)

    if not isinstance(X, pd.DataFrame):
        arr = np.atleast_2d(np.asarray(X, dtype=float))
        if arr.shape[1] == len(expected):
            # Positional labels '0', '1', ... are matched by name below (sorted at fit).
            X = pd.DataFrame(arr)
        elif arr.shape[1] < len(expected):
            pad = np.zeros((arr.shape[0], len(expected) - arr.shape[1]), dtype=float)
            arr = np.hstack([arr, pad])
            return pd.DataFrame(arr, columns=expected)
        else:
            return pd.DataFrame(arr[:, : len(expected)], columns=expected)

    if list(X.columns) == expected:
        return X.copy()
    # Match by name first: lifelines AFT stores covariates sorted, not in input order.
    by_name = {str(c): c for c in X.columns}
    if len(by_name) == X.shape[1] and all(str(c) in by_name for c in expected):
        aligned = X[[by_name[str(c)] for c in expected]].copy()
        aligned.columns = expected
        return aligned
    overlap = [c for c in expected if str(c) in by_name]
    if X.shape[1] == len(expected) and not overlap:
        return pd.DataFrame(
            np.asarray(X.values, dtype=float),
            columns=expected,
            index=X.index,
        )
    if not overlap:
        # Zero-filling every covariate gives constant risks; fail instead.
        raise ValueError(
            f'lifelines predictors: none of the {len(expected)} fitted covariates found '
            f'among the {X.shape[1]} input columns.'
        )
    logger.warning(
        'lifelines predictors: %d columns vs %d expected; padding with zeros.',
        X.shape[1],
        len(expected),
    )
    return X.reindex(columns=expected, fill_value=0.0)


def extract_aft_fitter(fitted_pipeline, model_name: str) -> Any:
    """Return the fitted lifelines AFT fitter from a survival pipeline, or None."""
    if model_name not in LIFELINES_AFT_MODEL_NAMES:
        return None
    if not hasattr(fitted_pipeline, 'named_steps'):
        return None
    surv_step = fitted_pipeline.named_steps.get('survival_model')
    if surv_step is None or getattr(surv_step, 'model_name', '') != model_name:
        return None
    fitted = getattr(surv_step, '_fitted', None)
    if fitted is None:
        return None
    class_name = _AFT_FITTER_CLASS_NAMES.get(model_name)
    if not class_name:
        return None
    try:
        import lifelines
        expected_cls = getattr(lifelines, class_name, None)
        if expected_cls is not None and isinstance(fitted, expected_cls):
            return fitted
    except ImportError:
        pass
    return fitted


def extract_sksurv_fitter(fitted_pipeline, model_name: str) -> Any:
    """Return the fitted scikit-survival forest from a survival pipeline, or None."""
    if model_name not in SKSURV_ML_MODEL_NAMES:
        return None
    if not hasattr(fitted_pipeline, 'named_steps'):
        return None
    surv_step = fitted_pipeline.named_steps.get('survival_model')
    if surv_step is None:
        return None
    step_name = getattr(surv_step, 'model_name', '') or ''
    if step_name != model_name:
        return None
    fitted = getattr(surv_step, '_fitted', None)
    if fitted is None:
        return None
    class_name = _SKSURV_FITTER_CLASS_NAMES.get(model_name)
    if not class_name:
        return fitted
    submodule = _SKSURV_FITTER_SUBMODULES.get(model_name, 'ensemble')
    try:
        import sksurv
        sksurv_mod = getattr(sksurv, submodule, None)
        expected_cls = getattr(sksurv_mod, class_name, None) if sksurv_mod else None
        if expected_cls is not None and isinstance(fitted, expected_cls):
            return fitted
    except ImportError:
        pass
    return fitted


def compute_aft_fit_metrics(aft: Any, model_name: str) -> Dict[str, Any]:
    """Parametric AIC/BIC from a fitted lifelines AFT model (training data only)."""
    prefix = model_name
    out: Dict[str, Any] = {
        f'{prefix} AIC': float('nan'),
        f'{prefix} BIC': float('nan'),
    }
    if aft is None:
        return out
    try:
        out[f'{prefix} AIC'] = float(aft.AIC_)
    except Exception as exc:
        logger.debug('%s AIC failed: %s', prefix, exc)
    try:
        n_params = int(np.sum(np.asarray(aft.params_).size))
        n_obs = int(getattr(aft, 'durations', np.array([])).shape[0])
        ll = float(getattr(aft, 'log_likelihood_', np.nan))
        if np.isfinite(ll) and n_obs > 0 and n_params > 0:
            out[f'{prefix} BIC'] = float(-2.0 * ll + n_params * np.log(n_obs))
    except Exception as exc:
        logger.debug('%s BIC failed: %s', prefix, exc)
    return out


def compute_aft_pipeline_fit_metrics(
    fitted_pipeline,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    model_name: str,
) -> Dict[str, Any]:
    """AFT model-fit metrics for ``Final_Results.csv`` (fit on train split)."""
    # X_train/y_train kept for API compatibility; AIC/BIC come from the fitter only.
    _ = (X_train, y_train)
    return prepare_aft_diagnostics(
        fitted_pipeline,
        X_train,
        y_train,
        model_name,
        need_train_frame=False,
    ).get('fit_metrics') or {}


def prepare_aft_diagnostics(
    fitted_pipeline,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    model_name: str,
    *,
    need_train_frame: bool = True,
) -> Dict[str, Any]:
    """
    Extract AFT fitter (and optionally train frame) once for metrics / JSON / plots.

    Returns ``{'fitter', 'train_df', 'fit_metrics'}``.
    """
    aft = extract_aft_fitter(fitted_pipeline, model_name)
    if aft is None:
        return {'fitter': None, 'train_df': None, 'fit_metrics': {}}
    train_df = None
    if need_train_frame:
        train_df = build_survival_training_frame(fitted_pipeline, X_train, y_train)
    metrics = compute_aft_fit_metrics(aft, model_name)
    return {'fitter': aft, 'train_df': train_df, 'fit_metrics': metrics}


def _coerce_summary_value(value: Any) -> Any:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        f = float(value)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return value


def build_aft_coefficients_payload(
    aft: Any,
    model_name: str,
    *,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    storage_id: str,
    fit_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Structured AFT coefficient table for ``<Model>_Coefficients.json``.

    Each row is one (parameter block, covariate) from lifelines ``summary``
    (λ_ scale / ρ_ shape blocks). ``exp_coef`` is the time acceleration factor.
    """
    payload: Dict[str, Any] = {
        'model': model_name,
        'feature_selection': feature_selection,
        'scaling_method': scaling_method,
        'imputation': imputation,
        'storage_id': storage_id,
        'coefficients': [],
    }
    if aft is None:
        return payload

    metrics = fit_metrics if fit_metrics is not None else compute_aft_fit_metrics(aft, model_name)
    payload['aic'] = metrics.get(f'{model_name} AIC')
    payload['bic'] = metrics.get(f'{model_name} BIC')

    summary = getattr(aft, 'summary', None)
    if summary is None or not isinstance(summary, pd.DataFrame) or summary.empty:
        return payload

    stat_cols = [str(c) for c in summary.columns]
    payload['summary_column_names'] = stat_cols

    for idx, row in summary.iterrows():
        if isinstance(idx, tuple) and len(idx) >= 2:
            param_block, covariate = str(idx[0]), str(idx[1])
        else:
            param_block, covariate = 'lambda_', str(idx)
        entry: Dict[str, Any] = {
            'parameter_block': param_block,
            'covariate': covariate,
        }
        for stat_col in summary.columns:
            key = str(stat_col).strip().lower().replace(' ', '_').replace('(', '').replace(')', '')
            entry[key] = _coerce_summary_value(row[stat_col])
        payload['coefficients'].append(entry)

    return payload


def build_weibull_aft_coefficients_payload(
    aft: Any,
    *,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    storage_id: str,
) -> Dict[str, Any]:
    """Backward-compatible wrapper for Weibull coefficient JSON."""
    return build_aft_coefficients_payload(
        aft,
        'Weibull AFT',
        feature_selection=feature_selection,
        scaling_method=scaling_method,
        imputation=imputation,
        storage_id=storage_id,
    )


def aft_lambda_coefficient_dataframe(aft: Any) -> pd.DataFrame:
    """
    Normalized AFT time-scale block: β coefficients and acceleration factors exp(β).

    Only covariate rows of the primary block (``lambda_`` Weibull, ``mu_``
    Log-Normal, ``alpha_`` Log-Logistic); the shape block and Intercept (baseline
    scale) are left out. AF > 1 means longer time to event (protective), AF < 1
    shorter. No p-value: a Wald p-value would ignore the elastic-net shrinkage
    and pipeline feature selection, so it is not valid.
    """
    empty = pd.DataFrame(
        columns=[
            'covariate', 'coef', 'acceleration_factor', 'coef_lower_95', 'coef_upper_95',
            'af_lower_95', 'af_upper_95',
        ],
    )
    if aft is None:
        return empty

    summary = getattr(aft, 'summary', None)
    if summary is None or not isinstance(summary, pd.DataFrame) or summary.empty:
        return empty

    primary_block = str(getattr(aft, '_primary_parameter_name', None) or 'lambda_')
    records: List[Dict[str, Any]] = []
    for idx, row in summary.iterrows():
        if isinstance(idx, tuple) and len(idx) >= 2:
            param_block, covariate = str(idx[0]), str(idx[1])
            if param_block != primary_block:
                continue
        else:
            covariate = str(idx)
        if covariate == 'Intercept':
            continue

        entry: Dict[str, Any] = {'covariate': covariate}
        col_coef = _match_summary_column(summary.columns, 'coef')
        col_exp = _match_summary_column(summary.columns, 'exp(coef)', 'acceleration')
        col_coef_lo = _match_summary_column(summary.columns, 'coef lower 95')
        col_coef_hi = _match_summary_column(summary.columns, 'coef upper 95')
        col_exp_lo = _match_summary_column(summary.columns, 'exp(coef) lower 95')
        col_exp_hi = _match_summary_column(summary.columns, 'exp(coef) upper 95')

        if col_coef:
            entry['coef'] = pd.to_numeric(row[col_coef], errors='coerce')
            if col_exp:
                entry['acceleration_factor'] = pd.to_numeric(row[col_exp], errors='coerce')
            elif pd.notna(entry.get('coef')):
                entry['acceleration_factor'] = float(np.exp(entry['coef']))
        if col_coef_lo:
            entry['coef_lower_95'] = pd.to_numeric(row[col_coef_lo], errors='coerce')
        if col_coef_hi:
            entry['coef_upper_95'] = pd.to_numeric(row[col_coef_hi], errors='coerce')
        if col_exp_lo:
            entry['af_lower_95'] = pd.to_numeric(row[col_exp_lo], errors='coerce')
        elif entry.get('coef_lower_95') is not None and pd.notna(entry.get('coef_lower_95')):
            entry['af_lower_95'] = float(np.exp(entry['coef_lower_95']))
        if col_exp_hi:
            entry['af_upper_95'] = pd.to_numeric(row[col_exp_hi], errors='coerce')
        elif entry.get('coef_upper_95') is not None and pd.notna(entry.get('coef_upper_95')):
            entry['af_upper_95'] = float(np.exp(entry['coef_upper_95']))
        records.append(entry)

    if not records:
        return empty

    out = pd.DataFrame(records)
    return out.dropna(subset=['coef'], how='all')


def extract_aft_lambda_coefficient_dataframe(fitted_pipeline, model_name: str) -> pd.DataFrame:
    """AFT λ_ block coefficients / acceleration factors from a fitted survival pipeline."""
    aft = extract_aft_fitter(fitted_pipeline, model_name)
    return aft_lambda_coefficient_dataframe(aft)


def _transform_pipeline_features(fitted_pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply all pipeline steps except the final survival estimator."""
    Xt = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    if not hasattr(fitted_pipeline, 'steps'):
        return Xt
    for name, step in fitted_pipeline.steps[:-1]:
        if not hasattr(step, 'transform'):
            continue  # fit-only samplers (outlier row drops, SMOTE) skip prediction
        Xt = step.transform(Xt)
    return Xt


def survival_probability_matrix(
    fitted_pipeline,
    X: pd.DataFrame,
    eval_times: Sequence[float],
    *,
    X_transformed: Optional[pd.DataFrame] = None,
) -> Optional[np.ndarray]:
    """
    Predict survival probabilities at fixed times.

    Returns array shape (n_samples, n_times) or None if unsupported.

    Pass ``X_transformed`` (imputation, then scaling, then FS output) to skip a second
    preprocessing pass when risk scores were already computed from the same ``Xt``.
    """
    times = np.asarray(eval_times, dtype=float).ravel()
    if times.size == 0:
        return None
    if X_transformed is None and (X is None or len(X) == 0):
        return None
    if not hasattr(fitted_pipeline, 'named_steps'):
        return None

    surv_step = fitted_pipeline.named_steps.get('survival_model')
    if surv_step is None:
        return None

    if X_transformed is not None:
        Xt = (
            X_transformed
            if isinstance(X_transformed, pd.DataFrame)
            else pd.DataFrame(np.asarray(X_transformed, dtype=float))
        )
    else:
        try:
            Xt = _transform_pipeline_features(fitted_pipeline, X)
        except Exception as exc:
            logger.warning('Pipeline transform for survival probs failed: %s', exc)
            return None
        if not isinstance(Xt, pd.DataFrame):
            Xt = pd.DataFrame(np.asarray(Xt, dtype=float))

    if len(Xt) == 0:
        return None

    fitted = getattr(surv_step, '_fitted', None)
    if fitted is None:
        return None

    model_name = getattr(surv_step, 'model_name', '')
    n = len(Xt)
    probs = np.zeros((n, len(times)), dtype=float)

    try:
        if model_name == 'DeepSurv':
            X_arr = np.asarray(Xt, dtype=np.float32)
            surv_df = fitted.predict_surv_df(X_arr)
            t_idx = surv_df.index.values.astype(float)
            for i in range(n):
                s_vals = surv_df.iloc[:, i].values.astype(float)
                for j, t in enumerate(times):
                    if t <= t_idx[0]:
                        probs[i, j] = s_vals[0]
                    elif t >= t_idx[-1]:
                        probs[i, j] = s_vals[-1]
                    else:
                        probs[i, j] = float(np.interp(t, t_idx, s_vals))
            return probs

        if model_name in (
            'Cox Proportional Hazards',
            *LIFELINES_AFT_MODEL_NAMES,
        ):
            X_pred = align_lifelines_predictors(Xt, fitted, model_name)
            X_pred = X_pred.reset_index(drop=True)
            try:
                sf_at_t = fitted.predict_survival_function(X_pred, times=times)
                arr = np.asarray(sf_at_t, dtype=float)
                if arr.ndim == 2:
                    if arr.shape[0] == len(times) and arr.shape[1] >= n:
                        return arr[:, :n].T
                    if arr.shape[1] == len(times) and arr.shape[0] >= n:
                        return arr[:n, :]
            except TypeError:
                pass
            except Exception as exc:
                logger.debug('predict_survival_function(times=...) failed: %s', exc)
            sf = fitted.predict_survival_function(X_pred)
            for i, col_name in enumerate(sf.columns):
                if i >= n:
                    break
                col = sf[col_name]
                t_idx = col.index.values.astype(float)
                s_vals = col.values.astype(float)
                if t_idx.size == 0:
                    continue
                for j, t in enumerate(times):
                    if t <= t_idx[0]:
                        probs[i, j] = s_vals[0]
                    elif t >= t_idx[-1]:
                        probs[i, j] = s_vals[-1]
                    else:
                        probs[i, j] = float(np.interp(t, t_idx, s_vals))
            return probs

        if model_name in SKSURV_ML_MODEL_NAMES:
            return _sksurv_survival_probability_matrix(
                fitted, np.asarray(Xt, dtype=float), times, model_name,
            )

        X_arr = np.asarray(Xt, dtype=float)
        funcs = fitted.predict_survival_function(X_arr)
        for i, fn in enumerate(funcs):
            for j, t in enumerate(times):
                probs[i, j] = float(fn(t))
        return probs
    except Exception as exc:
        logger.warning('Survival probability prediction failed (%s): %s', model_name, exc)
        return None


def _sksurv_survival_probability_matrix(
    fitted: Any,
    X_arr: np.ndarray,
    times: np.ndarray,
    model_name: str,
) -> Optional[np.ndarray]:
    """
    Predict S(t) at fixed horizons for scikit-survival tree / boosting models.

    FastSurvivalSVM (SSVM) does not expose survival curves; returns None for that model.
    Uses ``predict_survival_function`` (one StepFunction per subject) when available.
    """
    n = X_arr.shape[0]
    if n == 0 or times.size == 0:
        return None
    probs = np.zeros((n, len(times)), dtype=float)
    try:
        funcs = fitted.predict_survival_function(X_arr)
    except Exception as exc:
        logger.warning('%s predict_survival_function failed: %s', model_name, exc)
        return None
    if funcs is None:
        return None
    for i, fn in enumerate(funcs):
        if i >= n:
            break
        for j, t in enumerate(times):
            try:
                val = float(fn(float(t)))
            except Exception:
                val = float('nan')
            if np.isfinite(val):
                probs[i, j] = float(np.clip(val, 0.0, 1.0))
    if not np.any(np.isfinite(probs)):
        return None
    return probs


def compute_sksurv_tree_fit_metrics(search, model_name: str) -> Dict[str, float]:
    """Training-only fit diagnostics for scikit-survival tree models (RSF OOB C-index)."""
    out: Dict[str, float] = {}
    if model_name != 'Random Survival Forest (RSF)':
        return out
    if not hasattr(search, 'best_estimator_'):
        return out
    surv_step = search.best_estimator_.named_steps.get('survival_model')
    if surv_step is None:
        return out
    oob = getattr(surv_step, 'get_oob_concordance', lambda: None)()
    if oob is not None and np.isfinite(oob):
        out['RSF OOB C-index'] = float(oob)
    return out


def log_sksurv_evaluation_summary(
    model_name: str,
    metrics_train: Dict[str, float],
    metrics_test: Dict[str, float],
    *,
    survival_probs_ok: bool,
) -> None:
    """Console summary after evaluate_pipeline_splits for RSF / EST / SGBM."""
    if model_name not in SKSURV_ML_MODEL_NAMES:
        return
    harrell_tr = metrics_train.get('Harrell C-index', float('nan'))
    harrell_te = metrics_test.get('Harrell C-index', float('nan'))
    uno_te = metrics_test.get('Uno C-index', float('nan'))
    ibs_te = metrics_test.get('Integrated Brier Score', float('nan'))
    oob = metrics_train.get('RSF OOB C-index', float('nan'))
    parts = [
        f'Harrell train={harrell_tr:.4f}' if np.isfinite(harrell_tr) else 'Harrell train=—',
        f'test={harrell_te:.4f}' if np.isfinite(harrell_te) else 'test=—',
        f'Uno test={uno_te:.4f}' if np.isfinite(uno_te) else 'Uno test=—',
        f'IBS test={ibs_te:.4f}' if np.isfinite(ibs_te) else 'IBS test=—',
    ]
    if model_name == 'Random Survival Forest (RSF)' and np.isfinite(oob):
        parts.append(f'OOB train={oob:.4f}')
    parts.append(f'survival curves={"OK" if survival_probs_ok else "missing"}')
    print(f'[SURVIVAL] {model_name} metrics: {", ".join(parts)}')


def time_dependent_auc(
    duration_train: np.ndarray,
    event_train: np.ndarray,
    duration_test: np.ndarray,
    event_test: np.ndarray,
    risk_eval: np.ndarray,
    eval_times: Sequence[float],
    *,
    duration_clip_other: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Time-dependent AUC (cumulative dynamic) at each evaluation time (risk scores)."""
    full_labels = _labels_for_times(eval_times)
    out: Dict[str, float] = {f'AUC {lb}': float('nan') for lb in full_labels}
    if not _sksurv_available():
        return out

    risk = np.asarray(risk_eval, dtype=float).ravel()
    if risk.size == 0:
        return out

    times = _clip_eval_times_to_train(
        duration_train, eval_times, duration_other=duration_clip_other,
    )
    if times.size == 0:
        return out

    d_te, e_te = _censor_beyond_followup(
        _max_followup_time(duration_train), duration_test, event_test,
    )
    if len(d_te) < 2 or len(d_te) != len(risk):
        return out
    times = _drop_horizons_before_followup(times, d_te)
    if times.size == 0:
        return out

    try:
        from sksurv.metrics import cumulative_dynamic_auc
        y_train = _structured_y(duration_train, event_train)
        y_test = _structured_y(d_te, e_te)
        # sksurv returns (auc_at_times, mean_auc); keep the per-horizon array.
        auc_at_times, _mean_auc = cumulative_dynamic_auc(
            y_train, y_test, risk, times,
        )
        auc_at_times = np.asarray(auc_at_times, dtype=float).ravel()
        if auc_at_times.size != len(times):
            logger.warning(
                'td-AUC length mismatch: got %s values for %s horizons',
                auc_at_times.size,
                len(times),
            )
        for t, val in zip(times, auc_at_times):
            lb = _label_for_eval_time(float(t), eval_times, full_labels)
            out[f'AUC {lb}'] = float(val) if np.isfinite(val) else float('nan')
    except Exception as exc:
        print(f'[SURVIVAL] Time-dependent AUC failed: {exc}')
        logger.warning('Time-dependent AUC failed: %s', exc)
    return out


def time_dependent_c_index(
    duration_train: np.ndarray,
    event_train: np.ndarray,
    duration_test: np.ndarray,
    event_test: np.ndarray,
    survival_probs_test: np.ndarray,
    eval_times: Sequence[float],
) -> Dict[str, float]:
    """
    IPCW time-dependent concordance index at each evaluation horizon (scikit-survival).

    ``survival_probs_test`` shape (n_samples, n_times): predicted S(t) from the fitted model.
    """
    out: Dict[str, float] = {}
    labels = _labels_for_times(eval_times)
    if not _sksurv_available() or survival_probs_test is None:
        return {f'C-index {lb}': float('nan') for lb in labels}

    times = np.asarray(eval_times, dtype=float).ravel()
    estimate = np.asarray(survival_probs_test, dtype=float)
    if estimate.ndim != 2 or estimate.shape[1] != len(times):
        return {f'C-index {lb}': float('nan') for lb in labels}

    try:
        from sksurv.metrics import concordance_index_ipcw

        y_train = _structured_y(duration_train, event_train)
        y_test = _structured_y(duration_test, event_test)
        ipcw_result = concordance_index_ipcw(
            y_train, y_test, estimate, times,
        )
        if isinstance(ipcw_result, tuple):
            c_index_at_times = ipcw_result[0]
        else:
            c_index_at_times = ipcw_result
        c_index_at_times = np.asarray(c_index_at_times, dtype=float).ravel()
        for lb, val in zip(labels, c_index_at_times):
            out[f'C-index {lb}'] = float(val) if np.isfinite(val) else float('nan')
    except Exception as exc:
        logger.debug('Time-dependent C-index failed: %s', exc)
        for lb in labels:
            out[f'C-index {lb}'] = float('nan')
    return out


def _brier_inputs(
    duration_train: np.ndarray,
    event_train: np.ndarray,
    duration_test: np.ndarray,
    event_test: np.ndarray,
    survival_probs_test: np.ndarray,
    eval_times: Sequence[float],
    duration_other: Optional[np.ndarray] = None,
):
    """(y_train, y_test, estimate, times) for sksurv Brier metrics, or None."""
    if not _sksurv_available():
        return None
    if survival_probs_test is None:
        return None
    clipped = _clip_eval_times_to_train(
        duration_train, eval_times, duration_other=duration_other,
    )
    times = _drop_horizons_before_followup(clipped, duration_test)
    if times.size == 0:
        return None
    estimate = np.asarray(survival_probs_test, dtype=float)
    if estimate.ndim != 2:
        return None
    full_times = np.asarray(eval_times, dtype=float).ravel()
    if estimate.shape[1] == len(full_times):
        columns = full_times
    elif estimate.shape[1] == len(clipped):
        columns = clipped
    else:
        return None
    estimate = estimate[:, [int(np.argmin(np.abs(columns - t))) for t in times]]

    d_te_full, e_te_full = _as_arrays(duration_test, event_test)
    train_max = _max_followup_time(duration_train)
    other_max = (
        _max_followup_time(duration_other)
        if duration_other is not None and len(np.asarray(duration_other).ravel())
        else train_max
    )
    followup_cap = min(train_max, other_max)
    d_te, e_te = _censor_beyond_followup(followup_cap, d_te_full, e_te_full)
    if len(d_te) < 2 or estimate.shape[0] != len(d_te):
        return None
    y_train = _structured_y(duration_train, event_train)
    y_test = _structured_y(d_te, e_te)
    return y_train, y_test, estimate, times


def integrated_brier_score(
    duration_train: np.ndarray,
    event_train: np.ndarray,
    duration_test: np.ndarray,
    event_test: np.ndarray,
    survival_probs_test: np.ndarray,
    eval_times: Sequence[float],
    *,
    duration_other: Optional[np.ndarray] = None,
) -> float:
    """Integrated Brier score on the test set (lower is better); needs >= 2 horizons."""
    inputs = _brier_inputs(
        duration_train, event_train, duration_test, event_test,
        survival_probs_test, eval_times, duration_other,
    )
    if inputs is None or inputs[3].size < 2:
        return float('nan')
    try:
        from sksurv.metrics import integrated_brier_score as sksurv_ibs
        return float(sksurv_ibs(*inputs))
    except Exception as exc:
        print(f'[SURVIVAL] Integrated Brier score failed: {exc}')
        logger.warning('Integrated Brier score failed: %s', exc)
        return float('nan')


def brier_score_at_horizon(
    duration_train: np.ndarray,
    event_train: np.ndarray,
    duration_test: np.ndarray,
    event_test: np.ndarray,
    survival_probs_test: np.ndarray,
    eval_times: Sequence[float],
    *,
    duration_other: Optional[np.ndarray] = None,
) -> float:
    """IPCW Brier score at a single horizon (lower is better)."""
    inputs = _brier_inputs(
        duration_train, event_train, duration_test, event_test,
        survival_probs_test, eval_times, duration_other,
    )
    if inputs is None or inputs[3].size != 1:
        return float('nan')
    try:
        from sksurv.metrics import brier_score as sksurv_brier
        _times, scores = sksurv_brier(*inputs)
        return float(np.asarray(scores, dtype=float).ravel()[0])
    except Exception as exc:
        print(f'[SURVIVAL] Brier score failed: {exc}')
        logger.warning('Brier score failed: %s', exc)
        return float('nan')


def _binary_status_at_horizon(
    duration: np.ndarray,
    event: np.ndarray,
    horizon_time: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Outcome known at horizon *t*: event by t (1) or still event-free past t (0).

    Subjects censored before *t* are excluded (mask False).

    Not used by the reported calibration metrics, which use KM / Cox-on-CLL /
    Cox+RCS.
    """
    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    t = float(horizon_time)
    y = np.full(d.shape, np.nan, dtype=float)
    mask = np.zeros(d.shape, dtype=bool)

    survived_past = d > t
    event_by_t = (e == 1) & (d <= t)
    mask = survived_past | event_by_t
    y[survived_past] = 0.0
    y[event_by_t] = 1.0
    return y, mask


def _logit_clipped(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float).ravel(), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _cll_risk(p: np.ndarray, eps: float = 1e-15, *, clip_cll: bool = True) -> np.ndarray:
    """Complementary log-log of event risk: log(-log(1 - p)).

    Risk is clipped like the reference. CLL is clipped to [-10, 10] for ICI
    (Austin / reference ``ici_survival``); slope uses unclipped CLL unless
    ``clip_cll=True``.
    """
    p = np.clip(np.asarray(p, dtype=float).ravel(), float(eps), 1.0 - 1e-4)
    cll = np.log(-np.log(1.0 - p))
    if clip_cll:
        return np.clip(cll, -10.0, 10.0)
    return cll


def _km_incidence_and_ci_from_fitter(
    km,
    t: float,
) -> Tuple[float, float, float]:
    """KM cumulative incidence at *t* plus 95% CI from a fitted KaplanMeierFitter.

    Returns ``(obs, lo, hi)``. Missing CI bounds are ``nan``; ``obs`` is still
    returned when the point estimate is available.
    """
    t = float(t)
    try:
        dens = km.cumulative_density_at_times([t])
        obs = float(dens.iloc[0] if hasattr(dens, 'iloc') else np.asarray(dens).ravel()[0])
    except Exception as exc:
        logger.debug('KM cumulative incidence failed at t=%s: %s', t, exc)
        return float('nan'), float('nan'), float('nan')

    lo = hi = float('nan')
    try:
        at_times = getattr(km, 'confidence_interval_cumulative_density_at_times', None)
        ci = None
        if callable(at_times):
            ci = at_times([t])
        if ci is None:
            ci_df = getattr(km, 'confidence_interval_cumulative_density_', None)
            if ci_df is not None and len(getattr(ci_df, 'index', ())) > 0:
                times = np.asarray(ci_df.index, dtype=float)
                idx = int(np.searchsorted(times, t, side='right') - 1)
                idx = int(np.clip(idx, 0, len(times) - 1))
                ci = ci_df.iloc[[idx]]
        if ci is not None:
            arr = np.asarray(ci, dtype=float)
            if arr.ndim == 1 and arr.size >= 2:
                lo, hi = float(arr[0]), float(arr[1])
            elif arr.ndim >= 2 and arr.shape[-1] >= 2:
                lo, hi = float(arr.reshape(-1, arr.shape[-1])[0, 0]), float(
                    arr.reshape(-1, arr.shape[-1])[0, 1]
                )
    except Exception as exc:
        logger.debug('KM cumulative-incidence CI failed at t=%s: %s', t, exc)
        lo = hi = float('nan')

    if np.isfinite(obs):
        if np.isfinite(lo):
            lo = float(np.clip(min(lo, obs), 0.0, 1.0))
        if np.isfinite(hi):
            hi = float(np.clip(max(hi, obs), 0.0, 1.0))
    return obs, lo, hi


def _km_cumulative_incidence(duration: np.ndarray, event: np.ndarray, t: float) -> float:
    """Kaplan-Meier cumulative incidence (1 − Ŝ(t)) at horizon *t*."""
    from lifelines import KaplanMeierFitter

    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    finite = np.isfinite(d) & np.isfinite(e)
    if int(finite.sum()) < 2:
        return float('nan')
    km = KaplanMeierFitter()
    km.fit(d[finite], event_observed=e[finite].astype(int))
    obs, _lo, _hi = _km_incidence_and_ci_from_fitter(km, t)
    return obs


def decision_curve_thresholds(step: float = 0.01) -> np.ndarray:
    """Threshold probabilities ``0, step, ...`` exclusive of 1 (Vickers / stdca)."""
    try:
        step = float(step)
    except (TypeError, ValueError):
        step = 0.01
    if not np.isfinite(step) or step <= 0.0 or step >= 1.0:
        step = 0.01
    return np.round(np.arange(0.0, 1.0, step), 10)


def stdca_at_horizon(
    duration,
    event,
    predicted_risk,
    horizon_time: float,
    thresholds: Optional[Sequence[float]] = None,
    *,
    min_treated: int = 2,
) -> Optional[Dict[str, Any]]:
    """
    Vickers stdca net benefit at one time horizon (right-censored, single event).

    ``predicted_risk`` is event probability ``r(T) = 1 − S(T)`` at *horizon_time*.
    Among patients with ``r(T) >= p_t``, KM cumulative incidence at *T* estimates
    the true-positive fraction; treat-all uses KM incidence of the whole sample.
    """
    d, e = _as_arrays(duration, event)
    p = np.asarray(predicted_risk, dtype=float).ravel()
    if d.size == 0 or d.size != e.size or d.size != p.size:
        return None
    try:
        t = float(horizon_time)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(t) or t <= 0.0:
        return None
    finite = np.isfinite(d) & np.isfinite(e) & np.isfinite(p)
    if int(np.sum(finite)) < int(min_treated):
        return None
    d, e, p = d[finite], e[finite].astype(int), np.clip(p[finite], 0.0, 1.0)
    if t > float(np.max(d)):
        return None  # nobody followed up to the horizon: KM would only be carried forward
    n = float(d.size)
    if thresholds is None:
        thresholds = decision_curve_thresholds()
    thresholds = np.asarray(thresholds, dtype=float).ravel()
    thresholds = thresholds[
        np.isfinite(thresholds) & (thresholds >= 0.0) & (thresholds < 1.0)
    ]
    if thresholds.size == 0:
        return None

    km_all = _km_cumulative_incidence(d, e, t)
    if not np.isfinite(km_all):
        return None
    km_all = float(np.clip(km_all, 0.0, 1.0))
    weight = np.divide(
        thresholds, 1.0 - thresholds,
        out=np.zeros_like(thresholds, dtype=float),
        where=thresholds < 1.0,
    )
    nb_all = km_all - (1.0 - km_all) * weight
    nb_none = np.zeros_like(thresholds, dtype=float)
    nb_model = np.full(thresholds.shape, np.nan, dtype=float)
    min_n = max(2, int(min_treated))
    for i, pt in enumerate(thresholds):
        treat = p >= float(pt)
        n_pos = int(np.sum(treat))
        if n_pos <= 0:
            nb_model[i] = 0.0
            continue
        frac = n_pos / n
        if n_pos < min_n:
            # Too few treated for a stable KM; behave like treat-none on that subset.
            nb_model[i] = 0.0
            continue
        pi_pos = _km_cumulative_incidence(d[treat], e[treat], t)
        if not np.isfinite(pi_pos):
            continue
        pi_pos = float(np.clip(pi_pos, 0.0, 1.0))
        nb_model[i] = frac * pi_pos - frac * (1.0 - pi_pos) * weight[i]

    nia = np.zeros_like(thresholds, dtype=float)
    nonzero = weight > 0.0
    finite_nb = np.isfinite(nb_model) & np.isfinite(nb_all)
    use = nonzero & finite_nb
    nia[use] = (nb_model[use] - nb_all[use]) / weight[use]
    return {
        'threshold': thresholds.astype(float),
        'nb_model': nb_model,
        'nb_all': nb_all.astype(float),
        'nb_none': nb_none,
        'nb_intervention_avoided': nia,
        'prevalence': km_all,
        'horizon': float(t),
    }


def decision_curve_for_eval_times(
    duration,
    event,
    survival_probs: Optional[np.ndarray],
    eval_times: Sequence[float],
    thresholds: Optional[Sequence[float]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Stacked stdca series for every evaluation horizon.

    ``survival_probs`` is ``(n_subjects, n_times)`` predicted S(t). Risk at
    column *j* is ``1 − S(t_j)``. Returns 2-D net-benefit arrays aligned with
    ``eval_times`` (rows) and ``threshold`` (columns), or None.
    """
    if survival_probs is None:
        return None
    d, e = _as_arrays(duration, event)
    surv = np.asarray(survival_probs, dtype=float)
    times = np.asarray(eval_times, dtype=float).ravel()
    if surv.ndim != 2 or times.size == 0 or surv.shape[1] != times.size:
        return None
    if surv.shape[0] != d.size:
        return None
    if thresholds is None:
        thresholds = decision_curve_thresholds()
    thresholds = np.asarray(thresholds, dtype=float).ravel()
    n_t = int(thresholds.size)
    n_h = int(times.size)
    nb_model = np.full((n_h, n_t), np.nan, dtype=float)
    nb_all = np.full((n_h, n_t), np.nan, dtype=float)
    nb_none = np.zeros((n_h, n_t), dtype=float)
    nia = np.full((n_h, n_t), np.nan, dtype=float)
    km_inc = np.full(n_h, np.nan, dtype=float)
    any_ok = False
    max_followup = float(np.nanmax(d)) if d.size else float('nan')
    beyond = [float(t) for t in times if np.isfinite(t) and t > max_followup]
    if beyond:
        print(
            f'[SURVIVAL] Decision curve left empty at horizon(s) {beyond}: beyond this '
            f'cohort\'s maximum follow-up ({max_followup:g}), nobody is still at risk.'
        )
    for j, t in enumerate(times):
        if not np.isfinite(t) or t > max_followup:
            continue
        risk = np.clip(1.0 - surv[:, j], 0.0, 1.0)
        payload = stdca_at_horizon(d, e, risk, float(t), thresholds=thresholds)
        if not payload:
            continue
        any_ok = True
        nb_model[j, :] = np.asarray(payload['nb_model'], dtype=float)
        nb_all[j, :] = np.asarray(payload['nb_all'], dtype=float)
        nb_none[j, :] = np.asarray(payload['nb_none'], dtype=float)
        nia[j, :] = np.asarray(payload['nb_intervention_avoided'], dtype=float)
        km_inc[j] = float(payload['prevalence'])
    if not any_ok:
        return None
    return {
        'eval_times': times.astype(float),
        'threshold': thresholds.astype(float),
        'nb_model': nb_model,
        'nb_all': nb_all,
        'nb_none': nb_none,
        'nb_intervention_avoided': nia,
        'km_incidence': km_inc,
    }


def slice_decision_curve_at_horizon(
    stacked: Optional[Dict[str, Any]],
    horizon_time: float,
) -> Optional[Dict[str, Any]]:
    """Pick the nearest cached horizon and return a single-curve payload."""
    if not stacked:
        return None
    times = np.asarray(stacked.get('eval_times'), dtype=float).ravel()
    if times.size == 0 or not np.any(np.isfinite(times)):
        return None
    try:
        t = float(horizon_time)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(t):
        idx = 0
    else:
        idx = int(np.argmin(np.abs(times - t)))
    threshold = np.asarray(stacked.get('threshold'), dtype=float).ravel()
    nb_model = np.asarray(stacked.get('nb_model'), dtype=float)
    if nb_model.ndim != 2 or nb_model.shape[0] != times.size:
        return None
    if idx < 0 or idx >= times.size:
        return None
    if not np.isfinite(nb_model[idx]).any():
        return None  # horizon beyond the cohort's follow-up (left empty)
    nb_all = np.asarray(stacked.get('nb_all'), dtype=float)
    nb_none = np.asarray(stacked.get('nb_none'), dtype=float)
    nia = np.asarray(stacked.get('nb_intervention_avoided'), dtype=float)
    km = np.asarray(stacked.get('km_incidence'), dtype=float).ravel()
    prevalence = float(km[idx]) if km.size > idx else float('nan')
    return {
        'threshold': threshold,
        'nb_model': np.asarray(nb_model[idx], dtype=float).ravel(),
        'nb_all': np.asarray(nb_all[idx], dtype=float).ravel() if nb_all.ndim == 2 else np.asarray(nb_all, dtype=float).ravel(),
        'nb_none': np.asarray(nb_none[idx], dtype=float).ravel() if nb_none.ndim == 2 else np.asarray(nb_none, dtype=float).ravel(),
        'nb_intervention_avoided': (
            np.asarray(nia[idx], dtype=float).ravel() if nia.ndim == 2
            else np.asarray(nia, dtype=float).ravel()
        ),
        'prevalence': prevalence,
        'horizon': float(times[idx]),
    }


def _calibration_slope_cox_cll(
    duration: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
) -> float:
    """
    Survival calibration slope (Steyerberg): Cox coefficient on CLL(risk).

    Matches reference ``calibration_slope_times``: clip risk, CLL-transform,
    fit ``CoxPHSurvivalAnalysis`` with ties='breslow' (same as reference
    ``calibration_slope``). Ideal b is about 1 (<1 often overfit; >1 underfit).
    """
    try:
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sksurv.util import Surv
    except ImportError:
        return float('nan')

    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    p = np.asarray(risk, dtype=float).ravel()
    if d.size != e.size or d.size != p.size or d.size < 5:
        return float('nan')
    finite = np.isfinite(d) & np.isfinite(e) & np.isfinite(p)
    if int(finite.sum()) < 5 or int(e[finite].sum()) < 2:
        return float('nan')
    d, e, p = d[finite], e[finite].astype(int), p[finite]
    # Reference: log(-log(1 - clip(p))) without hard-clipping CLL.
    cll = _cll_risk(p, clip_cll=False)
    if not np.all(np.isfinite(cll)) or float(np.nanstd(cll)) < 1e-12:
        return float('nan')
    try:
        y = Surv.from_arrays(event=e.astype(bool), time=d.astype(float))
        x = cll.reshape(-1, 1)
        cox = CoxPHSurvivalAnalysis(ties='breslow')
        cox.fit(x, y)
        return float(np.asarray(cox.coef_).ravel()[0])
    except Exception as exc:
        logger.debug('Cox CLL calibration slope failed: %s', exc)
        return float('nan')


def _cll_rcs_formula(n_df: int) -> str:
    """Patsy natural cubic spline on CLL (R ``ns()`` is roughly patsy ``cr()``).

    Austin uses 3 knots. Patsy ``cr(df=2)`` is under-specified on current
    numpy/patsy (inhomogeneous banded matrix), so the basis uses at least
    ``df=3``.
    """
    df = int(max(3, n_df))
    return f'cr(cll, df={df}) - 1'


def _cox_rcs_calibrated_risk_is_usable(
    predicted_risk: np.ndarray,
    calibrated_risk: np.ndarray,
    *,
    min_span: float = 1e-6,
    min_std: float = 1e-4,
) -> bool:
    """
    True when Cox+RCS calibrated risks are usable for ICI.

    Failed Cox fits often return finite Ŝ(t) collapsed to a constant (usually all
    0 or 1), giving a huge spurious ICI that inflates bootstrap CI upper bounds in
    Calibration-by-horizon Visualization while the full-sample point stays near 0.
    """
    p = np.asarray(predicted_risk, dtype=float).ravel()
    pc = np.asarray(calibrated_risk, dtype=float).ravel()
    if p.size == 0 or pc.size != p.size:
        return False
    ok = np.isfinite(p) & np.isfinite(pc)
    if int(ok.sum()) < 2:
        return False
    pc_f = pc[ok]
    span = float(np.nanmax(pc_f) - np.nanmin(pc_f))
    if span < float(min_span):
        return False
    if float(np.nanstd(pc_f)) < float(min_std) and float(np.nanstd(p[ok])) > 1e-3:
        return False
    return True


def _ici_cox_rcs(
    duration: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    horizon_time: float,
    *,
    n_df: int = 2,
) -> float:
    """
    Integrated Calibration Index at *t* (Austin et al. 2020), pure Python.

    Matches reference ``ici_survival(..., method='cox')`` without R: CLL(p),
    natural cubic splines (df=3), Cox, then mean(|p − Ŝ_cal(t)|). Uses
    ``ties='efron'`` like R ``survival::coxph`` and the same tiny ridge as the
    plotted calibration curve (the unpenalized fit cannot identify the spline
    constant). Degenerate (constant) calibrated risk returns NaN so bootstrap CIs
    in Survival Visualization do not count failed fits as large ICI replicates.
    """
    try:
        from patsy import dmatrix
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sksurv.util import Surv
    except ImportError:
        return float('nan')

    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    p = np.asarray(risk, dtype=float).ravel()
    t = float(horizon_time)
    if d.size != e.size or d.size != p.size or d.size < 15:
        return float('nan')
    finite = np.isfinite(d) & np.isfinite(e) & np.isfinite(p)
    if int(finite.sum()) < 15 or int(e[finite].sum()) < 3:
        return float('nan')
    # Reference risk sanitization
    d, e = d[finite], e[finite].astype(int)
    p = np.asarray(p[finite], dtype=float).copy()
    p[p < 1e-15] = 1e-15
    p[p >= 1.0] = 0.9999
    cll = _cll_risk(p, clip_cll=True)  # reference clips CLL for ICI
    if not np.all(np.isfinite(cll)) or len(np.unique(np.round(cll, 6))) < 4:
        return float('nan')

    try:
        # Natural cubic spline basis on CLL (df=3; see _cll_rcs_formula).
        # Patsy ``cr()`` is the analogue of R ``splines::ns()``.
        basis = np.asarray(
            dmatrix(
                _cll_rcs_formula(n_df),
                {'cll': cll},
                return_type='dataframe',
            ),
            dtype=float,
        )
        if basis.ndim != 2 or basis.shape[0] != len(cll) or basis.shape[1] < 1:
            return float('nan')
        y = Surv.from_arrays(event=e.astype(bool), time=d.astype(float))
        cox = CoxPHSurvivalAnalysis(ties='efron', alpha=1e-4)
        cox.fit(basis, y)
        surv_fns = cox.predict_survival_function(basis)
        s_t = np.array([float(fn(t)) for fn in surv_fns], dtype=float)
        predict_calibrate = np.clip(1.0 - s_t, 0.0, 1.0)
        if not np.any(np.isfinite(predict_calibrate)):
            return float('nan')
        if not _cox_rcs_calibrated_risk_is_usable(p, predict_calibrate):
            logger.debug(
                'Cox+RCS ICI rejected degenerate calibrated risk at t=%s '
                '(span=%.3g std=%.3g)',
                t,
                float(np.nanmax(predict_calibrate) - np.nanmin(predict_calibrate)),
                float(np.nanstd(predict_calibrate)),
            )
            return float('nan')
        return float(np.nanmean(np.abs(p - predict_calibrate)))
    except Exception as exc:
        logger.debug('Cox+RCS ICI failed at t=%s: %s', t, exc)
        return float('nan')


def grouped_calibration_at_horizon(
    duration: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    horizon_time: float,
    *,
    n_groups: int = 5,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Grouped calibration at *t* (reference ``_grouped_calibration_data``).

    Quantile-bins predicted event risk ``p = P(T<=t)`` and compares each bin's
    mean predicted risk to KM cumulative incidence at *t* (with 95% CI).
    """
    try:
        from lifelines import KaplanMeierFitter
    except ImportError:
        return None

    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    p = np.asarray(risk, dtype=float).ravel()
    t = float(horizon_time)
    if d.size != e.size or d.size != p.size or d.size < 4:
        return None
    finite = np.isfinite(d) & np.isfinite(e) & np.isfinite(p)
    if int(finite.sum()) < 4:
        return None
    d, e, p = d[finite], e[finite].astype(int), np.clip(p[finite], 0.0, 1.0)

    n_unique = int(len(np.unique(np.round(p, 8))))
    n_q = int(max(2, min(int(n_groups), n_unique)))
    try:
        groups = pd.qcut(p, q=n_q, labels=False, duplicates='drop')
    except Exception:
        try:
            groups = pd.cut(p, bins=min(n_q, max(2, len(p) // 5)), labels=False)
        except Exception:
            return None

    mean_pred: List[float] = []
    obs: List[float] = []
    obs_lo: List[float] = []
    obs_hi: List[float] = []
    for g in sorted(pd.Series(groups).dropna().unique()):
        mask = np.asarray(groups) == g
        if int(mask.sum()) < 2:
            continue
        mean_pred.append(float(np.mean(p[mask])))
        try:
            km = KaplanMeierFitter()
            km.fit(d[mask], event_observed=e[mask])
            val, lo, hi = _km_incidence_and_ci_from_fitter(km, t)
            if not np.isfinite(val):
                mean_pred.pop()
                continue
            obs.append(float(val))
            obs_lo.append(float(lo) if np.isfinite(lo) else float('nan'))
            obs_hi.append(float(hi) if np.isfinite(hi) else float('nan'))
        except Exception:
            mean_pred.pop()
            continue
    if len(mean_pred) < 2:
        return None
    return {
        'mean_pred': np.asarray(mean_pred, dtype=float),
        'obs': np.asarray(obs, dtype=float),
        'obs_lo': np.asarray(obs_lo, dtype=float),
        'obs_hi': np.asarray(obs_hi, dtype=float),
    }


def cox_rcs_calibration_curve(
    duration: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    horizon_time: float,
    *,
    n_df: int = 2,
    n_grid: int = 100,
    lo_q: float = 0.025,
    hi_q: float = 0.975,
    grid: Optional[np.ndarray] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Smooth calibration curve at *t* via Cox + natural cubic splines on CLL(p).

    Matches the Austin / reference Cox calibration idea (without R): fit on
    subject CLL risks, evaluate calibrated incidence on a risk grid.
    """
    try:
        from patsy import build_design_matrices, dmatrix
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sksurv.util import Surv
    except ImportError:
        return None

    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    p = np.asarray(risk, dtype=float).ravel()
    t = float(horizon_time)
    if d.size != e.size or d.size != p.size or d.size < 15:
        return None
    finite = np.isfinite(d) & np.isfinite(e) & np.isfinite(p)
    if int(finite.sum()) < 15 or int(e[finite].sum()) < 3:
        return None
    d, e = d[finite], e[finite].astype(int)
    p = np.asarray(p[finite], dtype=float).copy()
    p[p < 1e-15] = 1e-15
    p[p >= 1.0] = 0.9999
    cll = _cll_risk(p, clip_cll=True)
    if not np.all(np.isfinite(cll)) or len(np.unique(np.round(cll, 6))) < 4:
        return None

    try:
        design = dmatrix(
            _cll_rcs_formula(n_df),
            {'cll': cll},
            return_type='dataframe',
        )
        basis = np.asarray(design, dtype=float)
        if basis.ndim != 2 or basis.shape[0] != len(cll) or basis.shape[1] < 1:
            return None
        y = Surv.from_arrays(event=e.astype(bool), time=d.astype(float))
        cox = CoxPHSurvivalAnalysis(ties='efron', alpha=1e-4)
        cox.fit(basis, y)

        if grid is not None:
            grid_risk = np.clip(np.asarray(grid, dtype=float).ravel(), 1e-15, 0.9999)
            if grid_risk.size < 5 or not np.any(np.isfinite(grid_risk)):
                return None
        else:
            lo = float(np.quantile(p, float(lo_q)))
            hi = float(np.quantile(p, float(hi_q)))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(np.min(p)), float(np.max(p))
            if hi <= lo:
                return None
            grid_risk = np.linspace(lo, hi, int(max(10, n_grid)))
            grid_risk = np.clip(grid_risk, 1e-15, 0.9999)
        grid_cll = _cll_risk(grid_risk, clip_cll=True)
        grid_design = build_design_matrices(
            [design.design_info],
            {'cll': grid_cll},
        )[0]
        grid_basis = np.asarray(grid_design, dtype=float)
        surv_fns = cox.predict_survival_function(grid_basis)
        s_t = np.array([float(fn(t)) for fn in surv_fns], dtype=float)
        predict_grid = np.clip(1.0 - s_t, 0.0, 1.0)
        if not np.any(np.isfinite(predict_grid)):
            return None
        return {
            'grid': np.asarray(grid_risk, dtype=float),
            'predict_grid': np.asarray(predict_grid, dtype=float),
        }
    except Exception as exc:
        logger.debug('Cox+RCS calibration curve failed at t=%s: %s', t, exc)
        return None


CALIBRATION_CURVE_CI_BOOTSTRAPS = 40
_COX_RCS_CI_CACHE: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
_COX_RCS_CI_CACHE_MAX = 12


def bootstrap_cox_rcs_calibration_ci(
    duration: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    horizon_time: float,
    grid: np.ndarray,
    *,
    n_boot: int = CALIBRATION_CURVE_CI_BOOTSTRAPS,
    ci_level: float = 0.95,
    random_state: int = 0,
) -> Optional[Dict[str, np.ndarray]]:
    """Percentile bootstrap 95% CI for a Cox+RCS curve on a fixed risk *grid*."""
    grid_risk = np.asarray(grid, dtype=float).ravel()
    if grid_risk.size < 5:
        return None
    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    p = np.asarray(risk, dtype=float).ravel()
    n = int(d.size)
    if n < 15 or e.size != n or p.size != n:
        return None
    n_boot = int(max(10, n_boot))
    key = (
        n,
        round(float(horizon_time), 6),
        round(float(np.nanmean(p)), 8),
        round(float(np.nanstd(p)), 8),
        round(float(np.nansum(d)), 4),
        int(np.nansum(e)),
        n_boot,
        int(grid_risk.size),
        round(float(grid_risk[0]), 8),
        round(float(grid_risk[-1]), 8),
        int(random_state),
    )
    cached = _COX_RCS_CI_CACHE.get(key)
    if cached is not None:
        lo_c, hi_c = cached
        if lo_c.shape == grid_risk.shape and hi_c.shape == grid_risk.shape:
            return {'lo': lo_c, 'hi': hi_c}

    rng = np.random.RandomState(int(random_state))
    rows: List[np.ndarray] = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        curve = cox_rcs_calibration_curve(
            d[idx], e[idx], p[idx], float(horizon_time), grid=grid_risk,
        )
        if curve is None:
            continue
        ys = np.asarray(curve['predict_grid'], dtype=float).ravel()
        if ys.size != grid_risk.size or not np.any(np.isfinite(ys)):
            continue
        rows.append(ys)
    if len(rows) < 8:
        return None
    arr = np.vstack(rows)
    tail = 0.5 * (1.0 - float(ci_level)) * 100.0
    lo = np.nanpercentile(arr, tail, axis=0)
    hi = np.nanpercentile(arr, 100.0 - tail, axis=0)
    lo = np.clip(np.asarray(lo, dtype=float), 0.0, 1.0)
    hi = np.clip(np.asarray(hi, dtype=float), 0.0, 1.0)
    swap = lo > hi
    if np.any(swap):
        lo[swap], hi[swap] = hi[swap], lo[swap]
    if len(_COX_RCS_CI_CACHE) >= _COX_RCS_CI_CACHE_MAX:
        try:
            _COX_RCS_CI_CACHE.pop(next(iter(_COX_RCS_CI_CACHE)))
        except Exception:
            _COX_RCS_CI_CACHE.clear()
    _COX_RCS_CI_CACHE[key] = (lo, hi)
    return {'lo': lo, 'hi': hi}


CALIBRATION_CURVE_MODE_SMOOTH = 'smooth'  # Cox+RCS smooth curve (optional)
CALIBRATION_CURVE_MODE_BINNED = 'binned'
DEFAULT_CALIBRATION_CURVE_MODE = CALIBRATION_CURVE_MODE_BINNED
CALIBRATION_CURVE_MODE_LABELS: Tuple[Tuple[str, str], ...] = (
    ('Binned (quantiles)', CALIBRATION_CURVE_MODE_BINNED),
)


def smooth_calibration_curve(
    predicted_risk: np.ndarray,
    observed_binary: np.ndarray,
    *,
    min_points: int = 10,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Continuous calibration via LOWESS of binary status on predicted event risk
    ``p`` (ICI fallback only). Returns ``None`` when smoothing is unavailable.

    Keys
    ----
    predicted_risk, observed_smoothed
        Same subject order as the finite inputs (for ICI).
    predicted_risk_sorted, observed_smoothed_sorted
        Sorted by predicted risk (for plotting a continuous curve).
    """
    p = np.asarray(predicted_risk, dtype=float).ravel()
    y = np.asarray(observed_binary, dtype=float).ravel()
    if p.size != y.size or p.size < int(min_points):
        return None
    finite = np.isfinite(p) & np.isfinite(y)
    if int(finite.sum()) < int(min_points):
        return None
    p = np.clip(p[finite], 0.0, 1.0)
    y = y[finite]
    if len(np.unique(p)) < 3:
        return None

    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
    except ImportError:
        return None

    try:
        frac = float(np.clip(max(0.3, 5.0 / len(y)), 0.3, 0.8))
        smoothed = lowess(y, p, frac=frac, return_sorted=False)
        smoothed = np.asarray(smoothed, dtype=float).ravel()
    except Exception as exc:
        logger.debug('LOWESS calibration smooth failed: %s', exc)
        return None

    if smoothed.shape != p.shape or not np.any(np.isfinite(smoothed)):
        return None

    order = np.argsort(p)
    return {
        'predicted_risk': p,
        'observed_smoothed': smoothed,
        'predicted_risk_sorted': p[order],
        'observed_smoothed_sorted': smoothed[order],
    }


def calibration_metrics_at_horizon(
    duration: np.ndarray,
    event: np.ndarray,
    survival_probs: np.ndarray,
    horizon_time: float,
    *,
    min_evaluable: int = 10,
) -> Dict[str, float]:
    """
    Time-specific survival calibration from predicted event risk ``p = 1 - S(t)``.

    Returns
    -------
    Mean Calibration
        KM cumulative incidence at *t* / mean(p). Ideally close to 1 (O/E ratio).
    Calibration Slope
        Cox coefficient on CLL(p). Ideally close to 1.
    Integrated Calibration Index
        mean(|p − Cox+RCS calibrated risk at t|) (Austin 2020). Ideally close to 0.
        Left empty when Cox+RCS is not estimable (no LOWESS substitute).
    """
    out = {
        'Mean Calibration': float('nan'),
        'Calibration Slope': float('nan'),
        'Integrated Calibration Index': float('nan'),
    }
    surv = np.asarray(survival_probs, dtype=float).ravel()
    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    t = float(horizon_time)
    if surv.size == 0 or d.size != surv.size or e.size != surv.size:
        return out
    if not np.any(np.isfinite(surv)) or int(np.isfinite(d).sum()) < int(min_evaluable):
        return out

    finite = np.isfinite(d) & np.isfinite(e) & np.isfinite(surv)
    if int(finite.sum()) < int(min_evaluable):
        return out
    d_f, e_f, surv_f = d[finite], e[finite], surv[finite]
    p = np.clip(1.0 - surv_f, 0.0, 1.0)

    # Mean calibration (calibration-in-the-large): KM incidence / mean predicted risk
    observed = _km_cumulative_incidence(d_f, e_f, t)
    predicted = float(np.mean(p))
    if np.isfinite(observed) and np.isfinite(predicted) and predicted > 1e-12:
        out['Mean Calibration'] = float(observed / predicted)

    # Calibration slope: Cox on complementary log-log predicted risk
    slope = _calibration_slope_cox_cll(d_f, e_f, p)
    if np.isfinite(slope):
        out['Calibration Slope'] = slope

    # ICI: Austin Cox + natural cubic splines on CLL(p)
    # Left empty when not estimable (small n, < 3 events, degenerate fit).
    ici = _ici_cox_rcs(d_f, e_f, p, t)
    if np.isfinite(ici):
        out['Integrated Calibration Index'] = ici
    else:
        logger.debug('ICI not estimable at t=%s (Cox+RCS fit unavailable); left empty.', t)

    return out


def survival_calibration_metrics(
    duration: np.ndarray,
    event: np.ndarray,
    survival_probs: Optional[np.ndarray],
    eval_times: Sequence[float],
    *,
    label_times: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """
    Calibration metrics at each eval horizon, plus means over finite horizons.

    Summary keys: Mean Calibration (KM / mean predicted risk; ideally close to 1),
    Calibration Slope (Cox on CLL(p); ideally close to 1), Integrated Calibration
    Index (Austin Cox+RCS; ideally close to 0). Per-horizon keys follow td-AUC
    naming, e.g. ``Mean Calibration 1y``. Optional ``label_times`` is the unclipped
    horizon grid used for stable labels (1y-5y) when ``eval_times`` was clipped to
    cohort follow-up.
    """
    label_source = list(label_times) if label_times is not None else list(eval_times)
    full_labels = _labels_for_times(label_source)
    summary_keys = (
        'Mean Calibration',
        'Calibration Slope',
        'Integrated Calibration Index',
    )
    out: Dict[str, float] = {k: float('nan') for k in summary_keys}
    for lb in full_labels:
        for k in summary_keys:
            out[f'{k} {lb}'] = float('nan')

    if survival_probs is None:
        return out
    estimate = np.asarray(survival_probs, dtype=float)
    times = np.asarray(eval_times, dtype=float).ravel()
    if estimate.ndim != 2 or estimate.shape[1] != len(times):
        return out

    accum: Dict[str, List[float]] = {k: [] for k in summary_keys}
    for j, t in enumerate(times):
        horizon = calibration_metrics_at_horizon(
            duration, event, estimate[:, j], float(t),
        )
        lb = _label_for_eval_time(float(t), label_source, full_labels)
        for k in summary_keys:
            val = horizon.get(k, float('nan'))
            out[f'{k} {lb}'] = float(val) if np.isfinite(val) else float('nan')
            if np.isfinite(val):
                accum[k].append(float(val))

    for k in summary_keys:
        if accum[k]:
            out[k] = float(np.mean(accum[k]))
    return out


def _labels_for_times(eval_times: Sequence[float]) -> List[str]:
    times = list(eval_times)
    try:
        from survival_config import labels_for_eval_times
        return labels_for_eval_times([float(t) for t in times])
    except ImportError:
        pass
    if len(times) == len(DEFAULT_EVAL_TIME_LABELS) and all(
        abs(a - b) < 1.0 for a, b in zip(times, DEFAULT_EVAL_TIMES)
    ):
        return list(DEFAULT_EVAL_TIME_LABELS)
    labels: List[str] = []
    for t in times:
        matched = None
        for default_t, lb in zip(DEFAULT_EVAL_TIMES, DEFAULT_EVAL_TIME_LABELS):
            if abs(float(t) - float(default_t)) < 1.0:
                matched = lb
                break
        if matched is not None:
            labels.append(matched)
        else:
            labels.append(f'{int(t)}d' if float(t) == int(t) else f'{float(t):.0f}d')
    return labels


def _label_for_eval_time(t: float, eval_times: Sequence[float], labels: Sequence[str]) -> str:
    """Map a (possibly clipped) horizon back to its original label."""
    times = np.asarray(eval_times, dtype=float).ravel()
    if times.size == 0 or len(labels) == 0:
        return _labels_for_times([t])[0]
    idx = int(np.argmin(np.abs(times - float(t))))
    return str(labels[idx])


def predict_risk(search, X: pd.DataFrame) -> np.ndarray:
    """Risk scores from a fitted sklearn search or pipeline."""
    try:
        return np.asarray(search.predict(X), dtype=float).ravel()
    except Exception:
        return np.asarray(search.best_estimator_.predict(X), dtype=float).ravel()


def _resolve_fitted_pipeline(search_or_pipeline):
    """Return ``best_estimator_`` from a search object, else the pipeline itself."""
    return getattr(search_or_pipeline, 'best_estimator_', search_or_pipeline)


def predict_risk_and_survival_curves(
    search_or_pipeline,
    X: pd.DataFrame,
    eval_times: Optional[Sequence[float]] = None,
    *,
    compute_survival_curves: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Risk scores and optional survival curves with one preprocessing pass.

    Imputation, scaling and FS run once; ``survival_model.predict(Xt)`` gives risk
    and ``survival_probability_matrix(..., X_transformed=Xt)`` the curves. Falls
    back to full-pipeline ``predict_risk`` if the shared transform path fails.
    """
    pipeline = _resolve_fitted_pipeline(search_or_pipeline)
    times = np.asarray(
        eval_times if eval_times is not None else DEFAULT_EVAL_TIMES,
        dtype=float,
    )

    surv_step = None
    if hasattr(pipeline, 'named_steps'):
        surv_step = pipeline.named_steps.get('survival_model')

    Xt: Optional[pd.DataFrame] = None
    if surv_step is not None and hasattr(pipeline, 'steps'):
        try:
            Xt = _transform_pipeline_features(pipeline, X)
            if not isinstance(Xt, pd.DataFrame):
                Xt = pd.DataFrame(np.asarray(Xt, dtype=float))
            risk = np.asarray(surv_step.predict(Xt), dtype=float).ravel()
        except Exception as exc:
            logger.debug(
                'Shared transform risk prediction failed; falling back to pipeline.predict: %s',
                exc,
            )
            Xt = None
            risk = predict_risk(search_or_pipeline, X)
    else:
        risk = predict_risk(search_or_pipeline, X)

    surv_probs: Optional[np.ndarray] = None
    if compute_survival_curves:
        surv_probs = survival_probability_matrix(
            pipeline,
            X,
            times,
            X_transformed=Xt,
        )
    return risk, surv_probs


def _survival_bootstrap_draw(d_tr, e_tr, d_b, e_b, risk_b, surv_b, times, clip_b):
    """One resample's metrics, or None on failure. Module-level for Parallel."""
    try:
        return evaluate_survival_predictions(
            d_tr, e_tr, d_b, e_b, risk_b,
            duration_train_for_ipcw=d_tr,
            event_train_for_ipcw=e_tr,
            survival_probs_eval=surv_b,
            eval_times=times,
            duration_clip_for_horizons=clip_b,
        )
    except Exception as exc:
        logger.debug('Bootstrap metric step failed: %s', exc)
        return None


def bootstrap_survival_metric_cis(
    duration_train: Union[pd.Series, np.ndarray],
    event_train: Union[pd.Series, np.ndarray],
    duration_eval: Union[pd.Series, np.ndarray],
    event_eval: Union[pd.Series, np.ndarray],
    risk_eval: np.ndarray,
    *,
    survival_probs_eval: Optional[np.ndarray] = None,
    eval_times: Optional[Sequence[float]] = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
    random_state: int = 0,
    duration_clip_for_horizons: Optional[np.ndarray] = None,
    n_jobs: int = 1,
) -> Dict[str, float]:
    """
    Percentile bootstrap CIs for survival metrics (reference-project style).

    Resamples the evaluation cohort with replacement and indexes predictions the
    same way (no refit); training outcomes stay fixed for IPCW metrics (Uno,
    td-AUC, IBS). Indices come sequentially from one seeded RNG, so results do not
    depend on ``n_jobs``; only per-draw metrics run in parallel. Returns keys such
    as ``Harrell C-index CI low`` / ``... CI high``, likewise for Uno, IBS,
    calibration summaries and horizon metrics.
    """
    n_boot = max(int(n_bootstrap), 1)
    times = np.asarray(
        eval_times if eval_times is not None else DEFAULT_EVAL_TIMES,
        dtype=float,
    )
    d_tr, e_tr = _as_arrays(duration_train, event_train)
    d_ev, e_ev = _as_arrays(duration_eval, event_eval)
    risk = np.asarray(risk_eval, dtype=float).ravel()
    n = int(len(d_ev))
    if n < 5 or risk.size != n:
        return {}

    surv = None
    if survival_probs_eval is not None:
        surv = np.asarray(survival_probs_eval, dtype=float)
        if surv.ndim != 2 or surv.shape[0] != n:
            surv = None

    horizon_clip_base = (
        np.asarray(duration_clip_for_horizons, dtype=float).ravel()
        if duration_clip_for_horizons is not None
        else d_ev
    )

    rng = np.random.RandomState(int(random_state))
    idxs = [rng.randint(0, n, size=n) for _ in range(n_boot)]

    def _draw_args(idx):
        d_b = d_ev[idx]
        e_b = e_ev[idx]
        risk_b = risk[idx]
        surv_b = surv[idx] if surv is not None else None
        clip_b = horizon_clip_base[idx] if horizon_clip_base.size == n else horizon_clip_base
        return (d_tr, e_tr, d_b, e_b, risk_b, surv_b, times, clip_b)

    print(f"[BOOTSTRAP] {n_boot} resamples on {n_jobs or 1} worker(s)")
    if n_jobs and n_jobs != 1:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_survival_bootstrap_draw)(*_draw_args(idx)) for idx in idxs
        )
    else:
        results = [_survival_bootstrap_draw(*_draw_args(idx)) for idx in idxs]

    collected: Dict[str, List[float]] = {}
    for m in results:
        if not m:
            continue
        for key, val in m.items():
            if key.endswith(' CI low') or key.endswith(' CI high'):
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            # Drop NaN / Inf so failed ICI (degenerate Cox+RCS) does not dilute
            # percentile CIs used by Survival Calibration-by-horizon plots.
            if not np.isfinite(fval):
                continue
            collected.setdefault(key, []).append(fval)

    # Same rule as classification/regression: no CI from < 95% valid draws
    # (e.g. a late horizon undefined in many resamples) or for an undefined point.
    point = _survival_bootstrap_draw(d_tr, e_tr, d_ev, e_ev, risk, surv, times, horizon_clip_base)
    return percentile_ci_from_replicates(
        collected, ci_level=ci_level, n_requested=n_boot, point=point or None,
    )


def evaluate_survival_predictions(
    duration_train: Union[pd.Series, np.ndarray],
    event_train: Union[pd.Series, np.ndarray],
    duration_eval: Union[pd.Series, np.ndarray],
    event_eval: Union[pd.Series, np.ndarray],
    risk_eval: np.ndarray,
    *,
    duration_train_for_ipcw: Optional[np.ndarray] = None,
    event_train_for_ipcw: Optional[np.ndarray] = None,
    survival_probs_eval: Optional[np.ndarray] = None,
    eval_times: Optional[Sequence[float]] = None,
    duration_clip_for_horizons: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute the discrimination, calibration and error metrics for one split (train or test).

    For test/external splits, pass train duration/event for Uno, AUC, and IBS.
    """
    times = np.asarray(
        eval_times if eval_times is not None else DEFAULT_EVAL_TIMES,
        dtype=float,
    )
    d_ev, e_ev = _as_arrays(duration_eval, event_eval)
    d_tr = duration_train_for_ipcw if duration_train_for_ipcw is not None else _as_arrays(duration_train, event_train)[0]
    e_tr = event_train_for_ipcw if event_train_for_ipcw is not None else _as_arrays(duration_train, event_train)[1]

    metrics: Dict[str, float] = {
        'Harrell C-index': harrell_c_index(d_ev, e_ev, risk_eval),
    }

    metrics['Uno C-index'] = uno_c_index(d_tr, e_tr, d_ev, e_ev, risk_eval)

    horizon_clip = (
        duration_clip_for_horizons
        if duration_clip_for_horizons is not None
        else d_ev
    )

    metrics.update(
        time_dependent_auc(
            d_tr, e_tr, d_ev, e_ev, risk_eval, times,
            duration_clip_other=horizon_clip,
        )
    )
    metrics['Integrated Brier Score'] = integrated_brier_score(
        d_tr, e_tr, d_ev, e_ev, survival_probs_eval, times,
        duration_other=horizon_clip,
    )
    if times.size == 1:
        metrics[f'Brier Score {_labels_for_times(times)[0]}'] = brier_score_at_horizon(
            d_tr, e_tr, d_ev, e_ev, survival_probs_eval, times,
            duration_other=horizon_clip,
        )

    # Same horizon set as td-AUC/IBS: before the shortest follow-up, KM incidence is 0.
    cal_times = _drop_horizons_before_followup(
        _clip_eval_times_to_train(d_tr, times, duration_other=horizon_clip), d_ev,
    )
    if survival_probs_eval is not None and cal_times.size:
        estimate = np.asarray(survival_probs_eval, dtype=float)
        if estimate.ndim == 2 and estimate.shape[1] == len(times):
            col_idx = [int(np.argmin(np.abs(times - t))) for t in cal_times]
            metrics.update(
                survival_calibration_metrics(
                    d_ev,
                    e_ev,
                    estimate[:, col_idx],
                    cal_times,
                    label_times=times,
                )
            )
        else:
            metrics.update(
                survival_calibration_metrics(
                    d_ev, e_ev, survival_probs_eval, times,
                )
            )
    else:
        metrics.update(
            survival_calibration_metrics(d_ev, e_ev, None, times)
        )
    return metrics


def evaluate_pipeline_splits(
    search,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame],
    y_test: Optional[pd.DataFrame],
    *,
    model_name: str = '',
    eval_times: Optional[Sequence[float]] = None,
    compute_survival_curves: bool = True,
    bootstrap_ci: bool = DEFAULT_BOOTSTRAP_CI,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    bootstrap_include_train: bool = True,
    n_jobs: int = 1,
) -> Dict[str, Any]:
    """
    Single-pass train/test evaluation: metrics plus arrays for artifact export.

    Risk and curves share one imputation, scaling and FS transform per split. With
    ``X_test`` / ``y_test`` None (train on all data) only Train is scored. With
    ``bootstrap_ci``, Test CIs are always computed and Train CIs by default
    (``bootstrap_include_train=True``) so C-indices Summary and other Train/Test
    plots show whiskers on both splits.
    """
    times = np.asarray(
        eval_times if eval_times is not None else DEFAULT_EVAL_TIMES,
        dtype=float,
    )
    d_tr, e_tr = _as_arrays(y_train['duration'], y_train['event'])
    has_test = X_test is not None and y_test is not None

    risk_tr, surv_tr = predict_risk_and_survival_curves(
        search,
        X_train,
        times,
        compute_survival_curves=compute_survival_curves,
    )
    metrics_tr = evaluate_survival_predictions(
        d_tr, e_tr, d_tr, e_tr, risk_tr,
        duration_train_for_ipcw=d_tr,
        event_train_for_ipcw=e_tr,
        survival_probs_eval=surv_tr,
        eval_times=times,
        duration_clip_for_horizons=d_tr,
    )

    if not has_test:
        if bootstrap_ci and bootstrap_include_train:
            n_boot = int(bootstrap_iterations)
            print(
                f'[SURVIVAL] Bootstrap {int(BOOTSTRAP_CI_LEVEL * 100)}% CIs '
                f'(n={n_boot}) on train (no internal Test split)...',
            )
            ci_tr = bootstrap_survival_metric_cis(
                d_tr, e_tr, d_tr, e_tr, risk_tr,
                survival_probs_eval=surv_tr,
                eval_times=times,
                n_bootstrap=n_boot,
                random_state=2,
                duration_clip_for_horizons=d_tr,
                n_jobs=n_jobs,
            )
            attach_bootstrap_cis_to_metrics(metrics_tr, ci_tr)
        log_harrell_uno_orientation_warning(
            metrics_tr.get('Harrell C-index', float('nan')),
            metrics_tr.get('Uno C-index', float('nan')),
            model_name=model_name,
            split='train',
        )
        log_split_metric_availability(
            metrics_tr,
            times,
            model_name=model_name or 'pipeline',
            split='train',
            n_subjects=int(len(d_tr)),
        )
        return {
            'metrics_train': metrics_tr,
            'metrics_test': {},
            'risk_train': risk_tr,
            'risk_test': None,
            'survival_probs_train': surv_tr,
            'survival_probs_test': None,
            'duration_train': d_tr,
            'duration_test': None,
            'event_train': e_tr,
            'event_test': None,
            'eval_times': times,
            'bootstrap_ci': bool(bootstrap_ci),
            'bootstrap_iterations': int(bootstrap_iterations) if bootstrap_ci else 0,
            'decision_curve_train': decision_curve_for_eval_times(
                d_tr, e_tr, surv_tr, times,
            ),
            'decision_curve_test': None,
        }

    d_te, e_te = _as_arrays(y_test['duration'], y_test['event'])

    risk_te, surv_te = predict_risk_and_survival_curves(
        search,
        X_test,
        times,
        compute_survival_curves=compute_survival_curves,
    )
    if compute_survival_curves and surv_te is None:
        print(
            '[SURVIVAL] Survival probability curves could not be computed; '
            'Integrated Brier score, calibration metrics, and some horizons may be empty. '
            f'Max train follow-up={_max_followup_time(d_tr):.1f}, '
            f'max test follow-up={_max_followup_time(d_te):.1f}, '
            f'eval horizons (days)={times.tolist()}.',
        )
        if model_name in SKSURV_ML_MODEL_NAMES and not _sksurv_available():
            print(
                '[SURVIVAL] scikit-survival is required for RSF/EST survival curves, '
                'Uno C-index, td-AUC, and IBS.',
            )

    metrics_te = evaluate_survival_predictions(
        d_tr, e_tr, d_te, e_te, risk_te,
        duration_train_for_ipcw=d_tr,
        event_train_for_ipcw=e_tr,
        survival_probs_eval=surv_te,
        eval_times=times,
        duration_clip_for_horizons=d_te,
    )

    if bootstrap_ci:
        n_boot = int(bootstrap_iterations)
        print(
            f'[SURVIVAL] Bootstrap {int(BOOTSTRAP_CI_LEVEL * 100)}% CIs '
            f'(n={n_boot}) on test'
            + (' + train' if bootstrap_include_train else '')
            + '...',
        )
        ci_te = bootstrap_survival_metric_cis(
            d_tr, e_tr, d_te, e_te, risk_te,
            survival_probs_eval=surv_te,
            eval_times=times,
            n_bootstrap=n_boot,
            random_state=1,
            duration_clip_for_horizons=d_te,
            n_jobs=n_jobs,
        )
        attach_bootstrap_cis_to_metrics(metrics_te, ci_te)
        if bootstrap_include_train:
            ci_tr = bootstrap_survival_metric_cis(
                d_tr, e_tr, d_tr, e_tr, risk_tr,
                survival_probs_eval=surv_tr,
                eval_times=times,
                n_bootstrap=n_boot,
                random_state=2,
                duration_clip_for_horizons=d_tr,
                n_jobs=n_jobs,
            )
            attach_bootstrap_cis_to_metrics(metrics_tr, ci_tr)

    for split_label, metrics in (('train', metrics_tr), ('test', metrics_te)):
        log_harrell_uno_orientation_warning(
            metrics.get('Harrell C-index', float('nan')),
            metrics.get('Uno C-index', float('nan')),
            model_name=model_name,
            split=split_label,
        )
        n_subjects = int(len(d_tr) if split_label == 'train' else len(d_te))
        log_split_metric_availability(
            metrics,
            times,
            model_name=model_name or 'pipeline',
            split=split_label,
            n_subjects=n_subjects,
        )

    return {
        'metrics_train': metrics_tr,
        'metrics_test': metrics_te,
        'risk_train': risk_tr,
        'risk_test': risk_te,
        'survival_probs_train': surv_tr,
        'survival_probs_test': surv_te,
        'duration_train': d_tr,
        'duration_test': d_te,
        'event_train': e_tr,
        'event_test': e_te,
        'eval_times': times,
        'bootstrap_ci': bool(bootstrap_ci),
        'bootstrap_iterations': int(bootstrap_iterations) if bootstrap_ci else 0,
        'decision_curve_train': decision_curve_for_eval_times(
            d_tr, e_tr, surv_tr, times,
        ),
        'decision_curve_test': decision_curve_for_eval_times(
            d_te, e_te, surv_te, times,
        ),
    }


def build_external_plot_bundle(
    search,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_external: pd.DataFrame,
    y_external: pd.DataFrame,
    *,
    eval_times: Optional[Sequence[float]] = None,
    compute_survival_curves: bool = True,
    risk_external: Optional[np.ndarray] = None,
    survival_probs_external: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Prediction arrays for external-cohort survival plots (risk KM, calibration, censoring).
    Training cohort is retained as the IPCW / calibration reference split.

    Pass ``risk_external`` / ``survival_probs_external`` to reuse predictions from a
    prior ``evaluate_fitted_search`` / ``evaluate_external_cohort`` call.
    """
    times = np.asarray(
        eval_times if eval_times is not None else DEFAULT_EVAL_TIMES,
        dtype=float,
    )
    d_tr, e_tr = _as_arrays(y_train['duration'], y_train['event'])
    d_ext, e_ext = _as_arrays(y_external['duration'], y_external['event'])

    if risk_external is None:
        risk_external, survival_probs_external = predict_risk_and_survival_curves(
            search,
            X_external,
            times,
            compute_survival_curves=compute_survival_curves,
        )
    elif compute_survival_curves and survival_probs_external is None:
        _, survival_probs_external = predict_risk_and_survival_curves(
            search,
            X_external,
            times,
            compute_survival_curves=True,
        )

    return {
        'duration_train': d_tr,
        'event_train': e_tr,
        'duration_external': d_ext,
        'event_external': e_ext,
        'risk_external': risk_external,
        'survival_probs_external': survival_probs_external,
        'eval_times': times,
    }


def _evaluate_fitted_split_core(
    search,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    y_eval: pd.DataFrame,
    *,
    eval_times: Optional[Sequence[float]] = None,
    compute_survival_curves: bool = True,
    model_name: str = '',
    split: str = '',
    bootstrap_ci: bool = DEFAULT_BOOTSTRAP_CI,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    n_jobs: int = 1,
) -> Dict[str, Any]:
    """Shared one-pass evaluation: metrics + prediction arrays for one cohort."""
    times = np.asarray(
        eval_times if eval_times is not None else DEFAULT_EVAL_TIMES,
        dtype=float,
    )
    d_tr, e_tr = _as_arrays(y_train['duration'], y_train['event'])
    d_ev, e_ev = _as_arrays(y_eval['duration'], y_eval['event'])

    risk, surv_probs = predict_risk_and_survival_curves(
        search,
        X_eval,
        times,
        compute_survival_curves=compute_survival_curves,
    )

    metrics = evaluate_survival_predictions(
        d_tr, e_tr, d_ev, e_ev, risk,
        duration_train_for_ipcw=d_tr,
        event_train_for_ipcw=e_tr,
        survival_probs_eval=surv_probs,
        eval_times=times,
        duration_clip_for_horizons=d_ev,
    )
    if bootstrap_ci:
        ci = bootstrap_survival_metric_cis(
            d_tr, e_tr, d_ev, e_ev, risk,
            survival_probs_eval=surv_probs,
            eval_times=times,
            n_bootstrap=int(bootstrap_iterations),
            random_state=3,
            duration_clip_for_horizons=d_ev,
            n_jobs=n_jobs,
        )
        attach_bootstrap_cis_to_metrics(metrics, ci)
    log_harrell_uno_orientation_warning(
        metrics.get('Harrell C-index', float('nan')),
        metrics.get('Uno C-index', float('nan')),
        model_name=model_name,
        split=split,
    )
    try:
        log_split_metric_availability(
            metrics,
            times,
            model_name=model_name or 'pipeline',
            split=split or 'eval',
            n_subjects=int(len(d_ev)),
        )
    except Exception:
        pass

    return {
        'metrics': metrics,
        'risk': risk,
        'survival_probs': surv_probs,
        'duration_train': d_tr,
        'event_train': e_tr,
        'duration_eval': d_ev,
        'event_eval': e_ev,
        'eval_times': times,
        'decision_curve': decision_curve_for_eval_times(
            d_ev, e_ev, surv_probs, times,
        ),
    }


def evaluate_fitted_search(
    search,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    y_eval: pd.DataFrame,
    *,
    eval_times: Optional[Sequence[float]] = None,
    compute_survival_curves: bool = True,
    model_name: str = '',
    split: str = '',
    bootstrap_ci: bool = DEFAULT_BOOTSTRAP_CI,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    n_jobs: int = 1,
) -> Dict[str, float]:
    """
    Metrics on one split using a fitted GridSearchCV / RandomizedSearchCV result.

    Risk and survival curves share one preprocessing pass on the evaluation cohort.
    """
    return _evaluate_fitted_split_core(
        search,
        X_train,
        y_train,
        X_eval,
        y_eval,
        eval_times=eval_times,
        compute_survival_curves=compute_survival_curves,
        model_name=model_name,
        split=split,
        bootstrap_ci=bootstrap_ci,
        bootstrap_iterations=bootstrap_iterations,
        n_jobs=n_jobs,
    )['metrics']


def evaluate_external_cohort(
    search,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_external: pd.DataFrame,
    y_external: pd.DataFrame,
    *,
    eval_times: Optional[Sequence[float]] = None,
    compute_survival_curves: bool = True,
    model_name: str = '',
    bootstrap_ci: bool = DEFAULT_BOOTSTRAP_CI,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    n_jobs: int = 1,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Single-pass external evaluation: metrics plus plot arrays.

    Avoids the previous double predict (evaluate_fitted_search + build_external_plot_bundle).
    """
    core = _evaluate_fitted_split_core(
        search,
        X_train,
        y_train,
        X_external,
        y_external,
        eval_times=eval_times,
        compute_survival_curves=compute_survival_curves,
        model_name=model_name,
        split='external',
        bootstrap_ci=bootstrap_ci,
        bootstrap_iterations=bootstrap_iterations,
        n_jobs=n_jobs,
    )
    bundle = {
        'duration_train': core['duration_train'],
        'event_train': core['event_train'],
        'duration_external': core['duration_eval'],
        'event_external': core['event_eval'],
        'risk_external': core['risk'],
        'survival_probs_external': core['survival_probs'],
        'eval_times': core['eval_times'],
        'decision_curve_external': core.get('decision_curve'),
    }
    return core['metrics'], bundle


def metrics_to_result_columns(metrics: Dict[str, float], split: str) -> Dict[str, Any]:
    """Flatten metric dict to per-split CSV columns, e.g. ``Harrell C-index | Test``."""
    from shared.results.results_format import metric_value_for_storage

    row: Dict[str, Any] = {}
    for key, value in metrics.items():
        row[f'{key} | {split}'] = metric_value_for_storage(value)

    row.update(compact_ci_columns_from_low_high(metrics, split, use_pipe=True))
    return row


def metrics_to_json_dict(metrics: Dict[str, float]) -> Dict[str, Any]:
    """JSON-serializable metrics (NaN becomes null)."""
    out: Dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, float) and np.isnan(v):
            out[k] = None
        else:
            out[k] = float(v) if isinstance(v, (float, np.floating)) else v
    return out
