# -*- coding: utf-8 -*-
"""
Normalize failed search combinations into Failed_Combinations.csv rows.

Handles a caught exception (build_caught_exception_failure_payload(), marked by
COMBO_FAILURE_MARKER) or a dead worker returning None (OOM, kill, crash).
failure_fields_from_result() maps both to Exception Type, Stage and Failure
Reason; worker_no_result_failure_reason() may hint at heavy steps
(Matrix Completion, SFS/SBS/Boruta, Quantile/Power scaling).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

COMBO_FAILURE_MARKER = '__combo_failure__'
EXCEPTION_TYPE_COLUMN = 'Exception Type'
STAGE_COLUMN = 'Stage'
FAILURE_REASON_COLUMN = 'Failure Reason'


def worker_no_result_failure_reason(
    *,
    imputation_algorithm: Optional[str] = None,
    feature_selection: Optional[str] = None,
    scaling_method: Optional[str] = None,
    stage: Optional[str] = None,
) -> str:
    """
    User-facing reason when an outer worker returns ``None``.

    That usually means the process died (OOM / kill / hard crash) rather than a
    caught Python exception inside ``run_single_combination``.
    """
    hints = []

    impute = str(imputation_algorithm or '').strip()
    impute_l = impute.lower()
    if (
        'Matrix Completion' in impute
        or 'softimpute' in impute_l
        or 'nuclear' in impute_l
    ):
        hints.append('possible OOM/timeout during Matrix Completion')

    fs = str(feature_selection or '').strip()
    if fs in (
        'Sequential Forward Selection',
        'Sequential Backward Selection',
        'Boruta',
    ):
        hints.append(f'heavy feature selection ({fs})')

    scaling = str(scaling_method or '').strip()
    if scaling in ('Quantile Transformer', 'Power Transformer'):
        hints.append(f'costly scaling ({scaling})')

    message = 'Worker died or returned no result'
    if hints:
        message += f' ({"; ".join(hints)})'
    stage_text = str(stage or '').strip()
    if stage_text:
        message += f' [last known stage: {stage_text}]'
    message += '. See logs.'
    return message


def format_exception_failure_reason(exc: BaseException) -> str:
    """Short, CSV-friendly exception summary."""
    exc_type = type(exc).__name__
    text = str(exc or '').strip().replace('\n', ' ')
    if len(text) > 300:
        text = text[:297] + '...'
    if text:
        return f'{exc_type}: {text}'
    return exc_type


def build_caught_exception_failure_payload(
    exc: BaseException,
    *,
    stage: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Structured failure payload returned from a living worker after a caught error.

    Parent SEARCH loops detect this via :func:`is_combo_failure_payload`.
    """
    stage_text = str(stage or 'combination execution').strip() or 'combination execution'
    return {
        COMBO_FAILURE_MARKER: True,
        EXCEPTION_TYPE_COLUMN: type(exc).__name__,
        STAGE_COLUMN: stage_text,
        FAILURE_REASON_COLUMN: format_exception_failure_reason(exc),
    }


def is_combo_failure_payload(result: Any) -> bool:
    """True when ``result`` is a structured combo-failure dict from a worker."""
    return isinstance(result, Mapping) and bool(result.get(COMBO_FAILURE_MARKER))


def failure_fields_from_result(
    result: Any,
    *,
    imputation_algorithm: Optional[str] = None,
    feature_selection: Optional[str] = None,
    scaling_method: Optional[str] = None,
) -> Dict[str, str]:
    """
    Normalize Exception Type / Stage / Failure Reason for Failed_Combinations.csv.

    A worker exception payload gives its own fields; ``None`` (dead worker)
    gives the worker-no-result message and an empty exception type.
    """
    if is_combo_failure_payload(result):
        return {
            EXCEPTION_TYPE_COLUMN: str(result.get(EXCEPTION_TYPE_COLUMN) or ''),
            STAGE_COLUMN: str(result.get(STAGE_COLUMN) or ''),
            FAILURE_REASON_COLUMN: str(
                result.get(FAILURE_REASON_COLUMN)
                or 'Combination failed (see logs).'
            ),
        }

    # True worker death / missing IPC result
    return {
        EXCEPTION_TYPE_COLUMN: '',
        STAGE_COLUMN: str(result.get(STAGE_COLUMN) if isinstance(result, Mapping) else '') or '',
        FAILURE_REASON_COLUMN: worker_no_result_failure_reason(
            imputation_algorithm=imputation_algorithm,
            feature_selection=feature_selection,
            scaling_method=scaling_method,
        ),
    }
