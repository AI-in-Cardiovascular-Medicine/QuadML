# -*- coding: utf-8 -*-
"""
File-based search progress and Stop signalling for joblib/loky workers.

Workers merge updates into search_progress.json in the run folder (under a
cross-process lock), which main_window polls; the bar spans about 10 to 95%, with
soft credit for running combinations. Stop writes search_cancel.flag and
raise_if_search_cancelled raises SearchCancelledError. A missing run folder is
never created here, as that would bring back stale dated folder names.
run_combination_with_progress skips cancelled combinations and turns their
exceptions into search_failures payloads.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from shared.results.abbreviations import combine_imputation_method_strategy

_PROGRESS_FILENAME = 'search_progress.json'
_CANCEL_FILENAME = 'search_cancel.flag'
_LOCK_FILENAME = 'search_progress.lock'
_write_lock = threading.Lock()

# Keys that must survive partial / adaptive updates.
_PROGRESS_CORE_KEYS = (
    'phase',
    'step',
    'detail',
    'current',
    'running',
    'last_completed',
    'completed',
    'total',
    'search_started_at',
    'last_progress_at',
    'max_parallel',
    'force_percent',
)
# Overall procedure bar layout (prep is short; search owns most of the bar).
PROGRESS_START = 0
PROGRESS_CONFIG = 2
PROGRESS_DATA_START = 3
PROGRESS_DATA_READ = 5
PROGRESS_DATA_CLEAN = 7
PROGRESS_DATA_CLEAN_EXT = 8
PROGRESS_DATA_ID = 9
PROGRESS_DATA_ID_EXT = 10
PROGRESS_SEARCH_BASE = 10
PROGRESS_SEARCH_SPAN = 85  # search occupies about 10% to 95%
PROGRESS_FINALIZE = 95
PROGRESS_DONE = 100

# Soft in-flight credit while combinations are running (never claims a full combo).
_RUNNING_SOFT_CAP = 0.85
_DEFAULT_EST_SECONDS_PER_COMBO = 25.0


class SearchCancelledError(Exception):
    """Raised when Stop Procedure cancels combinatorial search."""


def _progress_path(output_folder: str) -> str:
    return os.path.join(output_folder, _PROGRESS_FILENAME)


def _cancel_path(output_folder: str) -> str:
    return os.path.join(output_folder, _CANCEL_FILENAME)


def _lock_path(output_folder: str) -> str:
    return os.path.join(output_folder, _LOCK_FILENAME)


@contextmanager
def _cross_process_lock(output_folder: str):
    """Best-effort exclusive lock so loky workers don't clobber progress JSON.

    Does not create ``output_folder``: creating it here would bring back stale
    dated run folder names after a mode-state restore (cancel/clear with a
    historical path).
    """
    if not output_folder or not os.path.isdir(output_folder):
        yield
        return
    lock_file = None
    try:
        lock_file = open(_lock_path(output_folder), 'a+b')
        if os.name == 'nt':
            import msvcrt

            # Lock one byte; retry briefly under contention.
            for _ in range(50):
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.02)
            else:
                # Could not lock; continue without exclusive access.
                pass
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    except Exception:
        yield
    finally:
        if lock_file is not None:
            try:
                if os.name == 'nt':
                    import msvcrt

                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                lock_file.close()
            except Exception:
                pass


def request_search_cancel(output_folder: Optional[str]) -> None:
    """Signal all joblib workers (including loky children) to stop ASAP."""
    if not output_folder or not os.path.isdir(output_folder):
        # Never create a missing run folder here; that would bring back stale dated names.
        return
    path = _cancel_path(output_folder)
    try:
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write('1')
    except OSError:
        pass
    mark_search_stopping(output_folder)


def clear_search_cancel(output_folder: Optional[str]) -> None:
    if not output_folder:
        return
    path = _cancel_path(output_folder)
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def is_search_cancelled(output_folder: Optional[str]) -> bool:
    if not output_folder:
        return False
    return os.path.isfile(_cancel_path(output_folder))


def raise_if_search_cancelled(output_folder: Optional[str]) -> None:
    """Raise SearchCancelledError when the Stop flag is present."""
    if is_search_cancelled(output_folder):
        raise SearchCancelledError('Procedure stopped by user.')


def mark_search_stopping(output_folder: Optional[str]) -> None:
    """Update progress UI state so Stop is visible while the process tree dies."""
    if not output_folder:
        return

    def _mutate(state: Dict[str, Any]) -> Dict[str, Any]:
        state['phase'] = 'procedure'
        state['step'] = 'Stopping procedure'
        state['detail'] = 'Stopping all running combinations…'
        state['running'] = []
        state['current'] = ''
        return state

    _mutate_progress_state(output_folder, _mutate)

def _read_state_unlocked(output_folder: str) -> Dict[str, Any]:
    path = _progress_path(output_folder)
    if not os.path.isfile(path):
        return {}
    last_err: Optional[BaseException] = None
    for attempt in range(6):
        try:
            with open(path, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            last_err = exc
            time.sleep(0.015 * (attempt + 1))
    _ = last_err
    return {}


def _preserve_core_fields(previous: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Keep combinatorial progress fields if an update accidentally drops them."""
    out = dict(incoming or {})
    prev = previous or {}
    try:
        prev_total = int(prev.get('total') or 0)
    except (TypeError, ValueError):
        prev_total = 0
    try:
        new_total = int(out.get('total') or 0)
    except (TypeError, ValueError):
        new_total = 0
    if prev_total > 0 and new_total <= 0:
        out['total'] = prev_total
    try:
        prev_completed = int(prev.get('completed') or 0)
    except (TypeError, ValueError):
        prev_completed = 0
    try:
        new_completed = int(out.get('completed') or 0)
    except (TypeError, ValueError):
        new_completed = 0
    # Never allow a partial write to rewind completed downward unless total reset.
    if prev_total > 0 and new_total == prev_total and new_completed < prev_completed:
        out['completed'] = prev_completed
    if prev.get('phase') and not out.get('phase'):
        out['phase'] = prev.get('phase')
    if prev.get('search_started_at') and not out.get('search_started_at'):
        out['search_started_at'] = prev.get('search_started_at')
    if prev.get('max_parallel') and not out.get('max_parallel'):
        out['max_parallel'] = prev.get('max_parallel')
    if prev.get('last_completed') and not out.get('last_completed'):
        out['last_completed'] = prev.get('last_completed')
    return out


def _write_state(output_folder: str, state: Dict[str, Any]) -> None:
    if not output_folder or not os.path.isdir(output_folder):
        # Run folder must already exist (created by Start Procedure). Do not
        # invent dated directories from a restored historical path.
        return
    path = _progress_path(output_folder)
    try:
        tmp_path = f'{path}.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as fh:
            json.dump(state, fh, ensure_ascii=True)
        os.replace(tmp_path, path)
    except OSError:
        pass


def _mutate_progress_state(
    output_folder: str,
    mutator: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
    *,
    require_total: bool = False,
) -> None:
    """
    Thread- and process-safe read/modify/write for ``search_progress.json``.

    ``mutator`` receives the current state dict and may modify it in place, or
    return a new dict. Return ``None`` (and leave state unchanged) to abort.
    """
    if not output_folder:
        return
    with _write_lock:
        with _cross_process_lock(output_folder):
            previous = _read_state_unlocked(output_folder)
            if require_total and int(previous.get('total') or 0) <= 0:
                # Avoid writing adaptive-only snapshots that erase combo progress.
                previous = _read_state_unlocked(output_folder)
                if int(previous.get('total') or 0) <= 0:
                    return
            state = dict(previous)
            result = mutator(state)
            if result is None:
                return
            if isinstance(result, dict):
                state = result
            state = _preserve_core_fields(previous, state)
            state['last_progress_at'] = time.time()
            _write_state(output_folder, state)

def _running_labels(state: Dict[str, Any]) -> List[str]:
    running = state.get('running')
    if isinstance(running, list):
        labels = [str(item).strip() for item in running if str(item).strip()]
        if labels:
            return labels
    current = str(state.get('current', '') or '').strip()
    return [current] if current else []


def clear_search_progress(output_folder: Optional[str]) -> None:
    if not output_folder:
        return
    clear_search_cancel(output_folder)
    with _write_lock:
        with _cross_process_lock(output_folder):
            path = _progress_path(output_folder)
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass


def init_search_progress(
    output_folder: str,
    total: int,
    *,
    max_parallel: Optional[int] = None,
) -> None:
    """Reset progress at the start of a combinatorial search."""
    if not output_folder:
        return
    clear_search_cancel(output_folder)
    try:
        parallel = max(1, int(max_parallel)) if max_parallel is not None else None
    except (TypeError, ValueError):
        parallel = None
    total_n = max(0, int(total))
    now = time.time()
    step = 'Preparing model search'
    if total_n > 0:
        if parallel and parallel > 1:
            step = f'Starting {total_n} combinations (up to {parallel} at once)'
        else:
            step = f'Starting {total_n} combinations'

    def _init(_state: Dict[str, Any]) -> Dict[str, Any]:
        state = {
            'phase': 'ml_search',
            'step': step,
            'current': '',
            'running': [],
            'last_completed': '',
            'completed': 0,
            'total': total_n,
            'search_started_at': now,
            'last_progress_at': now,
        }
        if parallel is not None:
            state['max_parallel'] = parallel
            state['adaptive_outer_current'] = parallel
            state['adaptive_outer_target'] = parallel
            state['adaptive_last_action'] = 'hold'
            state['adaptive_reason'] = ''
            state['adaptive_ram_ratio'] = 0.0
        return state

    # Full reset: bypass the preserve logic by writing under lock directly.
    with _write_lock:
        with _cross_process_lock(output_folder):
            _write_state(output_folder, _init({}))


def report_procedure_step(
    output_folder: str,
    step: str,
    *,
    phase: str = 'procedure',
    detail: str = '',
) -> None:
    """Record a high-level pipeline step (data prep, finalize, etc.)."""
    if not output_folder:
        return

    def _mutate(state: Dict[str, Any]) -> Dict[str, Any]:
        phase_s = str(phase or 'procedure').strip()
        # Once combinatorial search has initialized, do not overwrite live combo
        # step/running fields with the coarse "ML model search" procedure label.
        try:
            total = int(state.get('total') or 0)
        except (TypeError, ValueError):
            total = 0
        if phase_s == 'ml_search' and total > 0:
            state['phase'] = 'ml_search'
            if detail:
                state['detail'] = str(detail).strip()
            return state
        state['phase'] = phase_s
        state['step'] = str(step or '').strip()
        if detail:
            state['detail'] = str(detail).strip()
        elif 'detail' in state:
            state.pop('detail', None)
        return state

    _mutate_progress_state(output_folder, _mutate)

def combination_label_for_parts(
    mode: str,
    *,
    model: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    cleaning_method: str = '',
    dimensionality_reduction: str = '',
) -> str:
    """Human-readable single-line label for the Progress panel.

    Stage order matches Results: Cleaning, Imputation, Scaling,
    Feature Selection, [Dimensionality Reduction], Model.
    """
    model_col = {
        'classification': 'Classifier',
        'regression': 'Regressor',
        'survival': 'Survival Model',
        'clustering': 'Clustering Model',
    }.get(mode, 'Model')
    parts = []
    cleaning = str(cleaning_method or '').strip()
    if cleaning and cleaning.lower() not in ('n/a', 'nan', 'none', 'unknown'):
        parts.append(f'Cleaning method: {cleaning}')
    parts.extend([
        f'Imputation: {imputation}',
        f'Scaling: {scaling_method}',
        f'Feature selection: {feature_selection}',
    ])
    dr = str(dimensionality_reduction or '').strip()
    if dr:
        parts.append(f'Dimensionality reduction: {dr}')
    parts.append(f'{model_col}: {model}')
    return ' | '.join(parts)


def combination_label_from_combo(
    mode: str,
    combo_args: Sequence[Any],
    *,
    cleaning_method: str = '',
) -> str:
    impute_strategy, impute_method = combo_args[0], combo_args[1]
    scaling_method = combo_args[2]
    feature_selection = combo_args[3]
    dimensionality_reduction = ''
    # Regression / Classification / Clustering FS x DR tuples:
    # (impute, impute_method, scale, FS, DR, model, est).
    # Survival: (impute, impute_method, scale, FS, DR, model).
    if str(mode) in ('regression', 'classification', 'clustering') and len(combo_args) >= 7:
        dimensionality_reduction = str(combo_args[4] or '')
        model_name = combo_args[5]
    elif str(mode) == 'survival' and len(combo_args) >= 6:
        dimensionality_reduction = str(combo_args[4] or '')
        model_name = combo_args[5]
    else:
        model_name = combo_args[4]
    imputation = combine_imputation_method_strategy(impute_method, impute_strategy)
    return combination_label_for_parts(
        mode,
        model=str(model_name),
        feature_selection=str(feature_selection),
        scaling_method=str(scaling_method),
        imputation=imputation,
        cleaning_method=str(cleaning_method or ''),
        dimensionality_reduction=dimensionality_reduction,
    )


def report_combination_started(output_folder: str, label: str) -> None:
    if not output_folder:
        return
    label = str(label or '').strip()
    if not label:
        return

    def _mutate(state: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        running = _running_labels(state)
        if label not in running:
            running.append(label)
        state['phase'] = 'ml_search'
        state['step'] = 'Running model combination'
        state['running'] = running
        state['current'] = label
        state['last_progress_at'] = now
        if not state.get('search_started_at'):
            state['search_started_at'] = now
        state.pop('detail', None)
        return state

    _mutate_progress_state(output_folder, _mutate)


def report_combination_detail(
    output_folder: Optional[str],
    detail: str,
) -> None:
    """Attach a short detail line to the live ML-search progress panel (e.g. FS notes)."""
    if not output_folder:
        return
    text = str(detail or '').strip()
    if not text:
        return

    def _mutate(state: Dict[str, Any]) -> Dict[str, Any]:
        state['phase'] = 'ml_search'
        state['detail'] = text
        return state

    _mutate_progress_state(output_folder, _mutate)


def report_combination_finished(
    output_folder: str,
    label: str,
    *,
    success: bool,
) -> None:
    if not output_folder:
        return
    label = str(label or '').strip()

    def _mutate(state: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        running = [item for item in _running_labels(state) if item != label]
        state['running'] = running
        total = int(state.get('total', 0) or 0)
        completed = int(state.get('completed', 0) or 0)

        if success and label:
            state['last_completed'] = label
            state['completed'] = completed + 1
            completed += 1

        state['phase'] = state.get('phase') or 'ml_search'
        state['last_progress_at'] = now

        if running:
            state['step'] = 'Running model combination'
            state['current'] = running[0]
        elif completed >= total and total > 0:
            state['step'] = 'All combinations processed'
            state['current'] = ''
        else:
            state['step'] = 'Waiting for next combination'
            state['current'] = ''
        return state

    _mutate_progress_state(output_folder, _mutate)


def report_search_post_combo_stage(
    output_folder: Optional[str],
    step: str,
    *,
    detail: str = '',
    force_percent: Optional[int] = None,
) -> None:
    """
    Update progress after combinations finish (gather results, write CSV, shutdown).

    ``force_percent`` should stay in the ML-search band (about 90 to 94) until the GUI
    subprocess exits and main_window moves to finalize (95 to 100).
    """
    if not output_folder:
        return

    def _mutate(state: Dict[str, Any]) -> Dict[str, Any]:
        state['phase'] = 'ml_search'
        state['step'] = str(step or '').strip() or 'Finishing search'
        if detail:
            state['detail'] = str(detail).strip()
        elif 'detail' in state:
            state.pop('detail', None)
        state['running'] = []
        state['current'] = ''
        if force_percent is not None:
            try:
                state['force_percent'] = int(max(0, min(99, int(force_percent))))
            except (TypeError, ValueError):
                state.pop('force_percent', None)
        return state

    _mutate_progress_state(output_folder, _mutate)


def report_adaptive_throttle_state(
    output_folder: Optional[str],
    snapshot: Dict[str, Any],
) -> None:
    """
    Merge adaptive parallelism fields into ``search_progress.json``.

    Expected snapshot keys (from ``adaptive_throttle_snapshot``):
      adaptive_outer_current, adaptive_outer_target, adaptive_inner_current,
      adaptive_reason, adaptive_last_action,
      adaptive_ram_ratio, adaptive_cpu_ratio
    """
    if not output_folder or not isinstance(snapshot, dict):
        return

    def _mutate(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # Refuse to publish adaptive-only state that would erase combo counters.
        try:
            total = int(state.get('total') or 0)
        except (TypeError, ValueError):
            total = 0
        if total <= 0:
            return None
        for key in (
            'adaptive_outer_current',
            'adaptive_outer_target',
            'adaptive_inner_current',
            'adaptive_reason',
            'adaptive_last_action',
            'adaptive_ram_ratio',
            'adaptive_cpu_ratio',
            'adaptive_n_decreases',
            'adaptive_n_increases',
        ):
            if key in snapshot:
                state[key] = snapshot[key]
        try:
            current = int(snapshot.get('adaptive_outer_current'))
            state['max_parallel'] = max(1, current)
        except (TypeError, ValueError):
            pass
        state['phase'] = state.get('phase') or 'ml_search'
        return state

    _mutate_progress_state(output_folder, _mutate, require_total=True)


def read_search_progress(output_folder: Optional[str]) -> Dict[str, Any]:
    if not output_folder:
        return {}
    with _write_lock:
        with _cross_process_lock(output_folder):
            return _read_state_unlocked(output_folder)


def _phase_title(phase: str) -> str:
    titles = {
        'procedure': 'Pipeline',
        'data': 'Data preparation',
        'ml_search': 'ML model search',
        'finalize': 'Finalizing',
    }
    return titles.get(str(phase or '').strip(), 'Pipeline')


def format_progress_status_text(state: Dict[str, Any]) -> str:
    if not state:
        return ''
    phase = str(state.get('phase', '') or '').strip()
    step = str(state.get('step', '') or '').strip()
    detail = str(state.get('detail', '') or '').strip()
    last_completed = str(state.get('last_completed', '') or '').strip()
    completed = int(state.get('completed', 0) or 0)
    total = int(state.get('total', 0) or 0)
    running = _running_labels(state)

    try:
        max_parallel = int(state.get('max_parallel') or 0)
    except (TypeError, ValueError):
        max_parallel = 0

    lines = []
    if phase:
        header = _phase_title(phase)
        if phase == 'ml_search' and total > 0:
            finished = min(completed, total)
            active = min(total, finished + len(running))
            combo_pct = int(round(100.0 * finished / total)) if total else 0
            header = (
                f'{header} — {finished}/{total} combinations done ({combo_pct}%)'
                f', {len(running)} running'
            )
            if max_parallel > 1:
                header = f'{header} · up to {max_parallel} at once'
            elif max_parallel == 1:
                header = f'{header} · 1 at a time'
        lines.append(header)

    try:
        adaptive_current = int(state.get('adaptive_outer_current'))
        adaptive_target = int(state.get('adaptive_outer_target') or adaptive_current)
    except (TypeError, ValueError):
        adaptive_current = 0
        adaptive_target = 0
    if adaptive_current > 0 and adaptive_target > 0:
        action = str(state.get('adaptive_last_action') or 'hold').strip() or 'hold'
        try:
            ram_ratio = float(state.get('adaptive_ram_ratio') or 0.0)
        except (TypeError, ValueError):
            ram_ratio = 0.0
        try:
            cpu_ratio = float(state.get('adaptive_cpu_ratio') or 0.0)
        except (TypeError, ValueError):
            cpu_ratio = 0.0
        try:
            adaptive_inner = int(state.get('adaptive_inner_current') or 0)
        except (TypeError, ValueError):
            adaptive_inner = 0
        shape = f'{adaptive_current}/{adaptive_target}'
        if adaptive_inner > 0:
            shape = f'{shape}×{adaptive_inner}'
        # macOS only: replace false 0.00/0.00 with "unavailable".
        resource_part = f'CPU {cpu_ratio:.2f} · RAM {ram_ratio:.2f}'
        try:
            from shared.app.mac_modifications import mac_adaptive_cpu_ram_display
            mac_part = mac_adaptive_cpu_ram_display(cpu_ratio, ram_ratio)
            if mac_part:
                resource_part = mac_part
        except Exception:
            pass
        adaptive_line = (
            f'Adaptive parallelism: {shape} at once '
            f'({action} · {resource_part})'
        )
        reason = str(state.get('adaptive_reason') or '').strip()
        if reason and action != 'hold':
            adaptive_line = f'{adaptive_line} — {reason}'
        lines.append(adaptive_line)

    if step:
        lines.append(f'Step: {step}')

    if detail:
        lines.append(detail)

    if running:
        if len(running) == 1:
            lines.append(f'Running: {running[0]}')
        else:
            lines.append(f'Running ({len(running)}):')
            lines.extend(f'  • {item}' for item in running)
    elif phase == 'ml_search' and total > 0 and completed < total:
        lines.append(f'Queued: next up is combination {completed + 1} of {total}')

    if last_completed and phase == 'ml_search' and last_completed not in running:
        lines.append(f'Last finished: {last_completed}')

    return '\n'.join(lines)


def ml_search_progress_percent(
    state: Dict[str, Any],
    base: int = PROGRESS_SEARCH_BASE,
    span: int = PROGRESS_SEARCH_SPAN,
    *,
    now: Optional[float] = None,
) -> Optional[int]:
    """
    Map combination progress to the procedure bar.

    Uses completed/total for the solid advance, plus a smooth soft credit while
    combinations are running so the bar keeps moving between finishes.
    """
    phase = str(state.get('phase', '') or '').strip()
    if phase and phase != 'ml_search':
        return None

    # Explicit post-combo stages (gather / write CSV / shutdown workers).
    if state.get('force_percent') is not None:
        try:
            forced = int(state['force_percent'])
            return max(int(base), min(int(base + span - 1), forced))
        except (TypeError, ValueError):
            pass

    total = int(state.get('total', 0) or 0)
    if total <= 0:
        return None
    completed = min(total, max(0, int(state.get('completed', 0) or 0)))
    running_count = len(_running_labels(state))
    try:
        max_parallel = max(1, int(state.get('max_parallel') or 1))
    except (TypeError, ValueError):
        max_parallel = 1

    now_ts = float(now if now is not None else time.time())
    try:
        started = float(state.get('search_started_at') or 0.0)
    except (TypeError, ValueError):
        started = 0.0
    try:
        last_event = float(state.get('last_progress_at') or started or now_ts)
    except (TypeError, ValueError):
        last_event = now_ts

    # Estimate average wall time per completed combo (parallel-aware, approximate).
    if completed > 0 and started > 0:
        elapsed = max(0.001, now_ts - started)
        # Effective serial time (about elapsed * parallel factor) paces the soft ramp.
        avg_per_combo = max(1.0, (elapsed * max_parallel) / completed)
    else:
        avg_per_combo = _DEFAULT_EST_SECONDS_PER_COMBO

    soft = 0.0
    if running_count > 0 and completed < total:
        since = max(0.0, now_ts - last_event)
        batch = min(running_count, max_parallel, total - completed)
        # Asymptotic ramp toward soft cap of the in-flight batch share.
        ramp = 1.0 - math.exp(-since / avg_per_combo)
        soft = (batch / float(total)) * _RUNNING_SOFT_CAP * ramp

    fraction = min(0.999, (completed / float(total)) + soft)
    return int(base + span * fraction)


def run_combination_with_progress(
    search_obj: Any,
    mode: str,
    combo_args: Tuple[Any, ...],
    run_fn: Callable[..., Any],
) -> Any:
    """Call ``run_single_combination`` and update shared progress state."""
    output_folder = getattr(search_obj, 'output_folder', '') or ''
    # Skip queued combinations immediately when Stop Procedure is pressed.
    if is_search_cancelled(output_folder):
        return None
    cleaning_method = getattr(search_obj, 'cleaning_method', None) or ''
    label = combination_label_from_combo(
        mode,
        combo_args,
        cleaning_method=str(cleaning_method),
    )
    report_combination_started(output_folder, label)
    result = None
    success = False
    try:
        if is_search_cancelled(output_folder):
            return None
        result = run_fn(*combo_args)
        from shared.search.search_failures import is_combo_failure_payload
        success = result is not None and not is_combo_failure_payload(result)
        return result
    except SearchCancelledError:
        raise
    except Exception as exc:
        # Do not abort the whole Parallel batch; record this combination and continue.
        # (Cox/AFT ConvergenceError and "All the N fits failed" are common here.)
        import traceback
        print(f'[SEARCH] Combination failed ({label}): {exc}')
        traceback.print_exc()
        from shared.search.search_failures import build_caught_exception_failure_payload
        return build_caught_exception_failure_payload(
            exc,
            stage='combination execution',
        )
    finally:
        # Avoid rewriting stale "running" state after Stop has taken over the UI.
        if not is_search_cancelled(output_folder):
            report_combination_finished(output_folder, label, success=success)
        _release_nested_inner_pool()


def _release_nested_inner_pool() -> None:
    """Shut down this outer loky worker's idle inner pool.

    loky recycles outer workers whose memory grew >300 MB since their first
    task; an exiting worker then blocks on its idle inner workers until their
    300 s idle timeout, stalling the whole outer Parallel.
    """
    try:
        from joblib.externals.loky import process_executor, reusable_executor
    except Exception:
        return
    if process_executor._CURRENT_DEPTH < 1 or reusable_executor._executor is None:
        return
    try:
        reusable_executor._executor.shutdown(wait=True)
    except Exception:
        pass
