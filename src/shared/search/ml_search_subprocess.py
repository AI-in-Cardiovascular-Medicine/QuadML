# -*- coding: utf-8 -*-
"""
Child-process entry for combinatorial ML search so Stop can kill the run.

Kept out of main_window so Windows spawn does not import Qt.
run_ml_search_in_subprocess() caps BLAS threads, runs the mode's main_search,
shuts down the outer pool and writes a result JSON (status, reason_code,
run_id). Success requires exit code 0 and an ok result JSON with the matching
run_id; a stale ok result or a non-zero exit is treated as a crash.
search_status_exit_code returns 0 for ok or cancelled, else 1.
"""
from __future__ import annotations

import json
import os
import traceback
from typing import Any, Dict, Optional

# User-facing guidance when the search process dies under resource pressure.
RESOURCE_CRASH_USER_MESSAGE = (
    'The procedure stopped, because of CPU/RAM problem. '
    'Try again with lower number of simultaneous combinations.'
)

_RESOURCE_HINT_TOKENS = (
    'memoryerror',
    'memory error',
    'out of memory',
    'oom',
    'cannot allocate',
    'std::bad_alloc',
    'killed',
    'sigkill',
    'access violation',
    'paging file',
    'page file',
    'virtual memory',
)


def classify_search_exception(exc: BaseException) -> Dict[str, Any]:
    """Map a search exception to status / reason_code / message payload."""
    from shared.search.search_progress import SearchCancelledError

    message = str(exc) if exc is not None else ''
    message_l = message.lower()
    if isinstance(exc, SearchCancelledError) or 'stopped by user' in message_l:
        return {
            'status': 'cancelled',
            'reason_code': 'user_cancelled',
            'message': 'Procedure stopped by user.',
        }

    tb = traceback.format_exc()
    blob = f'{message}\n{tb}'.lower()
    if any(token in blob for token in _RESOURCE_HINT_TOKENS) or isinstance(exc, MemoryError):
        return {
            'status': 'crashed',
            'reason_code': 'oom_cpu_ram',
            'message': RESOURCE_CRASH_USER_MESSAGE,
            'detail': message,
            'traceback': tb,
        }
    return {
        'status': 'error',
        'reason_code': 'unknown',
        'message': message or 'ML search failed.',
        'traceback': tb,
    }


def classify_missing_or_bad_exit(
    *,
    exitcode: Optional[int],
    result: Optional[Dict[str, Any]] = None,
    expected_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Classify outcomes when the child process ends.

    Success requires ``result.status == 'ok'`` and exit code 0 (``None`` is
    never success). When ``expected_run_id`` is given, it must match
    ``result.run_id``, which rejects stale JSON.
    """
    result = result if isinstance(result, dict) else {}
    status = str(result.get('status', '') or '').lower()
    run_id = str(result.get('run_id') or '').strip()
    expected = str(expected_run_id or '').strip()

    if expected and status == 'ok' and run_id != expected:
        return {
            'status': 'crashed',
            'reason_code': 'stale_result',
            'message': RESOURCE_CRASH_USER_MESSAGE,
            'detail': (
                'Search result file did not match this run '
                '(stale or missing run_id). Treating as crash.'
            ),
        }

    # Stale/false "ok" with a dead process: never trust ok without clean exit 0.
    if status == 'ok' and exitcode != 0:
        return {
            'status': 'crashed',
            'reason_code': 'process_killed' if exitcode not in (0, None) else 'oom_cpu_ram',
            'detail': (
                f'Search claimed ok but process exit code was {exitcode!r}.'
            ),
            'message': RESOURCE_CRASH_USER_MESSAGE,
        }

    if status == 'ok' and exitcode == 0:
        return {
            'status': 'ok',
            'reason_code': '',
            'message': '',
        }
    if status == 'cancelled':
        return {
            'status': 'cancelled',
            'reason_code': str(result.get('reason_code') or 'user_cancelled'),
            'message': str(result.get('message') or 'Procedure stopped by user.'),
        }
    if status in ('crashed', 'error'):
        reason = str(result.get('reason_code') or 'unknown')
        message = str(result.get('message') or '').strip()
        if reason == 'oom_cpu_ram' or _looks_like_resource_failure(message):
            return {
                'status': 'crashed',
                'reason_code': 'oom_cpu_ram',
                'message': RESOURCE_CRASH_USER_MESSAGE,
                'detail': message,
            }
        return {
            'status': status,
            'reason_code': reason,
            'message': message or RESOURCE_CRASH_USER_MESSAGE,
            'detail': str(result.get('detail') or ''),
        }

    # No usable JSON: treat abrupt death / non-zero exit as resource crash.
    if exitcode not in (0, None) or not result:
        return {
            'status': 'crashed',
            'reason_code': 'process_killed' if exitcode not in (0, None) else 'oom_cpu_ram',
            'message': RESOURCE_CRASH_USER_MESSAGE,
            'detail': (
                f'Search process exited with code {exitcode} and wrote no valid result.'
                if exitcode not in (0, None)
                else 'Search process ended without writing a result file.'
            ),
        }
    return {
        'status': 'error',
        'reason_code': 'unknown',
        'message': str(result.get('message') or 'ML search failed with no result.'),
    }


def is_clean_search_success(
    *,
    exitcode: Optional[int],
    result: Optional[Dict[str, Any]] = None,
    expected_run_id: Optional[str] = None,
) -> bool:
    """True only when the search child exited 0 and wrote a matching ok result."""
    classified = classify_missing_or_bad_exit(
        exitcode=exitcode,
        result=result,
        expected_run_id=expected_run_id,
    )
    return str(classified.get('status') or '').lower() == 'ok'


def _looks_like_resource_failure(text: str) -> bool:
    blob = str(text or '').lower()
    return any(token in blob for token in _RESOURCE_HINT_TOKENS)


def format_user_crash_message(
    message: str = '',
    *,
    reason_code: str = '',
    detail: str = '',
) -> str:
    """Build the red-dialog body for procedure crashes."""
    reason = str(reason_code or '').lower()
    primary = RESOURCE_CRASH_USER_MESSAGE
    if reason in ('oom_cpu_ram', 'process_killed') or _looks_like_resource_failure(message):
        primary = RESOURCE_CRASH_USER_MESSAGE
    elif message and not _looks_like_resource_failure(message):
        # Non-resource errors still get a clear failure title line; keep detail.
        primary = str(message).strip() or primary

    extra = str(detail or '').strip()
    if extra and extra.lower() not in primary.lower():
        return f'{primary}\n\nDetails: {extra}'
    msg = str(message or '').strip()
    if msg and msg.lower() not in primary.lower() and not _looks_like_resource_failure(msg):
        return f'{primary}\n\nDetails: {msg}'
    return primary


def run_ml_search_in_subprocess(mode: str, search_kwargs: Dict[str, Any], result_path: str) -> Dict[str, Any]:
    """Entry point for search child (mp.Process or QUADML_ROLE=search).

    Returns the status payload that was written to ``result_path``.
    """
    kwargs = dict(search_kwargs or {})
    run_id = str(
        kwargs.pop('_quadml_search_run_id', '')
        or os.environ.get('QUADML_SEARCH_RUN_ID')
        or ''
    ).strip()
    config_id = str(
        kwargs.pop('_quadml_config_id', '')
        or os.environ.get('QUADML_CONFIG_ID')
        or ''
    ).strip()
    if not config_id:
        try:
            from shared.app.quadml_logging import make_config_id
            config_id = make_config_id(
                str(kwargs.get('output_folder') or ''),
                mode=str(mode),
            )
        except Exception:
            config_id = ''

    try:
        from shared.app.quadml_logging import configure_quadml_logging, set_logging_context
        configure_quadml_logging(role='search')
        set_logging_context(run_id=run_id or '-', config_id=config_id or '-')
    except Exception:
        pass

    status: Dict[str, Any] = {
        'status': 'ok',
        'reason_code': '',
        'message': '',
        'run_id': run_id,
    }
    try:
        # Frozen builds: point loky/spawn at QuadML_Worker.exe (no-op in source runs).
        from shared.search.parallel_config import (
            configure_frozen_worker_executable,
            configure_search_blas_limits,
        )
        configure_frozen_worker_executable()
        # Cap BLAS before importing SEARCH / numpy-heavy modules.
        configure_search_blas_limits(
            kwargs.get('cpu_budget'),
            kwargs.get('n_jobs_outer'),
            kwargs.get('n_jobs_inner'),
            blas_threads=kwargs.get('blas_threads'),
            force=True,
        )

        if mode == 'regression':
            from regression.search_regression import main_search as main_search_regression
            main_search_regression(**kwargs)
        elif mode == 'survival':
            from shared.app.survival_loader import load_survival_main_search
            load_survival_main_search()(**kwargs)
        elif mode == 'clustering':
            from shared.app.clustering_loader import load_clustering_main_search
            load_clustering_main_search()(**kwargs)
        else:
            from classification.search_classification import run_classification_search
            run_classification_search(**kwargs)
    except Exception as exc:
        status = classify_search_exception(exc)
        if run_id:
            status['run_id'] = run_id
    finally:
        # Always tear down the persistent outer pool so the child can exit.
        try:
            from shared.search.parallel_config import shutdown_parallel_workers
            shutdown_parallel_workers(kill=(str(status.get('status') or '') != 'ok'))
        except Exception:
            pass
        try:
            from shared.app.quadml_logging import copy_run_log_to_output
            copy_run_log_to_output(str(kwargs.get('output_folder') or ''))
        except Exception:
            pass
        _write_result(result_path, status)
    return status


def search_status_exit_code(status: Optional[Dict[str, Any]]) -> int:
    """Map search JSON status to a process exit code: 0 for ok or cancelled, else 1."""
    st = str((status or {}).get('status') or '').lower()
    if st == 'ok':
        return 0
    if st == 'cancelled':
        return 0
    return 1


def _write_result(result_path: str, status: Dict[str, Any]) -> None:
    if not result_path:
        return
    try:
        folder = os.path.dirname(result_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp_path = f'{result_path}.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as fh:
            json.dump(status, fh, ensure_ascii=True)
        os.replace(tmp_path, result_path)
    except OSError:
        pass


def read_ml_search_result(result_path: Optional[str]) -> Dict[str, Any]:
    if not result_path or not os.path.isfile(result_path):
        return {}
    try:
        with open(result_path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, TypeError):
        return {}
