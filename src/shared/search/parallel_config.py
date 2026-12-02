# -*- coding: utf-8 -*-
"""
Turn the user's CPU and RAM percentages into worker counts for a search.

Outer workers run pipeline combinations in parallel; inner workers run one
combination's cross-validation. The CPU budget is cores x CPU percentage; the
RAM percentage limits outer workers (about 1.5 GB each, or estimated from the
data size). Inner workers are filled first, then outer, keeping outer x inner
(and x BLAS threads) within the CPU budget; with very little RAM both are 1.

Frozen builds run outer workers as separate QuadML worker processes in one pool
kept for the whole run. During the search the adaptive throttle lowers outer
workers only when RAM is red and inner workers only when CPU is red.
"""
from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Deque, Dict, Iterator, Optional, Tuple

_LOGGED_PARALLEL = False
_WORKER_EXECUTABLE_CONFIGURED = False
_SURVSHAP_LOKY_EXECUTABLE_CONFIGURED = False
_LOKY_FROZEN_CMDLINE_PATCHED = False
_OUTER_POOL_SIZE: Optional[int] = None
_BLAS_THREADS: Optional[int] = None
_BLAS_LIMITS_CONFIGURED = False
_logger = logging.getLogger(__name__)

# Packaged next to QuadML.exe (Windows) or QuadML (macOS .app Contents/MacOS).
FROZEN_WORKER_EXE_NAME = 'QuadML_Worker.exe'
FROZEN_WORKER_POSIX_NAME = 'QuadML_Worker'

# Keep idle outer workers alive between waves and during long fits. The joblib
# default (300 s) is too short for slow survival combinations.
OUTER_POOL_IDLE_TIMEOUT_S = 24 * 3600

# Env var mirrored into workers so frozen Worker.exe can read the planned cap.
QUADML_BLAS_THREADS_ENV = 'QUADML_BLAS_THREADS'

BLAS_THREAD_ENV_KEYS = (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'BLIS_NUM_THREADS',
    'TORCH_NUM_THREADS',
)

DEFAULT_CPU_PERCENT = 50
DEFAULT_RAM_PERCENT = 50

# Conservative default when dataset size is unknown (includes rough inner overhead).
DEFAULT_ESTIMATED_GB_PER_OUTER_WORKER = 1.5
# Below this RAM budget, force outer=1 and inner=1.
CRITICAL_RAM_BUDGET_GB = 0.5
# Floor for per-worker estimates derived from data shape.
MIN_ESTIMATED_GB_PER_OUTER_WORKER = 0.25

# CV split count assumed when it is unknown; inner workers are capped at
# MAX_PREFERRED_INNER_JOBS.
DEFAULT_CV_SPLITS_FOR_INNER = 5
MAX_PREFERRED_INNER_JOBS = 4
# When cpu_budget is at least this, prefer min_inner >= 2.
MIN_BUDGET_FOR_PARALLEL_INNER = 4

# Old names, still reported in the plan dict; the CPU allocation does not use a fixed split.
INNER_CPU_SHARE = 0.0
OUTER_CPU_SHARE = 1.0


def is_frozen_app() -> bool:
    return getattr(sys, "frozen", False)


def resolve_frozen_worker_executable() -> Optional[str]:
    """
    Absolute path to the frozen worker binary beside the GUI binary
    (``QuadML_Worker.exe`` on Windows, ``QuadML_Worker`` in
    ``QuadML.app/Contents/MacOS`` on macOS). Returns ``None`` for source runs or
    when the worker is absent (older installs).
    """
    if not is_frozen_app():
        return None
    exe = getattr(sys, 'executable', None) or ''
    if not exe:
        return None
    base = os.path.dirname(os.path.abspath(exe))
    names = (
        (FROZEN_WORKER_EXE_NAME, FROZEN_WORKER_POSIX_NAME)
        if sys.platform == 'win32'
        else (FROZEN_WORKER_POSIX_NAME, FROZEN_WORKER_EXE_NAME)
    )
    for name in names:
        candidate = os.path.join(base, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def patch_loky_frozen_win32_command_line(*, force: bool = False) -> bool:
    """
    Fix loky frozen Windows spawn by passing ``parent_pid`` so the child can
    ``DuplicateHandle`` the pipe (CreateProcess uses bInheritHandles=False).
    Stock joblib passes only the pipe handle, causing ``OSError: [WinError 6]
    The handle is invalid`` in ``QuadML_Worker.exe``. QuadML argv becomes::

        <worker_exe> --multiprocessing-fork <pipe_handle> <parent_pid>

    Returns True when the patch is active.
    """
    global _LOKY_FROZEN_CMDLINE_PATCHED
    if _LOKY_FROZEN_CMDLINE_PATCHED and not force:
        return True
    if sys.platform != 'win32':
        return False
    try:
        from joblib.externals.loky.backend import popen_loky_win32
        from joblib.externals.loky.backend import spawn as loky_spawn
    except Exception as exc:
        _logger.warning('Could not import loky win32 popen for frozen patch: %s', exc)
        return False

    def _quadml_frozen_get_command_line(pipe_handle, parent_pid, **kwds):
        # Prefer the configured worker exe (QuadML_Worker.exe), not the GUI.
        exe = loky_spawn.get_executable() or sys.executable
        if getattr(sys, 'frozen', False):
            if parent_pid is None:
                raise RuntimeError(
                    'loky frozen spawn requires parent_pid so the worker can '
                    'duplicate the pipe handle (WinError 6 otherwise).'
                )
            return [
                exe,
                '--multiprocessing-fork',
                str(pipe_handle),
                str(int(parent_pid)),
            ]
        # Keep stock non-frozen behaviour.
        from multiprocessing import util as mp_util

        prog = (
            'from joblib.externals.loky.backend.popen_loky_win32 import main; '
            f'main(pipe_handle={pipe_handle}, parent_pid={parent_pid})'
        )
        opts = mp_util._args_from_interpreter_flags()
        return [exe, *opts, '-c', prog, '--multiprocessing-fork']

    popen_loky_win32.get_command_line = _quadml_frozen_get_command_line
    _LOKY_FROZEN_CMDLINE_PATCHED = True
    print('[PARALLEL] Frozen build: patched loky win32 spawn to pass parent_pid')
    return True


def configure_frozen_worker_executable(*, force: bool = False) -> Optional[str]:
    """
    Point multiprocessing/loky spawn at ``QuadML_Worker.exe``.

    Call once in the search child process before ``joblib.Parallel``.
    Returns the worker path when configured, else ``None``.
    """
    global _WORKER_EXECUTABLE_CONFIGURED
    if not is_frozen_app():
        return None
    worker = resolve_frozen_worker_executable()
    if not worker:
        if not _WORKER_EXECUTABLE_CONFIGURED:
            print(
                '[PARALLEL] Frozen build: QuadML_Worker.exe not found beside '
                'QuadML.exe - outer parallel falls back to threading '
                '(~1-2 cores for CPU-bound work). Rebuild/install with the '
                'worker binary for multi-core search.'
            )
        _WORKER_EXECUTABLE_CONFIGURED = True
        return None
    if _WORKER_EXECUTABLE_CONFIGURED and not force:
        # Still ensure the WinError-6 spawn patch is active.
        patch_loky_frozen_win32_command_line()
        return worker
    try:
        import multiprocessing as mp
        # Stdlib spawn + loky both keep a cached executable path. Loky's copy is
        # independent of multiprocessing.set_executable.
        mp.set_executable(worker)
        try:
            from joblib.externals.loky.backend import spawn as loky_spawn
            loky_spawn._python_exe = worker
        except Exception as loky_exc:
            _logger.warning('Could not set loky worker executable: %s', loky_exc)
        if not patch_loky_frozen_win32_command_line(force=force):
            _logger.warning(
                'loky frozen parent_pid patch failed; worker spawn may raise WinError 6'
            )
        print(f'[PARALLEL] Frozen build: multiprocessing workers -> {worker}')
        _WORKER_EXECUTABLE_CONFIGURED = True
        return worker
    except Exception as exc:
        _logger.warning('Failed to set frozen worker executable: %s', exc)
        print(f'[PARALLEL] Failed to set worker executable ({exc}); using threading.')
        _WORKER_EXECUTABLE_CONFIGURED = True
        return None


def configure_frozen_survshap_loky_executable(*, force: bool = False) -> Optional[str]:
    """
    Point SurvSHAP ``joblib``/``loky`` spawn at ``QuadML.exe`` (this process),
    because ``QuadML_Worker.exe`` hard-crashes in SurvSHAP on frozen Windows
    (TerminatedWorkerError, no traceback). The GUI entry (``quadml_entry``)
    handles ``--multiprocessing-fork`` / loky ``resource_tracker`` before Qt.
    ML-search worker configuration is unchanged.
    """
    global _SURVSHAP_LOKY_EXECUTABLE_CONFIGURED
    if not is_frozen_app():
        return None
    exe = os.path.abspath(getattr(sys, 'executable', '') or '')
    if not exe or not os.path.isfile(exe):
        return None
    if _SURVSHAP_LOKY_EXECUTABLE_CONFIGURED and not force:
        patch_loky_frozen_win32_command_line()
        return exe
    try:
        import multiprocessing as mp

        mp.set_executable(exe)
        try:
            from joblib.externals.loky.backend import spawn as loky_spawn
            loky_spawn._python_exe = exe
        except Exception as loky_exc:
            _logger.warning('Could not set SurvSHAP loky executable: %s', loky_exc)
        if not patch_loky_frozen_win32_command_line(force=force):
            _logger.warning(
                'loky frozen parent_pid patch failed; SurvSHAP worker spawn may raise WinError 6'
            )
        print(f'[PARALLEL] Frozen SurvSHAP: loky workers -> {exe}')
        _SURVSHAP_LOKY_EXECUTABLE_CONFIGURED = True
        return exe
    except Exception as exc:
        _logger.warning('Failed to set SurvSHAP loky executable: %s', exc)
        print(f'[PARALLEL] Failed to set SurvSHAP loky executable ({exc}).')
        _SURVSHAP_LOKY_EXECUTABLE_CONFIGURED = True
        return None


def frozen_outer_backend() -> str:
    """Outer joblib backend for frozen apps: ``loky`` if worker exe exists else ``threading``."""
    if not is_frozen_app():
        return 'loky'
    if resolve_frozen_worker_executable():
        return 'loky'
    return 'threading'


def _coerce_positive_jobs(value: Any, *, fallback: int) -> int:
    """Return a positive int n_jobs, or fallback when value is None/invalid."""
    if value is None:
        return max(1, int(fallback))
    try:
        jobs = int(round(float(value)))
    except (TypeError, ValueError):
        return max(1, int(fallback))
    return max(1, jobs)


def shutdown_parallel_workers(*, kill: bool = False) -> None:
    """
    Release the outer worker pools after the search.

    Call after ``Parallel(...)`` / explicit-role map returns so the search
    subprocess can exit promptly instead of hanging while idle workers linger.
    """
    global _OUTER_POOL_SIZE, _BLAS_THREADS, _BLAS_LIMITS_CONFIGURED
    _OUTER_POOL_SIZE = None
    _BLAS_THREADS = None
    _BLAS_LIMITS_CONFIGURED = False
    try:
        from shared.search.outer_pool import shutdown_explicit_role_pool
        shutdown_explicit_role_pool(kill=kill)
    except Exception:
        pass
    try:
        from joblib.externals.loky import get_reusable_executor
    except Exception:
        return
    try:
        get_reusable_executor().shutdown(wait=not kill, kill_workers=bool(kill))
    except Exception:
        try:
            get_reusable_executor().shutdown(wait=False, kill_workers=True)
        except Exception:
            pass


def compute_blas_threads_per_worker(
    cpu_budget: Any,
    n_jobs_outer: Any = 1,
    n_jobs_inner: Any = 1,
) -> int:
    """
    BLAS/OpenMP threads allowed inside each outer x inner worker slot.

    Keeps ``outer * inner * blas <= cpu_budget`` (blas >= 1).
    When the product already fills the budget, returns 1.
    """
    budget = _coerce_positive_jobs(cpu_budget, fallback=1)
    outer = _coerce_positive_jobs(n_jobs_outer, fallback=1)
    inner = _coerce_positive_jobs(n_jobs_inner, fallback=1)
    slots = max(1, int(outer) * int(inner))
    return max(1, int(budget) // slots)


def apply_blas_thread_limits(n_threads: Any = 1, *, force: bool = False) -> int:
    """
    Set process env vars that cap OpenMP / MKL / OpenBLAS / Torch thread pools.

    Prefer calling before numpy/sklearn import. ``force=True`` overwrites
    existing values (used when applying a fresh search plan).
    """
    threads = _coerce_positive_jobs(n_threads, fallback=1)
    value = str(threads)
    for key in BLAS_THREAD_ENV_KEYS:
        if force or key not in os.environ:
            os.environ[key] = value
    os.environ[QUADML_BLAS_THREADS_ENV] = value
    # Soft-limit already-imported threadpools when threadpoolctl is available.
    try:
        import threadpoolctl

        threadpoolctl.threadpool_limits(limits=threads)
    except Exception:
        pass
    return threads


def configure_search_blas_limits(
    cpu_budget: Any = None,
    n_jobs_outer: Any = None,
    n_jobs_inner: Any = None,
    *,
    force: bool = False,
    blas_threads: Any = None,
) -> Dict[str, int]:
    """
    Apply the BLAS thread caps to this search process and its future workers.

    Returns ``{cpu_budget, n_jobs_outer, n_jobs_inner, blas_threads}``.
    """
    global _BLAS_THREADS, _BLAS_LIMITS_CONFIGURED
    outer = _coerce_positive_jobs(n_jobs_outer, fallback=1)
    inner = _coerce_positive_jobs(n_jobs_inner, fallback=1)
    if cpu_budget is None:
        budget = max(1, outer * inner)
    else:
        budget = _coerce_positive_jobs(cpu_budget, fallback=max(1, outer * inner))
    if blas_threads is None:
        threads = compute_blas_threads_per_worker(budget, outer, inner)
    else:
        threads = _coerce_positive_jobs(blas_threads, fallback=1)

    if _BLAS_LIMITS_CONFIGURED and not force and _BLAS_THREADS == threads:
        return {
            'cpu_budget': int(budget),
            'n_jobs_outer': int(outer),
            'n_jobs_inner': int(inner),
            'blas_threads': int(threads),
        }

    apply_blas_thread_limits(threads, force=True)
    _BLAS_THREADS = int(threads)
    _BLAS_LIMITS_CONFIGURED = True
    product = int(outer) * int(inner) * int(threads)
    print(
        f'[PARALLEL] BLAS/thread cap: {threads} per worker '
        f'(outer {outer} x inner {inner} x BLAS {threads} = {product} '
        f'vs cpu_budget {budget})'
    )
    return {
        'cpu_budget': int(budget),
        'n_jobs_outer': int(outer),
        'n_jobs_inner': int(inner),
        'blas_threads': int(threads),
    }


def joblib_parallel_kwargs(n_jobs_outer: Any = None) -> Dict[str, Any]:
    """
    Keyword arguments for joblib.Parallel in SEARCH modules (outer combinations).

    When n_jobs_outer is omitted, all cores are used (-1).
    Frozen builds use ``loky`` when ``QuadML_Worker.exe`` is present;
    otherwise fall back to ``threading``.
    """
    if n_jobs_outer is None:
        n_jobs: Any = -1
    else:
        n_jobs = _coerce_positive_jobs(n_jobs_outer, fallback=1)

    if is_frozen_app():
        configure_frozen_worker_executable()
        return {"n_jobs": n_jobs, "backend": frozen_outer_backend()}
    return {"n_jobs": n_jobs, "backend": "loky"}


def persistent_outer_parallel_kwargs(pool_size: Any = None) -> Dict[str, Any]:
    """
    ``Parallel`` kwargs that keep a fixed outer pool size for the search run.

    Always request the warmed ``pool_size`` rather than the current wave width,
    so loky does not resize the pool and kill workers between waves. A long
    ``idle_worker_timeout`` keeps workers alive between slow combinations, and
    ``inner_max_num_threads`` passes the BLAS cap on to the workers.
    """
    global _OUTER_POOL_SIZE
    if pool_size is None:
        pool_size = _OUTER_POOL_SIZE
    n_jobs = _coerce_positive_jobs(pool_size, fallback=1)
    kw = joblib_parallel_kwargs(n_jobs)
    if kw.get('backend') == 'loky' and n_jobs > 1:
        kw['idle_worker_timeout'] = float(OUTER_POOL_IDLE_TIMEOUT_S)
        blas = _BLAS_THREADS
        if blas is None:
            try:
                blas = int(os.environ.get(QUADML_BLAS_THREADS_ENV) or '1')
            except (TypeError, ValueError):
                blas = 1
        kw['inner_max_num_threads'] = max(1, int(blas))
    return kw


def _outer_pool_warmup_noop(index: int) -> int:
    """Picklable no-op used to force-spawn outer workers once per run."""
    return int(index)


def ensure_persistent_outer_pool(max_workers: Any) -> int:
    """
    Record the outer pool size and start the worker pool once for a search run.

    Spawns ``max_workers`` process workers once (loky) so later waves reuse them.
    Threading / sequential backends skip process warmup.
    """
    global _OUTER_POOL_SIZE
    max_workers_i = _coerce_positive_jobs(max_workers, fallback=1)
    if is_frozen_app():
        configure_frozen_worker_executable()
    _OUTER_POOL_SIZE = max_workers_i
    kw = persistent_outer_parallel_kwargs(max_workers_i)
    backend = str(kw.get('backend') or '')
    if backend == 'loky' and max_workers_i > 1:
        try:
            from joblib import Parallel, delayed

            Parallel(**kw)(
                delayed(_outer_pool_warmup_noop)(i) for i in range(max_workers_i)
            )
            print(
                f'[PARALLEL] Persistent outer pool warmed: {max_workers_i} workers '
                f'(idle timeout {OUTER_POOL_IDLE_TIMEOUT_S}s)'
            )
        except Exception as exc:
            _logger.warning('Outer pool warmup deferred: %s', exc)
            print(
                f'[PARALLEL] Persistent outer pool size={max_workers_i} '
                f'(warmup deferred: {exc})'
            )
    else:
        print(
            f'[PARALLEL] Outer parallel backend={backend or "sequential"} '
            f'n_jobs={max_workers_i}'
        )
    return max_workers_i


def sklearn_search_n_jobs(n_jobs_inner: Any = None) -> int:
    """
    n_jobs for GridSearchCV / RandomizedSearchCV inside each combination.

    When n_jobs_inner is omitted, frozen builds without the worker exe use 1;
    frozen builds with the worker exe and source runs use -1 (all cores).

    When provided, the budgeted positive int is used.
    """
    if n_jobs_inner is None:
        if is_frozen_app() and frozen_outer_backend() == 'threading':
            return 1
        return -1
    return _coerce_positive_jobs(n_jobs_inner, fallback=1)


@contextmanager
def sklearn_search_backend(n_jobs_inner: Any = None) -> Iterator[int]:
    """
    Yield effective sklearn n_jobs for inner Grid/Random search. Frozen builds
    with the worker exe use loky; without it, threading is forced when n_jobs > 1.

    Usage
    -----
    with sklearn_search_backend(self.n_jobs_inner) as n_jobs:
        GridSearchCV(..., n_jobs=n_jobs).fit(X, y)
    """
    n_jobs = sklearn_search_n_jobs(n_jobs_inner)
    # Inside our own worker processes, do not let loky spawn nested workers.
    try:
        from shared.search.outer_pool import use_explicit_role_outer_pool
        o_pool = use_explicit_role_outer_pool()
    except Exception:
        o_pool = False
    if o_pool and n_jobs != 1:
        from joblib import parallel_backend

        with parallel_backend('threading', n_jobs=n_jobs):
            yield n_jobs
        return
    if is_frozen_app() and n_jobs != 1 and frozen_outer_backend() == 'threading':
        from joblib import parallel_backend

        with parallel_backend("threading", n_jobs=n_jobs):
            yield n_jobs
        return
    if is_frozen_app() and frozen_outer_backend() == 'loky':
        configure_frozen_worker_executable()
    # Source runs (the common case): without forcing a backend here, a nested
    # inner search run from inside an outer Parallel(loky) worker silently
    # inherits an ambient backend that gives no real parallelism (verified:
    # n_jobs=4 yielded but only 1 distinct worker process actually used).
    # Forcing loky explicitly fixes this in both the nested and non-nested case.
    if n_jobs != 1:
        from joblib import parallel_backend

        with parallel_backend('loky', n_jobs=n_jobs):
            yield n_jobs
        return
    yield n_jobs


# A bootstrap resample is much cheaper than fitting a GridSearchCV candidate, so
# more workers stop helping well before all cores are used, and starting a
# full-size pool for every combination costs more than it saves.
BOOTSTRAP_MAX_JOBS = 8


def bootstrap_n_jobs(
    n_jobs_inner: Any = None,
    n_jobs_outer: Any = None,
    *,
    max_jobs: int = BOOTSTRAP_MAX_JOBS,
) -> int:
    """Resolve and cap the worker count for bootstrap CI resampling.

    Runs sequentially when ``n_jobs_inner`` is ``None`` (no budget, e.g. tests)
    or ``-1`` (coerced to 1), unlike ``sklearn_search_n_jobs`` where no budget
    means ``-1`` because fitting is heavy. A budget above 1 (as set by the
    adaptive throttle) runs in parallel, capped at ``max_jobs``. With several
    combinations at once (``n_jobs_outer``), bootstrap uses only its own
    combination's inner budget, idle once its search ends, so outer x inner is
    not exceeded.
    """
    if n_jobs_inner is None:
        return 1
    n_jobs = sklearn_search_n_jobs(n_jobs_inner)
    if n_jobs is None or n_jobs == 1:
        return 1
    if n_jobs < 0:
        if n_jobs_outer not in (None, 1):
            return 1
        return max(1, min(os.cpu_count() or 1, max_jobs))
    return max(1, min(n_jobs, max_jobs))


def log_parallel_mode_once(
    n_jobs_outer: Any = None,
    n_jobs_inner: Any = None,
    *,
    total_combinations: Any = None,
    cpu_percent: Any = None,
    ram_percent: Any = None,
) -> None:
    """Print parallel mode once (call from SEARCH entry if desired)."""
    global _LOGGED_PARALLEL
    if _LOGGED_PARALLEL:
        return
    _LOGGED_PARALLEL = True
    outer_kw = joblib_parallel_kwargs(n_jobs_outer)
    _ = sklearn_search_n_jobs(n_jobs_inner)
    frozen = is_frozen_app()
    parts = [
        f"{'Frozen' if frozen else 'Source'} build",
    ]
    try:
        if total_combinations is not None:
            parts.append(f"{int(total_combinations)} combinations total")
    except (TypeError, ValueError):
        pass
    parts.append(f"up to {outer_kw['n_jobs']} at once")
    parts.append(f"backend={outer_kw['backend']}")
    try:
        if cpu_percent is not None:
            parts.append(f"CPU {int(cpu_percent)}%")
    except (TypeError, ValueError):
        pass
    try:
        if ram_percent is not None:
            parts.append(f"RAM {int(ram_percent)}%")
    except (TypeError, ValueError):
        pass
    print(f"[PARALLEL] {'; '.join(parts)}")


def _clamp_percent(value: Any, default: int = DEFAULT_CPU_PERCENT) -> int:
    try:
        percent = int(round(float(value)))
    except (TypeError, ValueError):
        percent = int(default)
    return max(1, min(100, percent))


def estimate_gb_per_outer_worker(
    n_rows: Any = None,
    n_cols: Any = None,
    n_jobs_inner: Any = 1,
    *,
    default_gb: float = DEFAULT_ESTIMATED_GB_PER_OUTER_WORKER,
    ram_total_gb: Any = None,
) -> float:
    """
    Rough RAM estimate (GB) for one outer combination worker.

    Uses the data shape when available: a float64 matrix times an overhead factor, plus a small
    share for each inner CV/search job. Falls back to ``default_gb``.
    ``ram_total_gb`` is forwarded to the Mac scale helper (unused there;
    kept for call-site compatibility). Windows/Linux ignore the scale.
    """
    try:
        rows = int(n_rows) if n_rows is not None else 0
        cols = int(n_cols) if n_cols is not None else 0
    except (TypeError, ValueError):
        rows, cols = 0, 0

    try:
        inner = max(1, int(round(float(n_jobs_inner or 1))))
    except (TypeError, ValueError):
        inner = 1

    try:
        plan_ram = float(ram_total_gb) if ram_total_gb is not None else None
    except (TypeError, ValueError):
        plan_ram = None

    if rows <= 0 or cols <= 0:
        estimated = float(max(MIN_ESTIMATED_GB_PER_OUTER_WORKER, default_gb))
        try:
            from shared.app.mac_modifications import mac_scale_estimated_gb_per_outer
            return float(mac_scale_estimated_gb_per_outer(
                estimated, ram_total_gb=plan_ram,
            ))
        except Exception:
            return estimated

    # About 8 bytes per value; the factor 6 covers copies, CV folds and model state.
    base_gb = (rows * cols * 8 * 6) / float(1024 ** 3)
    # Each inner job adds a modest fraction of the base footprint.
    total_gb = base_gb * (1.0 + 0.15 * (inner - 1))
    estimated = float(max(MIN_ESTIMATED_GB_PER_OUTER_WORKER, total_gb, default_gb * 0.5))
    # Mac-only planning scale (pass-through on Windows/Linux).
    try:
        from shared.app.mac_modifications import mac_scale_estimated_gb_per_outer
        return float(mac_scale_estimated_gb_per_outer(
            estimated, ram_total_gb=plan_ram,
        ))
    except Exception:
        return estimated


def detect_system_resources() -> Dict[str, Any]:
    """
    Detect logical CPU count and system RAM.

    Returns
    -------
    dict with cpu_count, ram_total_bytes, ram_total_gb, ram_available_bytes and
    ram_available_gb (both may be None) and psutil_available.
    """
    cpu_count = os.cpu_count() or 1
    ram_total_bytes = 0
    ram_available_bytes: Optional[int] = None
    psutil_available = False

    try:
        import psutil

        psutil_available = True
        cpu_count = int(psutil.cpu_count(logical=True) or cpu_count or 1)
        mem = psutil.virtual_memory()
        ram_total_bytes = int(mem.total)
        ram_available_bytes = int(mem.available)
    except Exception:
        # Fallbacks when psutil is missing or probing fails.
        if sys.platform == "win32":
            try:
                import ctypes

                class _MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = _MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    ram_total_bytes = int(stat.ullTotalPhys)
                    ram_available_bytes = int(stat.ullAvailPhys)
            except Exception:
                ram_total_bytes = 0
        if ram_total_bytes <= 0:
            # Last-resort placeholder so callers still get a usable structure.
            ram_total_bytes = 8 * (1024 ** 3)

    cpu_count = max(1, int(cpu_count))
    ram_total_gb = ram_total_bytes / float(1024 ** 3)
    ram_available_gb = (
        None
        if ram_available_bytes is None
        else ram_available_bytes / float(1024 ** 3)
    )

    return {
        "cpu_count": cpu_count,
        "ram_total_bytes": int(ram_total_bytes),
        "ram_total_gb": float(ram_total_gb),
        "ram_available_bytes": ram_available_bytes,
        "ram_available_gb": ram_available_gb,
        "psutil_available": psutil_available,
    }


def resolve_min_inner_jobs(
    cpu_budget: Any,
    cv_splits: Any = None,
) -> int:
    """
    Minimum number of inner CV workers: one per CV split, up to 4.

    At least 2 when ``cpu_budget`` is 4 or more, and never more than
    ``cpu_budget``.
    """
    budget = _coerce_positive_jobs(cpu_budget, fallback=1)
    try:
        cv = int(round(float(cv_splits))) if cv_splits is not None else DEFAULT_CV_SPLITS_FOR_INNER
    except (TypeError, ValueError):
        cv = DEFAULT_CV_SPLITS_FOR_INNER
    cv = max(2, cv)
    min_inner = min(cv, MAX_PREFERRED_INNER_JOBS)
    if budget >= MIN_BUDGET_FOR_PARALLEL_INNER:
        min_inner = max(2, min_inner)
    return max(1, min(int(min_inner), int(budget)))


def compute_parallel_jobs(
    cpu_percent: Any = DEFAULT_CPU_PERCENT,
    ram_percent: Any = DEFAULT_RAM_PERCENT,
    *,
    cpu_count: Optional[int] = None,
    ram_total_gb: Optional[float] = None,
    resources: Optional[Dict[str, Any]] = None,
    estimated_gb_per_outer: Optional[float] = None,
    n_rows: Optional[int] = None,
    n_cols: Optional[int] = None,
    n_combinations: Optional[int] = None,
    cv_splits: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Map the user's CPU/RAM percentages to outer and inner n_jobs.

    CPU budget is ``round(cores * cpu_percent / 100)``, RAM budget
    ``ram_total_gb * ram_percent / 100``. Outer is limited by CPU (keeping
    ``min_inner`` cores per combination), RAM and the number of combinations;
    inner uses the remaining cores, with ``outer * inner <= cpu_budget``. Below
    ``CRITICAL_RAM_BUDGET_GB`` both are 1.
    """
    cpu_pct = _clamp_percent(cpu_percent, DEFAULT_CPU_PERCENT)
    ram_pct = _clamp_percent(ram_percent, DEFAULT_RAM_PERCENT)

    if resources is None and (cpu_count is None or ram_total_gb is None):
        resources = detect_system_resources()
    resources = resources or {}

    cores = int(cpu_count if cpu_count is not None else resources.get("cpu_count") or 1)
    cores = max(1, cores)

    if ram_total_gb is not None:
        total_gb = float(ram_total_gb)
    else:
        total_gb = float(resources.get("ram_total_gb") or 0.0)
    if total_gb <= 0:
        total_gb = 8.0

    cpu_budget = max(1, int(round(cores * cpu_pct / 100.0)))
    ram_budget_gb = max(0.25, float(total_gb) * ram_pct / 100.0)

    min_inner = resolve_min_inner_jobs(cpu_budget, cv_splits)

    # Outer workers allowed by the CPU budget, keeping min_inner cores per combination.
    n_jobs_outer = max(1, int(cpu_budget // min_inner))
    n_jobs_outer_uncapped = int(n_jobs_outer)

    if estimated_gb_per_outer is not None:
        try:
            est_gb = float(estimated_gb_per_outer)
        except (TypeError, ValueError):
            est_gb = DEFAULT_ESTIMATED_GB_PER_OUTER_WORKER
        est_gb = max(MIN_ESTIMATED_GB_PER_OUTER_WORKER, est_gb)
    else:
        est_gb = estimate_gb_per_outer_worker(
            n_rows,
            n_cols,
            min_inner,
            default_gb=DEFAULT_ESTIMATED_GB_PER_OUTER_WORKER,
            ram_total_gb=total_gb,
        )

    ram_capped = False
    ram_critical = False
    if ram_budget_gb < CRITICAL_RAM_BUDGET_GB:
        ram_critical = True
        if n_jobs_outer > 1:
            ram_capped = True
        n_jobs_outer = 1
    else:
        max_outer_by_ram = max(1, int(ram_budget_gb // est_gb))
        if n_jobs_outer > max_outer_by_ram:
            n_jobs_outer = max_outer_by_ram
            ram_capped = True

    outer_after_ram = int(n_jobs_outer)

    combo_capped = False
    n_combos_used = None
    if n_combinations is not None:
        try:
            n_combos_used = max(1, int(n_combinations))
        except (TypeError, ValueError):
            n_combos_used = None
    if n_combos_used is not None and n_jobs_outer > n_combos_used:
        n_jobs_outer = n_combos_used
        combo_capped = True

    # Prefer at least min_inner; fill leftover cores; never exceed budget.
    n_jobs_inner = max(min_inner, int(cpu_budget // n_jobs_outer))
    n_jobs_inner = max(1, min(int(n_jobs_inner), int(cpu_budget // n_jobs_outer)))
    if ram_critical:
        n_jobs_inner = 1

    # macOS only: tighten inner workers to the user's RAM percentage.
    _outer_before_mac_cap = int(n_jobs_outer)
    _inner_before_mac_cap = int(n_jobs_inner)
    try:
        from shared.app.mac_modifications import (
            mac_cap_inner_jobs_for_plan,
            mac_cap_outer_jobs_for_plan,
            mac_inner_cap_plan_note,
            mac_outer_cap_plan_note,
        )
        n_jobs_outer = int(
            mac_cap_outer_jobs_for_plan(
                n_jobs_outer,
                ram_total_gb=total_gb,
                ram_percent=ram_pct,
            )
        )
        n_jobs_inner = int(
            mac_cap_inner_jobs_for_plan(
                n_jobs_outer,
                n_jobs_inner,
                ram_total_gb=total_gb,
                ram_percent=ram_pct,
            )
        )
        _mac_outer_note = mac_outer_cap_plan_note(
            _outer_before_mac_cap,
            n_jobs_outer,
            ram_total_gb=total_gb,
        )
        _mac_inner_note = mac_inner_cap_plan_note(
            n_jobs_outer,
            _inner_before_mac_cap,
            n_jobs_inner,
            ram_total_gb=total_gb,
            ram_percent=ram_pct,
        )
    except Exception:
        _mac_outer_note = None
        _mac_inner_note = None

    # Make sure outer x inner fits the CPU budget (shrink inner first, then outer).
    while n_jobs_outer * n_jobs_inner > cpu_budget and n_jobs_inner > 1:
        n_jobs_inner -= 1
    while n_jobs_outer * n_jobs_inner > cpu_budget and n_jobs_outer > 1:
        n_jobs_outer -= 1
        n_jobs_inner = max(1, int(cpu_budget // n_jobs_outer))

    cv_splits_out: Optional[int] = None
    if cv_splits is not None:
        try:
            cv_splits_out = max(2, int(round(float(cv_splits))))
        except (TypeError, ValueError):
            cv_splits_out = None

    notes = [
        f"CPU {cpu_pct}% of {cores} cores → using {cpu_budget} cores",
        f"RAM {ram_pct}% of {total_gb:.2f} GB → budget {ram_budget_gb:.2f} GB",
        (
            f"Balanced plan: up to {n_jobs_outer} combinations × "
            f"{n_jobs_inner} CV/search workers "
            f"(target min inner {min_inner})."
        ),
    ]
    if _mac_outer_note:
        notes.append(str(_mac_outer_note))
    if _mac_inner_note:
        notes.append(str(_mac_inner_note))
    if ram_critical:
        notes.append(
            f"RAM budget below {CRITICAL_RAM_BUDGET_GB} GB — "
            "only one combination can run at a time."
        )
    elif ram_capped:
        notes.append(
            f"RAM limits simultaneous combinations "
            f"from {n_jobs_outer_uncapped} → {outer_after_ram}."
        )
    if combo_capped:
        notes.append(
            f"Combination count limits simultaneous workers "
            f"to {n_jobs_outer} (of {n_combos_used} total)."
        )
    elif not ram_critical and not ram_capped:
        notes.append(f"Up to {n_jobs_outer} combinations can run at once.")
    if n_jobs_inner > 1:
        notes.append(
            f"Each combination may use up to {n_jobs_inner} CV/search workers."
        )
    blas_threads = compute_blas_threads_per_worker(
        cpu_budget, n_jobs_outer, n_jobs_inner,
    )
    notes.append(
        f"BLAS/OpenMP capped at {blas_threads} thread(s) per worker "
        f"(outer×inner×BLAS <= {cpu_budget})."
    )
    if cpu_pct >= 90:
        notes.append(
            "High CPU usage selected; the machine and GUI may feel less responsive."
        )

    return {
        "cpu_percent": cpu_pct,
        "ram_percent": ram_pct,
        "cpu_count": cores,
        "ram_total_gb": float(total_gb),
        "cpu_budget": cpu_budget,
        "ram_budget_gb": float(ram_budget_gb),
        "n_jobs_inner": int(n_jobs_inner),
        "n_jobs_outer": int(n_jobs_outer),
        "n_jobs_outer_uncapped": int(n_jobs_outer_uncapped),
        # RAM-limited outer ceiling (before combo/product rebalance). Adaptive
        # may grow toward min(cpu_budget, this) when CPU is idle.
        "n_jobs_outer_ram_cap": int(outer_after_ram),
        "min_inner": int(min_inner),
        "blas_threads": int(blas_threads),
        "cv_splits": cv_splits_out,
        "estimated_gb_per_outer": float(est_gb),
        "ram_capped": bool(ram_capped),
        "ram_critical": bool(ram_critical),
        "combo_capped": bool(combo_capped),
        "n_combinations": n_combos_used,
        "inner_share": INNER_CPU_SHARE,
        "outer_share": OUTER_CPU_SHARE,
        "notes": notes,
    }


def clamp_parallel_jobs_to_combinations(
    n_jobs_outer: Any,
    n_jobs_inner: Any,
    n_combinations: Any,
    *,
    cpu_budget: Any = None,
    ram_critical: bool = False,
    cv_splits: Any = None,
) -> Dict[str, int]:
    """
    Rebalance outer/inner after the real combination count is known.

    When fewer combinations exist than planned outer workers, unused outer
    slots are converted into inner Grid/RandomSearch workers so a single
    (or few) combination(s) can use the CPU budget.
    """
    try:
        outer = max(1, int(n_jobs_outer))
    except (TypeError, ValueError):
        outer = 1
    try:
        inner = max(1, int(n_jobs_inner))
    except (TypeError, ValueError):
        inner = 1
    try:
        n_combos = max(1, int(n_combinations))
    except (TypeError, ValueError):
        n_combos = 1

    if cpu_budget is not None:
        try:
            budget = max(1, int(cpu_budget))
        except (TypeError, ValueError):
            budget = max(outer * inner, outer)
    else:
        # Prefer product so RAM-critical plans (outer=1, inner=1) stay conservative.
        budget = max(outer * inner, outer)

    combo_capped = False
    if outer > n_combos:
        outer = n_combos
        combo_capped = True

    if ram_critical:
        inner = 1
    else:
        min_inner = resolve_min_inner_jobs(budget, cv_splits)
        inner = max(min_inner, int(budget // outer))
        inner = max(1, min(int(inner), int(budget // outer)))
        while outer * inner > budget and inner > 1:
            inner -= 1

    return {
        "n_jobs_outer": int(outer),
        "n_jobs_inner": int(inner),
        "cpu_budget": int(budget),
        "combo_capped": bool(combo_capped),
        "n_combinations": int(n_combos),
    }


# ---------------------------------------------------------------------------
# Adaptive parallelism throttling (independent RAM/outer + CPU/inner axes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptiveThrottlePolicy:
    """Throttle thresholds, as ratios of the user's CPU and RAM percentages."""

    enabled: bool = True
    sample_interval_s: float = 5.0
    decrease_cooldown_s: float = 12.0
    increase_cooldown_s: float = 60.0
    green_ratio: float = 0.92
    yellow_ratio: float = 0.98
    orange_ratio: float = 1.03
    # Not read by the throttle; kept for older callers. The slope does not trigger decreases.
    slope_warn_per_s: float = 0.004
    orange_hold_samples: int = 2
    red_hold_samples: int = 1
    green_hold_samples: int = 3
    min_outer: int = 1
    min_inner: int = 1
    max_step_down: int = 1
    max_step_up: int = 1
    # When CPU is idle (green) and RAM is not red, raise outer toward capacity
    # while keeping at least this many inner CV/search workers.
    cpu_idle_outer_to_capacity: bool = True
    cpu_idle_min_inner: int = 2
    history_len: int = 12


@dataclass
class AdaptiveThrottleState:
    user_max_outer: int
    current_outer: int
    user_ram_limit_pct: float
    user_cpu_limit_pct: float = float(DEFAULT_CPU_PERCENT)
    cpu_budget: int = 1
    current_inner: int = 1
    last_decrease_ts: float = 0.0
    last_increase_ts: float = 0.0
    last_inner_decrease_ts: float = 0.0
    last_inner_increase_ts: float = 0.0
    last_sample_ts: float = 0.0
    # Separate red/green streaks for RAM and CPU. The combined fields below are
    # kept in sync for debugging; nothing reads them.
    ram_red_streak: int = 0
    ram_green_streak: int = 0
    cpu_red_streak: int = 0
    cpu_green_streak: int = 0
    orange_streak: int = 0
    red_streak: int = 0
    green_streak: int = 0
    last_action: str = 'hold'
    last_reason: str = ''
    last_ram_ratio: float = 0.0
    last_cpu_ratio: float = 0.0
    ratio_history: Deque[Tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=12)
    )
    n_decreases: int = 0
    n_increases: int = 0


def default_adaptive_throttle_policy(*, frozen: Optional[bool] = None) -> AdaptiveThrottlePolicy:
    """Return the default throttle settings; ``frozen`` is ignored.

    macOS uses earlier thresholds and its own sample interval, cooldowns and
    green hold count.
    """
    _ = frozen if frozen is not None else is_frozen_app()
    try:
        from shared.app.mac_modifications import mac_adaptive_throttle_policy_kwargs
        overrides = dict(mac_adaptive_throttle_policy_kwargs() or {})
    except Exception:
        overrides = {}
    if not overrides:
        return AdaptiveThrottlePolicy()
    return AdaptiveThrottlePolicy(**overrides)


def compute_resource_ratio(
    used_pct: Any,
    user_limit_pct: Any,
    *,
    default_limit: float = DEFAULT_RAM_PERCENT,
) -> float:
    """Return used % relative to the user's configured budget %."""
    try:
        used = float(used_pct)
    except (TypeError, ValueError):
        return 0.0
    try:
        limit = float(user_limit_pct)
    except (TypeError, ValueError):
        limit = float(default_limit)
    if limit <= 0:
        limit = float(default_limit)
    return max(0.0, used / limit)


def compute_ram_ratio(ram_used_pct: Any, user_ram_limit_pct: Any) -> float:
    """Return system RAM used % relative to the user's configured RAM budget %."""
    return compute_resource_ratio(
        ram_used_pct,
        user_ram_limit_pct,
        default_limit=DEFAULT_RAM_PERCENT,
    )


# Whole-machine RAM % at which the throttle treats RAM as red regardless of the search's share.
SYSTEM_RAM_GUARD_PCT = 90.0


def throttle_ram_used_pct(snapshot: Dict[str, Any], user_ram_limit_pct: Any) -> Optional[float]:
    """RAM % the throttle compares with the user's RAM budget.

    The budget is the search's share of RAM, so use the search process tree's RSS
    (``app_ram_pct``) rather than the whole machine's usage. Whole-machine RAM only
    forces a reduction above SYSTEM_RAM_GUARD_PCT. Without the search's RSS, the
    system value is used.
    """
    def _num(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    system = _num(snapshot.get('ram_used_pct'))
    app = _num(snapshot.get('app_ram_pct'))
    # macOS only: a near-zero app RAM % is a bad sample and is treated as missing.
    try:
        from shared.app.mac_modifications import mac_effective_app_ram_pct
        app = mac_effective_app_ram_pct(app, system)
    except Exception:
        pass
    if app is None:
        return system
    try:
        from shared.app.mac_modifications import mac_system_ram_guard_pct
        guard_pct = float(mac_system_ram_guard_pct(SYSTEM_RAM_GUARD_PCT))
    except Exception:
        guard_pct = float(SYSTEM_RAM_GUARD_PCT)
    if system is not None and system >= guard_pct:
        limit = _num(user_ram_limit_pct) or float(DEFAULT_RAM_PERCENT)
        return max(app, limit * 1.1)  # above orange_ratio is red
    return app


def compute_cpu_ratio(cpu_used_pct: Any, user_cpu_limit_pct: Any) -> float:
    """Return system CPU used % relative to the user's configured CPU budget %."""
    return compute_resource_ratio(
        cpu_used_pct,
        user_cpu_limit_pct,
        default_limit=DEFAULT_CPU_PERCENT,
    )


def recompute_inner_for_outer(
    cpu_budget: Any,
    n_jobs_outer: Any,
    *,
    cv_splits: Any = None,
) -> int:
    """Rebalance inner workers after an outer step so that outer x inner fits the budget."""
    budget = _coerce_positive_jobs(cpu_budget, fallback=1)
    outer = _coerce_positive_jobs(n_jobs_outer, fallback=1)
    min_inner = resolve_min_inner_jobs(budget, cv_splits)
    n_jobs_inner = max(min_inner, int(budget // outer))
    n_jobs_inner = max(1, min(int(n_jobs_inner), int(budget // outer)))
    while outer * n_jobs_inner > budget and n_jobs_inner > 1:
        n_jobs_inner -= 1
    return int(n_jobs_inner)


def _pressure_band(ratio: float, policy: AdaptiveThrottlePolicy) -> str:
    if ratio > float(policy.orange_ratio):
        return 'red'
    if ratio >= float(policy.yellow_ratio):
        return 'orange'
    if ratio >= float(policy.green_ratio):
        return 'yellow'
    return 'green'


def compute_ram_slope(
    ratio_history: Deque[Tuple[float, float]],
    *,
    now_ts: Optional[float] = None,
) -> float:
    """Approximate d(ratio)/dt from recent (timestamp, ratio) samples."""
    if not ratio_history or len(ratio_history) < 2:
        return 0.0
    oldest_ts, oldest_ratio = ratio_history[0]
    newest_ts, newest_ratio = ratio_history[-1]
    if now_ts is not None and now_ts > newest_ts:
        newest_ts = float(now_ts)
    dt = float(newest_ts) - float(oldest_ts)
    if dt <= 1e-6:
        return 0.0
    return (float(newest_ratio) - float(oldest_ratio)) / dt


def _update_resource_streaks(
    state: AdaptiveThrottleState,
    *,
    ram_band: str,
    cpu_band: str,
) -> None:
    """Track red/green streaks separately for RAM and CPU (yellow/orange = hold)."""
    if ram_band == 'red':
        state.ram_red_streak += 1
        state.ram_green_streak = 0
    elif ram_band == 'green':
        state.ram_green_streak += 1
        state.ram_red_streak = 0
    else:
        state.ram_red_streak = 0
        state.ram_green_streak = 0

    if cpu_band == 'red':
        state.cpu_red_streak += 1
        state.cpu_green_streak = 0
    elif cpu_band == 'green':
        state.cpu_green_streak += 1
        state.cpu_red_streak = 0
    else:
        state.cpu_red_streak = 0
        state.cpu_green_streak = 0

    # Combined fields, kept in sync for debugging; nothing reads them.
    state.red_streak = max(state.ram_red_streak, state.cpu_red_streak)
    state.orange_streak = 0
    state.green_streak = (
        min(state.ram_green_streak, state.cpu_green_streak)
        if (ram_band == 'green' and cpu_band == 'green')
        else 0
    )


def _max_inner_for_outer(
    cpu_budget: Any,
    n_jobs_outer: Any,
    *,
    cv_splits: Any = None,
    min_inner: int = 1,
) -> int:
    """Largest inner that keeps outer x inner within cpu_budget."""
    budget = _coerce_positive_jobs(cpu_budget, fallback=1)
    outer = _coerce_positive_jobs(n_jobs_outer, fallback=1)
    capped = recompute_inner_for_outer(budget, outer, cv_splits=cv_splits)
    return max(int(min_inner), int(capped))


def resolve_outer_capacity(
    *,
    cpu_budget: Any,
    n_combinations: Any = None,
    ram_outer_cap: Any = None,
    min_inner: Any = 1,
) -> int:
    """
    Maximum outer combo workers adaptive may use when CPU is idle.

    Limited by the CPU budget divided by min_inner (so each combination keeps
    enough cores for its CV), the RAM limit if any, and the number of combinations.
    """
    budget = _coerce_positive_jobs(cpu_budget, fallback=1)
    inner_floor = max(1, _coerce_positive_jobs(min_inner, fallback=1))
    # Reserve at least ``inner_floor`` workers per combo when raising outer.
    cap = max(1, int(budget // inner_floor))
    if ram_outer_cap is not None:
        try:
            ram_i = int(ram_outer_cap)
            if ram_i > 0:
                cap = min(cap, ram_i)
        except (TypeError, ValueError):
            pass
    if n_combinations is not None:
        try:
            n = int(n_combinations)
            if n > 0:
                cap = min(cap, n)
        except (TypeError, ValueError):
            pass
    return max(1, int(cap))


def recommend_parallelism_deltas(
    state: AdaptiveThrottleState,
    *,
    ram_used_pct: Any,
    cpu_used_pct: Any = None,
    now_ts: Optional[float] = None,
    policy: Optional[AdaptiveThrottlePolicy] = None,
    cv_splits: Any = None,
) -> Tuple[int, int]:
    """
    Recommend ``(outer_delta, inner_delta)`` from live RAM and CPU pressure.

    Outer drops only when RAM is red, inner only when CPU is red (on macOS inner
    also drops on orange/red RAM once outer is minimal, and outer rises only on
    green RAM). With green CPU and non-red RAM, outer jumps to
    ``user_max_outer`` so free cores run more combinations, and inner shrinks to
    fit. Otherwise outer grows by one on green RAM and inner grows on green CPU
    when there is room. ``outer * inner`` never exceeds ``cpu_budget``.
    """
    policy = policy or default_adaptive_throttle_policy()
    if not policy.enabled:
        return 0, 0

    now = float(now_ts if now_ts is not None else time.time())
    if state.last_sample_ts and (now - state.last_sample_ts) < float(policy.sample_interval_s):
        return 0, 0

    ram_ratio = compute_ram_ratio(ram_used_pct, state.user_ram_limit_pct)
    if cpu_used_pct is None:
        cpu_ratio = 0.0
        cpu_band = 'green'
    else:
        cpu_ratio = compute_cpu_ratio(cpu_used_pct, state.user_cpu_limit_pct)
        cpu_band = _pressure_band(cpu_ratio, policy)

    state.last_sample_ts = now
    state.last_ram_ratio = ram_ratio
    state.last_cpu_ratio = cpu_ratio

    if state.ratio_history.maxlen != policy.history_len:
        state.ratio_history = deque(state.ratio_history, maxlen=policy.history_len)
    state.ratio_history.append((now, ram_ratio))

    ram_band = _pressure_band(ram_ratio, policy)
    _update_resource_streaks(state, ram_band=ram_band, cpu_band=cpu_band)

    can_outer_decrease = (
        (now - float(state.last_decrease_ts or 0.0)) >= float(policy.decrease_cooldown_s)
    )
    can_outer_increase = (
        (now - float(state.last_increase_ts or 0.0)) >= float(policy.increase_cooldown_s)
    )
    can_inner_decrease = (
        (now - float(state.last_inner_decrease_ts or 0.0)) >= float(policy.decrease_cooldown_s)
    )
    can_inner_increase = (
        (now - float(state.last_inner_increase_ts or 0.0)) >= float(policy.increase_cooldown_s)
    )

    outer = int(state.current_outer)
    inner = max(int(policy.min_inner), int(state.current_inner or 1))
    budget = max(1, int(state.cpu_budget or 1))
    reasons: list = []

    outer_delta = 0
    if (
        state.ram_red_streak >= int(policy.red_hold_samples)
        and can_outer_decrease
        and outer > int(policy.min_outer)
    ):
        outer_delta = -int(max(1, policy.max_step_down))
        reasons.append('RAM above budget')
    elif (
        bool(getattr(policy, 'cpu_idle_outer_to_capacity', True))
        and state.cpu_green_streak >= int(policy.green_hold_samples)
        and ram_band != 'red'
        and can_outer_increase
        and outer < int(state.user_max_outer)
    ):
        # Free CPU: raise outer to capacity while keeping >= cpu_idle_min_inner.
        outer_delta = int(state.user_max_outer) - outer
        reasons.append(
            f'CPU idle - raise outer to capacity '
            f'(keep inner >= {int(getattr(policy, "cpu_idle_min_inner", 2) or 2)})'
        )
    elif (
        state.ram_green_streak >= int(policy.green_hold_samples)
        and can_outer_increase
        and outer < int(state.user_max_outer)
    ):
        # Need room for at least min_inner CV worker after the outer step-up.
        if (outer + 1) * int(policy.min_inner) <= budget:
            outer_delta = int(max(1, policy.max_step_up))
            reasons.append('RAM headroom recovered')

    # macOS only: do not raise outer while RAM is yellow, orange or red.
    try:
        from shared.app.mac_modifications import mac_should_block_outer_increase
        if outer_delta > 0 and mac_should_block_outer_increase(ram_band=ram_band):
            reasons = [
                r for r in reasons
                if 'raise outer' not in str(r)
                and 'headroom recovered' not in str(r)
            ]
            reasons.append('macOS hold outer (RAM not green)')
            outer_delta = 0
    except Exception:
        pass

    new_outer = max(
        int(policy.min_outer),
        min(int(state.user_max_outer), outer + outer_delta),
    )
    floor_inner = int(policy.min_inner)
    if outer_delta > int(policy.max_step_up):
        floor_inner = max(
            floor_inner,
            int(getattr(policy, 'cpu_idle_min_inner', 2) or 2),
        )
    max_inner = _max_inner_for_outer(
        budget,
        new_outer,
        cv_splits=cv_splits,
        min_inner=floor_inner,
    )
    # If outer rose and current inner no longer fits, shrink inner to fit.
    planned_inner = min(inner, max_inner)

    inner_delta = 0
    # After a jump to full outer capacity, apply_parallelism_deltas rebalances inner.
    # Returning a shrink delta as well would shrink inner twice, below min_inner.
    capacity_jump = (
        outer_delta > 0
        and (
            outer_delta > int(policy.max_step_up)
            or any('CPU idle' in str(r) for r in reasons)
        )
    )
    if capacity_jump:
        if planned_inner != inner:
            state.last_reason = '; '.join(reasons) if reasons else (
                'rebalance inner to fit outer × CPU budget'
            )
        else:
            state.last_reason = '; '.join(reasons) if reasons else (state.last_reason or 'hold')
        return int(outer_delta), 0

    inner_delta = 0
    try:
        from shared.app.mac_modifications import (
            mac_should_block_outer_increase,
            mac_should_shrink_inner_on_ram_red,
        )
        mac_inner_on_ram_red = bool(
            mac_should_shrink_inner_on_ram_red(
                current_outer=new_outer,
                min_outer=int(policy.min_outer),
                ram_band=ram_band,
            )
        )
        mac_block_inner_up = bool(
            mac_should_block_outer_increase(ram_band=ram_band)
        )
    except Exception:
        mac_inner_on_ram_red = False
        mac_block_inner_up = False
    if (
        state.cpu_red_streak >= int(policy.red_hold_samples)
        and can_inner_decrease
        and planned_inner > int(policy.min_inner)
    ):
        inner_delta = -int(max(1, policy.max_step_down))
        reasons.append('CPU above budget')
    elif (
        mac_inner_on_ram_red
        and can_inner_decrease
        and planned_inner > int(policy.min_inner)
        and (
            state.ram_red_streak >= int(policy.red_hold_samples)
            or str(ram_band).lower() in ('orange', 'red')
        )
    ):
        # macOS only: when outer is already at its minimum, reduce inner on orange/red RAM.
        inner_delta = -int(max(1, policy.max_step_down))
        reasons.append('RAM above budget (ease inner)')
    elif (
        state.cpu_green_streak >= int(policy.green_hold_samples)
        and can_inner_increase
        and planned_inner < max_inner
        and not mac_block_inner_up
    ):
        # On macOS, mac_block_inner_up skips this increase while RAM is yellow, orange or red.
        inner_delta = int(max(1, policy.max_step_up))
        reasons.append('CPU headroom recovered')

    if outer_delta or inner_delta or planned_inner != inner:
        state.last_reason = '; '.join(reasons) if reasons else (
            'rebalance inner to fit outer × CPU budget'
            if planned_inner != inner else 'hold'
        )
    else:
        state.last_reason = state.last_reason or 'hold'

    # Encode forced inner shrink when outer grew: return negative inner delta
    # so apply can move inner to planned_inner + inner_delta.
    if planned_inner < inner and inner_delta == 0:
        # Force apply path to set inner to planned_inner.
        inner_delta = planned_inner - inner  # may be < -1; apply will clamp step
        if 'rebalance' not in state.last_reason:
            state.last_reason = (
                (state.last_reason + '; ' if state.last_reason and state.last_reason != 'hold' else '')
                + 'rebalance inner to fit outer × CPU budget'
            ).strip('; ')

    return int(outer_delta), int(inner_delta)


def recommend_outer_delta(
    state: AdaptiveThrottleState,
    *,
    ram_used_pct: Any,
    cpu_used_pct: Any = None,
    now_ts: Optional[float] = None,
    policy: Optional[AdaptiveThrottlePolicy] = None,
) -> int:
    """Backward-compatible wrapper: return only the outer (RAM-axis) delta."""
    outer_delta, _inner_delta = recommend_parallelism_deltas(
        state,
        ram_used_pct=ram_used_pct,
        cpu_used_pct=cpu_used_pct,
        now_ts=now_ts,
        policy=policy,
    )
    return int(outer_delta)


def apply_outer_delta(
    state: AdaptiveThrottleState,
    delta: int,
    *,
    now_ts: Optional[float] = None,
    reason: str = '',
    policy: Optional[AdaptiveThrottlePolicy] = None,
) -> AdaptiveThrottleState:
    """Apply an outer step to ``current_outer`` and update the cooldowns.

    Decreases are at most ``max_step_down``; increases may jump up to
    ``user_max_outer`` (the CPU-idle capacity jump).
    """
    policy = policy or default_adaptive_throttle_policy()
    now = float(now_ts if now_ts is not None else time.time())
    try:
        step = int(delta)
    except (TypeError, ValueError):
        step = 0
    if step == 0:
        state.last_action = 'hold'
        if reason:
            state.last_reason = reason
        return state

    if step < 0:
        step = -int(max(1, min(abs(step), policy.max_step_down)))
    else:
        # Allow jump-to-capacity when CPU-idle path requests a large positive delta.
        step = int(max(1, step))
        remaining = int(state.user_max_outer) - int(state.current_outer)
        step = min(step, max(0, remaining))
        if step <= 0:
            state.last_action = 'hold'
            state.last_reason = reason or state.last_reason or 'at outer bound'
            return state

    new_outer = int(state.current_outer) + step
    new_outer = max(int(policy.min_outer), min(int(state.user_max_outer), new_outer))
    if new_outer == int(state.current_outer):
        state.last_action = 'hold'
        state.last_reason = reason or state.last_reason or 'at outer bound'
        return state

    state.current_outer = new_outer
    if step < 0:
        state.last_action = 'decrease'
        state.last_decrease_ts = now
        state.n_decreases += 1
        state.ram_green_streak = 0
    else:
        state.last_action = 'increase'
        state.last_increase_ts = now
        state.n_increases += 1
        state.ram_red_streak = 0
    if reason:
        state.last_reason = reason
    return state


def apply_inner_delta(
    state: AdaptiveThrottleState,
    delta: int,
    *,
    now_ts: Optional[float] = None,
    reason: str = '',
    policy: Optional[AdaptiveThrottlePolicy] = None,
    cv_splits: Any = None,
) -> AdaptiveThrottleState:
    """Apply an inner (CPU) step and clamp so that outer x inner fits ``cpu_budget``."""
    policy = policy or default_adaptive_throttle_policy()
    now = float(now_ts if now_ts is not None else time.time())
    try:
        step = int(delta)
    except (TypeError, ValueError):
        step = 0

    max_inner = _max_inner_for_outer(
        state.cpu_budget,
        state.current_outer,
        cv_splits=cv_splits,
        min_inner=int(policy.min_inner),
    )
    # Use the raw state value so step=0 can still raise below-floor inners.
    current = max(1, int(state.current_inner or 1))
    floor_inner = int(policy.min_inner)

    if step == 0:
        # Still clamp if outer changed elsewhere.
        if current > max_inner:
            state.current_inner = max_inner
            state.last_action = 'decrease'
            state.last_inner_decrease_ts = now
            state.n_decreases += 1
            state.last_reason = reason or 'rebalance inner to fit outer × CPU budget'
        elif current < floor_inner and floor_inner <= max_inner:
            # Raise inner to its minimum after a jump to full outer capacity.
            state.current_inner = floor_inner
            state.last_action = 'increase'
            state.last_inner_increase_ts = now
            state.n_increases += 1
            state.last_reason = reason or 'raise inner to minimum floor'
        elif reason:
            state.last_reason = reason
        return state

    if step < 0:
        # Allow multi-step shrink when rebalancing after outer increase.
        step = -int(max(1, abs(step)))
    else:
        step = int(max(1, min(step, policy.max_step_up)))

    new_inner = current + step
    new_inner = max(floor_inner, min(int(max_inner), new_inner))
    if new_inner == current:
        if reason:
            state.last_reason = reason
        return state

    state.current_inner = new_inner
    if new_inner < current:
        state.last_action = 'decrease'
        state.last_inner_decrease_ts = now
        state.n_decreases += 1
        state.cpu_green_streak = 0
    else:
        state.last_action = 'increase'
        state.last_inner_increase_ts = now
        state.n_increases += 1
        state.cpu_red_streak = 0
    if reason:
        state.last_reason = reason
    return state


def apply_parallelism_deltas(
    state: AdaptiveThrottleState,
    outer_delta: int,
    inner_delta: int,
    *,
    now_ts: Optional[float] = None,
    reason: str = '',
    policy: Optional[AdaptiveThrottlePolicy] = None,
    cv_splits: Any = None,
) -> AdaptiveThrottleState:
    """Apply outer then inner deltas; clamp product to the CPU budget."""
    policy = policy or default_adaptive_throttle_policy()
    now = float(now_ts if now_ts is not None else time.time())
    reason = reason or state.last_reason or ''

    if outer_delta:
        state = apply_outer_delta(
            state, outer_delta, now_ts=now, reason=reason, policy=policy,
        )
        # After a large CPU-idle outer jump, keep at least cpu_idle_min_inner.
        clamp_policy = policy
        if (
            int(outer_delta) > int(policy.max_step_up)
            or 'CPU idle' in str(reason)
        ):
            floor = max(
                int(policy.min_inner),
                int(getattr(policy, 'cpu_idle_min_inner', 2) or 2),
            )
            clamp_policy = replace(policy, min_inner=floor)
        # After outer change, clamp inner to the new product limit before
        # applying any CPU-driven inner step.
        state = apply_inner_delta(
            state, 0, now_ts=now, reason=reason, policy=clamp_policy,
            cv_splits=cv_splits,
        )

    if inner_delta:
        state = apply_inner_delta(
            state, inner_delta, now_ts=now, reason=reason, policy=policy,
            cv_splits=cv_splits,
        )
    elif not outer_delta:
        state.last_action = 'hold'
        if reason:
            state.last_reason = reason

    return state

def adaptive_throttle_snapshot(state: AdaptiveThrottleState) -> Dict[str, Any]:
    """Serialize adaptive state for search_progress / diagnostics."""
    return {
        'adaptive_outer_current': int(state.current_outer),
        'adaptive_outer_target': int(state.user_max_outer),
        'adaptive_inner_current': int(state.current_inner),
        'adaptive_reason': str(state.last_reason or ''),
        'adaptive_last_action': str(state.last_action or 'hold'),
        'adaptive_ram_ratio': float(state.last_ram_ratio or 0.0),
        'adaptive_cpu_ratio': float(state.last_cpu_ratio or 0.0),
        'adaptive_n_decreases': int(state.n_decreases),
        'adaptive_n_increases': int(state.n_increases),
    }


def run_combinations_with_adaptive_throttle(
    search_obj: Any,
    mode: str,
    combinations: Any,
    run_fn: Any,
    *,
    user_max_outer: Any,
    adaptive_throttle_enabled: Any = True,
    ram_percent: Any = None,
    cpu_percent: Any = None,
    output_folder: Any = None,
) -> list:
    """
    Run the search combinations in waves so the number of outer workers can change.

    Used by all four tasks. Without adaptive throttling it behaves like a single
    ``Parallel`` call. The outer pool is sized once to ``user_max_outer`` and reused
    for every wave; the throttle only changes how many combinations are submitted
    per wave.
    """
    from dataclasses import replace

    from joblib import Parallel, delayed

    from shared.search.resource_monitor import get_runtime_pressure_snapshot
    from shared.search.search_progress import (
        raise_if_search_cancelled,
        report_adaptive_throttle_state,
        run_combination_with_progress,
    )

    folder = output_folder if output_folder is not None else getattr(search_obj, 'output_folder', '')
    try:
        max_outer = max(1, int(user_max_outer))
    except (TypeError, ValueError):
        max_outer = 1

    enabled = bool(adaptive_throttle_enabled)
    if adaptive_throttle_enabled is None:
        enabled = bool(getattr(search_obj, 'adaptive_throttle_enabled', True))

    policy = default_adaptive_throttle_policy()
    if not enabled:
        policy = replace(policy, enabled=False)

    ram_limit = ram_percent
    if ram_limit is None:
        ram_limit = getattr(search_obj, 'ram_percent', None)
    try:
        ram_limit_f = float(ram_limit) if ram_limit is not None else float(DEFAULT_RAM_PERCENT)
    except (TypeError, ValueError):
        ram_limit_f = float(DEFAULT_RAM_PERCENT)

    cpu_limit = cpu_percent
    if cpu_limit is None:
        cpu_limit = getattr(search_obj, 'cpu_percent', None)
    try:
        cpu_limit_f = float(cpu_limit) if cpu_limit is not None else float(DEFAULT_CPU_PERCENT)
    except (TypeError, ValueError):
        cpu_limit_f = float(DEFAULT_CPU_PERCENT)

    cpu_budget = getattr(search_obj, 'cpu_budget', None)
    try:
        cpu_budget_i = max(
            1,
            int(cpu_budget) if cpu_budget is not None else max_outer,
        )
    except (TypeError, ValueError):
        cpu_budget_i = max(1, max_outer)

    current_inner = getattr(search_obj, 'n_jobs_inner', None) or 1
    try:
        current_inner_i = max(1, int(current_inner))
    except (TypeError, ValueError):
        current_inner_i = 1

    combo_list = list(combinations or [])
    start_outer = max_outer
    ram_cap = getattr(search_obj, 'n_jobs_outer_ram_cap', None)
    if ram_cap is None:
        ram_cap = getattr(search_obj, 'n_jobs_outer_uncapped', None)
    idle_min_inner = max(
        1,
        int(getattr(policy, 'cpu_idle_min_inner', 2) or 2),
    )
    capacity_outer = resolve_outer_capacity(
        cpu_budget=cpu_budget_i,
        n_combinations=len(combo_list),
        ram_outer_cap=ram_cap,
        min_inner=idle_min_inner,
    )
    # Ceiling for adaptive growth; start at the balanced plan outer.
    capacity_outer = max(int(capacity_outer), int(start_outer))
    # macOS with adaptive on: the first wave runs with 1 outer and 1 inner worker;
    # capacity still comes from the sliders.
    try:
        from shared.app.mac_modifications import (
            mac_adaptive_start_inner,
            mac_adaptive_start_outer,
        )
        start_outer = int(mac_adaptive_start_outer(
            start_outer, adaptive_enabled=enabled,
        ))
        current_inner_i = int(mac_adaptive_start_inner(
            current_inner_i, adaptive_enabled=enabled,
        ))
    except Exception:
        pass

    state = AdaptiveThrottleState(
        user_max_outer=capacity_outer,
        current_outer=start_outer,
        user_ram_limit_pct=ram_limit_f,
        user_cpu_limit_pct=cpu_limit_f,
        cpu_budget=cpu_budget_i,
        current_inner=current_inner_i,
    )
    # macOS only: take a live sample first, otherwise the first report shows CPU/RAM 0.00.
    try:
        from shared.app.mac_modifications import mac_should_prime_adaptive_snapshot
        if mac_should_prime_adaptive_snapshot():
            snap0 = get_runtime_pressure_snapshot()
            ram_pct0 = throttle_ram_used_pct(snap0, state.user_ram_limit_pct)
            if ram_pct0 is not None:
                state.last_ram_ratio = compute_ram_ratio(
                    ram_pct0, state.user_ram_limit_pct,
                )
            cpu_pct0 = snap0.get('cpu_used_pct')
            if cpu_pct0 is not None:
                state.last_cpu_ratio = compute_cpu_ratio(
                    cpu_pct0, state.user_cpu_limit_pct,
                )
            state.last_reason = 'macOS prime sample'
    except Exception:
        pass
    report_adaptive_throttle_state(folder, adaptive_throttle_snapshot(state))

    configure_search_blas_limits(
        state.cpu_budget,
        start_outer,
        current_inner_i,
        blas_threads=getattr(search_obj, 'blas_threads', None),
        force=True,
    )

    # By default frozen builds start their own worker processes instead of letting
    # loky spawn them (QUADML_EXPLICIT_ROLE_POOL overrides).
    try:
        from shared.search.outer_pool import (
            ensure_explicit_role_pool,
            use_explicit_role_outer_pool,
        )
        use_o_pool = use_explicit_role_outer_pool()
    except Exception:
        use_o_pool = False

    def _mac_explicit_pool_n() -> int:
        n = int(capacity_outer)
        try:
            from shared.app.mac_modifications import mac_explicit_role_pool_size
            n = int(mac_explicit_role_pool_size(
                capacity_outer, int(state.current_outer),
            ))
        except Exception:
            n = int(capacity_outer)
        return max(1, n)

    def _run_wave_o(wave: list) -> list:
        # The pool is sized to full capacity (on macOS, to the current outer count).
        pool = ensure_explicit_role_pool(_mac_explicit_pool_n())
        args_list = [(search_obj, mode, combo, run_fn) for combo in wave]
        return pool.map(run_combination_with_progress, args_list)

    def _run_wave_loky(wave: list, pool_kw: dict) -> list:
        return list(
            Parallel(**pool_kw)(
                delayed(run_combination_with_progress)(
                    search_obj, mode, combo, run_fn,
                )
                for combo in wave
            )
            or []
        )

    if use_o_pool:
        print(
            f'[PARALLEL] Outer combinations: explicit-role Popen pool '
            f'(start outer={start_outer}, capacity={capacity_outer})'
        )
        ensure_explicit_role_pool(_mac_explicit_pool_n())
        if not policy.enabled:
            return _run_wave_o(combo_list)
    else:
        ensure_persistent_outer_pool(capacity_outer)
        pool_kw = persistent_outer_parallel_kwargs(capacity_outer)
        if not policy.enabled:
            return _run_wave_loky(combo_list, pool_kw)

    remaining = list(combo_list)
    all_results: list = []
    pool_kw = None if use_o_pool else persistent_outer_parallel_kwargs(capacity_outer)
    while remaining:
        raise_if_search_cancelled(folder)

        snap = get_runtime_pressure_snapshot()
        # macOS only: wait to start the next wave while RAM is red.
        try:
            from shared.app.mac_modifications import (
                mac_defer_next_combo_reason,
                mac_defer_next_combo_sleep_s,
                mac_should_defer_next_combo,
            )
            if mac_should_defer_next_combo(
                snap,
                state.user_ram_limit_pct,
                current_outer=int(state.current_outer),
            ):
                sleep_s = float(mac_defer_next_combo_sleep_s() or 0.0)
                if sleep_s > 0:
                    reason = mac_defer_next_combo_reason(
                        snap, state.user_ram_limit_pct,
                    ) or 'macOS backpressure'
                    print(f'[ADAPTIVE] {reason}; wait {sleep_s:.0f}s')
                    # macOS only: refresh the CPU/RAM ratios while waiting, so the UI does not show 0.00.
                    try:
                        ram_pct = throttle_ram_used_pct(
                            snap, state.user_ram_limit_pct,
                        )
                        if ram_pct is not None:
                            state.last_ram_ratio = compute_ram_ratio(
                                ram_pct, state.user_ram_limit_pct,
                            )
                        cpu_pct = snap.get('cpu_used_pct')
                        if cpu_pct is not None:
                            state.last_cpu_ratio = compute_cpu_ratio(
                                cpu_pct, state.user_cpu_limit_pct,
                            )
                        state.last_reason = reason
                    except Exception:
                        pass
                    report_adaptive_throttle_state(
                        folder, adaptive_throttle_snapshot(state),
                    )
                    time.sleep(sleep_s)
                    continue
        except Exception:
            pass

        state.last_sample_ts = 0.0
        outer_delta, inner_delta = recommend_parallelism_deltas(
            state,
            ram_used_pct=throttle_ram_used_pct(snap, state.user_ram_limit_pct),
            cpu_used_pct=snap.get('cpu_used_pct'),
            policy=policy,
            cv_splits=getattr(search_obj, 'cv_splits', None),
        )
        if outer_delta != 0 or inner_delta != 0:
            reason = state.last_reason or 'adaptive parallelism update'
            prev = state.current_outer
            prev_inner = state.current_inner
            state = apply_parallelism_deltas(
                state,
                outer_delta,
                inner_delta,
                reason=reason,
                policy=policy,
                cv_splits=getattr(search_obj, 'cv_splits', None),
            )
            if (
                state.current_outer != prev
                or int(state.current_inner) != int(prev_inner)
            ):
                search_obj.n_jobs_inner = int(state.current_inner)
                search_obj.n_jobs_outer = int(state.current_outer)
                configure_search_blas_limits(
                    state.cpu_budget,
                    state.current_outer,
                    state.current_inner,
                    blas_threads=getattr(search_obj, 'blas_threads', None),
                    force=True,
                )
                print(
                    f'[ADAPTIVE] outer {prev}->{state.current_outer}/'
                    f'{state.user_max_outer} inner {prev_inner}->{state.current_inner} '
                    f'({state.last_action}: {state.last_reason})'
                )
        report_adaptive_throttle_state(folder, adaptive_throttle_snapshot(state))

        # macOS only: do not start a wide wave if RAM is already over the budget or
        # the system RAM guard.
        try:
            from shared.app.mac_modifications import mac_clamp_wave_outer
            held = int(mac_clamp_wave_outer(
                state.current_outer, snap, state.user_ram_limit_pct,
            ))
            if held < int(state.current_outer):
                state.current_outer = held
                state.last_reason = 'macOS hold outer (live RAM pressure)'
                search_obj.n_jobs_outer = held
        except Exception:
            pass
        wave_n = min(int(state.current_outer), len(remaining))
        wave = remaining[:wave_n]
        remaining = remaining[wave_n:]

        def _mac_wave_sample() -> None:
            live = get_runtime_pressure_snapshot()
            ram_live = throttle_ram_used_pct(live, state.user_ram_limit_pct)
            if ram_live is not None:
                state.last_ram_ratio = compute_ram_ratio(
                    ram_live, state.user_ram_limit_pct,
                )
            cpu_live = live.get('cpu_used_pct')
            if cpu_live is not None:
                state.last_cpu_ratio = compute_cpu_ratio(
                    cpu_live, state.user_cpu_limit_pct,
                )
            state.last_reason = 'macOS live sample'
            report_adaptive_throttle_state(
                folder, adaptive_throttle_snapshot(state),
            )

        def _run_this_wave():
            if use_o_pool:
                return _run_wave_o(wave)
            return _run_wave_loky(wave, pool_kw or {})

        # macOS only: sample CPU/RAM during the wave.
        try:
            from shared.app.mac_modifications import mac_run_with_wave_sampler
            wave_results = mac_run_with_wave_sampler(
                _mac_wave_sample, _run_this_wave,
            )
        except Exception:
            wave_results = _run_this_wave()
        all_results.extend(list(wave_results or []))

    return all_results
