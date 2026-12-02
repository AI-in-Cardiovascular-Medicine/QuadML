# -*- coding: utf-8 -*-
"""
joblib Memory for sklearn Pipeline so Grid/Random search skip re-fitting
preprocessing when only the final estimator hyperparameters change.

All combinations of a run share one cache in ``<output>/.pipeline_cache``, so each
step (imputation, scaling, feature selection, DR) is fitted once per CV fold and
upstream configuration. A per-call lock makes concurrent workers wait for that
fit instead of repeating it. A fit that fails because Boruta confirmed no
feature is recorded too, so waiting workers fail at once. The folder is deleted
at the end of the search and by Stop Procedure.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import stat
import time
from contextlib import contextmanager
from typing import Optional, Union

import psutil
from joblib import Memory, hash as joblib_hash

PIPELINE_CACHE_DIRNAME = '.pipeline_cache'
_CLEAR_CACHE_ATTEMPTS = 6


def _fingerprint(value):
    """Shape plus about 64 evenly spaced rows of array-like arguments (cheap to hash)."""
    if getattr(value, 'ndim', 0) >= 1:
        rows = value.iloc if hasattr(value, 'iloc') else value
        return value.shape, rows[::max(1, len(value) // 64)]
    return value


def _holder_is_dead(lock_path: str) -> bool:
    try:
        with open(lock_path, encoding='utf-8') as handle:
            return not psutil.pid_exists(int(handle.read()))
    except (OSError, ValueError):
        return False


@contextmanager
def _file_lock(lock_path: str):
    """Atomic lock file: wait while a live process holds it, take over a dead one's."""
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if _holder_is_dead(lock_path):
                _remove_lock(lock_path)
            else:
                time.sleep(0.1)
    os.write(fd, str(os.getpid()).encode('utf-8'))
    os.close(fd)
    try:
        yield
    finally:
        _remove_lock(lock_path)


def _remove_lock(lock_path: str) -> None:
    # Windows refuses to delete a file another process has open (a waiter
    # reading the pid), so retry briefly.
    for _attempt in range(100):
        try:
            os.remove(lock_path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.05)


def _ensure_func_code_written(memorized) -> None:
    """joblib skips writing its function-code file in a process that already used the
    function in another cache (e.g. a worker reused from an earlier run); a fresh
    worker then treats the cache as invalid and recomputes. Write it if missing."""
    try:
        memorized.store_backend.get_cached_func_code([memorized.func_id])
    except OSError:
        func_code, _source_file, first_line = memorized.func_code_info
        memorized._write_func_code(func_code, first_line)


# Only this failure is recorded: it repeats exactly for the same data and seed.
_RECORDED_FAILURE = 'BorutaNoFeatureError'


def _call_hash(key: str, args, call_kwargs) -> str:
    """``key`` (taken before the fit: estimator and parameters in full) plus the full data
    arrays. The fit changes the estimator object but not the arrays."""
    def arrays(values):
        return [v for v in values if getattr(v, 'ndim', 0) >= 1]
    return joblib_hash([key, arrays(args), arrays(v for _k, v in sorted(call_kwargs.items()))])


def _raise_if_failure_recorded(path: str, key: str, args, call_kwargs) -> None:
    """Re-raise a recorded Boruta failure for exactly the same call (full input hash)."""
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding='utf-8') as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return
    if record.get('call_hash') != _call_hash(key, args, call_kwargs):
        return
    from shared.pipeline.feature_selector import BorutaNoFeatureError
    raise BorutaNoFeatureError(record.get('message', ''))


def _record_failure(path: str, key: str, args, call_kwargs, exc: BaseException) -> None:
    try:
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'call_hash': _call_hash(key, args, call_kwargs), 'message': str(exc)}, handle)
    except OSError:
        pass  # waiters then simply recompute, as without the record


class LockingMemory(Memory):
    """joblib Memory whose cached calls are computed once even when several workers
    request the same call at the same time: the first computes, the others wait and
    then load the stored result.

    The lock is named after a cheap fingerprint of the call; a collision only makes two
    calls wait for each other, joblib's full hash still decides what is returned.
    """

    def cache(self, func=None, **kwargs):
        if func is None:
            return functools.partial(self.cache, **kwargs)
        memorized = super().cache(func, **kwargs)
        if self.location is None:
            return memorized
        _ensure_func_code_written(memorized)
        lock_dir = os.path.join(self.location, 'locks')
        os.makedirs(lock_dir, exist_ok=True)

        def locked_call(*args, **call_kwargs):
            key = joblib_hash([
                func.__qualname__,
                [_fingerprint(v) for v in args],
                [(k, _fingerprint(v)) for k, v in sorted(call_kwargs.items())],
            ])
            failure_path = os.path.join(lock_dir, f'{key}.failed.json')
            with _file_lock(os.path.join(lock_dir, f'{key}.lock')):
                _raise_if_failure_recorded(failure_path, key, args, call_kwargs)
                try:
                    return memorized(*args, **call_kwargs)
                except Exception as exc:
                    if type(exc).__name__ == _RECORDED_FAILURE:
                        _record_failure(failure_path, key, args, call_kwargs, exc)
                    raise

        return locked_call


def log_shared_cache_stats(cache_dir: Optional[str], label: str) -> None:
    """Log how many step fits the run computed once and shared."""
    if cache_dir and os.path.isdir(cache_dir):
        n = sum('output.pkl' in files for _root, _dirs, files in os.walk(cache_dir))
        if n:
            print(f'[{label}] Pipeline cache: {n} preprocessing step fit(s) computed once and shared across combinations')


def pipeline_cache_dir(output_folder: Optional[str]) -> Optional[str]:
    """Return ``<output_folder>/.pipeline_cache`` when output_folder is set."""
    if not output_folder:
        return None
    return os.path.join(os.path.abspath(output_folder), PIPELINE_CACHE_DIRNAME)


def make_pipeline_memory(
    cache_dir: Optional[str],
    *,
    enabled: bool = True,
    verbose: int = 0,
) -> Optional[Memory]:
    """
    Build a joblib ``Memory`` for ``sklearn.pipeline.Pipeline(memory=...)``.

    Returns ``None`` when caching is disabled or ``cache_dir`` is empty so
    callers can pass the result straight into ``Pipeline``.
    """
    if not enabled or not cache_dir:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    return LockingMemory(location=cache_dir, verbose=verbose)


def _chmod_writable(_func, path, _exc_info) -> None:
    """Make a locked/read-only cache file writable, then retry the delete."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        _func(path)
    except Exception:
        pass


def clear_pipeline_cache(cache_dir: Optional[Union[str, Memory]]) -> None:
    """Delete a pipeline cache directory (or the location of a ``Memory``)."""
    if cache_dir is None:
        return
    if isinstance(cache_dir, Memory):
        location = getattr(cache_dir, 'location', None) or getattr(cache_dir, 'cachedir', None)
        if not location:
            try:
                cache_dir.clear(warn=False)
            except Exception:
                pass
            return
        cache_dir = location
    path = os.path.abspath(str(cache_dir))
    if not path or not os.path.isdir(path):
        return
    for attempt in range(_CLEAR_CACHE_ATTEMPTS):
        try:
            shutil.rmtree(path, onerror=_chmod_writable)
        except Exception:
            shutil.rmtree(path, ignore_errors=True)
        if not os.path.isdir(path):
            return
        time.sleep(0.2 * (attempt + 1))
    shutil.rmtree(path, ignore_errors=True)


def clear_output_pipeline_cache(output_folder: Optional[str]) -> None:
    """Delete ``<output_folder>/.pipeline_cache`` when present (no-op otherwise)."""
    clear_pipeline_cache(pipeline_cache_dir(output_folder))
