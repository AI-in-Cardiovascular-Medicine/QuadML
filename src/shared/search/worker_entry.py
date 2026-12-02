# -*- coding: utf-8 -*-
"""
Qt-free child process for outer-pool workers and the search subprocess.

quadml_entry reads QUADML_ROLE, then imports this module, never PyQt5.
_configure_worker_runtime() makes stdio UTF-8 safe (or logs to worker_<pid>.log),
disables tqdm, caps BLAS threads and changes to the user data folder.
run_worker() is the outer_pool client; run_search_role() runs the search through
ml_search_subprocess.
"""
from __future__ import annotations

import os
import sys
import traceback
from typing import Any, Optional


def _ensure_stdio_unicode_safe() -> None:
    """Avoid Windows cp1252 ``print()`` crashes on non-ASCII symbols."""
    for name in ('stdout', 'stderr'):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, 'write'):
            continue
        encoding = (getattr(stream, 'encoding', None) or '').lower().replace('-', '')
        if not encoding or encoding in ('utf8', 'utf16', 'utf32'):
            continue
        try:
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass


def _redirect_stdio_to_log() -> None:
    _ensure_stdio_unicode_safe()
    if sys.stdout is not None and hasattr(sys.stdout, 'write'):
        if sys.stderr is not None and hasattr(sys.stderr, 'write'):
            return
    import io

    try:
        from shared.app.mac_modifications import quadml_logs_dir
        log_dir = quadml_logs_dir()
    except Exception:
        log_dir = os.getcwd()
    path = os.path.join(log_dir, f'worker_{os.getpid()}.log')
    try:
        fh = open(path, 'a', encoding='utf-8', buffering=1)
    except OSError:
        fh = io.StringIO()
    if sys.stdout is None or not hasattr(sys.stdout, 'write'):
        sys.stdout = fh
    if sys.stderr is None or not hasattr(sys.stderr, 'write'):
        sys.stderr = fh


def _configure_worker_runtime() -> None:
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    try:
        import matplotlib
        matplotlib.use('Agg', force=True)
    except Exception:
        pass
    _redirect_stdio_to_log()
    os.environ.setdefault('TQDM_DISABLE', '1')
    try:
        from shared.app.quadml_logging import configure_quadml_logging
        role = (os.environ.get('QUADML_ROLE') or 'worker').strip().lower() or 'worker'
        configure_quadml_logging(role=role)
    except Exception:
        pass
    try:
        from shared.search.parallel_config import (
            QUADML_BLAS_THREADS_ENV,
            apply_blas_thread_limits,
        )
        raw = (
            os.environ.get(QUADML_BLAS_THREADS_ENV)
            or os.environ.get('OMP_NUM_THREADS')
            or '1'
        )
        apply_blas_thread_limits(int(raw), force=True)
    except Exception:
        for key in (
            'OMP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS',
            'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS',
        ):
            os.environ.setdefault(key, '1')
    try:
        from shared.app.app_paths import ensure_pycox_writable_data_dir, quadml_user_data_dir
        ensure_pycox_writable_data_dir()
        os.chdir(quadml_user_data_dir())
    except Exception:
        pass


def _loads(payload: bytes) -> Any:
    try:
        from joblib.externals.cloudpickle import loads
    except Exception:
        import pickle
        loads = pickle.loads
    return loads(payload)


def _dumps(obj: Any) -> bytes:
    try:
        from joblib.externals.cloudpickle import dumps
    except Exception:
        import pickle
        dumps = pickle.dumps
    return dumps(obj)


def run_worker() -> int:
    """
    Outer combo worker: connect to parent Listener and process jobs until stop.

    Env (set by ``shared.search.outer_pool``):
      QUADML_POOL_HOST, QUADML_POOL_PORT, QUADML_POOL_AUTHKEY_B64
    """
    _configure_worker_runtime()
    host = (os.environ.get('QUADML_POOL_HOST') or '127.0.0.1').strip()
    port_raw = (os.environ.get('QUADML_POOL_PORT') or '').strip()
    auth_b64 = (os.environ.get('QUADML_POOL_AUTHKEY_B64') or '').strip()
    if not port_raw or not auth_b64:
        sys.stderr.write(
            'QuadML worker: missing QUADML_POOL_PORT / QUADML_POOL_AUTHKEY_B64\n'
        )
        return 2
    try:
        port = int(port_raw)
    except ValueError:
        sys.stderr.write(f'QuadML worker: bad QUADML_POOL_PORT={port_raw!r}\n')
        return 2
    import base64
    from multiprocessing.connection import Client

    authkey = base64.b64decode(auth_b64.encode('ascii'))
    try:
        conn = Client((host, port), authkey=authkey)
    except Exception as exc:
        sys.stderr.write(f'QuadML worker: connect failed: {exc}\n')
        return 3

    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            if not isinstance(msg, dict):
                conn.send({'ok': False, 'error': 'invalid message'})
                continue
            cmd = str(msg.get('cmd') or '')
            if cmd == 'stop':
                conn.send({'ok': True, 'stopped': True})
                break
            if cmd == 'ping':
                conn.send({'ok': True, 'pong': True})
                continue
            if cmd != 'run':
                conn.send({'ok': False, 'error': f'unknown cmd {cmd!r}'})
                continue
            raw = msg.get('payload')
            if not isinstance(raw, (bytes, bytearray)):
                conn.send({'ok': False, 'error': 'missing payload bytes'})
                continue
            try:
                fn, args, kwargs = _loads(bytes(raw))
                result = fn(*args, **(kwargs or {}))
                conn.send({'ok': True, 'result': result})
            except Exception as exc:
                conn.send({
                    'ok': False,
                    'error': str(exc),
                    'traceback': traceback.format_exc(),
                })
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return 0


def run_search_role() -> int:
    """
    Search child without multiprocessing auto-spawn.

    Env:
      QUADML_SEARCH_MODE
      QUADML_SEARCH_KWARGS_PATH: pickle of search_kwargs dict
      QUADML_SEARCH_RESULT_PATH: result JSON path
    """
    _configure_worker_runtime()
    mode = (os.environ.get('QUADML_SEARCH_MODE') or '').strip()
    kwargs_path = (os.environ.get('QUADML_SEARCH_KWARGS_PATH') or '').strip()
    result_path = (os.environ.get('QUADML_SEARCH_RESULT_PATH') or '').strip()
    if not mode or not kwargs_path or not result_path:
        sys.stderr.write(
            'QuadML search role: need QUADML_SEARCH_MODE, '
            'QUADML_SEARCH_KWARGS_PATH, QUADML_SEARCH_RESULT_PATH\n'
        )
        return 2
    try:
        with open(kwargs_path, 'rb') as fh:
            search_kwargs = _loads(fh.read())
        if not isinstance(search_kwargs, dict):
            raise TypeError('search kwargs pickle must be a dict')
    except Exception as exc:
        sys.stderr.write(f'QuadML search role: failed to load kwargs: {exc}\n')
        return 3
    try:
        # Holds the prepared data; read once, so remove it now.
        os.remove(kwargs_path)
    except OSError:
        pass

    from shared.search.ml_search_subprocess import (
        run_ml_search_in_subprocess,
        search_status_exit_code,
    )

    status = run_ml_search_in_subprocess(mode, search_kwargs, result_path)
    return int(search_status_exit_code(status))
