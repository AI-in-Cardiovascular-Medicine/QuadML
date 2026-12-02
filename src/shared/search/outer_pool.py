# -*- coding: utf-8 -*-
"""
Self-managed worker pool via subprocess.Popen (no multiprocessing spawn).

Default in frozen builds (QUADML_EXPLICIT_ROLE_POOL=0 or 1 overrides). Workers
are the same binary (sys.executable or quadml_entry.py) with QUADML_ROLE=worker.
ExplicitRolePool listens on localhost, gives each child an authkey and sends
pickled (fn, args) over multiprocessing.connection (cloudpickle when available).
A dead worker aborts the map. On Windows children start with CREATE_NO_WINDOW.

start_search_subprocess runs the search with QUADML_ROLE=search (kwargs in a
pickle file, result in a JSON file) so Stop can kill it; SearchSubprocessHandle
mimics mp.Process for it.
"""
from __future__ import annotations

import base64
import os
import secrets
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Listener
from typing import Any, Callable, List, Optional, Sequence


CREATE_NO_WINDOW = 0x08000000

_POOL_LOCK = threading.Lock()
_ACTIVE_POOL: Optional['ExplicitRolePool'] = None


def hidden_popen_kwargs() -> dict:
    """Windows: hide console/GUI flashes from short-lived child processes."""
    kwargs = {
        'stdin': subprocess.DEVNULL,
        'stdout': subprocess.DEVNULL,
        'stderr': subprocess.DEVNULL,
        'close_fds':  sys.platform != 'win32',
    }
    if sys.platform == 'win32':
        kwargs['creationflags'] = CREATE_NO_WINDOW
        try:
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = getattr(subprocess, 'SW_HIDE', 0)
            kwargs['startupinfo'] = startupinfo
        except Exception:
            pass
    return kwargs


def headless_child_env(base: Optional[dict] = None, *, role: str) -> dict:
    """Child env that must not inherit the GUI matplotlib/Qt backend."""
    env = dict(base if base is not None else os.environ)
    env['QUADML_ROLE'] = str(role)
    env['MPLBACKEND'] = 'Agg'
    env['QT_QPA_PLATFORM'] = 'offscreen'
    env.setdefault('TQDM_DISABLE', '1')
    return env


def _dumps(obj: Any) -> bytes:
    try:
        from joblib.externals.cloudpickle import dumps
    except Exception:
        import pickle
        dumps = pickle.dumps
    return dumps(obj)


def worker_launch_command() -> List[str]:
    """Command that re-enters ``quadml_entry`` / frozen exe without Qt."""
    if getattr(sys, 'frozen', False):
        return [sys.executable]
    here = os.path.dirname(os.path.abspath(__file__))
    entry = os.path.abspath(os.path.join(here, '..', '..', 'quadml_entry.py'))
    return [sys.executable, entry]


def use_explicit_role_outer_pool() -> bool:
    """
    On by default when frozen. Override with ``QUADML_EXPLICIT_ROLE_POOL=0|1``.
    """
    raw = (os.environ.get('QUADML_EXPLICIT_ROLE_POOL') or '').strip().lower()
    if raw in ('0', 'false', 'no', 'off'):
        return False
    if raw in ('1', 'true', 'yes', 'on'):
        return True
    return bool(getattr(sys, 'frozen', False))


class ExplicitRolePool:
    """Fixed-size persistent pool of ``QUADML_ROLE=worker`` child processes."""

    def __init__(self, n_workers: int):
        self.n_workers = max(1, int(n_workers))
        self._listener: Optional[Listener] = None
        self._authkey: bytes = secrets.token_bytes(16)
        self._procs: List[subprocess.Popen] = []
        self._conns: List[Any] = []
        self._conn_lock = threading.Lock()
        self._started = False

    @property
    def pids(self) -> List[int]:
        return [p.pid for p in self._procs if p.pid]

    def start(self) -> None:
        if self._started:
            return
        self._listener = Listener(('127.0.0.1', 0), authkey=self._authkey)
        host, port = self._listener.address
        auth_b64 = base64.b64encode(self._authkey).decode('ascii')
        cmd = worker_launch_command()
        env_base = headless_child_env(role='worker')
        env_base['QUADML_POOL_HOST'] = str(host)
        env_base['QUADML_POOL_PORT'] = str(port)
        env_base['QUADML_POOL_AUTHKEY_B64'] = auth_b64

        popen_kwargs = hidden_popen_kwargs()
        for _ in range(self.n_workers):
            proc = subprocess.Popen(
                cmd,
                env=env_base,
                **popen_kwargs,
            )
            self._procs.append(proc)

        errors: List[BaseException] = []
        conn_lock = threading.Lock()

        def _accept_one() -> None:
            assert self._listener is not None
            try:
                conn = self._listener.accept()
                with conn_lock:
                    self._conns.append(conn)
            except Exception as exc:
                with conn_lock:
                    errors.append(exc)

        acceptors = [
            threading.Thread(target=_accept_one, daemon=True)
            for _ in range(self.n_workers)
        ]
        for t in acceptors:
            t.start()

        deadline = time.time() + 120.0
        while len(self._conns) < self.n_workers:
            if time.time() > deadline:
                self.shutdown(kill=True)
                raise TimeoutError(
                    f'Explicit-role pool: only {len(self._conns)}/'
                    f'{self.n_workers} workers connected within timeout'
                )
            for proc in self._procs:
                if proc.poll() is not None and len(self._conns) < self.n_workers:
                    self.shutdown(kill=True)
                    try:
                        from shared.app.mac_modifications import logs_dir_hint_for_messages
                        _log_hint = logs_dir_hint_for_messages()
                    except Exception:
                        _log_hint = r'%LOCALAPPDATA%\QuadML\logs'
                    raise RuntimeError(
                        f'Explicit-role worker exited early (code={proc.returncode}). '
                        f'Check {_log_hint} for worker logs.'
                    )
            if errors and len(self._conns) < self.n_workers:
                self.shutdown(kill=True)
                raise RuntimeError(f'Explicit-role accept failed: {errors[0]}')
            time.sleep(0.05)

        for t in acceptors:
            t.join(timeout=1.0)

        self._started = True
        print(
            f'[PARALLEL] Explicit-role outer pool: {self.n_workers} workers '
            f'via Popen ({cmd[0]})'
        )

    def map(
        self,
        fn: Callable[..., Any],
        args_list: Sequence[Sequence[Any]],
        *,
        kwargs_list: Optional[Sequence[dict]] = None,
    ) -> List[Any]:
        """Run ``fn(*args)`` for each args tuple; preserve order."""
        if not self._started:
            self.start()
        items = list(args_list)
        if not items:
            return []
        kw_list = list(kwargs_list) if kwargs_list is not None else [{} for _ in items]
        if len(kw_list) != len(items):
            raise ValueError('kwargs_list length must match args_list')

        results: List[Any] = [None] * len(items)
        errors: List[Optional[BaseException]] = [None] * len(items)
        next_i = 0
        in_flight: dict = {}  # conn -> index
        free = list(self._conns)

        def _submit(conn: Any, idx: int) -> None:
            payload = _dumps((fn, tuple(items[idx]), dict(kw_list[idx])))
            conn.send({'cmd': 'run', 'payload': payload})
            in_flight[conn] = idx

        while next_i < len(items) or in_flight:
            while free and next_i < len(items):
                conn = free.pop()
                _submit(conn, next_i)
                next_i += 1

            if not in_flight:
                break

            # Wait for any in-flight connection (poll)
            ready = None
            while ready is None:
                for conn in list(in_flight.keys()):
                    try:
                        if conn.poll(0.05):
                            ready = conn
                            break
                    except Exception as exc:
                        idx = in_flight.pop(conn, None)
                        if idx is not None:
                            errors[idx] = exc
                            free.append(conn)
                        break
                if ready is None:
                    # Detect dead workers
                    for proc in self._procs:
                        if proc.poll() is not None:
                            self.shutdown(kill=True)
                            raise RuntimeError(
                                f'Explicit-role worker died (code={proc.returncode}) '
                                'during map'
                            )
                    time.sleep(0.02)

            if ready is None:
                continue
            idx = in_flight.pop(ready)
            try:
                msg = ready.recv()
            except Exception as exc:
                errors[idx] = exc
                free.append(ready)
                continue
            if not isinstance(msg, dict) or not msg.get('ok'):
                err = (msg or {}).get('error') if isinstance(msg, dict) else 'bad reply'
                tb = (msg or {}).get('traceback') if isinstance(msg, dict) else ''
                errors[idx] = RuntimeError(f'{err}\n{tb}'.strip())
            else:
                results[idx] = msg.get('result')
            free.append(ready)

        first_err = next((e for e in errors if e is not None), None)
        if first_err is not None:
            raise first_err
        return results

    def shutdown(self, *, kill: bool = False) -> None:
        for conn in list(self._conns):
            try:
                if not kill:
                    conn.send({'cmd': 'stop'})
                    try:
                        conn.recv()
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()

        for proc in list(self._procs):
            try:
                if kill:
                    proc.kill()
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
            except Exception:
                pass
        self._procs.clear()

        if self._listener is not None:
            try:
                self._listener.close()
            except Exception:
                pass
            self._listener = None
        self._started = False


def ensure_explicit_role_pool(n_workers: int) -> ExplicitRolePool:
    """Create or reuse a global pool sized for at least ``n_workers``.

    A smaller or stopped pool is shut down (killing its workers) and replaced.
    """
    global _ACTIVE_POOL
    n = max(1, int(n_workers))
    with _POOL_LOCK:
        if _ACTIVE_POOL is not None and _ACTIVE_POOL.n_workers >= n and _ACTIVE_POOL._started:
            return _ACTIVE_POOL
        if _ACTIVE_POOL is not None:
            _ACTIVE_POOL.shutdown(kill=True)
            _ACTIVE_POOL = None
        pool = ExplicitRolePool(n)
        pool.start()
        _ACTIVE_POOL = pool
        return pool


def shutdown_explicit_role_pool(*, kill: bool = False) -> None:
    global _ACTIVE_POOL
    with _POOL_LOCK:
        if _ACTIVE_POOL is not None:
            _ACTIVE_POOL.shutdown(kill=kill)
            _ACTIVE_POOL = None


def map_with_explicit_role_pool(
    n_workers: int,
    fn: Callable[..., Any],
    args_list: Sequence[Sequence[Any]],
) -> List[Any]:
    pool = ensure_explicit_role_pool(n_workers)
    return pool.map(fn, args_list)


class SearchSubprocessHandle:
    """Thin wrapper so GUI cancel code can treat Popen like mp.Process."""

    def __init__(self, proc: subprocess.Popen, kwargs_path: str):
        self._proc = proc
        self.kwargs_path = kwargs_path
        self.pid = proc.pid
        self._returncode: Optional[int] = None

    def is_alive(self) -> bool:
        code = self._proc.poll()
        if code is not None:
            self._returncode = code
        return code is None

    def join(self, timeout: Optional[float] = None) -> None:
        try:
            self._returncode = self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = self._proc.poll()
            if code is not None:
                self._returncode = code

    def terminate(self) -> None:
        try:
            self._proc.terminate()
        except Exception:
            pass

    def kill(self) -> None:
        try:
            self._proc.kill()
        except Exception:
            pass

    @property
    def exitcode(self) -> Optional[int]:
        if self._returncode is not None:
            return self._returncode
        code = self._proc.poll()
        if code is not None:
            self._returncode = code
        return code


def start_search_subprocess(
    mode: str,
    search_kwargs: dict,
    result_path: str,
    *,
    run_id: str = '',
) -> SearchSubprocessHandle:
    """
    Launch search via ``QUADML_ROLE=search`` (no multiprocessing.Process).
    """
    import tempfile

    folder = os.path.dirname(result_path) or tempfile.gettempdir()
    os.makedirs(folder, exist_ok=True)
    kwargs_path = os.path.join(
        folder,
        f'.quadml_search_kwargs_{os.getpid()}_{secrets.token_hex(4)}.pkl',
    )
    payload = dict(search_kwargs or {})
    rid = str(run_id or payload.get('_quadml_search_run_id') or secrets.token_hex(8))
    payload['_quadml_search_run_id'] = rid
    output_folder = str(payload.get('output_folder') or folder)
    try:
        from shared.app.quadml_logging import make_config_id
        config_id = make_config_id(output_folder, mode=str(mode))
    except Exception:
        config_id = secrets.token_hex(6)
    payload['_quadml_config_id'] = config_id
    with open(kwargs_path, 'wb') as fh:
        fh.write(_dumps(payload))

    env = headless_child_env(role='search')
    env['QUADML_SEARCH_MODE'] = str(mode)
    env['QUADML_SEARCH_KWARGS_PATH'] = kwargs_path
    env['QUADML_SEARCH_RESULT_PATH'] = result_path
    env['QUADML_SEARCH_RUN_ID'] = rid
    env['QUADML_CONFIG_ID'] = config_id

    cmd = worker_launch_command()
    proc = subprocess.Popen(
        cmd,
        env=env,
        **hidden_popen_kwargs(),
    )
    print(f'[PARALLEL] Explicit-role search child started (pid={proc.pid})')
    handle = SearchSubprocessHandle(proc, kwargs_path)
    handle.run_id = rid  # type: ignore[attr-defined]
    return handle
