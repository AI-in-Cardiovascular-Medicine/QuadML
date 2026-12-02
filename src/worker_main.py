# -*- coding: utf-8 -*-
"""
Qt-free entry point for QuadML parallel workers. Must not load PyQt5.

Packaged as ``QuadML_Worker.exe`` next to ``QuadML.exe``. Via
``multiprocessing.set_executable`` and loky's ``_python_exe``, spawn relaunches
this binary instead of the GUI, so workers never open ``QApplication``.

Frozen SurvSHAP / loky children are windowed, so stdio goes to the QuadML logs
dir (``shared.app.mac_modifications.quadml_logs_dir``: Application Support on macOS,
``%LOCALAPPDATA%\\QuadML\\logs`` on Windows) to keep Prepare Explainer crashes
visible. Also runs loky's ``resource_tracker`` ``-c`` helper, which PyInstaller
``freeze_support`` does not handle; otherwise workers die with TerminatedWorkerError.
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import traceback
from typing import Optional, Sequence, TextIO, Tuple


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


def _worker_log_dir() -> str:
    """Same log root as ``quadml_entry`` (via shared.app.mac_modifications)."""
    try:
        from shared.app.mac_modifications import quadml_logs_dir
        return quadml_logs_dir()
    except Exception:
        return os.getcwd()


def _open_worker_log() -> TextIO:
    """Append-mode UTF-8 log for this Worker process (one file per PID)."""
    path = os.path.join(_worker_log_dir(), f'quadml_worker_{os.getpid()}.log')
    try:
        fh = open(path, 'a', encoding='utf-8', buffering=1)
    except OSError:
        import io
        return io.StringIO()
    try:
        fh.write(
            f'--- QuadML_Worker pid={os.getpid()} argv={list(sys.argv)!r} ---\n'
        )
        fh.flush()
    except Exception:
        pass
    return fh


def _install_worker_excepthook(log_fh: TextIO) -> None:
    """Ensure uncaught exceptions land in the Worker log file."""
    previous = sys.excepthook

    def _hook(exc_type, exc, tb):
        try:
            log_fh.write(''.join(traceback.format_exception(exc_type, exc, tb)))
            log_fh.flush()
        except Exception:
            pass
        try:
            previous(exc_type, exc, tb)
        except Exception:
            pass

    sys.excepthook = _hook


def _configure_worker_runtime() -> None:
    """Minimal frozen runtime: writable cwd + log file streams (no Qt)."""
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    try:
        import matplotlib
        matplotlib.use('Agg', force=True)
    except Exception:
        pass
    try:
        from shared.app.quadml_logging import configure_quadml_logging
        configure_quadml_logging(role='worker')
    except Exception:
        pass
    if not getattr(sys, 'frozen', False):
        return

    os.environ.setdefault('TQDM_DISABLE', '1')
    # Honor planned BLAS cap from parent; default to 1 if unset.
    try:
        from shared.search.parallel_config import (
            QUADML_BLAS_THREADS_ENV,
            apply_blas_thread_limits,
        )
        raw = os.environ.get(QUADML_BLAS_THREADS_ENV) or os.environ.get('OMP_NUM_THREADS') or '1'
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
    _ensure_stdio_unicode_safe()

    # Windowed Worker.exe has stdout/stderr=None; never use StringIO here, because
    # SurvSHAP loky crashes must be inspectable on disk before the next rebuild.
    need_out = sys.stdout is None or not hasattr(sys.stdout, 'write')
    need_err = sys.stderr is None or not hasattr(sys.stderr, 'write')
    if need_out or need_err:
        log_fh = _open_worker_log()
        if need_out:
            sys.stdout = log_fh
        if need_err:
            sys.stderr = log_fh
        _install_worker_excepthook(log_fh)
        try:
            import faulthandler
            faulthandler.enable(file=log_fh, all_threads=True)
        except Exception:
            pass

    try:
        from shared.app.app_paths import ensure_pycox_writable_data_dir, quadml_user_data_dir
        ensure_pycox_writable_data_dir()
        os.chdir(quadml_user_data_dir())
    except Exception:
        pass


def parse_loky_frozen_fork_argv(
    argv: Sequence[str],
) -> Optional[Tuple[int, Optional[int]]]:
    """
    Parse QuadML / stock loky frozen Windows child argv.

    Accepts ``--multiprocessing-fork <pipe_handle> <parent_pid>`` (QuadML patched)
    and ``--multiprocessing-fork <pipe_handle>`` (stock loky; broken on Win).
    Stdlib / PyInstaller ``name=value`` forms return None (freeze_support).
    """
    if len(argv) < 3 or argv[1] != '--multiprocessing-fork':
        return None
    # Stdlib / PyInstaller kwargs form: leave for freeze_support().
    if '=' in str(argv[2]):
        return None
    try:
        pipe_handle = int(argv[2])
    except (TypeError, ValueError):
        return None
    parent_pid: Optional[int] = None
    if len(argv) >= 4 and '=' not in str(argv[3]):
        try:
            parent_pid = int(argv[3])
        except (TypeError, ValueError):
            parent_pid = None
    return pipe_handle, parent_pid


def _frozen_c_helper_command(argv: Sequence[str]) -> Optional[str]:
    """
    Return the ``-c`` payload when this process is a spawn helper.

    Loky SurvSHAP workers need ``joblib.externals.loky.backend.resource_tracker``.
    PyInstaller's ``freeze_support`` only recognizes stdlib
    ``multiprocessing.resource_tracker``, so those helpers otherwise exit
    immediately and loky workers die with TerminatedWorkerError.
    """
    try:
        idx = list(argv).index('-c')
    except ValueError:
        return None
    if idx + 1 >= len(argv):
        return None
    return str(argv[idx + 1])


_FROZEN_C_HELPER_MARKERS = (
    'joblib.externals.loky.backend.resource_tracker',
    'multiprocessing.resource_tracker',
    'multiprocessing.forkserver',
    'loky.backend.resource_tracker',
)


def _is_frozen_c_helper_command(command: str) -> bool:
    return any(marker in command for marker in _FROZEN_C_HELPER_MARKERS)


def _maybe_run_frozen_c_helper() -> bool:
    """
    Run loky/stdlib ``-c`` helpers that PyInstaller ``freeze_support`` misses.

    Returns True when this process was a helper and has already exited via
    ``SystemExit`` / completed the helper (caller should exit).
    """
    if not getattr(sys, 'frozen', False):
        return False
    command = _frozen_c_helper_command(sys.argv)
    if not command or not _is_frozen_c_helper_command(command):
        return False
    try:
        sys.stderr.write(
            f'QuadML_Worker: running frozen -c helper: {command[:160]}...\n'
        )
        sys.stderr.flush()
    except Exception:
        pass
    try:
        exec(command)  # noqa: S102 (intentional spawn-helper bootstrap)
    except SystemExit:
        raise
    except BaseException:
        try:
            sys.stderr.write(
                'QuadML_Worker: frozen -c helper failed:\n'
                + traceback.format_exc()
            )
            sys.stderr.flush()
        except Exception:
            pass
        raise
    return True


def _maybe_run_loky_frozen_child() -> bool:
    """
    Bootstrap a loky worker when launched as a frozen child.

    Expects ``<exe> --multiprocessing-fork <pipe_handle> <parent_pid>``.
    ``parent_pid`` is needed because loky uses ``bInheritHandles=False``, so the
    pipe must be ``DuplicateHandle``'d from the parent (else ``WinError 6``).
    """
    if not getattr(sys, 'frozen', False):
        return False
    parsed = parse_loky_frozen_fork_argv(sys.argv)
    if parsed is None:
        return False
    pipe_handle, parent_pid = parsed
    from joblib.externals.loky.backend.popen_loky_win32 import main as loky_main

    if parent_pid is None:
        # Stock loky frozen argv: cannot duplicate the non-inherited pipe.
        sys.stderr.write(
            'QuadML_Worker: loky spawn missing parent_pid '
            '(rebuild with patched parallel_config; WinError 6 otherwise).\n'
        )
        raise SystemExit(1)
    try:
        sys.stderr.write(
            f'QuadML_Worker: loky child pipe={pipe_handle} parent_pid={parent_pid}\n'
        )
        sys.stderr.flush()
    except Exception:
        pass
    try:
        loky_main(pipe_handle=pipe_handle, parent_pid=parent_pid)
    except SystemExit:
        raise
    except BaseException:
        try:
            sys.stderr.write(
                'QuadML_Worker: loky child failed:\n'
                + traceback.format_exc()
            )
            sys.stderr.flush()
        except Exception:
            pass
        raise
    return True


_LOKY_POSIX_CHILD_MODULE = 'joblib.externals.loky.backend.popen_loky_posix'


def is_loky_frozen_posix_argv(argv: Sequence[str]) -> bool:
    """True for loky's POSIX child command: ``<exe> -m popen_loky_posix --pipe <fd> ...``."""
    return len(argv) >= 3 and list(argv[1:3]) == ['-m', _LOKY_POSIX_CHILD_MODULE]


def _maybe_run_loky_frozen_posix_child() -> bool:
    """
    Run a loky worker on frozen macOS/Linux.

    loky starts POSIX children as ``sys.executable -m <module> --pipe <fd>``;
    a frozen binary ignores ``-m``, so run that module as ``__main__`` here.
    """
    if not getattr(sys, 'frozen', False) or sys.platform == 'win32':
        return False
    if not is_loky_frozen_posix_argv(sys.argv):
        return False
    import runpy

    sys.argv = [sys.argv[0]] + list(sys.argv[3:])
    runpy.run_module(_LOKY_POSIX_CHILD_MODULE, run_name='__main__', alter_sys=True)
    return True


def main() -> int:
    """
    Direct launch of the worker binary (not a multiprocessing child).

    Multiprocessing / loky children are handled above and never reach here.
    """
    # Intentionally no GUI and no search orchestration here.
    return 0


if __name__ == '__main__':
    # Before shap / matplotlib load (see shared.app.ipython_guard).
    try:
        from shared.app.ipython_guard import block_empty_ipython_package
        block_empty_ipython_package()
    except Exception:
        pass
    # Env / cwd before any child bootstrap so workers share the same setup.
    if _maybe_run_frozen_c_helper():
        raise SystemExit(0)
    _configure_worker_runtime()
    if _maybe_run_loky_frozen_child():
        raise SystemExit(0)
    if _maybe_run_loky_frozen_posix_child():
        raise SystemExit(0)
    # Loky resource_tracker uses ``-c`` with joblib's module path; PyInstaller
    # freeze_support does not recognize it (SurvSHAP Prepare Explainer).
    if _maybe_run_frozen_c_helper():
        raise SystemExit(0)
    # Stdlib spawn / name=value fork (PyInstaller-aware freeze_support).
    multiprocessing.freeze_support()
    if multiprocessing.current_process().name == 'MainProcess':
        raise SystemExit(main())
