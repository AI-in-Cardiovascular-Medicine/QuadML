"""
Thin QuadML process entry; must not load PyQt5 at import time.

``QUADML_ROLE`` picks the role before any GUI import: ``worker`` (outer combo
IPC pool client), ``search`` (ML search child, no QApplication), else the GUI
via ``main_window.main()``. Frozen SurvSHAP ``loky`` children that relaunch this same ``QuadML.exe``
(``--multiprocessing-fork`` on Windows, ``-m popen_loky_posix`` on macOS/Linux,
``resource_tracker -c``) are handled via ``worker_main`` first.

PyInstaller should use this as the ``QuadML.exe`` Analysis script so frozen
relaunches never import Qt before the role check.
"""
from __future__ import annotations

import os
import sys

# Ensure src is importable when launched as ``python quadml_entry.py``.
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


QUADML_ROLE_ENV = 'QUADML_ROLE'


def _ensure_stdio_unicode_safe() -> None:
    """Avoid Windows cp1252 ``print()`` crashes on characters like >=, dashes, etc."""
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


def _fix_stdio_early() -> None:
    """
    Windowed PyInstaller builds set stdout/stderr to None; any library write
    then crashes the child silently. Redirect to a log file before imports.
    """
    _ensure_stdio_unicode_safe()
    if sys.stdout is not None and sys.stderr is not None:
        if hasattr(sys.stdout, 'write') and hasattr(sys.stderr, 'write'):
            return
    try:
        from shared.app.mac_modifications import quadml_logs_dir
        log_dir = quadml_logs_dir()
    except Exception:
        log_dir = os.getcwd()
    role = (os.environ.get(QUADML_ROLE_ENV) or 'gui').strip().lower() or 'gui'
    path = os.path.join(log_dir, f'quadml_{role}_{os.getpid()}.log')
    try:
        fh = open(path, 'a', encoding='utf-8', buffering=1)
    except OSError:
        import io
        fh = io.StringIO()
    if sys.stdout is None or not hasattr(sys.stdout, 'write'):
        sys.stdout = fh
    if sys.stderr is None or not hasattr(sys.stderr, 'write'):
        sys.stderr = fh
    os.environ.setdefault('TQDM_DISABLE', '1')


def _force_agg_backend() -> None:
    """Search/worker children must not inherit the GUI Qt matplotlib backend."""
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    try:
        import matplotlib
        matplotlib.use('Agg', force=True)
    except Exception:
        pass


def _is_frozen_loky_helper_argv(argv=None) -> bool:
    """True when this process is a SurvSHAP/loky fork or resource_tracker helper."""
    if not getattr(sys, 'frozen', False):
        return False
    try:
        from worker_main import (
            _frozen_c_helper_command,
            _is_frozen_c_helper_command,
            is_loky_frozen_posix_argv,
            parse_loky_frozen_fork_argv,
        )
    except Exception:
        return False
    args = list(sys.argv if argv is None else argv)
    if parse_loky_frozen_fork_argv(args) is not None:
        return True
    if is_loky_frozen_posix_argv(args):
        return True
    command = _frozen_c_helper_command(args)
    return bool(command and _is_frozen_c_helper_command(command))


def _run_frozen_loky_helpers() -> bool:
    """
    Bootstrap SurvSHAP loky children relaunched as ``QuadML.exe``.

    Returns True when this process was a helper and should exit.
    """
    from worker_main import (
        _maybe_run_frozen_c_helper,
        _maybe_run_loky_frozen_child,
        _maybe_run_loky_frozen_posix_child,
    )

    if _maybe_run_loky_frozen_child():
        return True
    if _maybe_run_loky_frozen_posix_child():
        return True
    if _maybe_run_frozen_c_helper():
        return True
    return False


def _block_empty_ipython_package() -> None:
    """See shared.app.ipython_guard; must run before shap / matplotlib load."""
    try:
        from shared.app.ipython_guard import block_empty_ipython_package
        block_empty_ipython_package()
    except Exception:
        pass


def main() -> int:
    _block_empty_ipython_package()
    # SurvSHAP frozen loky relaunches QuadML.exe (not Worker.exe). Detect before
    # GUI / role dispatch so helpers never open QApplication.
    loky_helper = _is_frozen_loky_helper_argv()
    if loky_helper:
        os.environ.setdefault(QUADML_ROLE_ENV, 'survshap_loky')
        os.environ['MPLBACKEND'] = 'Agg'
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        # _force_agg_backend()

    _fix_stdio_early()

    # try:
    #     from shared.app.quadml_logging import configure_quadml_logging
    #     role_hint = (os.environ.get(QUADML_ROLE_ENV) or 'gui').strip().lower() or 'gui'
    #     if loky_helper:
    #         role_hint = 'survshap_loky'
    #     configure_quadml_logging(role=role_hint)
    # except Exception:
    #     pass

    if loky_helper and _run_frozen_loky_helpers():
        return 0
    
    try:
        from shared.app.quadml_logging import configure_quadml_logging
        role_hint = (os.environ.get(QUADML_ROLE_ENV) or 'gui').strip().lower() or 'gui'
        if loky_helper:
            role_hint = 'survshap_loky'
        configure_quadml_logging(role=role_hint)
    except Exception:
        pass
    
    import multiprocessing
    multiprocessing.freeze_support()
    if multiprocessing.current_process().name != 'MainProcess':
        return 0

    role = (os.environ.get(QUADML_ROLE_ENV) or '').strip().lower()

    if role == 'worker':
        _force_agg_backend()
        from shared.search.worker_entry import run_worker
        return int(run_worker() or 0)

    if role == 'search':
        _force_agg_backend()
        from shared.search.worker_entry import run_search_role
        return int(run_search_role() or 0)

    # SurvSHAP loky helper role should never reach the GUI.
    if role == 'survshap_loky':
        return 0

    # Real GUI process only.
    from main_window import main as gui_main
    gui_main()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
