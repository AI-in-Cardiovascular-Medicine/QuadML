# -*- coding: utf-8 -*-
"""Process-wide loguru setup for QuadML (GUI, search, and workers).

One rotated file sink per process. Records include run_id and config_id from
environment (set by the search child). Stdio redirects in quadml_entry /
worker_entry / worker_main stay in place for windowed builds.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
from typing import Optional

QUADML_SEARCH_RUN_ID_ENV = 'QUADML_SEARCH_RUN_ID'
QUADML_CONFIG_ID_ENV = 'QUADML_CONFIG_ID'
QUADML_LOG_PATH_ENV = 'QUADML_LOG_PATH'

RUN_LOG_FILENAME = 'quadml_run.log'

_CONFIGURED = False
_SINK_ID: Optional[int] = None
_LOG_PATH: Optional[str] = None

_LOG_FORMAT = (
    '{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | '
    'run={extra[run_id]} config={extra[config_id]} | '
    '{name}:{function}:{line} - {message}'
)


def _logs_dir() -> str:
    try:
        from shared.app.mac_modifications import quadml_logs_dir
        return quadml_logs_dir()
    except Exception:
        return os.getcwd()


def make_config_id(output_folder: str = '', mode: str = '') -> str:
    """Short stable id from mode + output folder (configuration identity)."""
    raw = f'{mode}|{os.path.abspath(output_folder or "")}'
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]


def set_logging_context(
    *,
    run_id: Optional[str] = None,
    config_id: Optional[str] = None,
) -> None:
    """Publish run/config ids for this process (and child env inheritance)."""
    if run_id is not None:
        value = str(run_id).strip() or '-'
        os.environ[QUADML_SEARCH_RUN_ID_ENV] = value
    if config_id is not None:
        value = str(config_id).strip() or '-'
        os.environ[QUADML_CONFIG_ID_ENV] = value


def _patch_record(record) -> None:
    # Always prefer process env so set_logging_context() applies after configure().
    record['extra']['run_id'] = os.environ.get(QUADML_SEARCH_RUN_ID_ENV) or '-'
    record['extra']['config_id'] = os.environ.get(QUADML_CONFIG_ID_ENV) or '-'


def current_log_path() -> Optional[str]:
    """Path of the active rotated log file for this process, if configured."""
    if _LOG_PATH:
        return _LOG_PATH
    env_path = os.environ.get(QUADML_LOG_PATH_ENV)
    return env_path if env_path else None


def configure_quadml_logging(
    role: Optional[str] = None,
    *,
    enqueue: bool = False,
) -> Optional[str]:
    """
    Attach exactly one rotated loguru sink for this process.

    Safe to call multiple times; later calls are no-ops. Returns the log path.
    """
    global _CONFIGURED, _SINK_ID, _LOG_PATH
    if _CONFIGURED and _LOG_PATH:
        return _LOG_PATH

    role_name = (
        (role or os.environ.get('QUADML_ROLE') or 'gui').strip().lower() or 'gui'
    )
    path = os.path.join(_logs_dir(), f'quadml_{role_name}_{os.getpid()}.log')

    try:
        from loguru import logger
    except ImportError:
        _CONFIGURED = True
        _LOG_PATH = path
        os.environ[QUADML_LOG_PATH_ENV] = path
        return path

    try:
        logger.configure(extra={'run_id': '-', 'config_id': '-'}, patcher=_patch_record)
        sink_id = logger.add(
            path,
            rotation='10 MB',
            retention=10,
            level='INFO',
            enqueue=enqueue,
            encoding='utf-8',
            format=_LOG_FORMAT,
        )
        _SINK_ID = sink_id
        _LOG_PATH = path
        os.environ[QUADML_LOG_PATH_ENV] = path
        _CONFIGURED = True
        logger.info(
            'QuadML logging configured (role={} pid={} python={})',
            role_name,
            os.getpid(),
            sys.executable,
        )
        return path
    except Exception:
        _CONFIGURED = True
        _LOG_PATH = path
        os.environ.setdefault(QUADML_LOG_PATH_ENV, path)
        return path


def copy_run_log_to_output(output_folder: str) -> Optional[str]:
    """Copy this process log into the run folder as ``quadml_run.log``."""
    if not output_folder:
        return None
    try:
        from loguru import logger
        logger.complete()
    except Exception:
        pass
    src = current_log_path()
    if not src or not os.path.isfile(src):
        return None
    try:
        os.makedirs(output_folder, exist_ok=True)
        dest = os.path.join(output_folder, RUN_LOG_FILENAME)
        shutil.copy2(src, dest)
        logs_dir = os.path.dirname(os.path.abspath(src))
        with open(dest, 'a', encoding='utf-8') as handle:
            handle.write('\n--- QuadML log locations ---\n')
            handle.write(f'process_log: {os.path.abspath(src)}\n')
            handle.write(f'logs_dir: {logs_dir}\n')
            handle.write(f'run_log_copy: {os.path.abspath(dest)}\n')
        return dest
    except OSError:
        return None


def reset_quadml_logging_for_tests() -> None:
    """Remove the process sink (tests only)."""
    global _CONFIGURED, _SINK_ID, _LOG_PATH
    try:
        from loguru import logger
        if _SINK_ID is not None:
            logger.remove(_SINK_ID)
        logger.complete()
    except Exception:
        pass
    _CONFIGURED = False
    _SINK_ID = None
    _LOG_PATH = None
