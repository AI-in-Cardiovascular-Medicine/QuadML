# -*- coding: utf-8 -*-
"""Frozen ``-c`` resource_tracker helpers must run before any logging setup.

On macOS, if the frozen app configures loguru (enqueue, then multiprocessing
lock, then resource_tracker.register, then spawn tracker) *before* executing the
tracker command, every tracker spawns another tracker (about 900 processes).
"""
from __future__ import annotations

import inspect
import os
import sys
import tempfile


def _helper_argv(marker_path: str) -> list:
    # Contains the stdlib marker but does not run the real tracker loop.
    cmd = (
        "import multiprocessing.resource_tracker; "
        f"open({marker_path!r}, 'w').write('ran')"
    )
    return ['QuadML', '-B', '-S', '-I', '-c', cmd]


def test_quadml_entry_runs_c_helper_without_logging_or_matplotlib(monkeypatch):
    import quadml_entry as entry
    import shared.app.quadml_logging as ql
    import multiprocessing.util as mp_util

    calls = []
    monkeypatch.setattr(ql, 'configure_quadml_logging',
                        lambda *a, **k: calls.append('logging'))
    monkeypatch.setattr(entry, '_force_agg_backend',
                        lambda: calls.append('matplotlib'))
    monkeypatch.setattr(mp_util, 'spawnv_passfds',
                        lambda *a, **k: calls.append('spawn'))
    monkeypatch.setattr(sys, 'frozen', True, raising=False)

    with tempfile.TemporaryDirectory() as tmp:
        marker = os.path.join(tmp, 'ran.txt')
        monkeypatch.setattr(sys, 'argv', _helper_argv(marker))
        assert entry.main() == 0
        assert os.path.isfile(marker)
    assert calls == []


def test_configure_quadml_logging_defaults_to_no_multiprocessing_lock():
    from shared.app.quadml_logging import configure_quadml_logging

    params = inspect.signature(configure_quadml_logging).parameters
    assert params['enqueue'].default is False


def test_worker_main_c_helper_runs_before_runtime_setup(monkeypatch):
    import worker_main

    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(worker_main, '_configure_worker_runtime',
                        lambda: (_ for _ in ()).throw(AssertionError('runtime before helper')))
    with tempfile.TemporaryDirectory() as tmp:
        marker = os.path.join(tmp, 'ran.txt')
        monkeypatch.setattr(sys, 'argv', _helper_argv(marker))
        assert worker_main._maybe_run_frozen_c_helper() is True
        assert os.path.isfile(marker)


def test_hidden_popen_kwargs_closes_fds_on_posix():
    from shared.search.outer_pool import hidden_popen_kwargs

    kwargs = hidden_popen_kwargs()
    if os.name != 'nt':
        assert kwargs['close_fds'] is True
