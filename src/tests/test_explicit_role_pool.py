# -*- coding: utf-8 -*-
"""Tests for the explicit-role outer pool."""
from __future__ import annotations

import os

import pytest


def test_use_explicit_role_outer_pool_env_override(monkeypatch):
    from shared.search import outer_pool as op

    monkeypatch.setenv('QUADML_EXPLICIT_ROLE_POOL', '1')
    monkeypatch.setattr(op.sys, 'frozen', False, raising=False)
    assert op.use_explicit_role_outer_pool() is True

    monkeypatch.setenv('QUADML_EXPLICIT_ROLE_POOL', '0')
    monkeypatch.setattr(op.sys, 'frozen', True, raising=False)
    assert op.use_explicit_role_outer_pool() is False


def test_worker_launch_command_includes_entry_in_source():
    from shared.search.outer_pool import worker_launch_command

    cmd = worker_launch_command()
    assert len(cmd) >= 2
    assert cmd[0]
    assert cmd[-1].endswith('quadml_entry.py')


def test_explicit_role_pool_map_roundtrip(monkeypatch):
    """Spawn real worker processes via quadml_entry (source path)."""
    from shared.search.outer_pool import (
        ExplicitRolePool,
        shutdown_explicit_role_pool,
    )

    monkeypatch.setenv('QUADML_EXPLICIT_ROLE_POOL', '1')
    shutdown_explicit_role_pool(kill=True)

    def _add(a, b):
        return a + b

    pool = ExplicitRolePool(2)
    try:
        pool.start()
        out = pool.map(_add, [(1, 2), (10, 5), (7, 8)])
        assert out == [3, 15, 15]
    finally:
        pool.shutdown(kill=True)
        shutdown_explicit_role_pool(kill=True)


def test_quadml_entry_has_no_pyqt_at_module_level():
    """Entry module must not import PyQt5 when loaded for role dispatch."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, 'quadml_entry.py')
    text = open(path, encoding='utf-8').read()
    head = text.split('from main_window')[0]
    assert 'import PyQt5' not in head
    assert 'from PyQt5' not in head
    assert 'QUADML_ROLE' in text
    assert 'multiprocessing.freeze_support' in head
    assert "os.environ['MPLBACKEND'] = 'Agg'" in head
    # Option 2: SurvSHAP loky helpers must be handled before GUI import.
    assert '_is_frozen_loky_helper_argv' in head
    assert '_run_frozen_loky_helpers' in head
    assert '_maybe_run_loky_frozen_child' in head
    assert '_maybe_run_frozen_c_helper' in head
    assert "setdefault(QUADML_ROLE_ENV, 'survshap_loky')" in head


def test_quadml_entry_detects_frozen_loky_fork_argv(monkeypatch):
    import quadml_entry as entry

    monkeypatch.setattr(entry.sys, 'frozen', True, raising=False)
    argv = [r'C:\App\QuadML.exe', '--multiprocessing-fork', '10', '20']
    assert entry._is_frozen_loky_helper_argv(argv) is True


def test_quadml_entry_detects_frozen_resource_tracker_argv(monkeypatch):
    import quadml_entry as entry

    monkeypatch.setattr(entry.sys, 'frozen', True, raising=False)
    argv = [r'C:\App\QuadML.exe', '-c', 'from joblib.externals.loky.backend.resource_tracker import main; main(8, False)']
    assert entry._is_frozen_loky_helper_argv(argv) is True


def test_headless_child_env_overrides_gui_matplotlib_backend(monkeypatch):
    from shared.search.outer_pool import headless_child_env

    monkeypatch.setenv('MPLBACKEND', 'Qt5Agg')
    monkeypatch.setenv('QT_QPA_PLATFORM', 'windows')
    env = headless_child_env(role='search')
    assert env['QUADML_ROLE'] == 'search'
    assert env['MPLBACKEND'] == 'Agg'
    assert env['QT_QPA_PLATFORM'] == 'offscreen'


def test_hidden_popen_kwargs_hides_windows_console():
    from shared.search.outer_pool import CREATE_NO_WINDOW, hidden_popen_kwargs

    kwargs = hidden_popen_kwargs()
    assert kwargs['stdin'] is not None
    if os.name == 'nt':
        assert kwargs['creationflags'] == CREATE_NO_WINDOW
        assert 'startupinfo' in kwargs
