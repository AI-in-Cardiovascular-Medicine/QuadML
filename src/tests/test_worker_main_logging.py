# -*- coding: utf-8 -*-
"""Frozen QuadML_Worker must log to disk (not StringIO)."""
from __future__ import annotations

import os
import sys
import tempfile


def test_configure_worker_runtime_frozen_redirects_stdio_to_log_file(monkeypatch):
    import worker_main

    prev_out, prev_err = sys.stdout, sys.stderr
    prev_hook = sys.excepthook
    tmp = tempfile.mkdtemp()
    log_fh = None
    try:
        monkeypatch.setenv('LOCALAPPDATA', tmp)
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
        monkeypatch.setattr(sys, 'stdout', None)
        monkeypatch.setattr(sys, 'stderr', None)

        worker_main._configure_worker_runtime()

        assert sys.stdout is not None
        assert sys.stderr is not None
        assert getattr(sys.stdout, 'name', None)
        log_path = sys.stdout.name
        assert log_path.endswith('.log')
        assert 'quadml_worker_' in os.path.basename(log_path)
        assert os.path.isfile(log_path)

        header = open(log_path, encoding='utf-8').read()
        assert 'QuadML_Worker pid=' in header

        sys.stderr.write('survshap-worker-probe\n')
        sys.stderr.flush()
        log_fh = sys.stderr
        # Close before re-read on Windows (file lock / share mode).
        sys.stdout = prev_out
        sys.stderr = prev_err
        sys.excepthook = prev_hook
        try:
            log_fh.close()
        except Exception:
            pass
        log_fh = None

        body = open(log_path, encoding='utf-8').read()
        assert 'survshap-worker-probe' in body
    finally:
        sys.stdout = prev_out
        sys.stderr = prev_err
        sys.excepthook = prev_hook
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
        # Best-effort cleanup (ignore locks).
        try:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass


def test_open_worker_log_writes_header(monkeypatch):
    import worker_main

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv('LOCALAPPDATA', tmp)
        fh = worker_main._open_worker_log()
        path = getattr(fh, 'name', None)
        try:
            assert path and os.path.isfile(path)
            body = open(path, encoding='utf-8').read()
            assert 'QuadML_Worker pid=' in body
        finally:
            try:
                fh.close()
            except Exception:
                pass


def test_frozen_c_helper_detects_loky_resource_tracker():
    import worker_main

    argv = [
        'QuadML_Worker.exe',
        '-B',
        '-S',
        '-I',
        '-c',
        'from joblib.externals.loky.backend.resource_tracker import main; main(10196, False)',
    ]
    cmd = worker_main._frozen_c_helper_command(argv)
    assert cmd is not None
    assert 'loky.backend.resource_tracker' in cmd
    assert worker_main._is_frozen_c_helper_command(cmd)
    assert worker_main._frozen_c_helper_command(['QuadML_Worker.exe']) is None
    assert not worker_main._is_frozen_c_helper_command('print(123)')


def test_worker_main_source_runs_c_helper_before_freeze_support():
    """SurvSHAP Prepare needs loky resource_tracker -c divert in Worker entry."""
    path = os.path.join(os.path.dirname(__file__), '..', 'worker_main.py')
    text = open(path, encoding='utf-8').read()
    assert '_maybe_run_frozen_c_helper' in text
    assert 'joblib.externals.loky.backend.resource_tracker' in text
    # Entry order: -c helper, then runtime config, then fork child, then freeze_support
    main_i = text.index('if __name__ == \'__main__\':')
    helper_i = text.index('if _maybe_run_frozen_c_helper()', main_i)
    runtime_i = text.index('_configure_worker_runtime()', main_i)
    fork_i = text.index('if _maybe_run_loky_frozen_child()', main_i)
    freeze_i = text.index('multiprocessing.freeze_support()', main_i)
    assert helper_i < runtime_i < fork_i < freeze_i
