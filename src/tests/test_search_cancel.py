# -*- coding: utf-8 -*-
"""Tests for immediate Stop Procedure cancel signalling."""
import os
import time

from shared.search.resource_monitor import ResourceMonitor, PSUTIL_AVAILABLE
from shared.search.search_progress import (
    clear_search_cancel,
    is_search_cancelled,
    request_search_cancel,
    run_combination_with_progress,
)


def _sleepy_child():
    time.sleep(30)


def test_request_search_cancel_creates_flag(tmp_path):
    folder = str(tmp_path)
    assert not is_search_cancelled(folder)
    request_search_cancel(folder)
    assert is_search_cancelled(folder)
    clear_search_cancel(folder)
    assert not is_search_cancelled(folder)


def test_run_combination_skips_when_cancelled(tmp_path):
    folder = str(tmp_path)
    request_search_cancel(folder)

    class _Obj:
        output_folder = folder

    called = {'n': 0}

    def _run(*_args):
        called['n'] += 1
        return {'ok': True}

    combo = ('mean', 'SimpleImputer', 'StandardScaler', 'PCA', 'KMeans', object())
    result = run_combination_with_progress(_Obj(), 'clustering', combo, _run)
    assert result is None
    assert called['n'] == 0
    assert os.path.isfile(os.path.join(folder, 'search_cancel.flag'))


def test_kill_process_tree_stops_child():
    if not PSUTIL_AVAILABLE:
        return
    import multiprocessing as mp

    ctx = mp.get_context('spawn')
    proc = ctx.Process(target=_sleepy_child, daemon=True)
    proc.start()
    assert proc.pid is not None
    time.sleep(0.3)
    ResourceMonitor.kill_process_tree(proc.pid)
    proc.join(2)
    # kill_process_tree reaps the child itself, so multiprocessing's is_alive() can
    # stay True on POSIX; check the OS process instead.
    assert _process_gone(proc.pid)


def _process_gone(pid):
    import psutil

    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
