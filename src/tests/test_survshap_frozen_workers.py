# -*- coding: utf-8 -*-
"""SurvSHAP(t) keeps its loky workers in source, frozen Windows and frozen Linux
runs, and runs serially in frozen macOS builds."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import survshap_explainer as se  # noqa: E402


def _requested_jobs(monkeypatch, frozen, platform):
    seen = {}

    class SpyParallel:
        def __init__(self, n_jobs=None, **kwargs):
            seen['n_jobs'] = n_jobs

        def __call__(self, tasks):
            return [fn(*a, **k) for fn, a, k in tasks]

    monkeypatch.setattr(joblib, 'Parallel', SpyParallel)
    if frozen:
        monkeypatch.setattr(sys, 'frozen', True, raising=False)
    else:
        monkeypatch.delattr(sys, 'frozen', raising=False)
    monkeypatch.setattr(sys, 'platform', platform)
    fake = SimpleNamespace(n_jobs=6, _explain_single_isolated=lambda obs, cols, pid: pid)
    x = pd.DataFrame({'a': [1.0, 2.0, 3.0]}, index=['p1', 'p2', 'p3'])
    out = list(se.SurvivalSHAPExplainer._iter_parallel_results(fake, x))
    assert out == ['p1', 'p2', 'p3']
    return seen['n_jobs']


@pytest.mark.parametrize('frozen, platform, expected', [
    (False, 'linux', 6),     # source: parallel
    (True, 'win32', 6),      # frozen Windows: parallel (existing loky setup)
    (True, 'darwin', 1),     # frozen macOS: serial
    (True, 'linux', 6),      # frozen Linux: parallel (popen_loky_posix dispatch)
])
def test_survshap_workers_by_platform(monkeypatch, frozen, platform, expected):
    assert _requested_jobs(monkeypatch, frozen, platform) == expected


def test_loky_posix_child_argv_detected():
    from worker_main import is_loky_frozen_posix_argv

    mod = 'joblib.externals.loky.backend.popen_loky_posix'
    assert is_loky_frozen_posix_argv(['QuadML', '-m', mod, '--process-name', 'w', '--pipe', '7'])
    assert not is_loky_frozen_posix_argv(['QuadML'])
    assert not is_loky_frozen_posix_argv(['QuadML', '-m', 'other.module'])
    assert not is_loky_frozen_posix_argv(['QuadML', '--multiprocessing-fork', '5', '1'])
    assert not is_loky_frozen_posix_argv(['QuadML', '-c', 'print(1)'])


def test_loky_posix_child_not_run_in_source(monkeypatch):
    import worker_main

    monkeypatch.delattr(sys, 'frozen', raising=False)
    monkeypatch.setattr(sys, 'argv', ['python', '-m', worker_main._LOKY_POSIX_CHILD_MODULE, '--pipe', '7'])
    assert worker_main._maybe_run_loky_frozen_posix_child() is False
