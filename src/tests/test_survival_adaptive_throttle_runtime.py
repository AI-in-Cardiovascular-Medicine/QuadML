# -*- coding: utf-8 -*-
"""Runtime wave-scheduler tests for adaptive outer throttling (all modes)."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _fake_parallel_kwargs(n_jobs):
    return {'n_jobs': n_jobs, 'backend': 'threading'}


def test_shared_wave_scheduler_decreases(tmp_path, monkeypatch):
    from shared.search.parallel_config import (
        AdaptiveThrottlePolicy,
        run_combinations_with_adaptive_throttle,
    )

    folder = str(tmp_path)
    os.makedirs(folder, exist_ok=True)

    pressures = iter([
        {'available': True, 'ram_used_pct': 99.0, 'cpu_used_pct': 50.0},
        {'available': True, 'ram_used_pct': 99.0, 'cpu_used_pct': 50.0},
        {'available': True, 'ram_used_pct': 70.0, 'cpu_used_pct': 40.0},
        {'available': True, 'ram_used_pct': 70.0, 'cpu_used_pct': 40.0},
    ])

    def _snap(_monitor=None):
        try:
            return next(pressures)
        except StopIteration:
            return {'available': True, 'ram_used_pct': 70.0, 'cpu_used_pct': 40.0}

    pool_sizes = []
    wave_sizes = []

    class _FakeParallel:
        def __init__(self, **kwargs):
            pool_sizes.append(int(kwargs.get('n_jobs') or 1))

        def __call__(self, iterable):
            items = list(iterable)
            wave_sizes.append(len(items))
            return [f'res-{i}' for i, _ in enumerate(items)]

    monkeypatch.setattr(
        'shared.search.resource_monitor.get_runtime_pressure_snapshot',
        _snap,
    )
    monkeypatch.setattr('joblib.Parallel', _FakeParallel)
    monkeypatch.setattr(
        'shared.search.parallel_config.joblib_parallel_kwargs',
        _fake_parallel_kwargs,
    )
    monkeypatch.setattr(
        'shared.search.parallel_config.default_adaptive_throttle_policy',
        lambda **_k: AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            increase_cooldown_s=0.0,
            orange_hold_samples=1,
            red_hold_samples=1,
            green_hold_samples=1,
        ),
    )

    class _Obj:
        output_folder = folder
        adaptive_throttle_enabled = True
        ram_percent = 95.0
        cpu_percent = 95.0
        cpu_budget = 20
        n_jobs_inner = 2

        def run_single_combination(self, *a, **k):
            return {'ok': True}

    combos = [
        ('mean', 'Simple Imputation', 'StandardScaler', 'PCA', f'Model{i}')
        for i in range(12)
    ]
    results = run_combinations_with_adaptive_throttle(
        _Obj(),
        'classification',
        combos,
        _Obj().run_single_combination,
        user_max_outer=10,
        adaptive_throttle_enabled=True,
        ram_percent=95.0,
        cpu_percent=95.0,
        output_folder=folder,
    )
    assert len(results) == 12
    assert wave_sizes
    # Parallel n_jobs stays at pool size; wave width limits submitted tasks.
    assert all(n == 10 for n in pool_sizes)
    assert max(wave_sizes) <= 10
    assert min(wave_sizes) >= 1
    assert len(wave_sizes) >= 2


def test_shared_disabled_runs_single_parallel_call(tmp_path, monkeypatch):
    from shared.search.parallel_config import run_combinations_with_adaptive_throttle

    folder = str(tmp_path)
    os.makedirs(folder, exist_ok=True)
    calls = []

    class _FakeParallel:
        def __init__(self, **kwargs):
            calls.append(int(kwargs.get('n_jobs') or 1))

        def __call__(self, iterable):
            return list(iterable)

    monkeypatch.setattr('joblib.Parallel', _FakeParallel)
    monkeypatch.setattr(
        'shared.search.parallel_config.joblib_parallel_kwargs',
        _fake_parallel_kwargs,
    )
    monkeypatch.setattr(
        'shared.search.search_progress.run_combination_with_progress',
        lambda *_a, **_k: {'ok': True},
    )

    class _Obj:
        output_folder = folder

    combos = [
        ('mean', 'Simple Imputation', 'StandardScaler', 'PCA', f'Model{i}')
        for i in range(7)
    ]
    results = run_combinations_with_adaptive_throttle(
        _Obj(),
        'regression',
        combos,
        lambda *a, **k: {'ok': True},
        user_max_outer=4,
        adaptive_throttle_enabled=False,
        ram_percent=95.0,
        output_folder=folder,
    )
    assert len(calls) == 1
    assert calls[0] == 4
    assert len(results) == 7


def test_survival_wrapper_delegates(tmp_path, monkeypatch):
    import search_survival as ss

    folder = str(tmp_path)
    os.makedirs(folder, exist_ok=True)
    seen = {}

    def _fake_shared(search_obj, mode, combinations, run_fn, **kwargs):
        seen['mode'] = mode
        seen['n'] = len(list(combinations))
        seen['user_max_outer'] = kwargs.get('user_max_outer')
        return [{'ok': True}] * seen['n']

    monkeypatch.setattr(ss, 'run_combinations_with_adaptive_throttle', _fake_shared)

    search = ss.SearchMethodSurvival.__new__(ss.SearchMethodSurvival)
    search.output_folder = folder
    search.adaptive_throttle_enabled = True
    search.ram_percent = 80.0
    search.cpu_percent = 75.0
    search.run_single_combination = lambda *a, **k: {'ok': True}

    combos = [
        ('mean', 'Simple Imputation', 'StandardScaler', 'PCA', f'Model{i}')
        for i in range(3)
    ]
    out = search._run_combinations_with_adaptive_throttle(combos, user_max_outer=5)
    assert seen['mode'] == 'survival'
    assert seen['n'] == 3
    assert seen['user_max_outer'] == 5
    assert len(out) == 3
