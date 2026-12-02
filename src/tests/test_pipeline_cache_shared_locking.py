# -*- coding: utf-8 -*-
"""Run-level pipeline cache: each step is fitted once and shared, also across processes."""
from __future__ import annotations

import copy
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
for p in (_CODE_DIR, _TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from shared.pipeline import pipeline_cache as pc  # noqa: E402


class CountingScaler(BaseEstimator, TransformerMixin):
    """Appends one line per fit to ``log_path`` (works across processes)."""

    def __init__(self, log_path='', sleep=0.0):
        self.log_path = log_path
        self.sleep = sleep

    def fit(self, X, y=None):
        if self.sleep:
            time.sleep(self.sleep)
        with open(self.log_path, 'a', encoding='utf-8') as handle:
            handle.write(f'{os.getpid()}\n')
        self.mean_ = np.asarray(X).mean(axis=0)
        return self

    def transform(self, X):
        return np.asarray(X) - self.mean_


def _fits(log_path) -> int:
    try:
        with open(log_path, encoding='utf-8') as handle:
            return len(handle.read().split())
    except FileNotFoundError:
        return 0


def _data(n=120, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 4))
    return X, X @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(scale=0.1, size=n)


def _pipe(memory, log_path, model, sleep=0.0):
    return Pipeline([('scaling_method', CountingScaler(log_path, sleep)), ('model', model)], memory=memory)


def test_make_pipeline_memory_returns_locking_memory(tmp_path):
    assert isinstance(pc.make_pipeline_memory(str(tmp_path)), pc.LockingMemory)
    assert pc.make_pipeline_memory(None) is None


def test_step_shared_by_different_models_and_folds(tmp_path):
    memory = pc.make_pipeline_memory(str(tmp_path / 'cache'))
    log = str(tmp_path / 'fits.log')
    X, y = _data()
    cv = KFold(5, shuffle=True, random_state=0)
    for model, grid in ((Ridge(), {'model__alpha': [0.1, 1.0, 10.0]}), (LinearRegression(), {'model__fit_intercept': [True, False]})):
        GridSearchCV(_pipe(memory, log, model), grid, cv=cv).fit(X, y)
    # 5 folds + 1 refit, shared by both models and all candidates.
    assert _fits(log) == 6


def test_same_results_with_and_without_cache(tmp_path):
    X, y = _data()
    cv = KFold(5, shuffle=True, random_state=0)
    grid = {'model__alpha': [0.1, 1.0, 10.0]}
    plain = GridSearchCV(_pipe(None, str(tmp_path / 'a.log'), Ridge()), grid, cv=cv).fit(X, y)
    cached = GridSearchCV(
        _pipe(pc.make_pipeline_memory(str(tmp_path / 'c')), str(tmp_path / 'b.log'), Ridge()), grid, cv=cv,
    ).fit(X, y)
    np.testing.assert_allclose(plain.cv_results_['mean_test_score'], cached.cv_results_['mean_test_score'])
    np.testing.assert_allclose(plain.predict(X), cached.predict(X))


def _fit_in_worker(cache_dir, log_path, X, y):
    from sklearn.linear_model import Ridge as _Ridge

    pipe = _pipe(pc.make_pipeline_memory(cache_dir), log_path, _Ridge(), sleep=1.0)
    pipe.fit(X, y)
    return float(pipe.predict(X[:1])[0])


def test_concurrent_processes_fit_step_once(tmp_path):
    X, y = _data()
    cache, log = str(tmp_path / 'cache'), str(tmp_path / 'fits.log')
    preds = Parallel(n_jobs=4, backend='loky')(
        delayed(_fit_in_worker)(cache, log, X, y) for _ in range(4)
    )
    assert _fits(log) == 1
    assert len(set(preds)) == 1


def test_stale_lock_from_dead_process_is_taken_over(tmp_path, monkeypatch):
    memory = pc.make_pipeline_memory(str(tmp_path / 'cache'))
    log = str(tmp_path / 'fits.log')
    X, y = _data()
    real_lock = pc._file_lock
    paths = []

    def spy(lock_path):
        if not paths:
            paths.append(lock_path)
            Path(lock_path).write_text('999999999')  # pid of a process that does not exist
        return real_lock(lock_path)

    monkeypatch.setattr(pc, '_file_lock', spy)
    start = time.monotonic()
    _pipe(memory, log, Ridge()).fit(X, y)
    assert time.monotonic() - start < 3
    assert _fits(log) == 1
    assert not Path(paths[0]).exists()


def test_log_counts_shared_step_fits(tmp_path, capsys):
    memory = pc.make_pipeline_memory(str(tmp_path / 'cache'))
    X, y = _data()
    GridSearchCV(_pipe(memory, str(tmp_path / 'f.log'), Ridge()), {'model__alpha': [0.1, 1.0]}, cv=KFold(3)).fit(X, y)
    pc.log_shared_cache_stats(str(tmp_path / 'cache'), 'TEST')
    assert '4 preprocessing step fit(s)' in capsys.readouterr().out


def test_pipeline_with_locking_memory_pickles_and_clones(tmp_path):
    memory = pc.make_pipeline_memory(str(tmp_path / 'cache'))
    X, y = _data()
    pipe = _pipe(memory, str(tmp_path / 'fits.log'), Ridge()).fit(X, y)
    restored = pickle.loads(pickle.dumps(pipe))
    np.testing.assert_allclose(restored.predict(X), pipe.predict(X))
    assert isinstance(clone(pipe).memory, pc.LockingMemory)
    assert isinstance(copy.deepcopy(pipe).memory, pc.LockingMemory)


def test_fingerprint_distinguishes_folds():
    X, _ = _data()
    k1 = pc.joblib_hash(pc._fingerprint(X[:100]))
    assert k1 != pc.joblib_hash(pc._fingerprint(X[20:]))
    assert k1 == pc.joblib_hash(pc._fingerprint(X[:100].copy()))
    assert pc._fingerprint(None) is None
    assert pc.joblib_hash(pc._fingerprint(np.zeros((0, 2)))) is not None


def _fit_plain_memory(cache_dir, log_path, X, y):
    from joblib import Memory
    from sklearn.linear_model import Ridge as _Ridge

    _pipe(Memory(cache_dir, verbose=0), log_path, _Ridge()).fit(X, y)


def test_workers_reused_from_earlier_run_still_share(tmp_path):
    # Workers that already used the cached function elsewhere (an earlier run)
    # must not make fresh workers recompute in the new run's cache.
    X, y = _data()
    Parallel(n_jobs=4, backend='loky')(
        delayed(_fit_plain_memory)(str(tmp_path / 'old'), str(tmp_path / 'old.log'), X, y) for _ in range(4)
    )
    cache, log = str(tmp_path / 'new'), str(tmp_path / 'new.log')
    Parallel(n_jobs=4, backend='loky')(
        delayed(_fit_in_worker)(cache, log, X, y) for _ in range(6)
    )
    assert _fits(log) == 1
