# -*- coding: utf-8 -*-
"""A step that fails because Boruta confirmed no feature is recorded in the shared
pipeline cache, so the same call fails at once instead of re-running Boruta; other
calls and other errors behave as before."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.pipeline import pipeline_cache as pc  # noqa: E402
from shared.pipeline.feature_selector import BorutaNoFeatureError  # noqa: E402

CALLS = []


def _fit_step(X, flag):
    CALLS.append(flag)
    if flag == 'boruta':
        raise BorutaNoFeatureError('Boruta confirmed no feature (test)')
    if flag == 'other':
        raise RuntimeError('transient failure')
    return float(np.sum(X))


@pytest.fixture
def cached(tmp_path):
    CALLS.clear()
    return pc.make_pipeline_memory(str(tmp_path / 'cache')).cache(_fit_step)


def test_boruta_failure_is_recorded_and_not_recomputed(cached):
    X = np.arange(12.0).reshape(4, 3)
    for _ in range(3):
        with pytest.raises(BorutaNoFeatureError, match='confirmed no feature'):
            cached(X, 'boruta')
    assert CALLS == ['boruta']


def test_record_does_not_affect_other_inputs(cached):
    X = np.arange(12.0).reshape(4, 3)
    with pytest.raises(BorutaNoFeatureError):
        cached(X, 'boruta')
    assert cached(X + 1, 'ok') == float(np.sum(X + 1))
    with pytest.raises(BorutaNoFeatureError):
        cached(X + 1, 'boruta')  # different data: computed, not taken from the record
    assert CALLS == ['boruta', 'ok', 'boruta']


def test_other_errors_are_not_recorded(cached):
    X = np.ones((4, 3))
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cached(X, 'other')
    assert CALLS == ['other', 'other']


def test_record_with_other_call_hash_is_ignored(cached, tmp_path):
    X = np.ones((4, 3))
    with pytest.raises(BorutaNoFeatureError):
        cached(X, 'boruta')
    lock_dir = tmp_path / 'cache' / 'locks'
    (record,) = list(lock_dir.glob('*.failed.json'))
    record.write_text('{"call_hash": "not-this-call", "message": "x"}', encoding='utf-8')
    with pytest.raises(BorutaNoFeatureError, match='(test)'):
        cached(X, 'boruta')
    assert CALLS == ['boruta', 'boruta']


def test_successful_calls_still_cached(cached):
    X = np.ones((4, 3))
    assert cached(X, 'ok') == 12.0
    assert cached(X, 'ok') == 12.0
    assert CALLS == ['ok']


def test_failure_shared_across_processes(tmp_path):
    from joblib import Parallel, delayed

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _boruta_failure_worker import call_cached

    counter = tmp_path / 'calls.txt'
    X = np.ones((5, 2))
    results = Parallel(n_jobs=4, backend='loky')(
        delayed(call_cached)(str(tmp_path / 'cache'), X, str(counter)) for _ in range(4)
    )
    assert results == ['BorutaNoFeatureError'] * 4
    assert len(counter.read_text(encoding='utf-8').split()) == 1  # Boruta ran once


class _Selector:
    def __init__(self):
        self.support_ = None


def _fit_mutating(selector, X):
    CALLS.append('fit')
    selector.support_ = np.zeros(X.shape[1], dtype=bool)  # a real fit changes the estimator
    raise BorutaNoFeatureError('Boruta confirmed no feature (mutating)')


def test_record_matches_although_the_fit_changed_the_estimator(tmp_path):
    CALLS.clear()
    cached = pc.make_pipeline_memory(str(tmp_path / 'cache')).cache(_fit_mutating)
    X = np.ones((6, 3))
    for _ in range(3):
        with pytest.raises(BorutaNoFeatureError):
            cached(_Selector(), X)  # fresh, unfitted estimator each time, as Pipeline clones it
    assert CALLS == ['fit']
