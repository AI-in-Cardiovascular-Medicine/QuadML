# -*- coding: utf-8 -*-
"""Bootstrap CIs use their combination's inner workers; in the frozen explicit-role
worker path they run on threads (no loky processes) and match the sequential CIs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import joblib  # noqa: E402
from joblib._parallel_backends import ThreadingBackend  # noqa: E402

from shared.search.parallel_config import bootstrap_n_jobs, sklearn_search_backend  # noqa: E402
from regression.search_regression import bootstrap_regression_metric_cis  # noqa: E402
from survival_metrics import bootstrap_survival_metric_cis  # noqa: E402


def _reg_data():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    return y, y + rng.normal(scale=0.3, size=300)


def test_concurrent_combinations_get_inner_workers():
    assert bootstrap_n_jobs(11, 2) == 8
    assert bootstrap_n_jobs(4, 5) == 4


def test_explicit_role_pool_uses_threads_and_same_cis(monkeypatch):
    monkeypatch.setenv('QUADML_EXPLICIT_ROLE_POOL', '1')
    y, p = _reg_data()
    sequential = bootstrap_regression_metric_cis(y, p, n_bootstrap=200, n_jobs=1)
    with sklearn_search_backend(4):
        backend, _ = joblib.parallel.get_active_backend()
        assert isinstance(backend, ThreadingBackend)
        parallel = bootstrap_regression_metric_cis(y, p, n_bootstrap=200, n_jobs=bootstrap_n_jobs(4, 5))
    assert sequential.keys() == parallel.keys()
    for k in sequential:
        assert np.isclose(sequential[k], parallel[k], equal_nan=True)


def test_survival_bootstrap_threads_same_cis(monkeypatch):
    monkeypatch.setenv('QUADML_EXPLICIT_ROLE_POOL', '1')
    rng = np.random.default_rng(1)
    d = rng.exponential(100, 200)
    e = (rng.random(200) < 0.5).astype(int)
    risk = -d + rng.normal(scale=20, size=200)
    seq = bootstrap_survival_metric_cis(d, e, d, e, risk, n_bootstrap=60, n_jobs=1)
    with sklearn_search_backend(4):
        par = bootstrap_survival_metric_cis(d, e, d, e, risk, n_bootstrap=60, n_jobs=4)
    for k in seq:
        assert np.isclose(seq[k], par[k], equal_nan=True)
