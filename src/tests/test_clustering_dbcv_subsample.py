# -*- coding: utf-8 -*-
"""DBCV above 5000 rows uses a label-stratified subsample in which every
cluster keeps at least 2 rows, so small genuine clusters do not score -inf."""
import os
import sys

import numpy as np
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import search_clustering as sc  # noqa: E402


def _data():
    rng = np.random.RandomState(0)
    # A 3-row cluster in 15,003 rows: a plain random 5000-row sample keeps about 1 of its rows.
    big = [rng.normal(c, 0.5, size=(5000, 2)) for c in ((0, 0), (6, 0), (0, 6))]
    small = rng.normal((10, 10), 0.1, size=(3, 2))
    X = np.vstack(big + [small])
    labels = np.r_[np.zeros(5000), np.ones(5000), np.full(5000, 2), np.full(3, 3)].astype(int)
    return X, labels


def test_small_cluster_keeps_two_rows_and_size_near_limit():
    _, labels = _data()
    idx = sc.dbcv_subsample_index(labels)
    kept = labels[idx]
    assert (kept == 3).sum() >= 2
    assert abs(len(idx) - sc._DBCV_SUBSAMPLE_SIZE) <= 5
    assert len(np.unique(idx)) == len(idx)


def test_noise_kept_proportionally_and_deterministic():
    labels = np.r_[np.full(2000, -1), np.zeros(8000)].astype(int)
    a, b = sc.dbcv_subsample_index(labels), sc.dbcv_subsample_index(labels)
    np.testing.assert_array_equal(a, b)
    assert (labels[a] == -1).sum() == pytest.approx(1000, abs=2)


def test_no_subsample_at_or_below_limit():
    assert sc.dbcv_subsample_index(np.zeros(sc._DBCV_SUBSAMPLE_SIZE, dtype=int)) is None


def test_dbcv_finite_with_small_genuine_cluster():
    X, labels = _data()
    assert np.isfinite(sc._dbcv_score(X, labels))
