# -*- coding: utf-8 -*-
"""Test subjects followed beyond the training follow-up are censored there, not dropped,
for Uno C, time-dependent AUC and the integrated Brier score."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytest.importorskip('sksurv')
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc  # noqa: E402
from sksurv.util import Surv  # noqa: E402

import survival_metrics as sm  # noqa: E402

TIMES = [50.0, 100.0, 200.0]


def _cohorts(seed=0):
    rng = np.random.RandomState(seed)
    d_tr, e_tr = rng.exponential(100, 300), rng.binomial(1, 0.6, 300)
    d_te, e_te = rng.exponential(100, 150), rng.binomial(1, 0.6, 150)
    tmax = d_tr.max()
    d_te[:5] = tmax * np.array([1.2, 1.5, 2.0, 3.0, 4.0])  # followed beyond training
    risk = -d_te + rng.normal(0, 40, 150)
    return d_tr, e_tr, d_te, e_te, risk, tmax


def _censored(d_te, e_te, tmax):
    late = d_te > tmax
    return np.where(late, tmax, d_te), np.where(late, 0, e_te)


def test_uno_c_keeps_late_subjects_censored():
    d_tr, e_tr, d_te, e_te, risk, tmax = _cohorts()
    d_c, e_c = _censored(d_te, e_te, tmax)
    tau = tmax * (1.0 - 1e-9)
    expected = concordance_index_ipcw(
        Surv.from_arrays(e_tr.astype(bool), d_tr), Surv.from_arrays(e_c.astype(bool), d_c),
        risk, tau=tau, tied_tol=1e-8,
    )[0]
    assert sm.uno_c_index(d_tr, e_tr, d_te, e_te, risk) == pytest.approx(expected)


def test_td_auc_keeps_late_subjects_as_controls():
    d_tr, e_tr, d_te, e_te, risk, tmax = _cohorts()
    d_c, e_c = _censored(d_te, e_te, tmax)
    expected, _ = cumulative_dynamic_auc(
        Surv.from_arrays(e_tr.astype(bool), d_tr), Surv.from_arrays(e_c.astype(bool), d_c), risk, TIMES,
    )
    got = sm.time_dependent_auc(d_tr, e_tr, d_te, e_te, risk, TIMES)
    np.testing.assert_allclose(list(got.values()), expected)
    keep = d_te <= tmax
    dropped, _ = cumulative_dynamic_auc(
        Surv.from_arrays(e_tr.astype(bool), d_tr), Surv.from_arrays(e_te[keep].astype(bool), d_te[keep]),
        risk[keep], TIMES,
    )
    assert not np.allclose(list(got.values()), dropped)


def test_brier_inputs_keep_every_subject():
    d_tr, e_tr, d_te, e_te, risk, tmax = _cohorts()
    surv = np.tile(np.linspace(0.9, 0.4, len(TIMES)), (len(d_te), 1))
    inputs = sm._brier_inputs(d_tr, e_tr, d_te, e_te, surv, TIMES)
    assert inputs is not None
    _y_train, y_test, estimate, _times = inputs
    assert len(y_test) == len(d_te) and estimate.shape[0] == len(d_te)
    late = d_te > tmax
    time_field = y_test.dtype.names[1]
    assert np.all(y_test[time_field][late] == tmax)
