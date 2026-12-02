# -*- coding: utf-8 -*-
"""td-AUC survives a test event at the training maximum; no LOWESS ICI
substitute; ICI uses the same penalised Cox+RCS fit as the calibration curve."""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_metrics import (  # noqa: E402
    calibration_metrics_at_horizon,
    cox_rcs_calibration_curve,
    time_dependent_auc,
)


def test_tdauc_with_test_event_at_training_maximum():
    rng = np.random.RandomState(0)
    d_tr = rng.randint(1, 100, 200).astype(float)
    e_tr = rng.randint(0, 2, 200)
    d_tr[0], e_tr[0] = 100.0, 0  # last training subject censored: censoring KM is 0 there
    d_te = rng.randint(1, 100, 80).astype(float)
    e_te = rng.randint(0, 2, 80)
    d_te[0], e_te[0] = 100.0, 1  # test event tied with the training maximum
    risk = rng.normal(size=80)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = time_dependent_auc(d_tr, e_tr, d_te, e_te, risk, [20.0, 50.0, 80.0])
    assert all(np.isfinite(v) for v in out.values()), out


def _calibration_data(n, event_rate, seed=0):
    rng = np.random.RandomState(seed)
    p = np.clip(rng.beta(2, 5, n), 0.01, 0.95)
    t = 365.0
    event = rng.rand(n) < p * event_rate
    d = np.where(event, rng.uniform(1, t, n), rng.uniform(t * 0.5, t * 2, n))
    return d, event.astype(int), 1.0 - p, t


def test_ici_left_empty_when_cox_rcs_not_estimable():
    d, e, surv, t = _calibration_data(40, 1.0)
    e[:] = 0
    e[:2] = 1  # fewer than 3 events: Cox+RCS ICI not estimable
    out = calibration_metrics_at_horizon(d, e, surv, t)
    assert np.isnan(out['Integrated Calibration Index'])


def test_ici_matches_plotted_calibration_curve():
    d, e, surv, t = _calibration_data(400, 1.0, seed=3)
    p = 1.0 - surv
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ici = calibration_metrics_at_horizon(d, e, surv, t)['Integrated Calibration Index']
        curve = cox_rcs_calibration_curve(d, e, p, t, grid=np.sort(p))
    assert np.isfinite(ici) and curve is not None
    from_curve = float(np.mean(np.abs(np.sort(p) - curve['predict_grid'])))
    assert abs(ici - from_curve) < 1e-6
