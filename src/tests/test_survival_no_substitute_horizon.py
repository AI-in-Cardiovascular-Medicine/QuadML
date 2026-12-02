# -*- coding: utf-8 -*-
"""When a partition's follow-up ends before a horizon, that horizon's metrics stay
empty: no substitute time is reported under the requested label."""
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
import survival_metrics as sm  # noqa: E402


def _cohorts(times):
    rng = np.random.RandomState(0)
    d_tr, e_tr = rng.exponential(600, 400) + 1, rng.binomial(1, 0.6, 400)
    d_ex, e_ex = rng.uniform(5, 300, 150), rng.binomial(1, 0.5, 150)  # follow-up ends near 300 d
    risk = -d_ex + rng.normal(0, 50, 150)
    surv = np.clip(np.exp(-np.outer(np.exp(risk / 300), times) / 900), 0, 1)
    return d_tr, e_tr, d_ex, e_ex, risk, surv


def test_all_horizons_beyond_follow_up_stay_empty():
    times = np.array([500.0, 700.0])
    d_tr, e_tr, d_ex, e_ex, risk, surv = _cohorts(times)
    m = sm.evaluate_survival_predictions(d_tr, e_tr, d_ex, e_ex, risk, survival_probs_eval=surv, eval_times=times)
    for key in ('AUC 500d', 'AUC 700d', 'Mean Calibration 500d', 'Calibration Slope 500d', 'Mean Calibration'):
        assert np.isnan(m[key]), key


def test_fitting_horizon_uses_its_own_column_and_time():
    times = np.array([150.0, 500.0])
    d_tr, e_tr, d_ex, e_ex, risk, surv = _cohorts(times)
    m = sm.evaluate_survival_predictions(d_tr, e_tr, d_ex, e_ex, risk, survival_probs_eval=surv, eval_times=times)
    assert np.isfinite(m['AUC 150d']) and np.isnan(m['AUC 500d'])
    direct = sm.calibration_metrics_at_horizon(d_ex, e_ex, surv[:, 0], 150.0)
    assert m['Mean Calibration 150d'] == pytest.approx(direct['Mean Calibration'])
    assert np.isnan(m['Mean Calibration 500d'])


def test_clip_returns_empty_without_substitute():
    assert sm._clip_eval_times_to_train(np.array([10.0, 100.0]), [500.0]).size == 0
