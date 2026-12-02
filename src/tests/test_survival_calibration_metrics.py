# -*- coding: utf-8 -*-
"""Unit tests for survival calibration metrics (mean cal, slope, ICI)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_metrics import (  # noqa: E402
    calibration_metrics_at_horizon,
    survival_calibration_metrics,
)


def _make_cohort(n: int = 80, seed: int = 0):
    rng = np.random.RandomState(seed)
    duration = rng.uniform(100.0, 2000.0, size=n)
    event = (rng.rand(n) < 0.55).astype(int)
    # True-ish risk linked to shorter duration
    true_risk = 1.0 / (1.0 + duration / 800.0)
    return duration, event, true_risk


def test_mean_calibration_is_oe_ratio_near_one_for_constant_risk():
    """Constant predicted risk close to KM incidence gives O/E of about 1."""
    pytest.importorskip('lifelines')
    rng = np.random.RandomState(0)
    n = 200
    duration = rng.exponential(800.0, size=n) + 50.0
    event = (rng.rand(n) < 0.5).astype(int)
    t = float(np.median(duration))
    from survival_metrics import _km_cumulative_incidence

    km_inc = _km_cumulative_incidence(duration, event, t)
    assert np.isfinite(km_inc) and km_inc > 0
    # Predict the KM incidence for every subject
    surv = np.full(n, 1.0 - km_inc)
    metrics = calibration_metrics_at_horizon(duration, event, surv, t, min_evaluable=20)
    assert np.isfinite(metrics['Mean Calibration'])
    assert abs(metrics['Mean Calibration'] - 1.0) < 0.15


def test_calibration_slope_finite_cox_on_cll():
    pytest.importorskip('sksurv')
    duration, event, true_risk = _make_cohort(n=150, seed=1)
    t = 730.0
    surv = 1.0 - np.clip(true_risk, 0.05, 0.95)
    metrics = calibration_metrics_at_horizon(duration, event, surv, t, min_evaluable=20)
    if np.isfinite(metrics['Calibration Slope']):
        assert -5.0 < metrics['Calibration Slope'] < 5.0


def test_ici_nonnegative_when_computed():
    pytest.importorskip('sksurv')
    pytest.importorskip('patsy')
    duration, event, true_risk = _make_cohort(n=120, seed=2)
    t = 365.0
    surv = 1.0 - np.clip(true_risk, 0.05, 0.95)
    metrics = calibration_metrics_at_horizon(duration, event, surv, t, min_evaluable=20)
    if np.isfinite(metrics['Integrated Calibration Index']):
        assert metrics['Integrated Calibration Index'] >= 0.0


def test_cox_rcs_calibrated_risk_rejects_collapsed_predictions():
    """Degenerate all-ones / all-zeros calibrate must not count as valid ICI input."""
    from survival_metrics import _cox_rcs_calibrated_risk_is_usable

    p = np.linspace(0.05, 0.4, 50)
    assert not _cox_rcs_calibrated_risk_is_usable(p, np.ones_like(p))
    assert not _cox_rcs_calibrated_risk_is_usable(p, np.zeros_like(p))
    assert not _cox_rcs_calibrated_risk_is_usable(p, np.full_like(p, 0.5))
    assert _cox_rcs_calibrated_risk_is_usable(p, np.clip(p + 0.02, 0.0, 1.0))


def test_ici_bootstrap_ci_upper_not_inflated_by_degenerate_fits():
    """Calibration-by-horizon ICI CIs must not spike toward about 0.9 from collapsed Cox+RCS."""
    pytest.importorskip('sksurv')
    pytest.importorskip('patsy')
    pytest.importorskip('lifelines')
    from survival_metrics import (
        _km_cumulative_incidence,
        bootstrap_survival_metric_cis,
        calibration_metrics_at_horizon,
    )

    rng = np.random.RandomState(42)
    n = 200
    duration = rng.exponential(1000.0, size=n) + 30.0
    event = (rng.rand(n) < 0.5).astype(int)
    t = 365.0
    km = _km_cumulative_incidence(duration, event, t)
    assert np.isfinite(km) and km > 0.0
    p = np.clip(np.full(n, km) + rng.normal(0.0, 0.02, size=n), 0.01, 0.99)
    surv = 1.0 - p
    point = calibration_metrics_at_horizon(duration, event, surv, t, min_evaluable=20)
    ici_point = point['Integrated Calibration Index']
    if not np.isfinite(ici_point):
        pytest.skip('ICI point unavailable for this draw')
    assert ici_point < 0.25

    ci = bootstrap_survival_metric_cis(
        duration, event, duration, event, p,
        survival_probs_eval=surv.reshape(-1, 1),
        eval_times=np.array([t]),
        n_bootstrap=60,
        random_state=7,
    )
    hi = ci.get('Integrated Calibration Index 1y 95% CI high', float('nan'))
    if not np.isfinite(hi):
        hi_keys = [
            k for k in ci
            if k.startswith('Integrated Calibration Index') and k.endswith('95% CI high')
        ]
        assert hi_keys, 'expected ICI bootstrap CI keys'
        hi = float(ci[hi_keys[0]])
    assert np.isfinite(hi)
    assert hi < 0.55, f'ICI CI high unexpectedly large: {hi}'


def test_survival_calibration_metrics_summary_and_horizons():
    pytest.importorskip('lifelines')
    duration, event, true_risk = _make_cohort(n=100, seed=3)
    times = np.array([365.0, 730.0, 1095.0, 1460.0, 1825.0])
    surv_mat = np.column_stack([1.0 - true_risk] * len(times))
    out = survival_calibration_metrics(duration, event, surv_mat, times)
    assert 'Mean Calibration' in out
    assert 'Calibration Slope' in out
    assert 'Integrated Calibration Index' in out
    assert 'Mean Calibration 1y' in out
    assert 'Calibration Slope 2y' in out
    assert 'Integrated Calibration Index 3y' in out
    if np.isfinite(out['Mean Calibration']):
        # O/E ratio should be positive
        assert out['Mean Calibration'] > 0.0


def test_missing_survival_probs_returns_nan():
    duration = np.array([100.0, 200.0, 300.0])
    event = np.array([1, 0, 1])
    out = survival_calibration_metrics(duration, event, None, [365.0])
    assert np.isnan(out['Mean Calibration'])
    assert np.isnan(out['Calibration Slope'])
    assert np.isnan(out['Integrated Calibration Index'])


def test_clipped_horizons_keep_year_labels():
    pytest.importorskip('lifelines')
    duration, event, true_risk = _make_cohort(n=80, seed=4)
    # Only early horizons (as if clipped by short external follow-up)
    times = np.array([365.0, 730.0])
    surv_mat = np.column_stack([1.0 - true_risk] * len(times))
    out = survival_calibration_metrics(
        duration,
        event,
        surv_mat,
        times,
        label_times=np.array([365.0, 730.0, 1095.0, 1460.0, 1825.0]),
    )
    assert 'Mean Calibration 1y' in out
    assert 'Mean Calibration 2y' in out
    assert 'Calibration Slope 1y' in out
