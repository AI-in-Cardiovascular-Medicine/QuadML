# -*- coding: utf-8 -*-
"""Multi-horizon td-AUC must use per-time array, not mean_auc."""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_metrics import time_dependent_auc, _sksurv_available  # noqa: E402
from survival_results_format import build_metric_notes_for_row  # noqa: E402


def _synthetic_split(n_train: int = 120, n_test: int = 60, seed: int = 0):
    rng = np.random.RandomState(seed)
    d_tr = rng.uniform(200.0, 3000.0, size=n_train)
    e_tr = (rng.rand(n_train) < 0.45).astype(int)
    d_te = rng.uniform(200.0, 2800.0, size=n_test)
    e_te = (rng.rand(n_test) < 0.45).astype(int)
    risk = 1.0 / (1.0 + d_te / 900.0) + rng.normal(0.0, 0.02, size=n_test)
    return d_tr, e_tr, d_te, e_te, risk


@pytest.mark.skipif(not _sksurv_available(), reason='scikit-survival not installed')
def test_time_dependent_auc_uses_per_horizon_array_not_mean():
    """sksurv returns (auc_at_times, mean_auc); we must keep the array."""
    d_tr, e_tr, d_te, e_te, risk = _synthetic_split()
    times = [365.0, 730.0, 1095.0]
    fake_auc = np.array([0.61, 0.72, 0.68])
    mean_auc = float(np.mean(fake_auc))

    with patch(
        'sksurv.metrics.cumulative_dynamic_auc',
        return_value=(fake_auc, mean_auc),
    ):
        out = time_dependent_auc(d_tr, e_tr, d_te, e_te, risk, times)

    assert abs(out['AUC 1y'] - 0.61) < 1e-9
    assert abs(out['AUC 2y'] - 0.72) < 1e-9
    assert abs(out['AUC 3y'] - 0.68) < 1e-9
    # Must not assign mean_auc only to the first horizon
    assert abs(out['AUC 1y'] - mean_auc) > 1e-6


@pytest.mark.skipif(not _sksurv_available(), reason='scikit-survival not installed')
def test_time_dependent_auc_fills_multiple_horizons_with_sksurv():
    d_tr, e_tr, d_te, e_te, risk = _synthetic_split(n_train=150, n_test=80, seed=7)
    times = [365.0, 730.0, 1095.0, 1460.0]
    out = time_dependent_auc(d_tr, e_tr, d_te, e_te, risk, times)
    labels = ['1y', '2y', '3y', '4y']
    filled = [lb for lb in labels if np.isfinite(out.get(f'AUC {lb}', np.nan))]
    assert len(filled) >= 2, f'expected multi-horizon AUC, got filled={filled}, out={out}'
    for lb in filled:
        val = out[f'AUC {lb}']
        assert 0.0 <= val <= 1.0


def test_metric_notes_distinguish_cal_present_auc_empty():
    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Harrell C-index | Test': 0.66,
        'Uno C-index | Test': 0.66,
        'AUC 1y | Test': 0.64,
        'AUC 2y | Test': np.nan,
        'AUC 3y | Test': np.nan,
        'Mean Calibration 1y | Test': -0.04,
        'Mean Calibration 2y | Test': -0.02,
        'Mean Calibration 3y | Test': -0.01,
        'N subjects | Test': 96,
    }
    note = build_metric_notes_for_row(
        row, eval_times=[365.0, 730.0, 1095.0],
    )
    assert 'td-AUC' in note
    assert 'not follow-up' in note
    assert 'calibration exists' in note
