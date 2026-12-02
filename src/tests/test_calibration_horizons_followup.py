# -*- coding: utf-8 -*-
"""Calibration skips horizons before the evaluated cohort's shortest follow-up, like
td-AUC and IBS, so a delayed-entry cohort gets no false Mean Calibration 0."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from survival_metrics import evaluate_survival_predictions  # noqa: E402


def test_horizon_before_shortest_followup_left_empty():
    rng = np.random.default_rng(0)
    n = 200
    d_tr = rng.uniform(10, 2000, n)
    e_tr = (rng.random(n) < 0.6).astype(int)
    # External cohort: everyone followed at least 500 days.
    d_ex = rng.uniform(500, 1500, n)
    e_ex = (rng.random(n) < 0.5).astype(int)
    times = np.array([365.0, 730.0, 1095.0])
    risk = rng.random(n)
    surv = np.column_stack([1 - 0.1 * (1 + risk), 1 - 0.2 * (1 + risk), 1 - 0.3 * (1 + risk)])
    m = evaluate_survival_predictions(
        d_tr, e_tr, d_ex, e_ex, risk,
        survival_probs_eval=surv, eval_times=times,
    )
    assert np.isnan(m['Mean Calibration 1y'])
    assert np.isfinite(m['Mean Calibration 2y'])
    assert m['Mean Calibration'] > 0
