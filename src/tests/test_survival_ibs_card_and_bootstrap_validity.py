# -*- coding: utf-8 -*-
"""Survival Results card shows IBS and horizon-averaged calibration next to the
per-horizon values. Survival bootstrap CIs follow the 95%-valid-replicates rule."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import survival_metrics as sm  # noqa: E402
from survival_results_format import survival_discrimination_metrics_for_row  # noqa: E402


def test_card_has_ibs_and_averages():
    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Harrell C-index | Test': 0.7, 'Uno C-index | Test': 0.68,
        'Integrated Brier Score | Test': 0.15,
        'Mean Calibration | Test': 0.95, 'Mean Calibration 1y | Test': 0.9,
        'Eval horizons (days)': '365',
    }
    labels = [k for k, v in survival_discrimination_metrics_for_row(row, 'Test')]
    assert 'Integrated Brier Score (test)' in labels
    assert any(l.startswith('Mean Calibration') and '(test)' in l for l in labels)


def test_late_horizon_ci_blank_when_mostly_undefined():
    rng = np.random.default_rng(0)
    d_tr = rng.exponential(500, 400) + 1
    e_tr = (rng.random(400) < .6).astype(int)
    n = 120
    d = rng.uniform(1, 950, n)
    d[np.argsort(d)[-2:]] = [960.0, 990.0]  # only 2 subjects reach the 950-day horizon
    e = (rng.random(n) < .6).astype(int)
    risk = rng.random(n)
    times = np.array([180., 365., 950.])
    surv = np.column_stack([np.exp(-t / 600 * (0.5 + risk)) for t in times])
    ci = sm.bootstrap_survival_metric_cis(
        d_tr, e_tr, d, e, risk, survival_probs_eval=surv, eval_times=times, n_bootstrap=60,
    )
    assert np.isfinite(ci['Harrell C-index 95% CI low'])
    late = [k for k in ci if k.startswith('AUC') and '95% CI low' in k and not np.isfinite(ci[k])]
    assert late, 'a horizon undefined in many resamples must get no CI'
