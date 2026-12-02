# -*- coding: utf-8 -*-
"""With one evaluation horizon the integrated Brier score is empty and the
Brier score at that horizon is reported instead."""
import os
import sys

import numpy as np
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

pytest.importorskip('sksurv')

from survival_metrics import evaluate_survival_predictions  # noqa: E402
from survival_results_format import build_metric_notes_for_row  # noqa: E402
from survival_interpretability import densify_survshap_eval_times  # noqa: E402


def _cohort(n=200, seed=0):
    rng = np.random.RandomState(seed)
    risk = rng.normal(size=n)
    duration = rng.exponential(800 * np.exp(-0.5 * risk)) + 1
    event = (rng.uniform(size=n) < 0.7).astype(int)
    return duration, event, risk


def _surv_probs(duration_train, risk, times):
    base = np.exp(-np.asarray(times, dtype=float) / np.median(duration_train))
    return base[None, :] ** np.exp(0.5 * risk)[:, None]


def _metrics(times):
    d, e, r = _cohort()
    return evaluate_survival_predictions(
        d, e, d, e, r, survival_probs_eval=_surv_probs(d, r, times), eval_times=times,
    )


def test_single_horizon_reports_brier_not_ibs():
    m = _metrics([365.0])
    assert np.isnan(m['Integrated Brier Score'])
    brier = [k for k in m if k.startswith('Brier Score ')]
    assert len(brier) == 1
    assert 0.0 < m[brier[0]] < 1.0


def test_several_horizons_report_ibs_only():
    m = _metrics([180.0, 365.0, 730.0])
    assert np.isfinite(m['Integrated Brier Score'])
    assert not [k for k in m if k.startswith('Brier Score ')]


def test_results_note_explains_missing_ibs():
    row = {
        'Survival Model': 'Cox Proportional Hazards',
        'Integrated Brier Score | Test': float('nan'),
        'Brier Score 1y | Test': 0.12,
    }
    assert 'single horizon' in build_metric_notes_for_row(row)


def test_survshap_grid_from_single_horizon_has_two_points():
    grid = densify_survshap_eval_times([365.0])
    assert grid.size >= 2 and 365.0 in grid
