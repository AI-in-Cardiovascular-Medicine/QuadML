# -*- coding: utf-8 -*-
"""A horizon before the shortest test follow-up is left out (empty); the other
horizons keep their td-AUC, IBS and Brier values."""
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
from sksurv.metrics import brier_score, cumulative_dynamic_auc  # noqa: E402
from sksurv.metrics import integrated_brier_score as sksurv_ibs  # noqa: E402
from sksurv.util import Surv  # noqa: E402

import survival_metrics as sm  # noqa: E402

EARLY, LATER = 5.0, [50.0, 100.0, 150.0]
TIMES = [EARLY] + LATER


def _cohorts(seed=0):
    rng = np.random.RandomState(seed)
    d_tr, e_tr = rng.exponential(100, 300) + 1, rng.binomial(1, 0.6, 300)
    d_te, e_te = rng.exponential(100, 150) + 20, rng.binomial(1, 0.6, 150)  # min follow-up > EARLY
    risk = -d_te + rng.normal(0, 40, 150)
    surv = np.clip(np.exp(-np.outer(np.exp(risk / 100), TIMES) / 200), 0, 1)
    return d_tr, e_tr, d_te, e_te, risk, surv


def _y(d, e):
    return Surv.from_arrays(e.astype(bool), d)


def test_td_auc_keeps_later_horizons():
    d_tr, e_tr, d_te, e_te, risk, _ = _cohorts()
    got = sm.time_dependent_auc(d_tr, e_tr, d_te, e_te, risk, TIMES)
    values = list(got.values())
    assert np.isnan(values[0])
    expected, _ = cumulative_dynamic_auc(_y(d_tr, e_tr), _y(d_te, e_te), risk, LATER)
    np.testing.assert_allclose(values[1:], expected)


def test_ibs_uses_later_horizons():
    d_tr, e_tr, d_te, e_te, _, surv = _cohorts()
    got = sm.integrated_brier_score(d_tr, e_tr, d_te, e_te, surv, TIMES, duration_other=d_te)
    expected = sksurv_ibs(_y(d_tr, e_tr), _y(d_te, e_te), surv[:, 1:], LATER)
    assert got == pytest.approx(expected)


def test_single_early_horizon_is_empty_but_later_one_is_scored():
    d_tr, e_tr, d_te, e_te, _, surv = _cohorts()
    assert np.isnan(sm.brier_score_at_horizon(d_tr, e_tr, d_te, e_te, surv[:, :1], [EARLY]))
    got = sm.brier_score_at_horizon(d_tr, e_tr, d_te, e_te, surv[:, 1:2], [LATER[0]])
    _, expected = brier_score(_y(d_tr, e_tr), _y(d_te, e_te), surv[:, 1:2], [LATER[0]])
    assert got == pytest.approx(expected[0])


def test_all_horizons_too_early_gives_empty():
    d_tr, e_tr, d_te, e_te, risk, surv = _cohorts()
    assert all(np.isnan(v) for v in sm.time_dependent_auc(d_tr, e_tr, d_te, e_te, risk, [1.0, 2.0]).values())
    assert np.isnan(sm.integrated_brier_score(d_tr, e_tr, d_te, e_te, surv[:, :2] * 0 + 0.9, [1.0, 2.0]))


def test_split_evaluation_keeps_later_horizons():
    d_tr, e_tr, d_te, e_te, risk, surv = _cohorts()
    m = sm.evaluate_survival_predictions(
        d_tr, e_tr, d_te, e_te, risk, survival_probs_eval=surv, eval_times=TIMES,
    )
    auc = [v for k, v in m.items() if k.startswith('AUC ')]
    assert np.isnan(auc[0]) and np.isfinite(auc[1:]).all()
    assert np.isfinite(m['Integrated Brier Score'])


def test_report_names_early_horizon(capsys):
    d_tr, _, d_te, _, _, _ = _cohorts()
    sm.report_td_auc_horizons(d_tr, d_te, TIMES)
    assert 'before the shortest test follow-up' in capsys.readouterr().out


def test_horizons_before_first_event_dropped_from_run():
    d_tr, e_tr = np.array([10.0, 30.0, 60.0, 90.0]), np.array([0, 1, 1, 0])
    d_te, e_te = np.array([5.0, 40.0, 80.0]), np.array([0, 1, 0])  # first test event at 40
    times, notes = sm.drop_horizons_before_first_event([1.0, 35.0, 40.0, 70.0], [(d_tr, e_tr), (d_te, e_te)])
    assert times.tolist() == [40.0, 70.0]
    assert '[1, 35]' in notes[0] and '40' in notes[0]


def test_cohort_without_events_is_ignored():
    times, notes = sm.drop_horizons_before_first_event(
        [1.0, 70.0], [(np.array([10.0, 60.0]), np.array([0, 1])), (np.array([5.0]), np.array([0]))],
    )
    assert times.tolist() == [70.0] and notes


def test_search_drops_early_horizons_and_falls_back_to_auto():
    import pandas as pd
    from search_survival import SearchMethodSurvival

    rng = np.random.RandomState(0)
    search = SearchMethodSurvival.__new__(SearchMethodSurvival)
    search.duration_train = pd.Series(rng.uniform(30, 400, 100))
    search.event_train = pd.Series(rng.binomial(1, 0.6, 100))
    search.duration_test = pd.Series(rng.uniform(30, 400, 40))
    search.event_test = pd.Series(rng.binomial(1, 0.6, 40))
    search._eval_horizon_notes = []
    search.eval_times = [1.0, 100.0, 200.0]
    search._drop_eval_times_before_first_event()
    assert search.eval_times == [100.0, 200.0]
    assert any('before the first event' in n for n in search._eval_horizon_notes)

    search.eval_times = [1.0, 2.0]
    search._drop_eval_times_before_first_event()
    first = max(search.duration_train[search.event_train == 1].min(), search.duration_test[search.event_test == 1].min())
    assert search.eval_times and min(search.eval_times) >= first
    assert any('switched to auto' in n for n in search._eval_horizon_notes)
