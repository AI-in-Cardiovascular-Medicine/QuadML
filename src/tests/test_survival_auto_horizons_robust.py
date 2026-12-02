# -*- coding: utf-8 -*-
"""Auto horizons are whole days, a single horizon is kept, and horizons sharing a
day label are merged."""
import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_metrics import (  # noqa: E402
    resolve_eval_times_with_notes,
    suggest_eval_times_from_followup,
)


def test_tied_event_times_give_single_horizon():
    duration = np.r_[np.full(90, 365.25), np.linspace(400, 2000, 10)]
    event = np.r_[np.ones(90), np.zeros(10)].astype(int)
    assert list(suggest_eval_times_from_followup(duration, event)) == [365.0]


def test_single_user_horizon_kept():
    times, notes = resolve_eval_times_with_notes(np.linspace(1, 3000, 50), [365.0])
    assert list(times) == [365.0]
    assert not any('switched' in n for n in notes)


def test_percentile_horizons_are_whole_days():
    rng = np.random.RandomState(0)
    duration = rng.uniform(10, 3000, 300)
    times = suggest_eval_times_from_followup(duration, np.ones(300, dtype=int))
    assert len(times) == 5
    assert np.all(times == np.round(times))


def test_horizons_with_same_label_are_merged():
    times, notes = resolve_eval_times_with_notes(np.linspace(1, 3000, 50), [100.0, 400.2, 400.4, 900.0])
    assert list(times) == [100.0, 400.2, 900.0]
    assert any('Merged 1 horizon' in n for n in notes)
