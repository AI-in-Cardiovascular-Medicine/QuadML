# -*- coding: utf-8 -*-
"""build_survival_frame can skip re-validation when caller already validated."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_validation import (  # noqa: E402
    SurvivalColumnRoles,
    build_survival_frame,
    validate_survival_dataframe,
)


def _tiny_survival_df(n: int = 12) -> pd.DataFrame:
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        'time': rng.uniform(10.0, 500.0, size=n),
        'event': rng.binomial(1, 0.6, size=n),
        'x1': rng.normal(size=n),
        'x2': rng.normal(size=n),
    })


def test_build_survival_frame_validate_true_rejects_bad_data():
    df = _tiny_survival_df()
    df.loc[:, 'time'] = -1.0
    roles = SurvivalColumnRoles('time', 'event', event_positive=1)
    try:
        build_survival_frame(df, roles, validate=True)
        assert False, 'expected ValueError'
    except ValueError as exc:
        assert 'positive' in str(exc).lower() or 'duration' in str(exc).lower()


def test_build_survival_frame_validate_false_skips_checks(monkeypatch):
    import survival_validation as sv

    calls = {'n': 0}
    original = sv.validate_survival_dataframe

    def _counting(*args, **kwargs):
        calls['n'] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(sv, 'validate_survival_dataframe', _counting)

    df = _tiny_survival_df()
    roles = SurvivalColumnRoles('time', 'event', event_positive=1)
    X, duration, event, _ = build_survival_frame(df, roles, validate=False)
    assert calls['n'] == 0
    assert len(X) == len(duration) == len(event)

    build_survival_frame(df, roles, validate=True)
    assert calls['n'] == 1


def test_validate_survival_dataframe_ok_on_tiny_frame():
    df = _tiny_survival_df()
    ok, msg = validate_survival_dataframe(df, 'time', 'event', event_positive=1)
    assert ok is True


def test_zero_durations_replaced_with_point_one():
    from survival_validation import ZERO_DURATION_REPLACEMENT, replace_zero_durations

    df = _tiny_survival_df(n=12)
    df.loc[0, 'time'] = 0.0
    df.loc[1, 'time'] = 0.0
    roles = SurvivalColumnRoles('time', 'event', event_positive=1)

    ok, msg = validate_survival_dataframe(df, 'time', 'event', event_positive=1)
    assert ok is True
    assert '0' in msg and str(ZERO_DURATION_REPLACEMENT) in msg

    X, duration, event, _ = build_survival_frame(df, roles, validate=True)
    assert len(X) == 12
    assert float((duration == 0).sum()) == 0.0
    assert float((duration == ZERO_DURATION_REPLACEMENT).sum()) == 2.0

    replaced, n_zero = replace_zero_durations(pd.Series([0.0, 5.0, 0.0]))
    assert n_zero == 2
    assert list(replaced) == [ZERO_DURATION_REPLACEMENT, 5.0, ZERO_DURATION_REPLACEMENT]
