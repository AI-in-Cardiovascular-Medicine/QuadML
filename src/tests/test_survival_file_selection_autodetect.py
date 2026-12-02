# -*- coding: utf-8 -*-
"""Survival File Selection auto-detect for duration/event column names."""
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


def test_short_hint_os_does_not_match_hospital():
    from survival_validation import _column_name_has_any_hint
    from survival_config import TIME_NAME_HINTS

    assert _column_name_has_any_hint('os_months', TIME_NAME_HINTS)
    assert _column_name_has_any_hint('OS', TIME_NAME_HINTS)
    assert not _column_name_has_any_hint('hospital', TIME_NAME_HINTS)
    assert not _column_name_has_any_hint('cost', TIME_NAME_HINTS)


def test_suggest_time_prefers_named_duration():
    from survival_validation import suggest_time_column

    df = pd.DataFrame({
        'hospital_id': np.arange(20),
        'age': np.linspace(40, 80, 20),
        'OS_months': np.linspace(10, 100, 20),
        'noise': np.linspace(1, 20, 20),
    })
    assert suggest_time_column(df) == 'OS_months'


def test_suggest_event_prefers_death_flag_over_random_binary():
    from survival_validation import suggest_event_column

    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        'OS_months': np.linspace(10, 100, 30),
        'random_bin': rng.integers(0, 2, size=30),
        'death_flag': rng.integers(0, 2, size=30),
    })
    assert suggest_event_column(df, exclude=['OS_months']) == 'death_flag'


def test_suggest_event_finds_censor_column():
    from survival_validation import suggest_event_column

    df = pd.DataFrame({
        'duration': np.linspace(5, 50, 20),
        'censored': [0, 1] * 10,
    })
    assert suggest_event_column(df, exclude=['duration']) == 'censored'


def test_manual_override_roles_used_by_feature_selector_parser():
    """User File Selection names are authoritative for FS label parsing."""
    from shared.pipeline.feature_selector import _survival_event_time_from_target

    y = pd.DataFrame({
        'death_flag': [1, 0, 1],
        'OS_months': [12.0, 24.0, 36.0],
    })
    event, time = _survival_event_time_from_target(
        y, duration_column='OS_months', event_column='death_flag',
    )
    np.testing.assert_array_equal(event, np.array([True, False, True]))
    np.testing.assert_allclose(time, [12.0, 24.0, 36.0])


def test_suggest_time_keeps_column_with_zero_durations():
    from survival_validation import suggest_time_column

    df = pd.DataFrame({
        'age': [50, 60, 70, 55, 65],
        'time': [0.0, 12.0, 30.0, 0.0, 45.0],
        'event': [1, 0, 1, 1, 0],
    })
    assert suggest_time_column(df) == 'time'


def test_suggest_time_returns_none_without_named_duration():
    from survival_validation import suggest_time_column

    df = pd.DataFrame({'age': [50, 60, 70, 55], 'bmi': [22.0, 30.0, 27.0, 25.0], 'event': [1, 0, 1, 0]})
    assert suggest_time_column(df) is None


def test_suggest_time_skips_negative_or_all_zero():
    from survival_validation import suggest_time_column

    df = pd.DataFrame({
        'time': [-1.0, 5.0, 8.0, 9.0],
        'followup': [0.0, 0.0, 0.0, 0.0],
        'event': [1, 0, 1, 0],
    })
    assert suggest_time_column(df) is None


def test_suggest_event_rejects_probability_column():
    from survival_validation import suggest_event_column

    df = pd.DataFrame({
        'time': [5.0, 9.0, 12.0, 20.0, 30.0, 41.0],
        'event_probability': [0.1, 0.3, 0.7, 0.8, 0.2, 0.9],
    })
    assert suggest_event_column(df) is None


def test_suggest_event_returns_none_without_event_name():
    from survival_validation import suggest_event_column

    df = pd.DataFrame({'time': [5.0, 9.0, 12.0, 20.0], 'sex': [0, 1, 1, 0], 'diabetes': [1, 0, 0, 1]})
    assert suggest_event_column(df) is None


def test_non_binary_event_column_stops_instead_of_rounding():
    from survival_validation import validate_survival_dataframe

    rng = np.random.RandomState(0)
    df = pd.DataFrame({'time': rng.uniform(1, 100, 20), 'event': rng.uniform(0, 1, 20)})
    ok, message = validate_survival_dataframe(df, 'time', 'event')
    assert not ok and 'not 0/1' in message
    df['event'] = (df['event'] > 0.5).astype(float)
    assert validate_survival_dataframe(df, 'time', 'event')[0]
