# -*- coding: utf-8 -*-
"""Tests for survival (event, time) label parsing in FeatureSelector."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_named_duration_event_columns():
    from shared.pipeline.feature_selector import _survival_event_time_from_target

    y = pd.DataFrame({
        'duration': [10.0, 20.0, 30.0],
        'event': [1, 0, 1],
    })
    event, time = _survival_event_time_from_target(y)
    np.testing.assert_array_equal(event, np.array([True, False, True]))
    np.testing.assert_allclose(time, np.array([10.0, 20.0, 30.0]))


def test_named_columns_ignore_physical_order():
    from shared.pipeline.feature_selector import _survival_event_time_from_target

    y = pd.DataFrame({
        'event': [0, 1, 1],
        'duration': [5.0, 15.0, 25.0],
    })
    event, time = _survival_event_time_from_target(y)
    np.testing.assert_array_equal(event, np.array([False, True, True]))
    np.testing.assert_allclose(time, np.array([5.0, 15.0, 25.0]))


def test_user_file_selection_column_names_preferred():
    """File Selection duration/event names win over positional order."""
    from shared.pipeline.feature_selector import _survival_event_time_from_target

    # Intentionally swapped column order vs QuadML positional convention.
    y = pd.DataFrame({
        'death_flag': [1, 0, 1],
        'OS_months': [10.0, 20.0, 30.0],
    })
    event, time = _survival_event_time_from_target(
        y,
        duration_column='OS_months',
        event_column='death_flag',
    )
    np.testing.assert_array_equal(event, np.array([True, False, True]))
    np.testing.assert_allclose(time, np.array([10.0, 20.0, 30.0]))


def test_unknown_names_do_not_guess_aliases():
    """Without roles, non-canonical names fall back to positional duration,event."""
    from shared.pipeline.feature_selector import _survival_event_time_from_target

    y = pd.DataFrame({
        'OS_months': [10.0, 20.0],
        'death_flag': [1, 0],
    })
    # No roles means positional: col0 duration, col1 event
    event, time = _survival_event_time_from_target(y)
    np.testing.assert_allclose(time, np.array([10.0, 20.0]))
    np.testing.assert_array_equal(event, np.array([True, False]))


def test_unnamed_frame_matches_build_survival_y_frame_order():
    from shared.pipeline.feature_selector import _survival_event_time_from_target

    y = pd.DataFrame({
        0: [10.0, 20.0, 30.0],
        1: [1, 0, 1],
    })
    event, time = _survival_event_time_from_target(y)
    np.testing.assert_array_equal(event, np.array([True, False, True]))
    np.testing.assert_allclose(time, np.array([10.0, 20.0, 30.0]))


def test_numpy_2d_matches_build_survival_y_frame_order():
    from shared.pipeline.feature_selector import _survival_event_time_from_target

    arr = np.column_stack([
        np.array([10.0, 20.0, 30.0]),
        np.array([1, 0, 1]),
    ])
    event, time = _survival_event_time_from_target(arr)
    np.testing.assert_array_equal(event, np.array([True, False, True]))
    np.testing.assert_allclose(time, np.array([10.0, 20.0, 30.0]))


def test_consistent_with_build_survival_y_frame():
    sys.path.insert(0, os.path.join(_CODE_DIR, 'survival_analysis'))
    from shared.pipeline.feature_selector import _survival_event_time_from_target
    from survival_estimator import build_survival_y_frame

    duration = pd.Series([100.0, 200.0, 300.0])
    event_s = pd.Series([0, 1, 1])
    y = build_survival_y_frame(duration, event_s)

    event, time = _survival_event_time_from_target(y)
    np.testing.assert_array_equal(event, np.array([False, True, True]))
    np.testing.assert_allclose(time, duration.values)

    y_unnamed = pd.DataFrame(y.to_numpy())
    event2, time2 = _survival_event_time_from_target(y_unnamed)
    np.testing.assert_array_equal(event2, event)
    np.testing.assert_allclose(time2, time)


def test_survival_select_k_best_score_func_is_picklable():
    """Fitted SelectKBest must joblib-dump (pipeline export after search)."""
    import io

    import joblib
    from sklearn.feature_selection import SelectKBest

    from shared.pipeline.feature_selector import _make_survival_univariate_cox_score_func

    score_func = _make_survival_univariate_cox_score_func('OS_months', 'death_flag')
    selector = SelectKBest(score_func=score_func, k=1)
    buf = io.BytesIO()
    joblib.dump(selector, buf)
    buf.seek(0)
    roundtrip = joblib.load(buf)
    assert roundtrip.score_func.duration_column == 'OS_months'
    assert roundtrip.score_func.event_column == 'death_flag'


def test_survival_cindex_scorer_is_picklable():
    import io

    import joblib

    from shared.pipeline.feature_selector import _make_survival_cindex_scorer

    scorer = _make_survival_cindex_scorer('duration', 'event')
    buf = io.BytesIO()
    joblib.dump(scorer, buf)
    buf.seek(0)
    roundtrip = joblib.load(buf)
    assert roundtrip.duration_column == 'duration'
    assert roundtrip.event_column == 'event'
