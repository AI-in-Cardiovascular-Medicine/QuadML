# -*- coding: utf-8 -*-
"""Evaluation horizon presets, parsing, and resolve helpers."""
from __future__ import annotations

import numpy as np
import pytest


def test_parse_custom_eval_times_days():
    from survival_config import parse_custom_eval_times_days

    assert parse_custom_eval_times_days('30, 90, 180') == [30.0, 90.0, 180.0]
    assert parse_custom_eval_times_days('365; 30') == [30.0, 365.0]
    with pytest.raises(ValueError):
        parse_custom_eval_times_days('')
    with pytest.raises(ValueError):
        parse_custom_eval_times_days('abc')


def test_eval_times_candidates_for_mode():
    from survival_config import (
        DEFAULT_EVAL_TIMES,
        DEFAULT_EVAL_HORIZON_MODE,
        SHORT_TERM_EVAL_TIMES,
        EVAL_HORIZON_MODE_AUTO,
        EVAL_HORIZON_MODE_CLINICAL,
        EVAL_HORIZON_MODE_CUSTOM,
        EVAL_HORIZON_MODE_SHORT,
        eval_times_candidates_for_mode,
    )

    assert DEFAULT_EVAL_HORIZON_MODE == EVAL_HORIZON_MODE_AUTO

    assert eval_times_candidates_for_mode(EVAL_HORIZON_MODE_CLINICAL) == list(DEFAULT_EVAL_TIMES)
    assert eval_times_candidates_for_mode(EVAL_HORIZON_MODE_SHORT) == list(SHORT_TERM_EVAL_TIMES)
    assert eval_times_candidates_for_mode(EVAL_HORIZON_MODE_AUTO) is None
    assert eval_times_candidates_for_mode(
        EVAL_HORIZON_MODE_CUSTOM, custom_text='30, 90',
    ) == [30.0, 90.0]


def test_labels_for_eval_times():
    from survival_config import labels_for_eval_times

    assert labels_for_eval_times([30.0, 365.0, 730.0]) == ['30d', '1y', '2y']
    assert labels_for_eval_times([45.0]) == ['45d']


def test_resolve_clinical_clips_to_followup():
    from survival_metrics import resolve_eval_times_for_mode

    # Max follow-up about 400 days: keep 365 only from clinical grid if >=2 needed,
    # otherwise auto fractions.
    duration = np.array([100.0, 200.0, 400.0])
    times = resolve_eval_times_for_mode(
        duration, mode='clinical_1y5y', eval_times=[365.0, 730.0, 1095.0],
    )
    assert len(times) >= 1
    assert float(np.max(times)) < 400.0


def test_resolve_auto_from_followup():
    """Auto mode spreads 5 horizons across the 10th-90th percentile of
    follow-up (no event array here, so all durations are used), well below
    the tail where few subjects remain at risk."""
    from survival_metrics import resolve_eval_times_for_mode

    duration = np.array([10.0, 50.0, 100.0])
    times = resolve_eval_times_for_mode(duration, mode='auto')
    assert len(times) >= 2
    assert float(np.max(times)) < 100.0
    assert float(np.min(times)) > 10.0


def test_resolve_auto_uses_event_times_only_when_given():
    """With an event array, percentiles come from event times, not all
    follow-up (censored durations should not shift the horizons)."""
    from survival_metrics import resolve_eval_times_for_mode

    duration = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 9000.0])
    event = np.array([1, 1, 1, 1, 1, 0])  # the huge censored tail must be ignored
    times = resolve_eval_times_for_mode(duration, event_train=event, mode='auto')
    assert len(times) >= 2
    assert float(np.max(times)) < 50.0


def test_resolve_short_term():
    from survival_metrics import resolve_eval_times_for_mode

    duration = np.linspace(50.0, 800.0, 40)
    times = resolve_eval_times_for_mode(duration, mode='short_term')
    assert list(times) == [30.0, 90.0, 180.0, 365.0]


def test_labels_for_times_uses_config():
    from survival_metrics import _labels_for_times

    assert _labels_for_times([30.0, 90.0, 180.0, 365.0]) == ['30d', '90d', '180d', '1y']
