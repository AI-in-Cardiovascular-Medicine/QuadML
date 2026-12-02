# -*- coding: utf-8 -*-
"""Tests for survival event-stratified splitting and split summaries."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_validation import (  # noqa: E402
    can_stratify_on_events,
    EventStratifiedCV,
    resolve_event_positive,
    split_event_summary_result_columns,
    stratified_train_test_indices,
    survival_split_event_summary,
)
from sklearn.model_selection import StratifiedKFold  # noqa: E402


def test_resolve_event_positive_override():
    assert resolve_event_positive('censor', override=1) == 1
    assert resolve_event_positive('event', override=0) == 0
    assert resolve_event_positive('censor', override=None) == 0
    assert resolve_event_positive('event_status', override=None) == 1


def test_stratified_split_preserves_event_rate():
    rng = np.random.RandomState(0)
    events = np.array([1] * 40 + [0] * 60)
    rng.shuffle(events)
    train_idx, test_idx, used = stratified_train_test_indices(
        len(events), events, test_frac=0.3, random_state=42,
    )
    assert used is True
    assert len(train_idx) + len(test_idx) == len(events)
    assert len(set(train_idx) & set(test_idx)) == 0
    train_rate = events[train_idx].mean()
    test_rate = events[test_idx].mean()
    assert abs(train_rate - 0.4) < 0.05
    assert abs(test_rate - 0.4) < 0.05


def test_stratified_split_fallback_single_class():
    events = np.ones(20, dtype=int)
    train_idx, test_idx, used = stratified_train_test_indices(
        len(events), events, test_frac=0.25, random_state=42,
    )
    assert used is False
    assert len(train_idx) + len(test_idx) == 20
    assert can_stratify_on_events(events) is False


def test_can_stratify_requires_enough_events_per_fold():
    events = np.array([1] * 3 + [0] * 20)
    assert can_stratify_on_events(events, n_splits=2) is True
    assert can_stratify_on_events(events, n_splits=3) is True
    assert can_stratify_on_events(events, n_splits=4) is False


def test_event_stratified_cv_ignores_structured_y():
    events = np.array([1] * 10 + [0] * 10)
    structured_y = np.array(
        [(float(t), bool(e)) for t, e in zip(range(20), events)],
        dtype=[('time', 'f8'), ('event', '?')],
    )
    cv = EventStratifiedCV(events, StratifiedKFold(n_splits=2, shuffle=True, random_state=0))
    x = np.zeros((20, 2))
    for train_ix, test_ix in cv.split(x, structured_y):
        assert len(train_ix) == 10
        assert len(test_ix) == 10
        assert events[train_ix].sum() == 5
        assert events[test_ix].sum() == 5

    summary = survival_split_event_summary(
        np.array([1, 1, 0, 0, 1]),
        np.array([1, 0]),
    )
    train_cols, test_cols = split_event_summary_result_columns(summary)
    assert train_cols['Observed events | Train'] == 3
    assert test_cols['Observed events | Test'] == 1
    assert train_cols['Censoring % | Train'] == 40.0
    assert test_cols['Censoring % | Test'] == 50.0
