# -*- coding: utf-8 -*-
"""Survival CV method selection matches GUI labels."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, LeaveOneOut, ShuffleSplit, StratifiedKFold

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    CV_METHOD_K_FOLD,
    CV_METHOD_LEAVE_ONE_OUT,
    CV_METHOD_SHUFFLE_SPLIT,
    CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
)
from search_survival import SearchMethodSurvival  # noqa: E402
from survival_validation import EventStratifiedCV  # noqa: E402


def _search_with_events(cv_method: str, events: np.ndarray, cv_splits: int = 5):
    search = SearchMethodSurvival.__new__(SearchMethodSurvival)
    search.cv_method = cv_method
    search.cv_splits = cv_splits
    search.X_train = pd.DataFrame({'x': np.arange(len(events))})
    search.event_train = pd.Series(events)
    search._cv_policy_notes = []
    return search


def test_stratified_k_fold_uses_event_stratified_kfold():
    # Enough events/censors for 5 stratified folds
    events = np.array([1] * 20 + [0] * 20)
    search = _search_with_events(CV_METHOD_STRATIFIED_K_FOLD, events, cv_splits=5)
    cv = search.get_cv_object()
    assert isinstance(cv, EventStratifiedCV)
    assert isinstance(cv.base_cv, StratifiedKFold)
    assert cv.get_n_splits() == 5


def test_k_fold_is_plain_kfold_not_silently_stratified():
    events = np.array([1] * 20 + [0] * 20)
    search = _search_with_events(CV_METHOD_K_FOLD, events, cv_splits=5)
    cv = search.get_cv_object()
    assert isinstance(cv, KFold)
    assert not isinstance(cv, EventStratifiedCV)


def test_stratified_shuffle_split_is_event_stratified():
    events = np.array([1] * 20 + [0] * 20)
    search = _search_with_events(CV_METHOD_STRATIFIED_SHUFFLE_SPLIT, events, cv_splits=3)
    cv = search.get_cv_object()
    assert isinstance(cv, EventStratifiedCV)
    assert cv.get_n_splits() == 3


def test_shuffle_split_event_stratified_when_possible():
    events = np.array([1] * 20 + [0] * 20)
    search = _search_with_events(CV_METHOD_SHUFFLE_SPLIT, events, cv_splits=3)
    cv = search.get_cv_object()
    assert isinstance(cv, EventStratifiedCV)
    assert cv.get_n_splits() == 3


def test_stratified_k_fold_falls_back_to_kfold_only_for_one_event_status():
    events = np.zeros(20, dtype=int)
    search = _search_with_events(CV_METHOD_STRATIFIED_K_FOLD, events, cv_splits=5)
    cv = search.get_cv_object()
    assert isinstance(cv, KFold)
    assert not isinstance(cv, EventStratifiedCV)


def test_stratified_k_fold_kept_with_fewer_events_than_folds():
    # 60 subjects, 4 events, 5 folds: each event in its own fold, no warning.
    import warnings

    events = np.array([1] * 4 + [0] * 56)
    search = _search_with_events(CV_METHOD_STRATIFIED_K_FOLD, events, cv_splits=5)
    cv = search.get_cv_object()
    assert isinstance(cv, EventStratifiedCV)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        folds = list(cv.split(search.X_train))
    assert len(folds) == 5
    assert sorted(int(events[test].sum()) for _, test in folds) == [0, 1, 1, 1, 1]


def test_leave_one_out():
    events = np.array([1] * 5 + [0] * 5)
    search = _search_with_events(CV_METHOD_LEAVE_ONE_OUT, events, cv_splits=5)
    cv = search.get_cv_object()
    assert isinstance(cv, LeaveOneOut)


def test_unknown_cv_method_uses_shuffle_split():
    events = np.array([1] * 10 + [0] * 10)
    search = _search_with_events('Not A Real Method', events, cv_splits=4)
    cv = search.get_cv_object()
    assert isinstance(cv, ShuffleSplit)
    assert cv.get_n_splits() == 4
