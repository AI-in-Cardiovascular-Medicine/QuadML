# -*- coding: utf-8 -*-
"""Classification CV for ROC-AUC tuning: always stratified, folds capped by the
smallest class, all-NaN searches fail, no Leave One Out."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    LeaveOneOut,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from classification.classification_imbalance import (
    SHUFFLE_SPLIT_TEST_SIZE,
    check_cv_scores_finite,
    format_classification_ranking_note,
    resolve_effective_cv_method,
    stratified_cv_settings,
)
from classification.search_classification import SearchMethod
from shared.gui.hyperparameter_tuning_gui import (
    CV_METHOD_K_FOLD,
    CV_METHOD_LEAVE_ONE_OUT,
    CV_METHOD_SHUFFLE_SPLIT,
    CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
    cv_method_choices_for_mode,
    normalize_cv_method,
)


def _search_stub(user_cv_method, y, cv_splits=5):
    stub = SearchMethod.__new__(SearchMethod)
    stub.user_cv_method = normalize_cv_method(user_cv_method)
    stub.cv_method = stub.user_cv_method
    stub.cv_splits = cv_splits
    stub.y_train = pd.Series(y)
    stub._setup_stratified_cv()
    return stub


# 1. Always stratified (legacy K-Fold / Shuffle Split / LOO configs included)
@pytest.mark.parametrize('user, effective, cv_type', [
    (CV_METHOD_K_FOLD, CV_METHOD_STRATIFIED_K_FOLD, StratifiedKFold),
    (CV_METHOD_SHUFFLE_SPLIT, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT, StratifiedShuffleSplit),
    (CV_METHOD_STRATIFIED_K_FOLD, CV_METHOD_STRATIFIED_K_FOLD, StratifiedKFold),
    (CV_METHOD_STRATIFIED_SHUFFLE_SPLIT, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT, StratifiedShuffleSplit),
    (CV_METHOD_LEAVE_ONE_OUT, CV_METHOD_STRATIFIED_K_FOLD, StratifiedKFold),
])
def test_cv_always_stratified(user, effective, cv_type):
    stub = _search_stub(user, [0] * 50 + [1] * 50)
    assert stub.cv_method == effective
    assert isinstance(stub.get_cv_object(), cv_type)


def test_every_validation_fold_has_every_class():
    y = np.array([0] * 80 + [1] * 36 + [2] * 4)
    X = np.zeros((len(y), 1))
    for user in (CV_METHOD_STRATIFIED_K_FOLD, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT):
        stub = _search_stub(user, y)
        for _, val in stub.get_cv_object().split(X, y):
            assert set(y[val]) == {0, 1, 2}, user


# 2. Fold cap and minimum class size
def test_folds_capped_at_smallest_class(capsys):
    stub = _search_stub(CV_METHOD_STRATIFIED_K_FOLD, [0] * 80 + [1] * 3, cv_splits=5)
    assert stub.cv_splits == 3
    assert stub.get_cv_object().get_n_splits() == 3
    assert 'CV folds reduced from 5 to 3' in capsys.readouterr().out


def test_folds_not_capped_when_classes_large_enough():
    settings = stratified_cv_settings([0] * 50 + [1] * 10, 5, CV_METHOD_STRATIFIED_K_FOLD)
    assert settings['n_splits'] == 5


def test_shuffle_split_validation_fraction_raised_for_rare_class():
    settings = stratified_cv_settings([0] * 90 + [1] * 4, 5, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT)
    assert settings['test_size'] == pytest.approx(0.25)
    settings = stratified_cv_settings([0] * 90 + [1] * 40, 5, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT)
    assert settings['test_size'] == SHUFFLE_SPLIT_TEST_SIZE


def test_class_with_fewer_than_two_samples_stops():
    with pytest.raises(ValueError, match="Class\\(es\\) 2 have fewer than 2 samples"):
        _search_stub(CV_METHOD_STRATIFIED_K_FOLD, [0] * 40 + [1] * 20 + [2])


# 3. All-NaN CV scores fail the combination
def test_all_nan_cv_scores_raise():
    X, y = make_classification(n_samples=20, random_state=0)
    search = GridSearchCV(
        LogisticRegression(), {'C': [0.1, 1.0, 10.0]}, cv=LeaveOneOut(), scoring='roc_auc',
    )
    with pytest.warns(Warning):
        search.fit(X, y)
    with pytest.raises(ValueError, match='All 3 hyperparameter candidate'):
        check_cv_scores_finite(search, 'roc_auc')


def test_partial_nan_cv_scores_allowed():
    class _Search:
        cv_results_ = {'mean_test_score': np.array([np.nan, 0.8, 0.7])}

    check_cv_scores_finite(_Search(), 'roc_auc')


def test_finite_cv_scores_pass():
    X, y = make_classification(n_samples=60, random_state=0)
    search = GridSearchCV(
        LogisticRegression(), {'C': [0.1, 1.0]}, cv=StratifiedKFold(3), scoring='roc_auc',
    ).fit(X, y)
    check_cv_scores_finite(search, 'roc_auc')


# 4. No Test-F1 ranking
def test_unranked_note_without_cv_scores():
    for holdout in ('Test', 'External'):
        note = format_classification_ranking_note(holdout=holdout, uses_cv_rank=False)
        assert 'not ranked' in note
        assert 'F1' not in note


# 5. No Leave One Out in classification
def test_leave_one_out_not_offered_for_classification():
    assert CV_METHOD_LEAVE_ONE_OUT not in cv_method_choices_for_mode('classification')


def test_legacy_leave_one_out_config_runs_stratified():
    assert resolve_effective_cv_method(CV_METHOD_LEAVE_ONE_OUT) == CV_METHOD_STRATIFIED_K_FOLD
