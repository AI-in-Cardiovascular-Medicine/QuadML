"""Tests for mode-specific cross-validation method choices."""

import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    CV_METHOD_CHOICES,
    CV_METHOD_CHOICES_CLASSIFICATION,
    CV_METHOD_CHOICES_REGRESSION,
    CV_METHOD_CHOICES_SURVIVAL,
    CV_METHOD_K_FOLD,
    CV_METHOD_LEAVE_ONE_OUT,
    CV_METHOD_SHUFFLE_SPLIT,
    CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
    HyperparameterTuningGUI,
    bootstrap_ci_ui_visible_for_mode,
    cv_method_choices_for_mode,
    default_cv_method_for_mode,
)


def test_regression_cv_choices_are_k_fold_and_shuffle_split():
    choices = cv_method_choices_for_mode('regression')
    assert choices == CV_METHOD_CHOICES_REGRESSION
    assert choices == (CV_METHOD_K_FOLD, CV_METHOD_SHUFFLE_SPLIT)


def test_classification_cv_choices_are_stratified_only():
    choices = cv_method_choices_for_mode('classification')
    assert choices == CV_METHOD_CHOICES_CLASSIFICATION
    assert choices == (CV_METHOD_STRATIFIED_K_FOLD, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT)


def test_survival_cv_choices_are_stratified_only():
    choices = cv_method_choices_for_mode('survival')
    assert choices == CV_METHOD_CHOICES_SURVIVAL
    assert choices == (CV_METHOD_STRATIFIED_K_FOLD, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT)


def test_every_offered_method_is_recognised():
    for mode in ('classification', 'regression', 'survival'):
        assert set(cv_method_choices_for_mode(mode)) <= set(CV_METHOD_CHOICES)


def test_survival_cv_method_descriptions_mention_event_stratification():
    class _Parent:
        current_mode = 'survival'

    gui = HyperparameterTuningGUI.__new__(HyperparameterTuningGUI)
    gui.parent = _Parent()
    stratified = gui.get_cv_method_description(CV_METHOD_STRATIFIED_K_FOLD)
    shuffle = gui.get_cv_method_description(CV_METHOD_STRATIFIED_SHUFFLE_SPLIT)

    assert 'event' in stratified.lower()
    assert 'Survival' in stratified
    assert 'event vs censor' in shuffle.lower()
    assert 'Survival' in shuffle


def test_classification_cv_descriptions_mention_roc_auc():
    class _Parent:
        current_mode = 'classification'

    gui = HyperparameterTuningGUI.__new__(HyperparameterTuningGUI)
    gui.parent = _Parent()
    for method in (CV_METHOD_STRATIFIED_K_FOLD, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT):
        text = gui.get_cv_method_description(method)
        assert 'No detailed information' not in text
        assert 'ROC-AUC' in text


def test_default_cv_method_per_mode():
    assert default_cv_method_for_mode('classification') == CV_METHOD_STRATIFIED_K_FOLD
    assert default_cv_method_for_mode('survival') == CV_METHOD_STRATIFIED_K_FOLD
    assert default_cv_method_for_mode('regression') == CV_METHOD_K_FOLD
    assert default_cv_method_for_mode('clustering') == CV_METHOD_SHUFFLE_SPLIT


def test_bootstrap_ci_ui_visible_for_supervised_modes():
    assert bootstrap_ci_ui_visible_for_mode('classification')
    assert bootstrap_ci_ui_visible_for_mode('regression')
    assert bootstrap_ci_ui_visible_for_mode('survival')
    assert not bootstrap_ci_ui_visible_for_mode('clustering')
