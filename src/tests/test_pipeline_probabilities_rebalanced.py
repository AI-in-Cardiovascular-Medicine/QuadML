# -*- coding: utf-8 -*-
"""Prevalence effective-prior gates on pipeline rebalancing, not the mode flag."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.classification_threshold import (  # noqa: E402
    DECISION_THRESHOLD_PREVALENCE,
    decision_threshold_source_description,
    pipeline_probabilities_rebalanced,
    resolve_train_decision_threshold,
)


class _FakeSMOTE:
    """Minimal stand-in so tests do not require imblearn."""


def test_plain_classifier_not_rebalanced():
    pipe = Pipeline([('classifier', ExtraTreesClassifier(n_estimators=5, random_state=0))])
    assert not pipeline_probabilities_rebalanced(pipe)


def test_class_weight_balanced_is_rebalanced():
    pipe = Pipeline([
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=200)),
    ])
    assert pipeline_probabilities_rebalanced(pipe)


def test_smote_sampler_step_is_rebalanced_without_imblearn():
    pipe = Pipeline([
        ('sampler', _FakeSMOTE()),
        ('classifier', ExtraTreesClassifier(n_estimators=5, random_state=0)),
    ])
    assert pipeline_probabilities_rebalanced(pipe)


def test_outlier_sampler_alone_is_not_rebalanced():
    pipe = Pipeline([
        ('outlier_sampler', _FakeSMOTE()),
        ('classifier', ExtraTreesClassifier(n_estimators=5, random_state=0)),
    ])
    assert not pipeline_probabilities_rebalanced(pipe)


def test_scale_pos_weight_not_one_is_rebalanced():
    class _XGBLike:
        def get_params(self, deep=False):
            return {'scale_pos_weight': 4.0}

    pipe = Pipeline([('classifier', _XGBLike())])
    assert pipeline_probabilities_rebalanced(pipe)


def test_prevalence_uses_effective_prior_only_when_rebalanced():
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    y_score = np.full(10, 0.46)
    p_raw, _ = resolve_train_decision_threshold(
        DECISION_THRESHOLD_PREVALENCE,
        y_true=y_true,
        y_score=y_score,
        pos_label=1,
        probabilities_rebalanced=False,
    )
    p_eff, _ = resolve_train_decision_threshold(
        DECISION_THRESHOLD_PREVALENCE,
        y_true=y_true,
        y_score=y_score,
        pos_label=1,
        probabilities_rebalanced=True,
    )
    assert abs(p_raw - 0.3) < 1e-9
    assert abs(p_eff - 0.46) < 1e-9
    assert 'rebalanced' in decision_threshold_source_description(
        DECISION_THRESHOLD_PREVALENCE, probabilities_rebalanced=True,
    ).lower()
