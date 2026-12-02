# -*- coding: utf-8 -*-
"""Above 20,000 training rows the Support Vector Classifier is a Nystroem RBF
approximation + LinearSVC (as the SVR in regression). It takes the same parameters
as SVC, so the SVC search space, pins and the probability-free search are shared."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.classifiers import (  # noqa: E402
    Classifiers,
    NystroemSVC,
    SVC_MODEL_NAME,
    SVC_VARIANT_EXACT,
    SVC_VARIANT_NYSTROEM,
    svc_variant_for_training_size,
)


def test_variant_threshold():
    assert svc_variant_for_training_size(20_000) == SVC_VARIANT_EXACT
    assert svc_variant_for_training_size(20_001) == SVC_VARIANT_NYSTROEM


def test_accepts_every_svc_search_key():
    space = Classifiers().param_distributions[SVC_MODEL_NAME]
    keys = {k.replace('classifier__', '') for branch in space for k in branch}
    assert keys <= set(NystroemSVC().get_params())


def test_probability_free_search_then_refit_with_probabilities():
    X, y = make_classification(n_samples=3000, n_features=15, random_state=0)
    pipe = Pipeline([('scaling_method', StandardScaler()),
                     ('classifier', NystroemSVC(probability=False, n_components=200))])
    space = Classifiers().param_distributions[SVC_MODEL_NAME]
    search = RandomizedSearchCV(
        pipe, space, n_iter=4, scoring='roc_auc',
        cv=StratifiedKFold(3, shuffle=True, random_state=0), random_state=0,
    )
    search.fit(X, y)
    assert not hasattr(search.best_estimator_, 'predict_proba') or \
        not hasattr(search.best_estimator_.named_steps['classifier'], 'predict_proba')
    best = search.best_estimator_.set_params(classifier__probability=True).fit(X, y)
    proba = best.predict_proba(X[:10])
    assert proba.shape == (10, 2) and np.allclose(proba.sum(axis=1), 1)
    assert search.best_score_ > 0.8
    pickle.loads(pickle.dumps(best))


def test_multiclass_decision_function_shape():
    X, y = make_classification(n_samples=1500, n_features=10, n_informative=6,
                               n_classes=3, random_state=0)
    clf = NystroemSVC(n_components=100).fit(X, y)
    assert clf.decision_function(X[:5]).shape == (5, 3)
    assert clf.predict_proba(X[:5]).shape == (5, 3)


def test_only_rbf_kernel():
    with pytest.raises(ValueError):
        NystroemSVC(kernel='linear').fit(*make_classification(n_samples=100, random_state=0))
