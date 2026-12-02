# -*- coding: utf-8 -*-
"""Multiclass XGBoost class weights are computed from the rows the model receives,
so in-pipeline row cleaning does not break the fit (weights 80 vs rows 76)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.classification_imbalance import (  # noqa: E402
    BalancedXGBClassifier,
    balanced_xgboost_classifier,
)


def _data(n=120, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list('abcd'))
    y = pd.Series(np.repeat([0, 1, 2], [70, 30, 20]))
    X.iloc[:6] = 25.0  # rows the sample-level detector drops
    return X, y


def test_grid_search_with_row_cleaning_fits():
    import classification.search_classification as sc
    from xgboost import XGBClassifier

    X, y = _data()
    clf = balanced_xgboost_classifier(XGBClassifier(random_state=0, n_estimators=10))
    pipe = sc.MainPipeline.get_pipeline(
        'median', 'Simple Imputation', {}, 'None', {}, 'None', {}, clf, 4,
        cleaning_feature_level_method='Isolation Forest',
    )
    assert 'outlier_sampler' in pipe.named_steps
    search = GridSearchCV(pipe, {'classifier__max_depth': [2, 3]}, cv=StratifiedKFold(3), error_score='raise')
    search.fit(X, y)
    assert search.predict_proba(X).shape == (len(X), 3)


def test_weights_are_balanced_and_settings_kept():
    from xgboost import XGBClassifier

    X, y = _data()
    clf = balanced_xgboost_classifier(XGBClassifier(random_state=0, n_estimators=10, max_depth=3))
    assert isinstance(clf, XGBClassifier) and clf.get_params()['max_depth'] == 3
    assert clone(clf).get_params()['max_depth'] == 3
    fitted = clf.fit(X, y)
    restored = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_allclose(restored.predict_proba(X), fitted.predict_proba(X))
    # Balanced weights give the same model as passing them explicitly.
    from sklearn.utils.class_weight import compute_sample_weight

    explicit = XGBClassifier(random_state=0, n_estimators=10, max_depth=3).fit(
        X, y, sample_weight=compute_sample_weight('balanced', y),
    )
    np.testing.assert_allclose(fitted.predict_proba(X), explicit.predict_proba(X), rtol=1e-6)
    assert isinstance(fitted, BalancedXGBClassifier)
