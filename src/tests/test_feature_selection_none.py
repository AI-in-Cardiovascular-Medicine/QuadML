# -*- coding: utf-8 -*-
"""Feature Selection = None keeps every column (identity step)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'shared'), _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _toy_xy(n=20, p=4, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        rng.normal(size=(n, p)),
        columns=[f'feat_{i}' for i in range(p)],
    )
    y = pd.Series((rng.random(n) > 0.5).astype(int))
    return X, y


def test_normalize_none_aliases():
    from shared.pipeline.feature_selector import (
        FEATURE_SELECTION_METHOD_NONE,
        FeatureSelector,
        is_identity_feature_selection,
    )

    assert FeatureSelector._normalize_method_name('None') == FEATURE_SELECTION_METHOD_NONE
    assert FeatureSelector._normalize_method_name('keep all features') == FEATURE_SELECTION_METHOD_NONE
    assert is_identity_feature_selection('None')
    assert not is_identity_feature_selection('Select K Best')


def test_identity_selector_keeps_all_classification_columns():
    from shared.pipeline.feature_selector import FeatureSelector

    X, y = _toy_xy()
    fs = FeatureSelector('None', n_features=1, task_type='classification')
    fs.fit(X, y)
    out = fs.transform(X)
    assert out.shape == X.shape
    assert fs.get_selected_features(X) == list(X.columns)
    np.testing.assert_allclose(np.asarray(out, dtype=float), X.to_numpy(dtype=float))


def test_identity_selector_keeps_all_regression_columns():
    from shared.pipeline.feature_selector import FeatureSelector

    X, y = _toy_xy()
    y = y.astype(float) + 0.1
    fs = FeatureSelector('None', n_features=None, task_type='regression')
    fs.fit(X, y)
    assert fs.transform(X).shape[1] == X.shape[1]
    assert fs.get_selected_features(X) == list(X.columns)


def test_identity_selector_keeps_all_survival_columns():
    from shared.pipeline.feature_selector import FeatureSelector, SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
    from survival_estimator import build_survival_y_frame

    X, _ = _toy_xy(n=30, p=3)
    duration = pd.Series(np.abs(np.random.RandomState(1).normal(size=len(X))) + 1.0)
    event = pd.Series([1, 0, 1] * 10)
    y = build_survival_y_frame(duration, event)
    assert 'None' in SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
    fs = FeatureSelector('None', n_features=99, task_type='survival')
    fs.fit(X, y)
    assert list(fs.get_selected_features(X)) == list(X.columns)
    assert fs.transform(X).shape == (len(X), X.shape[1])


def test_identity_selector_works_without_y():
    from shared.pipeline.feature_selector import FeatureSelector

    X, _ = _toy_xy()
    fs = FeatureSelector('None', n_features='max')
    fs.fit(X)
    assert fs.transform(X).shape[1] == X.shape[1]


def test_identity_in_sklearn_pipeline():
    from shared.pipeline.feature_selector import FeatureSelector
    from sklearn.linear_model import LogisticRegression

    X, y = _toy_xy()
    pipe = Pipeline([
        ('feature_selection', FeatureSelector('None', n_features=1, task_type='classification')),
        ('clf', LogisticRegression(max_iter=200)),
    ])
    pipe.fit(X, y)
    pred = pipe.predict(X)
    assert len(pred) == len(X)


def test_merge_params_none_has_no_feature_count():
    from shared.pipeline.feature_selector import merge_feature_selection_params

    merged = merge_feature_selection_params('None', {})
    assert 'n_features' not in merged
    assert merged == {}


def test_param_grids_lists_none_first():
    from shared.pipeline.feature_selector import (
        FEATURE_SELECTION_METHOD_NONE,
        FEATURE_SELECTION_PARAM_GRIDS,
    )

    assert list(FEATURE_SELECTION_PARAM_GRIDS.keys())[0] == FEATURE_SELECTION_METHOD_NONE
    assert FEATURE_SELECTION_PARAM_GRIDS[FEATURE_SELECTION_METHOD_NONE] == {}


def test_survival_feature_selection_step_none_keeps_columns():
    from survival_pipeline_transforms import SurvivalFeatureSelectionStep

    X, _ = _toy_xy(n=24, p=3)
    duration = pd.Series(np.linspace(1.0, 10.0, len(X)))
    event = pd.Series([1, 0] * 12)
    y = pd.DataFrame({'duration': duration, 'event': event})
    step = SurvivalFeatureSelectionStep(method='None', n_features=1)
    step.fit(X, y)
    out = step.transform(X)
    assert list(out.columns) == list(X.columns)
    assert step.get_selected_features(X) == list(X.columns)


def test_clustering_feature_selection_step_none_keeps_columns():
    from clustering.clustering_pipeline_transforms import ClusteringFeatureSelectionStep

    X, _ = _toy_xy()
    step = ClusteringFeatureSelectionStep(method='None', n_features=2)
    step.fit(X)
    out = step.transform(X)
    assert list(out.columns) == list(X.columns)
    assert out.shape == X.shape
