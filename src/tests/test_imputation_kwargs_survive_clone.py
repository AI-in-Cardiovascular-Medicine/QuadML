# -*- coding: utf-8 -*-
"""Extra imputation settings (e.g. the constant fill_value) survive sklearn clone,
so every CV / search fit uses the user's value."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.pipeline.imputation import imputation  # noqa: E402

X = np.array([[1.0, np.nan], [2.0, 3.0], [np.nan, 4.0]])


def test_constant_fill_value_kept_after_clone():
    imp = clone(imputation(strategy='constant', method='Simple Imputation', fill_value=-7))
    assert imp.get_params()['fill_value'] == -7
    assert imp.fit(X).transform(X)[2, 0] == -7


def test_fill_value_settable_through_pipeline_params():
    imp = imputation(strategy='constant', method='Simple Imputation', fill_value=-7)
    imp.set_params(fill_value=3, strategy='constant')
    assert imp.fit(X).transform(X)[2, 0] == 3


def test_fill_value_used_inside_grid_search():
    import classification.search_classification as sc

    rng = np.random.RandomState(0)
    Xs = pd.DataFrame(rng.normal(size=(60, 2)), columns=['a', 'b'])
    Xs.loc[::5, 'a'] = np.nan
    y = pd.Series((rng.rand(60) > 0.5).astype(int))
    pipe = sc.MainPipeline.get_pipeline(
        'constant', 'Simple Imputation', {'fill_value': -7}, 'None', {}, 'None', {},
        LogisticRegression(), 2,
    )
    search = GridSearchCV(pipe, {'classifier__C': [1.0]}, cv=2).fit(Xs, y)
    filled = search.best_estimator_.named_steps['imputation_method'].transform(Xs)
    assert filled[0, 0] == -7


def test_knn_fit_does_not_add_metric_to_params():
    imp = imputation(method='K-Nearest Neighbors Imputation')
    imp.fit(X)
    assert 'metric' not in imp.get_params()
