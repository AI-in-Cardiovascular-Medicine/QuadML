# -*- coding: utf-8 -*-
"""Stale-comment fix: survival FS helpers must not claim duration-only scoring."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (
    _CODE_DIR,
    os.path.join(_CODE_DIR, 'shared'),
    os.path.join(_CODE_DIR, 'survival_analysis'),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_survival_is_not_mapped_to_regression_for_sklearn_filters():
    from shared.pipeline.feature_selector import (
        _sklearn_feature_scoring_task_type,
        _uses_continuous_target_for_feature_scoring,
    )

    assert _sklearn_feature_scoring_task_type('survival') == 'survival'
    assert _uses_continuous_target_for_feature_scoring('survival') is False
    assert _uses_continuous_target_for_feature_scoring('regression') is True
    assert _sklearn_feature_scoring_task_type('regression') == 'regression'


def test_select_k_best_survival_fit_uses_event_and_duration():
    """Runtime path builds structured y with both event and duration fields."""
    from shared.pipeline.feature_selector import FeatureSelector
    from survival_estimator import build_survival_y_frame

    rng = np.random.RandomState(0)
    n = 40
    X = pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n)})
    y = build_survival_y_frame(
        pd.Series(rng.exponential(10.0, size=n)),
        pd.Series((rng.rand(n) < 0.5).astype(int)),
    )
    fs = FeatureSelector('Select K Best', n_features=1, task_type='survival')
    fs.fit(X, y)
    # Score func is the survival Cox scorer, not f_regression.
    score_func = fs.selector.score_func
    assert hasattr(score_func, 'duration_column') or callable(score_func)
    from shared.pipeline.feature_selector import _SurvivalUnivariateCoxScoreFunc
    assert isinstance(score_func, _SurvivalUnivariateCoxScoreFunc)
