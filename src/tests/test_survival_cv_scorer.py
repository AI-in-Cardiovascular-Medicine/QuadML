# -*- coding: utf-8 -*-
"""CV scorer uses the same Harrell C-index definition as exported results."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_estimator import concordance_index_score  # noqa: E402
from survival_metrics import harrell_c_index  # noqa: E402


class _RiskFromDurationEstimator:
    """Minimal stand-in pipeline step: higher duration maps to lower risk."""

    def predict(self, X):
        duration = np.asarray(X.iloc[:, 0], dtype=float)
        return 1.0 / np.maximum(duration, 1.0)


def test_concordance_index_score_matches_harrell_c_index():
    rng = np.random.RandomState(0)
    n = 40
    duration = rng.uniform(50.0, 600.0, size=n)
    event = rng.binomial(1, 0.75, size=n)
    X = pd.DataFrame({'duration_feature': duration})
    y = pd.DataFrame({'duration': duration, 'event': event})

    est = _RiskFromDurationEstimator()
    cv_score = concordance_index_score(est, X, y)
    direct = harrell_c_index(duration, event, est.predict(X))

    assert np.isfinite(cv_score)
    assert abs(cv_score - direct) < 1e-9
    assert cv_score > 0.55


def test_log_survival_cv_best_score_warns_on_weak_score(capsys):
    from survival_metrics import log_survival_cv_best_score

    log_survival_cv_best_score('Cox Proportional Hazards', 'random', 0.32)
    out = capsys.readouterr().out
    assert 'CV best Harrell C-index: 0.3200' in out
    assert 'below 0.45' in out


def test_failed_prediction_scores_nan_not_zero():
    class _Broken:
        def predict(self, X):
            raise RuntimeError('model failed')

    y = pd.DataFrame({'duration': [10.0, 20.0, 30.0], 'event': [1, 0, 1]})
    assert np.isnan(concordance_index_score(_Broken(), pd.DataFrame({'a': [1, 2, 3]}), y))
