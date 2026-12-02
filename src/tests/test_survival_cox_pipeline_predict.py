"""Cox / AFT predict through sklearn Pipeline (ndarray feature columns)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


pytest.importorskip('lifelines')


def _toy_survival(n: int = 80, p: int = 5, seed: int = 7):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])
    t = rng.exponential(1.0, size=n) + 0.1
    e = (rng.rand(n) < 0.65).astype(int)
    from survival_estimator import build_survival_y_frame
    y = build_survival_y_frame(pd.Series(t), pd.Series(e))
    return X, y


def test_cox_pipeline_predict_after_scaler():
    """Scaling drops column names; Cox predict must still work."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from survival_estimator import SurvivalEstimator

    X, y = _toy_survival()
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        (
            'survival_model',
            SurvivalEstimator(
                model_name='Cox Proportional Hazards',
                penalizer=0.5,
                l1_ratio=0.0,
            ),
        ),
    ])
    pipe.fit(X, y)
    risk = pipe.predict(X.iloc[:5])
    assert risk.shape == (5,)
    assert np.all(np.isfinite(risk))


def test_align_preserves_integer_param_labels():
    """Legacy int labels on a fitted Cox must not be stringified away."""
    from survival_estimator import build_survival_y_frame
    from survival_metrics import align_lifelines_predictors, lifelines_fitted_covariate_names

    rng = np.random.RandomState(0)
    n, p = 50, 4
    X = pd.DataFrame(rng.normal(size=(n, p)))  # RangeIndex ints
    y = build_survival_y_frame(
        pd.Series(rng.exponential(1.0, n) + 0.1),
        pd.Series((rng.rand(n) < 0.6).astype(int)),
    )
    # Fit without string coercion path: call CoxPHFitter directly with int columns
    from lifelines import CoxPHFitter
    df = X.copy()
    df['duration'] = y['duration'].to_numpy()
    df['event'] = y['event'].to_numpy()
    cph = CoxPHFitter(penalizer=0.5)
    cph.fit(df, duration_col='duration', event_col='event')

    expected = lifelines_fitted_covariate_names(cph, 'Cox Proportional Hazards')
    assert expected == list(cph.params_.index)
    assert all(isinstance(c, (int, np.integer)) for c in expected)

    aligned = align_lifelines_predictors(X.iloc[:3], cph, 'Cox Proportional Hazards')
    risk = cph.predict_partial_hazard(aligned).values.ravel()
    assert risk.shape == (3,)
    assert np.all(np.isfinite(risk))


def test_weibull_aft_pipeline_predict_after_scaler():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from survival_estimator import SurvivalEstimator

    X, y = _toy_survival(seed=11)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        (
            'survival_model',
            SurvivalEstimator(
                model_name='Weibull AFT',
                penalizer=0.5,
                l1_ratio=0.0,
            ),
        ),
    ])
    pipe.fit(X, y)
    risk = pipe.predict(X.iloc[:4])
    assert risk.shape == (4,)
    assert np.all(np.isfinite(risk))
