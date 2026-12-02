# -*- coding: utf-8 -*-
"""DeepSurv early stopping, epoch caps by Search Budget, catalog honesty."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    SEARCH_BUDGET_BALANCED,
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_THOROUGH,
)
from survival_config import (  # noqa: E402
    DEEPSURV_FAST_EPOCHS,
    DEEPSURV_MODEL_NAME,
    DEEPSURV_THOROUGH_LARGE_EPOCHS,
    SURVIVAL_MODEL_CATALOG,
    adaptive_survival_model_grid,
    deepsurv_early_stopping_patience,
    deepsurv_fit_settings,
    should_use_deepsurv_validation_split,
)


def test_catalog_lists_pycox_only_and_honest_outputs():
    meta = SURVIVAL_MODEL_CATALOG[DEEPSURV_MODEL_NAME]
    assert meta['libraries'] == ('pycox',)
    assert 'pysurvival' not in meta['libraries']
    joined = ' '.join(meta['core_outputs']).lower()
    assert 'early stopping' in joined or 'validation' in joined
    assert 'loss curve (train vs. validation)' not in joined


def test_early_stopping_patience_by_budget():
    assert deepsurv_early_stopping_patience(SEARCH_BUDGET_FAST) == 5
    assert deepsurv_early_stopping_patience(SEARCH_BUDGET_BALANCED) == 10
    assert deepsurv_early_stopping_patience(SEARCH_BUDGET_THOROUGH) == 15
    settings = deepsurv_fit_settings(SEARCH_BUDGET_FAST)
    assert settings['early_stopping_patience'] == 5
    assert settings['enable_early_stopping'] is True
    assert 0.0 < settings['val_fraction'] < 0.5


def test_validation_split_gate_for_small_cohorts():
    assert should_use_deepsurv_validation_split(100, 30) is True
    assert should_use_deepsurv_validation_split(10, 8) is False
    assert should_use_deepsurv_validation_split(100, 2) is False


def test_fast_epochs_capped_thorough_allows_100_200():
    from survival_models import SurvivalModels

    base = SurvivalModels._deepsurv_param_grid()
    fast = adaptive_survival_model_grid(
        DEEPSURV_MODEL_NAME,
        base,
        n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_FAST,
    )
    thorough_med = adaptive_survival_model_grid(
        DEEPSURV_MODEL_NAME,
        base,
        n_subjects=800,
        search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    thorough_large = adaptive_survival_model_grid(
        DEEPSURV_MODEL_NAME,
        base,
        n_subjects=5000,
        search_budget_profile=SEARCH_BUDGET_THOROUGH,
    )
    assert fast['survival_model__epochs'] == list(DEEPSURV_FAST_EPOCHS)
    assert thorough_med['survival_model__epochs'] == list(DEEPSURV_THOROUGH_LARGE_EPOCHS)
    assert thorough_large['survival_model__epochs'] == list(DEEPSURV_THOROUGH_LARGE_EPOCHS)
    assert max(fast['survival_model__epochs']) < max(thorough_med['survival_model__epochs'])


def test_build_survival_estimator_applies_budget_patience():
    from survival_estimator import build_survival_estimator

    est = build_survival_estimator(
        DEEPSURV_MODEL_NAME,
        search_budget_profile=SEARCH_BUDGET_FAST,
    )
    assert est.enable_early_stopping is True
    assert est.early_stopping_patience == 5


def _has_pycox_torch() -> bool:
    import importlib.util
    return (
        importlib.util.find_spec('pycox') is not None
        and importlib.util.find_spec('torch') is not None
        and importlib.util.find_spec('torchtuples') is not None
    )


@pytest.mark.skipif(not _has_pycox_torch(), reason='pycox/torch not installed')
def test_deepsurv_fit_uses_validation_and_can_stop_early():
    from survival_estimator import SurvivalEstimator

    rng = np.random.RandomState(42)
    n = 80
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f'x{i}' for i in range(4)])
    # Make duration somewhat related to first feature so loss can move.
    risk = X['x0'].to_numpy()
    duration = np.exp(0.3 * risk + rng.normal(scale=0.2, size=n)).astype(float) * 100.0
    event = (rng.rand(n) < 0.55).astype(int)
    # Ensure enough events
    event[:12] = 1

    y = pd.DataFrame({'duration': duration, 'event': event})
    est = SurvivalEstimator(
        model_name=DEEPSURV_MODEL_NAME,
        epochs=40,
        batch_size=32,
        hidden_dim=16,
        learning_rate=0.01,
        enable_early_stopping=True,
        val_fraction=0.25,
        early_stopping_patience=3,
    )
    est.fit(X, y)
    summary = est.get_deepsurv_fit_summary()
    assert summary is not None
    assert summary['used_validation'] is True
    assert summary['epochs_ran'] is not None
    assert summary['epochs_ran'] <= 40


@pytest.mark.skipif(not _has_pycox_torch(), reason='pycox/torch not installed')
def test_deepsurv_pipeline_pickles_after_early_stopping():
    """EarlyStopping must not leave an unpicklable lambda, which would make DeepSurv exports empty."""
    import pickle
    import tempfile

    from survival_estimator import (
        SurvivalMainPipeline,
        build_survival_estimator,
        build_survival_y_frame,
        concordance_index_score,
    )
    from survival_model_export import save_fitted_pipeline_pkl
    from sklearn.model_selection import RandomizedSearchCV

    rng = np.random.RandomState(1)
    n = 60
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f'f{i}' for i in range(5)])
    X.iloc[0, 0] = np.nan
    duration = np.abs(rng.normal(300, 80, size=n)) + 20
    event = (rng.rand(n) < 0.5).astype(int)
    event[:12] = 1
    y = build_survival_y_frame(pd.Series(duration), pd.Series(event))

    est = build_survival_estimator(DEEPSURV_MODEL_NAME, search_budget_profile=SEARCH_BUDGET_FAST)
    est.set_params(epochs=6, batch_size=16, hidden_dim=8, learning_rate=0.01)
    pipe = SurvivalMainPipeline.get_pipeline(
        'median', 'Simple Imputation', {'strategy': 'median'},
        'Standard Scaler', {},
        'Select K Best', {},
        est, n_features=3,
    )
    grid = {
        'survival_model__learning_rate': [0.01],
        'survival_model__epochs': [6],
        'survival_model__batch_size': [16],
        'survival_model__hidden_dim': [8],
    }
    search = RandomizedSearchCV(
        pipe,
        param_distributions=grid,
        cv=2,
        n_jobs=1,
        scoring=concordance_index_score,
        refit=True,
        n_iter=1,
        random_state=42,
    )
    search.fit(X, y)

    # Stdlib pickle (same path the export helper prefers)
    path = os.path.join(tempfile.gettempdir(), 'quadml_deepsurv_pickle_regression.pkl')
    with open(path, 'wb') as fh:
        pickle.dump(search.best_estimator_, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(path, 'rb') as fh:
        loaded = pickle.load(fh)
    pred = loaded.predict(X)
    assert np.asarray(pred).ravel().shape[0] == n

    # search_survival export helper must write a non-empty .pkl
    out_dir = tempfile.mkdtemp(prefix='quadml_deepsurv_export_')
    saved = save_fitted_pipeline_pkl(out_dir, 'deepsurv_combo', search.best_estimator_)
    assert os.path.isfile(saved)
    assert os.path.getsize(saved) > 0
