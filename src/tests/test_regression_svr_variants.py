"""SVR: target standardization, exact vs Nystroem variant, reproducibility."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, LinearSVR

from regression.regressors import (
    SVR_APPROX_THRESHOLD,
    SVR_CACHE_SIZE_MB,
    SVR_MODEL_NAME,
    SVR_VARIANT_EXACT,
    SVR_VARIANT_NYSTROEM,
    Regressors,
    build_svr,
    svr_param_distributions,
    svr_param_grid,
    svr_variant_for_training_size,
)

VARIANTS = (SVR_VARIANT_EXACT, SVR_VARIANT_NYSTROEM)


def _large_scale_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = 3e5 + 1e5 * (np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2) + 1e4 * rng.normal(size=n)
    return X, y


def _search(variant, X, y, seed=42):
    pipe = Pipeline([("scaler", StandardScaler()), ("regressor", build_svr(variant, random_state=seed))])
    search = RandomizedSearchCV(
        pipe, svr_param_distributions(variant), n_iter=4,
        cv=KFold(3, shuffle=True, random_state=seed), random_state=seed,
        scoring="neg_mean_squared_error", n_jobs=1,
    )
    return search.fit(X, y)


def test_variant_switches_above_threshold():
    assert svr_variant_for_training_size(100) == SVR_VARIANT_EXACT
    assert svr_variant_for_training_size(SVR_APPROX_THRESHOLD) == SVR_VARIANT_EXACT
    assert svr_variant_for_training_size(SVR_APPROX_THRESHOLD + 1) == SVR_VARIANT_NYSTROEM


def test_build_svr_structure():
    exact = build_svr(SVR_VARIANT_EXACT)
    assert isinstance(exact, TransformedTargetRegressor)
    assert isinstance(exact.transformer, StandardScaler)
    assert isinstance(exact.regressor, SVR)
    assert exact.regressor.cache_size == SVR_CACHE_SIZE_MB

    approx = build_svr(SVR_VARIANT_NYSTROEM, random_state=7)
    assert isinstance(approx, TransformedTargetRegressor)
    inner = approx.regressor
    assert [name for name, _ in inner.steps] == ["nystroem", "svr"]
    assert inner.named_steps["nystroem"].n_components == 1000
    assert inner.named_steps["nystroem"].random_state == 7
    assert isinstance(inner.named_steps["svr"], LinearSVR)


def test_catalog_uses_exact_variant():
    reg = Regressors()
    assert isinstance(reg.regressors[SVR_MODEL_NAME].regressor, SVR)
    assert reg.param_grids[SVR_MODEL_NAME] == svr_param_grid(SVR_VARIANT_EXACT)


@pytest.mark.parametrize("variant", VARIANTS)
def test_search_spaces_match_estimator(variant):
    pipe = Pipeline([("regressor", build_svr(variant))])
    valid = set(pipe.get_params())
    for branch in svr_param_distributions(variant):
        assert set(branch) <= valid
    assert set(svr_param_grid(variant)) <= valid


@pytest.mark.parametrize("variant", VARIANTS)
def test_predictions_in_original_units(variant):
    X, y = _large_scale_data()
    search = _search(variant, X, y)
    ttr = search.best_estimator_.named_steps["regressor"]
    assert ttr.transformer_.mean_[0] == pytest.approx(y.mean())
    pred = search.predict(X)
    # Same scale as y, not standardized units.
    assert abs(pred.mean() - y.mean()) < 0.1 * y.std()
    assert 0.5 * y.std() < pred.std() < 1.5 * y.std()
    assert np.corrcoef(pred, y)[0, 1] > 0.8


@pytest.mark.parametrize("variant", VARIANTS)
def test_reproducible_with_fixed_seed(variant):
    X, y = _large_scale_data()
    a = _search(variant, X, y, seed=42)
    b = _search(variant, X, y, seed=42)
    assert a.best_params_ == b.best_params_
    np.testing.assert_allclose(a.predict(X), b.predict(X))
    clone_fit = clone(a.best_estimator_).fit(X, y)
    np.testing.assert_allclose(clone_fit.predict(X), a.predict(X))
