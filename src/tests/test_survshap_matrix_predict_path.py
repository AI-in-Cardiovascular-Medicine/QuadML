# -*- coding: utf-8 -*-
"""SurvSHAP matrix predict path for shap_kernel coalitions (Survival only)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_attach_curve_predictors_matrix_matches_stepfunctions():
    from sksurv.functions import StepFunction
    from survshap_explainer import _attach_curve_predictors

    times = np.asarray([1.0, 2.0, 3.0, 5.0], dtype=float)
    sf0 = StepFunction(
        x=np.asarray([0.0, 2.0, 4.0, 6.0]),
        y=np.asarray([1.0, 0.8, 0.5, 0.2]),
    )
    sf1 = StepFunction(
        x=np.asarray([0.0, 1.5, 3.0, 6.0]),
        y=np.asarray([1.0, 0.9, 0.6, 0.3]),
    )

    class _Fitted:
        def predict_survival_function(self, X):
            return [sf0, sf1]

    class _Est:
        model_name = 'Random Survival Forest (RSF)'
        _sksurv_mode = True

        def get_fitted_estimator(self):
            return _Fitted()

    feature_names = ['a']
    kwargs: dict = {}
    kwargs, matrix_fn = _attach_curve_predictors(
        kwargs, _Est(), feature_names, times, 'sf',
    )
    X = pd.DataFrame({'a': [0.0, 1.0]})
    mat = matrix_fn(X)
    assert mat.shape == (2, len(times))

    step_fn = kwargs['predict_survival_function']
    steps = step_fn(_Est(), X)
    from_steps = np.vstack([np.asarray(sf(times), dtype=float) for sf in steps])
    np.testing.assert_allclose(mat, from_steps, rtol=0.0, atol=1e-12)

    # KernelExplainer often passes raw ndarrays.
    mat_np = matrix_fn(np.asarray([[0.0], [1.0]], dtype=float))
    np.testing.assert_allclose(mat_np, mat, rtol=0.0, atol=1e-12)


def test_bind_and_install_matrix_predict_patch():
    from survshap_explainer import (
        bind_quadml_curve_matrix_to_explainer,
        install_survshap_shap_kernel_matrix_predict_patch,
        install_survshap_shap_kernel_patches,
    )
    import survshap.predict_explanations.utils as su

    install_survshap_shap_kernel_patches()
    assert getattr(su.shap_kernel_explainer, '_quadml_shap_kernel_matrix_predict_patched', False)
    assert getattr(su.shap_kernel_explainer, '_quadml_shap_kernel_patch_version', 0) >= 3
    assert install_survshap_shap_kernel_matrix_predict_patch() is False

    data = pd.DataFrame({'a': [1.0, 2.0], 'b': [0.0, 1.0]})
    times = np.asarray([10.0, 20.0], dtype=float)
    calls = {'n': 0}

    def matrix_fn(X):
        calls['n'] += 1
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=['a', 'b'])
        n = len(X_df)
        return np.tile(np.array([[0.9, 0.7]], dtype=float), (n, 1))

    explainer = SimpleNamespace(data=data)
    bind_quadml_curve_matrix_to_explainer(explainer, matrix_fn, times)
    assert explainer._quadml_eval_times.shape == (2,)
    assert explainer._quadml_bg_curve_matrix.shape == (2, 2)
    assert calls['n'] == 1
    out = explainer._quadml_predict_curve_matrix(data)
    np.testing.assert_array_equal(out, explainer._quadml_bg_curve_matrix)
    assert calls['n'] == 1
    # KernelExplainer.__init__ predicts a numpy copy of the background.
    bg_np = np.asarray(data, dtype=float)
    cached = explainer._quadml_predict_curve_matrix(bg_np)
    np.testing.assert_array_equal(cached, explainer._quadml_bg_curve_matrix)
    assert calls['n'] == 1
    # Coalition batches have nsamples x n_bg rows and must still call the model.
    coalition = np.vstack([bg_np, bg_np])
    coal_out = explainer._quadml_predict_curve_matrix(coalition)
    assert coal_out.shape == (4, 2)
    assert calls['n'] == 2


def test_shap_kernel_path_uses_feature_scaled_budget(monkeypatch):
    import shap
    import survshap.predict_explanations.utils as su

    from survshap_explainer import (
        bind_quadml_curve_matrix_to_explainer,
        install_survshap_shap_kernel_patches,
    )

    install_survshap_shap_kernel_patches()
    cols = [f'x{i}' for i in range(8)]
    rng = np.random.RandomState(0)
    data = pd.DataFrame(rng.normal(size=(6, 8)), columns=cols)
    times = np.asarray([10.0, 20.0], dtype=float)

    def matrix_fn(X):
        arr = np.asarray(X, dtype=float)
        s = 1.0 / (1.0 + np.exp(arr[:, :1]))
        return np.hstack([s, s * 0.9])

    explainer = SimpleNamespace(data=data)
    bind_quadml_curve_matrix_to_explainer(explainer, matrix_fn, times)
    seen = {}
    original = shap.KernelExplainer.shap_values

    def spy(self, X, **kw):
        seen['nsamples'] = kw.get('nsamples')
        return original(self, X, **kw)

    monkeypatch.setattr(shap.KernelExplainer, 'shap_values', spy)
    su.shap_kernel_explainer(explainer, data.iloc[[0]], 'sf', 'integral', times)
    assert seen['nsamples'] == 80
