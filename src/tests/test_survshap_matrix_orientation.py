# -*- coding: utf-8 -*-
"""SurvSHAP(t) Kernel SHAP matrices keep features in rows and time points in columns,
also when the feature count equals the number of time points."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

shap = pytest.importorskip('shap')
from survshap_explainer import kernel_shap_feature_time_matrix  # noqa: E402


@pytest.mark.parametrize('n_features,n_times', [(25, 25), (6, 25), (30, 10)])
def test_real_kernel_shap_output_orientation(n_features, n_times):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(40, n_features)), columns=[f'x{i}' for i in range(n_features)])
    weights = np.linspace(0.2, 1.0, n_times)

    def predict(data):  # only x0 matters, at every time point
        x0 = np.asarray(data, dtype=float)[:, 0]
        return np.outer(x0, weights)

    explainer = shap.KernelExplainer(predict, X.iloc[:10])
    res = explainer.shap_values(X.iloc[[0]], nsamples=200, silent=True)
    mat = kernel_shap_feature_time_matrix(res)
    assert mat.shape == (n_features, n_times)
    assert np.abs(mat[0]).sum() > 100 * np.abs(mat[1:]).sum() + 1e-12  # all signal on feature x0


def test_old_list_layout():
    res = [np.full((1, 3), t, dtype=float) for t in range(4)]  # 4 outputs, 3 features
    mat = kernel_shap_feature_time_matrix(res)
    assert mat.shape == (3, 4) and np.allclose(mat[:, 2], 2.0)
