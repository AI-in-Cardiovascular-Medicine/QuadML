# -*- coding: utf-8 -*-
"""SurvSHAP shap_kernel orientation guard (Survival only; shap 0.48 compat)."""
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


def test_normalize_survshap_kernel_shap_matrix_keeps_correct_layout():
    from survshap_explainer import normalize_survshap_kernel_shap_matrix

    n_features, n_times = 4, 7
    correct = np.arange(n_features * n_times, dtype=float).reshape(n_features, n_times)
    out = normalize_survshap_kernel_shap_matrix(correct, n_features, n_times)
    assert out.shape == (n_features, n_times)
    np.testing.assert_array_equal(out, correct)


def test_normalize_survshap_kernel_shap_matrix_transposes_swapped_layout():
    from survshap_explainer import normalize_survshap_kernel_shap_matrix

    n_features, n_times = 4, 7
    correct = np.arange(n_features * n_times, dtype=float).reshape(n_features, n_times)
    swapped = correct.T
    out = normalize_survshap_kernel_shap_matrix(swapped, n_features, n_times)
    assert out.shape == (n_features, n_times)
    np.testing.assert_array_equal(out, correct)


def test_normalize_survshap_kernel_shap_matrix_rejects_incompatible():
    from survshap_explainer import normalize_survshap_kernel_shap_matrix

    with pytest.raises(ValueError, match='incompatible'):
        normalize_survshap_kernel_shap_matrix(np.zeros((3, 5)), n_features=4, n_timestamps=7)


def test_install_survshap_shap_kernel_orientation_patch_is_idempotent():
    from survshap_explainer import install_survshap_shap_kernel_orientation_patch
    import survshap.predict_explanations.utils as su

    first = install_survshap_shap_kernel_orientation_patch()
    second = install_survshap_shap_kernel_orientation_patch()
    assert first is True or getattr(su.prepare_result_df, '_quadml_shap_kernel_orientation_patched', False)
    assert second is False
    assert getattr(su.prepare_result_df, '_quadml_shap_kernel_orientation_patched', False)


def test_patched_prepare_result_df_accepts_swapped_shap_values():
    """Without the guard, DataFrame(columns=timestamps) crashes on swapped layout."""
    from survshap_explainer import install_survshap_shap_kernel_orientation_patch
    import survshap.predict_explanations.utils as su

    install_survshap_shap_kernel_orientation_patch()

    n_features, n_times = 3, 5
    timestamps = np.asarray([10.0, 20.0, 30.0, 40.0, 50.0], dtype=float)
    variable_names = pd.Index(['a', 'b', 'c'])
    new_obs = pd.DataFrame([[1.0, 2.0, 3.0]], columns=variable_names)
    # Simulate shap 0.48-style orientation after np.vstack(res).T: (n_times, n_features)
    swapped = np.arange(n_features * n_times, dtype=float).reshape(n_times, n_features)

    # Unpatched original would raise; patched path must succeed.
    result = su.prepare_result_df(
        new_obs,
        variable_names,
        swapped,
        timestamps,
        'integral',
    )
    assert len(result) == n_features
    time_cols = [c for c in result.columns if str(c).startswith('t = ')]
    assert len(time_cols) == n_times
