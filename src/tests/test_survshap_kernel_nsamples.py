# -*- coding: utf-8 -*-
"""SurvSHAP Kernel SHAP uses a capped coalition budget (R-style nsamples=60)."""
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


def test_kernel_shap_nsamples_constant():
    from survival_interpretability import KERNEL_SHAP_NSAMPLES, _kernel_shap_l1_reg

    assert KERNEL_SHAP_NSAMPLES == 60
    assert _kernel_shap_l1_reg(7) == 'num_features(7)'


def test_explain_with_capped_kernel_shap_passes_nsamples():
    from survival_interpretability import (
        KERNEL_SHAP_NSAMPLES,
        explain_with_capped_kernel_shap,
    )

    captured = {}
    X = pd.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})

    class FakeExplainer:
        expected_value = 0.1

        def shap_values(self, data, **kwargs):
            captured.update(kwargs)
            return np.zeros((len(data), data.shape[1]))

        def __call__(self, data, **kwargs):
            raise AssertionError('KernelExplainer.__call__ drops nsamples on shap 0.45')

    out = explain_with_capped_kernel_shap(FakeExplainer(), X)
    assert captured['nsamples'] == KERNEL_SHAP_NSAMPLES
    assert captured['l1_reg'] == 'num_features(2)'
    assert captured['silent'] is True
    assert out.values.shape == (2, 2)

