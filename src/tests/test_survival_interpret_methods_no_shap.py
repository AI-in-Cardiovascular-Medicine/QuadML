# -*- coding: utf-8 -*-
"""Survival Interpretability combo excludes risk-score SHAP / Kernel SHAP / LIME."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


_REMOVED_SURVIVAL_METHODS = ('SHAP', 'Kernel SHAP', 'LIME')


def test_survival_methods_exclude_shap_kernel_shap_and_lime():
    from survival_interpretability import (
        DEFAULT_INTERPRETABILITY_METHODS,
        SURVIVAL_INTERPRETABILITY_METHODS,
        get_interpretability_methods,
    )

    for name in _REMOVED_SURVIVAL_METHODS:
        assert name not in SURVIVAL_INTERPRETABILITY_METHODS
    assert 'SurvSHAP' in SURVIVAL_INTERPRETABILITY_METHODS
    assert 'SurvivalLIME' in SURVIVAL_INTERPRETABILITY_METHODS

    survival = get_interpretability_methods('survival')
    for name in _REMOVED_SURVIVAL_METHODS:
        assert name not in survival
    assert 'SurvSHAP' in survival
    assert 'SurvivalLIME' in survival

    # Classification / regression defaults unchanged
    for name in _REMOVED_SURVIVAL_METHODS:
        assert name in DEFAULT_INTERPRETABILITY_METHODS
    assert 'SHAP' in get_interpretability_methods('classification')
    assert 'LIME' in get_interpretability_methods('classification')
    assert 'Kernel SHAP' in get_interpretability_methods('regression')
    assert 'LIME' in get_interpretability_methods('regression')


def test_per_model_survival_methods_exclude_removed_options():
    from survival_interpretability import interpretability_methods_for_survival_model

    for model in (
        'Cox Proportional Hazards',
        'Random Survival Forest (RSF)',
        'DeepSurv',
    ):
        methods = interpretability_methods_for_survival_model(model)
        for name in _REMOVED_SURVIVAL_METHODS:
            assert name not in methods
        assert 'SurvSHAP' in methods
        assert 'SurvivalLIME' in methods

    ssvm = interpretability_methods_for_survival_model('Survival Support Vector Machine (SSVM)')
    assert 'SurvSHAP' not in ssvm
    # SurvivalLIME (including its "native" Cox-surrogate fit) also needs
    # predict_survival_function/CHF, same as SurvSHAP(t).
    assert 'SurvivalLIME' not in ssvm
    sgbm = interpretability_methods_for_survival_model(
        'Survival Gradient Boosting Machine (SGBM)',
    )
    assert 'SurvSHAP' in sgbm

    cox = interpretability_methods_for_survival_model('Cox Proportional Hazards')
    assert 'Cox Coefficients' in cox
