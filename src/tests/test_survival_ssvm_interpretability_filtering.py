# -*- coding: utf-8 -*-
"""SSVM (and any model lacking predict_survival_function) only offers
risk-score explanations: S(t)-dependent methods and views are filtered out
instead of failing after the user clicks them.

Excluded: SurvSHAP(t), SurvivalLIME (its Cox-surrogate fit needs the CHF, see
run_survival_lime_explainer's predict_cumulative_hazard_matrix call) and the
1-S(t) PDP/ICE horizon views. Permutation Importance and risk-score PDP/ICE stay
available, since they only need the risk score.
"""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SSVM_NAME = 'Survival Support Vector Machine (SSVM)'


def test_ssvm_method_list_is_only_risk_score_pdp_ice_and_permutation_importance():
    from survival_interpretability import interpretability_methods_for_survival_model

    methods = interpretability_methods_for_survival_model(SSVM_NAME)
    assert set(methods) == {'Permutation Importance', 'Partial Dependence Plot', 'ICE'}


def test_capable_model_keeps_survshap_and_survlime():
    from survival_interpretability import interpretability_methods_for_survival_model

    for model in ('Random Survival Forest (RSF)', 'Cox Proportional Hazards', 'DeepSurv'):
        methods = interpretability_methods_for_survival_model(model)
        assert 'SurvSHAP' in methods
        assert 'SurvivalLIME' in methods


def test_ssvm_pdp_and_ice_drop_the_horizon_event_probability_section():
    from survival_interpretability import (
        HORIZON_EVENT_PROB_SECTION,
        get_interpretability_plot_groups,
    )

    for method in ('Partial Dependence Plot', 'ICE'):
        sections_capable = get_interpretability_plot_groups(
            method, 'survival', supports_survival_function=True,
        )
        sections_ssvm = get_interpretability_plot_groups(
            method, 'survival', supports_survival_function=False,
        )
        titles_capable = [title for title, _pids in sections_capable]
        titles_ssvm = [title for title, _pids in sections_ssvm]
        assert HORIZON_EVENT_PROB_SECTION in titles_capable
        assert HORIZON_EVENT_PROB_SECTION not in titles_ssvm
        # The risk-score sections stay available either way.
        assert any(t != HORIZON_EVENT_PROB_SECTION for t in titles_ssvm)


def test_survshap_and_survlime_produce_no_plots_when_unsupported():
    """Defense in depth: even if reached directly (bypassing the method-list
    filter), these two methods must not fall back to showing their
    S(t)-dependent plots as if they were ordinary buttons."""
    from survival_interpretability import get_interpretability_plot_groups

    for method in ('SurvSHAP', 'SurvivalLIME'):
        sections = get_interpretability_plot_groups(
            method, 'survival', supports_survival_function=False,
        )
        assert sections == []


def test_survshap_and_survlime_keep_their_plots_when_supported():
    from survival_interpretability import get_interpretability_plot_groups

    for method in ('SurvSHAP', 'SurvivalLIME'):
        sections = get_interpretability_plot_groups(
            method, 'survival', supports_survival_function=True,
        )
        assert sections != []
