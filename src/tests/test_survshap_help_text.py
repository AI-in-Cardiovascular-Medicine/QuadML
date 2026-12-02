# -*- coding: utf-8 -*-
"""SurvSHAP help text presents native SurvSHAP(t) Compute (Survival only)."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_survival_explanations_survshap_is_native_compute():
    from survival_explanations import get_survival_interpretability_method_explanations

    text = get_survival_interpretability_method_explanations()
    assert 'SurvSHAP(t)' in text
    assert 'Compute Options' in text or 'Sample of N' in text
    assert 'Interpretability/SurvSHAP' in text
    assert 'Save SHAP Values' in text
    assert 'Load SHAP Values' in text
    assert '.npz' in text
    assert 'without running Compute' in text
    assert 'rejected' in text.lower() or 'must match' in text.lower()
    assert 'background' in text.lower()
    # Kernel-on-horizons must not be presented as the primary Compute path.
    assert 'What it is (approximation): Kernel SHAP' not in text
    assert 'Falls back automatically to the approximation' not in text


def test_plot_analyzer_survshap_summary_not_labeled_approx():
    from shared.interpretability.interpretability_plot_analyzer import (
        _plot_title,
        analyze_interpretability_plot,
    )

    assert 'approx' not in _plot_title('survshap_summary_1y').lower()
    assert 'approx' not in _plot_title('survshap_horizon_lines').lower()
    assert 'SurvSHAP(t)' in _plot_title('survshap_summary@365')

    text = analyze_interpretability_plot('SurvSHAP', 'survshap_summary_1y', 'survival')
    assert 'Kernel-SHAP-style attribution' not in text
    assert 'Approximate SurvSHAP path' not in text
    assert 'SurvSHAP(t)' in text or 'survshap' in text.lower()
    assert 'Sample' in text or 'cache' in text.lower() or '1−S(t)' in text or '1-S(t)' in text


def test_plot_analyzer_survshap_native_still_usable():
    from shared.interpretability.interpretability_plot_analyzer import analyze_interpretability_plot

    text = analyze_interpretability_plot('SurvSHAP', 'survshap_native_lines', 'survival')
    assert 'What this plot is' in text
    assert 'SurvSHAP' in text
    assert 'Approx. SHAP Summary' not in text

