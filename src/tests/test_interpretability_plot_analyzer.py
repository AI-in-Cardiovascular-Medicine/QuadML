# -*- coding: utf-8 -*-
"""Unit tests for interpretability_plot_analyzer."""
from __future__ import annotations

import numpy as np
import pandas as pd

from shared.interpretability.interpretability_plot_analyzer import (
    analyze_interpretability_plot,
    extract_interpretability_analysis_context,
)


def _assert_core_sections(text: str) -> None:
    assert 'What this plot is' in text
    assert 'How to read the shape' in text
    assert 'Suggested next views:' in text
    assert 'Bottom line:' in text
    assert '=== Interpretability Analyze ===' in text


def test_shap_bar_analysis_is_plot_specific():
    text = analyze_interpretability_plot('SHAP', 'shap_bar', 'classification')
    _assert_core_sections(text)
    assert 'mean |φ|' in text or 'mean |SHAP' in text or 'mean absolute' in text.lower()
    assert 'Summary' in text  # next view unique to bar
    assert 'Cross-check with SHAP Summary/Bar on the same pipeline.' not in text


def test_shap_summary_analysis_uses_feature_evidence():
    ctx = {
        'n_samples': 40,
        'n_features': 3,
        'feature_rankings': [
            {'name': 'GLRLM_LRE', 'mean_abs': 0.42, 'mean_signed': 0.18, 'share': 0.55},
            {'name': 'Age', 'mean_abs': 0.20, 'mean_signed': -0.05, 'share': 0.26},
            {'name': 'Sex', 'mean_abs': 0.14, 'mean_signed': 0.02, 'share': 0.19},
        ],
        'top1_share': 0.55,
        'top3_share': 1.0,
        'direction_notes': [
            'GLRLM_LRE: higher feature values tend to increase φ (corr(x, φ) ≈ 0.61; mean|φ| ≈ 0.4200).',
        ],
        'explain_split': 'Test',
    }
    text = analyze_interpretability_plot('SHAP', 'shap_summary', 'classification', context=ctx)
    _assert_core_sections(text)
    assert 'GLRLM_LRE' in text
    assert '0.42' in text or '0.420' in text
    assert '55' in text or 'share' in text.lower()
    assert 'Why the leading feature ranks higher' in text or 'GLRLM_LRE leads' in text
    assert 'Open Bar Plot' in text
    assert 'Cross-check with SHAP Summary/Bar on the same pipeline.' not in text


def test_suggested_next_views_differ_across_plots():
    bar = analyze_interpretability_plot('SHAP', 'shap_bar', 'classification')
    summary = analyze_interpretability_plot('SHAP', 'shap_summary', 'classification')
    lime = analyze_interpretability_plot('LIME', 'lime_local', 'classification')
    perm = analyze_interpretability_plot('Permutation Importance', 'perm_plot', 'classification')

    def _next_block(text: str) -> str:
        return text.split('Suggested next views:')[1].split('Bottom line:')[0]

    assert _next_block(bar) != _next_block(summary)
    assert _next_block(summary) != _next_block(lime)
    assert _next_block(lime) != _next_block(perm)
    assert 'Cross-check with SHAP Summary/Bar on the same pipeline.' not in _next_block(bar)
    assert 'Cross-check with SHAP Summary/Bar on the same pipeline.' not in _next_block(summary)
    assert 'Open LIME Explanation Table' in lime


def test_lime_local_analysis_is_instance_scoped():
    text = analyze_interpretability_plot(
        'LIME',
        'lime_local',
        'classification',
        context={
            'instance_label': 'instance 3 (P012)',
            'lime_weights': [
                {'name': 'age > 60', 'weight': 0.22},
                {'name': 'bmi <= 25', 'weight': -0.11},
            ],
        },
    )
    _assert_core_sections(text)
    assert 'LIME' in text
    assert 'age > 60' in text
    assert '0.22' in text or '0.220' in text


def test_permutation_importance_analysis():
    text = analyze_interpretability_plot('Permutation Importance', 'perm_plot', 'classification')
    _assert_core_sections(text)
    assert 'permut' in text.lower()
    assert 'Compare this ranking with SHAP Bar' in text


def test_shap_dependence_analysis_names_axes():
    text = analyze_interpretability_plot(
        'SHAP',
        'shap_pdp',
        'classification',
        context={'pdp_feature': 'age'},
    )
    _assert_core_sections(text)
    assert 'X-axis' in text
    assert 'Y-axis' in text
    assert 'age' in text
    assert 'partial-dependence' in text.lower() or 'not a partial-dependence' in text.lower()
    assert 'Colour' in text or 'interacting' in text.lower()


def test_shap_dependence_analysis_named_colour_feature():
    text = analyze_interpretability_plot(
        'SHAP',
        'shap_pdp',
        'classification',
        context={'pdp_feature': 'age', 'shap_dependence_color': 'bmi'},
    )
    assert 'bmi' in text
    assert 'Colour = values of bmi' in text


def test_shap_dependence_analysis_colour_off():
    text = analyze_interpretability_plot(
        'SHAP',
        'shap_pdp',
        'classification',
        context={'pdp_feature': 'age', 'shap_dependence_color': 'none'},
    )
    assert 'uncoloured' in text.lower() or 'none' in text.lower()
    assert 'Colour banding' not in text


def test_pdp_and_ice_families():
    pdp = analyze_interpretability_plot(
        'PDP', 'pdp_single', 'regression', context={'pdp_feature': 'Age'},
    )
    ice = analyze_interpretability_plot(
        'ICE', 'ice_plot', 'regression', context={'pdp_feature': 'Age'},
    )
    _assert_core_sections(pdp)
    _assert_core_sections(ice)
    assert 'Age' in pdp
    assert 'Open ICE' in pdp
    assert 'Compare ICE' in ice or 'Pair ICE' in ice or 'PDP' in ice
    assert 'dashed' in ice.lower()
    assert 'same-colour' in ice.lower() or 'same-color' in ice.lower() or 'same colour' in ice.lower()


def test_survshap_global_bar_survival_mode():
    text = analyze_interpretability_plot('SurvSHAP', 'survshap_global_bar@365', 'survival')
    _assert_core_sections(text)
    assert 'Task: survival' in text
    assert 'SurvSHAP' in text or 'survival' in text.lower()


def test_survshap_local_bar_survival_mode():
    text = analyze_interpretability_plot('SurvSHAP', 'survshap_local_bar@365', 'survival')
    _assert_core_sections(text)
    assert 'Task: survival' in text
    assert 'SurvSHAP' in text or 'survival' in text.lower()


def test_cox_hr_forest_analysis():
    text = analyze_interpretability_plot('CoxPH Coefficients', 'cox_hr_forest', 'survival')
    assert 'hazard' in text.lower() or 'Cox' in text
    assert 'What this plot is' in text
    assert 'Coefficient Bar' in text or 'SurvSHAP' in text


def test_unknown_plot_still_returns_usable_text():
    text = analyze_interpretability_plot('Custom', 'mystery_plot', 'classification')
    assert 'Interpretability Analyze' in text
    assert 'mystery' in text.lower() or 'Custom' in text
    assert 'Suggested next views:' in text


def test_extract_context_from_shap_values():
    class _FakeInterpret:
        def __init__(self):
            rng = np.random.default_rng(0)
            self.X_test = pd.DataFrame(
                {
                    'a': rng.normal(size=30),
                    'b': rng.normal(size=30) + 2.0,
                    'c': rng.normal(size=30),
                },
            )
            # b has large |SHAP|; positively correlated with its SHAP via construction
            shap = np.column_stack([
                0.1 * self.X_test['a'].to_numpy(),
                1.5 * self.X_test['b'].to_numpy(),
                0.05 * self.X_test['c'].to_numpy(),
            ])
            self.shap_values = shap
            self.instance_index = 1

    ctx = extract_interpretability_analysis_context(
        _FakeInterpret(),
        plot_id='shap_summary',
        method='SHAP',
        explain_split='Test',
        instance_index=1,
    )
    assert ctx.get('explain_split') == 'Test'
    assert ctx.get('n_samples') == 30
    assert ctx.get('instance_index') == 1
    top = ctx.get('top_features') or []
    assert top and top[0] == 'b'
    rankings = ctx.get('feature_rankings') or []
    assert rankings and rankings[0]['name'] == 'b'
    assert rankings[0]['mean_abs'] > rankings[1]['mean_abs']
    assert ctx.get('direction_notes')
    assert any('b:' in n for n in ctx['direction_notes'])
    assert ctx.get('local_contributions')


def test_extract_context_never_raises_on_bad_object():
    ctx = extract_interpretability_analysis_context(object(), plot_id='shap_bar')
    assert isinstance(ctx, dict)


def test_summary_bottom_line_names_top_feature():
    text = analyze_interpretability_plot(
        'SHAP',
        'shap_summary',
        'classification',
        context={
            'feature_rankings': [
                {'name': 'TumorSize', 'mean_abs': 0.9, 'mean_signed': 0.4, 'share': 0.7},
            ],
            'top1_share': 0.7,
        },
    )
    assert 'TumorSize' in text
    assert 'Bottom line:' in text


def test_shap_analyze_reports_auto_selected_algorithm():
    text = analyze_interpretability_plot(
        'SHAP',
        'shap_bar',
        'classification',
        context={'shap_algorithm_label': 'Permutation SHAP'},
    )
    assert 'Algorithm: Permutation SHAP (shap.Explainer algorithm=auto)' in text
    assert 'shap.Explainer with algorithm=auto' in text


def test_kernel_shap_analyze_reports_kernel_explainer():
    text = analyze_interpretability_plot(
        'Kernel SHAP',
        'kernel_shap_bar',
        'classification',
    )
    assert 'Algorithm: Kernel SHAP (shap.KernelExplainer)' in text
