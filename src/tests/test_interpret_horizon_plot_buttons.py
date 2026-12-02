# -*- coding: utf-8 -*-
"""Dynamic SurvSHAP / SurvivalLIME plot buttons from eval_times."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_select_interpret_plot_horizons_cap():
    from survival_interpretability import select_interpret_plot_horizons

    short = select_interpret_plot_horizons([30.0, 90.0, 180.0])
    assert short == [30.0, 90.0, 180.0]

    many = [30.0, 90.0, 180.0, 365.0, 730.0, 1095.0, 1460.0, 1825.0]
    capped = select_interpret_plot_horizons(many, max_buttons=5)
    assert len(capped) <= 5
    assert capped[0] == 30.0
    assert capped[-1] == 1825.0


def test_survival_lime_configs_drop_per_horizon_buttons():
    from survival_interpretability import get_plot_configs, parse_horizon_plot_id

    configs = get_plot_configs(
        'SurvivalLIME',
        'survival',
        eval_times=[30.0, 90.0, 180.0],
    )
    labels = [c[0] for c in configs]
    ids = [c[3] for c in configs]
    assert any(lb == 'Cox Surrogate Coefficients' for lb in labels)
    assert any(lb == 'Coefficient Table' for lb in labels)
    assert not any(lb.startswith('Local S(t) at ') for lb in labels)
    assert not any(lb.startswith('Explanation Table (') for lb in labels)
    assert not any(pid.startswith('survival_lime_local@') for pid in ids)
    assert not any(pid.startswith('survival_lime_table@') for pid in ids)
    assert 'survival_lime_local_1y' not in ids
    # Labels still resolve for encoded horizon plot ids opened from the combo.
    base, days = parse_horizon_plot_id('survival_lime_local@180')
    assert base == 'survival_lime_local' and days == 180.0


def test_survival_lime_groups_use_time_combo_sentinels():
    from survival_interpretability import get_interpretability_plot_groups

    groups = dict(get_interpretability_plot_groups(
        'SurvivalLIME',
        'survival',
        eval_times=[30.0, 90.0],
    ))
    assert groups.get('Local Survival Plot') == ['__survival_lime_local_horizon__']
    assert groups.get('Local Tables') == ['__survival_lime_table_horizon__']
    assert 'LIME approximation — Local Survival Curves' not in groups
    assert 'LIME approximation — Tables' not in groups
    native = groups.get('Local Cox Surrogate', [])
    assert 'survival_lime_native_bar' in native
    assert 'survival_lime_native_table' in native


def test_survshap_groups_include_dynamic_summaries():
    from survival_interpretability import get_interpretability_plot_groups

    groups = get_interpretability_plot_groups(
        'SurvSHAP',
        'survival',
        eval_times=[30.0, 90.0],
    )
    titles = [title for title, _pids in groups]
    assert 'SurvSHAP(t) — continuous time' not in titles
    assert titles.index('Global Explanation') < titles.index('Local Explanation')
    by_title = dict(groups)
    local_section = by_title.get('Local Explanation', [])
    assert '__survshap_waterfall_horizon__' in local_section
    assert 'survshap_native_lines' in local_section
    global_section = by_title.get('Global Explanation', [])
    assert '__survshap_summary_horizon__' in global_section
    assert '__survshap_dependence_horizon__' in global_section
    assert 'survshap_horizon_heatmap' in global_section
    assert 'survshap_horizon_lines' in global_section


def test_survshap_buttons_drop_section_prefixes():
    from survival_interpretability import get_plot_configs

    configs = get_plot_configs(
        'SurvSHAP',
        'survival',
        eval_times=[30.0, 90.0],
    )
    labels = [c[0] for c in configs]
    ids = [c[3] for c in configs]
    assert 'Variable Importance' not in labels
    assert 'Time-dependent SHAP(t)' in labels
    assert 'Mean |SHAP| Heatmap' in labels
    assert 'Mean |SHAP| vs Time' in labels
    assert not any(lb.startswith('SHAP Summary (') for lb in labels)
    assert not any(lb.startswith('Waterfall (') for lb in labels)
    assert not any(pid.startswith('survshap_summary@') for pid in ids)
    assert not any(pid.startswith('survshap_waterfall@') for pid in ids)
    assert not any('Native —' in lb or 'Approx. —' in lb for lb in labels)


def test_survival_lime_labels_still_resolve_for_encoded_ids():
    from survival_interpretability import HORIZON_EVENT_PROB_LABEL, interpretability_plot_label

    assert interpretability_plot_label(
        'SurvivalLIME', 'survival_lime_local@365', 'survival',
    ) == f'Local {HORIZON_EVENT_PROB_LABEL} at 1y'
    assert interpretability_plot_label(
        'SurvivalLIME', 'survival_lime_table@90', 'survival',
    ) == 'Explanation Table (90d)'


def test_survival_ice_groups_use_time_combo_sentinel():
    from survival_interpretability import (
        HORIZON_EVENT_PROB_LABEL,
        HORIZON_EVENT_PROB_SECTION,
        get_interpretability_plot_groups,
        get_plot_configs,
        interpretability_plot_label,
    )

    configs = get_plot_configs('ICE', 'survival', eval_times=[30.0, 90.0])
    ids = [c[3] for c in configs]
    assert 'ice_plot' in ids
    assert not any(pid.startswith('ice_survival@') for pid in ids)

    groups = dict(get_interpretability_plot_groups(
        'ICE', 'survival', eval_times=[30.0, 90.0],
    ))
    assert groups.get(HORIZON_EVENT_PROB_SECTION) == ['__ice_survival_horizon__']
    assert 'ice_plot' in groups.get('Individual Curves', [])
    assert interpretability_plot_label(
        'ICE', 'ice_survival@30', 'survival',
    ) == f'ICE — {HORIZON_EVENT_PROB_LABEL} at 30d'


def test_survival_pdp_groups_use_time_combo_sentinel():
    from survival_interpretability import (
        HORIZON_EVENT_PROB_LABEL,
        HORIZON_EVENT_PROB_SECTION,
        get_interpretability_plot_groups,
        get_plot_configs,
        interpretability_plot_label,
    )

    configs = get_plot_configs(
        'Partial Dependence Plot', 'survival', eval_times=[30.0, 90.0],
    )
    ids = [c[3] for c in configs]
    assert 'pdp_single' in ids
    assert 'pdp_two' in ids
    assert 'pdp_grid' in ids
    assert not any(pid.startswith('pdp_survival@') for pid in ids)

    groups = dict(get_interpretability_plot_groups(
        'Partial Dependence Plot', 'survival', eval_times=[30.0, 90.0],
    ))
    assert groups.get(HORIZON_EVENT_PROB_SECTION) == ['__pdp_survival_horizon__']
    assert interpretability_plot_label(
        'Partial Dependence Plot', 'pdp_survival@90', 'survival',
    ) == f'PDP — {HORIZON_EVENT_PROB_LABEL} at 90d'
