# -*- coding: utf-8 -*-
"""Survival Side-by-Side compare plots."""
from __future__ import annotations

import os
import sys

_CODE_DIR = __file__.replace('\\', '/').rsplit('/tests/', 1)[0]
_SURV = os.path.join(_CODE_DIR, 'survival_analysis')
for p in (_CODE_DIR, _SURV):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_compare_plot_button_specs_intersection():
    from survival_visualization import compare_plot_button_specs_for_models

    cox_only = compare_plot_button_specs_for_models(['CoxPH'])
    cats = {s[4] for s in cox_only}
    assert 'risk_km' in cats
    assert 'calibration' in cats
    assert 'risk_distribution' in cats
    assert 'calibration_horizon' in cats
    assert 'td_auc_horizon' in cats
    assert 'risk_hist_train' not in cats
    assert 'km_both' not in cats  # resolved KM split cats are not Side by Side buttons
    assert 'mean_calibration' in cats
    assert 'calibration_slope' in cats
    assert 'ici' in cats
    assert 'discrimination_metrics' in cats
    assert 'c_index_bar' not in cats
    assert 'na_both' not in cats
    assert 'median_survival' not in cats
    assert 'km_all' not in cats
    assert 'aft_qq' not in cats

    weibull = compare_plot_button_specs_for_models(['Weibull AFT'])
    weibull_cats = {s[4] for s in weibull}
    assert 'aft_qq' in weibull_cats
    assert 'aft_probability' in weibull_cats
    assert 'aft_timeline' in weibull_cats
    assert 'risk_km' in weibull_cats

    mixed_aft = compare_plot_button_specs_for_models(
        ['Cox Proportional Hazards', 'Weibull AFT'],
    )
    mixed_aft_cats = {s[4] for s in mixed_aft}
    assert 'risk_km' in mixed_aft_cats
    assert 'aft_qq' in mixed_aft_cats
    assert 'aft_timeline' in mixed_aft_cats

    mixed = compare_plot_button_specs_for_models(['CoxPH', 'Kaplan-Meier'])
    mixed_cats = {s[4] for s in mixed}
    assert 'km' not in mixed_cats  # KM / NA curves are not in the comparison panel
    assert 'risk_km' in mixed_cats

    for baseline_only in (['Kaplan-Meier'], ['Nelson-Aalen'], ['Kaplan-Meier', 'Nelson-Aalen']):
        assert compare_plot_button_specs_for_models(baseline_only) == []


def test_survival_td_auc_horizon_side_by_side_toolbar_exposes_series_options():
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    td_auc = viz._survival_toolbar_style_state('td_auc_horizon')
    cal_hz = viz._survival_toolbar_style_state('calibration_horizon')
    assert td_auc is not None
    assert 'connect_points' in td_auc and 'show_ci' in td_auc
    assert cal_hz is not None
    assert 'connect_points' in cal_hz and 'show_ci' in cal_hz
    kwargs = viz._survival_chart_render_kwargs({}, td_auc, 'td_auc_horizon')
    assert kwargs.get('connect_points') is True
    assert kwargs.get('show_ci') is True
    assert viz._survival_chart_supports_color_toolbar('td_auc_horizon', live_curve=False)


def test_survival_side_by_side_ui_hooks():
    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py')
    text = open(path, encoding='utf-8').read()
    assert "addTab(self.performance_side_by_side_tab, 'Side by Side')" in text
    assert 'def _show_survival_compare_plot' in text
    assert 'def _refresh_survival_compare_combos' in text
    assert 'def _populate_survival_side_by_side_split_combo' in text
    assert 'def _populate_survival_side_by_side_checkboxes' in text
    assert 'survival_compare_select_all_btn' in text
    assert 'survival_compare_clear_btn' in text
    assert 'survival_compare_checkboxes' in text
    assert 'draw_survival_compare_plots' in text
    compare_fn = text.split('def _show_survival_compare_plot')[1].split(
        'def _refresh_survival_model_viz_combos',
    )[0]
    assert 'for combo_result in pipeline_results' in compare_fn
    assert 'ordered_splits_from_subset_key' in compare_fn
    assert 'range(0, len(pipeline_results), 2)' not in compare_fn
    assert '_descriptive_side_by_side_rows' in compare_fn
    assert 'partition_side_by_side_pipeline_rows' in compare_fn
    assert 'side_by_side_unavailable_models_message' in compare_fn
    assert '_survival_chart_render_kwargs' in compare_fn
    assert '_append_regression_color_palette_toolbar' in compare_fn
    assert 'unsupported_models' in compare_fn
    src = open(
        os.path.join(_SURV, 'survival_visualization.py'), encoding='utf-8',
    ).read()
    draw_fn = src.split('def draw_survival_compare_plots')[1]
    assert 'ordered_splits_from_subset_key' in draw_fn
    assert 'subset_key=split' in draw_fn
    assert 'valid = valid[:n]' not in draw_fn
    assert 'survival_compare_pipeline_combo' in text
    assert 'survival_compare_data_type_combo' in text
    assert "addTab(survival_side_tab, 'Side by Side')" not in text
    # Add All toggle replaced by Select All / Clear All checklist.
    assert 'survival_compare_add_all_btn = QPushButton' not in text
    assert '_on_survival_side_by_side_select_all_clicked' in text
    assert '_on_survival_side_by_side_clear_clicked' in text


def test_draw_survival_compare_helpers_exist():
    from survival_visualization import (
        draw_survival_compare_plots,
        ordered_splits_from_subset_key,
        survival_compare_snapshot_figsize,
        _snapshot_survival_plot,
    )
    assert callable(draw_survival_compare_plots)
    assert survival_compare_snapshot_figsize('risk_km')[0] > 0
    assert callable(_snapshot_survival_plot)
    assert ordered_splits_from_subset_key('train') == ('train',)
    assert ordered_splits_from_subset_key('train_test') == ('train', 'test')
    assert ordered_splits_from_subset_key('train_test_external') == (
        'train', 'test', 'external',
    )
    assert ordered_splits_from_subset_key('test_external') == ('test', 'external')


def test_survival_combo_label_includes_model_not_na():
    """Pipeline combos must show CoxPH / WbAFT, not N/A in the model slot."""
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)

    class _Parent:
        current_mode = 'survival'

    viz.parent = _Parent()
    cox = {
        'Cleaning Method': 'Interquartile Range',
        'Imputation Algorithm': 'Simple Imputation_median',
        'Scaling Method': 'Standard Scaler',
        'Feature Selection': 'Select K Best',
        'Survival Model': 'Cox Proportional Hazards',
    }
    weibull = dict(cox)
    weibull['Survival Model'] = 'Weibull AFT'
    cox_label = viz._pipeline_display_from_data(cox)
    wb_label = viz._pipeline_display_from_data(weibull)
    assert cox_label.endswith('CoxPH'), cox_label
    assert wb_label.endswith('WbAFT'), wb_label
    assert 'N/A' not in cox_label
    assert cox_label != wb_label
    assert viz._roc_compare_pipeline_name({'data': cox}).endswith('CoxPH')
    assert viz._cm_pipeline_legend_label(cox).endswith('CoxPH')
    cox_stem = viz._pipeline_id_from_data(cox)
    wb_stem = viz._pipeline_id_from_data(weibull)
    assert cox_stem != wb_stem


def test_aft_buttons_only_for_aft_models():
    from survival_visualization import _aft_model_allowed, plot_button_specs_for_model

    assert _aft_model_allowed('Weibull AFT')
    assert _aft_model_allowed('Weibull')
    assert _aft_model_allowed('WbAFT')
    assert _aft_model_allowed('Log-Normal AFT')
    assert not _aft_model_allowed('Cox Proportional Hazards')
    assert not _aft_model_allowed('Random Survival Forest (RSF)')

    weibull_cats = {s[4] for s in plot_button_specs_for_model('Weibull AFT')}
    cox_cats = {s[4] for s in plot_button_specs_for_model('Cox Proportional Hazards')}
    assert 'aft_qq' in weibull_cats
    assert 'aft_probability' in weibull_cats
    assert 'aft_timeline' in weibull_cats
    assert 'aft_qq' not in cox_cats
    assert 'risk_km' in cox_cats
    assert 'aft_qq' in {s[4] for s in plot_button_specs_for_model('Weibull')}


def test_compare_pipeline_aft_buttons_follow_selected_model():
    from types import SimpleNamespace
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(current_mode='survival')
    viz._survival_models_for_metric_compare_selection = lambda: ['Cox Proportional Hazards']
    cox_ids = [b[1] for b in viz._get_selected_chart_buttons_for_mode()]
    assert 'aft_qq_selected' not in cox_ids
    assert 'c_index_selected' in cox_ids

    viz._survival_models_for_metric_compare_selection = lambda: ['Weibull AFT']
    aft_ids = [b[1] for b in viz._get_selected_chart_buttons_for_mode()]
    assert 'aft_qq_selected' in aft_ids
    assert 'aft_probability_selected' in aft_ids
    assert 'aft_timeline_selected' in aft_ids


def test_aft_side_by_side_message_for_non_aft_model():
    from matplotlib.figure import Figure
    from survival_visualization import (
        aft_plot_unavailable_message,
        draw_survival_compare_plots,
    )

    msg = aft_plot_unavailable_message('aft_qq', 'Cox Proportional Hazards')
    assert 'Weibull' in msg
    assert 'Cox Proportional Hazards' in msg
    assert 'Final_Results' not in msg

    fig = Figure()
    draw_survival_compare_plots(
        fig,
        [{
            'type': 'csv',
            'data': {
                'Survival Model': 'Cox Proportional Hazards',
                'Feature Selection': 'Select K Best',
                'Scaling Method': 'Standard Scaler',
                'Imputation Algorithm': 'Simple Imputation_median',
            },
        }],
        '/nonexistent-results-root',
        'aft_qq',
        subset_key='test',
    )
    blob = ' '.join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert 'Weibull' in blob
    assert 'Final_Results' not in blob


def test_aft_mixed_combos_show_model_message_not_final_results(monkeypatch):
    """Add-all with Cox + Weibull: plot Weibull first; Cox only in a footer note."""
    import numpy as np
    import survival_visualization as sv
    from matplotlib.figure import Figure

    fake = np.zeros((8, 8, 3), dtype=np.uint8)

    def fake_snap(data, *args, **kwargs):
        model = str(data.get('Survival Model') or data.get('Model') or '')
        if 'Weibull' in model:
            return fake
        return None

    monkeypatch.setattr(sv, '_snapshot_survival_plot', fake_snap)

    cox = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_median',
    }
    weibull = dict(cox)
    weibull['Survival Model'] = 'Weibull AFT'

    fig = Figure()
    sv.draw_survival_compare_plots(
        fig,
        [
            {'type': 'csv', 'data': cox},
            {'type': 'csv', 'data': weibull},
        ],
        '/nonexistent-results-root',
        'aft_qq',
        subset_key='test',
    )
    blob = ' '.join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert 'Weibull' in blob
    assert 'Cox Proportional Hazards' in blob
    assert 'Not available for' in blob
    assert 'Final_Results' not in blob
    assert 'Predicted S(t) cache not found' not in blob
    image_axes = [
        ax for ax in fig.axes
        if getattr(ax, 'images', None) and len(ax.images) > 0
    ]
    assert len(image_axes) == 1


def test_risk_vs_duration_skips_km_with_footer(monkeypatch):
    """KM cannot generate Risk vs Duration; Cox plots first with a KM footer."""
    import numpy as np
    import survival_visualization as sv
    from matplotlib.figure import Figure

    fake = np.zeros((8, 8, 3), dtype=np.uint8)

    def fake_snap(data, *args, **kwargs):
        model = str(data.get('Survival Model') or data.get('Model') or '')
        if model == 'Kaplan-Meier':
            raise AssertionError('KM should not be snapshotted for risk_vs_duration')
        return fake

    monkeypatch.setattr(sv, '_snapshot_survival_plot', fake_snap)

    base = {
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_median',
    }
    km = dict(base, **{'Survival Model': 'Kaplan-Meier'})
    cox = dict(base, **{'Survival Model': 'Cox Proportional Hazards'})
    na = dict(base, **{'Survival Model': 'Nelson-Aalen'})

    available, unsupported = sv.partition_side_by_side_pipeline_rows(
        [
            {'type': 'csv', 'data': km},
            {'type': 'csv', 'data': cox},
            {'type': 'csv', 'data': na},
        ],
        'risk_vs_duration',
    )
    assert len(available) == 1
    assert unsupported == ['Kaplan-Meier', 'Nelson-Aalen']

    fig = Figure()
    sv.draw_survival_compare_plots(
        fig,
        [
            {'type': 'csv', 'data': km},
            {'type': 'csv', 'data': cox},
            {'type': 'csv', 'data': na},
        ],
        '/nonexistent-results-root',
        'risk_vs_duration',
        subset_key='test',
    )
    blob = ' '.join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert 'Risk vs Duration is not available for' in blob
    assert 'Kaplan-Meier' in blob
    assert 'Nelson-Aalen' in blob
    assert 'Predicted S(t) cache not found' not in blob
    assert any(
        getattr(ax, 'images', None) and len(ax.images) > 0
        for ax in fig.axes
    )


def test_model_allowed_for_side_by_side_categories():
    from survival_visualization import _model_allowed_for_category

    assert _model_allowed_for_category('Kaplan-Meier', 'km')
    assert not _model_allowed_for_category('Kaplan-Meier', 'risk_vs_duration')
    assert not _model_allowed_for_category('Nelson-Aalen', 'aft_qq')
    assert _model_allowed_for_category('Weibull AFT', 'aft_qq')
    assert _model_allowed_for_category('Cox Proportional Hazards', 'risk_vs_duration')
    assert not _model_allowed_for_category('Cox Proportional Hazards', 'aft_qq')
    # Resolved Side-by-Side snapshot categories must map to button roots.
    assert _model_allowed_for_category(
        'Cox Proportional Hazards', 'td_auc_horizon_test',
    )
    assert _model_allowed_for_category(
        'Cox Proportional Hazards', 'td_auc_horizon_both',
    )
    assert _model_allowed_for_category(
        'Cox Proportional Hazards', 'calibration_horizon_external',
    )
    assert not _model_allowed_for_category(
        'Kaplan-Meier', 'td_auc_horizon_test',
    )
    try:
        from survival_config import SSVM_MODEL_NAME
    except ImportError:
        SSVM_MODEL_NAME = 'Survival Support Vector Machine (SSVM)'
    assert not _model_allowed_for_category(SSVM_MODEL_NAME, 'risk_vs_duration')
    assert _model_allowed_for_category(SSVM_MODEL_NAME, 'td_auc_horizon')
    assert _model_allowed_for_category(SSVM_MODEL_NAME, 'td_auc_horizon_test')


def test_td_auc_side_by_side_snapshot_allows_resolved_category(monkeypatch):
    """Side-by-Side resolves td_auc_horizon to td_auc_horizon_test; must still draw."""
    import numpy as np
    import survival_visualization as sv
    from matplotlib.figure import Figure

    fake = np.zeros((8, 8, 3), dtype=np.uint8)
    seen = []

    def fake_snap(data, results_root, category, **kwargs):
        seen.append((category, kwargs.get('subset_key')))
        # Mimic real snapshot resolve path
        cat = sv.resolve_survival_category_for_split(
            category, kwargs.get('subset_key') or 'test',
        )
        assert sv._model_allowed_for_category(
            str(data.get('Survival Model') or ''), cat,
        )
        return fake

    monkeypatch.setattr(sv, '_snapshot_survival_plot', fake_snap)

    cox = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_median',
    }
    fig = Figure()
    sv.draw_survival_compare_plots(
        fig,
        [{'type': 'csv', 'data': cox}],
        '/nonexistent-results-root',
        'td_auc_horizon',
        subset_key='train_test',
    )
    assert seen == [
        ('td_auc_horizon', 'train'),
        ('td_auc_horizon', 'test'),
    ]
    assert any(
        getattr(ax, 'images', None) and len(ax.images) > 0
        for ax in fig.axes
    )


def test_performance_compare_allows_single_combo():
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    assert viz._min_pipeline_comparisons_required() == 1
    assert 'at least 2' not in VisualizationGUI._COMPARE_PIPELINE_EMPTY_HINT.lower()

    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py')
    text = open(path, encoding='utf-8').read()
    enable = text.split(
        'def _update_survival_compare_plot_buttons_enabled',
    )[1].split('def ')[0]
    guard = text.split('def _show_survival_compare_plot')[1].split(
        'def _refresh_survival_model_viz_combos',
    )[0]
    assert '_min_pipeline_comparisons_required()' in enable
    assert '_min_pipeline_comparisons_required()' in guard
    assert '>= 2' not in enable
    assert '< 2' not in guard.split('QMessageBox.warning')[0]
    assert 'partition_side_by_side_pipeline_rows' in guard
    assert 'side_by_side_unavailable_models_message' in guard
    assert "cat == 'km'" in enable
    assert "cat == 'na'" in enable
    assert "'Kaplan-Meier' in selected_models" in enable
    assert "'Nelson-Aalen' in selected_models" in enable
    rebuild = text.split('def _rebuild_survival_compare_plot_buttons')[1].split('def ')[0]
    assert 'compare_plot_button_specs_for_models' in rebuild
    assert 'merged.append' not in rebuild
    assert '_all_survival_pipeline_csv_results()' not in rebuild
    assert 'group_plot_button_specs' in rebuild or 'store_category_property' in rebuild
    populate = text.split('def _populate_survival_plot_button_groups')[1].split('def ')[0]
    make_section = text.split('def _make_survival_plot_section')[1].split('def ')[0]
    assert 'survival_category' in populate or 'survival_category' in make_section
    assert 'SurvivalPlotSection' in populate or 'SurvivalPlotSection' in make_section
    assert 'Clinical Utility' in populate
    assert 'Risk Stratification' in populate


def test_side_by_side_never_shows_baseline_curves():
    """KM / NA baseline curves are not in the comparison panel, even when selected."""
    from types import SimpleNamespace
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.survival_compare_plot_buttons_list = []
    viz.survival_compare_plot_section_widgets = []
    viz.survival_compare_plot_buttons_layout = SimpleNamespace()

    calls = []

    def _fake_populate(**kwargs):
        calls.append(kwargs.get('specs') or [])

    viz._clear_survival_plot_button_host = lambda *a, **k: None
    viz._get_survival_compare_pipeline_results = lambda: [
        {'type': 'csv', 'data': {'Survival Model': 'Cox Proportional Hazards'}},
    ]
    viz._all_survival_pipeline_csv_results = lambda: [
        {'type': 'csv', 'data': {'Survival Model': 'Kaplan-Meier'}},
        {'type': 'csv', 'data': {'Survival Model': 'Cox Proportional Hazards'}},
    ]
    viz._populate_survival_plot_button_groups = _fake_populate
    viz._update_survival_compare_plot_buttons_enabled = lambda: None

    viz._rebuild_survival_compare_plot_buttons()
    cats = {s[4] for s in calls[0]}
    assert 'km' not in cats
    assert 'na' not in cats
    assert 'calibration' in cats

    viz._get_survival_compare_pipeline_results = lambda: [
        {'type': 'csv', 'data': {'Survival Model': 'Kaplan-Meier'}},
        {'type': 'csv', 'data': {'Survival Model': 'Cox Proportional Hazards'}},
    ]
    viz._rebuild_survival_compare_plot_buttons()
    cats2 = {s[4] for s in calls[1]}
    assert 'km' not in cats2
    assert 'calibration' in cats2


def test_descriptive_model_name_for_category():
    from survival_visualization import descriptive_model_name_for_category

    assert descriptive_model_name_for_category('km') == 'Kaplan-Meier'
    assert descriptive_model_name_for_category('km_train') == 'Kaplan-Meier'
    assert descriptive_model_name_for_category('na_both') == 'Nelson-Aalen'
    assert descriptive_model_name_for_category('risk_km') is None


def test_side_by_side_keeps_km_na_pipeline_results():
    from types import SimpleNamespace
    from shared.gui.visualization_gui import VisualizationGUI

    cox = {
        'Cleaning Method': 'Interquartile Range',
        'Imputation Algorithm': 'Simple Imputation_median',
        'Scaling Method': 'Standard Scaler',
        'Feature Selection': 'Select K Best',
        'Survival Model': 'Cox Proportional Hazards',
    }
    km = {'Survival Model': 'Kaplan-Meier'}
    na = {'Survival Model': 'Nelson-Aalen'}
    rows = [
        {'type': 'csv', 'data': cox},
        {'type': 'csv', 'data': km},
        {'type': 'csv', 'data': na},
    ]

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(
        current_mode='survival',
        results_gui=SimpleNamespace(load_pipeline_results=lambda **_k: rows),
    )
    km_stem = viz._pipeline_id_from_data(km)
    cox_stem = viz._pipeline_id_from_data(cox)
    viz._survival_compare_selected_stems = lambda: [km_stem]
    matched = viz._get_survival_compare_pipeline_results()
    assert [r['data']['Survival Model'] for r in matched] == ['Kaplan-Meier']

    viz._survival_compare_selected_stems = lambda: [cox_stem]
    cox_only = viz._get_survival_compare_pipeline_results()
    assert [r['data']['Survival Model'] for r in cox_only] == [
        'Cox Proportional Hazards',
    ]
    km_rows = viz._descriptive_side_by_side_rows('km')
    assert km_rows and km_rows[0]['data']['Survival Model'] == 'Kaplan-Meier'
    na_rows = viz._descriptive_side_by_side_rows('na')
    assert na_rows and na_rows[0]['data']['Survival Model'] == 'Nelson-Aalen'


def test_draw_survival_compare_skips_cox_for_km(monkeypatch):
    """KM side-by-side skips Cox rows instead of leaving blank Cox panels."""
    import numpy as np
    import survival_visualization as sv
    from matplotlib.figure import Figure

    fake = np.zeros((8, 8, 3), dtype=np.uint8)

    def fake_snap(data, *args, **kwargs):
        model = str(data.get('Survival Model') or '')
        if model == 'Kaplan-Meier':
            return fake
        raise AssertionError(f'unexpected snapshot for {model!r}')

    monkeypatch.setattr(sv, '_snapshot_survival_plot', fake_snap)

    fig = Figure()
    sv.draw_survival_compare_plots(
        fig,
        [
            {'type': 'csv', 'data': {'Survival Model': 'Cox Proportional Hazards'}},
            {'type': 'csv', 'data': {'Survival Model': 'Kaplan-Meier'}},
        ],
        '/nonexistent-results-root',
        'km',
        subset_key='test',
    )
    assert any(getattr(ax, 'images', None) and len(ax.images) > 0 for ax in fig.axes)
