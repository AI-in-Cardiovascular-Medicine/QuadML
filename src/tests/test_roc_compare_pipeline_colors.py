# -*- coding: utf-8 -*-
"""Per-combo color overrides on Combined ROC keep global Train/Test colors."""
from shared.gui.visualization_gui import VisualizationGUI


class _ModeParent:
    def __init__(self, mode):
        self.current_mode = mode


def test_override_color_applies_only_to_that_pipeline_and_split():
    fallback = '#36A2EB'
    state = {
        'pipeline_curve_colors': {
            'svc-stem': {'train': '#112233', 'test': '#445566'},
            'rf-stem': {'train': '#abcdef'},
        }
    }
    assert VisualizationGUI._curve_compare_override_color(
        state, 'svc-stem', 'train', fallback,
    ) == '#112233'
    assert VisualizationGUI._curve_compare_override_color(
        state, 'svc-stem', 'test', fallback,
    ) == '#445566'
    assert VisualizationGUI._curve_compare_override_color(
        state, 'rf-stem', 'test', fallback,
    ) == fallback
    assert VisualizationGUI._curve_compare_override_color(
        state, 'missing', 'train', fallback,
    ) == fallback
    assert VisualizationGUI._curve_compare_override_color(
        None, 'svc-stem', 'train', fallback,
    ) == fallback
    assert VisualizationGUI._curve_compare_override_color(
        state, '', 'train', fallback,
    ) == fallback


def test_result_curve_color_uses_pipeline_id():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    fallback = '#FF6384'
    fill_state = {
        'pipeline_curve_colors': {
            'extra-trees': {'test': '#00aa00'},
        }
    }
    result = {'pipeline_id': 'extra-trees', 'data': {}}
    other = {'pipeline_id': 'svc', 'data': {}}
    assert viz._curve_compare_result_curve_color(
        fill_state, result, 'test', fallback,
    ) == '#00aa00'
    assert viz._curve_compare_result_curve_color(
        fill_state, result, 'train', fallback,
    ) == fallback
    assert viz._curve_compare_result_curve_color(
        fill_state, other, 'test', fallback,
    ) == fallback


def test_pipeline_choices_dedupe_stable_ids():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [
        {'pipeline_id': 'a-stem', 'data': {}},
        {'pipeline_id': 'b-stem', 'data': {}},
        {'pipeline_id': 'a-stem', 'data': {}},
    ]
    choices = viz._curve_compare_pipeline_choices(results)
    ids = [pid for pid, _name in choices]
    assert ids == ['a-stem', 'b-stem']


def test_color_to_toolbar_hex():
    assert VisualizationGUI._color_to_toolbar_hex('#FF6384') == '#FF6384'
    assert VisualizationGUI._color_to_toolbar_hex((1.0, 0.0, 0.0)) == '#ff0000'
    assert VisualizationGUI._color_to_toolbar_hex((0, 128, 255)) == '#0080ff'


def test_new_curve_compare_state_has_empty_override_map():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz._REGRESSION_BAR_TRAIN_COLOR = '#36A2EB'
    viz._REGRESSION_BAR_TEST_COLOR = '#FF6384'
    viz._AUC_FILL_DEFAULT_COLOR = '#FFFFFF'
    state = viz._new_curve_compare_plot_state('train_test')
    assert state['pipeline_curve_colors'] == {}
    assert state['active_pipeline_id'] == ''
    assert state['pale_other_curves'] is False
    assert 'train' in state
    assert 'test' in state


def test_pale_curve_color_blends_toward_white():
    paled = VisualizationGUI._pale_curve_color('#0000ff', amount=0.5)
    assert paled.lower() == '#7f7fff'


def test_pale_other_curves_only_dims_non_selected_pipeline():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    fill_state = {
        'pale_other_curves': True,
        'active_pipeline_id': 'svc-stem',
        'pipeline_curve_colors': {
            'svc-stem': {'test': '#112233'},
        },
    }
    focused = {'pipeline_id': 'svc-stem'}
    other = {'pipeline_id': 'rf-stem'}
    assert viz._curve_compare_should_pale_result(fill_state, focused) is False
    assert viz._curve_compare_should_pale_result(fill_state, other) is True
    focused_style = viz._curve_compare_plot_style_kwargs(
        fill_state, focused, 'test', '#FF6384',
    )
    other_style = viz._curve_compare_plot_style_kwargs(
        fill_state, other, 'test', '#FF6384',
    )
    assert focused_style['pale'] is False
    assert focused_style['color'] == '#112233'
    assert focused_style['zorder'] > other_style['zorder']
    assert other_style['pale'] is True
    assert other_style['color'] != '#FF6384'
    assert other_style['alpha'] < focused_style['alpha']


def test_classification_pale_curves_are_fainter_than_other_modes():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    fill_state = {
        'pale_other_curves': True,
        'active_pipeline_id': 'svc-stem',
    }
    other = {'pipeline_id': 'rf-stem'}
    viz.parent = _ModeParent('classification')
    cls_style = viz._curve_compare_plot_style_kwargs(
        fill_state, other, 'test', '#FF6384',
    )
    viz.parent = _ModeParent('survival')
    surv_style = viz._curve_compare_plot_style_kwargs(
        fill_state, other, 'test', '#FF6384',
    )
    assert cls_style['pale'] is True
    assert surv_style['pale'] is True
    assert cls_style['alpha'] <= 0.10
    assert cls_style['alpha'] < surv_style['alpha']
    assert cls_style['linewidth'] < surv_style['linewidth']


def test_pale_other_curves_off_leaves_all_curves_full():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    fill_state = {
        'pale_other_curves': False,
        'active_pipeline_id': 'svc-stem',
    }
    other = {'pipeline_id': 'rf-stem'}
    assert viz._curve_compare_should_pale_result(fill_state, other) is False
    style = viz._curve_compare_plot_style_kwargs(
        fill_state, other, 'test', '#FF6384',
    )
    assert style['pale'] is False
    assert style['color'] == '#FF6384'


def test_overlay_pale_state_copies_combo_fields():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    color_state = {
        'pale_other_curves': True,
        'active_pipeline_id': 'pipe-a',
        'pipeline_curve_colors': {'pipe-a': {'test': '#111111'}},
        'train': '#36A2EB',
    }
    style_state = {'font_size': 10, 'legend_position': 'Best'}
    merged = viz._overlay_pale_state(color_state, style_state)
    assert merged['pale_other_curves'] is True
    assert merged['active_pipeline_id'] == 'pipe-a'
    assert merged['font_size'] == 10
    assert merged['pipeline_curve_colors']['pipe-a']['test'] == '#111111'


def test_classification_pale_other_hides_non_focused_legend():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = _ModeParent('classification')
    fill_state = {
        'pale_other_curves': True,
        'active_pipeline_id': 'svc-stem',
    }
    focused = {'pipeline_id': 'svc-stem'}
    other = {'pipeline_id': 'rf-stem'}
    focused_label = viz._classification_roc_compare_legend_label(
        fill_state, focused, split_label='Test',
    )
    other_label = viz._classification_roc_compare_legend_label(
        fill_state, other, split_label='Test',
    )
    assert focused_label != '_nolegend_'
    assert 'Test' in focused_label
    assert other_label == '_nolegend_'


def test_classification_legend_keeps_all_when_pale_other_off():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = _ModeParent('classification')
    fill_state = {
        'pale_other_curves': False,
        'active_pipeline_id': 'svc-stem',
    }
    other = {'pipeline_id': 'rf-stem'}
    label = viz._classification_roc_compare_legend_label(
        fill_state, other, split_label='Test',
    )
    assert label != '_nolegend_'
    assert 'Test' in label


def test_non_classification_mode_keeps_pale_other_legends():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = _ModeParent('survival')
    fill_state = {
        'pale_other_curves': True,
        'active_pipeline_id': 'svc-stem',
    }
    other = {'pipeline_id': 'rf-stem'}
    label = viz._classification_roc_compare_legend_label(
        fill_state, other, split_label='Test',
    )
    assert label != '_nolegend_'


def test_pr_compare_uses_classification_focus_legend():
    import inspect
    source = inspect.getsource(VisualizationGUI._render_combined_pr_figure)
    assert source.count('self._classification_roc_compare_legend_label(') >= 2
    assert 'self._roc_compare_legend_label(' not in source
