# -*- coding: utf-8 -*-
"""Multiclass Combined ROC clarity (categorical colors, fonts, pale defaults)."""
import inspect

from shared.gui.visualization_gui import VisualizationGUI


def _rgb_tuple(color):
    hex_c = VisualizationGUI._color_to_toolbar_hex(color).lower()
    assert hex_c.startswith('#') and len(hex_c) >= 7
    return (
        int(hex_c[1:3], 16),
        int(hex_c[3:5], 16),
        int(hex_c[5:7], 16),
    )


def _mean_rgb_distance(a, b) -> float:
    ra, ga, ba = _rgb_tuple(a)
    rb, gb, bb = _rgb_tuple(b)
    return ((ra - rb) ** 2 + (ga - gb) ** 2 + (ba - bb) ** 2) ** 0.5


def test_multiclass_pipeline_colors_are_distinct_for_large_n():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    colors = viz._multiclass_roc_compare_pipeline_colors(12)
    assert len(colors) == 12
    # Neighboring pipelines must not collapse to near-identical blues.
    min_dist = min(
        _mean_rgb_distance(colors[i], colors[i + 1])
        for i in range(len(colors) - 1)
    )
    assert min_dist > 40.0


def test_binary_shade_from_base_still_uses_train_hue():
    shades = VisualizationGUI._compare_roc_pipeline_colors_from_base('#36A2EB', 8)
    assert len(shades) == 8
    # All shades stay in the blue family (R and G below B for typical Train blue).
    for r, g, b in (_rgb_tuple(c) for c in shades):
        assert b >= r
        assert b >= g


def test_seed_multiclass_colors_preserves_custom_override():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [
        {'pipeline_id': 'pipe-a', 'data': {}},
        {'pipeline_id': 'pipe-b', 'data': {}},
    ]
    fill_state = {
        'pipeline_curve_colors': {
            'pipe-a': {'train': '#112233', 'test': '#112233', 'external': '#112233'},
        },
        'active_pipeline_id': '',
        'pale_other_curves': False,
    }
    viz._seed_multiclass_roc_compare_pipeline_colors(fill_state, results)
    assert fill_state['pipeline_curve_colors']['pipe-a']['train'] == '#112233'
    assert fill_state['pipeline_curve_colors']['pipe-b']['train'] != '#112233'
    assert fill_state['pipeline_curve_colors']['pipe-b']['test'] == (
        fill_state['pipeline_curve_colors']['pipe-b']['train']
    )


def test_pale_default_only_for_large_multiclass_selection():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    small = [{'pipeline_id': f'p{i}', 'data': {}} for i in range(3)]
    large = [{'pipeline_id': f'p{i}', 'data': {}} for i in range(10)]

    small_state = {
        'pipeline_curve_colors': {},
        'active_pipeline_id': '',
        'pale_other_curves': False,
    }
    viz._apply_multiclass_roc_compare_plot_defaults(small_state, small)
    assert small_state['pale_other_curves'] is False

    large_state = {
        'pipeline_curve_colors': {},
        'active_pipeline_id': '',
        'pale_other_curves': False,
    }
    viz._apply_multiclass_roc_compare_plot_defaults(large_state, large)
    assert large_state['pale_other_curves'] is True
    assert large_state['active_pipeline_id'] == 'p0'


def test_multiclass_legend_font_floor_kwarg_exists():
    source = inspect.getsource(VisualizationGUI._apply_roc_compare_legend)
    assert 'min_fontsize' in source
    mc_source = inspect.getsource(VisualizationGUI._render_multiclass_roc_compare)
    assert '_multiclass_roc_compare_pipeline_colors' in mc_source
    assert '_compare_split_curve_colors' not in mc_source
    assert '_apply_roc_compare_legend' in mc_source


def test_binary_render_still_uses_shade_from_split_colors():
    source = inspect.getsource(VisualizationGUI._render_binary_roc_compare)
    assert '_compare_split_curve_colors' in source
    assert '_multiclass_roc_compare_pipeline_colors' not in source


def test_generate_combined_roc_wires_multiclass_defaults():
    source = inspect.getsource(VisualizationGUI._generate_combined_roc_curves)
    assert '_apply_multiclass_roc_compare_plot_defaults' in source
    assert '_MULTICLASS_ROC_COMPARE_FONT_FLOOR' in source
    assert 'QScrollArea' in source
    assert 'set_aspect' in inspect.getsource(
        VisualizationGUI._render_multiclass_roc_compare,
    )


def test_multiclass_figure_size_matches_binary_panel_proportions():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz._classification_results_root = lambda: ''
    viz._viz_curve_compare_splits = lambda _data_type: [('Test', 'test')]
    viz._roc_compare_is_multiclass = lambda *_a, **_k: True
    viz._roc_compare_class_info = lambda *_a, **_k: (5, ['a', 'b', 'c', 'd', 'e'])
    panel_w, panel_h = VisualizationGUI._roc_viz_figsize(1)
    fig_w, fig_h = viz._combined_roc_figure_size([], 'Test')
    # Single-split multiclass uses 2 class panels per row, giving 3 rows x 2 cols.
    assert fig_w == float(panel_w * 2 + 0.6)
    assert fig_h == float(panel_h * 3 + 1.4)


def test_binary_combined_roc_figure_size_unchanged():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz._viz_curve_compare_splits = lambda _data_type: [('Test', 'test')]
    viz._roc_compare_is_multiclass = lambda *_a, **_k: False
    assert viz._combined_roc_figure_size([], 'Test') == (11.0, 6.5)


def test_multiclass_grid_is_two_class_plots_per_row_for_single_split():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    rows, cols, layout = viz._multiclass_roc_compare_grid_shape(5, 1)
    assert layout == 'class_grid'
    assert cols == 2
    assert rows == 3
    rows2, cols2, layout2 = viz._multiclass_roc_compare_grid_shape(5, 2)
    assert layout2 == 'class_by_split'
    assert rows2 == 5
    assert cols2 == 2


def test_multiclass_key_text_is_pipe_separated_combos():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz._classification_curve_compare_label_context = lambda _results: (
        {},
        'All pipelines used Z-Sc for Cleaning.',
    )
    viz._pipeline_display_from_data = lambda data: data.get('name', '?')
    results = [
        {'pipeline_id': 'a', 'data': {'name': 'No DR | LR'}},
        {'pipeline_id': 'b', 'data': {'name': 'No DR | DT'}},
        {'pipeline_id': 'c', 'data': {'name': 'LDA | NB'}},
    ]
    text = viz._multiclass_roc_compare_key_text(results)
    assert text.startswith('#1 No DR | LR | #2 No DR | DT | #3 LDA | NB')
    assert 'Z-Sc for Cleaning' in text
    assert 'Pipeline color key' not in text
