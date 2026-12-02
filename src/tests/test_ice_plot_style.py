# -*- coding: utf-8 -*-
"""ICE plots follow sklearn: one colour for individuals, dashed average overlay."""
import numpy as np
from matplotlib.colors import to_rgb


def test_ice_partial_dependence_kwargs_match_sklearn_both():
    from shared.interpretability.interpretability_plot_style import ice_partial_dependence_kwargs

    kwargs = ice_partial_dependence_kwargs()
    assert kwargs['kind'] == 'both'
    assert kwargs['ice_lines_kw']['color'] == 'tab:blue'
    assert kwargs['pd_line_kw']['linestyle'] == '--'


def test_style_ice_plot_lines_uniform_curves_and_dashed_average():
    import matplotlib.pyplot as plt
    from shared.interpretability.interpretability_plot_style import style_ice_plot_lines

    fig, ax = plt.subplots()
    x = np.linspace(0.0, 1.0, 8)
    for offset in (0.0, 0.1, 0.2, 0.3):
        ax.plot(x, x + offset, color='#E53935', alpha=0.3, linewidth=0.5)
    ax.plot(x, x + 0.15, color='#2E7D32', linestyle='--', linewidth=1.0, label='average')
    ice_color = '#1e88e5'
    average_color = '#FF6F61'
    try:
        style_ice_plot_lines(ax, ice_color=ice_color, average_color=average_color)
        ice_rgbs = []
        average_lines = []
        for line in ax.get_lines():
            if line.get_linestyle() in ('--', 'dashed') or (line.get_label() or '') == 'average':
                average_lines.append(line)
            else:
                ice_rgbs.append(tuple(to_rgb(line.get_color())))
        assert len(average_lines) == 1
        assert average_lines[0].get_linestyle() in ('--', 'dashed')
        assert np.allclose(to_rgb(average_lines[0].get_color()), to_rgb(average_color), atol=0.08)
        assert ice_rgbs
        assert len(set(ice_rgbs)) == 1
        assert np.allclose(ice_rgbs[0], to_rgb(ice_color), atol=0.08)
    finally:
        plt.close(fig)


def test_generic_ice_style_does_not_alternate_line_colors():
    import matplotlib.pyplot as plt
    from shared.interpretability.interpretability_plot_style import apply_interpretability_figure_style

    fig, ax = plt.subplots()
    x = np.linspace(0.0, 1.0, 6)
    for offset in (0.0, 0.2, 0.4):
        ax.plot(x, x + offset, color='tab:blue', alpha=0.3, linewidth=0.5)
    ax.plot(x, x + 0.2, color='tab:orange', linestyle='--', linewidth=1.5, label='average')
    try:
        apply_interpretability_figure_style(
            fig, 'ice_plot', 'ICE',
            style_state={'bar_color_preset': 'Coral / Steel'},
        )
        ice_rgbs = []
        for line in ax.get_lines():
            if line.get_linestyle() in ('--', 'dashed') or (line.get_label() or '') == 'average':
                assert line.get_linestyle() in ('--', 'dashed')
            else:
                ice_rgbs.append(tuple(np.round(to_rgb(line.get_color()), 5)))
        assert len(set(ice_rgbs)) == 1
    finally:
        plt.close(fig)
