# -*- coding: utf-8 -*-
"""Bootstrap CI error bars on discrimination / C-index plots."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_parse_bootstrap_ci_bracket():
    from shared.results.bootstrap_ci import parse_bootstrap_ci_bracket

    low, high = parse_bootstrap_ci_bracket('[0.6100, 0.7800]')
    assert abs(low - 0.61) < 1e-6
    assert abs(high - 0.78) < 1e-6
    assert all(np.isnan(x) for x in parse_bootstrap_ci_bracket(''))
    assert all(np.isnan(x) for x in parse_bootstrap_ci_bracket(None))


def test_asymmetric_ci_errors_and_matrix():
    from shared.results.bootstrap_ci import asymmetric_ci_errors, ci_error_matrix

    errs = asymmetric_ci_errors(0.70, 0.61, 0.78)
    assert errs is not None
    assert abs(errs[0] - 0.09) < 1e-9
    assert abs(errs[1] - 0.08) < 1e-9
    assert asymmetric_ci_errors(0.7, float('nan'), 0.8) is None

    mat = ci_error_matrix(
        [0.7, 0.6],
        [(0.61, 0.78), None],
    )
    assert mat is not None
    assert mat.shape == (2, 2)
    assert abs(mat[0, 0] - 0.09) < 1e-9
    assert abs(mat[1, 0] - 0.08) < 1e-9
    assert mat[0, 1] == 0.0 and mat[1, 1] == 0.0
    assert ci_error_matrix([0.5], [None]) is None


def test_bootstrap_ci_bounds_from_row_compact_and_numeric():
    from survival_plots import SurvivalPlots

    row = {
        'Harrell C-index | Test': 0.70,
        'Harrell C-index 95% CI | Test': '[0.6100, 0.7800]',
    }
    low, high = SurvivalPlots.bootstrap_ci_bounds_from_row(row, 'Harrell C-index', 'Test')
    assert abs(low - 0.61) < 1e-6
    assert abs(high - 0.78) < 1e-6

    row2 = {
        'Uno C-index | Test': 0.65,
        'Uno C-index 95% CI low | Test': 0.55,
        'Uno C-index 95% CI high | Test': 0.74,
    }
    low2, high2 = SurvivalPlots.bootstrap_ci_bounds_from_row(row2, 'Uno C-index', 'Test')
    assert abs(low2 - 0.55) < 1e-9
    assert abs(high2 - 0.74) < 1e-9
    assert SurvivalPlots.bootstrap_ci_bounds_or_none(row2, 'Uno C-index', 'Train') is None


def test_draw_c_index_bar_with_ci_error_bars():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from survival_plots import BOOTSTRAP_CI_LEGEND_LABEL, SurvivalPlots

    fig, ax = plt.subplots()
    ok = SurvivalPlots().draw_c_index_bar_on_axes(
        ax,
        ['A', 'B'],
        [0.70, 0.62],
        train_values=[0.75, 0.68],
        values_ci=[(0.61, 0.78), (0.50, 0.70)],
        train_values_ci=[None, None],
        metric_name='Harrell C-index',
        title='CI smoke',
        show_values=True,
    )
    plt.close(fig)
    assert ok
    assert '95% CI' in ax.get_ylabel()
    legend = ax.get_legend()
    assert legend is not None
    assert BOOTSTRAP_CI_LEGEND_LABEL in [t.get_text() for t in legend.get_texts()]


def test_draw_c_index_bar_show_ci_false_hides_whiskers():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.container import ErrorbarContainer
    from survival_plots import BOOTSTRAP_CI_LEGEND_LABEL, SurvivalPlots

    fig, ax = plt.subplots()
    ok = SurvivalPlots().draw_c_index_bar_on_axes(
        ax,
        ['A'],
        [0.70],
        train_values=[0.75],
        values_ci=[(0.61, 0.78)],
        train_values_ci=[(0.68, 0.80)],
        metric_name='Harrell C-index',
        show_ci=False,
    )
    n_err = sum(1 for c in ax.containers if isinstance(c, ErrorbarContainer))
    legend = ax.get_legend()
    labels = [t.get_text() for t in legend.get_texts()] if legend is not None else []
    plt.close(fig)
    assert ok
    assert n_err == 0
    assert BOOTSTRAP_CI_LEGEND_LABEL not in labels
