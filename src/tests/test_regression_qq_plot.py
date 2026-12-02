# -*- coding: utf-8 -*-
"""Q-Q residual plots use the fitted normal line, not y = x."""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib.figure import Figure
import numpy as np

_CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)


def _identity_lines(ax):
    found = []
    for line in ax.lines:
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        if x.size < 2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            continue
        if np.allclose(x, y, atol=1e-8):
            found.append(line)
    return found


def _finite_fit_slopes(ax):
    slopes = []
    for line in ax.lines:
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        if x.size != 2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            continue
        dx = float(x[-1] - x[0])
        if abs(dx) < 1e-12:
            continue
        slopes.append(float((y[-1] - y[0]) / dx))
    return slopes


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [t.get_text() for t in legend.get_texts()]


def test_single_qq_uses_fitted_normal_reference_not_identity():
    from regression.regression_plots import RegressionPlots

    rng = np.random.RandomState(0)
    y_true = rng.normal(0.0, 3.0, size=250)
    y_pred = np.zeros_like(y_true)
    fig = Figure()
    ax = fig.add_subplot(111)
    RegressionPlots()._render_residual_qq_axes(ax, y_true, y_pred, 'train')

    assert _identity_lines(ax) == []
    slopes = _finite_fit_slopes(ax)
    assert slopes, 'expected a fitted-normal reference line'
    assert any(abs(s - 3.0) < 0.6 for s in slopes)
    labels = _legend_texts(ax)
    assert 'Perfect Normal Distribution' not in labels
    assert RegressionPlots._QQ_NORMAL_REFERENCE_LABEL in labels


def test_overlay_qq_draws_per_split_fit_not_identity():
    from regression.regression_plots import RegressionPlots

    rng = np.random.RandomState(1)
    y_true_tr = rng.normal(0.0, 2.0, size=180)
    y_true_te = rng.normal(0.0, 4.0, size=180)
    y_pred = np.zeros(180)
    fig = Figure()
    ax = fig.add_subplot(111)
    RegressionPlots()._render_residual_qq_both(
        ax, y_true_tr, y_pred, y_true_te, y_pred,
        train_color='#3498db', test_color='#e74c3c',
    )

    assert _identity_lines(ax) == []
    slopes = _finite_fit_slopes(ax)
    assert len(slopes) >= 2
    assert any(abs(s - 2.0) < 0.7 for s in slopes)
    assert any(abs(s - 4.0) < 0.8 for s in slopes)
    labels = _legend_texts(ax)
    assert 'Perfect Normal Distribution' not in labels
    assert RegressionPlots._QQ_NORMAL_REFERENCE_LABEL in labels


def test_triple_qq_draws_per_split_fit_not_identity():
    from regression.regression_plots import RegressionPlots

    rng = np.random.RandomState(2)
    y_pred = np.zeros(160)
    fig = Figure()
    ax = fig.add_subplot(111)
    RegressionPlots()._render_residual_qq_triple(
        ax,
        rng.normal(0.0, 2.0, size=160), y_pred,
        rng.normal(0.0, 3.0, size=160), y_pred,
        rng.normal(0.0, 4.0, size=160), y_pred,
        train_color='#3498db', test_color='#e74c3c', ext_color='#16a085',
    )

    assert _identity_lines(ax) == []
    slopes = _finite_fit_slopes(ax)
    assert len(slopes) >= 3
    labels = _legend_texts(ax)
    assert 'Perfect Normal Distribution' not in labels
    assert RegressionPlots._QQ_NORMAL_REFERENCE_LABEL in labels


def test_qq_reference_color_follows_theme():
    from shared.gui import gui_theme
    from regression.regression_plots import RegressionPlots

    prev = gui_theme.is_dark_mode()
    plots = RegressionPlots()
    try:
        gui_theme.set_dark_mode(False)
        light = plots._qq_reference_line_color()
        gui_theme.set_dark_mode(True)
        dark = plots._qq_reference_line_color()
        assert light == '#636e72'
        assert dark.lower() == gui_theme.matplotlib_theme_tokens(dark=True)['tick'].lower()
    finally:
        gui_theme.set_dark_mode(prev)
