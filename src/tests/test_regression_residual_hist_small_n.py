# -*- coding: utf-8 -*-
"""Residual histograms render for splits with n<8 and for perfect fits."""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from regression.regression_plots import RegressionPlots, _normaltest_p_text  # noqa: E402

RNG = np.random.RandomState(0)
Y_TRAIN = RNG.normal(size=50)
P_TRAIN = Y_TRAIN + RNG.normal(size=50)
Y_SMALL = RNG.normal(size=5)
P_SMALL = Y_SMALL + RNG.normal(size=5)


def _text(ax):
    return '\n'.join(t.get_text() for t in ax.texts)


def test_p_text_cases():
    assert _normaltest_p_text(np.arange(5.0)) == 'n.a. (n<8)'
    assert _normaltest_p_text(np.zeros(20)) == 'n.a. (constant)'
    float(_normaltest_p_text(RNG.normal(size=50)))


def test_single_small_and_perfect_fit():
    plots = RegressionPlots()
    fig, ax = plt.subplots()
    plots._render_residual_histogram_axes(ax, Y_SMALL, P_SMALL, 'test')
    assert 'n.a. (n<8)' in _text(ax)
    plt.close(fig)
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        plots._render_residual_histogram_axes(ax, Y_TRAIN, Y_TRAIN, 'train')
    assert 'n.a. (constant)' in _text(ax) and 'nan' not in _text(ax)
    plt.close(fig)


def test_overlays_keep_train_panel_with_small_splits():
    plots = RegressionPlots()
    fig, ax = plt.subplots()
    plots._render_residual_histogram_both(
        ax, Y_TRAIN, P_TRAIN, Y_SMALL, P_SMALL, train_color='#3498db', test_color='#e67e22',
    )
    assert 'n.a. (n<8)' in _text(ax)
    plt.close(fig)
    fig, ax = plt.subplots()
    plots._render_residual_histogram_triple(
        ax, Y_TRAIN, P_TRAIN, Y_SMALL, P_SMALL, Y_SMALL[:3], P_SMALL[:3],
        train_color='#3498db', test_color='#e67e22', ext_color='#2ecc71',
    )
    assert _text(ax).count('n.a. (n<8)') == 2
    plt.close(fig)
