# -*- coding: utf-8 -*-
"""PR plots draw the no-skill line at precision = prevalence, not the anti-diagonal."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.plots.plotting import Plotting, draw_pr_no_skill_lines, pr_curve_prevalence  # noqa: E402


def _curve(n=200, prevalence=0.1, seed=0):
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < prevalence).astype(int)
    score = rng.rand(n) + 0.3 * y
    prec, rec, _ = precision_recall_curve(y, score)
    return prec, rec, y.mean()


def _hlines(ax):
    return [ln for ln in ax.get_lines() if len(set(ln.get_ydata())) == 1 and list(ln.get_xdata()) == [0, 1]]


def test_prevalence_read_from_curve():
    prec, rec, prev = _curve()
    assert pr_curve_prevalence(prec, rec) == pytest_approx(prev)
    assert pr_curve_prevalence(prec[::-1], rec[::-1]) == pytest_approx(prev)
    assert np.isnan(pr_curve_prevalence([], []))


def pytest_approx(x):
    import pytest
    return pytest.approx(x)


def test_one_grey_line_when_prevalence_shared_else_one_per_curve():
    prec, rec, prev = _curve()
    fig, ax = plt.subplots()
    draw_pr_no_skill_lines(ax, [(prec, rec, 'b', 'Train'), (prec, rec, 'r', 'Test')])
    lines = _hlines(ax)
    assert len(lines) == 1 and lines[0].get_ydata()[0] == pytest_approx(prev)
    assert 'prevalence' in lines[0].get_label()
    plt.close(fig)
    prec2, rec2, prev2 = _curve(prevalence=0.4, seed=1)
    fig, ax = plt.subplots()
    draw_pr_no_skill_lines(ax, [(prec, rec, 'b', 'Train'), (prec2, rec2, 'r', 'Test')])
    assert sorted(ln.get_ydata()[0] for ln in _hlines(ax)) == pytest_approx(sorted([prev, prev2]))
    plt.close(fig)


def test_saved_binary_png_has_no_antidiagonal(tmp_path):
    prec, rec, prev = _curve()
    captured = {}
    orig_close = plt.close

    def _grab(fig=None):
        target = fig if fig is not None else plt.gcf()
        if hasattr(target, 'axes') and target.axes:
            captured['ax'] = target.axes[0]
        return orig_close(fig) if fig is not None else orig_close()

    plt.close = _grab
    try:
        Plotting().plot_precision_recall(prec, rec, 'LR', str(tmp_path), 'test')
    finally:
        plt.close = orig_close
    ax = captured['ax']
    for ln in ax.get_lines():
        assert not (list(ln.get_xdata()) == [0, 1] and list(ln.get_ydata()) == [1, 0])
    assert any(ln.get_ydata()[0] == pytest_approx(prev) for ln in _hlines(ax))
