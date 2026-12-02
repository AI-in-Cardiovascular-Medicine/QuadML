# -*- coding: utf-8 -*-
"""Plot Analyzer metric bars keep negative values (e.g. R² < 0) visible."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


def _ylim(mode, plot_type, heights):
    from shared.gui.visualization_gui import VisualizationGUI

    fig, ax = plt.subplots()
    VisualizationGUI._apply_plot_analyzer_normal_ylim(None, ax, mode=mode, plot_type=plot_type, heights=heights)
    lim = ax.get_ylim()
    plt.close(fig)
    return lim


def test_negative_r2_visible():
    bottom, top = _ylim('regression', 'r2', [0.6, -0.4])
    assert bottom == pytest.approx(-0.448) and top == pytest.approx(1.0)


def test_negative_bias_visible():
    bottom, _ = _ylim('regression', 'mean_residual_bias', [2.0, -3.0])
    assert bottom == pytest.approx(-3.36)


def test_non_negative_unchanged():
    assert _ylim('classification', 'accuracy', [0.7, 0.8]) == pytest.approx((0.0, 1.05))
    assert _ylim('regression', 'mae', [2.0, 4.0]) == pytest.approx((0.0, 4.6))
    assert _ylim('regression', 'mcc', [0.2]) == pytest.approx((-1.05, 1.05))
