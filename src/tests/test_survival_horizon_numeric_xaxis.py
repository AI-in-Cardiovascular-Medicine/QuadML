# -*- coding: utf-8 -*-
"""Survival Visualization: horizon profile plots use numeric day spacing."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_horizon_label_to_days_parses_short_tokens():
    from survival_plots import SurvivalPlots

    assert SurvivalPlots._horizon_label_to_days('30d') == 30.0
    assert SurvivalPlots._horizon_label_to_days('1y') == 365.0
    assert SurvivalPlots._horizon_label_to_days('1043d') == 1043.0


def test_td_auc_horizon_profile_uses_numeric_day_x():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from survival_plots import SurvivalPlots

    labels = ['30d', '200d', '220d', '1043d']
    metrics = {}
    for lb in labels:
        metrics[f'AUC {lb} | Test'] = 0.75

    fig = plt.figure()
    try:
        ok = SurvivalPlots().draw_td_auc_horizon_profile_on_figure(
            fig, metrics, split='Test', font_size=8,
        )
        assert ok
        ax = fig.axes[0]
        xdata = ax.lines[0].get_xdata()
        assert list(xdata) == [30.0, 200.0, 220.0, 1043.0]
        assert float(xdata[1]) - float(xdata[0]) > float(xdata[2]) - float(xdata[1])
        from survival_config import SURVIVAL_EVAL_HORIZON_XLABEL
        assert ax.get_xlabel() == SURVIVAL_EVAL_HORIZON_XLABEL
    finally:
        plt.close(fig)
