# -*- coding: utf-8 -*-
"""PDP plots honor the interpretability Color preset (sklearn _child* lines)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb


def test_sklearn_pdp_single_honors_color_preset():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import PartialDependenceDisplay
    from shared.interpretability.interpretability_plot_style import apply_interpretability_figure_style

    X = pd.DataFrame({'kappa': np.random.randn(80), 'age': np.random.randn(80)})
    y = X['kappa'] * 1.5 + np.random.randn(80) * 0.05
    model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)

    fig, ax = plt.subplots()
    try:
        PartialDependenceDisplay.from_estimator(model, X, ['kappa'], ax=ax)
        apply_interpretability_figure_style(
            fig, 'pdp_single', 'Partial Dependence Plot',
            style_state={'bar_color_preset': 'Coral / Steel'},
        )
        curve_colors = []
        rug_colors = []
        for axis in fig.axes:
            for line in axis.get_lines():
                curve_colors.append(tuple(to_rgb(line.get_color())))
            for coll in axis.collections:
                if type(coll).__name__ == 'LineCollection':
                    try:
                        rug_colors.append(tuple(to_rgb(coll.get_color()[0])))
                    except Exception:
                        rug_colors.append(tuple(to_rgb(coll.get_edgecolor()[0])))
        assert curve_colors, 'expected at least one PDP curve'
        assert np.allclose(curve_colors[0], to_rgb('#FF6F61'), atol=0.08)
        if rug_colors:
            assert np.allclose(rug_colors[0], to_rgb('#607D8B'), atol=0.08)
    finally:
        plt.close(fig)
