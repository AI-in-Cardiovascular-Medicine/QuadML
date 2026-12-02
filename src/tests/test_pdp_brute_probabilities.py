# -*- coding: utf-8 -*-
"""Classification PDP uses brute force, so a boosted classifier without a scaler is
shown in probabilities, not tree-recursion log-odds."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.gui.interpretability_gui import InterpretabilityGUI  # noqa: E402


def test_pdp_single_in_probability_scale():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=['a', 'b', 'c'])
    y = (X['a'] * 3 + rng.normal(size=300) > 0).astype(int)
    model = GradientBoostingClassifier(random_state=0).fit(X, y)
    fake = SimpleNamespace(
        _parse_pdp_ice_survival_horizon=lambda pid: (None, None),
        _resolve_pdp_estimator_and_data=lambda interp: (model, X),
        _interpret_pdp_primary_feature=lambda interp: 'a',
    )
    fake._cached_pdp_display = (
        lambda *a, **k: InterpretabilityGUI._cached_pdp_display(InterpretabilityGUI, *a, **k)
    )
    fig, ax = plt.subplots()
    InterpretabilityGUI._generate_pdp_plot(fake, 'pdp_single', SimpleNamespace(), ax)
    ys = np.concatenate([l.get_ydata() for a in fig.axes for l in a.get_lines()])
    plt.close(fig)
    assert ys.size and ys.min() >= 0.0 and ys.max() <= 1.0
