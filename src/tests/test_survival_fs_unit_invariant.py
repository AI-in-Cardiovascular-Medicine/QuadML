# -*- coding: utf-8 -*-
"""Survival RFE and Cox-LASSO select the same features when one column's units change
(x1000), as Select K Best does."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.pipeline.feature_selector import FeatureSelector  # noqa: E402


def _data(scale):
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f'x{i}' for i in range(5)])
    lin = 1.0 * X['x0'] - 0.5 * X['x1'] + 0.3 * X['x2']
    t = rng.exponential(np.exp(-lin))
    c = rng.exponential(2.0, n)
    from survival_estimator import build_survival_y_frame
    y = build_survival_y_frame(pd.Series(np.minimum(t, c)), pd.Series((t <= c).astype(int)))
    X = X.copy()
    X['x0'] = X['x0'] * scale
    return X, y


def _selected(method, scale):
    X, y = _data(scale)
    fs = FeatureSelector(method, n_features=2, task_type='survival').fit(X, y)
    return sorted(fs.get_selected_features(X))


@pytest.mark.parametrize('method', ['Recursive Feature Elimination', 'Lasso'])
def test_selection_does_not_depend_on_units(method):
    assert _selected(method, 1.0) == _selected(method, 1000.0)
    assert 'x0' in _selected(method, 1000.0)
