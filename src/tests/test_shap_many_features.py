# -*- coding: utf-8 -*-
"""Default SHAP works with 250+ input features (permutation needs 2*p+1 evaluations)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

pytest.importorskip('shap')


@pytest.mark.parametrize('n_features', [8, 30, 260])
def test_default_shap_runs(n_features):
    from sklearn.linear_model import LogisticRegression

    from shared.interpretability.interpretability_session import Interpret

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(60, n_features)), columns=[f'f{i}' for i in range(n_features)])
    y = pd.Series((X['f0'] > 0).astype(int))
    model = LogisticRegression(max_iter=500).fit(X, y)
    interpret = Interpret(model, X, X.iloc[:2], y, y.iloc[:2], method='shap')
    interpret.gui_mode = 'classification'
    interpret.explain_split = 'test'
    interpret._run_shap()
    assert interpret.get_shap_values_for_split('test').values.shape[:2] == (2, n_features)
