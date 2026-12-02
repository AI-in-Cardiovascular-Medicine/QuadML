# -*- coding: utf-8 -*-
"""DeepSurv: a mini-batch with no events does not give a 0/0 loss and NaN weights."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for _p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip('torch')
pytest.importorskip('pycox')

from survival_estimator import SurvivalEstimator, build_survival_y_frame  # noqa: E402


def test_low_event_rate_without_validation_keeps_finite_predictions():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f'x{i}' for i in range(6)])
    duration = pd.Series(rng.exponential(10, n))
    event = pd.Series((rng.random(n) < 0.08).astype(int))
    est = SurvivalEstimator(
        model_name='DeepSurv', epochs=20, batch_size=32, hidden_dim=16,
        learning_rate=0.001, enable_early_stopping=False,
    )
    est.fit(X, build_survival_y_frame(duration, event))
    pred = np.asarray(est.predict(X), dtype=float)
    assert np.isfinite(pred).all()
    pickle.loads(pickle.dumps(est))
