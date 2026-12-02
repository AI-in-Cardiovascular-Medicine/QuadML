# -*- coding: utf-8 -*-
"""Log-Normal AFT retries with L-BFGS-B when lifelines' BFGS does not converge."""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _rossi():
    from lifelines.datasets import load_rossi

    d = load_rossi()
    X = d.drop(columns=['week', 'arrest'])
    X = (X - X.mean()) / X.std()
    return X, pd.DataFrame({'duration': d['week'].astype(float), 'event': d['arrest'].astype(int)})


def test_lognormal_elastic_net_point_now_fits():
    from survival_estimator import build_survival_estimator

    X, y = _rossi()
    est = build_survival_estimator('Log-Normal AFT').set_params(penalizer=1.0, l1_ratio=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        est.fit(X, y)  # plain lifelines BFGS raises ConvergenceError here
    assert est._fitted._scipy_fit_method == 'L-BFGS-B'
    assert np.isfinite(est.predict(X.head(5))).all()


def test_converging_fit_keeps_default_optimizer():
    from survival_estimator import build_survival_estimator

    X, y = _rossi()
    est = build_survival_estimator('Log-Normal AFT').set_params(penalizer=0.01, l1_ratio=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        est.fit(X, y)
    assert est._fitted._scipy_fit_method == 'BFGS'
