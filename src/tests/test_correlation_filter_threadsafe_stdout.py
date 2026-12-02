# -*- coding: utf-8 -*-
"""Correlation filter fits under the threading backend do not leave sys.stdout
redirected; fit stays quiet, other output is unaffected."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.correlation_methods import CorrelationFilterTransformer  # noqa: E402


def _fit(seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(200, 30)), columns=[f'f{i}' for i in range(30)])
    X['dup'] = X['f0'] * 1.0001
    y = pd.Series(rng.integers(0, 2, 200))
    return CorrelationFilterTransformer(threshold=0.95).fit(X, y).removed_features_


def test_threaded_fits_leave_stdout_intact(capsys):
    before = sys.stdout
    results = Parallel(n_jobs=8, backend='threading')(delayed(_fit)(s) for s in range(64))
    assert sys.stdout is before
    assert all(r for r in results)
    out = capsys.readouterr().out
    assert '[CORRELATION] Removing highly correlated' not in out
    print('still visible')
    assert 'still visible' in capsys.readouterr().out
