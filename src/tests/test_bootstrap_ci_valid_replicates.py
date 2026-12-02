# -*- coding: utf-8 -*-
"""Bootstrap CIs are blank when the point estimate is undefined or fewer than 95%
of the draws were valid."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.results.bootstrap_ci import percentile_ci_from_replicates  # noqa: E402
from regression.search_regression import bootstrap_regression_metric_cis  # noqa: E402


def test_too_few_valid_replicates_blank_the_ci():
    vals = list(np.linspace(0, 1, 889))
    ci = percentile_ci_from_replicates({'AUC': vals}, n_requested=1000)
    assert np.isnan(ci['AUC 95% CI low']) and np.isnan(ci['AUC 95% CI high'])
    ok = percentile_ci_from_replicates({'AUC': list(np.linspace(0, 1, 960))}, n_requested=1000)
    assert np.isfinite(ok['AUC 95% CI low'])


def test_undefined_point_estimate_blanks_the_ci():
    ci = percentile_ci_from_replicates({'MSLE': [0.1, 0.2, 0.3]}, point={'MSLE': float('nan')})
    assert np.isnan(ci['MSLE 95% CI low'])


def test_default_call_unchanged():
    ci = percentile_ci_from_replicates({'R²': [0.1, 0.2, 0.3, 0.4]})
    assert np.isfinite(ci['R² 95% CI low'])


def test_regression_msle_ci_blank_with_negative_prediction():
    rng = np.random.default_rng(0)
    y = rng.uniform(1, 10, 60)
    pred = y + rng.normal(0, 1, 60)
    pred[0] = -1.0  # MSLE undefined on the full sample
    ci = bootstrap_regression_metric_cis(y, pred, n_bootstrap=200)
    assert np.isnan(ci['MSLE 95% CI low'])
    assert np.isfinite(ci['MAE 95% CI low'])
