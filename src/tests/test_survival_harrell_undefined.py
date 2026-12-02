# -*- coding: utf-8 -*-
"""Harrell C is NaN when undefined; CV score skips those folds."""
from __future__ import annotations

import builtins
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
_SURV_DIR = _CODE_DIR / 'survival_analysis'
for p in (_CODE_DIR, _SURV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sklearn.model_selection import KFold  # noqa: E402

from survival_metrics import (  # noqa: E402
    bootstrap_survival_metric_cis,
    cv_defined_fold_mask,
    cv_scores_over_defined_folds,
    evaluate_survival_predictions,
    harrell_c_index,
    harrell_c_index_defined,
    make_cv_refit_over_defined_folds,
)


def test_no_events_gives_nan_not_one():
    d = np.array([5.0, 10.0, 15.0, 20.0])
    e = np.zeros(4, dtype=int)
    assert np.isnan(harrell_c_index(d, e, -d))
    assert not harrell_c_index_defined(d, e)


def test_no_admissible_pairs_gives_nan():
    # Only event is the longest time: no subject outlives it.
    d = np.array([5.0, 10.0, 15.0])
    e = np.array([0, 0, 1])
    assert np.isnan(harrell_c_index(d, e, np.array([0.1, 0.2, 0.3])))


def test_defined_split_unchanged():
    d = np.array([5.0, 10.0, 15.0, 20.0])
    e = np.array([1, 1, 0, 1])
    assert harrell_c_index(d, e, -d) == pytest.approx(1.0)
    assert harrell_c_index_defined(d, e)


def test_spearman_proxy_only_without_lifelines(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith('lifelines'):
            raise ImportError('no lifelines')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)
    d = np.array([5.0, 10.0, 15.0, 20.0])
    e = np.array([1, 1, 0, 1])
    assert harrell_c_index(d, e, -d) == pytest.approx(1.0)
    assert np.isnan(harrell_c_index(d, np.zeros(4, dtype=int), -d))


def test_split_metrics_report_nan_for_zero_event_split():
    d_tr = np.array([3.0, 6.0, 9.0, 12.0, 15.0, 18.0])
    e_tr = np.array([1, 0, 1, 1, 0, 1])
    d_ev = np.array([4.0, 8.0, 12.0, 16.0])
    out = evaluate_survival_predictions(
        d_tr, e_tr, d_ev, np.zeros(4, dtype=int), -d_ev, eval_times=[10.0],
    )
    assert np.isnan(out['Harrell C-index'])


def test_bootstrap_has_no_harrell_ci_without_events():
    rng = np.random.RandomState(0)
    n = 40
    d = rng.exponential(10.0, n) + 0.1
    out = bootstrap_survival_metric_cis(
        d, np.ones(n, dtype=int), d, np.zeros(n, dtype=int), -d,
        eval_times=[5.0], n_bootstrap=30,
    )
    assert np.isnan(out.get('Harrell C-index CI low', np.nan))
    assert np.isnan(out.get('Harrell C-index CI high', np.nan))


def test_cv_mask_and_scores_skip_undefined_folds():
    d = np.arange(1.0, 11.0)
    e = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    X = pd.DataFrame({'x': d})
    y = pd.DataFrame({'duration': d, 'event': e})
    cv = KFold(n_splits=2, shuffle=False)
    mask = cv_defined_fold_mask(cv, X, y, d, e)
    assert mask.tolist() == [True, False]

    cv_results = {
        'split0_test_score': np.array([0.6, 0.7, np.nan]),
        'split1_test_score': np.array([np.nan, np.nan, np.nan]),
    }
    means, sds = cv_scores_over_defined_folds(cv_results, mask)
    assert means[0] == pytest.approx(0.6)
    assert means[1] == pytest.approx(0.7)
    assert np.isnan(means[2])
    assert sds[0] == pytest.approx(0.0)
    assert make_cv_refit_over_defined_folds(mask)(cv_results) == 1


def test_fit_failure_on_defined_fold_keeps_candidate_nan():
    mask = np.array([True, True])
    cv_results = {
        'split0_test_score': np.array([0.9, 0.6]),
        'split1_test_score': np.array([np.nan, 0.65]),
    }
    means, _ = cv_scores_over_defined_folds(cv_results, mask)
    assert np.isnan(means[0])
    assert make_cv_refit_over_defined_folds(mask)(cv_results) == 1


def test_all_folds_undefined_gives_nan_score():
    mask = np.array([False, False])
    cv_results = {
        'split0_test_score': np.array([np.nan]),
        'split1_test_score': np.array([np.nan]),
    }
    means, sds = cv_scores_over_defined_folds(cv_results, mask)
    assert np.isnan(means[0]) and np.isnan(sds[0])
    assert make_cv_refit_over_defined_folds(mask)(cv_results) == 0
