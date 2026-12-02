# -*- coding: utf-8 -*-
"""AFT covariates come from each model's location block without Intercept, so Weibull
does not zero-pad and Log-Normal / Log-Logistic align ndarray input."""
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

from survival_metrics import align_lifelines_predictors, lifelines_fitted_covariate_names  # noqa: E402

lifelines = pytest.importorskip('lifelines')


def _df():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(150, 3)), columns=['a', 'b', 'c'])
    df['T'] = rng.exponential(np.exp(0.5 * df['a'])) + 0.1
    df['E'] = 1
    return df


@pytest.mark.parametrize('fitter, name', [
    (lifelines.WeibullAFTFitter, 'Weibull AFT'),
    (lifelines.LogNormalAFTFitter, 'Log-Normal AFT'),
    (lifelines.LogLogisticAFTFitter, 'Log-Logistic AFT'),
])
def test_covariates_and_ndarray_alignment(fitter, name):
    df = _df()
    f = fitter(penalizer=0.1).fit(df, 'T', 'E')
    assert lifelines_fitted_covariate_names(f, name) == ['a', 'b', 'c']
    X = df[['a', 'b', 'c']]
    from_frame = f.predict_median(align_lifelines_predictors(X, f, name))
    from_array = f.predict_median(align_lifelines_predictors(X.to_numpy(), f, name))
    assert np.allclose(np.asarray(from_frame), np.asarray(from_array))
    assert np.std(np.asarray(from_array)) > 0  # not constant


def test_no_overlap_raises():
    df = _df()
    f = lifelines.WeibullAFTFitter(penalizer=0.1).fit(df, 'T', 'E')
    with pytest.raises(ValueError, match='none of the'):
        align_lifelines_predictors(pd.DataFrame({'x': [1.0], 'y': [2.0]}), f, 'Weibull AFT')


def test_unsorted_named_columns_are_matched_by_name():
    # lifelines AFT stores covariates sorted; input order must not be relabelled.
    df = _df().rename(columns={'a': 'zeta', 'b': 'alpha', 'c': 'mid'})
    X = df[['zeta', 'alpha', 'mid']]
    f = lifelines.WeibullAFTFitter(penalizer=0.1).fit(df, 'T', 'E')
    aligned = align_lifelines_predictors(X, f, 'Weibull AFT')
    assert list(aligned.columns) == ['alpha', 'mid', 'zeta']
    np.testing.assert_allclose(aligned['zeta'], X['zeta'])


def test_ten_or_more_positional_columns_keep_their_values():
    # Fit labels '0'..'11' sort as text ('0', '1', '10', '11', '2', ...); predict gets ints.
    rng = np.random.default_rng(1)
    arr = rng.normal(size=(150, 12))
    fit_df = pd.DataFrame(arr, columns=[str(i) for i in range(12)])
    fit_df['T'] = rng.exponential(np.exp(0.8 * arr[:, 10])) + 0.1
    fit_df['E'] = 1
    f = lifelines.WeibullAFTFitter(penalizer=0.1).fit(fit_df, 'T', 'E')
    reference = np.asarray(f.predict_median(fit_df.drop(columns=['T', 'E'])))
    for X in (pd.DataFrame(arr), arr):
        aligned = align_lifelines_predictors(X, f, 'Weibull AFT')
        np.testing.assert_allclose(aligned['10'], arr[:, 10])
        np.testing.assert_allclose(np.asarray(f.predict_median(aligned)), reference)
