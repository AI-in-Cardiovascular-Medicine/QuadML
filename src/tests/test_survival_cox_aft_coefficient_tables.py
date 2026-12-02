# -*- coding: utf-8 -*-
"""Cox/AFT coefficient tables must not report p-values (penalized + post-selection)."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
if _SURVIVAL_DIR not in sys.path:
    sys.path.insert(0, _SURVIVAL_DIR)

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter

from survival_metrics import (
    cox_ph_coefficient_dataframe,
    aft_lambda_coefficient_dataframe,
)


def _toy_survival_frame(seed: int = 0, n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({'x1': rng.normal(size=n), 'x2': rng.normal(size=n)})
    df['duration'] = rng.exponential(scale=100, size=n) + 1
    df['event'] = rng.integers(0, 2, size=n)
    return df


def test_cox_coefficient_dataframe_has_no_p_value_column():
    df = _toy_survival_frame()
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df, duration_col='duration', event_col='event')

    coef_df = cox_ph_coefficient_dataframe(cph)
    assert 'p_value' not in coef_df.columns
    for expected in ('covariate', 'coef', 'hazard_ratio', 'hr_lower_95', 'hr_upper_95'):
        assert expected in coef_df.columns


def test_aft_coefficient_dataframe_has_no_p_value_column():
    df = _toy_survival_frame()
    aft = WeibullAFTFitter(penalizer=0.1)
    aft.fit(df, duration_col='duration', event_col='event')

    coef_df = aft_lambda_coefficient_dataframe(aft)
    assert 'p_value' not in coef_df.columns
    for expected in ('covariate', 'coef', 'acceleration_factor'):
        assert expected in coef_df.columns


def test_cox_coefficient_dataframe_empty_has_no_p_value_column():
    assert 'p_value' not in cox_ph_coefficient_dataframe(None).columns


def test_aft_coefficient_dataframe_empty_has_no_p_value_column():
    assert 'p_value' not in aft_lambda_coefficient_dataframe(None).columns


def test_aft_coefficients_for_all_aft_fitters_without_intercept():
    # Log-Normal (mu_) and Log-Logistic (alpha_) are not empty; Intercept is not a covariate.
    from lifelines import LogLogisticAFTFitter, LogNormalAFTFitter

    df = _toy_survival_frame()
    for fitter_cls in (WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter):
        aft = fitter_cls(penalizer=0.1).fit(df, duration_col='duration', event_col='event')
        coef_df = aft_lambda_coefficient_dataframe(aft)
        assert sorted(coef_df['covariate']) == ['x1', 'x2'], fitter_cls.__name__
        np.testing.assert_allclose(coef_df['acceleration_factor'], np.exp(coef_df['coef']))
