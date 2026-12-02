# -*- coding: utf-8 -*-
"""cleaning_report sample step must see feature-transformed train data."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_clean import (  # noqa: E402
    SampleOutlierSampler,
    fit_outlier_cleaning_report_estimators,
    make_outlier_cleaning_estimators,
)


class _MaskFirstCellFeat:
    """Minimal feature step: fit is a no-op; transform injects one NaN."""

    def __init__(self):
        self.report_ = {'feature_level': {'method': 'stub'}}
        self.feature_names_in_ = None

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        out = X.copy()
        out.iloc[0, 0] = np.nan
        return out


def test_sample_report_sees_feature_masked_missingness():
    X = pd.DataFrame(np.ones((10, 4)), columns=[f'f{i}' for i in range(4)])
    feat = _MaskFirstCellFeat()
    samp = SampleOutlierSampler(
        method=None,
        row_missing_pct_enabled=True,
        row_missing_pct=20.0,  # 1/4 is 25% missing, so drop row 0 after transform
        col_missing_pct_enabled=False,
    )

    samp_raw = SampleOutlierSampler(
        method=None,
        row_missing_pct_enabled=True,
        row_missing_pct=20.0,
        col_missing_pct_enabled=False,
    )
    dummy = pd.Series(np.zeros(len(X), dtype=int), index=X.index)
    samp_raw.fit_resample(X.copy(), dummy)
    raw_dropped = int(
        (samp_raw.report_ or {}).get('excessive_missing_rows_dropped_train', 0) or 0
    )

    report = fit_outlier_cleaning_report_estimators(X, feat, samp)
    chained_dropped = int(report.get('excessive_missing_rows_dropped_train', 0) or 0)

    assert raw_dropped == 0
    assert chained_dropped == 1
    assert 'feature_level' in report


def test_helper_does_not_mutate_train_frame():
    X = pd.DataFrame(np.random.RandomState(1).randn(20, 3), columns=['a', 'b', 'c'])
    X.iloc[0, 0] = 50.0
    before = X.copy()
    feat, samp = make_outlier_cleaning_estimators(
        method='Interquartile Range',
        sample_level_method='Isolation Forest',
        contamination=0.1,
    )
    fit_outlier_cleaning_report_estimators(X, feat, samp)
    pd.testing.assert_frame_equal(X, before)
