# -*- coding: utf-8 -*-
"""Sample-level outlier detection never drops more than 25% of the training rows,
and the report gives the actual drop rate."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.data_clean import DataCleaner, SampleOutlierSampler  # noqa: E402


def _frame(n=200, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=['a', 'b', 'c'])
    X.iloc[:4] = 15.0  # a few clear outliers
    return X, pd.Series(rng.randint(0, 2, n))


def test_mass_drop_is_refused():
    X, _ = _frame()
    cleaner = DataCleaner(df=X)
    preds = np.where(np.arange(len(X)) < 80, -1, 1)  # 40% flagged
    out = cleaner._drop_outlier_rows(X, preds, 'OneClassSVM')
    assert len(out) == len(X)
    assert 'no rows were dropped' in cleaner.last_sample_level_drop_note


def test_all_rows_flagged_keeps_data():
    X, _ = _frame()
    out = DataCleaner(df=X)._drop_outlier_rows(X, -np.ones(len(X)), 'LOF')
    assert len(out) == len(X)


def test_user_params_with_mass_drop_drop_nothing_and_report_it():
    X, y = _frame()
    sampler = SampleOutlierSampler(sample_level_method='One-Class SVM', nu=0.6)
    X_out, y_out = sampler.fit_resample(X, y)
    report = sampler.report_['sample_level']
    assert len(X_out) == len(X) and len(y_out) == len(y)
    assert report['rows_dropped'] == 0 and report['rows_dropped_pct'] == 0.0
    assert 'more than the 25% limit' in report['notes']


def test_normal_auto_selection_reports_actual_rate():
    X, y = _frame()
    sampler = SampleOutlierSampler(sample_level_method='Isolation Forest')
    X_out, _ = sampler.fit_resample(X, y)
    report = sampler.report_['sample_level']
    dropped = len(X) - len(X_out)
    assert 0 < dropped <= 0.25 * len(X)
    assert report['rows_dropped_pct'] == round(100 * dropped / len(X), 1)
    assert f'Dropped {dropped} of {len(X)} rows' in report['notes']


def test_small_cohort_auto_one_class_svm_capped():
    # Every auto candidate flags > 25% here (without the cap, 9 of 30 rows would be dropped).
    rng = np.random.RandomState(1)
    X = pd.DataFrame(rng.normal(size=(30, 10)))
    X_out, _ = SampleOutlierSampler(sample_level_method='One-Class SVM').fit_resample(X, pd.Series(np.zeros(30)))
    assert len(X_out) == 30
