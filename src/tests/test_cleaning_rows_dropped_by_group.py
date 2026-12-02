# -*- coding: utf-8 -*-
"""Row cleaning reports training rows dropped per class / event status."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.data_clean import (  # noqa: E402
    fit_outlier_cleaning_report_estimators,
    make_outlier_cleaning_estimators,
)


def _data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list('abcd'), index=range(100, 300))
    y = pd.Series(np.r_[np.zeros(180, int), np.ones(20, int)], index=X.index)
    X.loc[y == 1] += 4.0  # shifted cases look like outliers
    return X, y


def test_per_class_drop_summary(capsys):
    X, y = _data()
    feat, samp = make_outlier_cleaning_estimators(sample_level_method='Isolation Forest')
    report = fit_outlier_cleaning_report_estimators(X, feat, samp, groups=y, group_label='class')
    by = report['rows_dropped_by_group']
    assert set(by) == {'0', '1'}
    assert by['1'].split('/')[1].startswith('20')
    assert '[CLEANING] Training rows dropped by row cleaning per class' in capsys.readouterr().out


def test_without_groups_unchanged():
    X, _y = _data()
    feat, samp = make_outlier_cleaning_estimators(sample_level_method='Isolation Forest')
    report = fit_outlier_cleaning_report_estimators(X, feat, samp)
    assert 'rows_dropped_by_group' not in report
