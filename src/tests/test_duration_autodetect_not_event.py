# -*- coding: utf-8 -*-
"""Duration auto-detect never picks a 0/1 status column such as survival_status."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from survival_validation import suggest_event_column, suggest_time_column  # noqa: E402


def _df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        'survival_status': rng.integers(0, 2, 100),
        'os_months': rng.uniform(1, 120, 100).round(1),
        'age': rng.integers(30, 90, 100),
    })


def test_status_column_not_duration():
    assert suggest_time_column(_df()) == 'os_months'


def test_event_and_duration_differ():
    df = _df()
    event = suggest_event_column(df)
    assert event == 'survival_status'
    assert suggest_time_column(df, exclude={event}) == 'os_months'
