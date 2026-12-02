# -*- coding: utf-8 -*-
"""Two-level event/label words are oriented by meaning: a dictionary word keeps its
code (dead=1, so lost=0), and relapse/recurrence/progression are events."""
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

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402
from survival_validation import infer_event_positive_for_column  # noqa: E402


def _encode(values, protected=True):
    df = pd.DataFrame({'x': np.arange(len(values), dtype=float),
                       'status': pd.Series(values, dtype=object), 'y': [0, 1] * (len(values) // 2)})
    out, _ = prepare_dataframe_for_ml(df, ['status'] if protected else ['y'], drop_identifiers=False)
    return dict(zip(values, out['status'] if protected else out.filter(like='status').iloc[:, 0]))


@pytest.mark.parametrize('event, censored', [
    ('Dead', 'Lost'), ('Relapse', 'Remission'), ('Progression', 'Stable'), ('Recurrence', 'Disease-free'),
])
def test_event_word_is_coded_one(event, censored):
    codes = _encode([event, censored, event, censored])
    assert codes[event] == 1 and codes[censored] == 0
    assert infer_event_positive_for_column('status', [event, censored]) == 1


def test_feature_two_level_stays_alphabetical():
    codes = _encode(['Lost', 'Dead', 'Lost', 'Dead'], protected=False)
    assert codes['Dead'] == 0 and codes['Lost'] == 1
