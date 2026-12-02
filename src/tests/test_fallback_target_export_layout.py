# -*- coding: utf-8 -*-
"""Without a run config or File Selection match, the interpretability target comes
from the export layout, not from alias names, so a predictor named 'class' stays a
feature and the real outcome never enters X."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.interpretability.interpretability_pipeline import split_features_and_outcomes  # noqa: E402


def _export():
    # sample_id + features + target, as written by build_selected_features_export.
    return pd.DataFrame({
        'sample_id': ['a', 'b', 'c', 'd'],
        'class': [1.0, 2.0, 3.0, 4.0],
        'age': [50, 60, 70, 80],
        'diagnosis': [0, 1, 0, 1],
    })


def test_alias_named_predictor_stays_feature():
    df = _export()
    X_tr, y_tr, X_te, y_te, target = split_features_and_outcomes(df, df.copy())
    assert target == 'diagnosis'
    assert list(X_tr.columns) == ['class', 'age']
    assert y_tr.tolist() == [0, 1, 0, 1]


def test_layout_skips_prediction_metadata():
    df = _export().assign(prediction=[0, 0, 1, 1], prediction_probability=[.1, .2, .8, .9])
    _, y_tr, _, _, target = split_features_and_outcomes(df, df.copy())
    assert target == 'diagnosis'


def test_preferred_target_still_wins():
    df = _export()
    _, _, _, _, target = split_features_and_outcomes(df, df.copy(), preferred_target='class')
    assert target == 'class'
