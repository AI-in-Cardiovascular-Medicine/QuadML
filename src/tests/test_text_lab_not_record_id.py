# -*- coding: utf-8 -*-
"""A continuous lab stored as text with detection-limit entries is not auto-detected
as the record ID; it is coerced to numbers and kept as a feature."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402
from shared.data.sample_id import detect_record_id_columns  # noqa: E402


def _df(n=60):
    rng = np.random.default_rng(0)
    lab = [f'{v:.2f}' for v in rng.uniform(0.3, 9.0, n)]
    lab[0] = '<0.30'
    lab[5] = '<0.30'
    return pd.DataFrame({'crp': lab, 'age': rng.integers(20, 90, n), 'y': rng.integers(0, 2, n)})


def test_text_lab_not_auto_detected_as_id():
    assert 'crp' not in detect_record_id_columns(_df(), exclude=['y'])


def test_text_lab_kept_as_numeric_feature():
    out, rep = prepare_dataframe_for_ml(_df(), ['y'], max_onehot_categories=25, drop_identifiers=True)
    assert 'crp' in out.columns
    assert out['crp'].dtype.kind == 'f'
    assert 'crp' not in (rep.get('dropped_identifiers') or [])
    assert rep.get('sample_id_source_column') != 'crp'


def test_text_ids_still_detected():
    df = _df().assign(code=[f'P{i:04d}' for i in range(60)])
    assert 'code' in detect_record_id_columns(df, exclude=['y'])
