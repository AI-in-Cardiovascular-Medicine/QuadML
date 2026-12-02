# -*- coding: utf-8 -*-
"""Unambiguous US thousands separators parsed, single comma stays decimal;
entity word alone (patient_age) is not an ID name for the integer rule;
label levels counted after case/space normalization, as in the preview."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import (  # noqa: E402
    _coerce_numeric_text,
    is_likely_identifier_column,
    prepare_dataframe_for_ml,
    resolve_binary_label_encoding_preview,
)


def test_thousands_and_decimal_comma():
    out, failures = _coerce_numeric_text(pd.Series(['1,234,567', '1,234.5', '2,5', '0,125', '12']))
    assert out.tolist() == [1234567.0, 1234.5, 2.5, 0.125, 12.0]
    assert failures == 0


def test_measurements_with_entity_names_kept():
    n = 20
    ages = pd.Series(np.random.default_rng(1).choice(np.arange(18, 95), n, replace=False))
    for name in ('patient_age', 'subject_weight', 'patient_birthweight_g'):
        assert not is_likely_identifier_column(name, ages, n), name
    assert is_likely_identifier_column('patient_id', ages, n)
    assert is_likely_identifier_column('subject_no', ages.astype(float), n)


def test_case_variants_encoded_binary_like_preview():
    y = pd.Series(['CKD', 'ckd', 'notckd', 'ckd\t', 'notckd', 'CKD'] * 5)
    preview = resolve_binary_label_encoding_preview(y)
    assert preview is not None
    df = pd.DataFrame({'x': np.arange(len(y), dtype=float), 'label': y})
    out, _rep = prepare_dataframe_for_ml(df, ['label'], max_onehot_categories=25, drop_identifiers=False)
    assert set(out['label'].unique()) == {0, 1}
    assert out['label'].tolist() == [preview['mapping'][t.strip().lower()] for t in y]
