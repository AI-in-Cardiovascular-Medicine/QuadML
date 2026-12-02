# -*- coding: utf-8 -*-
"""Repeating clinical scores and codes are kept; real IDs are dropped."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import (  # noqa: E402
    detect_identifier_columns,
    is_likely_identifier_column,
)

N = 600
_RNG = np.random.RandomState(0)


@pytest.mark.parametrize('name, values', [
    ('frailty_index', _RNG.randint(0, 40, N)),
    ('charlson_comorbidity_index', _RNG.randint(0, 20, N)),
    ('case_count', _RNG.randint(0, 30, N)),
])
def test_integer_scores_with_hint_tokens_are_kept(name, values):
    assert not is_likely_identifier_column(name, pd.Series(values), N)


@pytest.mark.parametrize('name, values', [
    ('patient_id', np.arange(N)),
    ('patient_id', np.repeat(np.arange(N // 3), 3)),
    ('Subject ID', np.repeat(np.arange(N // 2), 2)),
    ('id', np.repeat(np.arange(N // 4), 4)),
    ('PatientNumber', np.arange(N)),
    ('sample_code', [f'S{i:04d}' for i in range(N)]),
])
def test_real_identifiers_are_detected(name, values):
    assert is_likely_identifier_column(name, pd.Series(values), N)


_CODES = ['I21', 'I25', 'I50', 'E11', 'C50', 'J44', 'N18', 'I10', 'K70', 'F32',
          'G30', 'C34', 'I48', 'J18', 'A41']


@pytest.mark.parametrize('name, values', [
    ('diagnosis', _RNG.choice(_CODES, N)),
    ('tnm_stage', _RNG.choice([f'T{t}N{n}' for t in range(1, 5) for n in range(3)], N)),
    ('ward', _RNG.choice([f'WARD{i}' for i in range(20)], N)),
    ('case_type', _RNG.choice([f'type{i}' for i in range(16)], N)),
])
def test_repeating_codes_are_kept(name, values):
    assert not is_likely_identifier_column(name, pd.Series(values), N)


def test_unique_text_codes_still_detected():
    values = pd.Series([f'P{i:05d}' for i in range(N)])
    assert is_likely_identifier_column('pt', values, N)
    assert is_likely_identifier_column('case_ref', values, N)


def test_detect_identifier_columns_on_mixed_frame():
    df = pd.DataFrame({
        'patient_id': np.repeat(np.arange(N // 3), 3),
        'frailty_index': _RNG.randint(0, 40, N),
        'age': _RNG.randint(20, 90, N),
    })
    assert detect_identifier_columns(df) == ['patient_id']
