# -*- coding: utf-8 -*-
"""Mostly numeric text features (e.g. lab values with '<5') become numeric before
identifier detection and categorical encoding, on the training file and, through
the encoding spec, on the external file."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402


def _train(n=100):
    rng = np.random.RandomState(0)
    lab = [str(round(v, 1)) for v in rng.uniform(1, 50, n)]
    lab[3] = '<5'
    lab[7] = None
    return pd.DataFrame({
        'patient_id': [f'{i:06d}' for i in range(n)],
        'lab': lab,
        'comma': [f'{v:.1f}'.replace('.', ',') for v in rng.uniform(1, 9, n)],
        'grade': ['1', '2', '3a', '4'] * (n // 4),
        'y': rng.randint(0, 2, n),
    })


def _encode(df, **kw):
    return prepare_dataframe_for_ml(
        df, ['y'], max_onehot_categories=25, drop_identifiers=True,
        record_id_column='patient_id', **kw,
    )


def test_lab_column_kept_numeric_with_text_value_missing():
    out, rep = _encode(_train())
    assert out['lab'].dtype.kind == 'f'
    assert int(out['lab'].isna().sum()) == 2  # '<5' and the original missing value
    assert rep['numeric_text_coerced']['lab'] == 1
    assert out['comma'].dtype.kind == 'f'


def test_mostly_text_column_stays_categorical():
    out, _ = _encode(_train())
    assert 'grade' not in out.columns
    assert {'grade_1', 'grade_3a'} <= set(out.columns)


def test_record_id_values_unchanged():
    _, rep = _encode(_train())
    assert rep['sample_id_values'][:2] == ['000000', '000001']


def test_external_file_parsed_with_training_decision():
    _, rep = _encode(_train())
    ext = pd.DataFrame({'patient_id': ['900001'], 'lab': ['>200'], 'comma': ['3,5'],
                        'grade': ['3a'], 'y': [1]})
    out, ext_rep = _encode(ext, reuse_encoding_spec=rep['encoding_spec'])
    assert np.isnan(out['lab'].iloc[0])
    assert out['comma'].iloc[0] == 3.5
    assert ext_rep['numeric_coercion_failures'] == {'lab': 1}
