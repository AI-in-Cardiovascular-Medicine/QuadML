# -*- coding: utf-8 -*-
"""With a selected record ID, other columns with a standard ID name (mrn, accession)
are dropped too, as without a selection; similar-looking features stay."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402


def _df(n=30):
    return pd.DataFrame({
        'patient_id': [f'P{i:03d}' for i in range(n)],
        'MRN': [f'M{1000 + i}' for i in range(n)],
        'Accession': [f'A-{i}' for i in range(n)],
        'frailty_index': [0.1 * (i % 7) for i in range(n)],
        'mrn_count': [i % 3 for i in range(n)],
        'age': list(range(40, 40 + n)),
        'y': [i % 2 for i in range(n)],
    })


def _encode(df, protected=('y',)):
    return prepare_dataframe_for_ml(
        df, list(protected), max_onehot_categories=25, drop_identifiers=True,
        record_id_column='patient_id',
    )


def test_other_standard_ids_dropped_with_selected_id():
    out, rep = _encode(_df())
    assert rep['dropped_identifiers'] == ['patient_id', 'MRN', 'Accession']
    assert {'frailty_index', 'mrn_count', 'age', 'y'} <= set(out.columns)
    assert not {'patient_id', 'MRN', 'Accession'} & set(out.columns)
    assert rep['sample_id_source_column'] == 'patient_id'


def test_protected_column_with_id_name_kept():
    df = _df().rename(columns={'y': 'id'})
    out, rep = _encode(df, protected=('id',))
    assert 'id' in out.columns
    assert 'id' not in rep['dropped_identifiers']


def test_external_replays_same_drop():
    train = _df()
    _, rep = _encode(train)
    spec = rep['encoding_spec']
    ext, _ = prepare_dataframe_for_ml(
        _df(10), ['y'], max_onehot_categories=25, drop_identifiers=True,
        record_id_column='patient_id', reuse_encoding_spec=spec,
    )
    assert not {'MRN', 'Accession'} & set(ext.columns)
