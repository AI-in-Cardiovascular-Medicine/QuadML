# -*- coding: utf-8 -*-
"""A column numeric in training but text in the external file is parsed as numbers
(decimal comma accepted), not re-encoded as categories; failures are counted."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402


def _train():
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        'crp': rng.uniform(1, 50, 60).round(1),
        'ldh': rng.uniform(100, 300, 60).round(),
        'sex': ['m', 'f'] * 30,
        'target': [0, 1] * 30,
    })


def _external(n_rows, crp, ldh):
    return pd.DataFrame({'crp': crp, 'ldh': ldh, 'sex': ['m', 'f'] * (n_rows // 2), 'target': [0, 1] * (n_rows // 2)})


def _fit_and_reuse(external):
    train_out, report = prepare_dataframe_for_ml(_train(), protected_columns=['target'])
    ext_out, ext_report = prepare_dataframe_for_ml(
        external, protected_columns=['target'], reuse_encoding_spec=report['encoding_spec'],
    )
    return train_out, ext_out, ext_report


def test_two_level_text_column_not_binary_coded():
    # Two distinct text values must not be binary-coded 0/1 under the same name.
    train_out, ext_out, report = _fit_and_reuse(_external(4, ['3,5', '12,0', '3,5', '<5'], ['150', '150', '200', '200']))
    assert ext_out['crp'].tolist()[:3] == [3.5, 12.0, 3.5]
    assert np.isnan(ext_out['crp'].iloc[3])
    assert ext_out['ldh'].tolist() == [150.0, 150.0, 200.0, 200.0]
    assert report['numeric_coercion_failures'] == {'crp': 1}
    assert list(ext_out.columns) == list(train_out.columns)


def test_many_level_text_column_not_one_hot_expanded():
    crp = ['1,5', '2,5', '3,5', '4,5', '5,5', '6,5', '7,5', '>100']
    _, ext_out, report = _fit_and_reuse(_external(8, crp, [str(v) for v in range(100, 108)]))
    assert not any(c.startswith('crp_') for c in ext_out.columns)
    np.testing.assert_allclose(ext_out['crp'].iloc[:7], [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    assert report['numeric_coercion_failures'] == {'crp': 1}


def test_numeric_external_unchanged_and_no_failures():
    _, ext_out, report = _fit_and_reuse(_external(4, [1.0, 2.0, np.nan, 4.0], [100.0, 110.0, 120.0, 130.0]))
    assert ext_out['crp'].tolist()[:2] == [1.0, 2.0]
    assert report['numeric_coercion_failures'] == {}
