# -*- coding: utf-8 -*-
"""External dictionary-binary labels (yes/no) replay the training map; an extra value
becomes missing instead of re-factorizing (inverting) the classes, and external codes
outside the training classes are dropped in classification."""
from __future__ import annotations

import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml  # noqa: E402
from classification import search_classification as sc  # noqa: E402


def _frame(labels):
    return pd.DataFrame({'x': np.arange(len(labels), dtype=float), 'y': pd.Series(labels, dtype=object)})


def test_external_typo_becomes_missing_not_a_class():
    _, rep = prepare_dataframe_for_ml(_frame(['yes', 'no', 'yes', 'no']), ['y'], drop_identifiers=False)
    out, ext_rep = prepare_dataframe_for_ml(
        _frame(['yes', 'no', 'yse', 'no']), ['y'], drop_identifiers=False,
        reuse_encoding_spec=rep['encoding_spec'],
    )
    y = out['y']
    assert y.iloc[0] == 1 and y.iloc[1] == 0 and np.isnan(y.iloc[2])
    assert ext_rep['unseen_categories'] == {'y': 1}


def test_external_label_outside_training_classes_dropped():
    cls = sc.SearchMethod
    fake = SimpleNamespace(
        prepared_data=pd.DataFrame({'y': [0, 1, 0, 1]}), target_column='y',
        X_external=pd.DataFrame({'x': [1.0, 2.0, 3.0]}, index=[5, 6, 7]),
        y_external=pd.Series([0, 2, 1], index=[5, 6, 7]),
        sample_id_external=pd.Series(['a', 'b', 'c'], index=[5, 6, 7]),
    )
    fake._drop_external_unseen_labels = MethodType(cls._drop_external_unseen_labels, fake)
    assert cls._encode_target_to_contiguous_codes(fake) is None
    assert fake.y_external.tolist() == [0, 1]
    assert fake.sample_id_external.tolist() == ['a', 'c']
