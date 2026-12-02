# -*- coding: utf-8 -*-
"""Unseen external labels are dropped; external eval failures are not silent."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.search_classification import SearchMethod  # noqa: E402
from shared.search.search_failures import (  # noqa: E402
    build_caught_exception_failure_payload,
    failure_fields_from_result,
    is_combo_failure_payload,
)


def _search_with_external(y_ext, *, x_rows=None):
    """Minimal SearchMethod shell for `_drop_external_unseen_labels`."""
    n = len(y_ext)
    search = SearchMethod.__new__(SearchMethod)
    search.y_external = pd.Series(y_ext)
    search.X_external = pd.DataFrame(
        x_rows if x_rows is not None else {'f0': np.arange(n, dtype=float)},
    )
    search.sample_id_external = pd.Series([f's{i}' for i in range(n)])
    return search


def test_drop_unseen_keeps_training_codes_only():
    search = _search_with_external([0, 1, 2, 1, 0])
    search._drop_external_unseen_labels({0, 1})
    assert search.y_external.tolist() == [0, 1, 1, 0]
    assert len(search.X_external) == 4
    assert len(search.sample_id_external) == 4


def test_all_unseen_disables_external_metrics_keeps_x():
    search = _search_with_external([2, 3, 2])
    x_before = search.X_external.copy()
    search._drop_external_unseen_labels({0, 1})
    assert search.y_external is None
    pd.testing.assert_frame_equal(search.X_external, x_before)


def test_encode_early_path_drops_unseen_when_labels_already_contiguous():
    search = SearchMethod.__new__(SearchMethod)
    search.target_column = 'class'
    search.prepared_data = pd.DataFrame({
        'class': [0, 1, 0, 1],
        'f0': [1.0, 2.0, 3.0, 4.0],
    })
    search.y_external = pd.Series([0, 1, 9, 1])
    search.X_external = pd.DataFrame({'f0': [10.0, 11.0, 12.0, 13.0]})
    search.sample_id_external = pd.Series(['a', 'b', 'c', 'd'])
    code_map = search._encode_target_to_contiguous_codes()
    assert code_map is None
    assert search.y_external.tolist() == [0, 1, 1]


def test_external_eval_failure_payload_lands_in_failed_fields():
    """Swallowed external errors must become Failed_Combinations rows."""
    exc = RuntimeError('External evaluation failed: ValueError: pos_label')
    payload = build_caught_exception_failure_payload(
        exc, stage='external evaluation',
    )
    assert is_combo_failure_payload(payload)
    fields = failure_fields_from_result(payload)
    assert fields['Exception Type'] == 'RuntimeError'
    assert 'External evaluation failed' in fields['Failure Reason']
    assert fields['Stage'] == 'external evaluation'


def test_reraise_external_evaluation_failure_always_raises():
    with pytest.raises(RuntimeError, match='External evaluation failed'):
        SearchMethod._reraise_external_evaluation_failure(
            ValueError('pos_label not in y_true'),
        )