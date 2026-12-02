# -*- coding: utf-8 -*-
"""SurvSHAP per-patient plots show the selected patient's own attributions when
only a sample of the split was explained (patients matched by index label)."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import shap

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survshap_explainer import select_survshap_explain_rows  # noqa: E402
from survival_interpretability import (  # noqa: E402
    _survshap_explanation_for_waterfall,
    _survshap_not_explained_message,
    survshap_sample_position,
)


def _split(n=150):
    rng = np.random.RandomState(0)
    return pd.DataFrame(
        {'age': rng.normal(60, 10, n), 'bmi': rng.normal(27, 4, n)},
        index=pd.RangeIndex(n),
    )


def _interpret(full, explained, split='test'):
    return SimpleNamespace(
        _X_for_explain_split=lambda s=None: full,
        normalize_explain_split=lambda s: str(s).strip().lower(),
        survshap_X_explain=explained,
        survshap_X_display=explained,
        survshap_explain_split=split,
    )


def test_sample_matches_shap_sample_and_keeps_labels():
    full = _split()
    full.index = full.index + 1000
    sample = select_survshap_explain_rows(full, n_patients=100, random_state=42)
    expected = shap.sample(full, 100, random_state=42)
    assert sample.index.equals(expected.index)
    pd.testing.assert_frame_equal(sample, full.loc[sample.index])


def test_every_explained_patient_maps_to_own_row():
    full = _split()
    explained = select_survshap_explain_rows(full, n_patients=100, random_state=42)
    interpret = _interpret(full, explained)
    for idx in range(len(full)):
        pos = survshap_sample_position(interpret, idx, 'test')
        if full.index[idx] in explained.index:
            assert explained.index[pos] == full.index[idx]
        else:
            assert pos is None


def test_high_indices_do_not_collapse_onto_one_row():
    full = _split()
    explained = select_survshap_explain_rows(full, n_patients=100, random_state=42)
    interpret = _interpret(full, explained)
    positions = [survshap_sample_position(interpret, i, 'test') for i in range(100, 150)]
    found = [p for p in positions if p is not None]
    assert len(found) == len(set(found))


def test_other_split_or_no_sample():
    full = _split()
    explained = select_survshap_explain_rows(full, n_patients=100, random_state=42)
    assert survshap_sample_position(_interpret(full, explained, 'test'), 0, 'external') is None
    assert survshap_sample_position(SimpleNamespace(survshap_X_explain=None), 7, 'test') == 7


@pytest.mark.parametrize('idx', [0, 5, 99, 120, 149])
def test_waterfall_row_is_selected_patient(idx):
    full = _split()
    explained = select_survshap_explain_rows(full, n_patients=100, random_state=42)
    interpret = _interpret(full, explained)
    # Attribution = feature value, so a wrong row is detectable.
    shv = shap.Explanation(
        values=explained.to_numpy(dtype=float),
        base_values=np.zeros(len(explained)),
        data=explained.to_numpy(dtype=float),
        feature_names=list(explained.columns),
    )
    pos = survshap_sample_position(interpret, idx, 'test')
    if pos is None:
        assert full.index[idx] not in explained.index
        assert 'not among the 100 patients' in _survshap_not_explained_message(interpret, 'P')
        return
    row = _survshap_explanation_for_waterfall(shv, interpret, pos)
    np.testing.assert_allclose(row.data, full.iloc[idx].to_numpy(dtype=float))
    np.testing.assert_allclose(row.values, full.iloc[idx].to_numpy(dtype=float))
