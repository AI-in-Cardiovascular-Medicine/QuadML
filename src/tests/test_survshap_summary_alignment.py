# -*- coding: utf-8 -*-
"""SurvSHAP summary plot must use the same feature rows as the SHAP matrix."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_survshap_features_for_summary_prefers_stored_sample():
    from survival_interpretability import _survshap_features_for_summary

    X_test = pd.DataFrame(np.arange(20).reshape(10, 2), columns=['a', 'b'])
    X_explain = X_test.iloc[[1, 3, 5]].copy()
    interpret = SimpleNamespace(X_test=X_test, survshap_X_explain=X_explain)
    shv = SimpleNamespace(values=np.zeros((3, 2)), data=None)

    out = _survshap_features_for_summary(shv, interpret)
    assert len(out) == 3
    assert list(out.index) == list(X_explain.index)


def test_survshap_features_for_summary_uses_explanation_data():
    from survival_interpretability import _survshap_features_for_summary

    X_test = pd.DataFrame(np.arange(20).reshape(10, 2), columns=['a', 'b'])
    data = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    interpret = SimpleNamespace(X_test=X_test)
    shv = SimpleNamespace(values=np.zeros((2, 2)), data=data)

    out = _survshap_features_for_summary(shv, interpret)
    assert out.shape == (2, 2)
    assert list(out.columns) == ['a', 'b']
    np.testing.assert_array_equal(out.values, data)


def test_survshap_features_for_summary_does_not_use_full_xtest_when_shorter():
    from survival_interpretability import _survshap_features_for_summary

    X_test = pd.DataFrame(np.arange(100).reshape(50, 2), columns=['a', 'b'])
    interpret = SimpleNamespace(X_test=X_test)
    shv = SimpleNamespace(values=np.zeros((12, 2)))

    out = _survshap_features_for_summary(shv, interpret)
    assert len(out) == 12
    assert len(out) != len(X_test)


def test_survshap_feature_names_without_test_uses_external():
    from survival_interpretability import _survshap_feature_names, _survshap_features_for_summary

    X_ext = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=['age', 'score'])
    interpret = SimpleNamespace(
        X_test=None,
        X_external=X_ext,
        survshap_X_explain=X_ext,
    )
    names = _survshap_feature_names(interpret)
    assert names == ['age', 'score']

def test_survival_explain_frame_external_dataframe_is_not_ambiguous():
    from survival_interpretability import _first_loaded_frame, _survival_explain_frame

    X_ext = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=['age', 'score'])
    X_train = pd.DataFrame([[0.0, 1.0]], columns=['age', 'score'])
    interpret = SimpleNamespace(
        X_test=None,
        X_external=X_ext,
        X_train=X_train,
        explain_split='external',
    )
    out = _survival_explain_frame(interpret)
    assert out is X_ext
    assert _first_loaded_frame(None, X_ext, X_train) is X_ext


def test_survival_explain_frame_falls_back_to_external_when_test_missing():
    from survival_interpretability import _survival_explain_frame

    X_ext = pd.DataFrame([[5.0, 6.0]], columns=['age', 'score'])
    interpret = SimpleNamespace(
        X_test=None,
        X_external=X_ext,
        X_train=pd.DataFrame([[0.0, 0.0]], columns=['age', 'score']),
        explain_split='test',
    )
    out = _survival_explain_frame(interpret)
    assert out is X_ext
