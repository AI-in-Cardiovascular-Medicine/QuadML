# -*- coding: utf-8 -*-
"""A SurvSHAP archive is only accepted for the rows it was computed on."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survshap_explainer import load_survshap_npz, save_survshap_npz, survshap_archive_rows_match  # noqa: E402


def _archive(tmp_path, X_explained):
    mats = {'t = 30.0': pd.DataFrame(np.zeros(X_explained.shape), index=X_explained.index, columns=X_explained.columns)}
    path = save_survshap_npz(
        str(tmp_path / 'combo_SurvSHAP_test.npz'), shap_matrices=mats, feature_matrix=X_explained,
        meta={'combo_stem': 'combo', 'explain_split': 'test'},
    )
    return load_survshap_npz(path)['feature_matrix']


def test_archive_matches_its_own_rows_and_rejects_other_data(tmp_path):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=['age', 'bili', 'stage'])
    archived = _archive(tmp_path, X.iloc[[3, 7, 11]])
    assert survshap_archive_rows_match(archived, X)[0]

    changed = X.copy()
    changed.loc[7, 'bili'] += 1.0
    ok, reason = survshap_archive_rows_match(archived, changed)
    assert not ok and 'differ' in reason

    other = pd.DataFrame(rng.normal(size=(5, 3)), columns=['age', 'bili', 'stage'])
    ok, reason = survshap_archive_rows_match(archived, other)
    assert not ok and 'row' in reason

    ok, reason = survshap_archive_rows_match(archived, X.drop(columns=['stage']))
    assert not ok and 'feature' in reason


def test_unknown_current_data_does_not_block():
    assert survshap_archive_rows_match(pd.DataFrame({'a': [1.0]}), None) == (True, '')
