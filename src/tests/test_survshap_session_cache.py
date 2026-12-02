# -*- coding: utf-8 -*-
"""Tests: SurvSHAP results-folder cache paths and fingerprint load/save."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_resolve_survshap_cache_paths_layout(tmp_path):
    from survshap_explainer import resolve_survshap_cache_paths, survshap_cache_directory

    root = str(tmp_path / 'results_run')
    os.makedirs(root)
    pkl, meta = resolve_survshap_cache_paths(root, 'Cox_Proportional_Hazards', 'test')
    assert pkl.endswith(os.path.join('Interpretability', 'SurvSHAP', 'survshap_Cox_Proportional_Hazards_test.pkl'))
    assert meta.endswith('.meta.json')
    assert survshap_cache_directory(root).endswith(os.path.join('Interpretability', 'SurvSHAP'))


def test_persist_and_try_load_survshap_session_cache(tmp_path):
    from survshap_explainer import (
        apply_survshap_cache_to_interpret,
        persist_survshap_session_cache,
        survshap_cache_fingerprint,
        try_load_survshap_session_cache,
    )

    root = str(tmp_path / 'out')
    os.makedirs(root)
    mats = {
        'aggregated': pd.DataFrame([[0.2, -0.1]], index=[7], columns=['a', 'b']),
        't = 365.0': pd.DataFrame([[0.1, -0.05]], index=[7], columns=['a', 'b']),
        't = 1095.0': pd.DataFrame([[0.15, -0.08]], index=[7], columns=['a', 'b']),
    }
    feat = pd.DataFrame([[1.0, 2.0]], index=[7], columns=['a', 'b'])
    fp = survshap_cache_fingerprint(
        pkl_path=None,
        feature_names=['a', 'b'],
        eval_times=[365.0, 1095.0],
        explain_split='test',
        use_all=False,
        n_patients=100,
        n_train_samples=100,
        random_state=42,
        model_name='Cox',
    )
    path = persist_survshap_session_cache(
        root,
        'DemoModel',
        'test',
        shap_matrices=mats,
        feature_matrix=feat,
        baseline_function=np.array([0.9, 0.8]),
        fingerprint=fp,
        extra_meta={'n_train_samples': 100},
    )
    assert os.path.isfile(path)
    assert os.path.isfile(os.path.splitext(path)[0] + '.meta.json')

    hit = try_load_survshap_session_cache(root, 'DemoModel', 'test', fingerprint=fp)
    assert hit is not None
    assert float(hit['shap_matrices']['aggregated'].iloc[0, 0]) == pytest.approx(0.2)

    miss = try_load_survshap_session_cache(
        root, 'DemoModel', 'test', fingerprint=fp + 'x',
    )
    assert miss is None

    interpret = SimpleNamespace(eval_times=np.array([365.0, 1095.0]))
    apply_survshap_cache_to_interpret(interpret, hit, explain_split='test')
    assert interpret.survshap_matrices is not None
    assert interpret.survshap_explain_split == 'test'
    assert interpret.survshap_by_horizon is not None
    assert 365.0 in interpret.survshap_by_horizon
    # Risk flip: stored 0.1 on S(t) at t = 365 becomes -0.1 on risk Explanation
    assert float(np.asarray(interpret.survshap_by_horizon[365.0].values)[0, 0]) == pytest.approx(-0.1)


def test_fingerprint_change_invalidates_cache(tmp_path):
    from survshap_explainer import (
        persist_survshap_session_cache,
        survshap_cache_fingerprint,
        try_load_survshap_session_cache,
    )

    root = str(tmp_path / 'out2')
    os.makedirs(root)
    mats = {'aggregated': pd.DataFrame([[1.0]], index=[0], columns=['a'])}
    feat = pd.DataFrame([[0.0]], index=[0], columns=['a'])
    base_kw = dict(
        pkl_path=None,
        feature_names=['a'],
        eval_times=[365.0],
        explain_split='test',
        use_all=False,
        n_patients=100,
        n_train_samples=100,
        random_state=42,
        model_name='RSF',
    )
    fp = survshap_cache_fingerprint(**base_kw)
    persist_survshap_session_cache(
        root, 'RSF', 'test',
        shap_matrices=mats, feature_matrix=feat, fingerprint=fp,
    )
    assert try_load_survshap_session_cache(root, 'RSF', 'test', fingerprint=fp) is not None
    base_kw['n_patients'] = 50
    fp2 = survshap_cache_fingerprint(**base_kw)
    assert try_load_survshap_session_cache(root, 'RSF', 'test', fingerprint=fp2) is None
