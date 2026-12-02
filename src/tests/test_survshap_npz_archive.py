# -*- coding: utf-8 -*-
"""User-facing SurvSHAP NPZ archive (JSON inside .npz, no pickle sidecar)."""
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


def _sample_payload():
    mats = {
        'aggregated': pd.DataFrame([[0.2, -0.1], [0.3, 0.0]], index=[7, 8], columns=['a', 'b']),
        't = 365.0': pd.DataFrame([[0.1, -0.05], [0.2, 0.01]], index=[7, 8], columns=['a', 'b']),
    }
    feat = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=[7, 8], columns=['a', 'b'])
    unscaled = pd.DataFrame([[10.0, 20.0], [30.0, 40.0]], index=[7, 8], columns=['a', 'b'])
    baseline = np.array([0.9, 0.8], dtype=float)
    return mats, feat, unscaled, baseline


def test_npz_round_trip_no_sidecar(tmp_path):
    from survshap_explainer import load_survshap_npz, save_survshap_npz

    mats, feat, unscaled, baseline = _sample_payload()
    path = save_survshap_npz(
        str(tmp_path / 'CoxPH_Std_RFECV_SurvSHAP_test.npz'),
        shap_matrices=mats,
        feature_matrix=feat,
        baseline_function=baseline,
        unscaled_feature_matrix=unscaled,
        meta={
            'combo_stem': 'CoxPH_Std_RFECV',
            'explain_split': 'test',
            'use_all': False,
            'n_patients': 2,
        },
    )
    assert path.endswith('.npz')
    assert os.path.isfile(path)
    assert not os.path.isfile(os.path.splitext(path)[0] + '.meta.json')
    assert not os.path.isfile(path + '.json')

    loaded = load_survshap_npz(path)
    assert loaded['schema_version'] == 'quadml-survshap-npz-v1'
    assert loaded['meta']['combo_stem'] == 'CoxPH_Std_RFECV'
    assert loaded['meta']['expected_filename'] == 'CoxPH_Std_RFECV_SurvSHAP_test.npz'
    assert loaded['meta']['matrix_keys'] == ['aggregated', 't = 365.0']
    pd.testing.assert_frame_equal(loaded['feature_matrix'], feat, check_dtype=False)
    pd.testing.assert_frame_equal(loaded['unscaled_feature_matrix'], unscaled, check_dtype=False)
    pd.testing.assert_frame_equal(loaded['shap_matrices']['aggregated'], mats['aggregated'], check_dtype=False)
    pd.testing.assert_frame_equal(loaded['shap_matrices']['t = 365.0'], mats['t = 365.0'], check_dtype=False)
    np.testing.assert_allclose(loaded['baseline_function'], baseline)


def test_npz_appends_extension(tmp_path):
    from survshap_explainer import save_survshap_npz

    mats, feat, _, _ = _sample_payload()
    path = save_survshap_npz(
        str(tmp_path / 'archive'),
        shap_matrices=mats,
        feature_matrix=feat,
    )
    assert path.endswith('.npz')
    assert os.path.isfile(path)


def test_npz_load_forbid_pickle(tmp_path):
    from survshap_explainer import save_survshap_npz

    mats, feat, _, _ = _sample_payload()
    path = save_survshap_npz(
        str(tmp_path / 'safe.npz'),
        shap_matrices=mats,
        feature_matrix=feat,
    )
    with np.load(path, allow_pickle=False) as loaded:
        assert 'meta_json' in loaded.files
        meta = json.loads(loaded['meta_json'].tobytes().decode('utf-8'))
        assert meta['schema_version'] == 'quadml-survshap-npz-v1'


def test_npz_missing_meta_raises(tmp_path):
    from survshap_explainer import load_survshap_npz

    path = str(tmp_path / 'not_survshap.npz')
    np.savez_compressed(path, feature_values=np.zeros((1, 1)))
    with pytest.raises(ValueError, match='meta_json'):
        load_survshap_npz(path)


def test_filename_helpers():
    from survshap_explainer import (
        combo_stem_from_pkl_path,
        survshap_archive_identity,
        survshap_archive_name_matches,
        survshap_user_archive_filename,
    )

    assert survshap_user_archive_filename('CoxPH_Std_RFECV', 'Test') == (
        'CoxPH_Std_RFECV_SurvSHAP_test.npz'
    )
    assert survshap_user_archive_filename('CoxPH_Std_RFECV', 'train') == (
        'CoxPH_Std_RFECV_SurvSHAP_train.npz'
    )
    assert combo_stem_from_pkl_path(os.path.join('models', 'MyModel.pkl')) == 'MyModel'
    path = '/tmp/CoxPH_Std_RFECV_SurvSHAP_test.npz'
    assert survshap_archive_name_matches(path, 'CoxPH_Std_RFECV', 'test')
    assert not survshap_archive_name_matches(path, 'CoxPH_Std_RFECV', 'train')
    assert not survshap_archive_name_matches(path, 'RSF_Std_RFECV', 'test')

    ident = survshap_archive_identity(
        path,
        {'combo_stem': 'CoxPH_Std_RFECV', 'explain_split': 'test'},
        'CoxPH_Std_RFECV',
        'test',
    )
    assert ident['matches'] is True
    mismatch = survshap_archive_identity(
        '/tmp/RSF_Std_RFECV_SurvSHAP_test.npz',
        {'combo_stem': 'RSF_Std_RFECV', 'explain_split': 'test'},
        'CoxPH_Std_RFECV',
        'test',
    )
    assert mismatch['matches'] is False
    assert mismatch['filename_matches'] is False


def test_gui_survshap_archive_ui_active_only_for_survival_survshap():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._current_gui_mode = lambda: 'survival'
    gui._current_interpret_method = lambda: 'SurvSHAP'
    assert gui._survshap_archive_ui_active() is True
    gui._current_interpret_method = lambda: 'SurvivalLIME'
    assert gui._survshap_archive_ui_active() is False
    gui._current_gui_mode = lambda: 'classification'
    gui._current_interpret_method = lambda: 'SurvSHAP'
    assert gui._survshap_archive_ui_active() is False
    gui._current_interpret_method = lambda: 'Kernel SHAP'
    assert gui._survshap_archive_ui_active() is False


def test_survshap_explained_count_accepts_dataframe():
    from shared.gui.interpretability_gui import InterpretabilityAnalysisThread

    interpret = SimpleNamespace(
        survshap_X_explain=pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=['a', 'b']),
    )
    assert InterpretabilityAnalysisThread._survshap_explained_count(interpret) == 2
    empty = SimpleNamespace(survshap_X_explain=None, survshap_matrices=None)
    assert InterpretabilityAnalysisThread._survshap_explained_count(empty) == 0


def test_apply_npz_archive_to_interpret(tmp_path):
    from survshap_explainer import (
        apply_survshap_cache_to_interpret,
        load_survshap_npz,
        save_survshap_npz,
    )

    mats, feat, _, baseline = _sample_payload()
    path = save_survshap_npz(
        str(tmp_path / 'CoxPH_Std_RFECV_SurvSHAP_test.npz'),
        shap_matrices=mats,
        feature_matrix=feat,
        baseline_function=baseline,
        meta={'combo_stem': 'CoxPH_Std_RFECV', 'explain_split': 'test'},
    )
    data = load_survshap_npz(path)
    interpret = SimpleNamespace()
    apply_survshap_cache_to_interpret(
        interpret,
        data,
        explain_split='test',
        eval_times=[365.0],
    )
    assert interpret.survshap_matrices is not None
    assert interpret.survshap_explain_split == 'test'
    assert 365.0 in interpret.survshap_by_horizon
