# -*- coding: utf-8 -*-
"""SurvSHAP Compute options (Survival only): thread kwargs + defaults."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_survshap_default_constants_exported():
    from shared.app.survival_loader import (
        SURVSHAP_DEFAULT_N_JOBS,
        SURVSHAP_DEFAULT_N_PATIENTS,
        SURVSHAP_DEFAULT_N_TRAIN_SAMPLES,
    )

    assert SURVSHAP_DEFAULT_N_PATIENTS == 100
    assert SURVSHAP_DEFAULT_N_TRAIN_SAMPLES == 100
    assert SURVSHAP_DEFAULT_N_JOBS == 10


def test_analysis_thread_stores_survshap_compute_options():
    """InterpretabilityAnalysisThread accepts SurvSHAP option kwargs."""
    from shared.gui.interpretability_gui import InterpretabilityAnalysisThread

    thread = InterpretabilityAnalysisThread(
        None,
        'SurvSHAP',
        'model.pkl',
        'train.csv',
        'test.csv',
        parent=None,
        prepare_only=True,
        survshap_use_all=True,
        survshap_n_patients=250,
        survshap_n_train_samples=50,
        survshap_n_jobs=4,
    )
    assert thread.survshap_use_all is True
    assert thread.survshap_n_patients == 250
    assert thread.survshap_n_train_samples == 50
    assert thread.survshap_n_jobs == 4


def test_analysis_thread_survshap_option_defaults():
    from shared.gui.interpretability_gui import InterpretabilityAnalysisThread

    thread = InterpretabilityAnalysisThread(
        None,
        'SurvSHAP',
        'model.pkl',
        'train.csv',
        'test.csv',
        parent=None,
        prepare_only=True,
    )
    assert thread.survshap_use_all is False
    assert thread.survshap_n_patients == 100
    assert thread.survshap_n_train_samples == 100
    assert thread.survshap_n_jobs == 10


def test_fingerprint_includes_use_all_and_background():
    from survshap_explainer import survshap_cache_fingerprint

    base = dict(
        pkl_path='dummy.pkl',
        feature_names=['a', 'b'],
        eval_times=[30.0, 90.0],
        explain_split='test',
        use_all=False,
        n_patients=100,
        n_train_samples=100,
        random_state=42,
        model_name='CoxPH',
    )
    a = survshap_cache_fingerprint(**base)
    base['use_all'] = True
    assert survshap_cache_fingerprint(**base) != a
    base['use_all'] = False
    base['n_train_samples'] = 50
    assert survshap_cache_fingerprint(**base) != a


def test_heavy_model_helper_for_rsf_warning():
    from survival_interpretability import is_heavy_survshap_kernel_model

    assert is_heavy_survshap_kernel_model('Random Survival Forest (RSF)')
    assert is_heavy_survshap_kernel_model('Extra Survival Trees')
    assert not is_heavy_survshap_kernel_model('Cox Proportional Hazards')
