# -*- coding: utf-8 -*-
"""The Resource Usage combination estimate matches what the search actually
schedules, not a naive product.

Clustering must not count invalid FS x DR pairs (e.g. Laplacian Score forces
DR=None, per clustering_config.is_valid_fs_dr_pair). Survival must count each
descriptive model (Kaplan-Meier, Nelson-Aalen) once in total, as
search_survival.search_algorithm does (its descriptive_scheduled guard), not
once per imputation x scaling x feature-selection combination.
"""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from main_window import MLPipelineGUI  # noqa: E402


class _StubFeatureSelectionGUI:
    def __init__(self, dr):
        self._dr = dr

    def get_dimensionality_reduction_config(self):
        return self._dr


def _stub_gui(mode, *, imputation, scaling, feature, models, dr=None):
    gui = MLPipelineGUI.__new__(MLPipelineGUI)
    gui.current_mode = mode
    gui.get_imputation_config = lambda: imputation
    gui.get_scaling_config = lambda: scaling
    gui.get_feature_selection_config = lambda: feature
    gui.feature_selection_gui = _StubFeatureSelectionGUI(dr or [])
    if mode == 'clustering':
        gui.get_selected_clustering_models = lambda: models
        # On a real (properly __init__'d) GUI this is either unset (getattr's
        # default applies normally) or set by ClusteringGUI; on this bare
        # __new__ stub, PyQt's sip layer raises RuntimeError instead of
        # AttributeError for a never-set name, which getattr(..., default)
        # cannot catch, so it must be set explicitly (to the same allowlist
        # getattr's default would have supplied, not None, which would make
        # the attribute merely exist-but-falsy and crash set(None) downstream).
        gui.CLUSTERING_FEATURE_SELECTION_ONLY_METHODS = (
            MLPipelineGUI.CLUSTERING_FEATURE_SELECTION_METHODS
        )
    elif mode == 'regression':
        gui.get_selected_regressors = lambda: models
    elif mode == 'classification':
        gui.get_selected_classifiers = lambda: models
    elif mode == 'survival':
        gui.get_selected_survival_models = lambda: models
    return gui


def test_clustering_excludes_invalid_laplacian_dr_pairs():
    # Laplacian Score forces DR=None (is_valid_fs_dr_pair), so pairing it with
    # a real DR method is invalid and must not be counted.
    gui = _stub_gui(
        'clustering',
        imputation=[('simple', 'mean', {})],
        scaling=[('Standard Scaler', {})],
        feature=[('Laplacian Score', {}), ('Variance Threshold', {})],
        dr=[('None', {}), ('Principal Component Analysis', {})],
        models={'K-Means': {}},
    )
    # Naive product would be 1 * 1 * 2 * 2 * 1 = 4. Valid pairs are:
    # (Laplacian Score, None), (Variance Threshold, None),
    # (Variance Threshold, PCA), giving 3.
    assert gui.estimate_search_combination_count() == 3


def test_clustering_matches_plain_product_when_all_pairs_valid():
    gui = _stub_gui(
        'clustering',
        imputation=[('simple', 'mean', {})],
        scaling=[('Standard Scaler', {})],
        feature=[('Variance Threshold', {}), ('Correlation Thresholding', {})],
        dr=[('None', {}), ('Principal Component Analysis', {})],
        models={'K-Means': {}, 'DBSCAN': {}},
    )
    assert gui.estimate_search_combination_count() == 1 * 1 * 4 * 2


def test_survival_descriptive_models_count_once_not_multiplied():
    gui = _stub_gui(
        'survival',
        imputation=[('simple', 'mean', {}), ('simple', 'median', {})],
        scaling=[('Standard Scaler', {}), ('Min-Max Scaler', {})],
        feature=[('None', {})],
        dr=[('None', {})],
        models={'Kaplan-Meier': {}, 'Cox Proportional Hazards': {}},
    )
    # Naive product would be 2 * 2 * 1 * 2 = 8. Actual: Cox is multiplied
    # through (2*2*1=4), Kaplan-Meier contributes a flat +1, giving 5.
    assert gui.estimate_search_combination_count() == 5


def test_survival_all_descriptive_models_count_once_each():
    gui = _stub_gui(
        'survival',
        imputation=[('simple', 'mean', {}), ('simple', 'median', {})],
        scaling=[('Standard Scaler', {}), ('Min-Max Scaler', {})],
        feature=[('None', {})],
        dr=[('None', {})],
        models={'Kaplan-Meier': {}, 'Nelson-Aalen': {}},
    )
    assert gui.estimate_search_combination_count() == 2


def test_survival_with_no_descriptive_models_matches_plain_product():
    gui = _stub_gui(
        'survival',
        imputation=[('simple', 'mean', {}), ('simple', 'median', {})],
        scaling=[('Standard Scaler', {})],
        feature=[('None', {}), ('Select K Best', {})],
        dr=[('None', {})],
        models={'Cox Proportional Hazards': {}, 'Random Survival Forest (RSF)': {}},
    )
    assert gui.estimate_search_combination_count() == 2 * 1 * 2 * 2


def test_survival_dr_multiplies_tunable_models_only():
    gui = _stub_gui(
        'survival',
        imputation=[('simple', 'mean', {})],
        scaling=[('Standard Scaler', {})],
        feature=[('None', {}), ('Select K Best', {})],
        dr=[('None', {}), ('Principal Component Analysis', {})],
        models={'Kaplan-Meier': {}, 'Cox Proportional Hazards': {}},
    )
    # Cox: 1 * 1 * 2 FS * 2 DR = 4; Kaplan-Meier runs once, giving 5.
    assert gui.estimate_search_combination_count() == 5
