# -*- coding: utf-8 -*-
"""Classification GUI sequential Feature Selection then Dimensionality Reduction."""
from __future__ import annotations

import ast
import os
import sys
from types import SimpleNamespace

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLASSIFICATION_DIR = os.path.join(_CODE_DIR, 'classification')
for _path in (_CODE_DIR, _CLASSIFICATION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classification.classification_config import (  # noqa: E402
    CLASSIFICATION_DIM_REDUCTION_METHODS,
    CLASSIFICATION_FEATURE_SELECTION_METHODS,
)
from shared.gui.feature_selection_gui import (  # noqa: E402
    FeatureSelectionGUI,
    REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS,
)


class _Toggle:
    def __init__(self, checked=False, enabled=True):
        self._checked = bool(checked)
        self._enabled = bool(enabled)

    def isChecked(self):
        return self._checked

    def setChecked(self, checked):
        self._checked = bool(checked)

    def isEnabled(self):
        return self._enabled

    def setEnabled(self, enabled):
        self._enabled = bool(enabled)

    def blockSignals(self, *_args, **_kwargs):
        return None


def _gui(mode='classification', checked=None, dr_none=True):
    parent = SimpleNamespace(
        current_mode=mode,
        feature_method_checkboxes={},
        feature_selection_configs={},
    )
    gui = FeatureSelectionGUI(parent)
    names = set(CLASSIFICATION_FEATURE_SELECTION_METHODS) | set(
        CLASSIFICATION_DIM_REDUCTION_METHODS
    ) | {
        'Laplacian Score',
        'Correlation Thresholding',
        'Feature Agglomeration',
    }
    parent.feature_method_checkboxes = {
        name: _Toggle(name in (checked or ()))
        for name in names
    }
    gui.clustering_dr_none_checkbox = _Toggle(dr_none)
    return gui


def _string_list_from_assign(source, attr_name):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and target.attr == attr_name
                and isinstance(node.value, ast.List)
            ):
                return [elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)]
    raise AssertionError(f'{attr_name} list not found')


def test_classification_sidebar_inserts_dr_after_feature_selection():
    source = open(os.path.join(_CODE_DIR, 'main_window.py'), encoding='utf-8').read()
    classification_steps = _string_list_from_assign(source, 'classification_steps')
    survival_steps = _string_list_from_assign(source, 'survival_steps')
    clustering_steps = _string_list_from_assign(source, 'clustering_steps')
    regression_steps = _string_list_from_assign(source, 'regression_steps')

    assert classification_steps[4:8] == [
        'Feature Selection',
        'Dimensionality Reduction',
        'Classifiers',
        'Data Splitting',
    ]
    assert survival_steps[4:8] == [
        'Feature Selection',
        'Dimensionality Reduction',
        'Descriptive Analysis',
        'Survival Models',
    ]
    assert clustering_steps[4:7] == [
        'Feature Selection',
        'Dimensionality Reduction',
        'Clustering Models',
    ]
    assert regression_steps[4:7] == [
        'Feature Selection',
        'Dimensionality Reduction',
        'Regressors',
    ]


def test_classification_and_survival_stacked_index_map_dr():
    source = open(os.path.join(_CODE_DIR, 'main_window.py'), encoding='utf-8').read()
    fn = source.split('def _resolve_stacked_index(self, step: int) -> int:')[1].split(
        'def get_selected_clustering_models'
    )[0]
    classification_block = fn.split("if self.current_mode == 'classification':")[1].split(
        "if self.current_mode == 'survival':"
    )[0]
    assert '6: self.STACK_DIMENSIONALITY_REDUCTION' in classification_block
    assert '7: self.STACK_CLASSIFIERS' in classification_block
    assert '8: self.STACK_DATA_SPLITTING' in classification_block
    assert '9: self.STACK_HYPERPARAMETER' in classification_block
    assert '10: self.STACK_RESULTS' in classification_block
    assert '11: self.STACK_VISUALIZATION' in classification_block
    assert '12: self.STACK_INTERPRETABILITY' in classification_block

    survival_block = fn.split("if self.current_mode == 'survival':")[1]
    assert '6: self.STACK_DIMENSIONALITY_REDUCTION' in survival_block
    assert '7: self.STACK_SURVIVAL_DESCRIPTIVE' in survival_block
    assert '8: self.STACK_SURVIVAL_MODELS' in survival_block
    assert '13: self.STACK_INTERPRETABILITY' in survival_block
    assert 'STACK_CLASSIFIERS' not in survival_block


def test_search_kwargs_pass_classification_dr_and_filter_fs():
    source = open(os.path.join(_CODE_DIR, 'main_window.py'), encoding='utf-8').read()
    fn = source.split('def _prepare_ml_search_kwargs(self):')[1].split(
        'def _run_ml_search_with_live_ui'
    )[0]
    classification_prepare = fn.split("elif self.current_mode == 'classification':")[1].split(
        'fs_ok, fs_msg'
    )[0]
    assert 'CLASSIFICATION_FEATURE_SELECTION_METHODS' in classification_prepare
    assert 'get_dimensionality_reduction_config' in classification_prepare

    classification_return = fn.split('classifiers_to_use = self.classifiers_config')[1]
    assert "'dimensionality_reduction_algorithms': dimensionality_reduction_algorithms" in (
        classification_return
    )
    assert 'Kernel PCA' in classification_return
    assert 'LDA' in classification_return


def test_fs_config_excludes_dr_and_includes_lda_on_dr_page():
    gui = _gui(
        checked={
            'Select K Best',
            'Principal Component Analysis',
            'Kernel Principal Component Analysis',
            'Linear Discriminant Analysis',
            'Laplacian Score',
            'Correlation Thresholding',
        },
        dr_none=False,
    )
    fs_names = [name for name, _ in gui.get_feature_selection_config()]
    dr_names = [name for name, _ in gui.get_dimensionality_reduction_config()]
    assert fs_names == ['Select K Best']
    assert fs_names[0] in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' not in fs_names
    assert 'Linear Discriminant Analysis' not in fs_names
    assert 'Laplacian Score' not in fs_names
    assert dr_names == [
        'Principal Component Analysis',
        'Kernel Principal Component Analysis',
        'Linear Discriminant Analysis',
    ]
    for method in CLASSIFICATION_DIM_REDUCTION_METHODS:
        if method != 'None':
            assert method in {
                'Principal Component Analysis',
                'Independent Component Analysis',
                'Kernel Principal Component Analysis',
                'Linear Discriminant Analysis',
            }


def test_regression_and_clustering_dr_still_omit_lda():
    gui = _gui(
        mode='regression',
        checked={'Select K Best', 'Linear Discriminant Analysis'},
        dr_none=False,
    )
    assert 'Linear Discriminant Analysis' not in [
        name for name, _ in gui.get_dimensionality_reduction_config()
    ]
    gui.parent.current_mode = 'clustering'
    assert 'Linear Discriminant Analysis' not in [
        name for name, _ in gui.get_dimensionality_reduction_config()
    ]
    assert 'Linear Discriminant Analysis' in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS


def test_validate_requires_fs_and_dr_in_classification():
    gui = _gui(checked=set(), dr_none=False)
    ok, msg = gui.validate_before_run()
    assert ok is False
    assert 'Feature Selection' in msg

    gui.parent.feature_method_checkboxes['None'] = _Toggle(True)
    ok, msg = gui.validate_before_run()
    assert ok is False
    assert 'Dimensionality Reduction' in msg
    assert 'LDA' in msg
    assert 'Kernel PCA' in msg

    gui.clustering_dr_none_checkbox.setChecked(True)
    ok, msg = gui.validate_before_run()
    assert ok is True
    assert msg == ''


def test_select_all_names_are_selection_only_in_classification():
    gui = _gui()
    names = gui._feature_select_all_names_for_mode()
    assert 'Principal Component Analysis' not in names
    assert 'Independent Component Analysis' not in names
    assert 'Kernel Principal Component Analysis' not in names
    assert 'Linear Discriminant Analysis' not in names
    assert set(names) <= set(CLASSIFICATION_FEATURE_SELECTION_METHODS)
    assert 'Select K Best' in names
    assert 'None' in names


def test_classification_does_not_lock_dr_when_laplacian_checked():
    gui = _gui(
        checked={'Laplacian Score', 'Principal Component Analysis'},
        dr_none=False,
    )
    dr_names = [name for name, _ in gui.get_dimensionality_reduction_config()]
    assert dr_names == ['Principal Component Analysis']
