# -*- coding: utf-8 -*-
"""Regression GUI sequential Feature Selection then Dimensionality Reduction."""
from __future__ import annotations

import ast
import os
import sys
from types import SimpleNamespace

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REGRESSION_DIR = os.path.join(_CODE_DIR, 'regression')
for _path in (_CODE_DIR, _REGRESSION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from regression.regression_config import (  # noqa: E402
    REGRESSION_DIM_REDUCTION_METHODS,
    REGRESSION_FEATURE_SELECTION_METHODS,
)
from shared.gui.feature_selection_gui import (  # noqa: E402
    CLUSTERING_ONLY_DIM_REDUCTION_METHODS,
    CLUSTERING_ONLY_FEATURE_SELECTION_METHODS,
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


def _gui(mode='regression', checked=None, dr_none=True):
    parent = SimpleNamespace(
        current_mode=mode,
        feature_method_checkboxes={},
        feature_selection_configs={},
    )
    gui = FeatureSelectionGUI(parent)
    names = set(REGRESSION_FEATURE_SELECTION_METHODS) | set(
        REGRESSION_DIM_REDUCTION_METHODS
    ) | {
        'Linear Discriminant Analysis',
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


def test_regression_sidebar_inserts_dr_after_feature_selection():
    source = open(os.path.join(_CODE_DIR, 'main_window.py'), encoding='utf-8').read()
    regression_steps = _string_list_from_assign(source, 'regression_steps')
    classification_steps = _string_list_from_assign(source, 'classification_steps')
    clustering_steps = _string_list_from_assign(source, 'clustering_steps')
    survival_steps = _string_list_from_assign(source, 'survival_steps')

    assert regression_steps[4:7] == [
        'Feature Selection',
        'Dimensionality Reduction',
        'Regressors',
    ]
    assert classification_steps[4:7] == [
        'Feature Selection',
        'Dimensionality Reduction',
        'Classifiers',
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


def test_regression_stacked_index_maps_dr_without_shifting_classification():
    source = open(os.path.join(_CODE_DIR, 'main_window.py'), encoding='utf-8').read()
    fn = source.split('def _resolve_stacked_index(self, step: int) -> int:')[1].split(
        'def get_selected_clustering_models'
    )[0]
    regression_block = fn.split("if self.current_mode == 'regression':")[1].split(
        "if self.current_mode == 'classification':"
    )[0]
    assert '6: self.STACK_DIMENSIONALITY_REDUCTION' in regression_block
    assert '7: self.STACK_REGRESSORS' in regression_block
    assert '8: self.STACK_DATA_SPLITTING' in regression_block
    assert '9: self.STACK_HYPERPARAMETER' in regression_block
    assert '10: self.STACK_RESULTS' in regression_block
    assert '11: self.STACK_VISUALIZATION' in regression_block
    assert '12: self.STACK_INTERPRETABILITY' in regression_block

    survival_block = fn.split("if self.current_mode == 'survival':")[1]
    assert '6: self.STACK_DIMENSIONALITY_REDUCTION' in survival_block
    assert '7: self.STACK_SURVIVAL_DESCRIPTIVE' in survival_block
    assert '8: self.STACK_SURVIVAL_MODELS' in survival_block
    assert '13: self.STACK_INTERPRETABILITY' in survival_block
    assert 'STACK_CLASSIFIERS' not in survival_block


def test_search_kwargs_pass_regression_dr_and_filter_fs():
    source = open(os.path.join(_CODE_DIR, 'main_window.py'), encoding='utf-8').read()
    fn = source.split('def _prepare_ml_search_kwargs(self):')[1].split(
        'def _run_ml_search_with_live_ui'
    )[0]
    regression_prepare = fn.split("elif self.current_mode == 'regression':")[1].split(
        'fs_ok, fs_msg'
    )[0]
    assert 'REGRESSION_FEATURE_SELECTION_METHODS' in regression_prepare
    assert 'get_dimensionality_reduction_config' in regression_prepare

    regression_return = fn.split("if self.current_mode == 'regression':")[-1].split(
        'classifiers_to_use'
    )[0]
    assert "'dimensionality_reduction_algorithms': dimensionality_reduction_algorithms" in (
        regression_return
    )
    assert 'Kernel PCA' in regression_return

    classification_return = fn.split('classifiers_to_use = self.classifiers_config')[1]
    assert "'dimensionality_reduction_algorithms': dimensionality_reduction_algorithms" in (
        classification_return
    )
    assert 'LDA' in classification_return


def test_fs_config_excludes_dr_and_clustering_only_methods():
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
    assert fs_names[0] in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' not in fs_names
    assert 'Laplacian Score' not in fs_names
    assert dr_names == [
        'Principal Component Analysis',
        'Kernel Principal Component Analysis',
    ]
    assert 'Linear Discriminant Analysis' not in dr_names


def test_regression_does_not_lock_dr_when_laplacian_checked():
    gui = _gui(
        checked={'Laplacian Score', 'Principal Component Analysis'},
        dr_none=False,
    )
    dr_names = [name for name, _ in gui.get_dimensionality_reduction_config()]
    assert dr_names == ['Principal Component Analysis']

    # Clustering also keeps the DR list; Laplacian + DR pairs are filtered per pair
    # in the clustering search (is_valid_fs_dr_pair).
    gui.parent.current_mode = 'clustering'
    clustering_dr = [name for name, _ in gui.get_dimensionality_reduction_config()]
    assert clustering_dr == ['Principal Component Analysis']


def test_validate_requires_fs_and_dr_in_regression():
    gui = _gui(checked=set(), dr_none=False)
    ok, msg = gui.validate_before_run()
    assert ok is False
    assert 'Feature Selection' in msg

    gui.parent.feature_method_checkboxes['None'] = _Toggle(True)
    ok, msg = gui.validate_before_run()
    assert ok is False
    assert 'Dimensionality Reduction' in msg
    assert 'Kernel PCA' in msg

    gui.clustering_dr_none_checkbox.setChecked(True)
    ok, msg = gui.validate_before_run()
    assert ok is True
    assert msg == ''


def test_select_all_names_are_selection_only_in_regression():
    gui = _gui()
    names = gui._feature_select_all_names_for_mode()
    assert 'Principal Component Analysis' not in names
    assert 'Independent Component Analysis' not in names
    assert 'Kernel Principal Component Analysis' not in names
    assert 'Linear Discriminant Analysis' not in names
    assert set(names) <= set(REGRESSION_FEATURE_SELECTION_METHODS)
    assert 'Select K Best' in names
    assert 'None' in names

    gui.parent.current_mode = 'classification'
    class_names = gui._feature_select_all_names_for_mode()
    assert 'Principal Component Analysis' not in class_names
    assert 'Linear Discriminant Analysis' not in class_names
    assert 'Kernel Principal Component Analysis' not in class_names
    assert 'Select K Best' in class_names


def test_gui_visibility_allowlists():
    assert 'Linear Discriminant Analysis' in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS
    assert CLUSTERING_ONLY_DIM_REDUCTION_METHODS == frozenset({
        'Kernel Principal Component Analysis',
    })
    for method in CLUSTERING_ONLY_FEATURE_SELECTION_METHODS:
        assert method not in REGRESSION_FEATURE_SELECTION_METHODS
    assert 'Kernel Principal Component Analysis' in REGRESSION_DIM_REDUCTION_METHODS


def test_decision_guide_describes_sequential_fs_dr_and_kernel_pca():
    text = FeatureSelectionGUI.get_regression_decision_guide()
    assert 'two sequential pipeline steps' in text
    assert 'Kernel Principal Component Analysis' in text
    assert 'Feature Selection × Dimensionality Reduction' in text
    assert 'OPTIONAL PRE-FILTER' in text
    clf = FeatureSelectionGUI.get_classification_decision_guide()
    assert 'two sequential pipeline steps' in clf
    assert 'Kernel Principal Component Analysis' in clf


def test_hyperparameter_random_search_copy_is_mode_aware():
    source = open(
        os.path.join(_CODE_DIR, 'shared', 'gui', 'hyperparameter_tuning_gui.py'),
        encoding='utf-8',
    ).read()
    fn = source.split('def show_random_search_n_iter_info(self):')[1].split(
        'def show_'
    )[0]
    assert "mode in ('clustering', 'regression', 'classification')" in fn
    assert 'dimensionality reduction × model' in fn
    start = source.split("_make_info_btn('Start Procedure'")[1].split(
        'self.stop_procedure_btn'
    )[0]
    assert 'optional dimensionality reduction' not in start
