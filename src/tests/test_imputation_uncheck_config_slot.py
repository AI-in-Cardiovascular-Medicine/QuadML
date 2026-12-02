# -*- coding: utf-8 -*-
"""Unchecking Simple Imputation must not KeyError when config slots fire."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

pytest.importorskip('PyQt5')

from PyQt5.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QFormLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from shared.gui.imputation_gui import ImputationGUI  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakeToggle:
    def __init__(self, checked: bool = False):
        self._checked = checked

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool) -> None:
        self._checked = bool(checked)


def _gui_with_open_simple_config(qapp):
    parent = SimpleNamespace(imputation_configs={})
    gui = ImputationGUI(parent)
    method = 'Simple Imputation'
    gui.imp_method_checkboxes[method] = _FakeToggle(True)

    # Keep an owned root so Qt does not delete the form while the test runs.
    root = QWidget()
    layout = QVBoxLayout(root)
    advanced = QWidget(root)
    form = QFormLayout(advanced)
    layout.addWidget(advanced)
    btn = QPushButton('Hide Config', root)
    gui.imp_method_config_widgets[method] = (advanced, form)
    gui.imp_method_config_buttons[method] = btn
    gui._test_root = root  # strong ref for the test lifetime

    gui.toggle_imp_method_visibility(method, True)
    gui.show_imputation_method_config(method, form)
    advanced.setVisible(True)
    return gui, method, advanced, form


def test_uncheck_collapses_config_and_clears_form(qapp):
    gui, method, advanced, form = _gui_with_open_simple_config(qapp)
    assert form.rowCount() > 0
    assert method in gui.imputation_configs

    gui.imp_method_checkboxes[method].setChecked(False)
    gui.toggle_imp_method_visibility(method, False)

    assert method not in gui.imputation_configs
    assert not advanced.isVisible()
    assert form.rowCount() == 0
    assert gui.imp_method_config_buttons[method].text() == 'More Configs...'


def test_update_handlers_safe_after_uncheck_even_if_widgets_linger(qapp):
    gui, method, _advanced, _form = _gui_with_open_simple_config(qapp)
    combo = QComboBox()
    combo.addItems(['mean', 'median', 'constant'])
    combo.setCurrentText('mean')
    spin = QSpinBox()
    spin.setValue(7)

    gui.imp_method_checkboxes[method].setChecked(False)
    gui.toggle_imp_method_visibility(method, False)

    # Indexing a popped key here would crash the Qt slot.
    gui._update_imp_config_combo(method, 'strategy', combo)
    gui._update_imp_config_entry(method, 'fill_value', spin)
    assert method not in gui.imputation_configs
    assert gui.get_imputation_config() == []
