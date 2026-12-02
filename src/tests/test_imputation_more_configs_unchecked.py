# -*- coding: utf-8 -*-
"""Opening More Configs on an unchecked imputation method must not schedule it."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

pytest.importorskip('PyQt5')

from PyQt5.QtWidgets import QApplication, QFormLayout, QWidget  # noqa: E402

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


def _make_gui(*, simple_checked: bool) -> ImputationGUI:
    parent = SimpleNamespace(imputation_configs={})
    gui = ImputationGUI(parent)
    gui.imp_method_checkboxes['Simple Imputation'] = _FakeToggle(simple_checked)
    gui.imp_method_checkboxes['K-Nearest Neighbors Imputation'] = _FakeToggle(False)
    return gui


def test_get_imputation_config_skips_unchecked_even_if_dict_seeded(qapp):
    gui = _make_gui(simple_checked=False)
    # Seed the config dict by hand: config present, toggle off.
    gui.imputation_configs['Simple Imputation'] = {
        'method': 'Simple Imputation',
        'strategy': 'median',
    }
    assert gui.get_imputation_config() == []


def test_get_imputation_config_includes_checked_simple(qapp):
    gui = _make_gui(simple_checked=True)
    gui.toggle_imp_method_visibility('Simple Imputation', True)
    result = gui.get_imputation_config()
    assert len(result) == 1
    strategy, method, params = result[0]
    assert method == 'Simple Imputation'
    assert strategy == 'median'
    assert params.get('strategy') == 'median'


def test_more_configs_on_unchecked_does_not_write_imputation_configs(qapp):
    gui = _make_gui(simple_checked=False)
    host = QWidget()
    form = QFormLayout(host)
    gui.show_imputation_method_config('Simple Imputation', form)
    assert 'Simple Imputation' not in gui.imputation_configs
    assert gui.get_imputation_config() == []


def test_more_configs_on_checked_still_persists_defaults(qapp):
    gui = _make_gui(simple_checked=True)
    host = QWidget()
    form = QFormLayout(host)
    gui.show_imputation_method_config('Simple Imputation', form)
    assert gui.imputation_configs['Simple Imputation']['strategy'] == 'median'
    assert len(gui.get_imputation_config()) == 1


def test_settings_made_while_unchecked_apply_once_checked(qapp):
    # The open panel shows constant / -1, so the run must use it, not median.
    from PyQt5.QtWidgets import QComboBox, QSpinBox

    gui = _make_gui(simple_checked=False)
    host = QWidget()
    form = QFormLayout(host)
    gui.imp_method_config_widgets['Simple Imputation'] = (host, form)
    host.setVisible(True)  # as toggle_imputation_advanced_config does
    gui.show_imputation_method_config('Simple Imputation', form)
    fields = {
        form.itemAt(r, QFormLayout.LabelRole).widget().text().rstrip(':'):
            form.itemAt(r, QFormLayout.FieldRole).widget()
        for r in range(form.rowCount())
    }
    assert isinstance(fields['strategy'], QComboBox) and isinstance(fields['fill_value'], QSpinBox)
    fields['strategy'].setCurrentText('constant')
    fields['fill_value'].setValue(-1)
    assert 'Simple Imputation' not in gui.imputation_configs  # still ignored

    gui.imp_method_checkboxes['Simple Imputation'].setChecked(True)
    gui.toggle_imp_method_visibility('Simple Imputation', True)
    (strategy, _method, params), = gui.get_imputation_config()
    assert strategy == 'constant'
    assert params.get('fill_value') == -1
