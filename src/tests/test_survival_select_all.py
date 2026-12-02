# -*- coding: utf-8 -*-
"""Survival Models Select All / Unselect All toggle."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


class _Toggle:
    def __init__(self, checked=False, enabled=True):
        self._checked = checked
        self._enabled = enabled

    def isChecked(self):
        return self._checked

    def isEnabled(self):
        return self._enabled

    def setChecked(self, value):
        self._checked = bool(value)

    def setEnabled(self, value):
        self._enabled = bool(value)


class _FakeButton:
    def __init__(self):
        self.text = 'Select All'

    def setText(self, value):
        self.text = value


def _make_gui(checked_map, enabled_map=None):
    from survival_gui import SurvivalGUI

    enabled_map = enabled_map or {}

    class _Parent:
        def __init__(self):
            self.survival_checkboxes = {
                name: _Toggle(checked=checked, enabled=enabled_map.get(name, True))
                for name, checked in checked_map.items()
            }
            self.survival_configs = {}
            self.refresh_calls = 0

        def refresh_selected_configuration(self):
            self.refresh_calls += 1

    parent = _Parent()
    gui = SurvivalGUI.__new__(SurvivalGUI)
    gui.parent = parent
    gui.survival_select_all_button = _FakeButton()
    gui.survival_select_all_model_names = list(checked_map.keys())
    return gui, parent


def test_select_all_checks_every_enabled_model_and_relabels():
    gui, parent = _make_gui({
        'Cox Proportional Hazards': False,
        'Random Survival Forest (RSF)': False,
        'DeepSurv': False,
    })
    names = list(parent.survival_checkboxes.keys())
    gui._on_select_all_clicked(names)
    assert all(t.isChecked() for t in parent.survival_checkboxes.values())
    assert gui.survival_select_all_button.text == 'Unselect All'
    assert parent.refresh_calls == 1


def test_unselect_all_clears_and_relabels():
    gui, parent = _make_gui({
        'Cox Proportional Hazards': True,
        'Random Survival Forest (RSF)': True,
        'DeepSurv': True,
    })
    names = list(parent.survival_checkboxes.keys())
    assert gui.survival_select_all_button.text == 'Select All'
    gui._sync_select_all_button(names)
    assert gui.survival_select_all_button.text == 'Unselect All'
    gui._on_select_all_clicked(names)
    assert all(not t.isChecked() for t in parent.survival_checkboxes.values())
    assert gui.survival_select_all_button.text == 'Select All'


def test_select_all_skips_disabled_models():
    gui, parent = _make_gui(
        {
            'Cox Proportional Hazards': False,
            'DeepSurv': False,
        },
        enabled_map={'DeepSurv': False},
    )
    names = list(parent.survival_checkboxes.keys())
    gui._on_select_all_clicked(names)
    assert parent.survival_checkboxes['Cox Proportional Hazards'].isChecked() is True
    assert parent.survival_checkboxes['DeepSurv'].isChecked() is False
    assert gui.survival_select_all_button.text == 'Unselect All'


def test_manual_partial_selection_shows_select_all():
    gui, parent = _make_gui({
        'Cox Proportional Hazards': True,
        'DeepSurv': False,
    })
    gui._sync_select_all_button(list(parent.survival_checkboxes.keys()))
    assert gui.survival_select_all_button.text == 'Select All'
