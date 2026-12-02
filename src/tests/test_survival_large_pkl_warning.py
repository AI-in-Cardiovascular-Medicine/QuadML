# -*- coding: utf-8 -*-
"""Warn when RSF / Extra Survival Trees may write very large .pkl files."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_config import (  # noqa: E402
    LARGE_PKL_SURVIVAL_MODEL_NAMES,
    SKSURV_TREE_MODEL_NAMES,
    large_pkl_survival_warning_banner_text,
    selected_large_pkl_survival_models,
)


def test_large_pkl_models_are_rsf_and_extra_trees():
    assert LARGE_PKL_SURVIVAL_MODEL_NAMES == SKSURV_TREE_MODEL_NAMES
    assert 'Random Survival Forest (RSF)' in LARGE_PKL_SURVIVAL_MODEL_NAMES
    assert 'Extra Survival Trees' in LARGE_PKL_SURVIVAL_MODEL_NAMES
    assert 'Survival Gradient Boosting Machine (SGBM)' not in LARGE_PKL_SURVIVAL_MODEL_NAMES
    assert 'Cox Proportional Hazards' not in LARGE_PKL_SURVIVAL_MODEL_NAMES


def test_selected_large_pkl_models_filters_and_orders():
    assert selected_large_pkl_survival_models([]) == ()
    assert selected_large_pkl_survival_models(
        ['Cox Proportional Hazards', 'DeepSurv'],
    ) == ()
    assert selected_large_pkl_survival_models(
        ['Extra Survival Trees', 'Cox Proportional Hazards', 'Random Survival Forest (RSF)'],
    ) == (
        'Random Survival Forest (RSF)',
        'Extra Survival Trees',
    )


def test_banner_names_selected_models():
    banner = large_pkl_survival_warning_banner_text(
        ('Random Survival Forest (RSF)',),
    )
    assert banner.startswith('Warning:')
    assert 'Random Survival Forest (RSF)' in banner
    assert 'model files' in banner
    assert large_pkl_survival_warning_banner_text(()) == ''

    both = large_pkl_survival_warning_banner_text(
        ('Random Survival Forest (RSF)', 'Extra Survival Trees'),
    )
    assert 'Random Survival Forest (RSF)' in both
    assert 'Extra Survival Trees' in both


class _FakeToggle:
    def __init__(self, checked=False, enabled=True):
        self._checked = checked
        self._enabled = enabled

    def isChecked(self):
        return self._checked

    def isEnabled(self):
        return self._enabled


class _FakeBanner:
    def __init__(self):
        self.visible = False
        self.text = ''

    def setVisible(self, value):
        self.visible = bool(value)

    def setText(self, value):
        self.text = value

    def clear(self):
        self.text = ''


def _make_warning_gui(checked_map):
    from survival_gui import SurvivalGUI

    class _Parent:
        def __init__(self):
            self.survival_checkboxes = {
                name: _FakeToggle(checked=checked)
                for name, checked in checked_map.items()
            }

    gui = SurvivalGUI.__new__(SurvivalGUI)
    gui.parent = _Parent()
    gui.large_pkl_warning_banner = _FakeBanner()
    return gui


def test_sync_banner_hidden_without_rsf_or_extra_trees():
    gui = _make_warning_gui({
        'Cox Proportional Hazards': True,
        'Random Survival Forest (RSF)': False,
    })
    gui._sync_large_pkl_warning()
    assert gui.large_pkl_warning_banner.visible is False
    assert gui.large_pkl_warning_banner.text == ''


def test_sync_banner_shown_when_rsf_selected():
    gui = _make_warning_gui({
        'Cox Proportional Hazards': False,
        'Random Survival Forest (RSF)': True,
    })
    gui._sync_large_pkl_warning()
    assert gui.large_pkl_warning_banner.visible is True
    assert gui.large_pkl_warning_banner.text.startswith('Warning:')
    assert 'Random Survival Forest (RSF)' in gui.large_pkl_warning_banner.text
    assert 'model files' in gui.large_pkl_warning_banner.text


def test_sync_banner_noop_without_widget():
    gui = _make_warning_gui({'Random Survival Forest (RSF)': True})
    gui.large_pkl_warning_banner = None
    gui._sync_large_pkl_warning()
