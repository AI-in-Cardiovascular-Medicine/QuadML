# -*- coding: utf-8 -*-
"""Explainer sessions persist across tabs/modes until Clear (or app exit)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def _make_gui(mode: str = 'classification'):
    from shared.gui.interpretability_gui import InterpretabilityGUI

    parent = SimpleNamespace(current_mode=mode)
    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui.parent = parent
    gui._interpret_session_cache = {'dummy': {'interpret': object()}}
    gui._interpret_mode_files = {
        m: InterpretabilityGUI._empty_interpret_mode_entry(m)
        for m in ('classification', 'regression', 'survival')
    }
    gui._active_interpret_mode = mode
    gui._switch_interpretability_mode_files = MagicMock()
    gui._preferred_method_for_mode = MagicMock(return_value='SHAP')
    gui._refresh_interpret_pipeline_picker = MagicMock()
    gui._update_survival_interpretability_ui = MagicMock()
    gui._refresh_interpretability_explanations_bar_for_mode = MagicMock()
    gui._sync_prepare_explainer_ui = MagicMock()
    gui._restore_interpret_session_ui_for_current_mode = MagicMock()
    gui._refresh_method_combo = MagicMock()
    gui._refresh_multiclass_interpretability_banner = MagicMock()
    gui._refresh_plot_config_panel = MagicMock()
    return gui


def test_update_for_mode_keeps_cache_when_revisiting_tab():
    gui = _make_gui('classification')
    gui.update_for_mode()
    assert 'dummy' in gui._interpret_session_cache


def test_update_for_mode_keeps_cache_when_pipeline_mode_changes():
    gui = _make_gui('classification')
    gui.parent.current_mode = 'survival'
    gui.update_for_mode()
    assert 'dummy' in gui._interpret_session_cache
