# -*- coding: utf-8 -*-
"""Each pipeline task keeps its own Interpretability files/session state."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


class _Line:
    def __init__(self, text=''):
        self._text = text

    def text(self):
        return self._text

    def setText(self, text):
        self._text = text or ''

    def clear(self):
        self._text = ''

    def strip(self):
        return self._text.strip()


def _make_gui(mode: str = 'classification'):
    from shared.gui.interpretability_gui import InterpretabilityGUI

    parent = SimpleNamespace(current_mode=mode)
    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui.parent = parent
    gui._interpret_session_cache = {}
    gui._interpret_mode_files = {
        m: InterpretabilityGUI._empty_interpret_mode_entry(m)
        for m in ('classification', 'regression', 'survival')
    }
    gui._active_interpret_mode = mode
    gui._survival_detected_model_name = None
    gui._interpret_test_sample_ids = None
    gui.pkl_file_display = _Line()
    gui.train_features_display = _Line()
    gui.test_features_display = _Line()
    gui.external_features_display = _Line()
    gui.feature_count_spin = SimpleNamespace(
        value=lambda: 20,
        setValue=MagicMock(),
        blockSignals=MagicMock(),
    )
    gui.interpret_allow_schema_align_checkbox = SimpleNamespace(
        isChecked=lambda: False,
        setChecked=MagicMock(),
        blockSignals=MagicMock(),
    )
    gui.method_combo = SimpleNamespace(currentText=lambda: 'SHAP')
    return gui


def test_mode_switch_keeps_independent_file_paths():
    gui = _make_gui('regression')
    gui.pkl_file_display.setText(r'C:\reg\model.pkl')
    gui.train_features_display.setText(r'C:\reg\train.csv')
    gui.test_features_display.setText(r'C:\reg\test.csv')
    gui._sync_interpret_files_to_mode_state('regression')

    gui.parent.current_mode = 'survival'
    gui._switch_interpretability_mode_files('survival')
    gui.pkl_file_display.setText(r'C:\surv\model.pkl')
    gui.train_features_display.setText(r'C:\surv\train.csv')
    gui.test_features_display.setText(r'C:\surv\test.csv')
    gui._sync_interpret_files_to_mode_state('survival')

    gui.parent.current_mode = 'regression'
    gui._switch_interpretability_mode_files('regression')
    assert gui.pkl_file_display.text() == r'C:\reg\model.pkl'
    assert gui.train_features_display.text() == r'C:\reg\train.csv'
    assert gui.test_features_display.text() == r'C:\reg\test.csv'
    assert gui._interpret_mode_files['survival']['pkl'] == r'C:\surv\model.pkl'


def test_clear_only_drops_current_task_session_cache():
    from shared.interpretability.interpretability_artifacts import build_interpret_session_cache_key

    gui = _make_gui('regression')
    reg_key = build_interpret_session_cache_key('a.pkl', 'b.csv', 'c.csv', 'SHAP', 'regression')
    surv_key = build_interpret_session_cache_key('d.pkl', 'e.csv', 'f.csv', 'SurvSHAP', 'survival')
    gui._interpret_session_cache[reg_key] = {'interpret': object()}
    gui._interpret_session_cache[surv_key] = {'interpret': object()}

    gui.invalidate_interpret_session_cache('clear regression', gui_mode='regression')
    assert reg_key not in gui._interpret_session_cache
    assert surv_key in gui._interpret_session_cache


def test_reset_all_to_defaults_clears_every_task():
    from shared.interpretability.interpretability_artifacts import build_interpret_session_cache_key

    gui = _make_gui('regression')
    gui.pkl_file_display.setText(r'C:\reg\model.pkl')
    gui._sync_interpret_files_to_mode_state('regression')
    gui._interpret_mode_files['survival']['pkl'] = r'C:\surv\model.pkl'
    reg_key = build_interpret_session_cache_key('a.pkl', 'b.csv', 'c.csv', 'SHAP', 'regression')
    surv_key = build_interpret_session_cache_key('d.pkl', 'e.csv', 'f.csv', 'SurvSHAP', 'survival')
    gui._interpret_session_cache[reg_key] = {'interpret': object()}
    gui._interpret_session_cache[surv_key] = {'interpret': object()}

    gui._refresh_method_combo = MagicMock()
    gui._populate_survival_method_combo = MagicMock()
    gui._sync_prepare_explainer_ui = MagicMock()
    gui._refresh_interpretability_explanations_bar_for_mode = MagicMock()
    gui._clear_plot_buttons_layout = MagicMock()
    gui._set_plot_buttons_enabled = MagicMock()
    gui.plot_buttons_group = MagicMock()

    gui.reset_all_to_defaults()
    assert gui._interpret_session_cache == {}
    assert gui._interpret_mode_files['regression']['pkl'] == ''
    assert gui._interpret_mode_files['survival']['pkl'] == ''
    assert gui.pkl_file_display.text() == ''
