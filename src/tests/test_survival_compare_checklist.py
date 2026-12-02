# -*- coding: utf-8 -*-
"""Survival Pipelines in One Plot / Side by Side checklist selection."""
from __future__ import annotations

import sys
from types import SimpleNamespace

_CODE_DIR = __file__.replace('\\', '/').rsplit('/tests/', 1)[0]
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


class _FakeCheckBox:
    def __init__(self, text: str, stem: str, checked: bool = False):
        self._text = text
        self._stem = stem
        self._checked = checked

    def text(self):
        return self._text

    def isChecked(self):
        return self._checked

    def setChecked(self, value: bool):
        self._checked = bool(value)

    def blockSignals(self, _blocked):
        return False

    def property(self, name):
        if name == 'pipeline_stem':
            return self._stem
        return None


def test_survival_pipelines_in_one_plot_reads_checkboxes():
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(current_mode='survival')
    viz.compare_checklist_checkboxes = [
        _FakeCheckBox('Cox A', 'cox_a', True),
        _FakeCheckBox('Cox B', 'cox_b', False),
        _FakeCheckBox('RSF C', 'rsf_c', True),
    ]
    assert viz._read_pipeline_compare_ids_from_list() == ['cox_a', 'rsf_c']


def test_survival_side_by_side_reads_checkboxes():
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(current_mode='survival')
    viz.survival_compare_checkboxes = [
        _FakeCheckBox('Cox A', 'cox_a', True),
        _FakeCheckBox('Cox B', 'cox_b', False),
    ]
    assert viz._survival_compare_selected_stems() == ['cox_a']
    assert viz._survival_compare_real_item_count() == 1


def test_survival_clear_all_selections_uses_checkboxes():
    from shared.gui.visualization_gui import VisualizationGUI

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(current_mode='survival')
    viz.compare_checklist_checkboxes = [
        _FakeCheckBox('Cox A', 'cox_a', True),
        _FakeCheckBox('Cox B', 'cox_b', True),
    ]
    viz._pipeline_compare_selections_by_mode = {}
    viz._save_pipeline_compare_split_key = lambda *a, **k: None
    viz._sync_selected_chart_buttons_enabled = lambda: None
    viz.selected_combinations_list = object()  # present so hasattr paths stay happy
    viz._clear_all_selections()
    assert viz._read_pipeline_compare_ids_from_list() == []
    assert all(not cb.isChecked() for cb in viz.compare_checklist_checkboxes)
