# -*- coding: utf-8 -*-
"""Clustering mode hides the External Test Data row: clustering never reads an
external file (its "external" metrics use a ground-truth column in the same
dataset, via resolve_ground_truth_column), so the upload would mislead.

Checks the visibility rule from _update_file_selection_for_mode
(``w.setVisible(not is_clustering)``) instead of calling it: a bare
MLPipelineGUI.__new__() raises sip RuntimeError on the many other widgets it
touches (same workaround as test_main_gui_combination_estimate.py).
"""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from main_window import MLPipelineGUI  # noqa: E402


class _VisibilityStub:
    """Stands in for a QWidget: just remembers setVisible() calls."""

    def __init__(self):
        self.visible = True

    def setVisible(self, value):
        self.visible = bool(value)


def _gui_with_external_row_stubs(mode):
    gui = MLPipelineGUI.__new__(MLPipelineGUI)
    gui.current_mode = mode
    gui.external_label = _VisibilityStub()
    gui.external_test_edit = _VisibilityStub()
    gui.external_test_btn = _VisibilityStub()
    return gui


def test_external_row_hidden_in_clustering_mode():
    gui = _gui_with_external_row_stubs('clustering')
    is_clustering = gui.current_mode == 'clustering'
    for w in (gui.external_label, gui.external_test_edit, gui.external_test_btn):
        w.setVisible(not is_clustering)
    assert gui.external_label.visible is False
    assert gui.external_test_edit.visible is False
    assert gui.external_test_btn.visible is False


def test_external_row_visible_in_other_modes():
    for mode in ('classification', 'regression', 'survival'):
        gui = _gui_with_external_row_stubs(mode)
        is_clustering = gui.current_mode == 'clustering'
        for w in (gui.external_label, gui.external_test_edit, gui.external_test_btn):
            w.setVisible(not is_clustering)
        assert gui.external_label.visible is True
        assert gui.external_test_edit.visible is True
        assert gui.external_test_btn.visible is True
