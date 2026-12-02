# -*- coding: utf-8 -*-
"""Column Removal status lists queued feature names for Class / Reg / Surv."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from main_window import MLPipelineGUI  # noqa: E402


def test_columns_will_be_removed_status_format():
    assert (
        MLPipelineGUI._format_columns_will_be_removed_status(
            ['mean texture', 'mean smoothness'],
        )
        == 'mean texture, mean smoothness will be removed.'
    )
    assert (
        MLPipelineGUI._format_columns_will_be_removed_status(['age'])
        == 'age will be removed.'
    )
    assert MLPipelineGUI._format_columns_will_be_removed_status([]) == ''
    assert MLPipelineGUI._format_columns_will_be_removed_status(['', '  ']) == ''


def test_column_removal_pending_status_all_modes():
    gui = MLPipelineGUI.__new__(MLPipelineGUI)
    for mode in ('classification', 'regression', 'survival', 'clustering'):
        gui.current_mode = mode
        assert gui._column_removal_hides_delete_button() is True
        assert gui._column_removal_uses_named_pending_status() is True
