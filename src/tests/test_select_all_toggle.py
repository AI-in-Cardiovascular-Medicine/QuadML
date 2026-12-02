# -*- coding: utf-8 -*-
"""Shared Select All / Unselect All helper for method toggle lists."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.gui.select_all_toggle import (  # noqa: E402
    all_selectable_checked,
    apply_select_all_toggle,
    sync_select_all_button,
)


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


class _Row:
    def __init__(self, hidden=False):
        self._hidden = hidden

    def isHidden(self):
        return self._hidden


class _FakeButton:
    def __init__(self):
        self.text = 'Select All'

    def setText(self, value):
        self.text = value


def test_select_all_then_unselect_all():
    boxes = {
        'A': _Toggle(False),
        'B': _Toggle(False),
        'C': _Toggle(False),
    }
    btn = _FakeButton()
    apply_select_all_toggle(boxes)
    sync_select_all_button(btn, boxes)
    assert all(t.isChecked() for t in boxes.values())
    assert btn.text == 'Unselect All'

    apply_select_all_toggle(boxes)
    sync_select_all_button(btn, boxes)
    assert all(not t.isChecked() for t in boxes.values())
    assert btn.text == 'Select All'


def test_skips_disabled_and_hidden_rows():
    boxes = {
        'A': _Toggle(False, enabled=True),
        'B': _Toggle(False, enabled=False),
        'C': _Toggle(False, enabled=True),
    }
    rows = {
        'A': _Row(hidden=False),
        'B': _Row(hidden=False),
        'C': _Row(hidden=True),
    }
    apply_select_all_toggle(boxes, row_widgets=rows)
    assert boxes['A'].isChecked() is True
    assert boxes['B'].isChecked() is False
    assert boxes['C'].isChecked() is False
    assert all_selectable_checked(boxes, row_widgets=rows) is True


def test_partial_selection_keeps_select_all_label():
    boxes = {'A': _Toggle(True), 'B': _Toggle(False)}
    btn = _FakeButton()
    sync_select_all_button(btn, boxes)
    assert btn.text == 'Select All'
