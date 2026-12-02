# -*- coding: utf-8 -*-
"""Hide-before-reparent so mode switches do not flash top-level windows."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.gui.gui_theme import reparent_widget  # noqa: E402


class _FakeLayout:
    def __init__(self):
        self.removed = []

    def removeWidget(self, widget):
        self.removed.append(widget)


class _FakeParent:
    def __init__(self):
        self._layout = _FakeLayout()

    def layout(self):
        return self._layout


class _FakeWidget:
    def __init__(self):
        self.hidden = False
        self._parent = _FakeParent()
        self.set_parent_calls = []

    def hide(self):
        self.hidden = True

    def parentWidget(self):
        return self._parent

    def setParent(self, new_parent):
        assert self.hidden, 'widget must be hidden before setParent'
        self.set_parent_calls.append(new_parent)
        self._parent = new_parent


def test_reparent_widget_hides_before_set_parent():
    widget = _FakeWidget()
    new_parent = object()
    reparent_widget(widget, new_parent)
    assert widget.hidden is True
    assert widget.set_parent_calls == [new_parent]
    assert widget._parent is new_parent


def test_reparent_widget_none_is_noop():
    reparent_widget(None, object())
