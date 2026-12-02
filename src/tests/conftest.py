# -*- coding: utf-8 -*-
"""
Shared pytest fixtures for the GUI test suite.

Some tests open top-level dialogs (e.g. VisualizationGUI._show_*_chart) and
never close them. Since QApplication is a process-wide singleton, these (each
with a live FigureCanvasQTAgg) pile up, and a later paint pass on a stale one
has segfaulted runs of many widget-heavy files (each passes alone). The autouse
fixture closes and deletes every top-level widget after each test and flushes
the event loop.
"""
from __future__ import annotations

import pytest

try:
    from PyQt5.QtWidgets import QApplication
except ImportError:  # pragma: no cover - PyQt5 is required by this suite
    QApplication = None


@pytest.fixture(autouse=True)
def _close_leftover_top_level_widgets():
    """After each test, close/delete any top-level widget it left open."""
    if QApplication is None:
        yield
        return
    app = QApplication.instance()
    if app is None:
        yield
        return
    before = set(app.topLevelWidgets())
    yield
    for widget in app.topLevelWidgets():
        if widget in before:
            continue
        try:
            widget.close()
            widget.deleteLater()
        except RuntimeError:
            # Underlying C++ object already gone; nothing to clean up.
            pass
    # Two passes: one to deliver the close events, one to run the
    # deleteLater()s queued by the first pass.
    app.processEvents()
    app.processEvents()
