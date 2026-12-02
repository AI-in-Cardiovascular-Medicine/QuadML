# -*- coding: utf-8 -*-
"""Scaling method cards must survive mode refresh while the page is hidden."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

try:
    from PyQt5 import sip
    sip.setdestroyonexit(False)
except Exception:
    pass

from PyQt5.QtWidgets import QApplication, QStackedWidget, QWidget  # noqa: E402

from shared.pipeline.scaling import SCALING_PARAM_GRIDS  # noqa: E402
from shared.gui.scaling_gui import ScalingGUI  # noqa: E402

# Keep Qt objects alive; pytest GC of QStackedWidget children can abort on Windows.
_QT_KEEPALIVE = []


def _app():
    app = QApplication.instance() or QApplication([])
    _QT_KEEPALIVE.append(app)
    return app


def _gui(mode='classification'):
    _app()
    stacked = QStackedWidget()
    stacked.addWidget(QWidget())
    parent = SimpleNamespace(
        current_mode=mode,
        stacked_widget=stacked,
        scaling_configs={},
    )
    gui = ScalingGUI(parent)
    gui.create_scaling_widget()
    # Leave the scaling page off-screen (welcome/file-selection is current).
    stacked.setCurrentIndex(0)
    _QT_KEEPALIVE.extend([stacked, gui, parent])
    return gui


def test_classification_reflow_keeps_scaler_cards_when_page_hidden():
    gui = _gui('classification')
    standard = gui.scaling_method_row_widgets['Standard Scaler']
    assert not standard.isVisible()
    gui.update_for_mode()
    assert gui.scaling_methods_grid.count() >= 6
    assert standard.parentWidget() is gui.scaling_methods_grid_host
    assert not standard.isHidden()
    none_card = gui.scaling_method_row_widgets.get('None')
    assert none_card is not None
    assert not none_card.isHidden()


def test_regression_reflow_shows_scaling_none():
    gui = _gui('regression')
    gui.update_for_mode()
    none_card = gui.scaling_method_row_widgets.get('None')
    assert none_card is not None
    assert not none_card.isHidden()
    assert gui.scaling_method_row_widgets['Standard Scaler'].parentWidget() is (
        gui.scaling_methods_grid_host
    )


def test_survival_reflow_shows_scaling_none():
    gui = _gui('survival')
    gui.update_for_mode()
    none_card = gui.scaling_method_row_widgets.get('None')
    assert none_card is not None
    assert not none_card.isHidden()
    assert gui.scaling_method_row_widgets['Standard Scaler'].parentWidget() is (
        gui.scaling_methods_grid_host
    )


def test_clustering_reflow_keeps_none_and_hides_excluded():
    gui = _gui('clustering')
    gui.update_for_mode()
    none_card = gui.scaling_method_row_widgets['None']
    assert not none_card.isHidden()
    quantile = gui.scaling_method_row_widgets.get('Quantile Transformer')
    if quantile is not None:
        assert quantile.isHidden()
    assert 'Standard Scaler' in SCALING_PARAM_GRIDS
    assert gui.scaling_method_row_widgets['Standard Scaler'].parentWidget() is (
        gui.scaling_methods_grid_host
    )
