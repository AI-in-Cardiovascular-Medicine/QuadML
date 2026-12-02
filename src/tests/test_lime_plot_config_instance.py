# -*- coding: utf-8 -*-
"""LIME Plot Configuration: Instance/ID live under Local Explanations, not Plot Config."""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_lime_local_section_is_local_explanations():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    assert InterpretabilityGUI._is_local_explanations_section(
        'Local Explanations', ('lime_local', 'lime_table'),
    )
    assert InterpretabilityGUI._is_local_explanations_section(
        'Something Else', ('lime_local',),
    )


def test_lime_instance_spin_uses_local_explanations_control():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._current_interpret_method = MagicMock(return_value='LIME')
    gui.interpret_shap_instance_spin = object()
    gui.interpret_survlime_instance_spin = object()

    assert gui._interpret_instance_spin_widget() is gui.interpret_shap_instance_spin


def test_survlime_uses_per_section_instance_spins():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._current_interpret_method = MagicMock(return_value='SurvivalLIME')
    gui.interpret_shap_instance_spin = object()
    gui.interpret_survlime_native_instance_spin = object()

    assert gui._interpret_instance_spin_widget() is gui.interpret_shap_instance_spin
    assert gui._survlime_plot_instance_role('survival_lime_native_bar') == 'native'
    assert gui._survlime_plot_instance_role('survival_lime_local@365') == 'local'
    assert gui._survlime_plot_instance_role('survival_lime_table@90') == 'table'

