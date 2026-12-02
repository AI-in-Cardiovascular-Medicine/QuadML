# -*- coding: utf-8 -*-
"""Local Explanations Instance/ID are independent per interpretability method."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_instance_index_stored_independently_per_method():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._interpret_local_instance_by_method = {}
    gui._current_interpret_method = MagicMock(return_value='SHAP')
    gui._sync_instance_sample_id_display = MagicMock()

    gui._on_interpret_instance_index_changed(6)
    assert gui._interpret_local_instance_by_method['SHAP'] == 6

    gui._current_interpret_method.return_value = 'LIME'
    gui._on_interpret_instance_index_changed(2)
    assert gui._interpret_local_instance_by_method['SHAP'] == 6
    assert gui._interpret_local_instance_by_method['LIME'] == 2

    gui._current_interpret_method.return_value = 'Kernel SHAP'
    gui._on_interpret_instance_index_changed(9)
    assert gui._interpret_local_instance_by_method == {
        'SHAP': 6,
        'LIME': 2,
        'Kernel SHAP': 9,
    }


def test_restore_local_instance_spin_switches_with_method():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    spin = SimpleNamespace(_value=1, _min=1, _max=100)

    def minimum():
        return spin._min

    def maximum():
        return spin._max

    def value():
        return spin._value

    def setValue(v):
        spin._value = int(v)

    def blockSignals(_flag):
        return False

    spin.minimum = minimum
    spin.maximum = maximum
    spin.value = value
    spin.setValue = setValue
    spin.blockSignals = blockSignals

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._interpret_local_instance_by_method = {
        'SHAP': 6,
        'LIME': 3,
        'Kernel SHAP': 1,
    }
    gui._current_interpret_method = MagicMock(return_value='SHAP')
    gui._sync_instance_sample_id_display = MagicMock()
    gui.interpret_shap_instance_spin = spin

    gui._restore_local_instance_spin_for_method()
    assert spin._value == 6

    gui._current_interpret_method.return_value = 'LIME'
    gui._restore_local_instance_spin_for_method()
    assert spin._value == 3

    gui._current_interpret_method.return_value = 'Kernel SHAP'
    gui._restore_local_instance_spin_for_method()
    assert spin._value == 1


def test_survshap_skips_local_instance_injection():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._current_interpret_method = MagicMock(return_value='SurvSHAP')
    gui.interpret_shap_instance_label = object()
    gui.interpret_shap_instance_spin = object()
    # SurvSHAP uses _place_survshap_local_instance_block, not the generic grid helper.
    gui._place_shap_instance_controls(MagicMock(), row=0, column=0)


def test_survshap_instance_placement_sync_flags():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._current_interpret_method = MagicMock(return_value='SurvSHAP')
    gui._shap_instance_in_plot_config = True
    gui._place_shap_instance_in_plot_config = MagicMock()
    gui._park_shap_instance_controls = MagicMock()
    gui._set_shap_plot_config_labels_keep_text = MagicMock()
    gui.interpret_top_features_label = MagicMock()

    gui._sync_survshap_instance_placement('SurvSHAP')
    gui._place_shap_instance_in_plot_config.assert_not_called()
    gui._park_shap_instance_controls.assert_called_once()

    gui._place_shap_instance_in_plot_config.reset_mock()
    gui._park_shap_instance_controls.reset_mock()
    gui._shap_instance_in_plot_config = True
    gui._sync_survshap_instance_placement('SHAP')
    gui._park_shap_instance_controls.assert_called_once()
    gui._place_shap_instance_in_plot_config.assert_not_called()


def test_survshap_waterfall_and_native_share_one_instance():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._interpret_local_instance_by_method = {}
    gui._current_interpret_method = MagicMock(return_value='SurvSHAP')
    gui._sync_instance_sample_id_display = MagicMock()
    gui._on_interpret_instance_index_changed(7)
    assert gui._interpret_local_instance_by_method['SurvSHAP'] == 7


def test_survshap_plot_instance_role_routes_waterfall_and_native():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    assert gui._survshap_plot_instance_role('survshap_waterfall@365') == 'waterfall'
    assert gui._survshap_plot_instance_role('survshap_native_lines') == 'native'
    assert gui._survshap_plot_instance_role('survshap_summary_integrated') is None


def test_survlime_section_instances_stored_independently():
    from shared.gui.interpretability_gui import InterpretabilityGUI

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._interpret_local_instance_by_method = {}
    gui._sync_survlime_sample_id_display = MagicMock()

    gui._on_survlime_instance_changed('SurvivalLIME_native', 2)
    gui._on_survlime_instance_changed('SurvivalLIME_local', 5)
    gui._on_survlime_instance_changed('SurvivalLIME_table', 9)
    assert gui._interpret_local_instance_by_method == {
        'SurvivalLIME_native': 2,
        'SurvivalLIME_local': 5,
        'SurvivalLIME_table': 9,
    }


def test_clear_plot_buttons_parks_survlime_before_delete():
    """SurvivalLIME Instance/ID widgets must survive plot-area rebuilds."""
    path = os.path.join(_CODE_DIR, 'shared', 'gui', 'interpretability_gui.py')
    text = open(path, encoding='utf-8').read()
    fn = text.split('def _clear_plot_buttons_layout')[1].split('\n    def ')[0]
    assert '_park_all_survlime_instance_controls' in fn
    assert fn.index('_park_all_survlime_instance_controls') < fn.index('deleteLater')


def test_survshap_instance_spin_maps_explained_rank_to_split_index():
    """SurvSHAP Instance 1..n indexes explained patients, not the full split."""
    import pandas as pd

    from shared.gui.interpretability_gui import InterpretabilityGUI

    full = pd.DataFrame(
        {'a': [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=['s1', 's2', 's3', 's4', 's5'],
    )
    explained = full.iloc[[4, 1, 0]].copy()  # s5, s2, s1
    interpret = SimpleNamespace(
        X_train=full,
        X_test=full,
        X_external=None,
        y_train=None,
        y_test=None,
        survshap_X_explain=explained,
    )

    spin = SimpleNamespace(_value=1)

    def value():
        return spin._value

    spin.value = value

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._current_interpret_method = MagicMock(return_value='SurvSHAP')
    gui._interpret_obj_from_cache = MagicMock(return_value=interpret)
    gui._interpret_local_split = MagicMock(return_value='test')
    gui._normalize_ui_split = lambda s: str(s or 'test').strip().lower()
    gui._interpret_X_y_for_split = MagicMock(return_value=(full, None))
    gui.interpret_shap_instance_spin = spin
    gui.interpret_survlime_native_instance_spin = None
    gui.interpret_survlime_plot_instance_spin = None
    gui.interpret_survlime_table_instance_spin = None

    assert gui._survshap_instance_spin_indexes_explained(interpret) is True
    assert gui._survshap_explained_pos_to_split_index(interpret, 0, 'test') == 4
    assert gui._survshap_explained_pos_to_split_index(interpret, 1, 'test') == 1
    assert gui._survshap_explained_pos_to_split_index(interpret, 2, 'test') == 0

    spin._value = 1
    assert gui._interpret_instance_index(interpret, split='test') == 4
    spin._value = 2
    assert gui._interpret_instance_index(interpret, split='test') == 1
    spin._value = 3
    assert gui._interpret_instance_index(interpret, split='test') == 0


def test_survshap_instance_spin_max_uses_explained_count():
    import pandas as pd

    from shared.gui.interpretability_gui import InterpretabilityGUI

    full = pd.DataFrame({'a': range(50)})
    explained = full.iloc[::5].copy()  # 10 rows
    interpret = SimpleNamespace(
        X_train=full,
        X_test=full,
        X_external=None,
        y_train=None,
        y_test=None,
        survshap_X_explain=explained,
    )

    class _Spin:
        def __init__(self):
            self._max = 1
            self._tip = ''

        def blockSignals(self, _flag):
            return False

        def setMaximum(self, value):
            self._max = int(value)

        def maximum(self):
            return self._max

        def setToolTip(self, text):
            self._tip = text

        def minimum(self):
            return 1

        def value(self):
            return 1

        def setValue(self, _v):
            return None

    shap_spin = _Spin()
    lime_spin = _Spin()

    gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
    gui._current_interpret_method = MagicMock(return_value='SurvSHAP')
    gui._interpret_obj_from_cache = MagicMock(return_value=interpret)
    gui._load_test_sample_ids_from_file = MagicMock()
    gui._interpret_local_split = MagicMock(return_value='test')
    gui._normalize_ui_split = lambda s: str(s or 'test').strip().lower()
    gui._load_sample_ids_for_split = MagicMock(return_value=[f's{i}' for i in range(50)])
    gui._interpret_X_y_for_split = MagicMock(return_value=(full, None))
    gui._restore_local_instance_spin_for_method = MagicMock()
    gui._restore_survlime_instance_spin = MagicMock()
    gui._sync_instance_sample_id_display = MagicMock()
    gui.interpret_shap_instance_spin = shap_spin
    gui.interpret_survlime_native_instance_spin = lime_spin
    gui.interpret_survlime_plot_instance_spin = None
    gui.interpret_survlime_table_instance_spin = None
    gui._interpret_test_sample_ids = None
    gui.train_features_display = SimpleNamespace(text=lambda: '')
    gui.test_features_display = SimpleNamespace(text=lambda: '')

    gui._sync_instance_spin_range(interpret)
    assert shap_spin._max == 10
    assert lime_spin._max == 50
    assert 'explained' in shap_spin._tip.lower()
