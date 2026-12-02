# -*- coding: utf-8 -*-
"""Run-config target wins over a stale File Selection label;
classification/regression pickers keep predictors named like outcome aliases."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.interpretability.interpretability_pipeline import filter_feature_picker_names  # noqa: E402


def test_alias_named_predictors_stay_selectable_outside_survival():
    names = ['age', 'time', 'status', 'y', 'outcome_x', 'sample_id']
    kept = filter_feature_picker_names(names, extra_exclude=['outcome_x'], drop_outcome_aliases=False)
    assert kept == ['age', 'time', 'status', 'y']
    assert filter_feature_picker_names(['age', 'time', 'event']) == ['age']


def test_run_config_target_preferred_over_file_selection_label(monkeypatch):
    import shared.interpretability.interpretability_pipeline as ip
    from shared.gui.interpretability_gui import InterpretabilityGUI

    fake = SimpleNamespace(
        _interpret_outcome_search_roots=lambda: ['/run'],
        _current_gui_mode=lambda: 'classification',
        _file_selection_outcome_names=lambda: ['age'],  # stale label = a predictor
    )
    monkeypatch.setattr(ip, 'load_outcome_names_from_run_config', lambda roots, mode=None: ['diagnosis'])
    assert InterpretabilityGUI._preferred_interpret_target_column(fake) == 'diagnosis'
    monkeypatch.setattr(ip, 'load_outcome_names_from_run_config', lambda roots, mode=None: [])
    assert InterpretabilityGUI._preferred_interpret_target_column(fake) == 'age'
