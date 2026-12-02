# -*- coding: utf-8 -*-
"""Interpretability class combos show the original class names from the run's
class_label_map.json; items stay in code order."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.gui.interpretability_gui import InterpretabilityGUI  # noqa: E402


def _fake(roots):
    return SimpleNamespace(_interpret_outcome_search_roots=lambda: roots)


def test_names_from_run_map(tmp_path):
    run = tmp_path / 'run'
    (run / 'Random Forest').mkdir(parents=True)
    (run / 'class_label_map.json').write_text(json.dumps({'labels_by_code': ['mild', 'moderate', 'severe']}))
    csv = run / 'Random Forest' / 'x selected features train.csv'
    csv.write_text('a\n1\n')
    labels = InterpretabilityGUI._class_combo_display_labels(_fake([str(csv)]), [0, 1, 2])
    assert labels == ['mild (0)', 'moderate (1)', 'severe (2)']


def test_codes_kept_without_map(tmp_path):
    assert InterpretabilityGUI._class_combo_display_labels(_fake([str(tmp_path)]), [0, 1]) == ['0', '1']


def test_mismatched_map_ignored(tmp_path):
    (tmp_path / 'class_label_map.json').write_text(json.dumps({'labels_by_code': ['a', 'b']}))
    assert InterpretabilityGUI._class_combo_display_labels(_fake([str(tmp_path)]), [0, 1, 2]) == ['0', '1', '2']


def _fake_with_labels(tmp_path, names, codes):
    (tmp_path / 'class_label_map.json').write_text(json.dumps({'labels_by_code': names}))
    fake = _fake([str(tmp_path)])
    fake._classification_class_labels = lambda interp=None: codes
    fake._class_combo_display_labels = lambda c: InterpretabilityGUI._class_combo_display_labels(fake, c)
    return fake


def test_title_names_selected_class(tmp_path):
    fake = _fake_with_labels(tmp_path, ['mild', 'moderate', 'severe'], [0, 1, 2])
    assert InterpretabilityGUI._explained_class_title_suffix(fake, None, 2) == ' (class=severe (2))'
    assert InterpretabilityGUI._explained_class_title_suffix(fake, None, None) == ''


def test_binary_title_names_positive_class(tmp_path):
    fake = _fake_with_labels(tmp_path, ['no_relapse', 'relapse'], [0, 1])
    assert InterpretabilityGUI._explained_class_title_suffix(fake, None, None) == ' (class=relapse (1))'
