# -*- coding: utf-8 -*-
"""Plot Analyzer reads the majority-class baseline and class count from the run's
'Class distribution' instead of falling back to 50%."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402
from shared.plots.plot_analyzer import build_guided_recommendation  # noqa: E402


def _context(row):
    fake = SimpleNamespace(parent=SimpleNamespace(current_mode='classification'))
    return VisualizationGUI._plot_analyzer_dataset_context(fake, row)


def test_multiclass_distribution():
    ctx = _context({'Problem Type': 'multiclass', 'Class distribution': '1 (49.6%) · 2 (25.4%) · 0 (24.9%)'})
    assert abs(ctx['majority_class_fraction'] - 0.496) < 1e-9
    assert ctx['n_classes'] == 3 and ctx['is_binary'] is False


def test_many_classes_counts_the_rest():
    dist = ' · '.join(f'{i} (10.0%)' for i in range(6)) + ' · +4 more'
    assert _context({'Class distribution': dist})['n_classes'] == 10


def test_missing_distribution_leaves_baseline_unset():
    assert 'majority_class_fraction' not in _context({'Problem Type': 'binary'})


def test_imbalanced_near_trivial_model_gets_no_lift_credit():
    row = {'Accuracy Test': 0.91, 'Class distribution': '0 (90.0%) · 1 (10.0%)'}
    text = build_guided_recommendation(
        mode='classification', plot_type='accuracy', kind='metric', split_key='test',
        row=row, dataset_context=_context(row),
    )
    assert 'Almost no gain over guessing the majority class' in text
