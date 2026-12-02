# -*- coding: utf-8 -*-
"""Analyzer verdict texts describe the held-out split when Train is shown with it:
confusion-matrix term and survival decision-curve text."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_confusion_matrix_term_uses_test_matrix():
    from shared.plots.plot_analyzer import _recommend_classification

    perfect_train = np.array([[50, 0], [0, 50]], dtype=float)
    weak_test = np.array([[12, 8], [8, 12]], dtype=float)  # 40% error
    _verdict, reasons, *_ = _recommend_classification(
        plot_type='confusion_matrix', kind='diagnostic', split_key='train_test',
        row={'Accuracy Test': 0.6, 'Accuracy Train': 1.0}, all_rows=[], dataset_context={},
        plot_payload={'matrices': {'train': perfect_train, 'test': weak_test}},
    )
    text = ' '.join(reasons)
    assert 'Confusion-matrix error rate ≈ 40' in text


def test_decision_curve_analyzer_describes_held_out_split():
    from survival_visualization import analyzer_subset_for_subset_key

    assert analyzer_subset_for_subset_key('train_test') == 'test'
    assert analyzer_subset_for_subset_key('train_test_external') == 'test'
    assert analyzer_subset_for_subset_key('train_external') == 'external'
    assert analyzer_subset_for_subset_key('train') == 'train'
    assert analyzer_subset_for_subset_key('external') == 'external'
