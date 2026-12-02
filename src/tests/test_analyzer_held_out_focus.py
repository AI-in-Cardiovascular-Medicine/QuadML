# -*- coding: utf-8 -*-
"""Analyzer verdicts are scored on a held-out split: Train v External uses External,
Train alone is flagged as resubstitution and capped at CAUTIOUS KEEP."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.plots.plot_analyzer import build_guided_recommendation, held_out_focus_split  # noqa: E402

_ROW = {
    'Accuracy Train': 1.0, 'ROC-AUC Train': 1.0, 'F1-score Train': 1.0, 'MCC Train': 1.0,
    'Accuracy External': 0.55, 'ROC-AUC External': 0.55, 'F1-score External': 0.5, 'MCC External': 0.1,
}


def _verdict(split_key, row=_ROW):
    text = build_guided_recommendation(
        mode='classification', plot_type='accuracy', kind='metric', split_key=split_key, row=row,
    )
    return text.split('Verdict: ')[1].splitlines()[0], text


def test_focus_order():
    assert held_out_focus_split(['train', 'external']) == 'external'
    assert held_out_focus_split(['train', 'test', 'external']) == 'test'
    assert held_out_focus_split(['train']) == 'train'


def test_train_v_external_scored_on_external():
    verdict, text = _verdict('train_external')
    assert verdict == _verdict('external')[0]
    assert verdict not in ('KEEP', 'CAUTIOUS KEEP')
    assert 'Accuracy (External)' in text


def test_train_only_is_resubstitution_and_capped():
    verdict, text = _verdict('train')
    assert verdict == 'CAUTIOUS KEEP'
    assert 'resubstitution' in text
    assert 'gap' not in text.split('What to do next')[0].lower()
