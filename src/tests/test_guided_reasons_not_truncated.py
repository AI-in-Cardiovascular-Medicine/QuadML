# -*- coding: utf-8 -*-
"""Guided recommendation lists every reason, so a RETUNE THRESHOLD verdict shows
the retune justification."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.plots.plot_analyzer import build_guided_recommendation  # noqa: E402


def test_retune_verdict_keeps_retune_reason():
    row = {}
    for split, v in (('Train', 0.86), ('Test', 0.82), ('External', 0.70)):
        row.update({
            f'Accuracy {split}': v, f'Balanced Accuracy {split}': v - 0.05,
            f'ROC-AUC {split}': 0.88, f'F1-score {split}': 0.6, f'MCC {split}': 0.45,
            f'Recall {split}': 0.8, f'Precision {split}': 0.4, f'Specificity {split}': 0.5,
            f'Average Precision {split}': 0.7, f'Brier Score {split}': 0.12,
        })
    peers = [row] + [{**row, 'Accuracy Test': 0.70 + i / 100} for i in range(5)]
    text = build_guided_recommendation(
        mode='classification', plot_type='accuracy', kind='metric', split_key='train_test_external',
        row=row, all_rows=peers, dataset_context={'is_binary': True, 'majority_class_fraction': 0.6},
    )
    reasons = [l for l in text.split('What to do next:')[0].splitlines() if l.startswith('- ')]
    assert 'Verdict: RETUNE THRESHOLD' in text
    assert len(reasons) > 8
    # Two retune reasons come last; a cap of 8 would drop the second one.
    assert any('low Specificity suggests an aggressive cut-off' in r for r in reasons)
