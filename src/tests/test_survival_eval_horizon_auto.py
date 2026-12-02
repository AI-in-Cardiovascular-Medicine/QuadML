# -*- coding: utf-8 -*-
"""Evaluation horizon Auto recommendation + notes in results."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_should_recommend_auto_for_short_clinical_fu():
    from survival_config import (
        EVAL_HORIZON_MODE_AUTO,
        EVAL_HORIZON_MODE_CLINICAL,
        should_recommend_auto_eval_horizons,
    )

    assert should_recommend_auto_eval_horizons(900.0, EVAL_HORIZON_MODE_CLINICAL) is True
    assert should_recommend_auto_eval_horizons(2000.0, EVAL_HORIZON_MODE_CLINICAL) is False
    assert should_recommend_auto_eval_horizons(900.0, EVAL_HORIZON_MODE_AUTO) is False
    assert should_recommend_auto_eval_horizons(None, EVAL_HORIZON_MODE_CLINICAL) is False


def test_clinical_clip_notes_include_auto_recommendation():
    from survival_metrics import resolve_eval_times_for_mode_with_notes

    duration = np.array([100.0, 200.0, 400.0])
    times, notes = resolve_eval_times_for_mode_with_notes(
        duration,
        mode='clinical_1y5y',
        eval_times=[365.0, 730.0, 1095.0, 1460.0, 1825.0],
    )
    assert float(np.max(times)) < 400.0
    assert any('Dropped' in n or 'switched' in n.lower() or 'Too few' in n for n in notes)
    assert any('Recommendation' in n and 'Auto' in n for n in notes)


def test_auto_mode_notes_do_not_add_clinical_recommendation():
    from survival_metrics import resolve_eval_times_for_mode_with_notes

    duration = np.array([10.0, 50.0, 100.0])
    _times, notes = resolve_eval_times_for_mode_with_notes(duration, mode='auto')
    assert notes
    assert not any('Recommendation' in n for n in notes)


def test_enrich_adds_eval_horizon_notes_column():
    from survival_results_format import enrich_survival_results_dataframe

    df = pd.DataFrame([
        {
            'Survival Model': 'Cox Proportional Hazards',
            'Harrell C-index | Test': 0.7,
        },
    ])
    out = enrich_survival_results_dataframe(
        df,
        eval_times=[100.0, 200.0],
        eval_horizon_notes=['Dropped 3 horizon(s).', 'Recommendation: switch to Auto.'],
    )
    assert 'Eval horizons (days)' in out.columns
    assert 'Eval horizon notes' in out.columns
    assert 'Dropped' in str(out.iloc[0]['Eval horizon notes'])
    assert 'Recommendation' in str(out.iloc[0]['Eval horizon notes'])


def test_results_context_shows_horizon_notes():
    from survival_results_format import survival_results_context_lines

    lines = survival_results_context_lines({
        'Survival Model': 'Cox Proportional Hazards',
        'Eval horizons (days)': '100; 200',
        'Eval horizon notes': 'Dropped 3 horizon(s) beyond follow-up.',
        'C-index | Test': 0.71,
        'Harrell C-index | Test': 0.71,
        'Primary C-index source': 'Harrell',
    })
    joined = '\n'.join(lines)
    assert 'Evaluation horizons' in joined
    assert 'Horizon notes' in joined
    assert 'Dropped' in joined
