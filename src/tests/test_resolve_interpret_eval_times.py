# -*- coding: utf-8 -*-
"""resolve_interpret_eval_times precedence for SurvivalLIME / SurvSHAP."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_explicit_overrides_results_and_settings():
    from survival_interpretability import resolve_interpret_eval_times

    times = resolve_interpret_eval_times(
        explicit_eval_times=[30.0, 90.0],
        results_eval_times=[365.0, 730.0],
        horizon_settings={
            'eval_horizon_mode': 'clinical_1y5y',
            'eval_times': [365.0, 730.0, 1095.0],
        },
        clip_to_followup=False,
    )
    assert list(times) == [30.0, 90.0]


def test_results_beats_file_selection():
    from survival_interpretability import resolve_interpret_eval_times

    times = resolve_interpret_eval_times(
        results_row={'Eval horizons (days)': '30; 90; 180'},
        horizon_settings={
            'eval_horizon_mode': 'clinical_1y5y',
            'eval_times': [365.0, 730.0, 1095.0, 1460.0, 1825.0],
        },
        clip_to_followup=False,
    )
    assert list(times) == [30.0, 90.0, 180.0]


def test_file_selection_short_term_when_no_results():
    from survival_interpretability import resolve_interpret_eval_times

    times = resolve_interpret_eval_times(
        horizon_settings={
            'eval_horizon_mode': 'short_term',
            'eval_times_custom': '',
            'eval_times': [30.0, 90.0, 180.0, 365.0],
        },
        clip_to_followup=False,
    )
    assert list(times) == [30.0, 90.0, 180.0, 365.0]


def test_defaults_when_nothing_provided():
    from survival_interpretability import default_survival_eval_times, resolve_interpret_eval_times

    times = resolve_interpret_eval_times(clip_to_followup=False)
    assert list(times) == list(default_survival_eval_times())


def test_clip_to_short_followup():
    from survival_interpretability import resolve_interpret_eval_times

    # Follow-up only about 200 days, so later clinical years should drop / clip
    duration = np.linspace(10.0, 200.0, 40)
    times = resolve_interpret_eval_times(
        explicit_eval_times=[30.0, 90.0, 365.0, 730.0],
        duration_train=duration,
        clip_to_followup=True,
    )
    assert len(times) >= 1
    assert float(np.max(times)) <= 200.0 + 1e-6
    assert 30.0 in list(times) or float(times[0]) <= 90.0


def test_interpret_eval_times_fallback():
    from survival_interpretability import resolve_interpret_eval_times

    class _Interp:
        eval_times = np.array([40.0, 80.0], dtype=float)

    times = resolve_interpret_eval_times(
        interpret=_Interp(),
        clip_to_followup=False,
    )
    assert list(times) == [40.0, 80.0]
