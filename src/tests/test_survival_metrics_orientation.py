# -*- coding: utf-8 -*-
"""Harrell / Uno orientation: all searchable survival models use risk (higher = worse)."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_metrics import harrell_c_index, log_harrell_uno_orientation_warning  # noqa: E402


def _synthetic_risk(duration: np.ndarray, event: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Higher risk for shorter observed times among uncensored subjects."""
    base = 1.0 / np.maximum(duration, 1.0)
    noise = rng.normal(0.0, 0.02, size=len(duration))
    return base + noise


def test_harrell_agrees_with_risk_ranking_not_complement():
    rng = np.random.RandomState(42)
    n = 80
    duration = rng.uniform(30.0, 800.0, size=n)
    event = rng.binomial(1, 0.7, size=n)
    risk = _synthetic_risk(duration, event, rng)

    harrell = harrell_c_index(duration, event, risk)
    inverted = harrell_c_index(duration, event, -risk)

    assert np.isfinite(harrell)
    assert harrell > 0.55
    assert abs((harrell + inverted) - 1.0) < 0.08
    assert harrell > inverted


def test_orientation_warning_fires_for_complements():
    fired = []

    def _capture(msg):
        fired.append(msg)

    import survival_metrics as sm

    original_print = print

    def fake_print(*args, **kwargs):
        if args and str(args[0]).startswith('[SURVIVAL] Warning:'):
            fired.append(str(args[0]))
        return original_print(*args, **kwargs)

    sm.print = fake_print
    try:
        log_harrell_uno_orientation_warning(0.34, 0.66, model_name='Cox', split='test')
        log_harrell_uno_orientation_warning(0.67, 0.69, model_name='SSVM', split='test')
    finally:
        sm.print = original_print

    assert len(fired) == 1
    assert 'Cox' in fired[0]


def test_aft_negated_expectation_risk_direction():
    """Negated expected lifetime: shorter life gives a higher risk score (less negative)."""
    duration = np.array([100.0, 500.0, 900.0])
    event = np.array([1, 1, 1])
    expectation = np.array([80.0, 500.0, 950.0])
    risk = -expectation

    harrell = harrell_c_index(duration, event, risk)
    assert np.isfinite(harrell)
    assert harrell > 0.5
