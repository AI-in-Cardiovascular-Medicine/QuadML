# -*- coding: utf-8 -*-
"""Horizon UX helpers (clip notes, viz combo, SurvSHAP row parse)."""
from __future__ import annotations

import numpy as np
import pytest


def test_resolve_with_notes_drops_beyond_followup():
    from survival_metrics import resolve_eval_times_for_mode_with_notes

    duration = np.array([100.0, 200.0, 400.0])
    times, notes = resolve_eval_times_for_mode_with_notes(
        duration,
        mode='clinical_1y5y',
        eval_times=[365.0, 730.0, 1095.0],
    )
    assert float(np.max(times)) < 400.0
    assert any('Dropped' in n or 'switched' in n.lower() or 'Too few' in n for n in notes)


def test_resolve_auto_notes():
    from survival_metrics import resolve_eval_times_for_mode_with_notes

    duration = np.array([10.0, 50.0, 100.0])
    times, notes = resolve_eval_times_for_mode_with_notes(duration, mode='auto')
    assert len(times) >= 2
    assert notes
    assert any('Auto' in n or 'auto' in n.lower() for n in notes)


def test_calibration_combo_uses_run_times():
    from survival_visualization import (
        CALIBRATION_ALL_LABEL,
        calibration_horizon_combo_labels,
        default_calibration_horizon_selection,
        resolve_calibration_horizon_indices,
    )

    times = [30.0, 90.0, 180.0]
    labels = calibration_horizon_combo_labels(times)
    assert labels[0].startswith('30d')
    assert labels[-2] == CALIBRATION_ALL_LABEL
    assert '1y (t=365d)' not in labels  # not in this run

    assert resolve_calibration_horizon_indices(times, CALIBRATION_ALL_LABEL) == [0, 1, 2]
    sel = default_calibration_horizon_selection(times)
    assert resolve_calibration_horizon_indices(times, sel) == [0]


def test_calibration_combo_parses_dynamic_label():
    from survival_visualization import resolve_calibration_horizon_indices

    times = [45.0, 120.0]
    idx = resolve_calibration_horizon_indices(times, '45d (t=45d)')
    assert idx == [0]


def test_eval_times_from_results_row():
    from survival_interpretability import eval_times_from_results_row

    row = {'Eval horizons (days)': '30; 90; 180'}
    times = eval_times_from_results_row(row)
    assert list(times) == [30.0, 90.0, 180.0]
    assert eval_times_from_results_row({}) is None


def test_format_eval_horizon_summary_line():
    from shared.gui.selected_configuration_summary import format_eval_horizon_summary_line

    class _Parent:
        current_mode = 'survival'

        def get_survival_eval_horizon_settings(self):
            return {
                'eval_horizon_mode': 'short_term',
                'eval_times_custom': '',
                'eval_times': [30.0, 90.0, 180.0, 365.0],
            }

    line = format_eval_horizon_summary_line(_Parent())
    assert 'Short-term' in line or 'short' in line.lower()
    assert '30d' in line or '30' in line


def test_metric_horizon_combo_starts_with_average():
    from survival_visualization import (
        CALIBRATION_METRIC_AVERAGE_LABEL,
        calibration_metric_horizon_combo_labels,
        default_calibration_metric_horizon_selection,
        metric_horizon_key_from_selection,
    )

    labels = calibration_metric_horizon_combo_labels([365.0, 730.0])
    assert labels[0] == CALIBRATION_METRIC_AVERAGE_LABEL
    assert labels[1].startswith('1y')
    assert default_calibration_metric_horizon_selection() == CALIBRATION_METRIC_AVERAGE_LABEL
    assert metric_horizon_key_from_selection(CALIBRATION_METRIC_AVERAGE_LABEL) is None
    assert metric_horizon_key_from_selection('1y (t=365d)') == '1y'


def test_metric_horizon_combo_from_csv_row():
    from survival_visualization import (
        CALIBRATION_METRIC_AVERAGE_LABEL,
        calibration_metric_horizon_combo_labels,
    )

    row = {
        'Integrated Calibration Index 1y | Test': 0.02,
        'Integrated Calibration Index 2y | Test': 0.04,
    }
    labels = calibration_metric_horizon_combo_labels(csv_row=row)
    assert labels[0] == CALIBRATION_METRIC_AVERAGE_LABEL
    assert any(lb.startswith('1y') for lb in labels)
    assert any(lb.startswith('2y') for lb in labels)


def test_event_risk_combo_has_no_all():
    from survival_visualization import (
        CALIBRATION_ALL_LABEL,
        event_risk_horizon_combo_labels,
        event_risk_vector_at_horizon,
    )

    labels = event_risk_horizon_combo_labels([365.0, 730.0])
    assert CALIBRATION_ALL_LABEL not in labels
    assert labels[0].startswith('1y')

    surv = np.array([[0.9, 0.8], [0.7, 0.5]], dtype=float)
    risk = event_risk_vector_at_horizon(surv, [365.0, 730.0], '1y (t=365d)')
    assert risk is not None
    assert np.allclose(risk, [0.1, 0.3])
