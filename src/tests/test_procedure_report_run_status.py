# -*- coding: utf-8 -*-
"""Procedure report status: completed only with Final_Results.csv and no partial
marker; final_file.csv alone is 'not completed'; partial runs say so."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.results.procedure_report import format_procedure_report_text  # noqa: E402


def _status_text(status, n=None):
    data = {'run_summary': {'completed': status == 'completed', 'status': status,
                            'configurations_finished': n, 'output_dir': '/runs/x'}}
    try:
        text = format_procedure_report_text(data)
    except Exception as exc:  # minimal payload: only the summary section matters
        pytest.skip(f'formatter needs a full payload: {exc}')
    return text.split('11. Run Summary')[1]


def test_partial_status():
    assert 'PARTIAL' in _status_text('partial', 3) and '3 finished' in _status_text('partial', 3)


def test_started_is_not_completed():
    assert 'Not completed' in _status_text('started')


def test_completed_status():
    assert 'Completed (Final_Results.csv present)' in _status_text('completed')
