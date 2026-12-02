# -*- coding: utf-8 -*-
"""Procedure report takes the dataset identity recorded at run start (paths, SHA-256,
record ID, removed columns), not the file loaded later, and warns on a mismatch."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.results.procedure_report import (  # noqa: E402
    collect_procedure_report_data,
    format_procedure_report_text,
    write_run_data_identity,
)


def _parent(tmp_path, csv, run_dir):
    return SimpleNamespace(
        current_mode='classification',
        input_file_path=str(csv),
        external_test_file_path='',
        output_dir=str(run_dir),
        output_base_dir=str(tmp_path),
        df=pd.read_csv(csv),
        get_selected_label_column=lambda: 'y',
        get_selected_record_id_column=lambda: 'pid',
        get_selected_columns_to_remove=lambda: ['note'],
    )


def test_report_uses_recorded_identity(tmp_path):
    run_dir = tmp_path / 'run1'
    run_dir.mkdir()
    old = tmp_path / 'cohort_a.csv'
    pd.DataFrame({'pid': [1, 2, 3], 'x': [1, 2, 3], 'y': [0, 1, 0]}).to_csv(old, index=False)
    write_run_data_identity(_parent(tmp_path, old, run_dir), str(run_dir))
    assert (run_dir / 'run_data_identity.json').exists()

    new = tmp_path / 'cohort_b.csv'
    pd.DataFrame({'pid': [9], 'x': [9], 'y': [1]}).to_csv(new, index=False)
    later = _parent(tmp_path, new, run_dir)
    later.get_selected_record_id_column = lambda: 'other_id'
    data = collect_procedure_report_data(later)
    assert data['input_file_path'] == str(old)
    assert data['record_id_column'] == 'pid'
    text = format_procedure_report_text(data)
    assert 'recorded at run start' in text
    assert 'SHA-256' in text
    assert 'WARNING' in text and 'cohort_b.csv' in text
