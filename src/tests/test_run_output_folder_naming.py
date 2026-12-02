# -*- coding: utf-8 -*-
"""Dated run-folder helpers must not resurrect or nest stale names."""
from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

_CODE_DIR = __file__.replace('\\', '/').rsplit('/tests/', 1)[0]
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_request_search_cancel_does_not_create_missing_folder():
    from shared.search.search_progress import request_search_cancel

    with tempfile.TemporaryDirectory() as base:
        missing = os.path.join(base, '2026-07-31_14-09-28')
        assert not os.path.exists(missing)
        request_search_cancel(missing)
        assert not os.path.exists(missing)


def test_write_state_does_not_create_missing_folder():
    from shared.search.search_progress import _write_state

    with tempfile.TemporaryDirectory() as base:
        missing = os.path.join(base, '2026-07-31_14-09-28')
        _write_state(missing, {'phase': 'procedure', 'step': 'x'})
        assert not os.path.exists(missing)


def test_unwrap_timestamp_run_directory_avoids_nesting():
    from PyQt5.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from main_window import MLPipelineGUI

    unwrap = MLPipelineGUI._unwrap_timestamp_run_directory
    is_ts = MLPipelineGUI._is_timestamp_run_directory

    base = r'C:\Users\me\QuadML_out'
    past = os.path.join(base, '2026-07-31_14-09-28')
    nested = os.path.join(past, '2026-08-06_20-15-01')

    assert is_ts(past)
    assert unwrap(past) == base
    assert unwrap(nested) == base
    assert unwrap(base) == base
    assert unwrap('') == ''


def test_prepare_run_output_does_not_nest_under_stale_timestamp():
    """If output_base_dir was accidentally a dated run folder, unwrap it."""
    from PyQt5.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from main_window import MLPipelineGUI

    with tempfile.TemporaryDirectory() as root:
        past = os.path.join(root, '2026-07-31_14-09-28')
        os.makedirs(past)

        class _Probe:
            output_base_dir = past
            output_dir = ''
            _run_output_session_dir = None
            _last_completed_output_dir = None

            _is_timestamp_run_directory = staticmethod(
                MLPipelineGUI._is_timestamp_run_directory,
            )
            _unwrap_timestamp_run_directory = classmethod(
                lambda cls, path: MLPipelineGUI._unwrap_timestamp_run_directory(path),
            )
            _output_base_directory = MLPipelineGUI._output_base_directory
            _reset_run_intermediate_paths = MLPipelineGUI._reset_run_intermediate_paths
            _prepare_run_output_directory = MLPipelineGUI._prepare_run_output_directory

            def __init__(self):
                self.first_checked_path = None
                self.cleaned_file_path = None
                self.final_file_path = None
                self.first_checked_external_path = None
                self.cleaned_file_external_path = None
                self.final_file_external_path = None

        probe = _Probe()
        run_dir = MLPipelineGUI._prepare_run_output_directory(probe, force_new=True)

        assert os.path.dirname(run_dir) == root
        assert MLPipelineGUI._is_timestamp_run_directory(run_dir)
        assert probe.output_base_dir == root
        assert not any(
            MLPipelineGUI._is_timestamp_run_directory(str(p))
            for p in Path(past).iterdir()
            if p.is_dir()
        )
        datetime.strptime(os.path.basename(run_dir)[:19], '%Y-%m-%d_%H-%M-%S')
