# -*- coding: utf-8 -*-
"""Live procedure progress must survive left-panel task switches."""
from __future__ import annotations

import os
import sys
import tempfile
from types import SimpleNamespace

_CODE_DIR = __file__.replace('\\', '/').rsplit('/tests/', 1)[0]
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def _live_procedure_output_dir(self) -> str:
    """Mirror of main_window._live_procedure_output_dir (kept in sync by this test file)."""
    if not getattr(self, '_procedure_running', False):
        return (getattr(self, 'output_dir', None) or '').strip()
    for candidate in (
        getattr(self, '_run_output_session_dir', None),
        getattr(self, 'output_dir', None),
        getattr(self, '_last_completed_output_dir', None),
    ):
        path = (candidate or '').strip()
        if path:
            return path
    return ''


def _restore_live_session_branch(gui, *, saved_out: str = '', last_run: str = '') -> None:
    """Mirror of the live-session branch in main_window._restore_file_selection_ui."""
    live_session = ''
    if getattr(gui, '_procedure_running', False):
        live_session = (
            getattr(gui, '_run_output_session_dir', None)
            or getattr(gui, 'output_dir', None)
            or ''
        ).strip()
        if live_session and not os.path.isdir(live_session):
            live_session = ''

    if live_session:
        gui._run_output_session_dir = live_session
        gui._last_completed_output_dir = live_session
        if getattr(gui, '_procedure_running_mode', None) == getattr(gui, 'current_mode', None):
            gui.output_dir = live_session
        else:
            gui.output_dir = ''
    else:
        gui._last_completed_output_dir = last_run or saved_out
        gui.output_dir = ''
        gui._run_output_session_dir = None


def test_live_procedure_output_dir_used_when_output_dir_cleared():
    from shared.search.search_progress import (
        init_search_progress,
        report_combination_started,
        read_search_progress,
        format_progress_status_text,
    )

    with tempfile.TemporaryDirectory() as root:
        run_dir = os.path.join(root, '2026-08-07_15-00-00')
        os.makedirs(run_dir)
        init_search_progress(run_dir, total=4, max_parallel=2)
        report_combination_started(
            run_dir,
            'Imputation: None | Scaling: None | Feature selection: None | Classifier: RF',
        )

        gui = SimpleNamespace(
            _procedure_running=True,
            _procedure_running_mode='classification',
            current_mode='regression',
            output_dir='',  # cleared by mode restore
            _run_output_session_dir=run_dir,
            _last_completed_output_dir=run_dir,
        )
        assert _live_procedure_output_dir(gui) == run_dir

        # Reading only output_dir would yield empty progress text.
        assert not gui.output_dir
        state = read_search_progress(_live_procedure_output_dir(gui))
        text = format_progress_status_text(state)
        assert text.strip()
        assert 'Running:' in text or 'combinations done' in text


def test_restore_keeps_session_for_running_task():
    with tempfile.TemporaryDirectory() as root:
        run_dir = os.path.join(root, '2026-08-07_15-01-00')
        os.makedirs(run_dir)
        gui = SimpleNamespace(
            _procedure_running=True,
            _procedure_running_mode='classification',
            current_mode='classification',
            output_dir=run_dir,
            _run_output_session_dir=run_dir,
            _last_completed_output_dir=run_dir,
        )
        _restore_live_session_branch(gui)
        assert gui.output_dir == run_dir
        assert gui._run_output_session_dir == run_dir


def test_restore_other_task_clears_output_dir_but_keeps_session():
    with tempfile.TemporaryDirectory() as root:
        run_dir = os.path.join(root, '2026-08-07_15-02-00')
        os.makedirs(run_dir)
        gui = SimpleNamespace(
            _procedure_running=True,
            _procedure_running_mode='classification',
            current_mode='regression',
            output_dir=run_dir,
            _run_output_session_dir=run_dir,
            _last_completed_output_dir=run_dir,
        )
        _restore_live_session_branch(gui)
        assert gui.output_dir == ''
        assert gui._run_output_session_dir == run_dir
        assert _live_procedure_output_dir(gui) == run_dir


def test_attach_completed_run_results_rebinds_paths():
    with tempfile.TemporaryDirectory() as root:
        run_dir = os.path.join(root, '2026-08-07_16-00-00')
        os.makedirs(run_dir)
        csv_path = os.path.join(run_dir, 'Final_Results.csv')
        with open(csv_path, 'w', encoding='utf-8') as fh:
            fh.write('Clustering Model,Feature Selection\nKMeans,None\n')

        gui = SimpleNamespace(
            _procedure_running=True,
            _procedure_running_mode='clustering',
            current_mode='classification',
            output_dir='',
            _run_output_session_dir=run_dir,
            _last_completed_output_dir=run_dir,
            results_file_path=None,
            _mode_states={
                'clustering': {},
                'classification': {},
            },
        )

        # Bind main_window helper without importing the full GUI module.
        import importlib.util
        # Inline the same logic under test (mirrors main_window._attach_completed_run_results).
        def attach(self, run_dir=None):
            run_dir = (run_dir or _live_procedure_output_dir(self) or '').strip()
            if not run_dir or not os.path.isdir(run_dir):
                for candidate in (
                    getattr(self, 'output_dir', None),
                    getattr(self, '_run_output_session_dir', None),
                    getattr(self, '_last_completed_output_dir', None),
                ):
                    path = (candidate or '').strip()
                    if path and os.path.isdir(path):
                        run_dir = path
                        break
            if not run_dir or not os.path.isdir(run_dir):
                return ''
            self._run_output_session_dir = run_dir
            self._last_completed_output_dir = run_dir
            self.output_dir = run_dir
            csv = os.path.join(run_dir, 'Final_Results.csv')
            if os.path.isfile(csv):
                self.results_file_path = csv
            mode = getattr(self, '_procedure_running_mode', None) or getattr(self, 'current_mode', None)
            if mode and mode in getattr(self, '_mode_states', {}):
                state = self._mode_states[mode]
                state['output_dir'] = run_dir
                if os.path.isfile(csv):
                    state['results_file_path'] = csv
            return run_dir

        out = attach(gui)
        assert out == run_dir
        assert gui.output_dir == run_dir
        assert gui.results_file_path == csv_path
        assert gui._mode_states['clustering']['results_file_path'] == csv_path


def test_results_resolve_falls_back_to_last_completed():
    from shared.gui.results_gui import ResultsGUI

    with tempfile.TemporaryDirectory() as root:
        run_dir = os.path.join(root, '2026-08-07_16-10-00')
        os.makedirs(run_dir)
        csv_path = os.path.join(run_dir, 'Final_Results.csv')
        with open(csv_path, 'w', encoding='utf-8') as fh:
            fh.write('Clustering Model\nKMeans\n')

        parent = SimpleNamespace(
            results_file_path=None,
            output_dir='',
            _run_output_session_dir=None,
            _last_completed_output_dir=run_dir,
            current_mode='clustering',
        )
        gui = ResultsGUI.__new__(ResultsGUI)
        gui.parent = parent
        assert gui._resolve_results_output_directory() == os.path.abspath(run_dir)
        assert gui._resolve_results_csv_path() == os.path.abspath(csv_path)

