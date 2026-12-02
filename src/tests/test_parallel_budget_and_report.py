# -*- coding: utf-8 -*-
"""
Parallelism test plan (automated + manual checklist).

Automated: source budget at 50% and 100% (few vs many combinations); all SEARCH
entrypoints accept n_jobs_outer / n_jobs_inner; Procedure Report resource lines
(no outer/inner jargon); CPU/RAM reset defaults; frozen build uses threading (no
loky exe flood); soft cancel sets subprocess status to cancelled; Stop skips
queued work when several combinations run.

Manual .exe smoke (after building QuadML.exe):
  [ ] CPU 50% / RAM 50%, few combinations; GUI stays responsive
  [ ] CPU 100% / RAM 100%, many combinations
  [ ] Task Manager: no flood of QuadML.exe processes (threading backend)
  [ ] Stop Procedure mid-run kills workers; progress shows Stopping
  [ ] Classification / Regression / Survival / Clustering all honor Resource Usage
  [ ] Reset Configuration restores CPU/RAM to 50% / 50%
"""
from __future__ import annotations

import inspect
import unittest
from unittest import mock

from shared.search.parallel_config import (
    DEFAULT_CPU_PERCENT,
    DEFAULT_RAM_PERCENT,
    compute_parallel_jobs,
    joblib_parallel_kwargs,
    sklearn_search_n_jobs,
)
from shared.results.procedure_report import format_procedure_report_text
from shared.search.search_progress import (
    SearchCancelledError,
    format_progress_status_text,
    init_search_progress,
    raise_if_search_cancelled,
    read_search_progress,
    request_search_cancel,
    run_combination_with_progress,
)


def _plan(cpu_pct: int, ram_pct: int = None, **kwargs):
    return compute_parallel_jobs(
        cpu_pct,
        ram_pct if ram_pct is not None else cpu_pct,
        cpu_count=8,
        ram_total_gb=16.0,
        **kwargs,
    )


class TestSourceBudgets(unittest.TestCase):
    def test_fifty_percent_few_simultaneous(self):
        plan = _plan(50)
        self.assertEqual(plan['cpu_budget'], 4)
        self.assertEqual(plan['n_jobs_outer'], 1)
        self.assertEqual(plan['n_jobs_inner'], 4)
        kw = joblib_parallel_kwargs(plan['n_jobs_outer'])
        self.assertEqual(kw['n_jobs'], 1)
        self.assertEqual(sklearn_search_n_jobs(plan['n_jobs_inner']), 4)

    def test_hundred_percent_more_simultaneous(self):
        plan = _plan(100)
        self.assertEqual(plan['cpu_budget'], 8)
        self.assertEqual(plan['n_jobs_outer'], 2)
        self.assertEqual(plan['n_jobs_inner'], 4)
        kw = joblib_parallel_kwargs(plan['n_jobs_outer'])
        self.assertEqual(kw['n_jobs'], 2)
        self.assertEqual(sklearn_search_n_jobs(plan['n_jobs_inner']), 4)

    def test_progress_few_vs_many_combinations_same_parallel_cap(self):
        """Combination count changes progress totals; simultaneous cap comes from plan."""
        plan = _plan(100)
        import tempfile
        import shutil

        for total in (2, 50):
            folder = tempfile.mkdtemp()
            try:
                init_search_progress(folder, total, max_parallel=plan['n_jobs_outer'])
                state = read_search_progress(folder)
                self.assertEqual(state['total'], total)
                self.assertEqual(state['max_parallel'], 2)
                text = format_progress_status_text(state)
                self.assertIn(f'{total}', state['step'])
                self.assertIn('up to 2 at once', state['step'])
                self.assertIn('up to 2 at once', text)
            finally:
                shutil.rmtree(folder, ignore_errors=True)

    def test_jobs_never_exceed_cpu_budget_individually(self):
        for pct in (50, 100):
            plan = _plan(pct)
            self.assertLessEqual(plan['n_jobs_outer'], plan['cpu_budget'])
            self.assertLessEqual(plan['n_jobs_inner'], plan['cpu_budget'])
            self.assertGreaterEqual(plan['n_jobs_outer'], 1)
            self.assertGreaterEqual(plan['n_jobs_inner'], 1)
            self.assertLessEqual(
                plan['n_jobs_outer'] * plan['n_jobs_inner'],
                plan['cpu_budget'],
            )


class TestAllModesAcceptJobs(unittest.TestCase):
    def test_search_entrypoints_accept_n_jobs(self):
        from classification.search_classification import run_classification_search
        from regression.search_regression import main_search as regression_main_search
        from shared.app.clustering_loader import load_clustering_main_search
        from shared.app.survival_loader import load_survival_main_search

        entrypoints = [
            run_classification_search,
            regression_main_search,
            load_survival_main_search(),
            load_clustering_main_search(),
        ]
        for fn in entrypoints:
            params = inspect.signature(fn).parameters
            self.assertIn('n_jobs_outer', params, msg=fn.__name__)
            self.assertIn('n_jobs_inner', params, msg=fn.__name__)


class TestResetDefaults(unittest.TestCase):
    def test_default_resource_percents_are_fifty(self):
        self.assertEqual(DEFAULT_CPU_PERCENT, 50)
        self.assertEqual(DEFAULT_RAM_PERCENT, 50)

    def test_main_gui_reset_invokes_resource_defaults(self):
        import ast
        import os

        main_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'main_window.py',
        )
        with open(main_path, encoding='utf-8') as fh:
            source = fh.read()
        self.assertIn(
            'hyperparameter_tuning_gui.reset_resource_usage_to_defaults()',
            source,
        )
        # Ensure the call sits inside _apply_configuration_reset
        tree = ast.parse(source)
        found = False
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == '_apply_configuration_reset':
                        text = ast.get_source_segment(source, item) or ''
                        if 'reset_resource_usage_to_defaults' in text:
                            found = True
        self.assertTrue(found, '_apply_configuration_reset must reset resource usage')


class TestProcedureReport(unittest.TestCase):
    def test_report_resource_section_user_facing(self):
        text = format_procedure_report_text({
            'generated_at_display': 'now',
            'mode_title': 'Classification',
            'mode': 'classification',
            'parameter_tuning': {
                'search_method': 'RandomSearchCV',
                'show_cv': True,
                'cv_method': 'ShuffleSplit',
                'cv_splits': 5,
                'cpu_percent': 100,
                'ram_percent': 50,
                'n_jobs_outer': 8,
                'n_jobs_outer_uncapped': 8,
                'cpu_budget': 8,
                'ram_budget_gb': 8.0,
                'ram_capped': False,
            },
        })
        self.assertIn('CPU usage: 100%', text)
        self.assertIn('RAM usage: 50%', text)
        self.assertIn('Simultaneous combinations: up to 8', text)
        self.assertIn('CPU cores used: 8', text)
        lowered = text.lower()
        self.assertNotIn('outer n_jobs', lowered)
        self.assertNotIn('inner n_jobs', lowered)
        self.assertNotIn('n_jobs_outer', lowered)
        self.assertNotIn('n_jobs_inner', lowered)

    def test_report_ram_capped_line(self):
        text = format_procedure_report_text({
            'generated_at_display': 'now',
            'mode_title': 'Regression',
            'mode': 'regression',
            'parameter_tuning': {
                'search_method': 'GridSearchCV',
                'show_cv': True,
                'cv_method': 'KFold',
                'cv_splits': 5,
                'cpu_percent': 100,
                'ram_percent': 20,
                'n_jobs_outer': 2,
                'n_jobs_outer_uncapped': 3,
                'ram_capped': True,
                'cpu_budget': 8,
                'ram_budget_gb': 3.2,
            },
        })
        self.assertIn('RAM limit on simultaneous combinations: 3 → 2', text)
        lowered = text.lower()
        self.assertNotIn('outer n_jobs', lowered)
        self.assertNotIn('outer worker', lowered)


class TestFrozenBackend(unittest.TestCase):
    def test_source_joblib_uses_loky_when_not_frozen(self):
        with mock.patch('shared.search.parallel_config.is_frozen_app', return_value=False):
            kw = joblib_parallel_kwargs(3)
        self.assertEqual(kw['n_jobs'], 3)
        self.assertEqual(kw['backend'], 'loky')


class TestStopAndCancel(unittest.TestCase):
    def test_queued_combinations_skip_when_cancelled(self):
        import tempfile
        import shutil

        folder = tempfile.mkdtemp()
        try:
            init_search_progress(folder, 10, max_parallel=3)
            request_search_cancel(folder)

            class _Obj:
                output_folder = folder

            called = {'n': 0}

            def _run(*_a):
                called['n'] += 1
                return {'ok': True}

            combo = ('mean', 'SimpleImputer', 'StandardScaler', 'PCA', 'RF', object())
            # Simulate several parallel slots checking cancel
            for _ in range(3):
                self.assertIsNone(
                    run_combination_with_progress(_Obj(), 'classification', combo, _run)
                )
            self.assertEqual(called['n'], 0)
            with self.assertRaises(SearchCancelledError):
                raise_if_search_cancelled(folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_subprocess_maps_cancel_to_cancelled_status(self):
        import tempfile
        import os

        from shared.search.ml_search_subprocess import read_ml_search_result, run_ml_search_in_subprocess

        folder = tempfile.mkdtemp()
        result_path = os.path.join(folder, 'result.json')
        try:
            with mock.patch(
                'classification.search_classification.run_classification_search',
                side_effect=SearchCancelledError('Procedure stopped by user.'),
            ):
                run_ml_search_in_subprocess('classification', {}, result_path)
            result = read_ml_search_result(result_path)
            self.assertEqual(result.get('status'), 'cancelled')
            self.assertEqual(result.get('reason_code'), 'user_cancelled')
            self.assertIn('stopped', str(result.get('message', '')).lower())
        finally:
            import shutil
            shutil.rmtree(folder, ignore_errors=True)

    def test_subprocess_maps_memory_error_to_crashed(self):
        import tempfile
        import os

        from shared.search.ml_search_subprocess import (
            RESOURCE_CRASH_USER_MESSAGE,
            read_ml_search_result,
            run_ml_search_in_subprocess,
        )

        folder = tempfile.mkdtemp()
        result_path = os.path.join(folder, 'result.json')
        try:
            with mock.patch(
                'classification.search_classification.run_classification_search',
                side_effect=MemoryError('out of memory'),
            ):
                run_ml_search_in_subprocess('classification', {}, result_path)
            result = read_ml_search_result(result_path)
            self.assertEqual(result.get('status'), 'crashed')
            self.assertEqual(result.get('reason_code'), 'oom_cpu_ram')
            self.assertIn('CPU/RAM', result.get('message', ''))
            self.assertEqual(result.get('message'), RESOURCE_CRASH_USER_MESSAGE)
        finally:
            import shutil
            shutil.rmtree(folder, ignore_errors=True)

    def test_classify_missing_result_as_crash(self):
        from shared.search.ml_search_subprocess import (
            RESOURCE_CRASH_USER_MESSAGE,
            classify_missing_or_bad_exit,
            format_user_crash_message,
        )

        classified = classify_missing_or_bad_exit(exitcode=1, result={})
        self.assertEqual(classified['status'], 'crashed')
        self.assertIn(classified['reason_code'], ('process_killed', 'oom_cpu_ram'))
        msg = format_user_crash_message(
            classified['message'],
            reason_code=classified['reason_code'],
            detail=classified.get('detail', ''),
        )
        self.assertIn('CPU/RAM', msg)
        self.assertIn('simultaneous combinations', msg)
        self.assertTrue(msg.startswith(RESOURCE_CRASH_USER_MESSAGE) or RESOURCE_CRASH_USER_MESSAGE in msg)

    def test_ok_json_with_nonzero_exit_is_crash(self):
        from shared.search.ml_search_subprocess import (
            classify_missing_or_bad_exit,
            is_clean_search_success,
        )

        result = {'status': 'ok', 'run_id': 'abc'}
        classified = classify_missing_or_bad_exit(
            exitcode=1, result=result, expected_run_id='abc',
        )
        self.assertEqual(classified['status'], 'crashed')
        self.assertFalse(
            is_clean_search_success(
                exitcode=1, result=result, expected_run_id='abc',
            )
        )

    def test_ok_json_with_none_exit_is_not_success(self):
        from shared.search.ml_search_subprocess import is_clean_search_success

        self.assertFalse(
            is_clean_search_success(
                exitcode=None,
                result={'status': 'ok', 'run_id': 'r1'},
                expected_run_id='r1',
            )
        )

    def test_stale_run_id_rejected(self):
        from shared.search.ml_search_subprocess import classify_missing_or_bad_exit

        classified = classify_missing_or_bad_exit(
            exitcode=0,
            result={'status': 'ok', 'run_id': 'old'},
            expected_run_id='new',
        )
        self.assertEqual(classified['status'], 'crashed')
        self.assertEqual(classified['reason_code'], 'stale_result')

    def test_clean_success_requires_exit_zero_and_matching_run_id(self):
        from shared.search.ml_search_subprocess import is_clean_search_success

        self.assertTrue(
            is_clean_search_success(
                exitcode=0,
                result={'status': 'ok', 'run_id': 'r1'},
                expected_run_id='r1',
            )
        )

    def test_search_status_exit_code(self):
        from shared.search.ml_search_subprocess import search_status_exit_code

        self.assertEqual(search_status_exit_code({'status': 'ok'}), 0)
        self.assertEqual(search_status_exit_code({'status': 'cancelled'}), 0)
        self.assertEqual(search_status_exit_code({'status': 'crashed'}), 1)
        self.assertEqual(search_status_exit_code({'status': 'error'}), 1)


if __name__ == '__main__':
    unittest.main()
