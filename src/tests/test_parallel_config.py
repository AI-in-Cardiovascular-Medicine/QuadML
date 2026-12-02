# -*- coding: utf-8 -*-
"""Phase-1/3/4 tests for CPU/RAM parallel job budgeting and SEARCH helpers."""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

from shared.search.parallel_config import (
    DEFAULT_CPU_PERCENT,
    DEFAULT_ESTIMATED_GB_PER_OUTER_WORKER,
    DEFAULT_RAM_PERCENT,
    FROZEN_WORKER_EXE_NAME,
    compute_parallel_jobs,
    configure_frozen_survshap_loky_executable,
    configure_frozen_worker_executable,
    detect_system_resources,
    estimate_gb_per_outer_worker,
    frozen_outer_backend,
    joblib_parallel_kwargs,
    patch_loky_frozen_win32_command_line,
    resolve_frozen_worker_executable,
    resolve_min_inner_jobs,
    shutdown_parallel_workers,
    sklearn_search_backend,
    sklearn_search_n_jobs,
)


class TestBlasThreadLimits(unittest.TestCase):
    def test_compute_blas_fills_when_product_matches_budget(self):
        from shared.search.parallel_config import compute_blas_threads_per_worker

        self.assertEqual(compute_blas_threads_per_worker(8, 2, 4), 1)
        self.assertEqual(compute_blas_threads_per_worker(22, 5, 4), 1)

    def test_compute_blas_allows_more_when_slots_underfill(self):
        from shared.search.parallel_config import compute_blas_threads_per_worker

        self.assertEqual(compute_blas_threads_per_worker(8, 1, 1), 8)
        self.assertEqual(compute_blas_threads_per_worker(16, 2, 2), 4)

    def test_apply_sets_env_and_quadml_marker(self):
        from shared.search.parallel_config import (
            BLAS_THREAD_ENV_KEYS,
            QUADML_BLAS_THREADS_ENV,
            apply_blas_thread_limits,
        )

        saved = {k: os.environ.get(k) for k in (*BLAS_THREAD_ENV_KEYS, QUADML_BLAS_THREADS_ENV)}
        try:
            apply_blas_thread_limits(2, force=True)
            self.assertEqual(os.environ[QUADML_BLAS_THREADS_ENV], '2')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '2')
            self.assertEqual(os.environ['MKL_NUM_THREADS'], '2')
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_configure_search_blas_limits_logs_product(self):
        from shared.search.parallel_config import configure_search_blas_limits
        import shared.search.parallel_config as pc

        saved = dict(os.environ)
        prev_flag = pc._BLAS_LIMITS_CONFIGURED
        prev_threads = pc._BLAS_THREADS
        try:
            pc._BLAS_LIMITS_CONFIGURED = False
            pc._BLAS_THREADS = None
            out = configure_search_blas_limits(8, 2, 4, force=True)
            self.assertEqual(out['blas_threads'], 1)
            self.assertEqual(out['cpu_budget'], 8)
            self.assertEqual(os.environ.get('OMP_NUM_THREADS'), '1')
        finally:
            pc._BLAS_LIMITS_CONFIGURED = prev_flag
            pc._BLAS_THREADS = prev_threads
            os.environ.clear()
            os.environ.update(saved)

    def test_plan_includes_blas_threads(self):
        result = compute_parallel_jobs(100, 100, cpu_count=8, ram_total_gb=16.0)
        self.assertEqual(result['blas_threads'], 1)
        self.assertTrue(
            any('BLAS/OpenMP capped' in note for note in result['notes'])
        )

    def test_persistent_kwargs_include_inner_max_num_threads(self):
        from shared.search.parallel_config import persistent_outer_parallel_kwargs
        import shared.search.parallel_config as pc

        prev = pc._BLAS_THREADS
        try:
            pc._BLAS_THREADS = 1
            with mock.patch('shared.search.parallel_config.is_frozen_app', return_value=False):
                kw = persistent_outer_parallel_kwargs(2)
            self.assertEqual(kw.get('inner_max_num_threads'), 1)
        finally:
            pc._BLAS_THREADS = prev


class TestResolveMinInnerJobs(unittest.TestCase):
    def test_default_cv_caps_at_four(self):
        self.assertEqual(resolve_min_inner_jobs(22, 5), 4)
        self.assertEqual(resolve_min_inner_jobs(8, None), 4)

    def test_small_budget_does_not_force_two(self):
        self.assertEqual(resolve_min_inner_jobs(2, 5), 2)
        self.assertEqual(resolve_min_inner_jobs(1, 5), 1)

    def test_budget_four_forces_at_least_two(self):
        self.assertEqual(resolve_min_inner_jobs(4, 2), 2)


class TestComputeParallelJobs(unittest.TestCase):
    def test_eight_cores_sixteen_gb_at_100_percent(self):
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=8,
            ram_total_gb=16.0,
        )
        self.assertEqual(result["cpu_budget"], 8)
        # reserve min_inner=4 gives outer=2, inner=4
        self.assertEqual(result["n_jobs_outer"], 2)
        self.assertEqual(result["n_jobs_inner"], 4)
        self.assertEqual(result["n_jobs_outer_uncapped"], 2)
        self.assertEqual(result["min_inner"], 4)
        self.assertFalse(result["ram_capped"])
        self.assertAlmostEqual(result["ram_budget_gb"], 16.0)

    def test_eight_cores_sixteen_gb_at_50_percent(self):
        result = compute_parallel_jobs(
            50,
            50,
            cpu_count=8,
            ram_total_gb=16.0,
        )
        self.assertEqual(result["cpu_budget"], 4)
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertEqual(result["n_jobs_inner"], 4)
        self.assertAlmostEqual(result["ram_budget_gb"], 8.0)

    def test_eight_cores_at_55_percent(self):
        result = compute_parallel_jobs(
            55,
            55,
            cpu_count=8,
            ram_total_gb=16.0,
        )
        # round(8 * 0.55) = round(4.4) = 4
        self.assertEqual(result["cpu_budget"], 4)
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertEqual(result["n_jobs_inner"], 4)

    def test_single_core_budget(self):
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=1,
            ram_total_gb=4.0,
        )
        self.assertEqual(result["cpu_budget"], 1)
        self.assertEqual(result["n_jobs_inner"], 1)
        self.assertEqual(result["n_jobs_outer"], 1)

    def test_two_cores_at_100_percent(self):
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=2,
            ram_total_gb=8.0,
        )
        self.assertEqual(result["cpu_budget"], 2)
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertEqual(result["n_jobs_inner"], 2)

    def test_user_screenshot_24_cores_80_cpu_balanced_not_outer_only(self):
        """Large CPU budgets keep parallel inner CV, not outer=all / inner=1."""
        result = compute_parallel_jobs(
            80,
            49,
            cpu_count=24,
            ram_total_gb=63.8,
        )
        self.assertEqual(result["cpu_budget"], 19)
        self.assertEqual(result["n_jobs_outer"], 4)
        self.assertEqual(result["n_jobs_inner"], 4)
        self.assertLessEqual(
            result["n_jobs_outer"] * result["n_jobs_inner"],
            result["cpu_budget"],
        )
        self.assertFalse(result["ram_capped"])
        self.assertAlmostEqual(result["ram_budget_gb"], 63.8 * 0.49, places=1)

    def test_twenty_two_core_budget_five_fold_example(self):
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=22,
            ram_total_gb=64.0,
            cv_splits=5,
        )
        self.assertEqual(result["cpu_budget"], 22)
        self.assertEqual(result["n_jobs_outer"], 5)
        self.assertEqual(result["n_jobs_inner"], 4)

    def test_percent_clamped_to_1_100(self):
        low = compute_parallel_jobs(0, 0, cpu_count=8, ram_total_gb=16.0)
        high = compute_parallel_jobs(150, 200, cpu_count=8, ram_total_gb=16.0)
        self.assertEqual(low["cpu_percent"], 1)
        self.assertEqual(low["ram_percent"], 1)
        self.assertEqual(high["cpu_percent"], 100)
        self.assertEqual(high["ram_percent"], 100)

    def test_invalid_percent_falls_back_to_defaults_then_clamp(self):
        result = compute_parallel_jobs(
            "abc",
            None,
            cpu_count=8,
            ram_total_gb=16.0,
        )
        self.assertEqual(result["cpu_percent"], DEFAULT_CPU_PERCENT)
        self.assertEqual(result["ram_percent"], DEFAULT_RAM_PERCENT)

    def test_high_cpu_note_present_at_90_plus(self):
        result = compute_parallel_jobs(100, 50, cpu_count=8, ram_total_gb=16.0)
        self.assertTrue(any("High CPU" in note for note in result["notes"]))

    def test_uses_resources_dict_when_overrides_omitted(self):
        resources = {
            "cpu_count": 8,
            "ram_total_gb": 16.0,
        }
        result = compute_parallel_jobs(100, 100, resources=resources)
        self.assertEqual(result["n_jobs_outer"], 2)
        self.assertEqual(result["n_jobs_inner"], 4)

    def test_outer_times_inner_never_exceeds_cpu_budget(self):
        for pct in (25, 50, 80, 100):
            result = compute_parallel_jobs(
                pct, 100, cpu_count=24, ram_total_gb=64.0,
            )
            product = result["n_jobs_outer"] * result["n_jobs_inner"]
            self.assertLessEqual(product, result["cpu_budget"])
            if result["cpu_budget"] >= 4:
                self.assertGreaterEqual(result["n_jobs_inner"], 2)

    def test_one_combination_moves_budget_to_inner(self):
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=8,
            ram_total_gb=16.0,
            n_combinations=1,
        )
        self.assertEqual(result["cpu_budget"], 8)
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertEqual(result["n_jobs_inner"], 8)
        self.assertTrue(result["combo_capped"])
        self.assertEqual(result["n_combinations"], 1)

    def test_three_combinations_keep_balanced_inner(self):
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=8,
            ram_total_gb=16.0,
            n_combinations=3,
        )
        # CPU-side outer is already 2 (< 3 combos), so no combo cap.
        self.assertEqual(result["n_jobs_outer"], 2)
        self.assertEqual(result["n_jobs_inner"], 4)
        self.assertFalse(result["combo_capped"])

    def test_many_combinations_unchanged_vs_no_cap(self):
        uncapped = compute_parallel_jobs(
            100, 100, cpu_count=8, ram_total_gb=16.0,
        )
        capped = compute_parallel_jobs(
            100, 100, cpu_count=8, ram_total_gb=16.0, n_combinations=100,
        )
        self.assertEqual(capped["n_jobs_outer"], uncapped["n_jobs_outer"])
        self.assertEqual(capped["n_jobs_inner"], uncapped["n_jobs_inner"])
        self.assertFalse(capped["combo_capped"])

    def test_critical_ram_keeps_inner_one_even_with_one_combo(self):
        result = compute_parallel_jobs(
            100,
            1,
            cpu_count=8,
            ram_total_gb=16.0,
            n_combinations=1,
        )
        self.assertTrue(result["ram_critical"])
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertEqual(result["n_jobs_inner"], 1)

    def test_ram_cap_applied_before_combo_cap(self):
        # CPU wants outer=2; RAM allows 2; one combo gives outer=1, inner=8
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=8,
            ram_total_gb=8.0,
            estimated_gb_per_outer=4.0,
            n_combinations=1,
        )
        self.assertEqual(result["n_jobs_outer_uncapped"], 2)
        self.assertTrue(result["combo_capped"])
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertEqual(result["n_jobs_inner"], 8)


class TestClampParallelJobsToCombinations(unittest.TestCase):
    def test_clamp_one_combo_from_outer_heavy_plan(self):
        from shared.search.parallel_config import clamp_parallel_jobs_to_combinations

        out = clamp_parallel_jobs_to_combinations(19, 1, 1, cpu_budget=19)
        self.assertEqual(out["n_jobs_outer"], 1)
        self.assertEqual(out["n_jobs_inner"], 19)
        self.assertTrue(out["combo_capped"])

    def test_clamp_idempotent_when_already_balanced(self):
        from shared.search.parallel_config import clamp_parallel_jobs_to_combinations

        out = clamp_parallel_jobs_to_combinations(1, 8, 1, cpu_budget=8)
        self.assertEqual(out["n_jobs_outer"], 1)
        self.assertEqual(out["n_jobs_inner"], 8)
        self.assertFalse(out["combo_capped"])

    def test_clamp_ram_critical_keeps_inner_one(self):
        from shared.search.parallel_config import clamp_parallel_jobs_to_combinations

        out = clamp_parallel_jobs_to_combinations(
            1, 1, 1, cpu_budget=8, ram_critical=True,
        )
        self.assertEqual(out["n_jobs_outer"], 1)
        self.assertEqual(out["n_jobs_inner"], 1)


class TestJobHelpers(unittest.TestCase):
    def test_joblib_kwargs_use_budgeted_outer(self):
        kw = joblib_parallel_kwargs(3)
        self.assertEqual(kw["n_jobs"], 3)
        self.assertIn(kw["backend"], ("loky", "threading"))

    def test_joblib_kwargs_legacy_none_is_all_cores(self):
        kw = joblib_parallel_kwargs(None)
        self.assertEqual(kw["n_jobs"], -1)

    def test_sklearn_search_uses_budgeted_inner(self):
        self.assertEqual(sklearn_search_n_jobs(5), 5)
        self.assertEqual(sklearn_search_n_jobs("4"), 4)
        self.assertEqual(sklearn_search_n_jobs(0), 1)

    def test_sklearn_search_legacy_none(self):
        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=False):
            self.assertEqual(sklearn_search_n_jobs(None), -1)
        # Frozen without worker exe: safe legacy default of 1.
        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
            with mock.patch(
                "shared.search.parallel_config.resolve_frozen_worker_executable",
                return_value=None,
            ):
                self.assertEqual(sklearn_search_n_jobs(None), 1)
        # Frozen with worker exe: allow all cores when SEARCH omits a budget.
        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
            with mock.patch(
                "shared.search.parallel_config.resolve_frozen_worker_executable",
                return_value=r"C:\App\QuadML_Worker.exe",
            ):
                self.assertEqual(sklearn_search_n_jobs(None), -1)

    def test_frozen_joblib_falls_back_to_threading_without_worker(self):
        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
            with mock.patch(
                "shared.search.parallel_config.resolve_frozen_worker_executable",
                return_value=None,
            ):
                with mock.patch(
                    "shared.search.parallel_config.configure_frozen_worker_executable",
                    return_value=None,
                ):
                    kw = joblib_parallel_kwargs(2)
        self.assertEqual(kw["n_jobs"], 2)
        self.assertEqual(kw["backend"], "threading")

    def test_frozen_joblib_uses_loky_when_worker_present(self):
        worker = r"C:\App\QuadML_Worker.exe"
        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
            with mock.patch(
                "shared.search.parallel_config.resolve_frozen_worker_executable",
                return_value=worker,
            ):
                with mock.patch(
                    "shared.search.parallel_config.configure_frozen_worker_executable",
                    return_value=worker,
                ) as cfg:
                    kw = joblib_parallel_kwargs(2)
                    cfg.assert_called()
        self.assertEqual(kw["n_jobs"], 2)
        self.assertEqual(kw["backend"], "loky")

    def test_resolve_frozen_worker_executable_source_is_none(self):
        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=False):
            self.assertIsNone(resolve_frozen_worker_executable())

    def test_resolve_frozen_worker_executable_finds_sibling(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            gui = os.path.join(tmp, "QuadML.exe")
            worker = os.path.join(tmp, FROZEN_WORKER_EXE_NAME)
            open(gui, "wb").close()
            open(worker, "wb").close()
            with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
                with mock.patch("sys.executable", gui):
                    self.assertEqual(
                        resolve_frozen_worker_executable(),
                        os.path.abspath(worker),
                    )
            with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
                with mock.patch(
                    "shared.search.parallel_config.resolve_frozen_worker_executable",
                    return_value=worker,
                ):
                    self.assertEqual(frozen_outer_backend(), "loky")
            with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
                with mock.patch(
                    "shared.search.parallel_config.resolve_frozen_worker_executable",
                    return_value=None,
                ):
                    self.assertEqual(frozen_outer_backend(), "threading")

    def test_configure_frozen_worker_sets_executable(self):
        worker = r"C:\App\QuadML_Worker.exe"
        from joblib.externals.loky.backend import spawn as loky_spawn
        prev = loky_spawn._python_exe
        try:
            with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
                with mock.patch(
                    "shared.search.parallel_config.resolve_frozen_worker_executable",
                    return_value=worker,
                ):
                    with mock.patch(
                        "shared.search.parallel_config._WORKER_EXECUTABLE_CONFIGURED", False
                    ):
                        with mock.patch(
                            "shared.search.parallel_config._LOKY_FROZEN_CMDLINE_PATCHED", False
                        ):
                            with mock.patch("multiprocessing.set_executable") as set_exe:
                                with mock.patch(
                                    "shared.search.parallel_config.patch_loky_frozen_win32_command_line",
                                    return_value=True,
                                ) as patch_cmd:
                                    path = configure_frozen_worker_executable(force=True)
            self.assertEqual(path, worker)
            set_exe.assert_called_once_with(worker)
            self.assertEqual(loky_spawn._python_exe, worker)
            patch_cmd.assert_called()
        finally:
            loky_spawn._python_exe = prev

    def test_configure_frozen_survshap_loky_sets_this_exe(self):
        gui_exe = os.path.join(os.path.abspath(os.sep), "App", "QuadML.exe")
        from joblib.externals.loky.backend import spawn as loky_spawn
        prev = loky_spawn._python_exe
        try:
            with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
                with mock.patch(
                    "shared.search.parallel_config._SURVSHAP_LOKY_EXECUTABLE_CONFIGURED", False
                ):
                    with mock.patch(
                        "shared.search.parallel_config._LOKY_FROZEN_CMDLINE_PATCHED", False
                    ):
                        with mock.patch("sys.executable", gui_exe):
                            with mock.patch("os.path.isfile", return_value=True):
                                with mock.patch("multiprocessing.set_executable") as set_exe:
                                    with mock.patch(
                                        "shared.search.parallel_config.patch_loky_frozen_win32_command_line",
                                        return_value=True,
                                    ) as patch_cmd:
                                        path = configure_frozen_survshap_loky_executable(
                                            force=True
                                        )
            self.assertEqual(path, gui_exe)
            set_exe.assert_called_once_with(gui_exe)
            self.assertEqual(loky_spawn._python_exe, gui_exe)
            patch_cmd.assert_called()
        finally:
            loky_spawn._python_exe = prev

    @unittest.skipUnless(sys.platform == "win32", "loky win32 backend needs msvcrt")
    def test_loky_frozen_cmdline_includes_parent_pid(self):
        from joblib.externals.loky.backend import popen_loky_win32

        prev_fn = popen_loky_win32.get_command_line
        try:
            with mock.patch(
                "shared.search.parallel_config._LOKY_FROZEN_CMDLINE_PATCHED", False
            ):
                with mock.patch.object(sys, "frozen", True, create=True):
                    with mock.patch.object(sys, "platform", "win32"):
                        self.assertTrue(patch_loky_frozen_win32_command_line(force=True))
                        cmd = popen_loky_win32.get_command_line(4242, 999)
            self.assertEqual(cmd[1], "--multiprocessing-fork")
            self.assertEqual(cmd[2], "4242")
            self.assertEqual(cmd[3], "999")
        finally:
            popen_loky_win32.get_command_line = prev_fn
            import shared.search.parallel_config as pc
            pc._LOKY_FROZEN_CMDLINE_PATCHED = False

    def test_parse_loky_frozen_fork_argv(self):
        from worker_main import parse_loky_frozen_fork_argv

        self.assertEqual(
            parse_loky_frozen_fork_argv(
                ["QuadML_Worker.exe", "--multiprocessing-fork", "10", "20"]
            ),
            (10, 20),
        )
        self.assertEqual(
            parse_loky_frozen_fork_argv(
                ["QuadML_Worker.exe", "--multiprocessing-fork", "10"]
            ),
            (10, None),
        )
        self.assertIsNone(
            parse_loky_frozen_fork_argv(
                ["QuadML_Worker.exe", "--multiprocessing-fork", "parent_pid=1"]
            )
        )

    def test_sklearn_search_backend_yields_jobs(self):
        with sklearn_search_backend(4) as n_jobs:
            self.assertEqual(n_jobs, 4)


class TestRamCap(unittest.TestCase):
    def test_ram_caps_outer_when_estimate_is_high(self):
        # CPU wants outer=2 (8//4); 8 GB budget / 4 GB per worker gives max outer=2
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=8,
            ram_total_gb=8.0,
            estimated_gb_per_outer=4.0,
        )
        self.assertEqual(result["n_jobs_outer_uncapped"], 2)
        self.assertEqual(result["n_jobs_outer"], 2)
        self.assertFalse(result["ram_capped"])  # RAM allows the CPU-side outer
        self.assertFalse(result["ram_critical"])
        self.assertEqual(result["n_jobs_inner"], 4)

    def test_ram_caps_below_cpu_side_outer(self):
        # CPU wants outer=5 on 22 cores; tiny per-worker RAM gives outer=1, inner fills budget
        result = compute_parallel_jobs(
            100,
            100,
            cpu_count=22,
            ram_total_gb=4.0,
            estimated_gb_per_outer=3.0,
            cv_splits=5,
        )
        self.assertEqual(result["n_jobs_outer_uncapped"], 5)
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertTrue(result["ram_capped"])
        self.assertEqual(result["n_jobs_inner"], 22)
        self.assertTrue(
            any("RAM limits simultaneous combinations" in note for note in result["notes"])
        )

    def test_critical_ram_forces_outer_and_inner_to_one(self):
        # 1% of 16 GB = 0.16 GB < CRITICAL_RAM_BUDGET_GB (0.5)
        result = compute_parallel_jobs(
            100,
            1,
            cpu_count=8,
            ram_total_gb=16.0,
        )
        self.assertLess(result["ram_budget_gb"], 0.5)
        self.assertEqual(result["n_jobs_outer"], 1)
        self.assertEqual(result["n_jobs_inner"], 1)
        self.assertTrue(result["ram_critical"])

    def test_estimate_fallback_without_shape(self):
        gb = estimate_gb_per_outer_worker(None, None, 5)
        self.assertEqual(gb, DEFAULT_ESTIMATED_GB_PER_OUTER_WORKER)

    def test_estimate_from_data_shape(self):
        gb = estimate_gb_per_outer_worker(1000, 100, 1)
        self.assertGreater(gb, 0.0)
        self.assertGreaterEqual(gb, 0.25)


class TestShutdownParallelWorkers(unittest.TestCase):
    def test_shutdown_calls_loky_reusable_executor(self):
        fake_executor = mock.Mock()
        with mock.patch(
            "joblib.externals.loky.get_reusable_executor",
            return_value=fake_executor,
        ):
            shutdown_parallel_workers()
            fake_executor.shutdown.assert_called_once_with(
                wait=True, kill_workers=False,
            )

            fake_executor.reset_mock()
            shutdown_parallel_workers(kill=True)
            fake_executor.shutdown.assert_called_once_with(
                wait=False, kill_workers=True,
            )

    def test_shutdown_swallows_executor_errors(self):
        with mock.patch(
            "joblib.externals.loky.get_reusable_executor",
            side_effect=RuntimeError("no executor"),
        ):
            shutdown_parallel_workers(kill=True)  # must not raise

    def test_shutdown_clears_outer_pool_size(self):
        import shared.search.parallel_config as pc

        pc._OUTER_POOL_SIZE = 8
        with mock.patch(
            "joblib.externals.loky.get_reusable_executor",
            side_effect=RuntimeError("no executor"),
        ):
            shutdown_parallel_workers()
        self.assertIsNone(pc._OUTER_POOL_SIZE)


class TestPersistentOuterPool(unittest.TestCase):
    def test_persistent_kwargs_keep_pool_size_and_long_idle_timeout(self):
        from shared.search.parallel_config import (
            OUTER_POOL_IDLE_TIMEOUT_S,
            persistent_outer_parallel_kwargs,
        )

        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=False):
            kw = persistent_outer_parallel_kwargs(6)
        self.assertEqual(kw["n_jobs"], 6)
        self.assertEqual(kw["backend"], "loky")
        self.assertEqual(kw["idle_worker_timeout"], float(OUTER_POOL_IDLE_TIMEOUT_S))

    def test_persistent_kwargs_skip_idle_timeout_for_threading(self):
        from shared.search.parallel_config import persistent_outer_parallel_kwargs

        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
            with mock.patch(
                "shared.search.parallel_config.resolve_frozen_worker_executable",
                return_value=None,
            ):
                with mock.patch(
                    "shared.search.parallel_config.configure_frozen_worker_executable",
                    return_value=None,
                ):
                    kw = persistent_outer_parallel_kwargs(4)
        self.assertEqual(kw["backend"], "threading")
        self.assertNotIn("idle_worker_timeout", kw)

    def test_ensure_registers_pool_size_without_warmup_on_threading(self):
        import shared.search.parallel_config as pc
        from shared.search.parallel_config import ensure_persistent_outer_pool

        pc._OUTER_POOL_SIZE = None
        with mock.patch("shared.search.parallel_config.is_frozen_app", return_value=True):
            with mock.patch(
                "shared.search.parallel_config.resolve_frozen_worker_executable",
                return_value=None,
            ):
                with mock.patch(
                    "shared.search.parallel_config.configure_frozen_worker_executable",
                    return_value=None,
                ):
                    with mock.patch("joblib.Parallel") as parallel_cls:
                        size = ensure_persistent_outer_pool(5)
        self.assertEqual(size, 5)
        self.assertEqual(pc._OUTER_POOL_SIZE, 5)
        parallel_cls.assert_not_called()


class TestAdaptiveThrottle(unittest.TestCase):
    def _state(self, outer=10, ram_limit=95.0, cpu_limit=95.0, inner=1, cpu_budget=None):
        from shared.search.parallel_config import AdaptiveThrottleState

        budget = cpu_budget if cpu_budget is not None else max(outer, inner)
        return AdaptiveThrottleState(
            user_max_outer=outer,
            current_outer=outer,
            user_ram_limit_pct=ram_limit,
            user_cpu_limit_pct=cpu_limit,
            cpu_budget=budget,
            current_inner=inner,
        )

    def test_compute_ram_ratio_relative_to_user_limit(self):
        from shared.search.parallel_config import compute_ram_ratio

        # User set 95%; system at 90% gives ratio < 1
        self.assertAlmostEqual(compute_ram_ratio(90.0, 95.0), 90.0 / 95.0, places=5)
        self.assertAlmostEqual(compute_ram_ratio(95.0, 95.0), 1.0, places=5)

    def test_recommend_outer_delta_smooth_steps(self):
        from shared.search.parallel_config import (
            AdaptiveThrottlePolicy,
            apply_outer_delta,
            recommend_outer_delta,
        )

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            increase_cooldown_s=0.0,
            orange_hold_samples=1,
            red_hold_samples=1,
            green_hold_samples=1,
        )
        state = self._state(outer=10, ram_limit=95.0)
        # Above budget (system 99% with limit 95%): the delta is -1
        delta = recommend_outer_delta(state, ram_used_pct=99.0, now_ts=100.0, policy=policy)
        self.assertEqual(delta, -1)
        apply_outer_delta(state, delta, now_ts=100.0, policy=policy)
        self.assertEqual(state.current_outer, 9)
        self.assertEqual(state.last_action, 'decrease')

    def test_recommend_outer_delta_respects_user_ram_limit_ratio(self):
        from shared.search.parallel_config import AdaptiveThrottlePolicy, recommend_outer_delta

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            orange_hold_samples=2,
            red_hold_samples=1,
        )
        state = self._state(outer=10, ram_limit=95.0)
        # 90/95 is about 0.947 (yellow/green), so outer should not decrease immediately
        delta = recommend_outer_delta(state, ram_used_pct=90.0, now_ts=10.0, policy=policy)
        self.assertEqual(delta, 0)

    def test_apply_outer_delta_clamps_to_user_max(self):
        from shared.search.parallel_config import AdaptiveThrottlePolicy, apply_outer_delta

        policy = AdaptiveThrottlePolicy()
        state = self._state(outer=3, ram_limit=50.0)
        apply_outer_delta(state, 1, now_ts=1.0, policy=policy)
        self.assertEqual(state.current_outer, 3)  # already at user max
        apply_outer_delta(state, -1, now_ts=20.0, policy=policy)
        self.assertEqual(state.current_outer, 2)
        state.current_outer = 1
        apply_outer_delta(state, -1, now_ts=40.0, policy=policy)
        self.assertEqual(state.current_outer, 1)

    def test_cooldowns_prevent_oscillation(self):
        from shared.search.parallel_config import AdaptiveThrottlePolicy, recommend_outer_delta

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=30.0,
            increase_cooldown_s=60.0,
            red_hold_samples=1,
            green_hold_samples=1,
        )
        state = self._state(outer=10, ram_limit=95.0)
        d1 = recommend_outer_delta(state, ram_used_pct=99.0, now_ts=100.0, policy=policy)
        self.assertEqual(d1, -1)
        from shared.search.parallel_config import apply_outer_delta
        apply_outer_delta(state, d1, now_ts=100.0, policy=policy)
        # Immediate second decrease blocked by cooldown
        d2 = recommend_outer_delta(state, ram_used_pct=99.0, now_ts=105.0, policy=policy)
        self.assertEqual(d2, 0)

    def test_cpu_only_hot_decreases_inner_not_outer(self):
        from shared.search.parallel_config import (
            AdaptiveThrottlePolicy,
            recommend_parallelism_deltas,
        )

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            red_hold_samples=1,
            orange_hold_samples=1,
        )
        state = self._state(outer=4, ram_limit=95.0, cpu_limit=80.0, inner=4, cpu_budget=16)
        # RAM green (50/95), CPU red (99/80): shrink inner only
        outer_delta, inner_delta = recommend_parallelism_deltas(
            state,
            ram_used_pct=50.0,
            cpu_used_pct=99.0,
            now_ts=10.0,
            policy=policy,
        )
        self.assertEqual(outer_delta, 0)
        self.assertEqual(inner_delta, -1)
        self.assertIn('CPU', state.last_reason)

    def test_ram_green_increases_outer_even_if_cpu_not_green(self):
        from shared.search.parallel_config import (
            AdaptiveThrottlePolicy,
            apply_parallelism_deltas,
            recommend_parallelism_deltas,
        )

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            increase_cooldown_s=0.0,
            green_hold_samples=1,
            green_ratio=0.92,
        )
        state = self._state(outer=10, ram_limit=95.0, cpu_limit=80.0, inner=1, cpu_budget=20)
        state.current_outer = 5
        outer_delta, inner_delta = recommend_parallelism_deltas(
            state,
            ram_used_pct=40.0,
            cpu_used_pct=82.0,  # 82/80 is about 1.025, so orange (not green)
            now_ts=10.0,
            policy=policy,
        )
        self.assertEqual(outer_delta, 1)
        self.assertEqual(inner_delta, 0)
        self.assertIn('RAM', state.last_reason)
        apply_parallelism_deltas(
            state, outer_delta, inner_delta, now_ts=10.0, policy=policy,
        )
        self.assertEqual(state.current_outer, 6)

    def test_cpu_green_increases_inner_even_if_ram_red(self):
        from shared.search.parallel_config import (
            AdaptiveThrottlePolicy,
            apply_parallelism_deltas,
            recommend_parallelism_deltas,
        )

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            increase_cooldown_s=0.0,
            green_hold_samples=1,
            red_hold_samples=1,
        )
        # Outer already at min (RAM red cannot cut further); CPU free: raise inner
        state = self._state(outer=1, ram_limit=90.0, cpu_limit=90.0, inner=2, cpu_budget=7)
        outer_delta, inner_delta = recommend_parallelism_deltas(
            state,
            ram_used_pct=99.0,  # RAM red
            cpu_used_pct=20.0,  # CPU green
            now_ts=10.0,
            policy=policy,
        )
        self.assertEqual(outer_delta, 0)
        self.assertEqual(inner_delta, 1)
        self.assertIn('CPU', state.last_reason)
        apply_parallelism_deltas(
            state, outer_delta, inner_delta, now_ts=10.0, policy=policy,
        )
        self.assertEqual(state.current_outer, 1)
        self.assertEqual(state.current_inner, 3)

    def test_orange_does_not_decrease(self):
        from shared.search.parallel_config import AdaptiveThrottlePolicy, recommend_parallelism_deltas

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            red_hold_samples=1,
            orange_hold_samples=1,
            orange_ratio=1.03,
        )
        state = self._state(outer=5, ram_limit=100.0, cpu_limit=100.0, inner=2, cpu_budget=10)
        # 103/100 = 1.03 is orange (not red); must hold
        outer_delta, inner_delta = recommend_parallelism_deltas(
            state,
            ram_used_pct=103.0,
            cpu_used_pct=50.0,
            now_ts=10.0,
            policy=policy,
        )
        self.assertEqual(outer_delta, 0)

    def test_both_green_can_raise_outer(self):
        from shared.search.parallel_config import (
            AdaptiveThrottlePolicy,
            apply_parallelism_deltas,
            recommend_parallelism_deltas,
        )

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            increase_cooldown_s=0.0,
            green_hold_samples=1,
            green_ratio=0.92,
            cpu_idle_outer_to_capacity=True,
            cpu_idle_min_inner=2,
        )
        # Capacity ceiling for this test state is user_max_outer=10
        state = self._state(outer=10, ram_limit=95.0, cpu_limit=80.0, inner=1, cpu_budget=20)
        state.current_outer = 5
        outer_delta, inner_delta = recommend_parallelism_deltas(
            state,
            ram_used_pct=40.0,
            cpu_used_pct=40.0,
            now_ts=100.0,
            policy=policy,
        )
        # CPU idle: jump outer to capacity (user_max_outer=10)
        self.assertEqual(outer_delta, 5)
        apply_parallelism_deltas(
            state, outer_delta, inner_delta, now_ts=100.0, policy=policy,
        )
        self.assertEqual(state.current_outer, 10)
        self.assertGreaterEqual(state.current_inner, 2)

    def test_cpu_idle_raises_outer_to_capacity(self):
        from shared.search.parallel_config import (
            AdaptiveThrottlePolicy,
            apply_parallelism_deltas,
            recommend_parallelism_deltas,
        )

        policy = AdaptiveThrottlePolicy(
            sample_interval_s=0.0,
            decrease_cooldown_s=0.0,
            increase_cooldown_s=0.0,
            green_hold_samples=1,
            cpu_idle_outer_to_capacity=True,
            cpu_idle_min_inner=2,
        )
        # Balanced start 2x3; capacity with min_inner=2 is floor(7/2)=3
        state = self._state(outer=3, ram_limit=85.0, cpu_limit=85.0, inner=3, cpu_budget=7)
        state.current_outer = 2
        outer_delta, inner_delta = recommend_parallelism_deltas(
            state,
            ram_used_pct=78.0,  # 78/85 is about 0.92, so yellow
            cpu_used_pct=10.0,  # CPU green
            now_ts=10.0,
            policy=policy,
            cv_splits=3,
        )
        self.assertEqual(outer_delta, 1)
        self.assertIn('CPU idle', state.last_reason)
        apply_parallelism_deltas(
            state, outer_delta, inner_delta, now_ts=10.0, policy=policy, cv_splits=3,
        )
        self.assertEqual(state.current_outer, 3)
        self.assertGreaterEqual(state.current_inner, 2)

    def test_resolve_outer_capacity(self):
        from shared.search.parallel_config import resolve_outer_capacity

        self.assertEqual(
            resolve_outer_capacity(cpu_budget=7, n_combinations=88, ram_outer_cap=10),
            7,
        )
        self.assertEqual(
            resolve_outer_capacity(cpu_budget=7, n_combinations=88, ram_outer_cap=4),
            4,
        )
        # Keep min_inner=2: capacity floor(7/2)=3
        self.assertEqual(
            resolve_outer_capacity(
                cpu_budget=7, n_combinations=88, ram_outer_cap=10, min_inner=2,
            ),
            3,
        )
        self.assertEqual(
            resolve_outer_capacity(
                cpu_budget=20, n_combinations=100, ram_outer_cap=32, min_inner=2,
            ),
            10,
        )

    def test_recompute_inner_for_outer(self):
        from shared.search.parallel_config import recompute_inner_for_outer

        # With budget 20 and outer 5, inner is 4; product <= 20
        self.assertEqual(recompute_inner_for_outer(20, 5, cv_splits=5), 4)
        self.assertEqual(recompute_inner_for_outer(20, 10, cv_splits=5), 2)
        self.assertEqual(recompute_inner_for_outer(8, 8, cv_splits=5), 1)
        # After outer step down from 5 to 4 with budget 20, inner can rise
        self.assertEqual(recompute_inner_for_outer(20, 4, cv_splits=5), 5)


class TestBootstrapNJobs(unittest.TestCase):
    def test_no_explicit_budget_stays_sequential(self):
        from shared.search.parallel_config import bootstrap_n_jobs

        # Bare/test objects (n_jobs_inner never set) must not invent "-1 = all
        # cores" the way sklearn_search_n_jobs does for GridSearchCV's own fit.
        self.assertEqual(bootstrap_n_jobs(None), 1)
        self.assertEqual(bootstrap_n_jobs(None, None), 1)
        self.assertEqual(bootstrap_n_jobs(None, 1), 1)

    def test_concurrent_outer_combinations_use_own_inner_budget(self):
        from shared.search.parallel_config import bootstrap_n_jobs

        # With several combinations running, bootstrap uses its own combination's
        # inner workers (idle once its search is done), never more.
        self.assertEqual(bootstrap_n_jobs(4, 2), 4)
        self.assertEqual(bootstrap_n_jobs(4, 8), 4)
        self.assertEqual(bootstrap_n_jobs(16, 5), 8)  # capped at BOOTSTRAP_MAX_JOBS
        # No positive per-combination budget: stay sequential while others run.
        self.assertEqual(bootstrap_n_jobs(-1, 5), 1)

    def test_single_outer_combination_allows_parallel_bootstrap(self):
        from shared.search.parallel_config import bootstrap_n_jobs

        # n_jobs_outer is None (not computed) or 1 (one combination at a
        # time): the inner-fit cores are genuinely free once it's done.
        self.assertEqual(bootstrap_n_jobs(4, None), 4)
        self.assertEqual(bootstrap_n_jobs(4, 1), 4)

    def test_negative_n_jobs_inner_capped_not_all_cores(self):
        from shared.search.parallel_config import bootstrap_n_jobs, BOOTSTRAP_MAX_JOBS

        n_jobs = bootstrap_n_jobs(-1, 1)
        self.assertGreaterEqual(n_jobs, 1)
        self.assertLessEqual(n_jobs, BOOTSTRAP_MAX_JOBS)

    def test_n_jobs_inner_one_stays_sequential(self):
        from shared.search.parallel_config import bootstrap_n_jobs

        self.assertEqual(bootstrap_n_jobs(1, 1), 1)


if __name__ == "__main__":
    unittest.main()
