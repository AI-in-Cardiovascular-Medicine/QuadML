# -*- coding: utf-8 -*-
"""Helpers in shared.app.mac_modifications (Mac isolation hub)."""
from __future__ import annotations

import os
import struct
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QGroupBox, QHBoxLayout, QPushButton, QWidget

from shared.app.mac_modifications import (
    MAC_PYQT5_VERSION,
    MAC_REQUIREMENTS_FILENAME,
    WINDOWS_PYQT5_VERSION,
    detach_from_layout,
    harvest_buttons_from_temp_section,
    is_macos,
    assert_mac_app_arm64,
    assert_mac_requirements_file,
    mac_macho_cpu_types,
    mac_macho_header_missing_arm64,
    logs_dir_hint_for_messages,
    format_numbered_steps,
    MAC_GITHUB_ACTIONS_ARTIFACT,
    mac_actions_artifact_is_durable,
    mac_ci_actions_artifact_name,
    mac_ci_artifact_retention_note,
    mac_durable_distribution_channel,
    mac_end_user_unsigned_open_steps,
    mac_gh_release_upload_command,
    mac_local_pyinstaller_build_steps,
    mac_maintainer_ci_build_steps,
    mac_packaging_doc_bullets,
    mac_packaging_is_notarized,
    mac_packaging_is_supported,
    mac_packaging_overview,
    MAC_SURVSHAP_H11_FORCE_SERIAL,
    MAC_SYSTEM_RAM_GUARD_PCT,
    frozen_mac_survshap_force_serial,
    is_frozen_app_process,
    mac_adaptive_start_inner,
    mac_adaptive_start_outer,
    mac_adaptive_throttle_policy_kwargs,
    mac_attach_snapshot_monitor_extra_roots,
    mac_clamp_wave_outer,
    mac_cap_inner_jobs_for_plan,
    mac_cap_outer_jobs_for_plan,
    mac_discover_related_quadml_pids,
    mac_explicit_role_pool_size,
    mac_outer_cap_plan_note,
    mac_run_with_wave_sampler,
    mac_should_prime_adaptive_snapshot,
    mac_should_refresh_adaptive_during_wave,
    mac_wave_sample_interval_s,
    mac_defer_next_combo_reason,
    mac_defer_next_combo_sleep_s,
    mac_inner_cap_plan_note,
    mac_is_low_ram_machine,
    mac_is_mid_ram_machine,
    mac_max_inner_when_outer_one,
    mac_planning_ram_tier,
    mac_resource_soft_throttle_enabled,
    mac_ram_soft_pressure_high,
    mac_should_block_outer_increase,
    mac_should_defer_next_combo,
    mac_resource_soft_throttle_status,
    mac_scale_estimated_gb_per_outer,
    mac_should_shrink_inner_on_ram_red,
    mac_system_ram_guard_pct,
    mac_adaptive_cpu_ram_display,
    mac_effective_app_ram_pct,
    mac_effective_cpu_used_pct,
    mac_extend_related_processes,
    mac_memory_sampling_method,
    mac_process_memory_bytes,
    _mac_phys_footprint_bytes,
    _mac_phys_footprint_via_rusage,
    mac_readme_build_blurb,
    mac_readme_packaged_app_blurb,
    mac_readme_source_deps_note,
    mac_release_attach_steps,
    mac_survshap_effective_n_jobs,
    mac_survshap_h11_doc_bullets,
    mac_survshap_h11_status,
    should_force_survshap_serial_jobs,
    mac_pyqt5_requirement,
    mac_requirements_filename,
    mac_requirements_path,
    mac_source_install_pip_command,
    quadml_logs_dir,
    quadml_user_data_dir,
    park_widget,
    prepare_park_holder,
    show_when_parented,
    suppress_orphan_window,
)


def _app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_is_macos_matches_platform():
    assert is_macos() is (sys.platform == 'darwin')


def test_mac_pyqt_pin_constants():
    assert MAC_PYQT5_VERSION == '5.15.11'
    assert WINDOWS_PYQT5_VERSION == '5.15.9'
    assert mac_pyqt5_requirement() == 'PyQt5==5.15.11'
    assert mac_source_install_pip_command() == 'pip install -r requirements-mac.txt'
    assert mac_requirements_filename() == MAC_REQUIREMENTS_FILENAME == 'requirements-mac.txt'
    path = mac_requirements_path()
    assert path.endswith('requirements-mac.txt')
    assert os.path.isfile(path)
    text = open(path, encoding='utf-8').read()
    assert 'PyQt5==5.15.11' in text
    # Windows pin file must stay untouched.
    win_req = os.path.join(os.path.dirname(path), 'requirements.txt')
    win_text = open(win_req, encoding='utf-8').read()
    assert 'PyQt5==5.15.9' in win_text
    assert 'PyQt5==5.15.11' not in win_text
    assert assert_mac_requirements_file() == path


def test_mac_packaging_status_helpers():
    assert mac_packaging_is_supported() is True
    assert mac_packaging_is_notarized() is False
    overview = mac_packaging_overview()
    assert 'supported' in overview.lower()
    assert 'unsigned' in overview.lower()
    assert 'QuadML_mac.spec' in overview
    assert 'GitHub Releases' in overview
    bullets = mac_packaging_doc_bullets()
    assert any('Build macOS app' in b for b in bullets)
    assert any('unsigned' in b.lower() for b in bullets)
    assert any('GitHub Releases' in b for b in bullets)
    assert mac_actions_artifact_is_durable() is False
    assert mac_durable_distribution_channel() == 'GitHub Releases'
    assert '14' in mac_ci_artifact_retention_note()
    assert 'GitHub Releases' in mac_ci_artifact_retention_note()
    assert mac_ci_actions_artifact_name() == MAC_GITHUB_ACTIONS_ARTIFACT
    assert mac_ci_actions_artifact_name('20261028', 'abcdef1234567') == (
        f'{MAC_GITHUB_ACTIONS_ARTIFACT}-20261028-abcdef1'
    )
    assert 'gh release upload' in mac_gh_release_upload_command('v1.0.0')
    packaged = mac_readme_packaged_app_blurb()
    assert 'unsigned' in packaged.lower()
    assert 'workflow_dispatch' in packaged
    assert 'Build macOS app' in packaged
    assert 'automatic' not in packaged.lower() or 'not an automatic' in packaged.lower()
    build = mac_readme_build_blurb()
    assert 'manual' in build.lower()
    assert 'notarized' in build.lower() or 'not an automatic' in build.lower()
    assert 'requirements-mac.txt' in mac_readme_source_deps_note()
    release_steps = mac_release_attach_steps()
    assert len(release_steps) >= 4
    assert any('GitHub Release' in s for s in release_steps)
    assert any('Windows' in s for s in release_steps)
    ci_steps = mac_maintainer_ci_build_steps()
    assert len(ci_steps) >= 5
    assert any('Build macOS app' in s for s in ci_steps)
    assert any('Right-click' in s for s in ci_steps)
    assert '1.' in format_numbered_steps(ci_steps)
    assert any('Right-click' in s for s in mac_end_user_unsigned_open_steps())
    assert any('pyinstaller' in s for s in mac_local_pyinstaller_build_steps())
    assert any('Intel-only' in s for s in mac_maintainer_ci_build_steps())


def _macho_thin(magic: bytes, cpu_type: int, endian: str) -> bytes:
    return magic + struct.pack(endian + 'I', cpu_type) + b'\x00' * 16


def test_mac_macho_header_accepts_arm64_and_universal():
    arm64 = _macho_thin(b'\xcf\xfa\xed\xfe', 0x0100000C, '<')
    intel = _macho_thin(b'\xcf\xfa\xed\xfe', 0x01000007, '<')
    assert mac_macho_header_missing_arm64(arm64) is False
    assert mac_macho_header_missing_arm64(intel) is True
    assert mac_macho_header_missing_arm64(b'not a macho header!!!!') is False
    # Fat header: arm64 + x86_64. cputype is the first field of each fat_arch.
    fat = b'\xca\xfe\xba\xbe' + struct.pack('>I', 2)
    fat += struct.pack('>I', 0x0100000C) + b'\x00' * 16
    fat += struct.pack('>I', 0x01000007) + b'\x00' * 16
    cpus = mac_macho_cpu_types(fat)
    assert cpus is not None and 0x0100000C in cpus
    assert mac_macho_header_missing_arm64(fat) is False


def test_assert_mac_app_arm64_rejects_intel_slice(tmp_path):
    root = tmp_path / 'QuadML.app'
    macos = root / 'Contents' / 'MacOS'
    frameworks = root / 'Contents' / 'Frameworks'
    macos.mkdir(parents=True)
    frameworks.mkdir(parents=True)
    arm64 = _macho_thin(b'\xcf\xfa\xed\xfe', 0x0100000C, '<')
    intel = _macho_thin(b'\xcf\xfa\xed\xfe', 0x01000007, '<')
    (macos / 'QuadML').write_bytes(arm64)
    (macos / 'QuadML_Worker').write_bytes(arm64)
    (frameworks / 'libintel.so').write_bytes(intel)
    (frameworks / 'readme.txt').write_text('not macho', encoding='utf-8')
    try:
        assert_mac_app_arm64(str(root))
    except RuntimeError as exc:
        text = str(exc)
    else:
        raise AssertionError('Intel Mach-O was accepted')
    assert 'libintel.so' in text
    (frameworks / 'libintel.so').write_bytes(arm64)
    assert_mac_app_arm64(str(root)) is None


def test_mac_resource_soft_throttle_pass_through_on_windows(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_resource_soft_throttle_enabled() is False
    assert mac_scale_estimated_gb_per_outer(2.0) == 2.0
    assert mac_system_ram_guard_pct(90.0) == 90.0
    assert mac_adaptive_throttle_policy_kwargs() == {}
    assert mac_should_shrink_inner_on_ram_red(current_outer=1, min_outer=1) is False
    assert mac_should_block_outer_increase(ram_band='orange') is False
    assert mac_ram_soft_pressure_high(
        {'available': True, 'ram_used_pct': 95.0, 'app_ram_pct': 10.0}, 50.0,
    ) is False
    assert mac_cap_inner_jobs_for_plan(1, 8, ram_total_gb=16.0, ram_percent=50.0) == 8
    assert mac_cap_outer_jobs_for_plan(4, ram_total_gb=16.0, ram_percent=50.0) == 4
    assert mac_outer_cap_plan_note(4, 1) is None
    assert mac_explicit_role_pool_size(4, 1, ram_total_gb=16.0) == 4
    assert mac_should_prime_adaptive_snapshot() is False
    assert mac_should_refresh_adaptive_during_wave() is False
    assert mac_wave_sample_interval_s() == 0.0
    assert mac_discover_related_quadml_pids() == []
    assert mac_inner_cap_plan_note(1, 8, 8) is None
    assert mac_should_defer_next_combo(
        {'available': True, 'ram_used_pct': 95.0, 'app_ram_pct': 10.0}, 50.0,
    ) is False
    assert mac_defer_next_combo_sleep_s() == 0.0
    assert mac_adaptive_start_outer(4, adaptive_enabled=True) == 4
    assert mac_adaptive_start_inner(8, adaptive_enabled=True) == 8
    assert mac_clamp_wave_outer(
        4, {'available': True, 'ram_used_pct': 95.0, 'app_ram_pct': 10.0}, 50.0,
    ) == 4
    assert 'inactive' in mac_resource_soft_throttle_status().lower()


def test_mac_resource_soft_throttle_active_on_darwin(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_resource_soft_throttle_enabled() is True
    assert mac_scale_estimated_gb_per_outer(2.0) > 2.0
    assert mac_system_ram_guard_pct(90.0) == float(MAC_SYSTEM_RAM_GUARD_PCT)
    kw = mac_adaptive_throttle_policy_kwargs()
    assert kw.get('green_ratio') < 0.92
    # Slower recovery than stock Windows defaults.
    assert kw.get('increase_cooldown_s') == 90.0
    assert kw.get('green_hold_samples') == 4
    assert mac_should_shrink_inner_on_ram_red(current_outer=1, min_outer=1) is True
    assert mac_should_shrink_inner_on_ram_red(current_outer=4, min_outer=1) is False
    assert 'active' in mac_resource_soft_throttle_status().lower()


def test_mac_slower_recovery_kwargs_pass_through_on_windows(monkeypatch):
    """Windows default_adaptive_throttle_policy must not pick up Mac recovery."""
    from shared.search.parallel_config import default_adaptive_throttle_policy

    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_adaptive_throttle_policy_kwargs() == {}
    pol = default_adaptive_throttle_policy()
    assert pol.increase_cooldown_s == 60.0
    assert pol.green_hold_samples == 3

    monkeypatch.setattr(sys, 'platform', 'darwin')
    pol_mac = default_adaptive_throttle_policy()
    assert pol_mac.increase_cooldown_s == 90.0
    assert pol_mac.green_hold_samples == 4


def test_mac_should_defer_next_combo_on_darwin(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_defer_next_combo_sleep_s() > 0
    # System over Mac guard: defer.
    assert mac_should_defer_next_combo(
        {'available': True, 'ram_used_pct': 85.0, 'app_ram_pct': 10.0}, 50.0,
    ) is True
    # App over user budget orange band: defer.
    assert mac_should_defer_next_combo(
        {'available': True, 'ram_used_pct': 40.0, 'app_ram_pct': 55.0}, 50.0,
    ) is True
    # Comfortable headroom: do not defer.
    assert mac_should_defer_next_combo(
        {'available': True, 'ram_used_pct': 40.0, 'app_ram_pct': 20.0}, 50.0,
    ) is False
    reason = mac_defer_next_combo_reason(
        {'available': True, 'ram_used_pct': 85.0, 'app_ram_pct': 10.0}, 50.0,
    )
    assert reason and 'backpressure' in reason


def test_mac_defer_uses_shared_ram_pressure_helper(monkeypatch):
    """Defer and shared pressure helper must agree."""
    monkeypatch.setattr(sys, 'platform', 'darwin')
    hot = {'available': True, 'ram_used_pct': 85.0, 'app_ram_pct': 10.0}
    cool = {'available': True, 'ram_used_pct': 40.0, 'app_ram_pct': 20.0}
    assert mac_ram_soft_pressure_high(hot, 50.0) is True
    assert mac_should_defer_next_combo(hot, 50.0) is True
    assert mac_ram_soft_pressure_high(cool, 50.0) is False
    assert mac_should_defer_next_combo(cool, 50.0) is False
    # Outer block is band-based (yellow+); defer is snapshot orange+.
    assert mac_should_block_outer_increase(ram_band='yellow') is True
    assert mac_should_block_outer_increase(ram_band='green') is False


def test_mac_blocks_outer_increase_when_ram_not_green(monkeypatch):
    """Mac: no outer raise on yellow/orange/red. Windows: stock CPU-idle raise OK."""
    from shared.search.parallel_config import (
        AdaptiveThrottlePolicy,
        AdaptiveThrottleState,
        recommend_parallelism_deltas,
    )

    policy = AdaptiveThrottlePolicy(
        sample_interval_s=0.0,
        decrease_cooldown_s=0.0,
        increase_cooldown_s=0.0,
        green_hold_samples=1,
        red_hold_samples=1,
        cpu_idle_outer_to_capacity=True,
    )

    def _state(outer=1):
        return AdaptiveThrottleState(
            user_max_outer=4,
            current_outer=outer,
            current_inner=2,
            user_ram_limit_pct=50.0,
            user_cpu_limit_pct=50.0,
            cpu_budget=8,
        )

    # Windows: CPU idle + RAM yellow still allows outer raise (ram_band != red).
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_should_block_outer_increase(ram_band='yellow') is False
    assert mac_should_block_outer_increase(ram_band='orange') is False
    st = _state(1)
    # Force streaks as if CPU green / RAM not red for capacity jump.
    st.cpu_green_streak = 2
    st.ram_red_streak = 0
    # ram_used 40% of 50% budget gives ratio 0.8, typically yellow/green depending on bands
    # Use low CPU used% and mid RAM so CPU-idle path can fire on Windows.
    od, _ = recommend_parallelism_deltas(
        st, ram_used_pct=40.0, cpu_used_pct=5.0, policy=policy,
    )
    assert od > 0

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_should_block_outer_increase(ram_band='green') is False
    assert mac_should_block_outer_increase(ram_band='yellow') is True
    assert mac_should_block_outer_increase(ram_band='orange') is True
    assert mac_should_block_outer_increase(ram_band='red') is True
    st2 = _state(1)
    st2.cpu_green_streak = 2
    st2.ram_red_streak = 0
    # High RAM vs 50% budget puts RAM in the orange/red band, so Mac must not raise outer.
    od2, _ = recommend_parallelism_deltas(
        st2, ram_used_pct=55.0, cpu_used_pct=5.0, policy=policy,
    )
    assert od2 <= 0
    assert 'macOS hold outer' in str(st2.last_reason or '') or od2 == 0


def test_mac_planning_ram_tier_bands(monkeypatch):
    """Low/mid/high tiers on Mac only; returns None on Windows."""
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_planning_ram_tier(16.0) is None
    assert mac_is_low_ram_machine(16.0) is False
    assert mac_is_mid_ram_machine(24.0) is False

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_planning_ram_tier(16.0) == 'low'
    assert mac_planning_ram_tier(24.0) == 'mid'
    assert mac_planning_ram_tier(32.0) == 'mid'
    assert mac_planning_ram_tier(48.0) == 'high'
    assert mac_is_low_ram_machine(16.0) is True
    assert mac_is_mid_ram_machine(16.0) is False
    assert mac_is_mid_ram_machine(24.0) is True
    assert mac_is_mid_ram_machine(48.0) is False


def test_mac_planning_gb_scale_single_factor(monkeypatch):
    """One Darwin GB scale; machine size does not change the factor."""
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_scale_estimated_gb_per_outer(2.0, ram_total_gb=24.0) == 2.0

    monkeypatch.setattr(sys, 'platform', 'darwin')
    low = mac_scale_estimated_gb_per_outer(2.0, ram_total_gb=16.0)
    mid = mac_scale_estimated_gb_per_outer(2.0, ram_total_gb=24.0)
    high = mac_scale_estimated_gb_per_outer(2.0, ram_total_gb=48.0)
    assert low == mid == high
    assert abs(low / 2.0 - 2.2) < 1e-9


def test_mac_cap_inner_follows_user_ram_percent(monkeypatch):
    """Inner tightness from user RAM%, same on 16 GB and 48 GB Macs."""
    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_max_inner_when_outer_one(ram_total_gb=16.0, ram_percent=25.0) == 1
    assert mac_max_inner_when_outer_one(ram_total_gb=16.0, ram_percent=50.0) == 2
    assert mac_max_inner_when_outer_one(ram_total_gb=48.0, ram_percent=50.0) == 2
    assert mac_cap_inner_jobs_for_plan(1, 8, ram_total_gb=16.0, ram_percent=25.0) == 1
    assert mac_cap_inner_jobs_for_plan(1, 8, ram_total_gb=16.0, ram_percent=50.0) == 2
    assert mac_cap_inner_jobs_for_plan(1, 8, ram_total_gb=16.0, ram_percent=80.0) == 8
    assert mac_cap_inner_jobs_for_plan(1, 8, ram_total_gb=48.0, ram_percent=50.0) == 2
    # Mid RAM% caps leftover inner even when outer > 1 (2x4 becomes 2x2).
    assert mac_cap_inner_jobs_for_plan(2, 4, ram_total_gb=16.0, ram_percent=50.0) == 2
    assert mac_cap_inner_jobs_for_plan(2, 4, ram_total_gb=48.0, ram_percent=50.0) == 2
    note = mac_inner_cap_plan_note(1, 8, 2, ram_percent=50.0)
    assert note and 'user-budget' in note and 'RAM 50%' in note

    from shared.search.parallel_config import compute_parallel_jobs
    monkeypatch.setattr(
        'shared.app.mac_modifications.mac_detected_ram_total_gb', lambda: 16.0,
    )
    plan = compute_parallel_jobs(
        100, 50, cpu_count=8, ram_total_gb=16.0, n_combinations=20, cv_splits=3,
    )
    # 50% of 16 GB: outer from budget / estimate (not forced to 1); inner <= 2.
    assert plan['n_jobs_outer'] == 2
    assert plan['n_jobs_inner'] == 2
    assert any('user-budget' in n for n in plan.get('notes') or [])
    same_sliders = compute_parallel_jobs(
        100, 50, cpu_count=8, ram_total_gb=48.0, n_combinations=20, cv_splits=3,
    )
    assert same_sliders['n_jobs_outer'] == plan['n_jobs_outer']
    assert same_sliders['n_jobs_inner'] == plan['n_jobs_inner']
    high_ram_pct = compute_parallel_jobs(
        100, 80, cpu_count=8, ram_total_gb=16.0, n_combinations=20, cv_splits=3,
    )
    assert high_ram_pct['n_jobs_outer'] == 2
    assert high_ram_pct['n_jobs_inner'] == 4


def test_mac_cap_inner_pass_through_on_windows(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_cap_inner_jobs_for_plan(2, 4, ram_total_gb=16.0, ram_percent=50.0) == 4
    assert mac_inner_cap_plan_note(2, 4, 2, ram_percent=50.0) is None


def test_mac_cap_outer_jobs_is_pass_through(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_cap_outer_jobs_for_plan(3, ram_total_gb=16.0) == 3
    assert mac_outer_cap_plan_note(3, 1, ram_total_gb=16.0) is None

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_cap_outer_jobs_for_plan(3, ram_total_gb=16.0) == 3
    assert mac_cap_outer_jobs_for_plan(3, ram_total_gb=24.0) == 3
    assert mac_cap_outer_jobs_for_plan(3, ram_total_gb=48.0) == 3
    assert mac_outer_cap_plan_note(3, 1, ram_total_gb=16.0) is None


def test_mac_adaptive_first_wave_starts_at_one(monkeypatch):
    """Mac Adaptive starts 1x1; sliders still set capacity. Windows unchanged."""
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_adaptive_start_outer(4, adaptive_enabled=True) == 4
    assert mac_adaptive_start_inner(8, adaptive_enabled=True) == 8

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_adaptive_start_outer(4, adaptive_enabled=True) == 1
    assert mac_adaptive_start_inner(8, adaptive_enabled=True) == 1
    assert mac_adaptive_start_outer(4, adaptive_enabled=False) == 4
    assert mac_adaptive_start_inner(8, adaptive_enabled=False) == 8


def test_mac_clamp_wave_outer_on_live_pressure(monkeypatch):
    hot = {'available': True, 'ram_used_pct': 95.0, 'app_ram_pct': 60.0}
    cool = {'available': True, 'ram_used_pct': 40.0, 'app_ram_pct': 10.0}

    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_clamp_wave_outer(3, hot, 50.0) == 3

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_clamp_wave_outer(3, hot, 50.0) == 1
    assert mac_clamp_wave_outer(3, cool, 50.0) == 3


def test_mac_explicit_role_pool_size_follows_current_outer(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_explicit_role_pool_size(4, 1, ram_total_gb=16.0) == 4

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_explicit_role_pool_size(4, 1, ram_total_gb=16.0) == 1
    assert mac_explicit_role_pool_size(4, 2, ram_total_gb=24.0) == 2
    assert mac_explicit_role_pool_size(4, 1, ram_total_gb=48.0) == 1
    assert mac_explicit_role_pool_size(4, 4, ram_total_gb=48.0) == 4


def test_mac_wave_sampler_and_prime_flags(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_should_prime_adaptive_snapshot() is False
    assert mac_should_refresh_adaptive_during_wave() is False
    assert mac_wave_sample_interval_s() == 0.0
    calls = []
    out = mac_run_with_wave_sampler(lambda: calls.append('s'), lambda: 42)
    assert out == 42
    assert calls == []

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_should_prime_adaptive_snapshot() is True
    assert mac_should_refresh_adaptive_during_wave() is True
    assert mac_wave_sample_interval_s() > 0
    calls.clear()
    out = mac_run_with_wave_sampler(lambda: calls.append('s'), lambda: 7)
    assert out == 7
    assert 's' in calls


def test_mac_attach_snapshot_monitor_extra_roots_noop_on_windows(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')

    class _Mon:
        def __init__(self):
            self._root_pid = 1
            self.extra = []

        def get_extra_root_pids(self):
            return list(self.extra)

        def set_extra_root_pids(self, pids):
            self.extra = list(pids)

    mon = _Mon()
    mac_attach_snapshot_monitor_extra_roots(mon)
    assert mon.extra == []
    assert mac_discover_related_quadml_pids(root_pid=1) == []


def test_mac_process_memory_bytes_pass_through_rss_on_windows(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')

    class _Proc:
        pid = os.getpid()

        def memory_info(self):
            return type('M', (), {'rss': 12345678})()

        def memory_full_info(self):
            raise AssertionError('Windows path must not need memory_full_info')

    assert mac_memory_sampling_method() == 'rss'
    assert _mac_phys_footprint_via_rusage(os.getpid()) is None
    assert _mac_phys_footprint_bytes(os.getpid()) is None
    assert mac_process_memory_bytes(_Proc()) == 12345678
    related = {1: object()}
    before = dict(related)
    mac_extend_related_processes(
        related, root_pid=1, root_exe=None, root_create_time=None, extra_root_pids=None,
    )
    assert related == before


def test_mac_process_memory_prefers_rusage_footprint_on_darwin(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_memory_sampling_method() == 'phys_footprint_rusage'

    class _Proc:
        pid = 4242

        def memory_info(self):
            return type('M', (), {'rss': 111})()

        def memory_full_info(self):
            return type('M', (), {'uss': 222})()

    monkeypatch.setattr(
        'shared.app.mac_modifications._mac_phys_footprint_via_rusage',
        lambda pid: 999000000 if int(pid) == 4242 else None,
    )
    monkeypatch.setattr(
        'shared.app.mac_modifications._mac_phys_footprint_via_task_info',
        lambda pid: (_ for _ in ()).throw(AssertionError('rusage should win')),
    )
    assert mac_process_memory_bytes(_Proc()) == 999000000

    monkeypatch.setattr(
        'shared.app.mac_modifications._mac_phys_footprint_via_rusage',
        lambda pid: None,
    )
    monkeypatch.setattr(
        'shared.app.mac_modifications._mac_phys_footprint_via_task_info',
        lambda pid: None,
    )
    assert mac_process_memory_bytes(_Proc()) == 222


def test_mac_process_memory_max_of_footprint_and_rss_on_darwin(monkeypatch):
    """If footprint under-reports, RSS must still surface real pressure."""
    monkeypatch.setattr(sys, 'platform', 'darwin')

    class _Proc:
        pid = 4242

        def memory_info(self):
            return type('M', (), {'rss': 5_000_000_000})()

        def memory_full_info(self):
            return type('M', (), {'uss': 1})()

    monkeypatch.setattr(
        'shared.app.mac_modifications._mac_phys_footprint_via_rusage',
        lambda pid: 1024,
    )
    monkeypatch.setattr(
        'shared.app.mac_modifications._mac_phys_footprint_via_task_info',
        lambda pid: None,
    )
    assert mac_process_memory_bytes(_Proc()) == 5_000_000_000


def test_mac_effective_app_ram_pct_false_zero_on_darwin_only(monkeypatch):
    """Mac: 0.0 app RAM% means missing. Windows: 0.0 kept so stock throttle unchanged."""
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_effective_app_ram_pct(0.0, 70.0) == 0.0
    assert mac_effective_app_ram_pct(12.5, 70.0) == 12.5

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_effective_app_ram_pct(0.0, 70.0) is None
    assert mac_effective_app_ram_pct(0.05, 70.0) is None
    assert mac_effective_app_ram_pct(12.5, 70.0) == 12.5

    from shared.search.parallel_config import throttle_ram_used_pct
    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert throttle_ram_used_pct(
        {'ram_used_pct': 70.0, 'app_ram_pct': 0.0}, 50.0,
    ) == 70.0
    assert mac_should_defer_next_combo(
        {'available': True, 'ram_used_pct': 70.0, 'app_ram_pct': 0.0}, 50.0,
    ) is True

    monkeypatch.setattr(sys, 'platform', 'win32')
    assert throttle_ram_used_pct(
        {'ram_used_pct': 70.0, 'app_ram_pct': 0.0}, 50.0,
    ) == 0.0
    assert mac_should_defer_next_combo(
        {'available': True, 'ram_used_pct': 70.0, 'app_ram_pct': 0.0}, 50.0,
    ) is False


def test_mac_effective_cpu_used_pct_darwin_prefers_max(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_effective_cpu_used_pct(12.0, 80.0) == 12.0  # system only

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_effective_cpu_used_pct(12.0, 80.0) == 80.0
    assert mac_effective_cpu_used_pct(0.0, 55.0) == 55.0
    assert mac_effective_cpu_used_pct(40.0, 0.0) == 40.0
    assert mac_effective_cpu_used_pct(0.0, 0.0) == 0.0


def test_mac_adaptive_cpu_ram_display_unavailable_on_darwin_only(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert mac_adaptive_cpu_ram_display(0.0, 0.0) is None

    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_adaptive_cpu_ram_display(0.0, 0.0) == (
        'CPU unavailable · RAM unavailable'
    )
    assert mac_adaptive_cpu_ram_display(1.02, 0.80) == 'CPU 1.02 · RAM 0.80'

    from shared.search.search_progress import format_progress_status_text
    text = format_progress_status_text({
        'adaptive_outer_current': 2,
        'adaptive_outer_target': 2,
        'adaptive_inner_current': 4,
        'adaptive_last_action': 'hold',
        'adaptive_ram_ratio': 0.0,
        'adaptive_cpu_ratio': 0.0,
    })
    assert 'CPU unavailable · RAM unavailable' in text
    assert 'CPU 0.00' not in text


def test_mac_extend_related_attaches_parent_siblings_on_darwin(monkeypatch):
    """Search-side Mac snapshots should see GUI-sibling workers."""
    monkeypatch.setattr(sys, 'platform', 'darwin')

    class _FakeProc:
        def __init__(self, pid, ppid, name='QuadML', create_time=100.0, exe='/App/QuadML'):
            self.pid = pid
            self._ppid = ppid
            self._name = name
            self._ct = create_time
            self._exe = exe

        def ppid(self):
            return self._ppid

        def name(self):
            return self._name

        def create_time(self):
            return self._ct

        def exe(self):
            return self._exe

        def environ(self):
            return {'QUADML_ROLE': 'worker'} if self.pid == 30 else {}

        def cmdline(self):
            return [self._exe]

        def children(self, recursive=False):
            if self.pid == 10:  # GUI parent
                kids = [_FakeProc(20, 10), _FakeProc(30, 10)]
                return kids
            return []

    class _Psutil:
        class NoSuchProcess(Exception):
            pass

        class AccessDenied(Exception):
            pass

        @staticmethod
        def Process(pid):
            table = {
                10: _FakeProc(10, 1, name='QuadML', create_time=90.0),
                20: _FakeProc(20, 10, name='QuadML', create_time=100.0),
                30: _FakeProc(30, 10, name='QuadML', create_time=101.0),
            }
            if int(pid) not in table:
                raise _Psutil.NoSuchProcess()
            return table[int(pid)]

        @staticmethod
        def process_iter(attrs):
            return iter([])

    monkeypatch.setitem(__import__('sys').modules, 'psutil', _Psutil)
    # Force re-import path used inside helper: it does `import psutil` locally.
    related = {20: _FakeProc(20, 10)}
    mac_extend_related_processes(
        related,
        root_pid=20,
        root_exe='/App/QuadML',
        root_create_time=100.0,
        extra_root_pids=None,
    )
    assert 30 in related


def test_mac_ram_red_eases_inner_when_outer_at_floor(monkeypatch):
    """Mac-only: RAM red + outer=1 shrinks inner. Windows path stays outer-only."""
    from shared.search.parallel_config import (
        AdaptiveThrottlePolicy,
        AdaptiveThrottleState,
        recommend_parallelism_deltas,
    )

    policy = AdaptiveThrottlePolicy(
        sample_interval_s=0.0,
        decrease_cooldown_s=0.0,
        red_hold_samples=1,
    )
    state = AdaptiveThrottleState(
        user_max_outer=1,
        current_outer=1,
        user_ram_limit_pct=50.0,
        user_cpu_limit_pct=90.0,
        cpu_budget=8,
        current_inner=4,
    )
    monkeypatch.setattr(sys, 'platform', 'win32')
    _o, inner_win = recommend_parallelism_deltas(
        state,
        ram_used_pct=60.0,
        cpu_used_pct=20.0,
        now_ts=10.0,
        policy=policy,
    )
    assert inner_win == 0

    state2 = AdaptiveThrottleState(
        user_max_outer=1,
        current_outer=1,
        user_ram_limit_pct=50.0,
        user_cpu_limit_pct=90.0,
        cpu_budget=8,
        current_inner=4,
    )
    monkeypatch.setattr(sys, 'platform', 'darwin')
    _o2, inner_mac = recommend_parallelism_deltas(
        state2,
        ram_used_pct=60.0,
        cpu_used_pct=20.0,
        now_ts=10.0,
        policy=policy,
    )
    assert inner_mac == -1


def test_mac_orange_ram_eases_inner_at_outer_floor(monkeypatch):
    """Mac orange (not only red) + outer=1 shrinks inner."""
    from shared.search.parallel_config import (
        AdaptiveThrottlePolicy,
        AdaptiveThrottleState,
        recommend_parallelism_deltas,
    )

    # Bands: green <0.85, yellow <0.92, orange <0.98, else red; match Mac kwargs.
    policy = AdaptiveThrottlePolicy(
        sample_interval_s=0.0,
        decrease_cooldown_s=0.0,
        increase_cooldown_s=0.0,
        green_hold_samples=1,
        red_hold_samples=1,
        green_ratio=0.85,
        yellow_ratio=0.92,
        orange_ratio=0.98,
    )
    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert mac_should_shrink_inner_on_ram_red(
        current_outer=1, min_outer=1, ram_band='orange',
    ) is True
    assert mac_should_shrink_inner_on_ram_red(
        current_outer=2, min_outer=1, ram_band='orange',
    ) is False

    state = AdaptiveThrottleState(
        user_max_outer=1,
        current_outer=1,
        user_ram_limit_pct=50.0,
        user_cpu_limit_pct=90.0,
        cpu_budget=8,
        current_inner=4,
    )
    # ratio = 47/50 = 0.94 is orange with Mac-like bands.
    _o, inner = recommend_parallelism_deltas(
        state,
        ram_used_pct=47.0,
        cpu_used_pct=20.0,
        now_ts=10.0,
        policy=policy,
    )
    assert inner == -1

    monkeypatch.setattr(sys, 'platform', 'win32')
    state_w = AdaptiveThrottleState(
        user_max_outer=1,
        current_outer=1,
        user_ram_limit_pct=50.0,
        user_cpu_limit_pct=90.0,
        cpu_budget=8,
        current_inner=4,
    )
    _ow, inner_w = recommend_parallelism_deltas(
        state_w,
        ram_used_pct=47.0,
        cpu_used_pct=20.0,
        now_ts=10.0,
        policy=policy,
    )
    # Windows must not Mac-shrink on orange RAM (may still +1 on CPU green).
    assert inner_w >= 0
    assert 'ease inner' not in str(state_w.last_reason or '')


def test_survshap_h11_helpers_serial_only_frozen_mac(monkeypatch):
    assert MAC_SURVSHAP_H11_FORCE_SERIAL is True
    assert 'H11' in mac_survshap_h11_status()
    assert any('serially' in b.lower() or 'n_jobs=1' in b for b in mac_survshap_h11_doc_bullets())
    # Source / non-frozen: never force serial via hub (Windows CI runs here).
    monkeypatch.delattr(sys, 'frozen', raising=False)
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert is_frozen_app_process() is False
    assert frozen_mac_survshap_force_serial() is False
    assert should_force_survshap_serial_jobs() is False
    assert mac_survshap_effective_n_jobs(6) == 6
    # Frozen Windows: SurvSHAP is still not forced serial by the Mac helper.
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert should_force_survshap_serial_jobs() is False
    assert mac_survshap_effective_n_jobs(6) == 6
    # Frozen Linux: unchanged.
    monkeypatch.setattr(sys, 'platform', 'linux')
    assert should_force_survshap_serial_jobs() is False
    assert mac_survshap_effective_n_jobs(4) == 4
    # Frozen Darwin: SurvSHAP forced serial (n_jobs=1).
    monkeypatch.setattr(sys, 'platform', 'darwin')
    assert is_macos() is True
    assert should_force_survshap_serial_jobs() is True
    assert mac_survshap_effective_n_jobs(6) == 1


def test_quadml_logs_dir_uses_app_paths():
    data = quadml_user_data_dir()
    logs = quadml_logs_dir()
    assert logs == os.path.join(data, 'logs')
    assert os.path.isdir(logs)
    hint = logs_dir_hint_for_messages()
    if is_macos():
        assert 'Application Support' in hint
        assert 'LOCALAPPDATA' not in hint
    else:
        assert 'LOCALAPPDATA' in hint


def test_suppress_orphan_window_hides_and_flags():
    _app()
    w = QWidget()
    suppress_orphan_window(w)
    assert w.isHidden()
    # WA_DontShowOnScreen is Mac-only; Windows/Linux only hide.
    if is_macos():
        assert w.testAttribute(Qt.WA_DontShowOnScreen)


def test_show_when_parented_skips_orphan():
    _app()
    orphan = QWidget()
    orphan.hide()
    show_when_parented(orphan)
    assert orphan.isHidden()

    parent = QWidget()
    child = QWidget(parent)
    child.hide()
    show_when_parented(child)
    assert not child.isHidden()


def test_harvest_buttons_from_temp_section():
    _app()
    section = QGroupBox('temp')
    layout = QHBoxLayout(section)
    b1 = QPushButton('A')
    b2 = QPushButton('B')
    layout.addWidget(b1)
    layout.addWidget(b2)
    buttons = harvest_buttons_from_temp_section(section, QPushButton)
    assert buttons == [b1, b2]
    assert all(btn.isHidden() for btn in buttons)


def test_park_widget_moves_under_holder():
    _app()
    page = QWidget()
    holder = QWidget(page)
    prepare_park_holder(holder)
    child = QPushButton('x', page)
    park_widget(child, holder)
    assert child.parent() is holder
    assert child.isHidden()
    assert holder.testAttribute(Qt.WA_DontShowOnScreen)
