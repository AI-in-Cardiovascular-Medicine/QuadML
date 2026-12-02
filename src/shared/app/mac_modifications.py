# -*- coding: utf-8 -*-
"""
macOS modification hub for QuadML.

Mac-specific helpers live here only; other modules import and call them instead
of copying Darwin or window-flash logic into main_window or the shared panels.
Windows and Linux packaging is not changed from here. Mac-only measures such as
``WA_DontShowOnScreen`` on temporary or parked widgets run only when
``is_macos()`` is True. The parent-guarded show/setVisible helpers behave like
plain ``show()`` / ``setVisible()`` on every OS when the widget has a parent.
"""
from __future__ import annotations

import os
import struct
import sys
import threading
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# macOS dependency pins (Windows keeps requirements.txt with PyQt5==5.15.9)
# ---------------------------------------------------------------------------
# PyQt5 5.15.9 has no macOS arm64 wheel (sdist needs qmake). 5.15.11 does.
MAC_PYQT5_VERSION = '5.15.11'
WINDOWS_PYQT5_VERSION = '5.15.9'  # documented only; do not change requirements.txt here
MAC_REQUIREMENTS_FILENAME = 'requirements-mac.txt'

# ---------------------------------------------------------------------------
# macOS packaging status (docs and CI wording only)
# ---------------------------------------------------------------------------
# Windows remains the Inno/.exe primary installer. Mac is a supported packaged
# path via CI ``QuadML.app`` (Apple Silicon). Builds are still unsigned until
# codesign/notarization is added.
MAC_CI_WORKFLOW_NAME = 'Build macOS app'
MAC_GITHUB_ACTIONS_ARTIFACT = 'QuadML-macOS-app'
MAC_APP_ZIP_BASENAME = 'QuadML-macOS.app.zip'
MAC_PYINSTALLER_SPEC = 'QuadML_mac.spec'
MAC_PYINSTALLER_SPEC_RELPATH = 'src/QuadML_mac.spec'
# Actions artifacts expire; durable Mac distribution is GitHub Releases.
MAC_ACTIONS_ARTIFACT_RETENTION_DAYS = 14
MAC_DURABLE_DISTRIBUTION_CHANNEL = 'GitHub Releases'

# ---------------------------------------------------------------------------
# SurvSHAP: run serially in frozen macOS builds
# ---------------------------------------------------------------------------
# Spawn path (works on Windows, unverified in parallel on Mac):
#   configure_frozen_survshap_loky_executable points loky at sys.executable
#   (QuadML, not Worker), quadml_entry detects the loky helper argv
#   (win32 fork / popen_loky_posix / -c), sets MPLBACKEND=Agg before Qt, and
#   worker_main runs the POSIX/win32 loky child.
# Until loky parallel is proven stable in a frozen Mac .app, force n_jobs=1 on
# frozen Darwin only. Source Mac, Windows and Linux stay parallel.
MAC_SURVSHAP_H11_FORCE_SERIAL = True
MAC_SURVSHAP_H11_ID = 'H11'

# ---------------------------------------------------------------------------
# Soft Resource Usage / adaptive throttle (Mac only)
# ---------------------------------------------------------------------------
# As on Windows, the user's CPU%/RAM% plans concurrency and the adaptive
# throttle eases load without killing a running combination. Machine size is
# only used to turn those sliders into a GB/core budget, not to force 1x1 on
# small machines.
MAC_LOW_RAM_TOTAL_GB = 16.0  # RAM tier helpers only, not a planning switch
MAC_MID_RAM_TOTAL_GB = 32.0  # RAM tier helpers only, not a planning switch
# One Darwin scale on the Windows GB-per-combo estimate (user RAM% then
# decides how many combos fit). Frozen QuadML workers are larger than the
# Windows default of about 1.5 GB; do not vary this by machine RAM size.
MAC_PLANNING_GB_PER_OUTER_SCALE = 2.2
# User RAM% bands for the Mac inner cap (Windows gives inner all leftover cores).
MAC_USER_RAM_INNER_LOW_PCT = 40.0
MAC_USER_RAM_INNER_HIGH_PCT = 75.0
MAC_SYSTEM_RAM_GUARD_PCT = 80.0  # Windows shared default remains 90 in parallel_config
MAC_THROTTLE_GREEN_RATIO = 0.85
MAC_THROTTLE_YELLOW_RATIO = 0.92
MAC_THROTTLE_ORANGE_RATIO = 0.98
MAC_THROTTLE_SAMPLE_INTERVAL_S = 3.0
MAC_THROTTLE_DECREASE_COOLDOWN_S = 8.0
# Recover more slowly than Windows after RAM pressure eases.
# Stock AdaptiveThrottlePolicy uses increase_cooldown_s=60, green_hold_samples=3.
MAC_THROTTLE_INCREASE_COOLDOWN_S = 90.0
MAC_THROTTLE_GREEN_HOLD_SAMPLES = 4
# Between-wave backpressure: wait instead of starting another combo while red.
MAC_DEFER_NEXT_COMBO_SLEEP_S = 5.0
# Adaptive refresh during a wave (macOS only).
MAC_WAVE_SAMPLE_INTERVAL_S = 4.0


def is_macos() -> bool:
    """True when running on macOS (Darwin)."""
    return sys.platform == 'darwin'


def mac_packaging_is_supported() -> bool:
    """True: Mac ``.app`` via CI / ``QuadML_mac.spec`` is a supported path."""
    return True


def mac_packaging_is_notarized() -> bool:
    """False until Apple codesign and notarization are added."""
    return False


def mac_packaging_overview() -> str:
    """
    Short maintainer summary for docs / CI logs (Mac packaging only).

    Does not describe Windows Inno or Linux packaging.
    """
    signed = 'notarized' if mac_packaging_is_notarized() else 'unsigned'
    return (
        f'macOS packaged build: supported ({signed} .app). '
        f'Workflow "{MAC_CI_WORKFLOW_NAME}"; spec {MAC_PYINSTALLER_SPEC}; '
        f'deps {MAC_REQUIREMENTS_FILENAME}; artifact {MAC_GITHUB_ACTIONS_ARTIFACT} '
        f'({MAC_APP_ZIP_BASENAME}, {MAC_ACTIONS_ARTIFACT_RETENTION_DAYS}-day retention). '
        f'Durable channel: {MAC_DURABLE_DISTRIBUTION_CHANNEL} '
        f'(attach `{MAC_APP_ZIP_BASENAME}`). Windows/Linux freeze paths are separate.'
    )


def mac_packaging_doc_bullets() -> list:
    """Bullet lines for getting-started Mac packaging sections."""
    return [
        f'Spec: `{MAC_PYINSTALLER_SPEC_RELPATH}`',
        f'Deps: committed `{MAC_REQUIREMENTS_FILENAME}` (PyQt5=={MAC_PYQT5_VERSION})',
        f'CI: GitHub Actions workflow **{MAC_CI_WORKFLOW_NAME}** '
        f'(`workflow_dispatch`, Apple Silicon / macos-14, arm64-only binaries)',
        f'Artifact name: **{MAC_GITHUB_ACTIONS_ARTIFACT}**[-date-sha] → '
        f'`{MAC_APP_ZIP_BASENAME}` '
        f'({MAC_ACTIONS_ARTIFACT_RETENTION_DAYS}-day Actions retention)',
        f'Durable distribution: attach `{MAC_APP_ZIP_BASENAME}` to '
        f'**{MAC_DURABLE_DISTRIBUTION_CHANNEL}** (not Actions alone)',
        'Status: supported packaged path; currently **unsigned** (Gatekeeper: Right-click → Open)',
        'Windows Inno / `.exe` packaging is unchanged and remains the Setup installer path',
    ]


def mac_actions_artifact_is_durable() -> bool:
    """False: Actions artifacts expire; use GitHub Releases for lasting Mac zips."""
    return False


def mac_durable_distribution_channel() -> str:
    """Human label for the lasting Mac distribution channel."""
    return MAC_DURABLE_DISTRIBUTION_CHANNEL


def mac_ci_artifact_retention_note() -> str:
    """
    Reminder for Mac CI logs / workflow comments.

    Actions retention stays short for smoke builds; Releases is durable.
    """
    return (
        f'Actions artifact retention: {MAC_ACTIONS_ARTIFACT_RETENTION_DAYS} days '
        f'(manual smoke only). Durable path: attach `{MAC_APP_ZIP_BASENAME}` to '
        f'{MAC_DURABLE_DISTRIBUTION_CHANNEL} (mac_release_attach_steps). '
        'Windows/Linux freeze workflows are unchanged.'
    )


def mac_ci_actions_artifact_name(
    utc_date: Optional[str] = None,
    git_sha: Optional[str] = None,
) -> str:
    """
    GitHub Actions ``upload-artifact`` name for the Mac zip.

    Base prefix is ``MAC_GITHUB_ACTIONS_ARTIFACT``. When ``utc_date``
    (``YYYYMMDD``) and/or ``git_sha`` are provided, appends them for clarity
    (e.g. ``QuadML-macOS-app-20261028-a1b2c3d``). The zip *file* inside stays
    ``MAC_APP_ZIP_BASENAME`` for stable Release attaches.
    """
    parts = [MAC_GITHUB_ACTIONS_ARTIFACT]
    date = (utc_date or '').strip()
    if date:
        parts.append(date)
    sha = (git_sha or '').strip()
    if sha:
        parts.append(sha[:7])
    return '-'.join(parts)


def mac_gh_release_upload_command(tag: str = 'vX.Y.Z', zip_path: str = None) -> str:
    """
    Example ``gh`` CLI to attach the Mac zip to an existing GitHub Release.

    Does not run the command; for docs / CI reminders only. Does not upload
    Windows Setup assets (leave those on the existing Windows release process).
    """
    path = zip_path or MAC_APP_ZIP_BASENAME
    return f'gh release upload {tag} {path} --clobber'


def mac_readme_packaged_app_blurb() -> str:
    """
    README Option 1 wording for the Mac packaged path (not Windows Setup).

    Avoids implying automatic or notarized Mac Releases.
    """
    signed = 'notarized' if mac_packaging_is_notarized() else 'unsigned'
    return (
        f'**macOS (Apple Silicon):** `{MAC_APP_ZIP_BASENAME}` on '
        f'[{MAC_DURABLE_DISTRIBUTION_CHANNEL}]'
        '(https://github.com/AI-in-Cardiovascular-Medicine/QuadML/releases) '
        f'when a maintainer attaches the CI zip. The build is currently '
        f'**{signed}** (first open: Right-click → Open). '
        f'Short-lived smoke builds: Actions → **{MAC_CI_WORKFLOW_NAME}** '
        f'(`workflow_dispatch` only — not an automatic signed release).'
    )


def mac_readme_build_blurb() -> str:
    """README / maintainer blurb for how the Mac ``.app`` is produced."""
    return (
        f'macOS: `pyinstaller {MAC_PYINSTALLER_SPEC_RELPATH}` (or CI). '
        f'GitHub Actions workflow **{MAC_CI_WORKFLOW_NAME}** is '
        f'**manual** (`workflow_dispatch` on Apple Silicon). '
        f'Artifact `{MAC_APP_ZIP_BASENAME}` is for smoke / Release attach; '
        f'it is not an automatic notarized Mac release. '
        f'See `docs/getting-started/04-macos-notes.md`.'
    )


def mac_readme_source_deps_note() -> str:
    """README note: Mac source installs use ``requirements-mac.txt``."""
    return (
        f'On **macOS**, install with `{mac_source_install_pip_command()}` '
        f'(PyQt5=={MAC_PYQT5_VERSION}). Do not use Windows `requirements.txt` '
        f'alone on Apple Silicon.'
    )


def is_frozen_app_process() -> bool:
    """True when running under PyInstaller (``sys.frozen``)."""
    return bool(getattr(sys, 'frozen', False))


def frozen_mac_survshap_force_serial() -> bool:
    """
    True when SurvSHAP must run with ``n_jobs=1``.

    Only frozen macOS while ``MAC_SURVSHAP_H11_FORCE_SERIAL`` is True.
    """
    if not MAC_SURVSHAP_H11_FORCE_SERIAL:
        return False
    return is_frozen_app_process() and is_macos()


def should_force_survshap_serial_jobs() -> bool:
    """Call-site alias for ``frozen_mac_survshap_force_serial()``."""
    return frozen_mac_survshap_force_serial()


def mac_survshap_effective_n_jobs(requested: int) -> int:
    """
    Return SurvSHAP Parallel ``n_jobs`` after the frozen Mac serial rule.

    Returns ``1`` on frozen macOS; otherwise ``max(1, int(requested))``.
    """
    n = max(1, int(requested))
    if should_force_survshap_serial_jobs():
        return 1
    return n


def mac_survshap_h11_status() -> str:
    """Short status string for docs / logs (Mac SurvSHAP serial rule only)."""
    if not MAC_SURVSHAP_H11_FORCE_SERIAL:
        return (
            f'SurvSHAP {MAC_SURVSHAP_H11_ID}: frozen-mac serial override off '
            '(parallel allowed when caller requests it).'
        )
    return (
        f'SurvSHAP {MAC_SURVSHAP_H11_ID}: frozen macOS forces n_jobs=1 '
        '(loky parallel not verified on Darwin .app). '
        'Windows/Linux frozen and source installs keep parallel SurvSHAP. '
        'Spawn path: QuadML binary + popen_loky_posix / Agg (not QuadML_Worker).'
    )


def mac_survshap_h11_doc_bullets() -> list:
    """Bullet lines for macOS notes about serial SurvSHAP."""
    return [
        f'Policy id: **{MAC_SURVSHAP_H11_ID}** (helpers in `shared.app.mac_modifications`)',
        'Frozen **macOS** `.app`: SurvSHAP Compute runs **serially** (`n_jobs=1`) '
        'until loky workers are verified on Darwin',
        'Source Mac / Windows / Linux: unchanged parallel SurvSHAP (existing loky setup)',
        'Frozen SurvSHAP workers relaunch the **GUI binary** (`QuadML`), not '
        '`QuadML_Worker` (same design as Windows)',
        'Expect slower SurvSHAP on packaged Mac while H11 serial policy remains on',
    ]


def mac_resource_soft_throttle_enabled() -> bool:
    """True only on macOS; Windows/Linux keep the stock adaptive throttle."""
    return is_macos()


def mac_detected_ram_total_gb() -> Optional[float]:
    """Best-effort physical RAM (GB) for Mac planning bias; None if unknown."""
    try:
        import psutil
        return float(psutil.virtual_memory().total) / float(1024 ** 3)
    except Exception:
        return None


def mac_is_low_ram_machine(ram_total_gb: Optional[float] = None) -> bool:
    """
    True on macOS when total RAM is at or below ``MAC_LOW_RAM_TOTAL_GB``.

    Always False on Windows/Linux so callers can branch without platform checks.
    """
    if not is_macos():
        return False
    total = ram_total_gb if ram_total_gb is not None else mac_detected_ram_total_gb()
    if total is None:
        return False
    return float(total) <= float(MAC_LOW_RAM_TOTAL_GB)


def mac_is_mid_ram_machine(ram_total_gb: Optional[float] = None) -> bool:
    """
    True on macOS when total RAM is above low and at or below ``MAC_MID_RAM_TOTAL_GB``.

    Always False on Windows/Linux.
    """
    if not is_macos():
        return False
    total = ram_total_gb if ram_total_gb is not None else mac_detected_ram_total_gb()
    if total is None:
        return False
    t = float(total)
    return float(MAC_LOW_RAM_TOTAL_GB) < t <= float(MAC_MID_RAM_TOTAL_GB)


def mac_planning_ram_tier(ram_total_gb: Optional[float] = None) -> Optional[str]:
    """
    Mac RAM tier from total machine RAM (not used by the planner).

    Returns ``'low'`` (<= 16 GB), ``'mid'`` (<= 32 GB), or ``'high'`` on macOS,
    and ``None`` elsewhere.
    """
    if not is_macos():
        return None
    total = ram_total_gb if ram_total_gb is not None else mac_detected_ram_total_gb()
    if total is None:
        return 'mid'  # unknown Mac RAM: be conservative
    t = float(total)
    if t <= float(MAC_LOW_RAM_TOTAL_GB):
        return 'low'
    if t <= float(MAC_MID_RAM_TOTAL_GB):
        return 'mid'
    return 'high'


def mac_scale_estimated_gb_per_outer(
    estimated_gb: float,
    ram_total_gb: Optional[float] = None,
) -> float:
    """
    Scale per-combo RAM estimate for Mac planning only.

    One Darwin factor (``MAC_PLANNING_GB_PER_OUTER_SCALE``). Outer count then
    follows the Windows rule: ``user_RAM_budget_GB / estimate``.
    ``ram_total_gb`` is unused.
    """
    _ = ram_total_gb
    try:
        base = float(estimated_gb)
    except (TypeError, ValueError):
        return float(estimated_gb)
    if not mac_resource_soft_throttle_enabled():
        return base
    return max(0.0, base * float(MAC_PLANNING_GB_PER_OUTER_SCALE))


def mac_system_ram_guard_pct(default_pct: float = 90.0) -> float:
    """
    Whole-machine RAM % that forces throttle red.

    Mac: earlier guard (``MAC_SYSTEM_RAM_GUARD_PCT``). Windows/Linux: ``default_pct``.
    """
    if not mac_resource_soft_throttle_enabled():
        return float(default_pct)
    return float(MAC_SYSTEM_RAM_GUARD_PCT)


def mac_adaptive_throttle_policy_kwargs() -> dict:
    """
    Extra ``AdaptiveThrottlePolicy`` field overrides for macOS.

    Empty dict on Windows/Linux, so ``default_adaptive_throttle_policy`` is unchanged.
    """
    if not mac_resource_soft_throttle_enabled():
        return {}
    return {
        'green_ratio': float(MAC_THROTTLE_GREEN_RATIO),
        'yellow_ratio': float(MAC_THROTTLE_YELLOW_RATIO),
        'orange_ratio': float(MAC_THROTTLE_ORANGE_RATIO),
        'sample_interval_s': float(MAC_THROTTLE_SAMPLE_INTERVAL_S),
        'decrease_cooldown_s': float(MAC_THROTTLE_DECREASE_COOLDOWN_S),
        'increase_cooldown_s': float(MAC_THROTTLE_INCREASE_COOLDOWN_S),
        'green_hold_samples': int(MAC_THROTTLE_GREEN_HOLD_SAMPLES),
    }


def mac_should_shrink_inner_on_ram_red(
    *,
    current_outer: int,
    min_outer: int = 1,
    ram_band: Any = None,
) -> bool:
    """
    True when Mac may ease **inner** under RAM pressure with outer at the floor.

    Without ``ram_band``, True whenever outer is at the floor (caller still waits
    for a red streak); with it, only for ``orange`` / ``red``, so inner eases
    before a full red streak. False on Windows/Linux (RAM red only shrinks outer).
    """
    if not mac_resource_soft_throttle_enabled():
        return False
    try:
        outer = int(current_outer)
        floor = int(min_outer)
    except (TypeError, ValueError):
        return False
    if outer > max(1, floor):
        return False
    if ram_band is None:
        return True
    band = str(ram_band or '').strip().lower()
    return band in ('orange', 'red')


def mac_should_block_outer_increase(*, ram_band: Any = None) -> bool:
    """
    True on macOS when Adaptive must not raise outer (RAM not green).

    Windows raises outer on idle CPU even with yellow/orange RAM, which on Mac
    can grow the combo wave while footprint is already high. Pairs with
    ``mac_ram_soft_pressure_high`` (defer waits for orange or above). Always
    False on Windows/Linux.
    """
    if not mac_resource_soft_throttle_enabled():
        return False
    band = str(ram_band or '').strip().lower()
    return band in ('yellow', 'orange', 'red')


def mac_ram_soft_pressure_high(
    snapshot: Optional[dict],
    user_ram_limit_pct: Any,
) -> bool:
    """
    Shared macOS soft RAM-pressure signal (defer / backpressure).

    True when system RAM% >= the Mac guard, when search app RAM% >= user
    budget x orange ratio, or when the app sample is missing or a false zero
    and system RAM% >= user budget x orange ratio. Always False on Windows/Linux.
    """
    if not mac_resource_soft_throttle_enabled():
        return False
    if not isinstance(snapshot, dict) or not snapshot.get('available'):
        return False

    def _num(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if f == f else None

    try:
        limit = float(user_ram_limit_pct)
    except (TypeError, ValueError):
        limit = 50.0
    if limit <= 0:
        limit = 50.0

    system = _num(snapshot.get('ram_used_pct'))
    app = mac_effective_app_ram_pct(snapshot.get('app_ram_pct'), system)
    guard = mac_system_ram_guard_pct(90.0)
    if system is not None and system >= guard:
        return True
    orange = float(MAC_THROTTLE_ORANGE_RATIO)
    if app is not None and app >= limit * orange:
        return True
    if app is None and system is not None and system >= limit * orange:
        return True
    return False


def _mac_user_ram_percent(ram_percent: Optional[float] = None) -> float:
    try:
        ram_pct = float(ram_percent) if ram_percent is not None else 50.0
    except (TypeError, ValueError):
        ram_pct = 50.0
    return max(1.0, min(100.0, ram_pct))


def mac_max_inner_when_outer_one(
    *,
    ram_total_gb: Optional[float] = None,
    ram_percent: Optional[float] = None,
) -> int:
    """
    Max inner CV/search jobs on macOS from the user's RAM% slider.

    Driven by the user's Resource Usage **RAM%**, not machine size.
    Low RAM% caps inner at 1, mid at 2; high keeps the caller's leftover cores.
    Off Darwin, ``mac_cap_inner_jobs_for_plan`` returns inner unchanged.
    """
    _ = ram_total_gb
    ram_pct = _mac_user_ram_percent(ram_percent)
    if ram_pct < float(MAC_USER_RAM_INNER_LOW_PCT):
        return 1
    if ram_pct < float(MAC_USER_RAM_INNER_HIGH_PCT):
        return 2
    # High RAM%: no extra Mac inner cap (leftover cores stay with the caller).
    return 32


def mac_cap_inner_jobs_for_plan(
    n_jobs_outer: int,
    n_jobs_inner: int,
    *,
    ram_total_gb: Optional[float] = None,
    ram_percent: Optional[float] = None,
) -> int:
    """
    Cap planned inner jobs on macOS from the user's RAM% slider.

    On macOS, low user RAM% gives inner 1, mid caps it at 2, and high leaves
    the leftover CPUs. Elsewhere returns ``max(1, n_jobs_inner)``. Machine size
    is not used.
    """
    _ = ram_total_gb
    try:
        inner = max(1, int(n_jobs_inner))
    except (TypeError, ValueError):
        inner = 1
    if not mac_resource_soft_throttle_enabled():
        return inner
    _ = n_jobs_outer
    ram_pct = _mac_user_ram_percent(ram_percent)
    if ram_pct >= float(MAC_USER_RAM_INNER_HIGH_PCT):
        return inner
    cap = mac_max_inner_when_outer_one(ram_percent=ram_pct)
    return max(1, min(inner, int(cap)))


def mac_inner_cap_plan_note(
    n_jobs_outer: int,
    n_jobs_inner_before: int,
    n_jobs_inner_after: int,
    *,
    ram_total_gb: Optional[float] = None,
    ram_percent: Optional[float] = None,
) -> Optional[str]:
    """Optional planner note when Mac inner cap reduced jobs; None otherwise."""
    _ = ram_total_gb
    if not mac_resource_soft_throttle_enabled():
        return None
    try:
        before = int(n_jobs_inner_before)
        after = int(n_jobs_inner_after)
        outer = int(n_jobs_outer)
    except (TypeError, ValueError):
        return None
    if after >= before:
        return None
    ram_pct = _mac_user_ram_percent(ram_percent)
    return (
        f'macOS user-budget inner cap (RAM {ram_pct:.0f}%): '
        f'{outer}×{before} → {outer}×{after} '
        '(Windows/Linux leftover cores uncapped).'
    )


def mac_defer_next_combo_sleep_s() -> float:
    """
    Seconds to wait when deferring the next combo on macOS.

    ``0.0`` on Windows/Linux (callers skip the sleep).
    """
    if not mac_resource_soft_throttle_enabled():
        return 0.0
    return float(MAC_DEFER_NEXT_COMBO_SLEEP_S)


def mac_should_defer_next_combo(
    snapshot: Optional[dict],
    user_ram_limit_pct: Any,
    *,
    current_outer: int = 1,
) -> bool:
    """
    True on macOS when the next combo wave should wait (RAM pressure).

    Uses ``mac_ram_soft_pressure_high``, the same soft signal as
    ``mac_should_block_outer_increase`` and the throttle. Does **not** kill the
    current combo; it only avoids starting another. Always False on
    Windows/Linux.
    """
    _ = current_outer  # reserved for future Mac pool-size heuristics
    return mac_ram_soft_pressure_high(snapshot, user_ram_limit_pct)


def mac_defer_next_combo_reason(
    snapshot: Optional[dict],
    user_ram_limit_pct: Any,
) -> Optional[str]:
    """Short log reason when ``mac_should_defer_next_combo`` is True; else None."""
    if not mac_should_defer_next_combo(snapshot, user_ram_limit_pct):
        return None
    if not isinstance(snapshot, dict):
        return 'macOS backpressure'
    app = snapshot.get('app_ram_pct')
    system = snapshot.get('ram_used_pct')
    return (
        f'macOS backpressure (app_ram={app}, system_ram={system}, '
        f'user_ram%={user_ram_limit_pct})'
    )


def _mac_positive_jobs(value: Any, default: int = 1) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return max(1, int(default))


def mac_adaptive_start_outer(
    planned_outer: int,
    *,
    adaptive_enabled: bool = True,
) -> int:
    """
    First Adaptive wave outer width.

    ``1`` on macOS with Adaptive on: the sliders still set capacity, and
    Adaptive may raise outer once live samples stay green. Otherwise
    ``planned_outer`` (the slider plan).
    """
    planned = _mac_positive_jobs(planned_outer)
    if not is_macos() or not adaptive_enabled:
        return planned
    return 1


def mac_adaptive_start_inner(
    planned_inner: int,
    *,
    adaptive_enabled: bool = True,
) -> int:
    """
    First Adaptive wave inner width.

    ``1`` on macOS with Adaptive on (avoids a jetsam kill on a 1x8 first fit);
    otherwise ``planned_inner``.
    """
    planned = _mac_positive_jobs(planned_inner)
    if not is_macos() or not adaptive_enabled:
        return planned
    return 1


def mac_clamp_wave_outer(
    current_outer: int,
    snapshot: Optional[dict],
    user_ram_limit_pct: Any,
) -> int:
    """
    Keep this wave at 1 combo when macOS live RAM pressure is high.

    Returns ``current_outer`` unchanged on Windows/Linux. Does not kill a
    running combo.
    """
    outer = _mac_positive_jobs(current_outer)
    if not is_macos():
        return outer
    if mac_ram_soft_pressure_high(snapshot, user_ram_limit_pct):
        return 1
    return outer


# ---------------------------------------------------------------------------
# macOS: Adaptive sees the search/worker tree and samples live during waves
# ---------------------------------------------------------------------------


def mac_should_prime_adaptive_snapshot() -> bool:
    """True on macOS so the first Adaptive line is not stuck at CPU/RAM 0.00."""
    return is_macos()


def mac_should_refresh_adaptive_during_wave() -> bool:
    """True on macOS: resample while a combo wave is running."""
    return is_macos()


def mac_wave_sample_interval_s() -> float:
    """Seconds between in-wave Adaptive samples (``0`` off macOS)."""
    if not mac_should_refresh_adaptive_during_wave():
        return 0.0
    return float(MAC_WAVE_SAMPLE_INTERVAL_S)


def mac_discover_related_quadml_pids(*, root_pid: Optional[int] = None) -> list:
    """
    PIDs of QuadML search/worker siblings for Adaptive snapshots.

    Empty on Windows/Linux. On macOS, reuses ``mac_extend_related_processes``
    so Adaptive sees the same tree as the GUI Resource chip.
    """
    if not is_macos():
        return []
    try:
        import psutil
    except Exception:
        return []
    try:
        root = int(root_pid or os.getpid())
    except (TypeError, ValueError):
        return []
    related: dict = {}
    extra: list = []
    root_exe = None
    root_ct = None
    try:
        proc = psutil.Process(root)
        related[root] = proc
        try:
            root_exe = proc.exe()
        except Exception:
            root_exe = None
        try:
            root_ct = float(proc.create_time())
        except Exception:
            root_ct = None
        try:
            parent = int(proc.ppid())
            if parent > 1:
                extra.append(parent)
        except Exception:
            pass
    except Exception:
        return []
    mac_extend_related_processes(
        related,
        root_pid=root,
        root_exe=root_exe,
        root_create_time=root_ct,
        extra_root_pids=extra,
    )
    found = []
    for pid in related.keys():
        try:
            ipid = int(pid)
        except (TypeError, ValueError):
            continue
        if ipid > 0 and ipid != root and ipid not in found:
            found.append(ipid)
    return found


def mac_attach_snapshot_monitor_extra_roots(monitor: Any) -> None:
    """
    On macOS, attach discovered search/worker PIDs to ``monitor``.

    No-op on Windows/Linux or when ``monitor`` is None.
    """
    if not is_macos() or monitor is None:
        return
    extras = mac_discover_related_quadml_pids(
        root_pid=getattr(monitor, '_root_pid', None),
    )
    if not extras:
        return
    existing = []
    try:
        existing = list(monitor.get_extra_root_pids() or [])
    except Exception:
        existing = []
    merged = list(existing)
    for pid in extras:
        if pid not in merged:
            merged.append(pid)
    try:
        monitor.set_extra_root_pids(merged)
    except Exception:
        pass


def mac_run_with_wave_sampler(sample_fn: Callable, work_fn: Callable):
    """
    On macOS, call ``sample_fn`` during ``work_fn()`` (live Adaptive refresh).

    Windows/Linux: return ``work_fn()`` with no extra thread or sample.
    """
    if not mac_should_refresh_adaptive_during_wave():
        return work_fn()
    if not callable(work_fn):
        return None
    interval = mac_wave_sample_interval_s()
    stop = threading.Event()

    def _loop() -> None:
        while not stop.wait(max(0.5, float(interval))):
            if callable(sample_fn):
                try:
                    sample_fn()
                except Exception:
                    pass

    thread = threading.Thread(target=_loop, name='quadml-mac-wave-sample', daemon=True)
    thread.start()
    try:
        if callable(sample_fn):
            try:
                sample_fn()
            except Exception:
                pass
        return work_fn()
    finally:
        stop.set()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Frozen Mac: spawn current-outer workers (user plan), not unused capacity
# ---------------------------------------------------------------------------


def mac_explicit_role_pool_size(
    capacity_outer: int,
    current_outer: int,
    *,
    ram_total_gb: Optional[float] = None,
) -> int:
    """
    Frozen explicit-role pool size.

    On macOS returns ``min(capacity, current_outer)``, since ``current_outer``
    already comes from the user's CPU%/RAM% plan; elsewhere ``capacity_outer``.
    """
    _ = ram_total_gb
    try:
        cap = max(1, int(capacity_outer))
    except (TypeError, ValueError):
        cap = 1
    try:
        cur = max(1, int(current_outer))
    except (TypeError, ValueError):
        cur = 1
    if not is_macos():
        return cap
    return max(1, min(cap, cur))


def mac_cap_outer_jobs_for_plan(
    n_jobs_outer: int,
    *,
    ram_total_gb: Optional[float] = None,
    ram_percent: Optional[float] = None,
) -> int:
    """
    Returns ``max(1, n_jobs_outer)`` on every platform; outer already comes
    from RAM budget divided by estimate, not from machine size.
    """
    _ = ram_total_gb, ram_percent
    try:
        return max(1, int(n_jobs_outer))
    except (TypeError, ValueError):
        return 1


def mac_outer_cap_plan_note(
    n_jobs_outer_before: int,
    n_jobs_outer_after: int,
    *,
    ram_total_gb: Optional[float] = None,
) -> Optional[str]:
    """Always None: outer is not capped by machine size."""
    _ = n_jobs_outer_before, n_jobs_outer_after, ram_total_gb
    return None


def mac_resource_soft_throttle_status() -> str:
    """Short status for docs / logs (Mac soft throttle only)."""
    if not mac_resource_soft_throttle_enabled():
        return (
            'Mac soft Resource Usage throttle: inactive on this platform '
            '(Windows/Linux keep stock parallel_config behaviour).'
        )
    return (
        f'macOS soft Resource Usage throttle active '
        f'(user CPU%/RAM% sliders; GB scale {MAC_PLANNING_GB_PER_OUTER_SCALE}; '
        'Adaptive first wave starts at 1×1): '
        f'earlier system RAM guard {MAC_SYSTEM_RAM_GUARD_PCT:.0f}%, '
        'inner tightness from user RAM%; '
        f'memory sample={mac_memory_sampling_method()}. '
        'No hard mid-combo kill.'
    )


# Darwin ``proc_pid_rusage`` flavor matching Activity Monitor / jetsam footprint.
_MAC_RUSAGE_INFO_V2 = 2


def _mac_phys_footprint_via_rusage(pid: int) -> Optional[int]:
    """
    Read ``ri_phys_footprint`` via ``proc_pid_rusage`` (preferred).

    Same ledger Activity Monitor / jetsam use; works for same-user sibling
    PIDs without ``task_for_pid``. Returns None off Darwin or on failure.
    """
    if not is_macos():
        return None
    try:
        import ctypes
        from ctypes import c_int, c_int32, c_uint64, c_uint8, Structure, byref, sizeof

        class RUSAGE_INFO_V2(Structure):
            _fields_ = [
                ('ri_uuid', c_uint8 * 16),
                ('ri_user_time', c_uint64),
                ('ri_system_time', c_uint64),
                ('ri_pkg_idle_wkups', c_uint64),
                ('ri_interrupt_wkups', c_uint64),
                ('ri_pageins', c_uint64),
                ('ri_wired_size', c_uint64),
                ('ri_resident_size', c_uint64),
                ('ri_phys_footprint', c_uint64),
                ('ri_proc_start_abstime', c_uint64),
                ('ri_proc_exit_abstime', c_uint64),
                ('ri_child_user_time', c_uint64),
                ('ri_child_system_time', c_uint64),
                ('ri_child_pkg_idle_wkups', c_uint64),
                ('ri_child_interrupt_wkups', c_uint64),
                ('ri_child_pageins', c_uint64),
                ('ri_child_elapsed_abstime', c_uint64),
                ('ri_diskio_bytesread', c_uint64),
                ('ri_diskio_byteswritten', c_uint64),
            ]

        libproc = ctypes.CDLL('/usr/lib/libproc.dylib')
        proc_pid_rusage = libproc.proc_pid_rusage
        proc_pid_rusage.argtypes = [c_int, c_int, ctypes.c_void_p]
        proc_pid_rusage.restype = c_int32

        info = RUSAGE_INFO_V2()
        if int(proc_pid_rusage(int(pid), int(_MAC_RUSAGE_INFO_V2), byref(info))) != 0:
            return None
        foot = int(info.ri_phys_footprint)
        return foot if foot > 0 else None
    except Exception:
        return None


def _mac_phys_footprint_via_task_info(pid: int) -> Optional[int]:
    """
    Fallback: ``task_for_pid`` + ``TASK_VM_INFO`` phys_footprint.

    Often fails for sibling processes (taskgated). Prefer rusage first.
    """
    if not is_macos():
        return None
    try:
        import ctypes
        from ctypes import c_int, c_uint, c_uint64, c_ulong, sizeof, Structure, byref

        class TASK_VM_INFO(Structure):
            _fields_ = [
                ('virtual_size', c_uint64),
                ('region_count', c_int),
                ('page_size', c_int),
                ('resident_size', c_uint64),
                ('resident_size_peak', c_uint64),
                ('device', c_uint64),
                ('device_peak', c_uint64),
                ('internal', c_uint64),
                ('internal_peak', c_uint64),
                ('external', c_uint64),
                ('external_peak', c_uint64),
                ('reusable', c_uint64),
                ('reusable_peak', c_uint64),
                ('purgeable_volatile_pmap', c_uint64),
                ('purgeable_volatile_resident', c_uint64),
                ('purgeable_volatile_virtual', c_uint64),
                ('compressed', c_uint64),
                ('compressed_peak', c_uint64),
                ('compressed_lifetime', c_uint64),
                ('phys_footprint', c_uint64),
            ]

        libc = ctypes.CDLL(None)
        mach_task_self = libc.mach_task_self
        mach_task_self.restype = c_uint
        task_for_pid = libc.task_for_pid
        task_for_pid.argtypes = [c_uint, c_int, ctypes.POINTER(c_uint)]
        task_info = libc.task_info
        task_info.argtypes = [
            c_uint, c_int, ctypes.c_void_p, ctypes.POINTER(c_uint),
        ]

        TASK_VM_INFO_COUNT = c_uint(sizeof(TASK_VM_INFO) // sizeof(c_ulong))
        task = c_uint(0)
        if task_for_pid(mach_task_self(), int(pid), byref(task)) != 0:
            return None
        info = TASK_VM_INFO()
        count = TASK_VM_INFO_COUNT
        if task_info(task, 22, byref(info), byref(count)) != 0:
            return None
        foot = int(info.phys_footprint)
        return foot if foot > 0 else None
    except Exception:
        return None


def _mac_phys_footprint_bytes(pid: int) -> Optional[int]:
    """
    Best-effort macOS phys footprint for one PID.

    Tries ``proc_pid_rusage`` (jetsam/Activity Monitor), then task_info,
    else None. Always None on Windows/Linux.
    """
    if not is_macos():
        return None
    foot = _mac_phys_footprint_via_rusage(int(pid))
    if foot is not None:
        return foot
    return _mac_phys_footprint_via_task_info(int(pid))


def mac_memory_sampling_method() -> str:
    """
    Label for docs/logs: which Mac memory path is preferred.

    ``rss`` on Windows/Linux.
    """
    if not is_macos():
        return 'rss'
    return 'phys_footprint_rusage'


# After ResourceMonitor rounds to 1 decimal, a busy search never lands here;
# 0.0 almost always means empty/failed Mac process-tree sample.
_MAC_APP_RAM_PCT_NEAR_ZERO = 0.05


def _mac_finite_pct(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float('inf') else None


def mac_effective_app_ram_pct(
    app_ram_pct: Any,
    system_ram_pct: Any = None,
) -> Optional[float]:
    """
    Normalize search-tree RAM% for throttle / defer / snapshots on macOS.

    Near-zero app readings are treated as missing so callers fall back to system
    RAM%; a literal ``0.0`` would otherwise win in ``throttle_ram_used_pct`` and
    show ``RAM 0.00``. Elsewhere the value is returned unchanged (even ``0.0``).
    ``system_ram_pct`` is reserved for future Mac heuristics.
    """
    _ = system_ram_pct
    app = _mac_finite_pct(app_ram_pct)
    if not is_macos():
        return app
    if app is None:
        return None
    if app <= float(_MAC_APP_RAM_PCT_NEAR_ZERO):
        return None
    return app


def mac_effective_cpu_used_pct(
    system_cpu_pct: Any,
    app_cpu_pct: Any = None,
) -> Optional[float]:
    """
    CPU % for Adaptive throttle snapshots on macOS.

    Prefer the stronger of system vs app-tree CPU so a zeroed system sample
    does not hide busy QuadML workers. Windows/Linux return system CPU only.
    """
    system = _mac_finite_pct(system_cpu_pct)
    if not is_macos():
        return system
    app = _mac_finite_pct(app_cpu_pct)
    positives = [v for v in (system, app) if v is not None and v > 0.0]
    if positives:
        return max(positives)
    return system if system is not None else app


def mac_adaptive_cpu_ram_display(cpu_ratio: Any, ram_ratio: Any) -> Optional[str]:
    """
    Adaptive progress CPU/RAM fragment for macOS.

    Both ratios near ``0.0`` usually means a failed Mac live sample (showing
    ``CPU 0.00 · RAM 0.00`` while Activity Monitor has tens of GB). Show
    ``unavailable`` instead so it is not read as idle. Returns ``None`` on
    Windows/Linux so callers keep the stock formatting.
    """
    if not is_macos():
        return None

    def _ratio(v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.0
        return f if f == f and abs(f) != float('inf') else 0.0

    cpu = _ratio(cpu_ratio)
    ram = _ratio(ram_ratio)
    if abs(cpu) < 1e-9 and abs(ram) < 1e-9:
        return 'CPU unavailable · RAM unavailable'
    return f'CPU {cpu:.2f} · RAM {ram:.2f}'


def mac_process_memory_bytes(proc: Any) -> int:
    """
    Bytes to attribute to one process for ResourceMonitor / throttle.

    On macOS, collect phys footprint (``proc_pid_rusage`` / task_info), USS
    and RSS, and return the **max** of the positive readings, so a small or
    failed footprint sample does not hide real RSS and leave Adaptive at
    ``RAM 0.00``. Elsewhere ``memory_info().rss`` only.
    """
    try:
        if not is_macos():
            return int(proc.memory_info().rss)

        candidates: list = []
        pid = int(getattr(proc, 'pid', 0) or 0)
        if pid:
            foot = _mac_phys_footprint_bytes(pid)
            if foot is not None and int(foot) > 0:
                candidates.append(int(foot))
        try:
            full = proc.memory_full_info()
            uss = getattr(full, 'uss', None)
            if uss is not None and int(uss) > 0:
                candidates.append(int(uss))
        except Exception:
            pass
        try:
            rss = int(proc.memory_info().rss)
            if rss > 0:
                candidates.append(rss)
        except Exception:
            pass
        return max(candidates) if candidates else 0
    except Exception:
        return 0


def mac_extend_related_processes(
    related: dict,
    *,
    root_pid: int,
    root_exe: Optional[str] = None,
    root_create_time: Optional[float] = None,
    extra_root_pids: Optional[list] = None,
) -> None:
    """
    On macOS, attach sibling QuadML role processes missed by the ppid tree.

    Frozen Mac search/workers are often the same ``QuadML`` binary with
    ``QUADML_ROLE`` set. Mutates ``related`` in place. No-op on Windows/Linux.
    """
    if not is_macos() or not related:
        return
    try:
        import psutil
    except Exception:
        return

    known = set(int(p) for p in related.keys())
    extras = set()
    for p in extra_root_pids or []:
        try:
            extras.add(int(p))
        except (TypeError, ValueError):
            continue
    root_exe_norm = os.path.normcase(root_exe) if root_exe else None

    def _is_quadml_role(proc) -> bool:
        try:
            env = proc.environ() or {}
            role = str(env.get('QUADML_ROLE') or '').strip().lower()
            if role in ('worker', 'search', 'survshap_loky'):
                return True
        except Exception:
            pass
        try:
            name = str(proc.name() or '').lower()
            if 'quadml' in name:
                return True
        except Exception:
            pass
        try:
            cmdline = ' '.join(str(x) for x in (proc.cmdline() or [])).lower()
            if 'quadml' in cmdline and (
                'worker' in cmdline or 'popen_loky' in cmdline or 'joblib' in cmdline
            ):
                return True
        except Exception:
            pass
        return False

    try:
        for proc in psutil.process_iter(['pid', 'ppid', 'exe', 'create_time', 'name']):
            try:
                info = proc.info
                pid = info.get('pid')
                if pid is None or int(pid) in known:
                    continue
                exe = info.get('exe')
                if root_exe_norm and exe and os.path.normcase(exe) != root_exe_norm:
                    # Still allow QuadML_Worker sibling binary.
                    try:
                        base = os.path.basename(str(exe)).lower()
                    except Exception:
                        base = ''
                    if 'quadml' not in base:
                        continue
                if root_create_time is not None:
                    ct = info.get('create_time')
                    if ct is not None and float(ct) < float(root_create_time) - 2.0:
                        continue
                # Prefer role/env match; also accept same-exe child of known/extra roots.
                ppid = info.get('ppid')
                linked = False
                try:
                    if _is_quadml_role(psutil.Process(int(pid))):
                        linked = True
                except Exception:
                    linked = False
                if not linked and ppid is not None:
                    try:
                        ippid = int(ppid)
                        linked = ippid in known or ippid in extras or ippid == int(root_pid)
                    except (TypeError, ValueError):
                        linked = False
                if not linked:
                    continue
                related[int(pid)] = psutil.Process(int(pid))
                known.add(int(pid))
                try:
                    for child in psutil.Process(int(pid)).children(recursive=True):
                        related[child.pid] = child
                        known.add(child.pid)
                except Exception:
                    pass
            except Exception:
                continue
    except Exception:
        pass

    # Attach QuadML siblings under our parent (GUI, search and workers).
    # Search-side snapshots often miss workers that share the GUI parent.
    try:
        parent_pid = int(psutil.Process(int(root_pid)).ppid())
    except Exception:
        parent_pid = 0
    if parent_pid > 1:
        try:
            for child in psutil.Process(parent_pid).children(recursive=True):
                try:
                    cpid = int(child.pid)
                except (TypeError, ValueError):
                    continue
                if cpid in known or cpid == int(root_pid):
                    continue
                if root_create_time is not None:
                    try:
                        ct = float(child.create_time())
                        if ct < float(root_create_time) - 2.0:
                            continue
                    except Exception:
                        pass
                try:
                    if not _is_quadml_role(child):
                        if root_exe_norm:
                            try:
                                cex = os.path.normcase(child.exe() or '')
                            except Exception:
                                cex = ''
                            if cex != root_exe_norm:
                                try:
                                    base = os.path.basename(cex).lower()
                                except Exception:
                                    base = ''
                                if 'quadml' not in base:
                                    continue
                        else:
                            continue
                except Exception:
                    continue
                related[cpid] = child
                known.add(cpid)
        except Exception:
            pass


def mac_maintainer_ci_build_steps() -> list:
    """
    Ordered maintainer steps: GitHub Actions, download, open on a Mac.

    Does not include Windows Inno / ``build_windows.ps1``.
    """
    return [
        'Commit/push Mac packaging inputs '
        f'({MAC_PYINSTALLER_SPEC_RELPATH}, {MAC_REQUIREMENTS_FILENAME}, '
        'this workflow) to the GitHub repo',
        f'GitHub → Actions → **{MAC_CI_WORKFLOW_NAME}** → Run workflow '
        '(runner: macos-14 / Apple Silicon; long timeout — ML stack is large)',
        'Wait for a green job; open the run → Artifacts',
        f'Download the artifact named **{MAC_GITHUB_ACTIONS_ARTIFACT}** '
        f'(may include `-YYYYMMDD-sha` suffix) and extract '
        f'`{MAC_APP_ZIP_BASENAME}` (contains `QuadML.app`)',
        'Copy `QuadML.app` to a Mac (Apple Silicon). The workflow rejects '
        'any Intel-only Mach-O inside the app (no Rosetta "Finding software"). '
        'First launch: Right-click → Open (Gatekeeper; build is unsigned)',
        'Smoke: Welcome → short Classification or Clustering run → Stop; '
        'confirm dated Output Directory; check '
        '`~/Library/Application Support/QuadML/logs` if needed',
        f'For a lasting copy: attach `{MAC_APP_ZIP_BASENAME}` to '
        f'{MAC_DURABLE_DISTRIBUTION_CHANNEL} '
        f'(Actions retention is {MAC_ACTIONS_ARTIFACT_RETENTION_DAYS} days; '
        'see mac_release_attach_steps)',
    ]


def mac_release_attach_steps() -> list:
    """
    Maintainer procedure: put the Mac zip on GitHub Releases (durable).

    Complements ``mac_maintainer_ci_build_steps``. Does not change the Windows
    Inno / laptop release folder process.
    """
    return [
        f'Build or download `{MAC_APP_ZIP_BASENAME}` '
        f'(Actions artifact **{MAC_GITHUB_ACTIONS_ARTIFACT}**; '
        f'expires after ~{MAC_ACTIONS_ARTIFACT_RETENTION_DAYS} days)',
        'Create or open the matching GitHub Release for the version tag '
        '(Releases → Draft a new release, or edit an existing one)',
        f'Attach `{MAC_APP_ZIP_BASENAME}` as a release asset '
        '(UI: drag-and-drop; or CLI: '
        f'`{mac_gh_release_upload_command()}`)',
        'Publish / save the release so the Mac zip remains downloadable '
        'after the Actions artifact expires',
        'Leave Windows Setup / portable assets on their existing release '
        'process — do not replace them with the Mac zip',
        'Note in release notes that the Mac build is currently unsigned '
        '(Right-click → Open) until codesign/notarization',
    ]


def mac_end_user_unsigned_open_steps() -> list:
    """End-user steps after they receive an unsigned ``QuadML.app`` zip."""
    return [
        f'Extract `{MAC_APP_ZIP_BASENAME}` (or the zip you were given)',
        'Move `QuadML.app` somewhere convenient (e.g. Applications)',
        'First open: Right-click the app → Open → confirm Gatekeeper dialog',
        'Later opens can use a normal double-click if Gatekeeper already allowed it',
        'Expect a large download / disk footprint (full ML stack)',
    ]


def mac_local_pyinstaller_build_steps() -> list:
    """Local Apple Silicon freeze steps (optional; CI is the usual path)."""
    return [
        f'On a Mac: create venv and `{mac_source_install_pip_command()}`',
        'python src/verify_quadml_bundle.py',
        'cd src && python build_quadml_icon.py  # writes ../assets/QuadML.icns',
        f'pyinstaller {MAC_PYINSTALLER_SPEC} --noconfirm',
        'Open dist/QuadML.app (Right-click → Open if unsigned)',
    ]


def format_numbered_steps(steps: list) -> str:
    """Render step strings as ``1. ...`` lines for docs / CI logs."""
    return '\n'.join(f'{i}. {step}' for i, step in enumerate(steps, start=1))


def mac_pyqt5_requirement() -> str:
    """Pip requirement line for macOS arm64 PyQt5 (``PyQt5==5.15.11``)."""
    return f'PyQt5=={MAC_PYQT5_VERSION}'


def mac_requirements_filename() -> str:
    """Repo-root requirements file name for macOS installs and Mac CI."""
    return MAC_REQUIREMENTS_FILENAME


def mac_requirements_path(repo_root: Optional[str] = None) -> str:
    """
    Absolute path to ``requirements-mac.txt``.

    ``repo_root`` defaults to three levels above this file (``.../QuadML``).
    Does not modify ``requirements.txt`` (Windows / Linux).
    """
    if repo_root:
        root = os.path.abspath(repo_root)
    else:
        # src/shared/app/mac_modifications.py -> QuadML/
        root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', '..', '..'),
        )
    return os.path.join(root, MAC_REQUIREMENTS_FILENAME)


def mac_source_install_pip_command() -> str:
    """Documented pip line for macOS source installs (docs / CI comments)."""
    return f'pip install -r {MAC_REQUIREMENTS_FILENAME}'


def assert_mac_requirements_file(repo_root: Optional[str] = None) -> str:
    """
    Ensure committed ``requirements-mac.txt`` exists and pins Mac PyQt5.

    Used by Mac CI instead of generating the file with ``sed``. Raises if the
    file is missing or still has the Windows-only ``PyQt5==5.15.9`` pin.
    Returns the absolute path for ``pip install -r``.
    """
    path = mac_requirements_path(repo_root)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f'Mac requirements missing: {path}. '
            f'Commit {MAC_REQUIREMENTS_FILENAME} (do not sed from requirements.txt).'
        )
    with open(path, encoding='utf-8') as handle:
        text = handle.read()
    want = mac_pyqt5_requirement()
    if want not in text:
        raise ValueError(
            f'{path} must contain {want} for macOS arm64 wheels '
            f'(Windows stays on PyQt5=={WINDOWS_PYQT5_VERSION} in requirements.txt).'
        )
    windows_line = f'PyQt5=={WINDOWS_PYQT5_VERSION}'
    # Allow the version string in comments; reject an active pin line.
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].strip()
        if line == windows_line:
            raise ValueError(
                f'{path} still pins {windows_line}; use {want} for Mac CI.'
            )
    return path


# Mach-O CPU types. Every binary inside QuadML.app must include arm64 so
# macOS does not stop a search worker on the Rosetta "Finding software" dialog.
_MACHO_CPU_ARM64 = 0x0100000C
_MACHO_HEADER_SCAN_BYTES = 512


def mac_macho_cpu_types(header: bytes) -> Optional[set]:
    """
    CPU types in a Mach-O or fat header.

    ``None`` when ``header`` is not a Mach-O image. Reads only the header,
    so callers can pass the first few hundred bytes of a file.
    """
    if not header or len(header) < 8:
        return None
    magic = header[:4]
    if magic in (b'\xcf\xfa\xed\xfe', b'\xce\xfa\xed\xfe'):
        endian = '<'
    elif magic in (b'\xfe\xed\xfa\xcf', b'\xfe\xed\xfa\xce'):
        endian = '>'
    elif magic == b'\xca\xfe\xba\xbe':
        return _mac_fat_cpu_types(header, endian='>', stride=20)
    elif magic == b'\xbe\xba\xfe\xca':
        return _mac_fat_cpu_types(header, endian='<', stride=20)
    elif magic == b'\xca\xfe\xba\xbf':
        return _mac_fat_cpu_types(header, endian='>', stride=32)
    else:
        return None
    (cpu_type,) = struct.unpack_from(endian + 'I', header, 4)
    return {int(cpu_type)}


def _mac_fat_cpu_types(header: bytes, *, endian: str, stride: int) -> Optional[set]:
    if len(header) < 8:
        return None
    (count,) = struct.unpack_from(endian + 'I', header, 4)
    count = max(0, min(int(count), 16))
    found = set()
    offset = 8
    for _ in range(count):
        if offset + 4 > len(header):
            break
        (cpu_type,) = struct.unpack_from(endian + 'I', header, offset)
        found.add(int(cpu_type))
        offset += int(stride)
    return found


def mac_macho_header_missing_arm64(header: bytes) -> bool:
    """True when ``header`` is Mach-O and has no arm64 slice."""
    cpus = mac_macho_cpu_types(header)
    if cpus is None:
        return False
    return _MACHO_CPU_ARM64 not in cpus


def assert_mac_app_arm64(app_dir: str) -> None:
    """
    Fail if ``QuadML.app`` contains a Mach-O image without an arm64 slice.

    ``QuadML`` and ``QuadML_Worker`` must themselves be arm64 Mach-O.
    Universal binaries that include arm64 are allowed. Non-Mach-O files
    are ignored. Used by the Mac GitHub workflow only.
    """
    root = os.path.abspath(app_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f'Mac app bundle not found: {root}')

    offenders: list = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name != '__pycache__']
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue
            try:
                with open(path, 'rb') as handle:
                    header = handle.read(_MACHO_HEADER_SCAN_BYTES)
            except OSError:
                continue
            if mac_macho_header_missing_arm64(header):
                offenders.append(path)

    required = [
        os.path.join(root, 'Contents', 'MacOS', 'QuadML'),
        os.path.join(root, 'Contents', 'MacOS', 'QuadML_Worker'),
    ]
    missing_arm64 = []
    for path in required:
        if not os.path.isfile(path):
            missing_arm64.append(path + ' (missing)')
            continue
        try:
            with open(path, 'rb') as handle:
                header = handle.read(_MACHO_HEADER_SCAN_BYTES)
        except OSError as exc:
            missing_arm64.append(f'{path} ({exc})')
            continue
        cpus = mac_macho_cpu_types(header)
        if cpus is None or _MACHO_CPU_ARM64 not in cpus:
            missing_arm64.append(path)

    if not offenders and not missing_arm64:
        return
    lines = [
        'QuadML.app is not Apple Silicon-only. An Intel Mach-O makes macOS '
        'stop the search on "Finding software" (Rosetta) and leaves CPU/RAM '
        'unread.',
    ]
    if missing_arm64:
        lines.append('Main executables without arm64:')
        lines.extend(f'  {path}' for path in missing_arm64)
    if offenders:
        shown = offenders[:30]
        lines.append(f'Intel-only or non-arm64 Mach-O ({len(offenders)}):')
        lines.extend(f'  {path}' for path in shown)
        if len(offenders) > len(shown):
            lines.append(f'  … {len(offenders) - len(shown)} more')
    raise RuntimeError('\n'.join(lines))


# ---------------------------------------------------------------------------
# Per-user data / logs (wraps shared.app.app_paths)
# ---------------------------------------------------------------------------
# On Darwin, app_paths uses ~/Library/Application Support/QuadML.
# On Windows, it uses %LOCALAPPDATA%\QuadML.


def quadml_user_data_dir() -> str:
    """
    Writable QuadML per-user data root (all platforms via shared.app.app_paths).

    macOS: ``~/Library/Application Support/QuadML``.
    Windows: ``%LOCALAPPDATA%\\QuadML``.
    """
    from shared.app.app_paths import quadml_user_data_dir as _app_user_data_dir
    return _app_user_data_dir()


def quadml_logs_dir() -> str:
    """
    Writable log directory under the per-user data root.

    Prefer this over hardcoding ``LOCALAPPDATA`` / ``~/QuadML/logs`` so macOS
    frozen/stdio logging lands in Application Support.
    """
    log_dir = os.path.join(quadml_user_data_dir(), 'logs')
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError:
        return os.getcwd()
    return log_dir


def logs_dir_hint_for_messages() -> str:
    """
    Short path hint for user-facing errors (e.g. outer_pool worker failures).

    macOS: Application Support style path. Windows: ``%LOCALAPPDATA%\\QuadML\\logs``.
    """
    if is_macos():
        return '~/Library/Application Support/QuadML/logs'
    return r'%LOCALAPPDATA%\QuadML\logs'


def quadml_pycox_data_dir() -> str:
    """
    Writable pycox datasets directory via shared.app.app_paths.

    macOS: under Application Support; Windows: under ``%LOCALAPPDATA%\\QuadML``.
    """
    from shared.app.app_paths import pycox_data_dir
    return pycox_data_dir()


def _qt_wa_dont_show_on_screen():
    """Lazy Qt import so pin helpers work before PyQt is installed (Mac CI)."""
    from PyQt5.QtCore import Qt
    return Qt.WA_DontShowOnScreen


def _set_dont_show_on_screen(widget) -> None:
    """Mac-only: keep a hidden widget from mapping as a native window."""
    if widget is None or not is_macos():
        return
    try:
        widget.setAttribute(_qt_wa_dont_show_on_screen(), True)
    except Exception:
        pass


def suppress_orphan_window(widget) -> None:
    """
    Hide a widget so a parentless Qt object cannot flash as a top-level window.

    On macOS also sets ``WA_DontShowOnScreen``; elsewhere it only hides.
    """
    if widget is None:
        return
    widget.hide()
    _set_dont_show_on_screen(widget)


def hide_before_layout_detach(widget) -> None:
    """Hide before ``layout.removeWidget`` / reparent (all platforms)."""
    if widget is None:
        return
    widget.hide()


def detach_from_layout(widget) -> None:
    """
    Hide and remove ``widget`` from its parent layout without ``setParent(None)``.

    Orphaning via ``setParent(None)`` flashes a top-level window (worse on Mac).
    """
    if widget is None:
        return
    hide_before_layout_detach(widget)
    parent = widget.parentWidget() if hasattr(widget, 'parentWidget') else None
    if parent is None:
        return
    layout = parent.layout() if hasattr(parent, 'layout') else None
    if layout is None:
        return
    try:
        layout.removeWidget(widget)
    except Exception:
        pass


def show_when_parented(widget) -> None:
    """
    Show only when the widget already has a parent.

    Same guard as in Visualization/Results; does nothing for an orphan.
    """
    if widget is None:
        return
    parent = widget.parent() if hasattr(widget, 'parent') else None
    if parent is None:
        return
    widget.show()


def set_visible_when_parented(widget, visible: bool) -> None:
    """
    Like ``setVisible``, but never promotes a parentless widget to a window.

    When parented, identical to ``setVisible`` on every platform.
    """
    if widget is None:
        return
    parent = widget.parent() if hasattr(widget, 'parent') else None
    if parent is None:
        if not visible:
            widget.hide()
        return
    widget.setVisible(bool(visible))


def harvest_buttons_from_temp_section(section, button_type) -> list:
    """
    Detach child buttons from a temporary section, then schedule section deletion.

    macOS: suppress the parentless section first (``WA_DontShowOnScreen``).
    Windows/Linux: hide and removeWidget only.
    """
    buttons = []
    if section is None:
        return buttons
    if is_macos():
        suppress_orphan_window(section)
    else:
        hide_before_layout_detach(section)
    section_layout = section.layout() if hasattr(section, 'layout') else None
    for btn in section.findChildren(button_type):
        hide_before_layout_detach(btn)
        if section_layout is not None:
            section_layout.removeWidget(btn)
        buttons.append(btn)
    try:
        section.deleteLater()
    except Exception:
        pass
    return buttons


def attach_and_show(layout, widget, *add_args) -> None:
    """Add ``widget`` to ``layout`` then show only if parented."""
    if layout is None or widget is None:
        return
    layout.addWidget(widget, *add_args)
    show_when_parented(widget)


def prepare_park_holder(holder) -> None:
    """
    Prepare a hidden park parent for reparented controls.

    Holders must already have a real parent (page/widget). Always hide +
    ``WA_DontShowOnScreen`` so Windows Feature Selection keeps its existing
    park behavior; Interpretability parks stay off-screen too.
    """
    if holder is None:
        return
    holder.hide()
    try:
        holder.setAttribute(_qt_wa_dont_show_on_screen(), True)
    except Exception:
        pass


def park_widget(widget, holder) -> None:
    """
    Move ``widget`` under a hidden park ``holder`` without a top-level flash.

    Logic lives here so Interpretability / Feature Selection only call this API.
    """
    if widget is None or holder is None:
        return
    prepare_park_holder(holder)
    detach_from_layout(widget)
    widget.setParent(holder)
    widget.hide()
