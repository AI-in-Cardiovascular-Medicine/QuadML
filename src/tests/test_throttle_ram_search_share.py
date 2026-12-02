# -*- coding: utf-8 -*-
"""The RAM throttle compares the search's own memory use with the user's RAM budget,
so other applications alone do not reduce parallelism. System RAM at 90% or more
still forces a reduction."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.search.parallel_config import (  # noqa: E402
    AdaptiveThrottlePolicy,
    AdaptiveThrottleState,
    recommend_parallelism_deltas,
    throttle_ram_used_pct,
)


def _policy():
    return AdaptiveThrottlePolicy(sample_interval_s=0.0, decrease_cooldown_s=0.0,
                                  red_hold_samples=1, orange_hold_samples=1)


def _state():
    return AdaptiveThrottleState(user_max_outer=8, current_outer=8, user_ram_limit_pct=50.0,
                                 user_cpu_limit_pct=90.0, cpu_budget=16, current_inner=2)


def _outer_delta(snap):
    state = _state()
    out, _ = recommend_parallelism_deltas(
        state, ram_used_pct=throttle_ram_used_pct(snap, state.user_ram_limit_pct),
        cpu_used_pct=50.0, now_ts=10.0, policy=_policy(),
    )
    return out


def test_other_apps_do_not_reduce_outer():
    # 55% machine RAM (browser, IDE...), search itself uses 10%: budget 50% not reached.
    assert _outer_delta({'ram_used_pct': 55.0, 'app_ram_pct': 10.0}) >= 0


def test_search_over_budget_reduces_outer():
    assert _outer_delta({'ram_used_pct': 70.0, 'app_ram_pct': 55.0}) == -1


def test_system_guard_reduces_outer():
    assert _outer_delta({'ram_used_pct': 93.0, 'app_ram_pct': 10.0}) == -1


def test_fallback_to_system_when_no_app_ram():
    assert throttle_ram_used_pct({'ram_used_pct': 55.0, 'app_ram_pct': None}, 50.0) == 55.0
    assert throttle_ram_used_pct({'ram_used_pct': None, 'app_ram_pct': None}, 50.0) is None
