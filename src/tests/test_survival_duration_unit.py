# -*- coding: utf-8 -*-
"""An explicit duration unit overrides the duration-column-name check and the
max/median magnitude heuristic, either of which can misread short,
month-scale follow-up as years.

SurvivalColumnRoles.duration_unit states the unit; normalize_duration_to_days
uses it and falls back to infer_duration_unit (name token, then max <= 50 /
median <= 25 read as 'years') only when it is None/'auto'. Also covers
resolving 'auto' once from training so external data does not re-guess.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from survival_validation import (  # noqa: E402
    SurvivalColumnRoles,
    duration_unit_from_column_name,
    infer_duration_unit,
    normalize_duration_to_days,
    resolve_roles_duration_unit,
)


def test_heuristic_misreads_short_month_scale_followup_as_years():
    """The exact failure mode: short follow-up recorded in
    months (max 24, median 12) also satisfies "max <= 50, median <= 25"."""
    months = pd.Series([1.0, 6.0, 12.0, 18.0, 24.0])
    assert infer_duration_unit(months) == 'years'  # the heuristic's blind spot
    converted, did_convert = normalize_duration_to_days(months)  # no explicit unit
    assert did_convert
    assert converted.iloc[-1] == 24.0 * 365.25  # wrong: treated as 24 years


def test_explicit_months_unit_avoids_the_misread():
    months = pd.Series([1.0, 6.0, 12.0, 18.0, 24.0])
    converted, did_convert = normalize_duration_to_days(months, unit='months')
    assert did_convert
    assert converted.iloc[-1] == 24.0 * (365.25 / 12.0)  # correct: about 730 days


def test_explicit_days_unit_never_converts_even_if_heuristic_would_fire():
    small_days = pd.Series([1.0, 10.0, 20.0, 30.0, 40.0])  # would heuristically look like years
    assert infer_duration_unit(small_days) == 'years'
    converted, did_convert = normalize_duration_to_days(small_days, unit='days')
    assert not did_convert
    assert list(converted) == list(small_days)


def test_explicit_years_unit_matches_the_heuristic_for_genuine_years():
    years = pd.Series([1.0, 10.0, 20.0, 30.0, 40.0])
    auto_converted, _ = normalize_duration_to_days(years)
    explicit_converted, _ = normalize_duration_to_days(years, unit='years')
    assert list(auto_converted) == list(explicit_converted)


def test_auto_or_none_unit_falls_back_to_heuristic():
    years = pd.Series([1.0, 10.0, 20.0, 30.0, 40.0])
    none_result, _ = normalize_duration_to_days(years, unit=None)
    auto_result, _ = normalize_duration_to_days(years, unit='auto')
    assert list(none_result) == list(auto_result)


def test_survival_column_roles_default_duration_unit_is_none():
    roles = SurvivalColumnRoles(duration_column='t', event_column='e')
    assert roles.duration_unit is None


def test_large_values_are_never_converted_regardless_of_unit_argument():
    days_like = pd.Series([100.0, 500.0, 1000.0, 2000.0])
    converted, did_convert = normalize_duration_to_days(days_like)
    assert not did_convert
    assert list(converted) == list(days_like)


def test_resolve_roles_duration_unit_fixes_auto_from_training_data_only():
    """Once resolved from training, external data must not re-guess on its
    own magnitude -- otherwise train and external could silently disagree."""
    roles = SurvivalColumnRoles(duration_column='t', event_column='e')  # unit=None (auto)
    years_like_training = pd.Series([1.0, 10.0, 20.0, 30.0, 40.0])
    resolved = resolve_roles_duration_unit(roles, years_like_training)
    assert resolved.duration_unit == 'years'

    # External data that would, on its own magnitude, look like days instead.
    days_like_external = pd.Series([100.0, 500.0, 1000.0, 2000.0])
    assert infer_duration_unit(days_like_external) is None  # would resolve to 'days' alone
    external_converted, did_convert = normalize_duration_to_days(
        days_like_external, unit=resolved.duration_unit,
    )
    assert did_convert
    assert list(external_converted) == list(days_like_external * 365.25)


def test_resolve_roles_duration_unit_leaves_explicit_unit_untouched():
    roles = SurvivalColumnRoles(duration_column='t', event_column='e', duration_unit='months')
    training = pd.Series([1.0, 10.0, 20.0, 30.0, 40.0])  # would heuristically look like years
    resolved = resolve_roles_duration_unit(roles, training)
    assert resolved.duration_unit == 'months'


def test_duration_unit_from_column_name_matches_whole_tokens_only():
    assert duration_unit_from_column_name('fu_months') == 'months'
    assert duration_unit_from_column_name('os_years') == 'years'
    assert duration_unit_from_column_name('duration_days') == 'days'
    assert duration_unit_from_column_name('time_to_event') is None
    assert duration_unit_from_column_name('today_count') is None  # 'day' must not match inside 'today'


def test_infer_duration_unit_prefers_column_name_over_magnitude():
    """A column explicitly named '..._months' must not be misread as years
    even though its magnitude (max 24, median 12) fits the years heuristic."""
    months = pd.Series([1.0, 6.0, 12.0, 18.0, 24.0])
    assert infer_duration_unit(months) == 'years'  # magnitude alone: the blind spot
    assert infer_duration_unit(months, column_name='fu_months') == 'months'  # name wins


def test_resolve_roles_duration_unit_uses_duration_column_name():
    roles = SurvivalColumnRoles(duration_column='fu_months', event_column='e')
    months = pd.Series([1.0, 6.0, 12.0, 18.0, 24.0])
    resolved = resolve_roles_duration_unit(roles, months)
    assert resolved.duration_unit == 'months'


def test_explicit_weeks_unit_converts_by_seven():
    weeks = pd.Series([1.0, 4.0, 10.0])
    converted, did_convert = normalize_duration_to_days(weeks, unit='weeks')
    assert did_convert
    assert list(converted) == [7.0, 28.0, 70.0]


def test_weeks_detected_from_column_name():
    for name in ('time_weeks', 'fu_wk', 'week', 'os_wks'):
        assert duration_unit_from_column_name(name) == 'weeks'
    assert infer_duration_unit(pd.Series([2.0, 8.0, 30.0]), column_name='time_weeks') == 'weeks'
