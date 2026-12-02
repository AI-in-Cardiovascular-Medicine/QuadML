# -*- coding: utf-8 -*-
"""Dynamic horizon plot IDs (base@days) + legacy 1y/3y aliases."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_encode_horizon_plot_id():
    from survival_interpretability import encode_horizon_plot_id

    assert encode_horizon_plot_id('survival_lime_local', 30) == 'survival_lime_local@30'
    assert encode_horizon_plot_id('survshap_summary', 365.0) == 'survshap_summary@365'
    assert encode_horizon_plot_id('pdp_survival', 90.5) == 'pdp_survival@90.5'


def test_parse_dynamic_and_legacy_ids():
    from survival_interpretability import parse_horizon_plot_id, is_horizon_plot_id

    base, days = parse_horizon_plot_id('survival_lime_local@90')
    assert base == 'survival_lime_local'
    assert days == 90.0

    base, days = parse_horizon_plot_id('survshap_summary_1y')
    assert base == 'survshap_summary'
    assert days == 365.0

    base, days = parse_horizon_plot_id('survival_lime_local_3y')
    assert base == 'survival_lime_local'
    assert days == 1095.0

    base, days = parse_horizon_plot_id('survshap_waterfall_1y')
    assert base == 'survshap_waterfall'
    assert days == 365.0

    assert parse_horizon_plot_id('survshap_horizon_heatmap') == (None, None)
    assert parse_horizon_plot_id('survival_lime_native_bar') == (None, None)
    assert is_horizon_plot_id('ice_survival@180')
    assert not is_horizon_plot_id('ice_plot')


def test_encode_parse_roundtrip():
    from survival_interpretability import encode_horizon_plot_id, parse_horizon_plot_id

    for base, days in (
        ('survshap_summary', 30.0),
        ('survival_lime_table', 180.0),
        ('pdp_survival', 365.0),
        ('ice_survival', 1095.0),
    ):
        pid = encode_horizon_plot_id(base, days)
        b2, d2 = parse_horizon_plot_id(pid)
        assert b2 == base
        assert abs(float(d2) - days) < 1e-9


def test_nearest_horizon_time():
    from survival_interpretability import nearest_horizon_time

    avail = [30.0, 90.0, 180.0, 365.0]
    assert nearest_horizon_time(avail, 90.0) == 90.0
    assert nearest_horizon_time(avail, 95.0, tol=1.0) == 90.0  # closest
    assert nearest_horizon_time(avail, 91.0, tol=2.0) == 90.0
    assert nearest_horizon_time([], 90.0) is None
