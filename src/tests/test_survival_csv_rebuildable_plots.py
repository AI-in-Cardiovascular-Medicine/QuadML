# -*- coding: utf-8 -*-
"""CSV-rebuildable plots skipped; curve PNGs opt-in; NPZ caches always for Visualization."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_config import (  # noqa: E402
    CSV_REBUILDABLE_PLOT_TYPES,
    SEARCH_SAVED_PLOT_TYPES,
)


def test_csv_rebuildable_and_search_saved_plot_catalogs():
    assert 'C-index Bar' not in CSV_REBUILDABLE_PLOT_TYPES
    assert 'Calibration Metrics Bar' in CSV_REBUILDABLE_PLOT_TYPES
    for name in (
        'Right Censoring Timeline',
        'Risk Group Kaplan-Meier',
        'Calibration Plot',
        'AFT QQ Plot',
        'Kaplan-Meier Curve',
        'Nelson-Aalen Curve',
    ):
        assert name in SEARCH_SAVED_PLOT_TYPES
    assert CSV_REBUILDABLE_PLOT_TYPES.isdisjoint(SEARCH_SAVED_PLOT_TYPES)


def test_should_generate_plot_skips_pngs_when_selected_plots_empty():
    """GUI default selected_plots=[] skips search-time curve PNGs (NPZ still written)."""
    from search_survival import SearchMethodSurvival

    class _Probe(SearchMethodSurvival):
        def __init__(self):
            self.selected_plots = []

    probe = _Probe.__new__(_Probe)
    probe.selected_plots = []

    assert probe.should_generate_plot('Calibration Metrics Bar') is False
    assert probe.should_generate_plot('Risk Group Kaplan-Meier') is False
    assert probe.should_generate_plot('Calibration Plot') is False
    assert probe.should_generate_plot('Right Censoring Timeline') is False
    assert probe.should_generate_plot('AFT QQ Plot') is False

    probe.selected_plots = ['Calibration Plot']
    assert probe.should_generate_plot('Calibration Plot') is True
    assert probe.should_generate_plot('Risk Group Kaplan-Meier') is False
    assert probe.should_generate_plot('AFT QQ Plot') is False

