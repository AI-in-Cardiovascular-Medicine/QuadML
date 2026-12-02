# -*- coding: utf-8 -*-
"""Docs / analyzer titles for dynamic horizon plot IDs."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
_SHARED_DIR = os.path.join(_CODE_DIR, 'shared')
for _path in (_CODE_DIR, _SURVIVAL_DIR, _SHARED_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_plot_analyzer_title_for_dynamic_ids():
    from shared.interpretability.interpretability_plot_analyzer import _plot_title

    title = _plot_title('survival_lime_local@30')
    assert '30' in title
    assert 'SurvivalLIME' in title or 'survival' in title.lower()

    title2 = _plot_title('survshap_summary@90')
    assert '90' in title2 or '90d' in title2

    # Legacy still works
    assert '1y' in _plot_title('survshap_summary_1y').lower() or '1 year' in _plot_title('pdp_survival_1y').lower()


def test_interpretability_plot_label_dynamic_fallback():
    from survival_interpretability import interpretability_plot_label

    label = interpretability_plot_label(
        'SurvivalLIME', 'survival_lime_table@180', 'survival',
    )
    assert '180' in label or '180d' in label
