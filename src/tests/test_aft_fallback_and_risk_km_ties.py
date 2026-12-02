# -*- coding: utf-8 -*-
"""AFT QQ/P-P fallback from the CSV never crashes (plot unavailable instead).
Risk-group KM uses a tie-aware split so a frequent risk at the cut still gives two groups."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import survival_visualization as sv  # noqa: E402
from survival_plots import SurvivalPlots  # noqa: E402


def test_aft_fallbacks_are_guarded():
    src = inspect.getsource(sv)
    assert src.count('AFT plot fallback failed') == 2  # QQ and P-P
    assert 'AFT comparison fallback failed' in src
    for fn in ('_compute_aft_qq_points', '_compute_aft_probability_points'):
        i = src.index(f'pts = plots.{fn}(aft, cohort_df, model_name)')
        assert 'try:' in src[i - 60:i]


def test_ties_at_cut_still_split():
    rng = np.random.default_rng(0)
    n = 100
    risk = np.r_[np.full(60, 0.5), np.full(40, 0.3)]  # median 0.5 is also the max: <= puts all in Low
    d = rng.uniform(1, 100, n)
    e = (rng.random(n) < 0.6).astype(int)
    fig, ax = plt.subplots()
    ok = SurvivalPlots()._render_risk_stratified_km_on_axes(ax, d, e, risk, subset='test')
    labels = [t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else []
    plt.close(fig)
    assert ok
    assert any('Low risk (<' in t for t in labels) and any('High risk (>=' in t for t in labels)
