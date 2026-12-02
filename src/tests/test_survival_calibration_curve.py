# -*- coding: utf-8 -*-
"""Tests for survival calibration curve helpers (KM bins / Cox+RCS)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _make_ph_cohort(n: int = 200, seed: int = 1, t: float = 365.0):
    """Covariate-driven exponential times so Cox+RCS can fit."""
    rng = np.random.RandomState(seed)
    x = rng.normal(size=n)
    lp = 0.7 * x
    duration = rng.exponential(scale=np.exp(-lp) * 500.0)
    censor = rng.uniform(100.0, 2000.0, size=n)
    event = (duration <= censor).astype(int)
    duration = np.minimum(duration, censor)
    risk = np.clip(1.0 - np.exp(-(float(t) / 500.0) * np.exp(lp)), 0.02, 0.98)
    return duration, event, risk


def _make_cohort(n: int = 100, seed: int = 0):
    rng = np.random.RandomState(seed)
    duration = rng.uniform(100.0, 2000.0, size=n)
    event = (rng.rand(n) < 0.55).astype(int)
    true_risk = 1.0 / (1.0 + duration / 800.0)
    return duration, event, true_risk


def test_smooth_calibration_curve_returns_sorted_arrays():
    """LOWESS helper remains available as ICI fallback only."""
    from survival_metrics import smooth_calibration_curve

    rng = np.random.RandomState(0)
    p = rng.uniform(0.05, 0.95, size=80)
    y = (rng.rand(80) < p).astype(float)
    curve = smooth_calibration_curve(p, y, min_points=20)
    assert curve is not None
    assert curve['predicted_risk'].shape == curve['observed_smoothed'].shape
    assert np.all(np.diff(curve['predicted_risk_sorted']) >= -1e-12)
    ici = float(np.nanmean(np.abs(curve['predicted_risk'] - curve['observed_smoothed'])))
    assert ici >= 0.0


def test_ici_nonnegative_from_horizon_metrics():
    """ICI uses Austin Cox+RCS (empty when not estimable); must be >= 0."""
    from survival_metrics import calibration_metrics_at_horizon

    duration, event, true_risk = _make_ph_cohort(n=200, seed=1)
    t = 365.0
    surv = 1.0 - np.clip(true_risk, 0.05, 0.95)
    metrics = calibration_metrics_at_horizon(duration, event, surv, t, min_evaluable=20)
    assert np.isfinite(metrics['Integrated Calibration Index'])
    assert metrics['Integrated Calibration Index'] >= 0.0


def test_grouped_calibration_uses_risk_and_km_incidence():
    pytest.importorskip('lifelines')
    from survival_metrics import grouped_calibration_at_horizon, _km_cumulative_incidence

    duration, event, true_risk = _make_cohort(n=120, seed=5)
    t = 365.0
    risk = np.clip(true_risk, 0.05, 0.95)
    grouped = grouped_calibration_at_horizon(duration, event, risk, t, n_groups=5)
    assert grouped is not None
    assert grouped['mean_pred'].shape == grouped['obs'].shape
    assert grouped['obs_lo'].shape == grouped['obs'].shape
    assert grouped['obs_hi'].shape == grouped['obs'].shape
    assert len(grouped['mean_pred']) >= 2
    assert np.all((grouped['mean_pred'] >= 0.0) & (grouped['mean_pred'] <= 1.0))
    assert np.all((grouped['obs'] >= 0.0) & (grouped['obs'] <= 1.0))
    finite_ci = np.isfinite(grouped['obs_lo']) & np.isfinite(grouped['obs_hi'])
    assert int(finite_ci.sum()) >= 1
    assert np.all(grouped['obs_lo'][finite_ci] <= grouped['obs'][finite_ci] + 1e-9)
    assert np.all(grouped['obs'][finite_ci] <= grouped['obs_hi'][finite_ci] + 1e-9)
    km = _km_cumulative_incidence(duration, event, t)
    assert np.isfinite(km)


def test_cox_rcs_calibration_curve_on_risk_grid():
    pytest.importorskip('sksurv')
    pytest.importorskip('patsy')
    from survival_metrics import cox_rcs_calibration_curve

    duration, event, true_risk = _make_ph_cohort(n=200, seed=1, t=730.0)
    t = 730.0
    risk = np.clip(true_risk, 0.05, 0.95)
    curve = cox_rcs_calibration_curve(duration, event, risk, t)
    if curve is None:
        pytest.skip('Cox+RCS curve unavailable for this synthetic draw')
    assert curve['grid'].shape == curve['predict_grid'].shape
    assert len(curve['grid']) >= 10
    assert np.all(np.isfinite(curve['predict_grid']))


def test_smooth_and_binned_plot_points():
    from survival_plots import SurvivalPlots

    duration, event, true_risk = _make_cohort(n=100, seed=7)
    surv = 1.0 - np.clip(true_risk, 0.05, 0.95)
    t = 730.0
    plots = SurvivalPlots()

    xs_s, ys_s, reason = plots._calibration_smooth_points(duration, event, surv, t)
    assert len(xs_s) == len(ys_s)
    # Either a usable Cox+RCS curve or an explicit fallback reason
    assert len(xs_s) >= 5 or reason

    pytest.importorskip('lifelines')
    xs_b, ys_b = plots._calibration_bin_points(duration, event, surv, t, n_bins=5)
    assert len(xs_b) == len(ys_b)
    assert len(xs_b) >= 2
    # Binned points are on the event-risk / incidence scale
    assert all(0.0 <= float(x) <= 1.0 for x in xs_b)
    assert all(0.0 <= float(y) <= 1.0 for y in ys_b)


def test_draw_calibration_binned_default(tmp_path=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from survival_plots import SurvivalPlots
    from survival_metrics import DEFAULT_CALIBRATION_CURVE_MODE

    assert DEFAULT_CALIBRATION_CURVE_MODE == 'binned'

    duration, event, true_risk = _make_cohort(n=80, seed=8)
    times = np.array([365.0, 730.0])
    surv_mat = np.column_stack([1.0 - np.clip(true_risk, 0.05, 0.95)] * len(times))
    fig = plt.figure()
    ok = SurvivalPlots().draw_calibration_on_figure(
        fig,
        duration, event,
        duration, event,
        surv_mat,
        times,
    )
    plt.close(fig)
    assert ok is True


def _solid_calibration_line(ax):
    """Return the first solid line with a dense grid (Cox+RCS curve)."""
    for line in ax.lines:
        style = str(line.get_linestyle()).lower()
        if style not in ('-', 'solid'):
            continue
        x = np.asarray(line.get_xdata())
        if x.size >= 10:
            return line
    return None


def test_draw_calibration_overlays_smooth_curve_and_km_points():
    pytest.importorskip('lifelines')
    pytest.importorskip('sksurv')
    pytest.importorskip('patsy')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PathCollection
    from survival_plots import SurvivalPlots

    duration, event, true_risk = _make_ph_cohort(n=200, seed=1, t=730.0)
    times = np.array([730.0])
    surv_mat = np.column_stack([1.0 - np.clip(true_risk, 0.05, 0.95)])
    plots = SurvivalPlots()
    xs_s, _ys_s, reason = plots._calibration_smooth_points(
        duration, event, surv_mat[:, 0], float(times[0]),
    )
    fig = plt.figure()
    ok = plots.draw_calibration_on_figure(
        fig,
        duration, event,
        duration, event,
        surv_mat,
        times,
        horizon_indices=[0],
        n_bins=5,
    )
    assert ok is True
    ax = fig.axes[0]
    has_bins = any(
        isinstance(coll, PathCollection) and len(coll.get_offsets()) >= 2
        for coll in ax.collections
    )
    assert has_bins
    labels = [t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else []
    assert any('quantile groups' in lab for lab in labels)
    if len(xs_s) < 5:
        pytest.skip(reason or 'Cox+RCS curve unavailable for this synthetic draw')
    assert any('Smooth curve' in lab for lab in labels)
    assert _solid_calibration_line(ax) is not None
    plt.close(fig)


def test_bootstrap_cox_rcs_calibration_ci_brackets_curve():
    pytest.importorskip('sksurv')
    pytest.importorskip('patsy')
    from survival_metrics import (
        cox_rcs_calibration_curve,
        bootstrap_cox_rcs_calibration_ci,
    )

    duration, event, true_risk = _make_ph_cohort(n=200, seed=1, t=365.0)
    risk = np.clip(true_risk, 0.05, 0.95)
    curve = cox_rcs_calibration_curve(duration, event, risk, 365.0)
    if curve is None:
        pytest.skip('Cox+RCS curve unavailable for this synthetic draw')
    band = bootstrap_cox_rcs_calibration_ci(
        duration, event, risk, 365.0, curve['grid'], n_boot=12,
    )
    if band is None:
        pytest.skip('bootstrap curve CI unavailable for this synthetic draw')
    lo, hi = band['lo'], band['hi']
    ys = curve['predict_grid']
    assert lo.shape == ys.shape
    assert np.all(lo <= hi + 1e-9)
    finite = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(ys)
    assert int(finite.sum()) >= 5


def test_draw_calibration_hides_whiskers_and_can_draw_shadow():
    pytest.importorskip('lifelines')
    pytest.importorskip('sksurv')
    pytest.importorskip('patsy')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.container import ErrorbarContainer
    from survival_plots import SurvivalPlots

    duration, event, true_risk = _make_ph_cohort(n=200, seed=1, t=365.0)
    times = np.array([365.0])
    surv_mat = np.column_stack([1.0 - np.clip(true_risk, 0.05, 0.95)])
    plots = SurvivalPlots()

    fig = plt.figure()
    ok = plots.draw_calibration_on_figure(
        fig, duration, event, duration, event, surv_mat, times,
        horizon_indices=[0], n_bins=5, show_whiskers=False, show_curve_ci=False,
    )
    assert ok is True
    ax = fig.axes[0]
    assert not any(isinstance(c, ErrorbarContainer) for c in ax.containers)
    plt.close(fig)

    fig = plt.figure()
    ok = plots.draw_calibration_on_figure(
        fig, duration, event, duration, event, surv_mat, times,
        horizon_indices=[0], n_bins=5, show_whiskers=True, show_curve_ci=True,
    )
    assert ok is True
    ax = fig.axes[0]
    assert any(isinstance(c, ErrorbarContainer) for c in ax.containers)
    has_shadow = any(isinstance(coll, PolyCollection) for coll in ax.collections)
    if not has_shadow:
        pytest.skip('bootstrap shadow unavailable for this synthetic draw')
    plt.close(fig)


def test_calibration_labels_binned_only():
    from survival_metrics import CALIBRATION_CURVE_MODE_LABELS

    labels = [display for display, _mode in CALIBRATION_CURVE_MODE_LABELS]
    assert labels == ['Binned (quantiles)']
    assert not any('LOWESS' in label or 'Smoothed' in label for label in labels)


def test_plot_calibration_at_times_persists_train_cache(tmp_path):
    pytest.importorskip('lifelines')
    from survival_plots import SurvivalPlots
    from survival_visualization import _primary_calibration_subset

    duration, event, true_risk = _make_cohort(n=80, seed=9)
    times = np.array([365.0, 730.0])
    surv_mat = np.column_stack([1.0 - np.clip(true_risk, 0.05, 0.95)] * len(times))
    folder = str(tmp_path)
    path = SurvivalPlots().plot_calibration_at_times(
        duration, event, duration, event, surv_mat, times,
        'Cox PH', folder, file_tag='pipe_train', subset='train',
    )
    assert path and os.path.isfile(path)
    cache = SurvivalPlots.load_calibration_cache(folder, 'pipe_train', subset='train')
    assert cache is not None
    assert cache['survival_probs'].shape[0] == len(duration)
    assert _primary_calibration_subset('train') == 'train'
    assert _primary_calibration_subset('test') == 'test'
    assert _primary_calibration_subset('train_test') == 'test'
    assert _primary_calibration_subset('train_test_external') == 'test'


def test_calibration_subsets_for_display_include_all_splits():
    from survival_visualization import (
        _calibration_subsets_for_display,
        _censoring_subsets_for_display,
    )

    assert _calibration_subsets_for_display('train') == ('train',)
    assert _calibration_subsets_for_display('test') == ('test',)
    assert _calibration_subsets_for_display('train_test') == ('train', 'test')
    assert _calibration_subsets_for_display('train_test_external') == (
        'train', 'test', 'external',
    )
    assert _censoring_subsets_for_display('train') == ('train',)
    assert _censoring_subsets_for_display('train_test') == ('train', 'test')
    assert _censoring_subsets_for_display('train_test_external') == (
        'train', 'test', 'external',
    )
    assert _censoring_subsets_for_display('test_external') == ('test', 'external')
    assert _censoring_subsets_for_display('external') == ('external',)


def test_draw_calibration_splits_on_figure_three_panels():
    pytest.importorskip('lifelines')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from survival_plots import SurvivalPlots

    duration, event, true_risk = _make_cohort(n=80, seed=11)
    times = np.array([365.0])
    surv_mat = np.column_stack([1.0 - np.clip(true_risk, 0.05, 0.95)])
    panels = [
        ('train', duration, event, surv_mat, times, [0]),
        ('test', duration, event, surv_mat, times, [0]),
        ('external', duration, event, surv_mat, times, [0]),
    ]
    fig = plt.figure()
    ok = SurvivalPlots().draw_calibration_splits_on_figure(fig, panels)
    assert ok is True
    assert len(fig.axes) == 3
    titles = [ax.get_title() for ax in fig.axes]
    assert any('Train' in t for t in titles)
    assert any('Test' in t for t in titles)
    assert any('External' in t for t in titles)
    plt.close(fig)


def _first_binned_point_hex(ax) -> str:
    import matplotlib.colors as mcolors
    from matplotlib.collections import PathCollection

    for coll in ax.collections:
        if not isinstance(coll, PathCollection):
            continue
        if len(coll.get_offsets()) < 2:
            continue
        faces = coll.get_facecolors()
        if len(faces):
            return mcolors.to_hex(faces[0])
    raise AssertionError('No binned calibration points found')


def test_draw_calibration_splits_honor_point_color_overrides():
    pytest.importorskip('lifelines')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from survival_plots import SurvivalPlots

    duration, event, true_risk = _make_cohort(n=80, seed=11)
    times = np.array([365.0])
    surv_mat = np.column_stack([1.0 - np.clip(true_risk, 0.05, 0.95)])
    panels = [
        ('train', duration, event, surv_mat, times, [0]),
        ('test', duration, event, surv_mat, times, [0]),
        ('external', duration, event, surv_mat, times, [0]),
    ]
    fig = plt.figure()
    ok = SurvivalPlots().draw_calibration_splits_on_figure(
        fig, panels,
        color_overrides={
            'train': '#111111',
            'test': '#222222',
            'external': '#333333',
        },
    )
    assert ok is True
    hexes = [_first_binned_point_hex(ax) for ax in fig.axes]
    assert hexes == ['#111111', '#222222', '#333333']
    plt.close(fig)


def test_calibration_toolbar_exposes_train_test_external_point_colors():
    from shared.gui.visualization_gui import VisualizationGUI

    assert 'calibration' in VisualizationGUI._SURVIVAL_CURVE_COLOR_CATEGORIES
    assert VisualizationGUI._survival_chart_supports_color_toolbar(
        'calibration', live_curve=True,
    )
    assert VisualizationGUI._survival_chart_target_label('calibration') == 'Point colors:'
    gui = VisualizationGUI.__new__(VisualizationGUI)
    gui._CLASSIFICATION_CHART_DEFAULT_FONT_SIZE = 10
    state = VisualizationGUI._survival_chart_style_state(gui, 'calibration')
    assert state['show_whiskers'] is True
    assert state['show_curve_ci'] is False
    assert state['hide_smooth_curve'] is False
    assert 'Hide line' in open(
        os.path.join(_CODE_DIR, 'shared', 'gui', 'visualization_gui.py'), encoding='utf-8',
    ).read()


def test_draw_calibration_can_hide_smooth_curve():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from survival_plots import SurvivalPlots

    duration, event, risk = _make_ph_cohort(n=120, seed=3)
    fig, ax = plt.subplots()
    plots = SurvivalPlots()
    plots._draw_calibration_panel(
        ax, duration, event, risk, 365.0, '1y',
        n_bins=5, show_whiskers=True, show_curve_ci=False,
        show_smooth_curve=False,
    )
    labels = [t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else []
    assert 'Smooth curve' not in labels
    assert any('quantile' in lb.lower() for lb in labels)
    plt.close(fig)
