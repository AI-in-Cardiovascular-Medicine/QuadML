# -*- coding: utf-8 -*-
"""Risk-group KM uses the training-set median cut and at-risk counts."""
from __future__ import annotations

import os
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_train_median_differs_from_test_median():
    from survival_plots import SurvivalPlots

    train_risk = np.array([0.0, 0.0, 10.0, 10.0])
    test_risk = np.array([1.0, 2.0, 3.0, 8.0])
    train_thr = SurvivalPlots.median_risk_threshold(train_risk)
    assert train_thr == 5.0
    assert list(test_risk <= train_thr) == [True, True, True, False]
    assert list(test_risk <= np.median(test_risk)) == [True, True, False, False]


def test_persist_risk_km_cache_stores_train_threshold(tmp_path=None):
    from survival_plots import SurvivalPlots

    folder = tempfile.mkdtemp(prefix='risk_km_thr_')
    duration = np.array([10.0, 20.0, 30.0, 40.0])
    event = np.array([1, 0, 1, 0])
    train_risk = np.array([0.0, 0.0, 10.0, 10.0])
    test_risk = np.array([1.0, 2.0, 3.0, 8.0])
    thr = SurvivalPlots.median_risk_threshold(train_risk)
    SurvivalPlots.persist_risk_km_cache(
        folder, 'sid', duration, event, train_risk, subset='train', risk_threshold=thr,
    )
    SurvivalPlots.persist_risk_km_cache(
        folder, 'sid', duration, event, test_risk, subset='test', risk_threshold=thr,
    )
    train_cache = SurvivalPlots.load_risk_km_cache(folder, 'sid', subset='train')
    test_cache = SurvivalPlots.load_risk_km_cache(folder, 'sid', subset='test')
    assert SurvivalPlots.risk_threshold_from_cache(train_cache) == 5.0
    assert SurvivalPlots.risk_threshold_from_cache(test_cache) == 5.0
    assert SurvivalPlots.resolve_train_risk_threshold(train_cache, test_cache) == 5.0


def test_draw_risk_km_uses_train_threshold_and_at_risk_row():
    from survival_plots import SurvivalPlots

    rng = np.random.default_rng(7)
    n = 24
    duration = rng.uniform(5, 400, size=n)
    event = rng.integers(0, 2, size=n)
    train_risk = np.concatenate([np.full(12, 0.2), np.full(12, 0.8)])
    test_risk = np.concatenate([np.full(16, 0.25), np.full(8, 0.9)])
    thr = SurvivalPlots.median_risk_threshold(train_risk)
    plots = SurvivalPlots()
    fig = plt.figure(figsize=(8, 6))
    ok = plots.draw_risk_stratified_km_on_figure(
        fig, duration, event, test_risk, subset='test', risk_threshold=thr,
    )
    assert ok
    legend_labels = []
    for ax in fig.get_axes():
        legend = ax.get_legend()
        if legend is not None:
            legend_labels.extend(t.get_text() for t in legend.get_texts())
    joined = ' '.join(legend_labels).lower()
    assert 'train median' in joined
    fig.canvas.draw()
    at_risk_bits = []
    for ax in fig.get_axes():
        at_risk_bits.extend(t.get_text() for t in ax.get_xticklabels())
        at_risk_bits.extend(t.get_text() for t in ax.get_yticklabels())
        at_risk_bits.extend(t.get_text() for t in ax.texts)
    assert any('at risk' in str(t).lower() for t in at_risk_bits)
    plt.close(fig)


def test_draw_risk_km_train_test_panels_use_split_colors_and_font():
    from survival_plots import SurvivalPlots

    rng = np.random.default_rng(3)
    n = 24
    duration = rng.uniform(5, 200, size=n)
    event = rng.integers(0, 2, size=n)
    train_risk = np.concatenate([np.full(12, 0.2), np.full(12, 0.8)])
    test_risk = np.concatenate([np.full(12, 0.25), np.full(12, 0.9)])
    thr = SurvivalPlots.median_risk_threshold(train_risk)
    plots = SurvivalPlots()
    fig = plt.figure(figsize=(14, 7))
    ok = plots.draw_risk_km_panels_on_figure(
        fig,
        [
            ('train', duration, event, train_risk),
            ('test', duration, event, test_risk),
        ],
        risk_threshold=thr,
        color_overrides={'train': '#123456', 'test': '#fedcba'},
        font_size=11,
    )
    assert ok
    titled = [ax for ax in fig.axes if (ax.get_title() or '').startswith('Risk-stratified')]
    assert len(titled) == 2
    titles = [ax.get_title() for ax in titled]
    assert any('Train' in t for t in titles)
    assert any('Test' in t for t in titles)
    assert titled[0].title.get_fontsize() >= 11
    train_ax = next(ax for ax in titled if 'Train' in ax.get_title())
    line_colors = [ln.get_color() for ln in train_ax.get_lines() if ln.get_label() != '_nolegend_']
    assert line_colors
    plt.close(fig)


def test_risk_km_toolbar_includes_font_and_train_test_colors():
    from shared.gui.visualization_gui import VisualizationGUI

    assert 'risk_km' in VisualizationGUI._SURVIVAL_CURVE_COLOR_CATEGORIES
    assert VisualizationGUI._survival_chart_supports_color_toolbar(
        'risk_km', live_curve=True,
    )
    assert VisualizationGUI._survival_toolbar_show_legend('risk_km')
    assert VisualizationGUI._survival_toolbar_role_labels('risk_km', 'train_test') is None
    assert VisualizationGUI._survival_toolbar_role_labels('risk_km', 'train_external') is None
    labels = VisualizationGUI._survival_toolbar_role_labels('risk_km', 'test')
    assert labels['train'] == 'Low risk'
    assert labels['test'] == 'High risk'


def _cox_row():
    return {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_median',
    }


def test_risk_km_plot_paths_include_train_external(tmp_path=None):
    from survival_visualization import plot_paths_for_category, storage_id_from_row

    root = tempfile.mkdtemp(prefix='risk_km_te_png_')
    row = _cox_row()
    sid = storage_id_from_row(row)
    train_dir = os.path.join(root, row['Survival Model'])
    ext_dir = os.path.join(root, 'external_folder', row['Survival Model'])
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(ext_dir, exist_ok=True)
    train_png = os.path.join(train_dir, f'risk_group_km_train_{sid}.png')
    ext_png = os.path.join(ext_dir, f'risk_group_km_external_{sid}.png')
    for path in (train_png, ext_png):
        with open(path, 'wb') as handle:
            handle.write(b'\x89PNG\r\n')

    pairs = plot_paths_for_category(row, root, 'risk_km', subset_key='train_external')
    paths = [path for _, path in pairs]
    assert train_png in paths
    assert ext_png in paths
    assert len(paths) == 2


def test_draw_live_risk_km_train_external_panels():
    from survival_plots import SurvivalPlots
    from survival_visualization import draw_live_line_ci_plot, storage_id_from_row

    root = tempfile.mkdtemp(prefix='risk_km_te_live_')
    row = _cox_row()
    sid = storage_id_from_row(row)
    train_dir = os.path.join(root, row['Survival Model'])
    ext_dir = os.path.join(root, 'external_folder', row['Survival Model'])
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(ext_dir, exist_ok=True)
    rng = np.random.default_rng(4)
    n = 20
    duration = rng.uniform(5, 200, size=n)
    event = rng.integers(0, 2, size=n)
    train_risk = np.concatenate([np.full(10, 0.2), np.full(10, 0.8)])
    ext_risk = np.concatenate([np.full(10, 0.3), np.full(10, 0.7)])
    thr = SurvivalPlots.median_risk_threshold(train_risk)
    SurvivalPlots.persist_risk_km_cache(
        train_dir, sid, duration, event, train_risk, subset='train', risk_threshold=thr,
    )
    SurvivalPlots.persist_risk_km_cache(
        ext_dir, sid, duration, event, ext_risk, subset='external', risk_threshold=thr,
    )

    fig = plt.figure(figsize=(14, 7))
    ok = draw_live_line_ci_plot(
        fig, row, root, 'risk_km', subset_key='train_external',
    )
    assert ok
    titled = [ax for ax in fig.axes if (ax.get_title() or '').startswith('Risk-stratified')]
    titles = [ax.get_title() for ax in titled]
    assert any('Train' in t for t in titles)
    assert any('External' in t for t in titles)
    plt.close(fig)
