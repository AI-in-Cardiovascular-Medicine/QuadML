# -*- coding: utf-8 -*-
"""AFT color restyle from cache and C-index show-values wiring."""
from __future__ import annotations

import os
import sys
import tempfile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV = os.path.join(_CODE, 'survival_analysis')
for path in (_CODE, _SURV):
    if path not in sys.path:
        sys.path.insert(0, path)

from survival_plots import SurvivalPlots  # noqa: E402


def test_aft_qq_array_draw_applies_custom_colors():
    plots = SurvivalPlots()
    fig = plt.figure()
    fitted = np.linspace(100, 500, 20)
    empirical = fitted + np.linspace(-20, 20, 20)
    ok = plots.draw_aft_qq_arrays_on_figure(
        fig, fitted, empirical,
        point_color='#00FF00',
        reference_color='#FF00FF',
    )
    assert ok
    ax = fig.axes[0]
    face = ax.collections[0].get_facecolor()[0]
    # green-ish face
    assert face[1] > face[0] and face[1] > face[2]
    line_color = ax.lines[0].get_color()
    assert line_color.lower() in ('#ff00ff', 'magenta') or (
        isinstance(line_color, (tuple, list, np.ndarray)) and float(line_color[0]) > 0.9
    )
    plt.close(fig)


def test_aft_qq_cache_roundtrip_restyle(tmp_path=None):
    plots = SurvivalPlots()
    folder = tempfile.mkdtemp() if tmp_path is None else str(tmp_path)
    sid = 'Z-Sc_LNAFT_SKB_test'
    fitted = np.linspace(50, 200, 15)
    empirical = fitted * 1.05
    path = SurvivalPlots.persist_aft_qq_cache(folder, sid, fitted, empirical, subset='train')
    assert path and os.path.isfile(path)
    cache = SurvivalPlots.load_aft_qq_cache(folder, sid, subset='train')
    assert cache is not None
    fig = plt.figure()
    assert plots.draw_aft_qq_arrays_on_figure(
        fig, cache['fitted'], cache['empirical'],
        point_color='#E53935',
        reference_color='#1565C0',
    )
    face = fig.axes[0].collections[0].get_facecolor()[0]
    assert face[0] > face[1]  # red-ish
    plt.close(fig)


def test_c_index_show_values_annotates_bars():
    plots = SurvivalPlots()
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ok = plots.draw_c_index_bar_on_axes(
        ax,
        ['FS\nA', 'FS\nB'],
        [0.71, 0.66],
        train_values=[0.80, 0.77],
        show_values=True,
        font_size=8,
    )
    assert ok
    texts = [t.get_text() for t in ax.texts]
    assert any('0.71' in t or '0.710' in t for t in texts)
    assert any('0.80' in t or '0.800' in t for t in texts)
    plt.close(fig)


def test_c_index_hide_values_has_no_annotations():
    plots = SurvivalPlots()
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ok = plots.draw_c_index_bar_on_axes(
        ax,
        ['FS\nA'],
        [0.71],
        train_values=[0.80],
        show_values=False,
        font_size=8,
    )
    assert ok
    assert len(ax.texts) == 0
    plt.close(fig)


def test_c_index_bar_includes_external_split():
    import pandas as pd

    plots = SurvivalPlots()
    df = pd.DataFrame([
        {
            'Survival Model': 'Cox PH',
            'Feature Selection': 'SKB',
            'Scaling Method': 'Std',
            'Imputation Algorithm': 'Mean',
            'Harrell C-index | Train': 0.80,
            'Harrell C-index | Test': 0.70,
            'Harrell C-index | External': 0.65,
        },
    ])
    fig = plt.figure()
    ok = plots.draw_model_c_index_comparison_on_figure(
        fig, df, 'Cox PH',
        splits=('Train', 'Test', 'External'),
        show_values=True,
    )
    assert ok
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert 'Train' in legend
    assert 'Test' in legend
    assert 'External' in legend
    plt.close(fig)


def test_aft_qq_cache_roundtrip_test_subset(tmp_path):
    sid = 'pipe_test'
    fitted = np.linspace(50, 200, 15)
    empirical = fitted * 1.05
    path = SurvivalPlots.persist_aft_qq_cache(
        str(tmp_path), sid, fitted, empirical, subset='test',
    )
    assert path and os.path.isfile(path)
    cache = SurvivalPlots.load_aft_qq_cache(str(tmp_path), sid, subset='test')
    assert cache is not None
    assert len(cache['fitted']) == 15
    assert SurvivalPlots.load_aft_qq_cache(str(tmp_path), sid, subset='train') is None


def test_draw_live_aft_qq_train_and_test_panels(tmp_path):
    from survival_visualization import draw_live_aft_plot, storage_id_from_row

    data = {
        'Survival Model': 'Weibull AFT',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_mean',
    }
    sid = storage_id_from_row(data)
    model_dir = tmp_path / 'Weibull AFT'
    model_dir.mkdir()
    SurvivalPlots.persist_aft_qq_cache(
        str(model_dir), sid,
        np.linspace(50, 200, 15), np.linspace(55, 210, 15),
        subset='train',
    )
    SurvivalPlots.persist_aft_qq_cache(
        str(model_dir), sid,
        np.linspace(40, 180, 12), np.linspace(38, 175, 12),
        subset='test',
    )
    fig = plt.figure(figsize=(10, 4))
    ok = draw_live_aft_plot(
        fig, data, str(tmp_path), 'aft_qq', subset_key='train_test',
    )
    assert ok
    titles = ' '.join(ax.get_title() or '' for ax in fig.axes)
    assert 'Train' in titles
    assert 'Test' in titles
    plt.close(fig)


def test_draw_aft_compare_overlays_selected_pipelines(tmp_path):
    from survival_visualization import draw_aft_compare_on_figure, storage_id_from_row

    data_a = {
        'Survival Model': 'Weibull AFT',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_mean',
    }
    data_b = {
        'Survival Model': 'Weibull AFT',
        'Feature Selection': 'PCA',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_mean',
    }
    cox = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_mean',
    }
    model_dir = tmp_path / 'Weibull AFT'
    model_dir.mkdir()
    SurvivalPlots.persist_aft_qq_cache(
        str(model_dir), storage_id_from_row(data_a),
        np.linspace(50, 200, 15), np.linspace(55, 210, 15),
        subset='test',
    )
    SurvivalPlots.persist_aft_qq_cache(
        str(model_dir), storage_id_from_row(data_b),
        np.linspace(40, 180, 12), np.linspace(42, 190, 12),
        subset='test',
    )
    fig = plt.figure(figsize=(8, 5))
    ok = draw_aft_compare_on_figure(
        fig,
        [('#1', data_a), ('#2', data_b), ('#3', cox)],
        str(tmp_path),
        'aft_qq',
        splits=('test',),
        pipeline_colors=('#e74c3c', '#27ae60'),
    )
    assert ok
    ax = fig.axes[0]
    assert len(ax.collections) == 2
    titles = ' '.join(a.get_title() or '' for a in fig.axes)
    assert 'QQ' in titles or 'qq' in titles.lower()
    plt.close(fig)


def test_draw_aft_compare_empty_without_aft_models():
    from survival_visualization import draw_aft_compare_on_figure

    fig = plt.figure()
    ok = draw_aft_compare_on_figure(
        fig,
        [('#1', {'Survival Model': 'Cox Proportional Hazards'})],
        '.',
        'aft_qq',
        splits=('test',),
    )
    assert ok is False
    assert fig.axes
    plt.close(fig)
