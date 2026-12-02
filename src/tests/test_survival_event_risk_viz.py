# -*- coding: utf-8 -*-
"""Event-risk histograms r(T)=1-S(T) and per-horizon ICI bars."""
from __future__ import annotations

import os
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_calibration_metric_from_row_horizon():
    from survival_plots import SurvivalPlots

    row = {
        'Integrated Calibration Index | Test': 0.05,
        'Integrated Calibration Index 1y | Test': 0.02,
        'Integrated Calibration Index 5y | Test': 0.08,
        'Mean Calibration | Train': 1.10,
        'Mean Calibration 1y | Train': 0.95,
    }
    assert SurvivalPlots.calibration_metric_from_row(
        row, 'Integrated Calibration Index', 'Test',
    ) == 0.05
    assert SurvivalPlots.calibration_metric_from_row(
        row, 'Integrated Calibration Index', 'Test', horizon_label='1y',
    ) == 0.02
    assert SurvivalPlots.calibration_metric_from_row(
        row, 'Mean Calibration', 'Train', horizon_label='1y',
    ) == 0.95


def test_calibration_metric_average_falls_back_to_horizons():
    from survival_plots import SurvivalPlots

    row = {
        'Calibration Slope 17d | Train': 0.8,
        'Calibration Slope 30d | Train': 1.2,
        'Calibration Slope 17d | External': 0.9,
        'Calibration Slope 30d | External': 1.1,
    }
    train = SurvivalPlots.calibration_metric_from_row(row, 'Calibration Slope', 'Train')
    ext = SurvivalPlots.calibration_metric_from_row(row, 'Calibration Slope', 'External')
    assert abs(train - 1.0) < 1e-9
    assert abs(ext - 1.0) < 1e-9


def test_persist_and_plot_event_risk_histogram(tmp_path=None):
    from survival_plots import SurvivalPlots
    from survival_visualization import draw_risk_score_analysis_plot, storage_id_from_row

    folder = tempfile.mkdtemp(prefix='event_risk_viz_')
    rng = np.random.default_rng(0)
    n = 40
    times = np.array([365.0, 730.0])
    surv = np.clip(rng.uniform(0.4, 0.95, size=(n, 2)), 0.0, 1.0)
    duration = rng.uniform(50.0, 800.0, size=n)
    event = rng.integers(0, 2, size=n)

    data = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'None',
        'Scaling Method': 'None',
        'Imputation Algorithm': 'None',
    }
    sid = storage_id_from_row(data)
    model_dir = os.path.join(folder, 'Cox Proportional Hazards')
    os.makedirs(model_dir, exist_ok=True)
    SurvivalPlots.persist_event_risk_cache(
        model_dir, sid, duration, event, surv, times, subset='test',
    )
    SurvivalPlots.persist_event_risk_cache(
        model_dir, sid, duration, event, surv, times, subset='train',
    )

    cache = SurvivalPlots.load_event_risk_cache(model_dir, sid, subset='test')
    assert cache is not None
    assert cache['surv'].shape == (n, 2)

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_hist_test',
        horizon_selection='1y (t=365d)',
    )
    assert ok is True
    ax = fig.axes[0]
    assert 'P(T<=t)' in ax.get_xlabel()
    assert '1y' in ax.get_title()
    assert ax.get_xlim()[0] < 0.05
    assert ax.get_xlim()[1] > 0.95
    plt.close(fig)


def test_risk_vs_duration_follows_results_to_display():
    from survival_plots import SurvivalPlots
    from survival_visualization import (
        atomic_splits_for_survival_plot,
        draw_risk_score_analysis_plot,
        storage_id_from_row,
    )

    assert atomic_splits_for_survival_plot('risk_vs_duration') == {
        'train', 'test', 'external',
    }

    folder = tempfile.mkdtemp(prefix='event_risk_duration_')
    rng = np.random.default_rng(1)
    n = 30
    times = np.array([365.0, 730.0])
    surv = np.clip(rng.uniform(0.3, 0.9, size=(n, 2)), 0.0, 1.0)
    duration = rng.uniform(20.0, 400.0, size=n)
    event = rng.integers(0, 2, size=n)
    data = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'None',
        'Scaling Method': 'None',
        'Imputation Algorithm': 'None',
    }
    sid = storage_id_from_row(data)
    model_dir = os.path.join(folder, 'Cox Proportional Hazards')
    ext_dir = os.path.join(folder, 'external_folder', 'Cox Proportional Hazards')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(ext_dir, exist_ok=True)
    SurvivalPlots.persist_event_risk_cache(
        model_dir, sid, duration, event, surv, times, subset='train',
    )
    SurvivalPlots.persist_event_risk_cache(
        model_dir, sid, duration * 1.1, event, surv, times, subset='test',
    )
    SurvivalPlots.persist_event_risk_cache(
        ext_dir, sid, duration * 0.8, event, surv, times, subset='external',
    )

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_vs_duration',
        horizon_selection='1y (t=365d)',
        subset_key='train',
    )
    assert ok is True
    assert len(fig.axes) == 1
    assert fig.axes[0].get_title().startswith('Train')
    plt.close(fig)

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_vs_duration',
        horizon_selection='1y (t=365d)',
        subset_key='train_test',
    )
    assert ok is True
    assert len(fig.axes) == 2
    titles = [ax.get_title() for ax in fig.axes]
    assert any(t.startswith('Train') for t in titles)
    assert any(t.startswith('Test') for t in titles)
    plt.close(fig)

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_vs_duration',
        horizon_selection='1y (t=365d)',
        subset_key='train_test',
        overlay_splits=True,
    )
    assert ok is True
    assert len(fig.axes) == 1
    plt.close(fig)

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_vs_duration',
        horizon_selection='1y (t=365d)',
        subset_key='external',
    )
    assert ok is True
    assert len(fig.axes) == 1
    assert fig.axes[0].get_title().startswith('External')
    plt.close(fig)


def test_risk_distribution_follows_results_to_display():
    from survival_plots import SurvivalPlots
    from survival_visualization import (
        atomic_splits_for_survival_plot,
        draw_risk_score_analysis_plot,
        storage_id_from_row,
    )

    assert atomic_splits_for_survival_plot('risk_distribution') == {
        'train', 'test', 'external',
    }

    folder = tempfile.mkdtemp(prefix='event_risk_hist_ext_')
    rng = np.random.default_rng(3)
    n = 30
    times = np.array([365.0, 730.0])
    surv = np.clip(rng.uniform(0.3, 0.9, size=(n, 2)), 0.0, 1.0)
    duration = rng.uniform(20.0, 400.0, size=n)
    event = rng.integers(0, 2, size=n)
    data = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'None',
        'Scaling Method': 'None',
        'Imputation Algorithm': 'None',
    }
    sid = storage_id_from_row(data)
    model_dir = os.path.join(folder, 'Cox Proportional Hazards')
    ext_dir = os.path.join(folder, 'external_folder', 'Cox Proportional Hazards')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(ext_dir, exist_ok=True)
    SurvivalPlots.persist_event_risk_cache(
        model_dir, sid, duration, event, surv, times, subset='train',
    )
    SurvivalPlots.persist_event_risk_cache(
        model_dir, sid, duration * 1.1, event, surv, times, subset='test',
    )
    SurvivalPlots.persist_event_risk_cache(
        ext_dir, sid, duration * 0.8, event, surv, times, subset='external',
    )

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_hist_external',
        horizon_selection='1y (t=365d)',
    )
    assert ok is True
    assert fig.axes[0].get_title().startswith('External')
    plt.close(fig)

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_hist_test_external',
        horizon_selection='1y (t=365d)',
    )
    assert ok is True
    assert 'Test vs External' in fig.axes[0].get_title()
    plt.close(fig)

    fig = plt.figure()
    ok = draw_risk_score_analysis_plot(
        fig, data, folder, 'risk_hist_all',
        horizon_selection='1y (t=365d)',
    )
    assert ok is True
    assert 'Train vs Test vs External' in fig.axes[0].get_title()
    plt.close(fig)


def test_risk_vs_duration_compare_overlays_all_combos():
    from survival_plots import SurvivalPlots
    from survival_visualization import (
        apply_solo_pipeline_filter,
        draw_risk_vs_duration_compare_on_figure,
        storage_id_from_row,
    )

    folder = tempfile.mkdtemp(prefix='event_risk_compare_')
    rng = np.random.default_rng(2)
    n = 20
    times = np.array([365.0, 730.0])
    combo_rows = []
    for i, model in enumerate(('Cox Proportional Hazards', 'Weibull AFT')):
        data = {
            'Survival Model': model,
            'Feature Selection': 'None',
            'Scaling Method': 'None',
            'Imputation Algorithm': 'None',
        }
        sid = storage_id_from_row(data)
        model_dir = os.path.join(folder, model)
        os.makedirs(model_dir, exist_ok=True)
        surv = np.clip(rng.uniform(0.3, 0.9, size=(n, 2)), 0.0, 1.0)
        duration = rng.uniform(20.0, 400.0, size=n)
        event = rng.integers(0, 2, size=n)
        SurvivalPlots.persist_event_risk_cache(
            model_dir, sid, duration, event, surv, times, subset='test',
        )
        combo_rows.append((f'#{i + 1}', data))

    fig = plt.figure()
    ok = draw_risk_vs_duration_compare_on_figure(
        fig, combo_rows, folder,
        splits=('test',),
        horizon_selection='1y (t=365d)',
    )
    assert ok is True
    assert len(fig.axes) == 1
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert '#1' in labels
    assert '#2' in labels
    plt.close(fig)

    solo = apply_solo_pipeline_filter(
        combo_rows, solo_pipeline=True, solo_pipeline_id='#2',
    )
    assert [label for label, _data in solo] == ['#2']
    fig = plt.figure()
    ok = draw_risk_vs_duration_compare_on_figure(
        fig, solo, folder,
        splits=('test',),
        horizon_selection='1y (t=365d)',
    )
    assert ok is True
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert '#2' in labels
    assert '#1' not in labels
    plt.close(fig)


def test_draw_calibration_metric_bar_uses_horizon_in_title():
    from survival_plots import SurvivalPlots

    df = pd.DataFrame([
        {
            'Survival Model': 'Cox Proportional Hazards',
            'Feature Selection': 'SKB',
            'Scaling Method': 'StdSc',
            'Imputation Algorithm': 'Simplmp(med)',
            'Integrated Calibration Index | Test': 0.06,
            'Integrated Calibration Index | Train': 0.04,
            'Integrated Calibration Index 1y | Test': 0.02,
            'Integrated Calibration Index 1y | Train': 0.01,
        },
    ])
    fig = plt.figure()
    ok = SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig, df, 'Cox Proportional Hazards',
        metric_name='Integrated Calibration Index',
        ideal=0.0,
        horizon_label='1y',
    )
    assert ok is True
    ax = fig.axes[0]
    assert '1y' in ax.get_title()
    plt.close(fig)


def test_calibration_metric_bars_honor_results_to_display_split():
    import pandas as pd
    from survival_plots import SurvivalPlots

    df = pd.DataFrame([
        {
            'Survival Model': 'CoxPH',
            'Feature Selection': 'None',
            'Scaling Method': 'None',
            'Imputation Algorithm': 'None',
            'Mean Calibration | Train': 0.9,
            'Mean Calibration | Test': 1.2,
        },
    ])
    fig = plt.figure()
    ok = SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig, df, 'CoxPH',
        metric_name='Mean Calibration',
        splits=('Train',),
    )
    assert ok is True
    legend = [t.get_text().lower() for t in fig.axes[0].get_legend().get_texts()]
    assert any('train' in t for t in legend)
    assert not any(t.strip() == 'test' or t.startswith('test') for t in legend)
    plt.close(fig)

    fig = plt.figure()
    ok = SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig, df, 'CoxPH',
        metric_name='Mean Calibration',
        splits=('Test',),
    )
    assert ok is True
    legend = [t.get_text().lower() for t in fig.axes[0].get_legend().get_texts()]
    assert any('test' in t for t in legend)
    assert not any(t.strip() == 'train' or t.startswith('train') for t in legend)
    plt.close(fig)


def test_calibration_metric_bars_skip_uncalculated_external():
    import pandas as pd
    from survival_plots import SurvivalPlots

    df = pd.DataFrame([
        {
            'Survival Model': 'CoxPH',
            'Feature Selection': 'None',
            'Scaling Method': 'None',
            'Imputation Algorithm': 'None',
            'Mean Calibration | Train': 0.9,
            'Mean Calibration | Test': 1.2,
        },
    ])
    fig = plt.figure()
    ok = SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig, df, 'CoxPH',
        metric_name='Mean Calibration',
        splits=('External',),
    )
    assert ok is False
    plt.close(fig)

    fig = plt.figure()
    ok = SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig, df, 'CoxPH',
        metric_name='Mean Calibration',
        splits=('Train', 'Test', 'External'),
    )
    assert ok is True
    legend = [t.get_text().lower() for t in fig.axes[0].get_legend().get_texts()]
    assert any('train' in t for t in legend)
    assert any('test' in t for t in legend)
    assert not any('external' in t for t in legend)
    plt.close(fig)
    from survival_visualization import titled_splits_for_subset_key

    assert titled_splits_for_subset_key('train') == ('Train',)
    assert titled_splits_for_subset_key('test') == ('Test',)
    assert titled_splits_for_subset_key('train_test') == ('Train', 'Test')
    assert titled_splits_for_subset_key('external') == ('External',)
    assert titled_splits_for_subset_key('test_external') == ('Test', 'External')


def test_calibration_metric_bar_y_axis_from_zero_starts_at_zero():
    import pandas as pd
    from survival_plots import SurvivalPlots

    df = pd.DataFrame([
        {
            'Survival Model': 'CoxPH',
            'Feature Selection': 'None',
            'Scaling Method': 'None',
            'Imputation Algorithm': 'None',
            'Mean Calibration | Train': 0.95,
            'Mean Calibration | Test': 1.11,
        },
    ])
    fig = plt.figure()
    ok = SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig, df, 'CoxPH',
        metric_name='Mean Calibration',
        splits=('Train', 'Test'),
        y_axis_from_zero=True,
    )
    assert ok is True
    assert fig.axes[0].get_ylim()[0] == 0.0
    plt.close(fig)


def test_single_pipeline_calibration_metric_bar_requires_multi_split():
    import pandas as pd
    from survival_visualization import (
        calibration_metric_bar_needs_multi_split,
        draw_live_calibration_metrics_bar,
    )

    assert calibration_metric_bar_needs_multi_split('test') is True
    assert calibration_metric_bar_needs_multi_split('external') is True
    assert calibration_metric_bar_needs_multi_split('train_test') is False
    assert calibration_metric_bar_needs_multi_split('test_external') is False

    row = {
        'Survival Model': 'CoxPH',
        'Feature Selection': 'None',
        'Scaling Method': 'None',
        'Imputation Algorithm': 'None',
        'Mean Calibration | Test': 1.11,
    }
    fig = plt.figure()
    ok = draw_live_calibration_metrics_bar(
        fig,
        [{'type': 'csv', 'data': row}],
        '',
        row,
        metric_name='Mean Calibration',
        subset_key='test',
    )
    assert ok is True
    text = ' '.join(t.get_text() for t in fig.axes[0].texts)
    assert 'at least two cohorts' in text.lower()
    plt.close(fig)

    fig = plt.figure()
    ok = draw_live_calibration_metrics_bar(
        fig,
        [{'type': 'csv', 'data': row}],
        '',
        row,
        metric_name='Mean Calibration',
        subset_key='test',
        require_multi_split=False,
    )
    assert ok is True
    assert fig.axes[0].patches
    plt.close(fig)
