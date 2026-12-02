# -*- coding: utf-8 -*-
"""Combination paging helpers for multi-pipeline metric charts."""
from shared.gui.visualization_gui import VisualizationGUI


def _csv(i: int, **metrics):
    data = {'Pipeline': f'P{i}'}
    data.update(metrics)
    return {'type': 'csv', 'data': data}


def test_combo_page_range_labels_and_counts():
    assert VisualizationGUI._combo_page_range_label(0, 10, 100) == '1–10'
    assert VisualizationGUI._combo_page_range_label(9, 10, 100) == '91–100'
    assert VisualizationGUI._combo_page_range_label(2, 10, 25) == '21–25'
    assert VisualizationGUI._combo_page_count(100, 10) == 10
    assert VisualizationGUI._combo_page_count(25, 10) == 3
    assert VisualizationGUI._combo_page_count(10, 10) == 1
    assert VisualizationGUI._combo_page_count(0, 10) == 1


def test_chart_supports_combo_paging():
    assert VisualizationGUI._chart_supports_combo_paging('accuracy')
    assert VisualizationGUI._chart_supports_combo_paging('mae')
    assert VisualizationGUI._chart_supports_combo_paging('calibration_curve')
    assert VisualizationGUI._chart_supports_combo_paging('decision_curve')
    assert VisualizationGUI._chart_supports_combo_paging('risk_vs_duration')
    assert VisualizationGUI._chart_supports_combo_paging('td_auc_horizon')
    assert VisualizationGUI._chart_supports_combo_paging('discrimination_metrics')
    assert VisualizationGUI._chart_supports_combo_paging('ibs')
    assert VisualizationGUI._chart_supports_combo_paging('td_auc')
    assert VisualizationGUI._chart_supports_combo_paging('aft_qq')
    assert VisualizationGUI._chart_supports_combo_paging('km')
    assert VisualizationGUI._chart_supports_combo_paging('na')
    assert VisualizationGUI._chart_supports_combo_paging('heatmap_mae')
    assert not VisualizationGUI._chart_supports_combo_paging('class_distribution')


def test_survival_overlay_charts_hide_order_when_paging():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 8)]
    for chart in ('aft_qq', 'km', 'na', 'td_auc_horizon'):
        style = {'font_size': 6}
        viz._init_combo_page_style_state(
            style, results, chart,
            data_type=VisualizationGUI._CHART_DATA_TRAIN_TEST,
        )
        assert style.get('combo_hide_order') is True
        assert style['combo_sort_mode'] == VisualizationGUI._COMBO_SORT_MODE_ORIGINAL
        assert style['combo_total'] == 7


def test_survival_bar_charts_init_combo_page_and_rank_options():
    """Pipelines-in-one-plot Survival bars get Page size / Combinations / Order."""
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 12)]
    data_type = VisualizationGUI._CHART_DATA_TRAIN_TEST

    for chart in ('discrimination_metrics', 'ibs', 'td_auc'):
        style = {'font_size': 6, 'show_values': True}
        viz._init_combo_page_style_state(style, results, chart, data_type=data_type)
        assert style['combo_total'] == 11
        assert style['combo_page_size'] == VisualizationGUI._COMBO_PAGE_SIZE_DEFAULT
        assert 'combo_sort_key' in style
        assert not style.get('combo_hide_order')

    disc_opts = viz._combo_rank_options_for_chart('discrimination_metrics', data_type)
    disc_keys = [k for k, _ in disc_opts]
    assert 'Harrell C-index | Test' in disc_keys
    assert 'Uno C-index | Test' in disc_keys

    ibs_opts = viz._combo_rank_options_for_chart('ibs', data_type)
    assert 'Integrated Brier Score | Test' in [k for k, _ in ibs_opts]

    td_opts = viz._combo_rank_options_for_chart('td_auc', data_type)
    assert 'td-AUC | Test' in [k for k, _ in td_opts]


def test_combo_rank_mean_td_auc_from_horizon_columns():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [
        _csv(
            1,
            **{
                'AUC 1y | Test': 0.60,
                'AUC 2y | Test': 0.70,
            },
        ),
        _csv(
            2,
            **{
                'AUC 1y | Test': 0.80,
                'AUC 2y | Test': 0.90,
            },
        ),
        _csv(3),
    ]
    style = {
        'combo_page_size': 10,
        'combo_total': 3,
        'combo_page': 0,
        'combo_sort_mode': VisualizationGUI._COMBO_SORT_MODE_TOP,
        'combo_sort_key': 'td-AUC | Test',
        'combo_chart_type': 'td_auc',
    }
    ranked = viz._slice_pipeline_results_for_combo_page(results, style)
    assert [r['data']['Pipeline'] for r in ranked] == ['P2', 'P1', 'P3']


def test_calibration_curve_default_page_size_and_rank_options():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 16)]
    style = {'font_size': 6, 'show_values': False}
    viz._init_combo_page_style_state(
        style, results, 'calibration_curve',
        data_type=VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    assert style['combo_page_size'] == 5
    assert style['combo_total'] == 15
    assert style['combo_sort_key'] == 'ECE Test'
    options = viz._combo_rank_options_for_chart(
        'calibration_curve', VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    keys = [k for k, _ in options]
    assert 'ECE Test' in keys
    assert 'Brier Score Test' in keys
    assert 'ECE External' in keys
    labels = [lbl for _, lbl in options]
    assert 'Best: Test ECE' in labels


def test_slice_pipeline_results_for_combo_page():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 26)]
    style = {
        'combo_page_size': 10,
        'combo_total': 25,
        'combo_page': 0,
        'combo_sort_mode': VisualizationGUI._COMBO_SORT_MODE_ORIGINAL,
    }
    page0 = viz._slice_pipeline_results_for_combo_page(results, style)
    assert len(page0) == 10
    assert page0[0]['data']['Pipeline'] == 'P1'
    assert page0[-1]['data']['Pipeline'] == 'P10'

    style['combo_page'] = 1
    page1 = viz._slice_pipeline_results_for_combo_page(results, style)
    assert len(page1) == 10
    assert page1[0]['data']['Pipeline'] == 'P11'

    style['combo_page'] = 2
    page2 = viz._slice_pipeline_results_for_combo_page(results, style)
    assert len(page2) == 5
    assert page2[0]['data']['Pipeline'] == 'P21'
    assert page2[-1]['data']['Pipeline'] == 'P25'


def test_slice_returns_all_when_under_page_size():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 8)]
    style = {
        'combo_page_size': 10,
        'combo_total': 7,
        'combo_page': 0,
        'combo_sort_mode': VisualizationGUI._COMBO_SORT_MODE_ORIGINAL,
    }
    assert viz._slice_pipeline_results_for_combo_page(results, style) is results


def test_configurable_page_size_slice():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 21)]
    style = {
        'combo_page_size': 5,
        'combo_total': 20,
        'combo_page': 1,
        'combo_sort_mode': VisualizationGUI._COMBO_SORT_MODE_ORIGINAL,
    }
    page = viz._slice_pipeline_results_for_combo_page(results, style)
    assert [r['data']['Pipeline'] for r in page] == [f'P{i}' for i in range(6, 11)]


def test_top_by_metric_ranks_then_pages():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [
        _csv(1, **{'Accuracy Test': 0.70}),
        _csv(2, **{'Accuracy Test': 0.95}),
        _csv(3, **{'Accuracy Test': 0.80}),
        _csv(4, **{'Accuracy Test': 0.90}),
        _csv(5, **{'Accuracy Test': 0.60}),
    ]
    style = {
        'combo_page_size': 2,
        'combo_total': 5,
        'combo_page': 0,
        'combo_sort_mode': VisualizationGUI._COMBO_SORT_MODE_TOP,
        'combo_sort_key': 'Accuracy Test',
    }
    page0 = viz._slice_pipeline_results_for_combo_page(results, style)
    assert [r['data']['Pipeline'] for r in page0] == ['P2', 'P4']

    style['combo_page'] = 1
    page1 = viz._slice_pipeline_results_for_combo_page(results, style)
    assert [r['data']['Pipeline'] for r in page1] == ['P3', 'P1']


def test_top_by_mae_lower_is_better():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [
        _csv(1, **{'MAE Test': 0.40}),
        _csv(2, **{'MAE Test': 0.10}),
        _csv(3, **{'MAE Test': 0.25}),
    ]
    style = {
        'combo_page_size': 10,
        'combo_total': 3,
        'combo_page': 0,
        'combo_sort_mode': VisualizationGUI._COMBO_SORT_MODE_TOP,
        'combo_sort_key': 'MAE Test',
    }
    ranked = viz._slice_pipeline_results_for_combo_page(results, style)
    assert [r['data']['Pipeline'] for r in ranked] == ['P2', 'P3', 'P1']


def test_rank_options_for_combined_metrics():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    options = viz._combo_rank_options_for_chart(
        'recall_precision', VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    keys = [k for k, _ in options]
    assert 'Recall Test' in keys
    assert 'Precision Test' in keys
    assert 'Recall Train' in keys
    assert 'Precision External' in keys
    labels = [lbl for _, lbl in options]
    assert any(lbl.startswith('Best: Test Recall') for lbl in labels)
    assert any('External' in lbl for lbl in labels)


def test_rank_options_include_external_for_single_metric():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    options = viz._combo_rank_options_for_chart(
        'roc_auc', VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    assert options == [
        ('ROC-AUC Test', 'Best: Test'),
        ('ROC-AUC Train', 'Best: Train'),
        ('ROC-AUC External', 'Best: External'),
    ]


def test_classification_rank_options_match_results_to_display():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    train_test = viz._combo_rank_options_for_chart(
        'accuracy',
        VisualizationGUI._CHART_DATA_TRAIN_TEST,
        rank_match_display_splits=True,
    )
    assert [label for _, label in train_test] == ['Best: Test', 'Best: Train']
    assert [key for key, _ in train_test] == ['Accuracy Test', 'Accuracy Train']

    all_splits = viz._combo_rank_options_for_chart(
        'accuracy',
        VisualizationGUI._CHART_DATA_ALL_SPLITS,
        rank_match_display_splits=True,
    )
    assert [label for _, label in all_splits] == [
        'Best: Test', 'Best: Train', 'Best: External',
    ]

    test_only = viz._combo_rank_options_for_chart(
        'accuracy',
        VisualizationGUI._CHART_DATA_TEST_ONLY,
        rank_match_display_splits=True,
    )
    assert test_only == [('Accuracy Test', 'Best: Test')]


def test_rank_options_short_labels_for_sensitivity():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    options = viz._combo_rank_options_for_chart(
        'sensitivity', VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    labels = [lbl for _, lbl in options]
    assert labels == ['Best: Test', 'Best: Train', 'Best: External']
    assert [key for key, _ in options] == [
        'Recall Test', 'Recall Train', 'Recall External',
    ]


def test_classification_chart_buttons_omit_sensitivity_and_rename_ppv():
    from types import SimpleNamespace

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(current_mode='classification')
    viz._classification_results_are_multiclass = lambda: False
    buttons = viz._get_chart_buttons_for_mode()
    ids = [item[1] for item in buttons]
    assert 'sensitivity' not in ids
    assert 'heatmap_sensitivity' not in ids
    assert 'recall' in ids
    assert 'heatmap_recall' in ids
    texts = {item[1]: item[0] for item in buttons}
    assert 'PPV' in texts['precision']
    assert 'PPV' in texts['heatmap_precision']
    assert 'Sensitivity' in texts['recall']
    assert 'Sensitivity' in texts['heatmap_recall']
    assert 'npv' in ids
    assert 'heatmap_npv' in ids
    assert 'NPV' in texts['npv']
    assert 'NPV' in texts['heatmap_npv']
    assert 'distribution' not in ids

    selected = viz._get_selected_chart_buttons_for_mode()
    selected_ids = [item[1] for item in selected]
    assert 'sensitivity_selected' not in selected_ids
    assert 'recall_selected' in selected_ids
    sel_texts = {item[1]: item[0] for item in selected}
    assert 'PPV' in sel_texts['precision_selected']
    assert 'Sensitivity' in sel_texts['recall_selected']
    assert 'npv_selected' in selected_ids
    assert 'NPV' in sel_texts['npv_selected']
    assert 'distribution_selected' not in selected_ids


def test_regression_chart_buttons_omit_metrics_comparison():
    from types import SimpleNamespace

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(current_mode='regression')
    ids = [item[1] for item in viz._get_chart_buttons_for_mode()]
    assert 'regression_metrics' not in ids
    assert 'regression_metrics_line' not in ids
    assert 'distribution' not in ids
    assert 'mae' in ids
    selected_ids = [item[1] for item in viz._get_selected_chart_buttons_for_mode()]
    assert 'regression_metrics_selected' not in selected_ids
    assert 'regression_metrics_line_selected' not in selected_ids
    assert 'distribution_selected' not in selected_ids
    assert 'mae_selected' in selected_ids


def test_sensitivity_metric_readers_fall_back_to_recall():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    row = {'Recall Train': 0.8, 'Recall Test': 0.7}
    assert viz._safe_get_numeric(row, 'Sensitivity Train') == 0.8
    assert viz._safe_get_numeric(row, 'Sensitivity Test') == 0.7
    old_row = {'Sensitivity Train': 0.6, 'Sensitivity Test': 0.5}
    assert viz._safe_get_numeric(old_row, 'Recall Train') == 0.6
    names = viz._classification_heatmap_metric_names(
        'heatmap_sensitivity', VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    assert names == ['Recall Train', 'Recall Test']


def test_npv_heatmap_metric_names_and_binary_only_filter():
    from types import SimpleNamespace

    viz = VisualizationGUI.__new__(VisualizationGUI)
    viz.parent = SimpleNamespace(current_mode='classification')
    names = viz._classification_heatmap_metric_names(
        'heatmap_npv', VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    assert names == ['NPV Train', 'NPV Test']
    assert 'npv' in viz._CLASSIFICATION_BINARY_ONLY_CHART_TYPES
    assert 'heatmap_npv' in viz._CLASSIFICATION_BINARY_ONLY_CHART_TYPES
    viz._classification_results_are_multiclass = lambda: True
    hidden = {item[1] for item in viz._get_chart_buttons_for_mode()}
    assert 'npv' not in hidden
    assert 'heatmap_npv' not in hidden
    assert 'specificity' not in hidden


def test_init_combo_page_style_state():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 23)]
    style = {'font_size': 7, 'show_values': True}
    viz._init_combo_page_style_state(
        style, results, 'accuracy', data_type=VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    assert style['combo_page_size'] == 10
    assert style['combo_total'] == 22
    assert style['combo_page'] == 0
    assert style['combo_sort_mode'] == VisualizationGUI._COMBO_SORT_MODE_ORIGINAL
    assert style['combo_sort_key'] == 'Accuracy Test'
    assert style['combo_chart_type'] == 'accuracy'

    style_skip = {'font_size': 7}
    viz._init_combo_page_style_state(style_skip, results, 'class_distribution')
    assert 'combo_total' not in style_skip


def test_risk_vs_duration_default_page_size_is_curve_size():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = [_csv(i) for i in range(1, 16)]
    style = {'font_size': 6, 'show_values': False}
    viz._init_combo_page_style_state(
        style, results, 'risk_vs_duration',
        data_type=VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    assert style['combo_page_size'] == 5
    assert style['combo_total'] == 15
    assert viz._combo_page_start_index(style) == 0
    style['combo_page'] = 1
    assert viz._combo_page_start_index(style) == 5
    page1 = viz._slice_pipeline_results_for_combo_page(results, style)
    assert [r['data']['Pipeline'] for r in page1] == [f'P{i}' for i in range(6, 11)]


def _heatmap_csv(clf, scaler, fs, acc_test):
    return {
        'type': 'csv',
        'data': {
            'Classifier': clf,
            'Scaling Method': scaler,
            'Feature Selection': fs,
            'Accuracy Test': acc_test,
            'Accuracy Train': acc_test + 0.1,
        },
    }


def test_heatmap_page_counts_unique_model_scaler_rows():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = []
    for i, clf in enumerate(('DT', 'LR', 'XGB', 'NB')):
        results.append(_heatmap_csv(clf, 'StdSc', 'SelMod', 0.4 + i * 0.01))
        results.append(_heatmap_csv(clf, 'StdSc', 'SelPct', 0.3 + i * 0.01))
    style = {}
    viz._init_combo_page_style_state(
        style, results, 'heatmap_accuracy',
        data_type=VisualizationGUI._CHART_DATA_TRAIN_TEST,
    )
    assert style['combo_total'] == 4
    assert style['combo_page_size'] == 10


def test_heatmap_page_keeps_all_feature_selection_cells():
    viz = VisualizationGUI.__new__(VisualizationGUI)
    results = []
    for clf in ('DT', 'LR', 'XGB', 'NB'):
        results.append(_heatmap_csv(clf, 'StdSc', 'SelMod', 0.5))
        results.append(_heatmap_csv(clf, 'StdSc', 'SelPct', 0.4))
    style = {
        'combo_page_size': 2,
        'combo_page': 0,
        'combo_chart_type': 'heatmap_accuracy',
        'combo_sort_mode': VisualizationGUI._COMBO_SORT_MODE_ORIGINAL,
    }
    page0 = viz._slice_pipeline_results_for_combo_page(results, style)
    clfs = {r['data']['Classifier'] for r in page0}
    fs = {(r['data']['Classifier'], r['data']['Feature Selection']) for r in page0}
    assert clfs == {'DT', 'LR'}
    assert fs == {
        ('DT', 'SelMod'), ('DT', 'SelPct'),
        ('LR', 'SelMod'), ('LR', 'SelPct'),
    }
    assert len(page0) == 4

    style['combo_page'] = 1
    page1 = viz._slice_pipeline_results_for_combo_page(results, style)
    assert {r['data']['Classifier'] for r in page1} == {'XGB', 'NB'}
    assert len(page1) == 4


def test_classification_bars_use_external_color_override():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    viz = VisualizationGUI.__new__(VisualizationGUI)
    train, test, ext = viz._resolve_split_bar_colors(
        classification=True,
        color_overrides={'train': '#111111', 'test': '#222222', 'external': '#abcdef'},
    )
    assert (train, test, ext) == ('#111111', '#222222', '#abcdef')
    _t, _x, default_ext = viz._resolve_split_bar_colors(classification=True)
    assert default_ext == VisualizationGUI._CLASSIFICATION_BAR_EXTERNAL_COLOR
    assert viz._external_legend_label('Train Accuracy', 'External') == 'External Accuracy'

    fig, ax = plt.subplots()
    try:
        viz._plot_classification_train_test_bars(
            ax, ['P1'], [0.8], [0.7],
            VisualizationGUI._CHART_DATA_ALL_SPLITS,
            train_label='Train Accuracy',
            test_label='Test Accuracy',
            external_values=[0.6],
            color_overrides={'train': '#111111', 'test': '#222222', 'external': '#abcdef'},
            ylabel='Accuracy',
            title='Accuracy',
            show_values=False,
        )
        colors = {to_hex(patch.get_facecolor()) for patch in ax.patches}
        assert '#abcdef' in colors
        assert '#111111' in colors
        assert '#222222' in colors
    finally:
        plt.close(fig)
