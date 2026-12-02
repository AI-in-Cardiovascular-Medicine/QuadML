# -*- coding: utf-8 -*-
"""Unit tests for shared.plots.plot_analyzer dynamic analysis."""
from shared.plots.plot_analyzer import (
    analyze_plot,
    build_guided_recommendation,
    build_plot_catalog,
    collect_split_values,
    peer_rank,
    _find_metric_value,
)


def test_accuracy_analysis_includes_value_and_overfit_gap():
    row = {
        'Accuracy Train': 0.92,
        'Accuracy Test': 0.56,
        'Sensitivity Test': 0.40,
        'Specificity Test': 0.80,
        'F1-score Test': 0.45,
        'ROC-AUC Test': 0.61,
        'MCC Test': 0.22,
    }
    peers = [row, {'Accuracy Test': 0.70}, {'Accuracy Test': 0.50}]
    text = analyze_plot(
        mode='classification',
        plot_type='accuracy',
        kind='metric',
        split_key='train_test',
        row=row,
        all_rows=peers,
        dataset_context={'is_binary': True, 'majority_class_fraction': 0.55},
        pipeline_label='PipeA',
    )
    assert '56.00%' in text or '56.0%' in text
    assert '92.00%' in text or '92.0%' in text
    assert 'overfitting' in text.lower()
    assert 'majority' in text.lower()
    assert '#2 of 3' in text
    assert 'Practical reading' in text
    assert 'Peer range' in text or 'median' in text.lower()
    assert 'Suggested next checks' in text
    assert 'Bootstrap CIs' in text
    assert 'error rate' in text.lower() or 'wrong predictions' in text.lower()
    assert 'Guided recommendation' in text
    assert 'Verdict:' in text
    assert any(
        v in text
        for v in (
            'REJECT',
            'TRY ANOTHER PIPELINE',
            'RETUNE THRESHOLD',
            'CAUTIOUS KEEP',
            'KEEP',
        )
    )


def test_guided_recommendation_rejects_weak_overfit_classifier():
    row = {
        'Accuracy Train': 0.95,
        'Accuracy Test': 0.52,
        'ROC-AUC Test': 0.54,
        'F1-score Test': 0.40,
        'MCC Test': 0.05,
        'Sensitivity Test': 0.35,
    }
    text = build_guided_recommendation(
        mode='classification',
        plot_type='accuracy',
        kind='metric',
        split_key='train_test',
        row=row,
        all_rows=[row, {'Accuracy Test': 0.80}],
        dataset_context={'is_binary': True, 'majority_class_fraction': 0.55},
        pipeline_label='WeakPipe',
    )
    assert 'Guided recommendation' in text
    assert 'Verdict: REJECT' in text or 'Verdict: TRY ANOTHER PIPELINE' in text
    assert 'What to do next:' in text


def test_confusion_matrix_analysis_from_payload():
    import numpy as np

    cm = np.array([[80, 20], [30, 70]], dtype=float)
    text = analyze_plot(
        mode='classification',
        plot_type='confusion_matrix',
        kind='diagnostic',
        split_key='test',
        row={'Accuracy Test': 0.75},
        plot_payload={
            'matrices': {'test': cm},
            'class_names': ['Neg', 'Pos'],
        },
        pipeline_label='PipeCM',
    )
    assert 'Overall accuracy from CM' in text
    assert 'Top confusions' in text
    assert 'Neg' in text and 'Pos' in text
    assert 'Binary counts' in text
    assert 'F1=' in text


def test_confusion_matrix_default_is_compact_high_signal():
    import numpy as np

    cm = np.array([[80, 20], [30, 70]], dtype=float)
    text = analyze_plot(
        mode='classification',
        plot_type='confusion_matrix',
        kind='diagnostic',
        split_key='test',
        row={'Accuracy Test': 0.75},
        plot_payload={
            'matrices': {'test': cm},
            'class_names': ['Neg', 'Pos'],
        },
        pipeline_label='PipeCM',
    )
    assert 'F1=' in text
    assert 'Top confusions' in text
    assert 'Related Results metrics:' not in text


def test_missing_external_split_warns_user():
    row = {
        'Accuracy Test': 0.71,
        'Sensitivity Test': 0.65,
        'Specificity Test': 0.78,
        # no External metrics
    }
    text = analyze_plot(
        mode='classification',
        plot_type='accuracy',
        kind='metric',
        split_key='test_external',
        row=row,
        all_rows=[row],
        dataset_context={'is_binary': True},
        pipeline_label='PipeX',
    )
    assert 'Data availability warning' in text
    assert 'External' in text


def test_catalog_classification_skips_heatmaps():
    catalog = build_plot_catalog(
        'classification',
        classification_chart_buttons=[
            ('Accuracy Chart', 'accuracy', '#0', ''),
            ('Accuracy Heatmap', 'heatmap_accuracy', '#0', ''),
            ('Performance Distribution', 'distribution', '#0', ''),
        ],
        classification_plot_specs=[
            ('Confusion Matrix', 'confusion_matrix', '#0', ''),
            ('ROC Curve', 'roc_curve', '#0', ''),
        ],
    )
    types = {e['plot_type'] for e in catalog}
    assert 'accuracy' in types
    assert 'confusion_matrix' in types
    assert 'roc_curve' in types
    assert 'heatmap_accuracy' not in types
    assert 'distribution' not in types


def test_catalog_clustering_skips_metric_charts():
    catalog = build_plot_catalog(
        'clustering',
        clustering_chart_buttons=[
            ('Silhouette Chart', 'silhouette', '#0', ''),
            ('Calinski–Harabasz Chart', 'calinski_harabasz', '#0', ''),
            ('Davies–Bouldin Chart', 'davies_bouldin', '#0', ''),
            ('Metrics Comparison', 'clustering_metrics', '#0', ''),
        ],
        clustering_plot_specs=[
            ('Elbow Plot', 'elbow_plot', '#0', ''),
            ('Calinski–Harabasz Plot', 'calinski_harabasz_plot', '#0', ''),
            ('Davies–Bouldin Plot', 'davies_bouldin_plot', '#0', ''),
            ('Silhouette Histogram', 'silhouette_hist', '#0', ''),
            ('All Pipeline Plots', 'all_pipeline_plots', '#0', ''),
        ],
    )
    types = {e['plot_type'] for e in catalog}
    assert 'silhouette' not in types
    assert 'calinski_harabasz' not in types
    assert 'davies_bouldin' not in types
    assert 'clustering_metrics' not in types
    assert 'all_pipeline_plots' not in types
    assert 'elbow_plot' in types
    assert 'calinski_harabasz_plot' in types
    assert 'davies_bouldin_plot' in types
    assert 'silhouette_hist' in types


def test_collect_split_values_and_rank():
    row = {'MAE Test': 1.2, 'MAE Train': 0.8}
    vals = collect_split_values(row, 'MAE', 'train_test')
    assert vals['train'] == 0.8
    assert vals['test'] == 1.2
    rank = peer_rank(
        [row, {'MAE Test': 2.0}, {'MAE Test': 0.5}],
        'MAE',
        'test',
        1.2,
        higher_is_better=False,
    )
    assert rank == (2, 3)


def test_survival_risk_distribution_catalog_collapses_split_variants():
    from shared.plots.plot_analyzer import build_plot_catalog

    specs = [
        ('Risk Dist. (Train)', 'risk_hist_train', '#0', '', 'risk_hist_train'),
        ('Risk Dist. (Test)', 'risk_hist_test', '#0', '', 'risk_hist_test'),
        ('Risk Dist. (External)', 'risk_hist_external', '#0', '', 'risk_hist_external'),
        ('Train vs Test Risk', 'risk_comparison', '#0', '', 'risk_comparison'),
        ('Risk Group KM', 'risk_km', '#0', '', 'risk_km'),
    ]
    catalog = build_plot_catalog('survival', survival_plot_specs=specs)
    types = {e['plot_type'] for e in catalog}
    assert 'risk_distribution' in types
    assert 'risk_hist_train' not in types
    assert 'risk_hist_external' not in types
    assert 'risk_km' in types
    risk_entry = next(e for e in catalog if e['plot_type'] == 'risk_distribution')
    assert risk_entry['uses_split'] is True


def test_resolve_survival_analyzer_category_maps_splits():
    from shared.plots.plot_analyzer import resolve_survival_analyzer_category

    assert resolve_survival_analyzer_category('risk_distribution', 'train') == 'risk_hist_train'
    assert resolve_survival_analyzer_category('risk_distribution', 'test') == 'risk_hist_test'
    assert resolve_survival_analyzer_category('risk_distribution', 'train_test') == 'risk_comparison'
    assert resolve_survival_analyzer_category('risk_distribution', 'external') == 'risk_hist_external'
    assert resolve_survival_analyzer_category(
        'risk_distribution', 'test_external',
    ) == 'risk_hist_test_external'
    assert resolve_survival_analyzer_category(
        'risk_distribution', 'train_test_external',
    ) == 'risk_hist_all'
    assert resolve_survival_analyzer_category('km', 'train') == 'km_train'
    assert resolve_survival_analyzer_category('km', 'train_test') == 'km_both'
    assert resolve_survival_analyzer_category('km', 'external') == 'km_external'
    assert resolve_survival_analyzer_category('km', 'test_external') == 'km_test_external'
    assert resolve_survival_analyzer_category('km', 'train_test_external') == 'km_all'
    assert resolve_survival_analyzer_category('na', 'train_test_external') == 'na_all'
    assert resolve_survival_analyzer_category('na', 'external') == 'na_external'
    assert resolve_survival_analyzer_category('calibration_horizon', 'train') == 'calibration_horizon_train'
    assert resolve_survival_analyzer_category('calibration_horizon', 'train_test') == 'calibration_horizon_both'
    assert resolve_survival_analyzer_category('td_auc_horizon', 'test') == 'td_auc_horizon_test'
    assert resolve_survival_analyzer_category('td_auc_horizon', 'train_test') == 'td_auc_horizon_both'
    assert resolve_survival_analyzer_category('calibration_horizon', 'external') == 'calibration_horizon_external'
    assert resolve_survival_analyzer_category('td_auc_horizon', 'external') == 'td_auc_horizon_external'


def test_survival_split_options_for_plot():
    from shared.plots.plot_analyzer import survival_plot_uses_data_split, survival_split_options_for_plot

    assert survival_plot_uses_data_split('risk_distribution')
    assert survival_plot_uses_data_split('calibration_horizon')
    assert survival_plot_uses_data_split('td_auc_horizon')
    assert survival_plot_uses_data_split('risk_vs_duration')
    assert survival_plot_uses_data_split('aft_qq')
    assert survival_plot_uses_data_split('aft_probability')
    assert survival_plot_uses_data_split('aft_timeline')
    risk_opts = {k for _, k in survival_split_options_for_plot('risk_distribution')}
    assert risk_opts == {
        'train', 'test', 'train_test', 'external', 'test_external', 'train_test_external',
    }
    risk_opts_ext = {k for _, k in survival_split_options_for_plot(
        'risk_distribution', external_available=True,
    )}
    assert risk_opts_ext == {
        'train', 'test', 'train_test', 'external', 'test_external', 'train_test_external',
    }
    duration_opts = {k for _, k in survival_split_options_for_plot(
        'risk_vs_duration', external_available=False,
    )}
    assert duration_opts == {'train', 'test', 'train_test'}
    cal_opts = {k for _, k in survival_split_options_for_plot('calibration', external_available=True)}
    assert cal_opts == {
        'train', 'test', 'train_test', 'external', 'test_external', 'train_test_external',
    }
    horizon_opts = {k for _, k in survival_split_options_for_plot(
        'calibration_horizon', external_available=True,
    )}
    assert horizon_opts == {
        'train', 'test', 'train_test', 'external', 'test_external', 'train_test_external',
    }
    aft_opts = {k for _, k in survival_split_options_for_plot(
        'aft_qq', external_available=True,
    )}
    assert aft_opts == {
        'train', 'test', 'train_test', 'external', 'test_external', 'train_test_external',
    }
    km_opts = {k for _, k in survival_split_options_for_plot('km', external_available=True)}
    assert km_opts == {
        'train', 'test', 'train_test', 'external', 'test_external', 'train_test_external',
    }
    na_opts = {k for _, k in survival_split_options_for_plot('na')}
    assert na_opts == km_opts
    train_on_all = {k for _, k in survival_split_options_for_plot(
        'risk_distribution', external_available=True, has_internal_test=False,
    )}
    assert train_on_all == {'train', 'external', 'train_external'}
    assert survival_plot_uses_data_split('discrimination_metrics')


def test_survival_analysis_is_deep_and_plot_specific():
    row = {
        'Survival Model': 'CoxPH',
        'Feature Selection': 'LASSO',
        'Scaling Method': 'StandardScaler',
        'Harrell C-index | Train': 0.82,
        'Harrell C-index | Test': 0.71,
        'C-index | Train': 0.82,
        'C-index | Test': 0.71,
        'Uno C-index | Test': 0.69,
        'Integrated Brier Score | Test': 0.14,
        'Median survival | Test': 980.0,
    }
    peers = [
        row,
        {'C-index | Test': 0.60, 'Harrell C-index | Test': 0.60},
        {'C-index | Test': 0.75, 'Harrell C-index | Test': 0.75},
    ]
    text = analyze_plot(
        mode='survival',
        plot_type='risk_km',
        kind='diagnostic',
        split_key='train_test',
        row=row,
        all_rows=peers,
        pipeline_label='Cox-LASSO',
    )
    assert 'Key insights' in text
    assert 'Discrimination & probabilistic accuracy' in text
    assert '0.71' in text or '71.00%' in text or '71.0%' in text
    assert 'Train−Test' in text or 'Train-Test' in text or 'gap' in text.lower()
    assert 'Risk-group KM' in text or 'risk-group' in text.lower()
    assert 'Practical reading' in text
    assert 'Peer comparison' in text or 'peer rank' in text.lower()
    assert 'Suggested next checks' in text
    assert 'What you can conclude' in text
    assert 'Guided recommendation' in text
    assert 'Verdict:' in text

    cal = analyze_plot(
        mode='survival',
        plot_type='calibration',
        kind='diagnostic',
        split_key='test',
        row=row,
        all_rows=peers,
    )
    assert 'Calibration' in cal or 'calibration' in cal.lower()
    assert 'diagonal' in cal.lower()
    assert 'Integrated Brier' in cal or 'IBS' in cal


def test_clustering_analysis_is_deep_and_plot_specific():
    row = {
        'Clustering Model': 'K-Means',
        'Feature Selection': 'PCA',
        'Scaling Method': 'StandardScaler',
        'Imputation Algorithm': 'Mean',
        'Silhouette Score': 0.52,
        'Calinski-Harabasz Index': 210.5,
        'Davies-Bouldin Index': 0.74,
        'n_clusters': 4,
        'min_cluster_size': 40,
        'max_cluster_size': 120,
        'noise_fraction': 0.0,
        'Best parameters': 'n_clusters=4; init=k-means++',
    }
    peers = [
        row,
        {
            'Silhouette Score': 0.31,
            'Calinski-Harabasz Index': 90.0,
            'Davies-Bouldin Index': 1.40,
            'n_clusters': 3,
        },
        {
            'Silhouette Score': 0.58,
            'Calinski-Harabasz Index': 240.0,
            'Davies-Bouldin Index': 0.60,
            'n_clusters': 4,
        },
    ]
    text = analyze_plot(
        mode='clustering',
        plot_type='pca_cluster_scatter',
        kind='diagnostic',
        split_key='all',
        row=row,
        all_rows=peers,
        pipeline_label='KMeans-PCA',
    )
    assert 'What this plot is' in text
    assert 'How to read the shape' in text
    assert 'Is this pattern good' in text
    assert 'PCA' in text
    assert 'Bottom line for this figure' in text
    assert 'Supporting metrics' in text
    assert '0.52' in text
    assert 'Suggested next checks' in text
    assert 'Guided recommendation' in text
    assert 'Verdict:' in text
    assert 'Data: full dataset' not in text
    assert 'no train/test split' not in text.lower()
    assert 'Split: test' not in text
    assert 'Data availability warning' not in text
    assert 'Internal validity indices' not in text
    assert 'Requested split data is missing' not in text

    # Legacy callers may still pass split_key='test'; clustering must ignore it.
    legacy = analyze_plot(
        mode='clustering',
        plot_type='cluster_sizes',
        kind='diagnostic',
        split_key='test',
        row=row,
        all_rows=peers,
    )
    assert 'Data availability warning' not in legacy
    assert 'Split: test' not in legacy
    assert 'What this plot is' in legacy
    assert 'Cluster sizes' in legacy or 'size' in legacy.lower()

    ch = analyze_plot(
        mode='clustering',
        plot_type='calinski_harabasz_plot',
        kind='diagnostic',
        split_key='all',
        row=row,
        all_rows=peers,
    )
    assert 'Calinski' in ch
    assert 'How to read the shape' in ch
    assert 'peak' in ch.lower() or 'valley' in ch.lower() or 'Higher' in ch


def test_find_metric_value_aliases_sensitivity_and_recall():
    assert _find_metric_value({'Recall Test': 0.77}, 'Sensitivity', 'test') == 0.77
    assert _find_metric_value({'Recall Test': 0.77}, 'Recall', 'test') == 0.77
    assert _find_metric_value({'Sensitivity Test': 0.61}, 'Recall', 'test') == 0.61
    assert _find_metric_value({'Sensitivity Test': 0.61}, 'Sensitivity', 'test') == 0.61


def test_plot_analyzer_uses_recall_not_a_second_sensitivity_number():
    row = {
        'Accuracy Test': 0.80,
        'Recall Test': 0.70,
        'Sensitivity Test': 0.40,
        'Specificity Test': 0.85,
        'Precision Test': 0.72,
        'F1-score Test': 0.71,
        'ROC-AUC Test': 0.82,
    }
    text = analyze_plot(
        mode='classification',
        plot_type='accuracy',
        kind='metric',
        split_key='test',
        row=row,
        all_rows=[row],
        dataset_context={'is_binary': True},
        pipeline_label='PipeRS',
    )
    assert 'Recall (Sensitivity)=70.00%' in text or 'Recall (Sensitivity)=70.0%' in text
    assert 'Sensitivity=40' not in text
    assert 'Recall=40' not in text


def test_catalog_skips_legacy_sensitivity_chart():
    catalog = build_plot_catalog(
        'classification',
        classification_chart_buttons=[
            ('Recall (Sensitivity)', 'recall', '#0', ''),
            ('Sensitivity', 'sensitivity', '#0', ''),
        ],
        classification_plot_specs=[],
    )
    types = {e['plot_type'] for e in catalog}
    assert 'recall' in types
    assert 'sensitivity' not in types


def test_npv_analysis_mentions_negative_predictions():
    row = {
        'NPV Test': 0.88,
        'Precision Test': 0.70,
        'Specificity Test': 0.82,
        'Recall Test': 0.65,
    }
    text = analyze_plot(
        mode='classification',
        plot_type='npv',
        kind='metric',
        split_key='test',
        row=row,
        all_rows=[row],
        dataset_context={'is_binary': True},
        pipeline_label='PipeNPV',
    )
    assert '88.00%' in text or '88.0%' in text
    assert 'Negative Predictive Value' in text
    assert 'predicted negative' in text.lower()


def test_classification_explanations_one_cut_and_no_youden_accuracy():
    from classification.classification_explanations import (
        get_classification_results_metric_explanations,
        get_classification_visualization_plot_explanations,
    )
    results = get_classification_results_metric_explanations()
    assert 'ACCURACY (YOUDEN)' not in results
    assert 'frozen for Test' in results
    assert 'same number' in results.lower()
    assert 'NEGATIVE PREDICTIVE VALUE (NPV)' in results
    assert 'eval-set resample' in results or 'resamples' in results.lower()
    assert 'does not refit' in results.lower() or 'not refit' in results.lower()
    viz = get_classification_visualization_plot_explanations()
    assert 'SENSITIVITY CHART' not in viz
    assert 'no separate Sensitivity chart' in viz
    assert 'Accuracy (Youden)' not in viz
    assert 'NPV CHART' in viz
    assert 'CI whiskers' in viz


def test_plot_analyzer_split_options_hide_test_when_only_train_and_external():
    from shared.plots.plot_analyzer import plot_analyzer_split_options, splits_from_key

    options = plot_analyzer_split_options(
        has_internal_test=False, has_external=True,
    )
    keys = [key for _, key in options]
    assert keys == ['train', 'external', 'train_external']
    assert splits_from_key('train_external') == ['train', 'external']


def test_plot_analyzer_split_options_hide_external_when_only_train_and_test():
    from shared.plots.plot_analyzer import plot_analyzer_split_options, PLOT_ANALYZER_SPLIT_OPTIONS

    options = plot_analyzer_split_options(
        has_internal_test=True, has_external=False,
    )
    keys = [key for _, key in options]
    assert keys == ['test', 'train', 'train_test']
    full_keys = [key for _, key in PLOT_ANALYZER_SPLIT_OPTIONS]
    assert 'test' in full_keys and 'external' in full_keys
    assert 'train_external' not in full_keys


def test_results_have_split_label_ignores_empty_and_nan():
    from shared.plots.plot_analyzer import results_have_split_label

    assert results_have_split_label(
        [{'Accuracy Train': 0.9, 'Accuracy External': 0.8}],
        'External',
    )
    assert not results_have_split_label(
        [{'Accuracy Train': 0.9, 'Accuracy Test': float('nan')}],
        'Test',
    )
    assert not results_have_split_label(
        [{'Accuracy Train': 0.9}],
        'External',
    )


def test_missing_uno_is_not_filled_from_harrell():
    # A missing Uno must not be reported as the Harrell value ("agree, |Δ|=0").
    row = {'Harrell C-index | Test': 0.71, 'C-index | Test': 0.71, 'Uno C-index | Test': 'N/A'}
    assert _find_metric_value(row, 'Uno C-index', 'test') is None
    assert _find_metric_value(row, 'C-index', 'test') == 0.71
    row['Uno C-index | Test'] = 0.68
    assert _find_metric_value(row, 'Uno C-index', 'test') == 0.68
