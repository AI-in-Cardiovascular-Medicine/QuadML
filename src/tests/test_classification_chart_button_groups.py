# -*- coding: utf-8 -*-
"""Classification Charts tab groups metrics by analysis purpose."""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def _classification_all_chart_buttons():
    """Generic classification button set for testing group_classification_chart_button_specs.

    Includes Calibration Curve / Decision Curve so the 'Calibration' /
    'Clinical utility' grouping is still exercised, even though those two
    specific buttons live only on the Side by Side 'selected' list and the
    Manual Selection panel, not on 'Plots of All Combinations'.
    """
    return [
        ("Accuracy", "accuracy", "#28a745", "tip"),
        ("ROC-AUC", "roc_auc", "#6f42c1", "tip"),
        ("ROC-AUC OvO", "roc_auc_ovo", "#8e44ad", "tip"),
        ("ROC-AUC Micro", "roc_auc_micro", "#16a085", "tip"),
        ("Calibration Curve", "calibration_curve", "#5c6bc0", "tip"),
        ("Decision Curve", "decision_curve", "#1a7a4c", "tip"),
        ("Specificity", "specificity", "#e83e8c", "tip"),
        ("NPV", "npv", "#6c3483", "tip"),
        ("F1-Score", "f1", "#20c997", "tip"),
        ("MCC", "mcc", "#6610f2", "tip"),
        ("Recall (Sensitivity)", "recall", "#0dcaf0", "tip"),
        ("Precision (PPV)", "precision", "#e67e22", "tip"),
        ("Accuracy\nHeatmap", "heatmap_accuracy", "#2471a3", "tip"),
        ("ROC-AUC\nHeatmap", "heatmap_roc_auc", "#d35400", "tip"),
        ("ROC-AUC OvO\nHeatmap", "heatmap_roc_auc_ovo", "#8e44ad", "tip"),
        ("ROC-AUC Micro\nHeatmap", "heatmap_roc_auc_micro", "#16a085", "tip"),
        ("Specificity\nHeatmap", "heatmap_specificity", "#1e8449", "tip"),
        ("NPV\nHeatmap", "heatmap_npv", "#6c3483", "tip"),
        ("F1-Score\nHeatmap", "heatmap_f1", "#20c997", "tip"),
        ("MCC\nHeatmap", "heatmap_mcc", "#6610f2", "tip"),
        ("Recall (Sensitivity)\nHeatmap", "heatmap_recall", "#0dcaf0", "tip"),
        ("Precision (PPV)\nHeatmap", "heatmap_precision", "#fd7e14", "tip"),
    ]


_BINARY_ONLY = frozenset({
    'specificity', 'npv', 'decision_curve',
    'heatmap_specificity', 'heatmap_npv',
})

_MULTICLASS_ONLY = frozenset({
    'roc_auc_ovo', 'roc_auc_micro',
    'heatmap_roc_auc_ovo', 'heatmap_roc_auc_micro',
})


def _filter_buttons(buttons, *, multiclass: bool):
    hide = _BINARY_ONLY if multiclass else _MULTICLASS_ONLY
    return [row for row in buttons if row[1] not in hide]


def test_classification_chart_groups_binary():
    from classification.classification_visualization import (
        CLASSIFICATION_CHART_GROUP_ORDER,
        classification_chart_buttons_as_plot_specs,
        classification_chart_group_for_type,
        group_classification_chart_button_specs,
    )

    buttons = _filter_buttons(_classification_all_chart_buttons(), multiclass=False)
    specs = classification_chart_buttons_as_plot_specs(buttons)
    grouped = group_classification_chart_button_specs(specs)
    titles = [title for title, _ in grouped]
    assert titles == [
        'Performance metrics',
        'Calibration',
        'Clinical utility',
    ]
    by_group = {title: [s[4] for s in items] for title, items in grouped}
    # Row 1 (metrics, ROC-AUC included) then row 2 (matching heatmaps).
    assert by_group['Performance metrics'] == [
        'accuracy', 'roc_auc', 'mcc', 'f1', 'recall', 'precision', 'specificity', 'npv',
        'heatmap_accuracy', 'heatmap_roc_auc', 'heatmap_mcc', 'heatmap_f1',
        'heatmap_recall', 'heatmap_precision', 'heatmap_specificity', 'heatmap_npv',
    ]
    assert by_group['Calibration'] == ['calibration_curve']
    assert by_group['Clinical utility'] == ['decision_curve']
    assert classification_chart_group_for_type('heatmap_mcc') == 'Performance metrics'
    assert classification_chart_group_for_type('roc_auc') == 'Performance metrics'
    # Every group used by this button set appears in the canonical order;
    # 'Diagnostic plots' isn't, since it's Side by Side-only (per-pipeline
    # ROC/PR/confusion-matrix charts, not part of the all-pipelines set here).
    assert titles == [g for g in CLASSIFICATION_CHART_GROUP_ORDER if g in titles]


def test_classification_chart_groups_multiclass():
    from classification.classification_visualization import group_classification_chart_button_specs
    from classification.classification_visualization import (
        classification_chart_buttons_as_plot_specs,
    )

    buttons = _filter_buttons(_classification_all_chart_buttons(), multiclass=True)
    specs = classification_chart_buttons_as_plot_specs(buttons)
    grouped = group_classification_chart_button_specs(specs)
    by_group = {title: [s[4] for s in items] for title, items in grouped}
    assert 'decision_curve' not in by_group.get('Clinical utility', [])
    assert 'Clinical utility' not in dict(grouped)
    assert by_group['Performance metrics'] == [
        'accuracy', 'roc_auc', 'roc_auc_ovo', 'roc_auc_micro', 'mcc', 'f1', 'recall', 'precision',
        'heatmap_accuracy', 'heatmap_roc_auc', 'heatmap_roc_auc_ovo', 'heatmap_roc_auc_micro',
        'heatmap_mcc', 'heatmap_f1', 'heatmap_recall', 'heatmap_precision',
    ]


def test_classification_chart_color_index_matches_metric_and_heatmap():
    from classification.classification_visualization import classification_chart_color_index

    assert classification_chart_color_index('accuracy') == classification_chart_color_index(
        'heatmap_accuracy',
    )
    assert classification_chart_color_index('recall') == classification_chart_color_index(
        'heatmap_recall',
    )
    assert classification_chart_color_index('accuracy') != classification_chart_color_index(
        'mcc',
    )


def test_group_classification_chart_button_specs_preserves_all_categories():
    from classification.classification_visualization import (
        classification_chart_buttons_as_plot_specs,
        group_classification_chart_button_specs,
    )

    buttons = _classification_all_chart_buttons()
    specs = classification_chart_buttons_as_plot_specs(buttons)
    flat = [s[4] for s in specs]
    grouped_cats = [
        s[4]
        for _title, items in group_classification_chart_button_specs(specs)
        for s in items
    ]
    assert sorted(grouped_cats) == sorted(flat)
