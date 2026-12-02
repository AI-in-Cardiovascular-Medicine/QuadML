# -*- coding: utf-8 -*-
"""ROC Curve / PR Curve / Confusion Matrix, reachable from the classification
Side by Side panel (one panel per selected pipeline), reusing the same
render primitives the old standalone ROC/PR/Confusion Matrix panels used.
"""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import matplotlib
matplotlib.use('Agg')

import pytest

pytest.importorskip('PyQt5')

import matplotlib.pyplot as plt  # noqa: E402

from PyQt5.QtWidgets import QApplication, QComboBox, QMessageBox, QPushButton  # noqa: E402
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # noqa: E402

from classification.classification_visualization import (  # noqa: E402
    classification_chart_buttons_as_plot_specs,
    classification_chart_group_for_type,
    group_classification_chart_button_specs,
)
from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402

_APP = QApplication.instance() or QApplication([])


class _FakeParent:
    current_mode = 'classification'


def _new_viz() -> VisualizationGUI:
    vg = VisualizationGUI.__new__(VisualizationGUI)
    vg.parent = _FakeParent()
    return vg


def _pipeline_result():
    return {
        'type': 'csv',
        'data': {
            'Classifier': 'RF', 'Feature Selection': 'SKB',
            'Scaling Method': 'StdSc', 'Problem Type': 'binary',
            'FPR Values Test': [0.0, 0.2, 1.0],
            'TPR Values Test': [0.0, 0.7, 1.0],
            'ROC-AUC Test': 0.85,
            'Precision Values Test': [1.0, 0.8, 0.5],
            'Recall Values Test': [0.0, 0.5, 1.0],
            'Confusion Matrix Test': [[40, 5], [3, 52]],
        },
    }


def _calibration_pipeline_result(classifier, fs):
    return {
        'type': 'csv',
        'data': {
            'Classifier': classifier, 'Feature Selection': fs,
            'Scaling Method': 'StdSc', 'Problem Type': 'binary',
            'Calibration Prob Mean Test': [0.1, 0.5, 0.9],
            'Calibration Prob True Test': [0.15, 0.45, 0.85],
        },
    }


def _decision_curve_pipeline_result(classifier, fs):
    return {
        'type': 'csv',
        'data': {
            'Classifier': classifier, 'Feature Selection': fs,
            'Scaling Method': 'StdSc', 'Problem Type': 'binary',
            'Decision Curve Test': {
                'threshold': [0.1, 0.2, 0.3],
                'nb_model': [0.2, 0.15, 0.05],
                'nb_all': [0.1, 0.05, 0.0],
                'nb_none': [0.0, 0.0, 0.0],
            },
        },
    }


def test_roc_curve_chart_draws_the_curve():
    vg = _new_viz()
    fig = plt.figure()
    vg.create_classification_roc_curve_chart_for_dialog(
        fig, [_pipeline_result()], data_type='Test Only',
    )
    ax = fig.axes[0]
    # The ROC curve itself plus the random-classifier diagonal reference.
    assert len(ax.lines) == 2
    # Side by Side already shows the pipeline name as a bold panel header.
    assert fig._suptitle is None
    plt.close(fig)


def test_precision_recall_curve_chart_draws_the_curve():
    vg = _new_viz()
    fig = plt.figure()
    vg.create_classification_precision_recall_curve_chart_for_dialog(
        fig, [_pipeline_result()], data_type='Test Only',
    )
    ax = fig.axes[0]
    assert len(ax.lines) == 1
    assert fig._suptitle is None
    plt.close(fig)


def test_confusion_matrix_chart_draws_the_matrix():
    vg = _new_viz()
    fig = plt.figure()
    vg.create_classification_confusion_matrix_chart_for_dialog(
        fig, [_pipeline_result()], data_type='Test Only',
    )
    ax = fig.axes[0]
    assert len(ax.images) == 1
    # One value label per 2x2 cell.
    assert len(ax.texts) == 4
    plt.close(fig)


def test_calibration_curve_legend_uses_short_pipeline_labels_no_footnote():
    """Calibration legend reads like ROC/PR compare's: trimmed pipeline name, no '#1' + footnote."""
    vg = _new_viz()
    fig = plt.figure()
    r1 = _calibration_pipeline_result('RF', 'SKB')
    r2 = _calibration_pipeline_result('LR', 'None')
    vg.create_classification_calibration_curve_chart_for_dialog(
        fig, [r1, r2], data_type='Test Only',
    )
    ax = fig.axes[0]
    legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any('RF' in t for t in legend_texts)
    assert any('LR' in t for t in legend_texts)
    assert not any(t.startswith('#') for t in legend_texts)
    fig_texts = [t.get_text() for t in fig.texts]
    assert not any(text.startswith('Pipelines:') for text in fig_texts)
    # Scaling Method ('StdSc') is shared by both pipelines, so it is captioned, not
    # repeated in every legend entry.
    assert any('StdSc' in text and 'Scaling' in text for text in fig_texts)
    assert not any('StdSc' in t for t in legend_texts)
    # Same "Step | Step | Model" structure as ROC/PR compare (pipe-separated,
    # not the newline join x-tick labels use).
    assert not any('\n' in t for t in legend_texts)
    assert any(' | ' in t for t in legend_texts)
    plt.close(fig)


def test_decision_curve_legend_orders_pipelines_before_reference_lines():
    """Legend order: all pipeline curves first, then Treat All / Treat None."""
    from classification.classification_plots import ClassificationPlots

    vg = _new_viz()
    vg.classification_plots = ClassificationPlots()
    fig = plt.figure()
    r1 = _decision_curve_pipeline_result('RF', 'SKB')
    r2 = _decision_curve_pipeline_result('LR', 'None')
    vg.create_classification_decision_curve_chart_for_dialog(
        fig, [r1, r2], data_type='Test Only',
    )
    ax = fig.axes[0]
    legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend_texts[-2:] == ['Treat All', 'Treat None']
    assert set(legend_texts[:-2]) & {'Treat All', 'Treat None'} == set()
    assert any('RF' in t for t in legend_texts[:-2])
    assert any('LR' in t for t in legend_texts[:-2])
    # Same "Step | Step | Model" structure as ROC/PR compare.
    assert any(' | ' in t for t in legend_texts[:-2])
    assert not any('\n' in t for t in legend_texts[:-2])
    plt.close(fig)


def test_load_roc_compare_results_tags_rows_as_csv():
    """Loaded rows are tagged 'type': 'csv'; rows without it get silently dropped by
    every dimension-trimming helper (they all filter on that key)."""
    vg = _new_viz()
    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': dict(r1['data'], **{'Classifier': 'LR', 'Feature Selection': 'None'}),
    }
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1, r2]},
    )()
    vg.parent.results_file_path = None
    vg.parent.output_dir = ''

    results = vg._load_roc_compare_results()
    assert results
    assert all(r.get('type') == 'csv' for r in results)


def test_load_precision_recall_results_tags_rows_as_csv():
    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': dict(r1['data'], **{'Classifier': 'LR', 'Feature Selection': 'None'}),
    }
    vg = _new_viz()
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1, r2]},
    )()

    results = vg._load_precision_recall_results()
    assert results
    assert all(r.get('type') == 'csv' for r in results)


def test_combined_roc_curves_end_to_end_trims_legend_through_real_loader():
    """Combined ROC legend, via the real _generate_combined_roc_curves path:
    trims the shared Scaling Method and captions it instead."""
    from PyQt5.QtWidgets import QWidget

    from classification.classification_plots import ClassificationPlots

    vg = _new_viz()
    vg.parent = QWidget()
    vg.parent.current_mode = 'classification'
    vg.classification_plots = ClassificationPlots()

    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': dict(r1['data'], **{'Classifier': 'LR', 'Feature Selection': 'None'}),
    }
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1, r2]},
    )()
    vg.parent.results_file_path = None
    vg.parent.output_dir = ''

    checkboxes = [
        vg._make_pipeline_compare_checkbox(
            'RF | SKB', stem=vg._pipeline_id_from_data(r1['data']),
        ),
        vg._make_pipeline_compare_checkbox(
            'LR | None', stem=vg._pipeline_id_from_data(r2['data']),
        ),
    ]
    for cb in checkboxes:
        cb.setChecked(True)
    combo = QComboBox()
    combo.addItem('Test', 'test')

    vg._generate_combined_roc_curves(checkboxes=checkboxes, data_combo=combo)

    fig = vg.roc_compare_fig
    fig_texts = [t.get_text() for t in fig.texts]
    assert any('StdSc' in text and 'Scaling' in text for text in fig_texts)
    ax = fig.axes[0]
    legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any('RF' in t for t in legend_texts)
    assert any('LR' in t for t in legend_texts)
    assert not any('StdSc' in t for t in legend_texts)
    assert any(' | ' in t for t in legend_texts)
    assert not any('\n' in t for t in legend_texts)


def test_combined_pr_compare_captions_constant_dims_and_trims_legend():
    from classification.classification_plots import ClassificationPlots

    vg = _new_viz()
    vg.classification_plots = ClassificationPlots()
    fig = plt.figure()
    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': dict(r1['data'], **{'Classifier': 'LR', 'Feature Selection': 'None'}),
    }
    vg._render_combined_pr_figure(
        fig, [r1, r2], 'Test Only', False, 'White', 10, 'Bottom Left',
    )
    fig_texts = [t.get_text() for t in fig.texts]
    assert any('StdSc' in text and 'Scaling' in text for text in fig_texts)
    ax = fig.axes[0]
    legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any('RF' in t for t in legend_texts)
    assert any('LR' in t for t in legend_texts)
    assert not any('StdSc' in t for t in legend_texts)
    assert any(' | ' in t for t in legend_texts)
    assert not any('\n' in t for t in legend_texts)
    plt.close(fig)


def test_render_dispatch_routes_new_chart_types():
    vg = _new_viz()
    for chart_type in ('roc_curve', 'precision_recall_curve', 'confusion_matrix'):
        fig = plt.figure()
        vg._render_classification_chart_figure(
            fig, chart_type, [_pipeline_result()], 'Test Only',
        )
        assert len(fig.axes) >= 1
        plt.close(fig)


def test_side_by_side_uses_full_width_row_and_curve_or_font_toolbar():
    vg = _new_viz()
    assert vg._classification_side_by_side_single_row('roc_curve_selected')
    assert vg._classification_side_by_side_single_row('precision_recall_curve_selected')
    assert vg._classification_side_by_side_single_row('confusion_matrix_selected')
    assert 'roc_curve' in vg._CLASSIFICATION_SIDE_BY_SIDE_CURVE_CHART_TYPES
    assert 'precision_recall_curve' in vg._CLASSIFICATION_SIDE_BY_SIDE_CURVE_CHART_TYPES
    assert 'confusion_matrix' not in vg._CLASSIFICATION_SIDE_BY_SIDE_CURVE_CHART_TYPES
    assert 'confusion_matrix' not in vg._CLASSIFICATION_BAR_COLOR_CHART_TYPES


def test_new_chart_types_grouped_under_diagnostic_plots():
    assert classification_chart_group_for_type('roc_curve') == 'Diagnostic plots'
    assert classification_chart_group_for_type('precision_recall_curve') == 'Diagnostic plots'
    assert classification_chart_group_for_type('confusion_matrix') == 'Diagnostic plots'


def test_selected_chart_buttons_include_new_diagnostic_buttons():
    vg = _new_viz()
    vg._classification_results_are_multiclass = lambda: False
    buttons = vg._get_selected_chart_buttons_for_mode()
    chart_types = {b[1] for b in buttons}
    assert 'roc_curve_selected' in chart_types
    assert 'precision_recall_curve_selected' in chart_types
    assert 'confusion_matrix_selected' in chart_types
    specs = classification_chart_buttons_as_plot_specs(buttons)
    grouped = dict(group_classification_chart_button_specs(specs))
    diagnostic_types = {spec[1] for spec in grouped.get('Diagnostic plots', [])}
    assert diagnostic_types == {
        'roc_curve_selected', 'precision_recall_curve_selected', 'confusion_matrix_selected',
    }


def test_side_by_side_buttons_are_a_single_flat_row_with_no_inner_boxes():
    """Side by Side shows every button on one row, no nested QGroupBox sections."""
    from PyQt5.QtWidgets import QGroupBox, QVBoxLayout, QWidget

    vg = _new_viz()
    vg._classification_results_are_multiclass = lambda: False
    host_widget = QWidget()
    vg.selected_chart_buttons_layout = QVBoxLayout(host_widget)
    vg.selected_chart_buttons = []
    vg.selected_chart_section_widgets = []
    vg.selected_chart_buttons_grid = None

    vg._populate_classification_compare_chart_button_groups()

    assert vg.selected_chart_buttons_layout.count() == 1
    row = vg.selected_chart_buttons_layout.itemAt(0).widget()
    assert not row.findChildren(QGroupBox)
    buttons = row.findChildren(QPushButton)
    assert len(buttons) == 6
    assert len(vg.selected_chart_buttons) == 6
    texts = {b.text() for b in buttons}
    assert texts == {
        'Single metric\nComparison', 'Calibration Curve', 'Decision Curve',
        'ROC Curve', 'PR Curve', 'Confusion Matrix',
    }
    # Buttons start disabled until pipelines are selected in the list above.
    assert all(not b.isEnabled() for b in buttons)


def test_combined_roc_curves_accepts_explicit_checklist(monkeypatch):
    # A parameterized checklist (the new Combined Curves section's) must be
    # read instead of the old standalone panel's self.roc_compare_checkboxes.
    vg = _new_viz()
    warnings = []
    monkeypatch.setattr(
        QMessageBox, 'warning',
        lambda *args, **kwargs: warnings.append(args[1:]) or None,
    )
    vg._generate_combined_roc_curves(checkboxes=[], data_combo=None)
    assert warnings and warnings[0][0] == 'No Pipelines'


def test_combined_pr_curves_accepts_explicit_checklist(monkeypatch):
    vg = _new_viz()
    warnings = []
    monkeypatch.setattr(
        QMessageBox, 'warning',
        lambda *args, **kwargs: warnings.append(args[1:]) or None,
    )
    vg._generate_combined_precision_recall_curves(checkboxes=[], data_combo=None)
    assert warnings and warnings[0][0] == 'No Pipelines'


def test_single_pipeline_page_builds_buttons_when_label_starts_with_no(monkeypatch):
    """A pipeline label starting with 'No cleaning' must not trip a startswith('No ') guard."""
    from PyQt5.QtWidgets import QComboBox, QGridLayout

    vg = _new_viz()

    class FakeResultsGUI:
        def load_pipeline_results(self, show_csv=True, show_json=False):
            return [{
                'type': 'csv',
                'data': {
                    'Classifier': 'LR', 'Feature Selection': None,
                    'Scaling Method': None, 'Dimensionality Reduction': None,
                    'Cleaning Method': None,
                    'Imputation Algorithm': 'Simple Imputation_median',
                    'Problem Type': 'binary', 'Accuracy Test': 0.9,
                },
            }]

    vg.parent.results_gui = FakeResultsGUI()
    vg.parent.results_file_path = None
    vg.parent.output_dir = ''
    vg.classification_viz_pipeline_combo = QComboBox()
    vg.classification_viz_pipeline_combo.currentIndexChanged.connect(lambda *_: None)
    vg.classification_plot_buttons_layout = QGridLayout()
    vg.classification_plot_buttons_list = []

    vg._refresh_classification_pipeline_viz_combos()

    assert vg.classification_viz_pipeline_combo.isEnabled()
    assert 'No ' in vg.classification_viz_pipeline_combo.currentText()
    assert len(vg.classification_plot_buttons_list) > 0


def _checked_pipeline_checkboxes(vg):
    checkboxes = [vg._make_pipeline_compare_checkbox('LR | SKB', stem='LR_SKB')]
    checkboxes[0].setChecked(True)
    checkboxes.append(vg._make_pipeline_compare_checkbox('RF | SKB', stem='RF_SKB'))
    checkboxes[1].setChecked(True)
    return checkboxes


def test_combined_roc_curves_rebinds_checklist_for_the_settings_redraw(monkeypatch):
    """Toolbar redraw must read the checklist that actually opened this dialog, not the old panel's."""
    vg = _new_viz()
    vg.parent.results_gui = type('R', (), {'load_pipeline_results': lambda self, **k: []})()
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: None)
    checkboxes = _checked_pipeline_checkboxes(vg)
    combo = QComboBox()

    vg._generate_combined_roc_curves(checkboxes=checkboxes, data_combo=combo)

    assert vg.roc_compare_checkboxes is checkboxes
    assert vg.roc_compare_data_combo is combo


def test_combined_pr_curves_rebinds_checklist_for_the_settings_redraw(monkeypatch):
    vg = _new_viz()
    vg.parent.results_gui = type('R', (), {'load_pipeline_results': lambda self, **k: []})()
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: None)
    checkboxes = _checked_pipeline_checkboxes(vg)
    combo = QComboBox()

    vg._generate_combined_precision_recall_curves(checkboxes=checkboxes, data_combo=combo)

    assert vg.pr_compare_checkboxes is checkboxes
    assert vg.pr_compare_data_combo is combo


def test_class_distribution_moved_to_single_pipeline_only():
    """Class Distribution lives on the Single Pipeline page, not the
    Combined Plot / Side by Side button lists."""
    from classification.classification_visualization import CLASSIFICATION_PLOT_BUTTON_SPECS

    single_pipeline_types = {spec[1] for spec in CLASSIFICATION_PLOT_BUTTON_SPECS}
    assert 'class_distribution' in single_pipeline_types

    vg = _new_viz()
    vg._classification_results_are_multiclass = lambda: False
    all_combo_types = {b[1] for b in vg._get_chart_buttons_for_mode()}
    selected_types = {b[1] for b in vg._get_selected_chart_buttons_for_mode()}
    assert 'class_distribution' not in all_combo_types
    assert 'class_distribution' not in selected_types


def test_combined_plot_buttons_are_a_single_flat_row_with_no_inner_boxes():
    """'Plots of All Combinations' shows every button on one row, no nested QGroupBox sections."""
    from PyQt5.QtWidgets import QGroupBox, QVBoxLayout, QWidget

    vg = _new_viz()
    vg._classification_results_are_multiclass = lambda: False
    host_widget = QWidget()
    vg.all_chart_buttons_host_layout = QVBoxLayout(host_widget)
    vg.all_chart_buttons_list = []
    vg.all_chart_section_widgets = []
    vg.all_chart_buttons_layout = None
    vg.all_chart_buttons_grid_host = None

    vg._populate_classification_all_chart_button_groups()

    assert vg.all_chart_buttons_host_layout.count() == 1
    row = vg.all_chart_buttons_host_layout.itemAt(0).widget()
    assert not row.findChildren(QGroupBox)
    buttons = row.findChildren(QPushButton)
    assert len(buttons) == 4
    assert len(vg.all_chart_buttons_list) == 4
    texts = {b.text() for b in buttons}
    assert texts == {
        'Single metric\nComparison', 'All metrics\nComparison',
        'Heatmap\nOne metric', 'Heatmap\nAll metrics',
    }


def test_calibration_and_decision_curve_moved_to_manual_selection_only():
    """Calibration/Decision Curve removed from 'Plots of All Combinations' but still in Side by Side."""
    vg = _new_viz()
    vg._classification_results_are_multiclass = lambda: False
    all_combo_types = {b[1] for b in vg._get_chart_buttons_for_mode()}
    assert 'calibration_curve' not in all_combo_types
    assert 'decision_curve' not in all_combo_types
    selected_types = {b[1] for b in vg._get_selected_chart_buttons_for_mode()}
    assert 'calibration_curve_selected' in selected_types
    assert 'decision_curve_selected' in selected_types


def test_class_distribution_redraw_clears_the_figure_instead_of_stacking(monkeypatch):
    """Redraw must fig.clear() first, or axes stack instead of replacing."""
    from PyQt5.QtWidgets import QWidget

    vg = _new_viz()
    vg.parent = QWidget()
    vg.parent.current_mode = 'classification'
    # Route to the 'test' split, which the fixture has confusion-matrix data
    # for, so the chart takes its real render path instead of the internal
    # "no class distribution data found" fallback (which clears the figure
    # itself and would hide the stacking being tested here).
    subset_combo = QComboBox()
    subset_combo.addItem('Test', 'test')
    vg.classification_viz_subset_combo = subset_combo

    captured = {}
    monkeypatch.setattr(
        VisualizationGUI, '_append_classification_chart_font_toolbar',
        lambda self, layout, style_state, redraw_fn: captured.setdefault('redraw_fn', redraw_fn),
    )
    monkeypatch.setattr(
        VisualizationGUI, '_append_chart_export_button', lambda *a, **k: None,
    )

    vg._show_classification_class_distribution_pipeline_plot(
        [_pipeline_result()], _pipeline_result()['data'],
    )

    redraw_fn = captured['redraw_fn']
    canvas = vg.parent.findChildren(FigureCanvas)[0]
    axes_counts = [len(canvas.figure.axes)]
    assert axes_counts[0] > 0
    for _ in range(2):
        redraw_fn()
        axes_counts.append(len(canvas.figure.axes))
    assert len(set(axes_counts)) == 1


def test_populate_classification_single_split_combo():
    """Manual Selection 'Results to display' combo: single splits only (no
    'Train & Test' etc.), limited to splits the loaded results actually have."""
    vg = _new_viz()
    vg._classification_results_have_external = lambda: True

    vg._classification_results_have_internal_test = lambda: False
    combo = QComboBox()
    vg._populate_classification_single_split_combo(combo, preferred_key='test')
    assert [combo.itemData(i) for i in range(combo.count())] == ['train', 'external']
    assert combo.currentData() == 'external'

    vg._classification_results_have_internal_test = lambda: True
    combo = QComboBox()
    vg._populate_classification_single_split_combo(combo, preferred_key='test')
    assert [combo.itemData(i) for i in range(combo.count())] == ['train', 'test', 'external']
    assert combo.currentData() == 'test'


def test_manual_selection_heatmap_axis_state_includes_every_varying_dim():
    vg = _new_viz()
    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': {
            'Classifier': 'LR', 'Feature Selection': 'None',
            'Scaling Method': 'StdSc', 'Problem Type': 'binary',
        },
    }
    axis_state, caption = vg._classification_manual_selection_heatmap_axis_state([r1, r2])
    assert set(axis_state['row_dims']) >= {'Classifier', 'Feature Selection'}
    assert axis_state['fixed'] == {}
    # Scaling Method ('StdSc') is the only dimension shared by both rows.
    assert 'StdSc' in caption


def test_manual_selection_warns_when_nothing_checked(monkeypatch):
    vg = _new_viz()
    vg.combined_curves_checkboxes = []
    warnings = []
    monkeypatch.setattr(
        QMessageBox, 'warning',
        lambda *args, **kwargs: warnings.append(args[1:]) or None,
    )
    vg._show_classification_manual_selection_chart('accuracy')
    assert warnings and warnings[0][0] == 'No Pipelines'


def test_manual_selection_filters_to_checked_pipelines_only(monkeypatch):
    """The manually-checked pipeline list drives the chart, not the full
    results set; no further per-dimension slicing on top of it."""
    from PyQt5.QtWidgets import QWidget

    vg = _new_viz()
    vg.parent = QWidget()
    vg.parent.current_mode = 'classification'

    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': {
            'Classifier': 'LR', 'Feature Selection': 'None',
            'Scaling Method': 'StdSc', 'Problem Type': 'binary',
        },
    }
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1, r2]},
    )()

    stem = vg._pipeline_id_from_data(r1['data'])
    checkboxes = [vg._make_pipeline_compare_checkbox('RF | SKB', stem=stem)]
    checkboxes[0].setChecked(True)
    vg.combined_curves_checkboxes = checkboxes
    combo = QComboBox()
    combo.addItem('Test', 'test')
    vg.combined_curves_data_combo = combo

    captured = {}

    def _fake_render(self, fig, chart_type, pipeline_results, data_type, *a, **k):
        captured.update(
            chart_type=chart_type, pipeline_results=pipeline_results, data_type=data_type,
        )

    monkeypatch.setattr(VisualizationGUI, '_render_classification_chart_figure', _fake_render)

    vg._show_classification_manual_selection_chart('accuracy')

    assert captured['chart_type'] == 'accuracy'
    assert captured['data_type'] == 'Test Only'
    assert len(captured['pipeline_results']) == 1
    assert captured['pipeline_results'][0] is r1


def test_manual_selection_heatmap_dispatches_to_all_metrics_heatmap_renderer(monkeypatch):
    from PyQt5.QtWidgets import QWidget

    vg = _new_viz()
    vg.parent = QWidget()
    vg.parent.current_mode = 'classification'

    r1 = _pipeline_result()
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1]},
    )()

    stem = vg._pipeline_id_from_data(r1['data'])
    checkboxes = [vg._make_pipeline_compare_checkbox('RF | SKB', stem=stem)]
    checkboxes[0].setChecked(True)
    vg.combined_curves_checkboxes = checkboxes
    combo = QComboBox()
    combo.addItem('Test', 'test')
    vg.combined_curves_data_combo = combo

    from classification.classification_visualization import (
        CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE,
    )

    captured = {}

    def _fake_render(self, fig, pipeline_results, chart_type, data_type, *a, **k):
        captured.update(pipeline_results=pipeline_results, chart_type=chart_type)

    monkeypatch.setattr(
        VisualizationGUI, '_render_classification_all_metrics_heatmap', _fake_render,
    )

    vg._show_classification_manual_selection_chart(CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE)

    assert captured['chart_type'] == CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE
    assert len(captured['pipeline_results']) == 1


def test_manual_selection_metric_comparison_matches_all_combinations():
    """Manual Selection Metric Comparison has the same toolbar/trimming as 'Plots of All Combinations'."""
    from PyQt5.QtWidgets import QCheckBox, QDialog, QLabel, QWidget

    vg = _new_viz()
    vg.parent = QWidget()
    vg.parent.current_mode = 'classification'

    r1 = _pipeline_result()
    r1['data'] = dict(r1['data'], **{'Accuracy Train': 0.9, 'Accuracy Test': 0.85})
    r2 = {
        'type': 'csv',
        'data': {
            'Classifier': 'LR', 'Feature Selection': 'None',
            'Scaling Method': 'StdSc', 'Problem Type': 'binary',
            'Accuracy Train': 0.7, 'Accuracy Test': 0.68,
        },
    }
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1, r2]},
    )()

    checkboxes = [
        vg._make_pipeline_compare_checkbox(
            'RF | SKB', stem=vg._pipeline_id_from_data(r1['data']),
        ),
        vg._make_pipeline_compare_checkbox(
            'LR | None', stem=vg._pipeline_id_from_data(r2['data']),
        ),
    ]
    for cb in checkboxes:
        cb.setChecked(True)
    vg.combined_curves_checkboxes = checkboxes
    combo = QComboBox()
    combo.addItem('Test', 'test')
    vg.combined_curves_data_combo = combo

    vg._show_classification_manual_selection_chart('accuracy')

    dialog = vg.parent.findChildren(QDialog)[0]
    caption_texts = [w.text() for w in dialog.findChildren(QLabel)]
    assert any('StdSc' in text and 'Scaling' in text for text in caption_texts)
    label_texts = {w.text() for w in dialog.findChildren(QLabel)}
    assert {'Legend pos.:', 'Plot style:', 'Pipelines per page:'}.issubset(label_texts)
    assert 'CI whiskers' in {c.text() for c in dialog.findChildren(QCheckBox)}
    assert {'Test', 'Custom…'}.issubset({b.text() for b in dialog.findChildren(QPushButton)})


def test_manual_selection_heatmap_has_color_and_values_percent_toolbar():
    """Heatmap All Metrics: color picker + Show values / % sign toggles, same toolbar as 'Plots of All Combinations'."""
    from PyQt5.QtWidgets import QCheckBox, QDialog, QLabel, QWidget

    from classification.classification_visualization import (
        CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE,
    )

    vg = _new_viz()
    vg.parent = QWidget()
    vg.parent.current_mode = 'classification'

    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': {
            'Classifier': 'LR', 'Feature Selection': 'None',
            'Scaling Method': 'StdSc', 'Problem Type': 'binary',
        },
    }
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1, r2]},
    )()

    checkboxes = [
        vg._make_pipeline_compare_checkbox(
            'RF | SKB', stem=vg._pipeline_id_from_data(r1['data']),
        ),
        vg._make_pipeline_compare_checkbox(
            'LR | None', stem=vg._pipeline_id_from_data(r2['data']),
        ),
    ]
    for cb in checkboxes:
        cb.setChecked(True)
    vg.combined_curves_checkboxes = checkboxes
    combo = QComboBox()
    combo.addItem('Test', 'test')
    vg.combined_curves_data_combo = combo

    vg._show_classification_manual_selection_chart(CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE)

    dialog = vg.parent.findChildren(QDialog)[0]
    button_texts = {b.text() for b in dialog.findChildren(QPushButton)}
    assert {'Test', 'Custom…'}.issubset(button_texts)
    checkbox_texts = {c.text() for c in dialog.findChildren(QCheckBox)}
    assert 'Show values' in checkbox_texts
    assert '% sign' in checkbox_texts
    caption_texts = [w.text() for w in dialog.findChildren(QLabel)]
    assert any('StdSc' in text and 'Scaling' in text for text in caption_texts)


def test_heatmap_all_metrics_supports_combo_paging_like_heatmap_one_metric():
    """Heatmap All Metrics gets the same 'Page size' paging Heatmap One metric already has.
    """
    from classification.classification_visualization import (
        CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE,
    )

    vg = _new_viz()
    assert vg._chart_supports_combo_paging('heatmap_accuracy')
    assert vg._chart_supports_combo_paging(CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE)

    pipeline_results = [
        _pipeline_result(),
        {
            'type': 'csv',
            'data': {
                'Classifier': 'LR', 'Feature Selection': 'None',
                'Scaling Method': 'StdSc', 'Problem Type': 'binary',
            },
        },
    ]
    style_state = {'font_size': 10}
    vg._init_combo_page_style_state(
        style_state, pipeline_results, CLASSIFICATION_HEATMAP_ALL_METRICS_CHART_TYPE,
        data_type='Test Only',
    )
    assert style_state.get('combo_total') == 2
    assert 'combo_page_size' in style_state


@pytest.mark.parametrize(
    'chart_type, result_factory',
    [('decision_curve', _decision_curve_pipeline_result), ('calibration_curve', _calibration_pipeline_result)],
)
def test_manual_selection_curve_has_pipeline_color_picker(chart_type, result_factory):
    """Decision/Calibration Curve (Manual Selection): 'Combo:' picker + Custom...
    recolors one pipeline's curve."""
    from PyQt5.QtWidgets import QDialog, QLabel, QWidget

    from classification.classification_plots import ClassificationPlots

    vg = _new_viz()
    vg.parent = QWidget()
    vg.parent.current_mode = 'classification'
    vg.classification_plots = ClassificationPlots()

    r1 = result_factory('RF', 'SKB')
    r2 = result_factory('LR', 'None')
    vg.parent.results_gui = type(
        'R', (), {'load_pipeline_results': lambda self, **k: [r1, r2]},
    )()

    checkboxes = [
        vg._make_pipeline_compare_checkbox(
            'RF | SKB', stem=vg._pipeline_id_from_data(r1['data']),
        ),
        vg._make_pipeline_compare_checkbox(
            'LR | None', stem=vg._pipeline_id_from_data(r2['data']),
        ),
    ]
    for cb in checkboxes:
        cb.setChecked(True)
    vg.combined_curves_checkboxes = checkboxes
    combo = QComboBox()
    combo.addItem('Test', 'test')
    vg.combined_curves_data_combo = combo

    vg._show_classification_manual_selection_chart(chart_type)

    dialog = vg.parent.findChildren(QDialog)[0]
    labels = {w.text() for w in dialog.findChildren(QLabel)}
    assert 'Combo:' in labels
    # Match the pipeline picker by item ids (its tooltip gets overwritten on refresh).
    expected_ids = {vg._pipeline_id_from_data(r1['data']), vg._pipeline_id_from_data(r2['data'])}
    pipeline_combos = [
        c for c in dialog.findChildren(QComboBox)
        if c.count() == 2 and {c.itemData(i) for i in range(2)} == expected_ids
    ]
    assert pipeline_combos


def test_roc_compare_pipeline_footnote_uses_short_label_map():
    """Multiclass ROC compare's numbered pipeline key should also drop
    constant dimensions and rely on the caption, same logic everywhere."""
    vg = _new_viz()
    r1 = _pipeline_result()
    r2 = {
        'type': 'csv',
        'data': dict(r1['data'], **{'Classifier': 'LR', 'Feature Selection': 'None'}),
    }
    short_label_map, caption = vg._classification_curve_compare_label_context([r1, r2])
    footnote = vg._roc_compare_pipeline_footnote([r1, r2], short_label_map=short_label_map)
    assert 'StdSc' not in footnote
    assert '#1' in footnote and '#2' in footnote
    assert 'StdSc' in caption and 'Scaling' in caption


def test_class_distribution_dispatch_builds_a_dialog(monkeypatch):
    vg = _new_viz()
    built = {}

    def _fake_show(self, pipeline_results, data):
        built['called'] = True

    monkeypatch.setattr(
        VisualizationGUI, '_show_classification_class_distribution_pipeline_plot', _fake_show,
    )
    vg._get_selected_classification_pipeline_results = lambda: [_pipeline_result()]
    vg._show_classification_pipeline_plot('class_distribution')
    assert built.get('called')
