# -*- coding: utf-8 -*-
"""Classification heatmap: user-chosen X/Y pipeline dimensions, fixed values
for the rest, and a caption for dimensions that never varied.
"""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import pandas as pd
import pytest

pytest.importorskip('PyQt5')

from PyQt5.QtWidgets import QApplication, QComboBox, QVBoxLayout, QWidget  # noqa: E402

from classification.classification_visualization import (  # noqa: E402
    classification_heatmap_constant_dimensions,
    classification_heatmap_constant_dimensions_caption,
    classification_heatmap_default_axis_state,
    classification_heatmap_dimension_values,
)
from shared.plots.plotting import Plotting  # noqa: E402
from shared.gui.visualization_gui import VisualizationGUI  # noqa: E402

_APP = QApplication.instance() or QApplication([])


def _mixed_pipeline_df() -> pd.DataFrame:
    rows = []
    for c in ('LR', 'RF', 'SVC'):
        for fs in ('SKB', 'RFE', 'None'):
            rows.append({
                'Classifier': c,
                'Feature Selection': fs,
                'Scaling Method': 'StdSc',
                'Cleaning Method': 'IQR',
                'Imputation Algorithm': 'Simple Imputation_median',
                'Dimensionality Reduction': None,
                'NPV Test': 0.5,
            })
    return pd.DataFrame(rows)


def test_dimension_values_treats_nan_stage_as_the_none_method():
    df = _mixed_pipeline_df()
    values = classification_heatmap_dimension_values(df)
    assert values['Classifier'] == ['LR', 'RF', 'SVC']
    assert values['Feature Selection'] == ['SKB', 'RFE', 'No selection']
    # A NaN cell here is pandas turning the literal method name "None" into
    # NA, not missing data: every row used no Dimensionality Reduction.
    assert values['Dimensionality Reduction'] == ['No DR']


def test_constant_dimensions_and_caption():
    df = _mixed_pipeline_df()
    values = classification_heatmap_dimension_values(df)
    constant = classification_heatmap_constant_dimensions(values)
    assert constant == {
        'Scaling Method': 'StdSc',
        'Cleaning Method': 'IQR',
        'Imputation Algorithm': 'SimpImp(med)',
        'Dimensionality Reduction': 'No DR',
    }
    caption = classification_heatmap_constant_dimensions_caption(constant)
    assert caption.startswith('All pipelines used ')
    assert 'StdSc for Scaling' in caption
    assert 'IQR for Cleaning' in caption
    assert 'no Dimensionality Reduction' in caption
    assert caption.endswith('.')


def test_two_scaling_methods_one_nan_are_not_collapsed_to_one():
    # A NaN Scaling Method cell (pandas' NA for the literal method name
    # "None") must not be treated as missing data and dropped; that would make
    # a pipeline set that actually used 2 scaling methods look constant and
    # silently blend both methods into the same heatmap cell.
    rows = []
    for scaling in ('Standard Scaler', None):
        rows.append({
            'Classifier': 'LR', 'Feature Selection': 'SKB',
            'Scaling Method': scaling,
            'Accuracy Test': 0.9 if scaling else 0.1,
        })
    df = pd.DataFrame(rows)
    values = classification_heatmap_dimension_values(df)
    assert values['Scaling Method'] == ['StdSc', 'No scaling']
    constant = classification_heatmap_constant_dimensions(values)
    assert 'Scaling Method' not in constant

    pivot = Plotting.prepare_metric_heatmap_pivot_by_axes(
        df, 'Accuracy Test', row_dim='Classifier', col_dim='Scaling Method',
    )
    assert pivot.loc['LR', 'StdSc'] == 0.9
    assert pivot.loc['LR', 'No scaling'] == 0.1


def test_default_axis_state_uses_model_and_feature_selection():
    df = _mixed_pipeline_df()
    values = classification_heatmap_dimension_values(df)
    state = classification_heatmap_default_axis_state(values)
    assert state['row_dim'] == 'Classifier'
    assert state['col_dim'] == 'Feature Selection'
    assert state['fixed'] == {}  # only 2 varying dims here, both used as axes


def test_pivot_by_axes_respects_fixed_filter():
    rows = []
    for c in ('LR', 'RF'):
        for dr in ('PCA', 'None'):
            rows.append({
                'Classifier': c, 'Feature Selection': 'SKB',
                'Dimensionality Reduction': dr, 'NPV Test': 0.1 if dr == 'PCA' else 0.9,
            })
    df = pd.DataFrame(rows)
    pivot = Plotting.prepare_metric_heatmap_pivot_by_axes(
        df, 'NPV Test', row_dim='Classifier', col_dim='Dimensionality Reduction',
        fixed={'Feature Selection': 'SKB'},
    )
    assert pivot is not None
    assert set(pivot.index) == {'LR', 'RF'}
    assert set(pivot.columns) == {'PCA', 'No DR'}
    assert pivot.loc['LR', 'PCA'] == 0.1


class _FakeParent:
    current_mode = 'classification'


def test_axis_toolbar_y_combo_offers_every_dim_including_x():
    vg = VisualizationGUI.__new__(VisualizationGUI)
    vg.parent = _FakeParent()
    dim_values = {
        'Classifier': ['LR', 'RF'],
        'Feature Selection': ['SKB', 'RFE'],
        'Dimensionality Reduction': ['PCA', 'None'],
    }
    axis_state = {
        'row_dim': 'Classifier', 'col_dim': 'Feature Selection',
        'fixed': {'Dimensionality Reduction': 'PCA'},
    }
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_heatmap_axis_toolbar(
        layout, axis_state=axis_state, dim_values=dim_values,
        redraw_fn=lambda: None,
    )
    y_combo, x_combo = host.findChildren(QComboBox)[:2]
    y_items = {y_combo.itemText(i) for i in range(y_combo.count())}
    x_items = {x_combo.itemText(i) for i in range(x_combo.count())}
    # Both combos list every varying dimension, including the other combo's
    # current one.
    assert y_items == {'Model', 'Feature Selection', 'Dimensionality Reduction'}
    assert x_items == {'Model', 'Feature Selection', 'Dimensionality Reduction'}


def test_axis_toolbar_swaps_when_y_picks_xs_current_dim():
    vg = VisualizationGUI.__new__(VisualizationGUI)
    vg.parent = _FakeParent()
    dim_values = {
        'Classifier': ['LR', 'RF'],
        'Feature Selection': ['SKB', 'RFE'],
        'Dimensionality Reduction': ['PCA', 'None'],
    }
    axis_state = {
        'row_dim': 'Classifier', 'col_dim': 'Feature Selection',
        'fixed': {'Dimensionality Reduction': 'PCA'},
    }
    redraws = []
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_heatmap_axis_toolbar(
        layout, axis_state=axis_state, dim_values=dim_values,
        redraw_fn=lambda: redraws.append(1),
    )
    y_combo = host.findChildren(QComboBox)[0]
    # Y picks X's current dimension, which must swap the two axes.
    y_combo.setCurrentText('Feature Selection')
    assert axis_state['row_dim'] == 'Feature Selection'
    assert axis_state['col_dim'] == 'Classifier'
    assert axis_state['fixed'] == {'Dimensionality Reduction': 'PCA'}
    assert len(redraws) == 1


def test_axis_toolbar_swap_works_with_only_two_varying_dimensions():
    # Only Model and Feature Selection vary; swapping must still work.
    vg = VisualizationGUI.__new__(VisualizationGUI)
    vg.parent = _FakeParent()
    dim_values = {
        'Classifier': ['LR', 'RF'],
        'Feature Selection': ['SKB', 'RFE'],
    }
    axis_state = {'row_dim': 'Classifier', 'col_dim': 'Feature Selection', 'fixed': {}}
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_heatmap_axis_toolbar(
        layout, axis_state=axis_state, dim_values=dim_values,
        redraw_fn=lambda: None,
    )
    y_combo = host.findChildren(QComboBox)[0]
    y_combo.setCurrentText('Feature Selection')
    assert axis_state['row_dim'] == 'Feature Selection'
    assert axis_state['col_dim'] == 'Classifier'


def test_axis_toolbar_absent_below_two_dimensions():
    vg = VisualizationGUI.__new__(VisualizationGUI)
    vg.parent = _FakeParent()
    host = QWidget()
    layout = QVBoxLayout(host)
    vg._append_classification_heatmap_axis_toolbar(
        layout,
        axis_state={'row_dim': 'Classifier', 'col_dim': None, 'fixed': {}},
        dim_values={'Classifier': ['LR', 'RF']},
        redraw_fn=lambda: None,
    )
    assert layout.count() == 0
