# -*- coding: utf-8 -*-
"""Classification results FS/DR columns, legacy normalize, and filters."""
from __future__ import annotations

import os
import sys

import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLASSIFICATION_DIR = os.path.join(_CODE_DIR, 'classification')
for _path in (_CODE_DIR, _CLASSIFICATION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from classification.classification_config import (  # noqa: E402
    CLASSIFICATION_FEATURE_SELECTION_METHODS,
)
from shared.results.abbreviations import restore_dimensionality_reduction_method_name  # noqa: E402
from shared.results.results_format import (  # noqa: E402
    FINAL_RESULTS_COLUMN_PRIORITY,
    classification_configuration_params_for_row,
    normalize_classification_result_row,
    normalize_classification_results_dataframe,
)


def test_column_priority_places_dr_after_feature_selection():
    fs = FINAL_RESULTS_COLUMN_PRIORITY.index('Feature Selection')
    dr = FINAL_RESULTS_COLUMN_PRIORITY.index('Dimensionality Reduction')
    pipe = FINAL_RESULTS_COLUMN_PRIORITY.index('Feature Pipeline')
    assert fs < dr < pipe
    assert FINAL_RESULTS_COLUMN_PRIORITY.index('Imputation Algorithm') > pipe


def test_normalize_legacy_pca_in_feature_selection():
    row = normalize_classification_result_row({
        'Classifier': 'Logistic Regression',
        'Feature Selection': 'Principal Component Analysis',
        'Imputation Algorithm': 'simple_mean',
        'Scaling Method': 'Standard Scaler',
        'Accuracy Train': 0.8,
    })
    assert row['Feature Selection'] == 'None'
    assert row['Dimensionality Reduction'] == 'Principal Component Analysis'
    assert 'Feature Pipeline' in row
    assert 'Principal Component Analysis' in str(row['Feature Pipeline'])


def test_normalize_legacy_kernel_pca_and_lda_in_feature_selection():
    kpca = normalize_classification_result_row({
        'Feature Selection': 'Kernel Principal Component Analysis',
    })
    assert kpca['Feature Selection'] == 'None'
    assert kpca['Dimensionality Reduction'] == 'Kernel Principal Component Analysis'

    lda = normalize_classification_result_row({
        'Feature Selection': 'Linear Discriminant Analysis',
    })
    assert lda['Feature Selection'] == 'None'
    assert lda['Dimensionality Reduction'] == 'Linear Discriminant Analysis'


def test_normalize_keeps_explicit_fs_dr():
    row = normalize_classification_result_row({
        'Feature Selection': 'Select K Best',
        'Dimensionality Reduction': 'Independent Component Analysis',
    })
    assert row['Feature Selection'] == 'Select K Best'
    assert row['Dimensionality Reduction'] == 'Independent Component Analysis'


def test_normalize_missing_dr_defaults_to_none():
    row = normalize_classification_result_row({
        'Feature Selection': 'Lasso',
    })
    assert row['Feature Selection'] == 'Lasso'
    assert row['Dimensionality Reduction'] == 'None'


def test_dataframe_normalize_splits_legacy_and_orders_columns():
    df = pd.DataFrame([
        {
            'Classifier': 'Logistic Regression',
            'Feature Selection': 'Principal Component Analysis',
            'Accuracy Train': 0.9,
        }
    ])
    out = normalize_classification_results_dataframe(df)
    assert list(out['Feature Selection']) == ['None']
    assert list(out['Dimensionality Reduction']) == ['Principal Component Analysis']
    cols = list(out.columns)
    assert cols.index('Feature Selection') < cols.index('Dimensionality Reduction')
    assert cols.index('Dimensionality Reduction') < cols.index('Feature Pipeline')


def test_configuration_params_include_dr_and_pipeline():
    params = dict(classification_configuration_params_for_row({
        'Classifier': 'Logistic Regression',
        'Feature Selection': 'Select K Best',
        'Dimensionality Reduction': 'None',
    }))
    assert params['Dimensionality Reduction'] == 'None'
    assert 'Feature Pipeline' in params


def test_results_gui_classification_feature_filter_allowlist():
    source = open(
        os.path.join(_CODE_DIR, 'shared', 'gui', 'results_gui.py'),
        encoding='utf-8',
    ).read()
    assert 'CLASSIFICATION_FEATURE_SELECTION_METHODS' in source
    assert 'restore_dimensionality_reduction_method_name' in source
    defaults = source.split('def _default_feature_filter_items_for_mode')[1].split(
        'def _filter_feature_items_for_mode'
    )[0]
    assert "current_mode == 'classification'" in defaults
    identity = source.split('def _pipeline_identity_key')[1].split(
        'def _is_external_metric_column'
    )[0]
    assert "'Dimensionality Reduction'" in identity
    assert 'Select K Best' in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Principal Component Analysis' not in CLASSIFICATION_FEATURE_SELECTION_METHODS
    assert 'Linear Discriminant Analysis' not in CLASSIFICATION_FEATURE_SELECTION_METHODS
    merge = open(
        os.path.join(_CODE_DIR, 'classification', 'search_classification.py'),
        encoding='utf-8',
    ).read()
    merge_fn = merge.split('def merge_and_save_to_csv')[1]
    assert 'Dimensionality Reduction' in merge_fn
    assert 'Feature Pipeline' in merge_fn
