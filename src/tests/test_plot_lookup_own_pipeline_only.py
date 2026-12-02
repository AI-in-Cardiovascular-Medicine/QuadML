# -*- coding: utf-8 -*-
"""Plot lookups use only the pipeline's own files, never another pipeline's file in
the same model folder; residuals vs feature refuses mismatched rows."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification import classification_visualization as cv  # noqa: E402
from regression import regression_visualization as rv  # noqa: E402

CLF_ROW = {'Classifier': 'Logistic Regression', 'Cleaning Method': 'None', 'Imputation Algorithm': 'Simple Imputation_median',
           'Scaling Method': 'Standard Scaler', 'Feature Selection': 'Boruta', 'Dimensionality Reduction': 'None'}
REG_ROW = {'Regressor': 'AdaBoost', 'Cleaning Method': 'None', 'Imputation Algorithm': 'MissForest Imputation',
           'Scaling Method': 'Standard Scaler', 'Feature Selection': 'Boruta', 'Dimensionality Reduction': 'None'}


def _other(row, key):
    return {**row, 'Feature Selection': 'Lasso'} if key else row


def test_classification_ignores_other_pipeline_files(tmp_path):
    folder = tmp_path / 'Logistic Regression'
    folder.mkdir()
    other = cv.classification_plot_cache_path(_other(CLF_ROW, True), str(tmp_path), 'test')
    np.savez(other, **{cv.plot_cache_field_key('test', 'roc_curve', 'fpr'): np.array([0.0, 1.0])})
    (folder / Path(other).name.replace('_plot_cache.npz', '_confusion_matrix_test.png')).write_bytes(b'x')
    assert cv._resolve_plot_cache_file(CLF_ROW, str(tmp_path), 'test') is None
    assert cv.classification_plot_data_npz_path(CLF_ROW, str(tmp_path), 'roc_curve', 'test') is None
    assert cv.classification_plot_path(CLF_ROW, str(tmp_path), 'confusion_matrix', 'test') is None
    own = cv.classification_plot_cache_path(CLF_ROW, str(tmp_path), 'test')
    np.savez(own, **{cv.plot_cache_field_key('test', 'roc_curve', 'fpr'): np.array([0.0, 1.0])})
    assert cv._resolve_plot_cache_file(CLF_ROW, str(tmp_path), 'test') == own


def test_regression_ignores_other_pipeline_files(tmp_path):
    folder = tmp_path / 'AdaBoost'
    folder.mkdir()
    other = rv.regression_plot_cache_path(_other(REG_ROW, True), str(tmp_path))
    np.savez(other, **{'test::y_true': np.arange(3.0), 'test::y_pred': np.arange(3.0)})
    other_stem = Path(other).name.replace('_plot_cache.npz', '')
    pd.DataFrame({'x': [1, 2, 3], 'y': [1, 2, 3]}).to_csv(folder / f'{other_stem} selected features test.csv', index=False)
    assert rv.regression_plot_data_npz_path(REG_ROW, str(tmp_path), 'residuals_vs_predicted', 'test') is None
    assert rv.regression_selected_features_csv_path(REG_ROW, str(tmp_path), 'test') is None


def test_legacy_stem_without_cleaning_still_found(tmp_path):
    folder = tmp_path / 'AdaBoost'
    folder.mkdir()
    legacy_stem = rv.regression_reg_key_from_row({k: v for k, v in REG_ROW.items() if k != 'Cleaning Method'})
    np.savez(folder / f'{legacy_stem}_plot_cache.npz', **{'test::y_true': np.arange(3.0), 'test::y_pred': np.arange(3.0)})
    assert rv.regression_plot_data_npz_path(REG_ROW, str(tmp_path), 'residuals_vs_predicted', 'test') is not None


def test_residuals_vs_feature_refuses_mismatched_rows(tmp_path):
    folder = tmp_path / 'AdaBoost'
    folder.mkdir()
    stem = rv.regression_reg_key_from_row(REG_ROW)
    np.savez(folder / f'{stem}_plot_cache.npz', **{'test::y_true': np.arange(5.0), 'test::y_pred': np.arange(5.0)})
    csv = folder / f'{stem} selected features test.csv'
    pd.DataFrame({'age': np.arange(4.0), 'y': np.arange(4.0)}).to_csv(csv, index=False)
    assert rv.load_regression_residuals_vs_feature_arrays(REG_ROW, str(tmp_path), 'test', 'age') is None
    pd.DataFrame({'age': np.arange(5.0), 'y': np.arange(5.0)}).to_csv(csv, index=False)
    feat, y_true, _ = rv.load_regression_residuals_vs_feature_arrays(REG_ROW, str(tmp_path), 'test', 'age')
    assert len(feat) == len(y_true) == 5
