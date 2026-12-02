# -*- coding: utf-8 -*-
"""Survival interpretability keeps explainers on scaled X and labels on pre-scale X."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _PassthroughStep:
    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_columns_ = list(X.columns)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            cols = getattr(self, 'feature_columns_', list(X.columns))
            return X.reindex(columns=cols)
        cols = getattr(self, 'feature_columns_', None)
        return pd.DataFrame(np.asarray(X, dtype=float), columns=cols)


class _ScaleStep:
    """Minimal survival-style scaling wrapper around StandardScaler."""

    def __init__(self):
        self._inner = StandardScaler()
        self.feature_columns_ = None

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_columns_ = list(X_df.columns)
        self._inner.fit(X_df)
        return self

    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_columns_)
        X_df = X_df.reindex(columns=self.feature_columns_)
        arr = self._inner.transform(X_df)
        return pd.DataFrame(arr, columns=self.feature_columns_, index=X_df.index)


class _FSStep:
    """Column mask FS: keep a subset of features."""

    def __init__(self, keep):
        self.keep = list(keep)
        self.selected_columns_ = list(keep)
        self.feature_columns_ = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_columns_ = list(X.columns)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.keep]
        cols = getattr(self, 'feature_columns_', None) or []
        arr = np.asarray(X, dtype=float)
        idx = [cols.index(c) for c in self.keep]
        return arr[:, idx]


def _fit_pipe(with_fs: bool = True) -> Pipeline:
    steps = [
        ('imputation_method', _PassthroughStep()),
        ('scaling_method', _ScaleStep()),
    ]
    if with_fs:
        steps.append(('feature_selection', _FSStep(['age', 'score'])))
    else:
        steps.append(('feature_selection', _PassthroughStep()))
    steps.append(('survival_model', _PassthroughStep()))
    pipe = Pipeline(steps)
    X = pd.DataFrame({
        'age': [40.0, 50.0, 60.0, 70.0],
        'score': [10.0, 20.0, 30.0, 40.0],
        'noise': [1.0, 2.0, 3.0, 4.0],
    })
    pipe.fit(X, y=None)
    return pipe


def test_transform_returns_scaled_model_and_raw_display():
    from survival_interpretability_pipeline import (
        transform_survival_to_model_and_display_input,
    )

    pipe = _fit_pipe(with_fs=True)
    X = pd.DataFrame({
        'age': [55.0],
        'score': [25.0],
        'noise': [2.5],
    })
    X_model, X_display = transform_survival_to_model_and_display_input(pipe, X)

    assert list(X_model.columns) == ['age', 'score']
    assert list(X_display.columns) == ['age', 'score']
    # Display keeps original units
    assert float(X_display.iloc[0]['age']) == 55.0
    assert float(X_display.iloc[0]['score']) == 25.0
    # Model space is standardized (not equal to raw)
    assert abs(float(X_model.iloc[0]['age']) - 55.0) > 1.0
    assert abs(float(X_model.iloc[0]['score']) - 25.0) > 1.0


def test_prepare_data_includes_display_matrices():
    from survival_interpretability_pipeline import prepare_survival_interpretability_data

    pipe = _fit_pipe(with_fs=True)
    X_train = pd.DataFrame({
        'age': [40.0, 50.0, 60.0, 70.0],
        'score': [10.0, 20.0, 30.0, 40.0],
        'noise': [1.0, 2.0, 3.0, 4.0],
    })
    X_test = pd.DataFrame({
        'age': [55.0],
        'score': [25.0],
        'noise': [2.5],
    })
    (
        _pipe_tr, _pipe_te, X_shap_tr, X_shap_te, X_disp_tr, X_disp_te,
    ) = prepare_survival_interpretability_data(pipe, X_train, X_test)

    assert list(X_shap_tr.columns) == ['age', 'score']
    assert list(X_disp_tr.columns) == ['age', 'score']
    assert list(X_shap_te.columns) == ['age', 'score']
    assert list(X_disp_te.columns) == ['age', 'score']

    np.testing.assert_allclose(X_disp_te['age'].to_numpy(), [55.0])
    np.testing.assert_allclose(X_disp_te['score'].to_numpy(), [25.0])
    assert not np.allclose(X_shap_te['age'].to_numpy(), [55.0])


def test_display_helper_prefers_pre_scale_matrix():
    from survival_interpretability import (
        _X_display_for_explain_split,
        _survshap_line_legend_label,
    )

    class _Obj:
        explain_split = 'test'
        X_display_test = pd.DataFrame({'age': [61.0], 'score': [12.0]})
        X_test = pd.DataFrame({'age': [-0.2], 'score': [1.5]})

        def _X_for_explain_split(self, split=None):
            return self.X_test

    interpret = _Obj()
    X_disp = _X_display_for_explain_split(interpret)
    assert float(X_disp.iloc[0]['age']) == 61.0
    label = _survshap_line_legend_label('age', X_disp.iloc[0])
    assert label == 'age = 61'


def test_no_scaler_display_equals_model():
    from survival_interpretability_pipeline import (
        transform_survival_to_model_and_display_input,
    )

    steps = [
        ('imputation_method', _PassthroughStep()),
        ('feature_selection', _FSStep(['age', 'score'])),
        ('survival_model', _PassthroughStep()),
    ]
    pipe = Pipeline(steps)
    X = pd.DataFrame({
        'age': [40.0, 50.0],
        'score': [10.0, 20.0],
        'noise': [1.0, 2.0],
    })
    pipe.fit(X)
    X_model, X_display = transform_survival_to_model_and_display_input(pipe, X.iloc[[1]])
    pd.testing.assert_frame_equal(X_model.reset_index(drop=True), X_display.reset_index(drop=True))
    assert float(X_display.iloc[0]['age']) == 50.0
