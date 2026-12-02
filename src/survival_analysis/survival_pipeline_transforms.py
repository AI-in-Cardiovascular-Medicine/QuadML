# -*- coding: utf-8 -*-
"""
Survival-only feature-selection wrappers.

``SurvivalImputationStep`` / ``SurvivalScalingStep`` live in ``imputation.py`` and
``scaling.py``. This module re-exports them for joblib pickle compatibility and
hosts ``SurvivalFeatureSelectionStep``.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.feature_selector import (  # noqa: E402
    FeatureSelector,
    clear_feature_selection_notes,
    drain_feature_selection_notes,
    format_feature_selection_notes,
)
from shared.pipeline.imputation import (  # noqa: E402
    SurvivalImputationStep as _SurvivalImputationStep,
    coerce_survival_feature_frame,
    survival_imputation,
)
from shared.pipeline.scaling import (  # noqa: E402
    SurvivalScalingStep as _SurvivalScalingStep,
    survival_scaling,
)

# Keep in sync with FeatureSelector.get_selected_features / transform behaviour.
METHODS_EMITTING_COMPONENTS = frozenset({
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
    'Linear Discriminant Analysis',
})

METHODS_USING_SUPPORT_MASK = frozenset({
    'None',
    'Select K Best',
    'Recursive Feature Elimination',
    'Select Percentile',
    'Select from Model',
    'Mutual Information',
    'Lasso',
    'Variance Threshold',
    'Sequential Forward Selection',
    'Sequential Backward Selection',
    'Tree Based Feature Selection',
})

_COMPONENT_PREFIX = {
    'Principal Component Analysis': 'PC',
    'Independent Component Analysis': 'IC',
    'Kernel Principal Component Analysis': 'KPC',
    'Linear Discriminant Analysis': 'LD',
}


def _as_2d_array(X) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


class SurvivalImputationStep(_SurvivalImputationStep):
    """Backward-compatible alias; class lives in ``imputation.py``."""


class SurvivalScalingStep(_SurvivalScalingStep):
    """Backward-compatible alias; class lives in ``scaling.py``."""


def _column_names_from_support_mask(
    X,
    support,
) -> List[str]:
    mask = np.asarray(support, dtype=bool)
    if isinstance(X, pd.DataFrame):
        return list(X.columns[mask])
    return [f'feature_{i}' for i in np.where(mask)[0]]


def selected_column_names_from_support(
    X,
    selector,
) -> List[str]:
    """
    Column names retained by a fitted sklearn selector (positional, not label lookup).

    ``X.columns[indices]`` treats integers as labels and raises ``'[0, 1] not in index'``
    when columns are feature names (strings).
    """
    return _column_names_from_support_mask(X, selector.get_support())


def _component_output_column_names(
    method: str,
    selector,
    n_features: int,
) -> List[str]:
    prefix = _COMPONENT_PREFIX[method]
    if hasattr(selector, 'n_components_'):
        n = int(selector.n_components_)
    elif hasattr(selector, 'components_') and selector.components_ is not None:
        n = int(selector.components_.shape[0])
    else:
        n = int(n_features)
    return [f'{prefix}{i + 1}' for i in range(n)]


def output_column_names_after_selection(
    X,
    feature_selector: FeatureSelector,
) -> List[str]:
    """
    Column names for the matrix emitted by ``FeatureSelector.transform``.

    Subset selectors keep original feature names; PCA / ICA / LDA emit components.
    """
    method = feature_selector.method
    selector = feature_selector.selector

    if method in METHODS_EMITTING_COMPONENTS:
        return _component_output_column_names(method, selector, feature_selector.n_features)

    if method == 'Boruta':
        if selector is not None and getattr(selector, 'support_', None) is not None:
            return _column_names_from_support_mask(X, selector.support_)
        raise ValueError('Boruta selector is not fitted.')

    if method in METHODS_USING_SUPPORT_MASK:
        if selector is not None and hasattr(selector, 'get_support'):
            return selected_column_names_from_support(X, selector)
        raise ValueError(f'{method} selector is not fitted or lacks get_support().')

    if selector is not None and hasattr(selector, 'get_support'):
        return selected_column_names_from_support(X, selector)

    if isinstance(X, pd.DataFrame):
        return list(X.columns)
    arr = _as_2d_array(X)
    return [f'feature_{i}' for i in range(arr.shape[1])]


def _reconcile_transform_column_names(
    X,
    feature_selector: FeatureSelector,
    n_output_cols: int,
    current_names: List[str],
) -> List[str]:
    """Align stored column names with the width of ``transform`` output."""
    if len(current_names) == n_output_cols:
        return current_names

    method = feature_selector.method
    selector = feature_selector.selector

    if method in METHODS_EMITTING_COMPONENTS:
        prefix = _COMPONENT_PREFIX[method]
        return [f'{prefix}{i + 1}' for i in range(n_output_cols)]

    if method == 'Boruta' and selector is not None and getattr(selector, 'support_', None) is not None:
        names = _column_names_from_support_mask(X, selector.support_)
        if len(names) == n_output_cols:
            return names

    if selector is not None and hasattr(selector, 'get_support'):
        names = selected_column_names_from_support(X, selector)
        if len(names) == n_output_cols:
            return names

    return [f'feature_{i}' for i in range(n_output_cols)]


class SurvivalFeatureSelectionStep(BaseEstimator, TransformerMixin):
    """Wrap ``FeatureSelector``; retain names via boolean mask; emit DataFrame."""

    _CORE_PARAMS = frozenset({
        'method', 'n_features', 'task_type', 'duration_column', 'event_column',
    })

    def __init__(
        self,
        method='Select K Best',
        n_features=20,
        task_type='survival',
        duration_column=None,
        event_column=None,
        **kwargs,
    ):
        self.method = method
        self.n_features = n_features
        self.task_type = task_type
        self.duration_column = duration_column
        self.event_column = event_column
        self._fs_extra_params = dict(kwargs)
        self._inner = None
        self.selected_columns_: List[str] = []
        self.fs_notes_: List[str] = []

    def get_params(self, deep=True):
        params = {
            'method': self.method,
            'n_features': self.n_features,
            'task_type': self.task_type,
            'duration_column': self.duration_column,
            'event_column': self.event_column,
        }
        params.update(getattr(self, '_fs_extra_params', {}))
        return params

    def set_params(self, **params):
        extra = dict(getattr(self, '_fs_extra_params', {}))
        for key, value in params.items():
            if key in self._CORE_PARAMS:
                setattr(self, key, value)
            else:
                extra[key] = value
        self._fs_extra_params = extra
        return self

    def _feature_selector_kwargs(self):
        kwargs = dict(getattr(self, '_fs_extra_params', {}))
        if self.duration_column:
            kwargs['duration_column'] = self.duration_column
        if self.event_column:
            kwargs['event_column'] = self.event_column
        return kwargs

    def fit(self, X, y=None):
        X_df, _ = coerce_survival_feature_frame(X)
        clear_feature_selection_notes()
        self.fs_notes_ = []
        self._inner = FeatureSelector(
            method=self.method,
            n_features=self.n_features,
            task_type=self.task_type,
            **self._feature_selector_kwargs(),
        )
        try:
            self._inner.fit(X_df, y)
        finally:
            # Capture FS notes from this fit (CV clones each leave their own).
            self.fs_notes_ = drain_feature_selection_notes()
        if getattr(self._inner, 'selector', None) is not None:
            self.selected_columns_ = output_column_names_after_selection(
                X_df, self._inner,
            )
            Xt = _as_2d_array(self._inner.transform(X_df))
            self.selected_columns_ = _reconcile_transform_column_names(
                X_df, self._inner, Xt.shape[1], self.selected_columns_,
            )
        else:
            self.selected_columns_ = list(X_df.columns)
        return self

    def get_fs_notes_text(self) -> str:
        """One-line FS notes for progress / Final_Results."""
        return format_feature_selection_notes(getattr(self, 'fs_notes_', None))

    def transform(self, X):
        if self._inner is None:
            raise ValueError('SurvivalFeatureSelectionStep is not fitted.')
        X_df, _ = coerce_survival_feature_frame(X)
        Xt = self._inner.transform(X_df)
        arr = _as_2d_array(Xt)
        cols = self.selected_columns_
        if len(cols) != arr.shape[1]:
            cols = _reconcile_transform_column_names(
                X_df, self._inner, arr.shape[1], cols,
            )
        index = X_df.index if isinstance(X_df, pd.DataFrame) else None
        return pd.DataFrame(arr, columns=cols, index=index)

    def get_selected_features(self, X) -> List[str]:
        """Original feature names for export / interpretability (via ``FeatureSelector``).

        DR methods return their component names (PC1, IC1, KPC1, ...).
        """
        if self.method in METHODS_EMITTING_COMPONENTS and self.selected_columns_:
            return list(self.selected_columns_)
        if self._inner is not None:
            X_df, _ = coerce_survival_feature_frame(X)
            return self._inner.get_selected_features(X_df)
        if self.selected_columns_:
            return list(self.selected_columns_)
        return []


def survival_feature_selection(
    method='Select K Best',
    n_features=20,
    duration_column=None,
    event_column=None,
    **kwargs,
) -> SurvivalFeatureSelectionStep:
    return SurvivalFeatureSelectionStep(
        method=method,
        n_features=n_features,
        task_type='survival',
        duration_column=duration_column,
        event_column=event_column,
        **kwargs,
    )


def extract_fs_notes_from_fitted_pipeline(fitted_pipeline) -> str:
    """
    Read ``FS notes`` from a fitted sklearn Pipeline's survival FS step.

    Safe no-op when the step is missing (descriptive models / other tasks).
    """
    try:
        steps = getattr(fitted_pipeline, 'named_steps', None) or {}
        fs_step = steps.get('feature_selection')
        if fs_step is None:
            return ''
        if hasattr(fs_step, 'get_fs_notes_text'):
            return str(fs_step.get_fs_notes_text() or '').strip()
        return format_feature_selection_notes(getattr(fs_step, 'fs_notes_', None))
    except Exception:
        return ''
