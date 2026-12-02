# -*- coding: utf-8 -*-
"""
Sklearn pipeline steps for clustering (impute, scale, feature selection, DR),
used by ClusteringMainPipeline.

Imputation and scaling reuse the Survival feature-only steps (no target column).
ClusteringFeatureSelectionStep and ClusteringDimensionalityReductionStep wrap
shared.pipeline.feature_selector for selection methods (Variance Threshold, Correlation,
Laplacian, Feature Agglomeration) and PCA / ICA / KernelPCA, each with a None
option. Output keeps original column names when possible, else AggFeat_N or
PC*/IC*/KPC*.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.feature_selector import FeatureSelector  # noqa: E402
from shared.pipeline.imputation import SurvivalImputationStep, survival_imputation  # noqa: E402
from shared.pipeline.scaling import SurvivalScalingStep, survival_scaling  # noqa: E402

try:
    from .clustering_config import (
        CLUSTERING_DIM_REDUCTION_METHODS,
        CLUSTERING_FEATURE_SELECTION_METHODS,
        FEATURE_PIPELINE_METHOD_NONE,
    )
except ImportError:
    from clustering_config import (
        CLUSTERING_DIM_REDUCTION_METHODS,
        CLUSTERING_FEATURE_SELECTION_METHODS,
        FEATURE_PIPELINE_METHOD_NONE,
    )


class ClusteringImputationStep(SurvivalImputationStep):
    """Reuse survival imputation step (feature-only, no target)."""


class ClusteringScalingStep(SurvivalScalingStep):
    """Reuse survival scaling step (feature-only, no target)."""


def clustering_imputation(strategy='mean', method='Simple Imputation', **kwargs) -> ClusteringImputationStep:
    return survival_imputation(strategy=strategy, method=method, **kwargs)


def clustering_scaling(method='Standard Scaler', **kwargs) -> ClusteringScalingStep:
    return survival_scaling(method=method, **kwargs)


def _support_columns(X: pd.DataFrame, selector: FeatureSelector, transformed) -> List[str]:
    support = None
    inner = getattr(selector, 'selector', None)
    if inner is not None and hasattr(inner, 'get_support'):
        try:
            support = inner.get_support()
        except Exception:
            support = None
    if support is not None and len(support) == len(X.columns):
        return list(X.columns[support])
    if isinstance(transformed, pd.DataFrame):
        return list(transformed.columns)
    n_cols = transformed.shape[1] if hasattr(transformed, 'shape') else len(transformed[0])
    return list(X.columns[:n_cols])


class _KwargsParamsMixin:
    """Expose ``**kwargs`` settings to sklearn ``get_params`` / ``set_params`` so ``clone`` keeps them."""

    def get_params(self, deep=True):
        return {'method': self.method, 'n_features': self.n_features, **self.kwargs}

    def set_params(self, **params):
        for key, value in params.items():
            if key in ('method', 'n_features'):
                setattr(self, key, value)
            else:
                self.kwargs[key] = value
        return self


class ClusteringFeatureSelectionStep(_KwargsParamsMixin, BaseEstimator, TransformerMixin):
    """Feature selection for unsupervised clustering pipelines (step 1)."""

    def __init__(self, method: str = 'Variance Threshold', n_features: int = 10, **kwargs):
        self.method = method
        self.n_features = n_features
        self.kwargs = dict(kwargs)
        self._selector: Optional[FeatureSelector] = None
        self._output_columns: Optional[List[str]] = None

    def fit(self, X, y=None):
        if self.method not in CLUSTERING_FEATURE_SELECTION_METHODS:
            raise ValueError(
                f'Feature selection method {self.method!r} is not allowed for Clustering. '
                f'Use one of: {list(CLUSTERING_FEATURE_SELECTION_METHODS)}'
            )
        self._selector = FeatureSelector(method=self.method, n_features=self.n_features, **self.kwargs)
        self._selector.fit(X)
        transformed = self._selector.transform(X)
        if isinstance(X, pd.DataFrame):
            if self.method == 'Feature Agglomeration':
                n_cols = (
                    transformed.shape[1]
                    if hasattr(transformed, 'shape')
                    else len(transformed[0])
                )
                self._output_columns = [f'AggFeat_{i + 1}' for i in range(int(n_cols))]
            else:
                self._output_columns = _support_columns(X, self._selector, transformed)
        return self

    def transform(self, X):
        if self._selector is None:
            raise ValueError('ClusteringFeatureSelectionStep is not fitted.')
        transformed = self._selector.transform(X)
        if isinstance(transformed, pd.DataFrame):
            return transformed
        arr = np.asarray(transformed, dtype=float)
        if self._output_columns and arr.shape[1] == len(self._output_columns):
            return pd.DataFrame(arr, index=getattr(X, 'index', None), columns=self._output_columns)
        return arr


def clustering_feature_selection(method='Variance Threshold', n_features=10, **kwargs) -> ClusteringFeatureSelectionStep:
    return ClusteringFeatureSelectionStep(method=method, n_features=n_features, **kwargs)


class ClusteringDimensionalityReductionStep(_KwargsParamsMixin, BaseEstimator, TransformerMixin):
    """Dimensionality reduction for unsupervised clustering pipelines (step 2)."""

    def __init__(self, method: str = FEATURE_PIPELINE_METHOD_NONE, n_features: int = 10, **kwargs):
        self.method = method
        self.n_features = n_features
        self.kwargs = dict(kwargs)
        self._selector: Optional[FeatureSelector] = None
        self._output_columns: Optional[List[str]] = None

    def fit(self, X, y=None):
        method = self.method if self.method in CLUSTERING_DIM_REDUCTION_METHODS else None
        if method is None:
            raise ValueError(
                f'Dimensionality reduction method {self.method!r} is not allowed for Clustering. '
                f'Use one of: {list(CLUSTERING_DIM_REDUCTION_METHODS)}'
            )
        self._selector = FeatureSelector(method=self.method, n_features=self.n_features, **self.kwargs)
        self._selector.fit(X)
        transformed = self._selector.transform(X)
        n_cols = (
            transformed.shape[1]
            if hasattr(transformed, 'shape')
            else len(transformed[0])
        )
        if self.method == 'Principal Component Analysis':
            self._output_columns = [f'PC{i + 1}' for i in range(int(n_cols))]
        elif self.method == 'Independent Component Analysis':
            self._output_columns = [f'IC{i + 1}' for i in range(int(n_cols))]
        elif self.method == 'Kernel Principal Component Analysis':
            self._output_columns = [f'KPC{i + 1}' for i in range(int(n_cols))]
        elif isinstance(X, pd.DataFrame):
            self._output_columns = _support_columns(X, self._selector, transformed)
        else:
            self._output_columns = [f'feature_{i + 1}' for i in range(int(n_cols))]
        return self

    def transform(self, X):
        if self._selector is None:
            raise ValueError('ClusteringDimensionalityReductionStep is not fitted.')
        transformed = self._selector.transform(X)
        if isinstance(transformed, pd.DataFrame):
            if self._output_columns and list(transformed.columns) != list(self._output_columns):
                if transformed.shape[1] == len(self._output_columns):
                    out = transformed.copy()
                    out.columns = self._output_columns
                    return out
            return transformed
        arr = np.asarray(transformed, dtype=float)
        if self._output_columns and arr.shape[1] == len(self._output_columns):
            return pd.DataFrame(arr, index=getattr(X, 'index', None), columns=self._output_columns)
        return arr


def clustering_dimensionality_reduction(
    method=FEATURE_PIPELINE_METHOD_NONE,
    n_features=10,
    **kwargs,
) -> ClusteringDimensionalityReductionStep:
    return ClusteringDimensionalityReductionStep(method=method, n_features=n_features, **kwargs)
