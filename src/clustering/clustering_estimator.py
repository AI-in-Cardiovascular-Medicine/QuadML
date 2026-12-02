# -*- coding: utf-8 -*-
"""
Sklearn-compatible clustering estimator and the impute, scale, FS, DR, model
pipeline used by Clustering search.

ClusteringEstimator stores every algorithm's hyperparameters and builds the
matching sklearn (or genieclust) object in fit(); Genie is fit on a dense
float array. predict() is inductive for K-Means, Birch and GMM. DBSCAN,
Agglomerative, Spectral, OPTICS, HDBSCAN and Genie are transductive: they
return training labels_ and error if the row count does not match.

ClusteringMainPipeline.get_pipeline() stacks the four preprocessing steps and
the estimator; optional sklearn memory caches the preprocessing across
hyperparameter trials. build_clustering_estimator() is the search layer's factory.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import (
    HDBSCAN,
    AgglomerativeClustering,
    Birch,
    DBSCAN,
    KMeans,
    OPTICS,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from spectral_scaled_gamma import ScaledGammaSpectralClustering  # noqa: E402
from clustering_pipeline_transforms import (  # noqa: E402
    clustering_dimensionality_reduction,
    clustering_feature_selection,
    clustering_imputation,
    clustering_scaling,
)

try:
    from .clustering_config import (
        CLUSTERING_DIM_REDUCTION_METHODS,
        DEFAULT_RANDOM_STATE,
        FEATURE_PIPELINE_METHOD_NONE,
        coerce_dr_for_feature_selection,
        dimensionality_reduction_forced_none,
    )
except ImportError:
    from clustering_config import (
        CLUSTERING_DIM_REDUCTION_METHODS,
        DEFAULT_RANDOM_STATE,
        FEATURE_PIPELINE_METHOD_NONE,
        coerce_dr_for_feature_selection,
        dimensionality_reduction_forced_none,
    )

class ClusteringEstimator(BaseEstimator, ClusterMixin):
    """Sklearn-compatible wrapper for clustering algorithms."""

    def __init__(
        self,
        model_name: str = 'K-Means',
        n_clusters: int = 3,
        init: str = 'k-means++',
        n_init: Union[int, str] = 'auto',
        max_iter: int = 300,
        linkage: str = 'ward',
        eps: float = 0.5,
        min_samples: Optional[int] = None,
        xi: float = 0.05,
        min_cluster_size: Optional[float] = None,
        metric: str = 'euclidean',
        cluster_method: str = 'xi',
        cluster_selection_method: str = 'eom',
        n_components: int = 3,
        covariance_type: str = 'full',
        affinity: str = 'rbf',
        gamma: float = 1.0,
        n_neighbors: int = 10,
        threshold: float = 0.5,
        gini_threshold: float = 0.3,
        random_state: int = DEFAULT_RANDOM_STATE,
    ):
        self.model_name = model_name
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.linkage = linkage
        self.eps = eps
        self.min_samples = min_samples
        self.xi = xi
        self.min_cluster_size = min_cluster_size
        self.metric = metric
        self.cluster_method = cluster_method
        self.cluster_selection_method = cluster_selection_method
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.affinity = affinity
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.threshold = threshold
        self.gini_threshold = gini_threshold
        self.random_state = random_state
        self._fitted = None
        self.labels_ = None

    def _density_min_samples(self) -> int:
        """DBSCAN/OPTICS min_samples: 5 when unset (HDBSCAN keeps None)."""
        return 5 if self.min_samples is None else self.min_samples

    def _build_estimator(self):
        name = self.model_name
        if name == 'K-Means':
            return KMeans(
                n_clusters=self.n_clusters,
                init=self.init,
                n_init=self.n_init,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
        if name == 'Agglomerative Clustering':
            kwargs = {'n_clusters': self.n_clusters, 'linkage': self.linkage}
            if self.linkage != 'ward':
                kwargs['metric'] = 'euclidean'
            return AgglomerativeClustering(**kwargs)
        if name == 'Genie':
            try:
                import genieclust
            except Exception as exc:
                raise ImportError(
                    'Genie requires the genieclust package '
                    f'(pip install genieclust). Import error: {exc}'
                ) from exc
            return genieclust.Genie(
                n_clusters=int(self.n_clusters),
                gini_threshold=float(self.gini_threshold),
            )
        if name == 'DBSCAN':
            return DBSCAN(eps=self.eps, min_samples=self._density_min_samples())
        if name == 'OPTICS':
            return OPTICS(
                min_samples=self._density_min_samples(),
                xi=self.xi,
                min_cluster_size=self.min_cluster_size,
                metric=self.metric,
                cluster_method=self.cluster_method,
            )
        if name == 'HDBSCAN':
            # With min_samples=None, HDBSCAN uses min_cluster_size (not searched).
            return HDBSCAN(
                min_cluster_size=self.min_cluster_size or 5,
                min_samples=self.min_samples,
                cluster_selection_method=self.cluster_selection_method,
            )
        if name == 'Gaussian Mixture Model':
            # n_init=10: sklearn's default (1) is a single EM restart, too few
            # to reliably compare different n_components (matches the search
            # layer's own GMM instance in clustering_models.py).
            return GaussianMixture(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                random_state=self.random_state,
                n_init=10,
            )
        if name == 'Spectral Clustering':
            return ScaledGammaSpectralClustering(
                n_clusters=self.n_clusters,
                affinity=self.affinity,
                gamma=self.gamma,
                n_neighbors=self.n_neighbors,
                random_state=self.random_state,
                assign_labels='kmeans',
            )
        if name == 'Birch':
            return Birch(threshold=self.threshold, n_clusters=self.n_clusters)
        raise ValueError(f'Unsupported clustering model: {name}')

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        self._fitted = self._build_estimator()
        # Genie expects a dense float matrix (DataFrame can fail in some builds).
        X_fit = (
            np.asarray(X_df, dtype=float)
            if self.model_name == 'Genie'
            else X_df
        )
        if isinstance(self._fitted, GaussianMixture):
            self._fitted.fit(X_fit)
            self.labels_ = self._fitted.predict(X_fit)
        elif hasattr(self._fitted, 'fit_predict'):
            self.labels_ = self._fitted.fit_predict(X_fit)
        else:
            self._fitted.fit(X_fit)
            self.labels_ = self._fitted.labels_
        self.n_features_in_ = int(X_df.shape[1])
        if isinstance(X_df, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X_df.columns, dtype=object)
        return self

    def predict(self, X):
        """Assign clusters without refitting.

        Inductive estimators (K-Means, Birch, GMM) use their fitted ``predict``.
        Transductive estimators (DBSCAN, Agglomerative, Spectral, Genie) reuse
        ``labels_`` from ``fit`` when no reliable new-sample ``predict`` exists.
        """
        if self._fitted is None:
            raise ValueError('ClusteringEstimator is not fitted.')
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        # Genie is hierarchical / MST-based; keep training labels for same-N scoring.
        if self.model_name == 'Genie':
            if self.labels_ is None:
                raise ValueError('ClusteringEstimator has no fitted labels.')
            labels = np.asarray(self.labels_)
            if labels.shape[0] != X_df.shape[0]:
                raise ValueError(
                    f'{self.model_name} does not support predicting on new data; '
                    f'expected {labels.shape[0]} samples, got {X_df.shape[0]}.'
                )
            return labels
        # Prefer real inductive predict; never call fit_predict again.
        if hasattr(self._fitted, 'predict') and callable(getattr(self._fitted, 'predict')):
            return np.asarray(self._fitted.predict(X_df))
        if self.labels_ is None:
            raise ValueError('ClusteringEstimator has no fitted labels.')
        labels = np.asarray(self.labels_)
        if labels.shape[0] != X_df.shape[0]:
            raise ValueError(
                f'{self.model_name} does not support predicting on new data; '
                f'expected {labels.shape[0]} samples, got {X_df.shape[0]}.'
            )
        return labels

    def fit_predict(self, X, y=None):
        self.fit(X, y)
        return self.labels_


class ClusteringMainPipeline:
    """Build imputation, scaling, feature selection, DR, then clustering model."""

    @staticmethod
    def _resolve_fs_dr_steps(
        feature_selection,
        fs_params,
        n_features,
        dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE,
        dr_params=None,
        dr_n_features=None,
    ):
        """
        Resolve FS/DR method names for the sequential pipeline.

        Transitional routing: until search wires a separate DR list, callers may
        still pass PCA/ICA as ``feature_selection``. Those are moved to the DR
        step when DR is still None.
        """
        fs_method = str(feature_selection or FEATURE_PIPELINE_METHOD_NONE)
        fs_params = dict(fs_params or {})
        dr_method = str(
            dimensionality_reduction
            if dimensionality_reduction is not None
            else FEATURE_PIPELINE_METHOD_NONE
        )
        dr_params = dict(dr_params or {})
        fs_n = n_features
        dr_n = dr_n_features if dr_n_features is not None else n_features

        if (
            fs_method in CLUSTERING_DIM_REDUCTION_METHODS
            and fs_method != FEATURE_PIPELINE_METHOD_NONE
        ):
            if dr_method in (FEATURE_PIPELINE_METHOD_NONE, '', 'none'):
                dr_method = fs_method
                dr_params = dict(fs_params)
                dr_n = fs_n
                fs_method = FEATURE_PIPELINE_METHOD_NONE
                fs_params = {}
                fs_n = 'max'
            else:
                raise ValueError(
                    f'Cannot use {fs_method!r} as Feature Selection when '
                    f'Dimensionality Reduction is already {dr_method!r}.'
                )

        if dimensionality_reduction_forced_none(fs_method):
            dr_method = FEATURE_PIPELINE_METHOD_NONE
            dr_params = {}
        else:
            dr_method = coerce_dr_for_feature_selection(fs_method, dr_method)

        return fs_method, fs_params, fs_n, dr_method, dr_params, dr_n

    @staticmethod
    def get_pipeline(
        impute_strategy,
        impute_method,
        impute_params,
        scaling_method,
        scaling_params,
        feature_selection,
        fs_params,
        clustering_estimator,
        n_features,
        memory=None,
        dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE,
        dr_params=None,
        dr_n_features=None,
    ):
        impute_params = {
            k: v for k, v in (impute_params or {}).items()
            if k not in ('strategy', 'method')
        }
        (
            fs_method,
            fs_params_resolved,
            fs_n,
            dr_method,
            dr_params_resolved,
            dr_n,
        ) = ClusteringMainPipeline._resolve_fs_dr_steps(
            feature_selection,
            fs_params,
            n_features,
            dimensionality_reduction=dimensionality_reduction,
            dr_params=dr_params,
            dr_n_features=dr_n_features,
        )
        return Pipeline(
            steps=[
                ('imputation_method', clustering_imputation(
                    strategy=impute_strategy, method=impute_method, **impute_params,
                )),
                ('scaling_method', clustering_scaling(method=scaling_method, **(scaling_params or {}))),
                (
                    'feature_selection',
                    clustering_feature_selection(
                        method=fs_method,
                        n_features=fs_n,
                        **(fs_params_resolved or {}),
                    ),
                ),
                (
                    'dimensionality_reduction',
                    clustering_dimensionality_reduction(
                        method=dr_method,
                        n_features=dr_n,
                        **(dr_params_resolved or {}),
                    ),
                ),
                ('clustering_model', clustering_estimator),
            ],
            # Cache fitted impute/scale/FS/DR across model HP trials.
            memory=memory,
        )


def build_clustering_estimator(model_name: str, **kwargs) -> ClusteringEstimator:
    return ClusteringEstimator(model_name=model_name, **kwargs)