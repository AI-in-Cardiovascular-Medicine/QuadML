# -*- coding: utf-8 -*-
"""Pipeline Memory caching for clustering search (impute/scale/FS reuse)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.model_selection import GridSearchCV

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _p in (_CODE_DIR, _CLUSTERING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_clustering_pipeline_get_pipeline_accepts_memory():
    from clustering_estimator import ClusteringEstimator, ClusteringMainPipeline
    from shared.pipeline.pipeline_cache import make_pipeline_memory

    with tempfile.TemporaryDirectory() as tmp:
        mem = make_pipeline_memory(os.path.join(tmp, 'cache'))
        est = ClusteringEstimator(model_name='K-Means')
        pipe = ClusteringMainPipeline.get_pipeline(
            'mean', 'Simple Imputation', {},
            'Standard Scaler', {},
            'Variance Threshold', {},
            est, n_features=2,
            memory=mem,
        )
        assert pipe.memory is mem


def test_pipeline_memory_reduces_fs_fits_across_model_hps():
    """With memory, FS should not re-fit for every clustering model HP trial."""
    from clustering_estimator import ClusteringEstimator, ClusteringMainPipeline
    from clustering_pipeline_transforms import ClusteringFeatureSelectionStep
    from search_clustering import _FullDataSplit, silhouette_pipeline_scorer
    from shared.pipeline.pipeline_cache import make_pipeline_memory

    rng = np.random.RandomState(0)
    n, p = 60, 8
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])

    fit_counts = {'n': 0}
    _orig_fit = ClusteringFeatureSelectionStep.fit

    def _counting_fit(self, X, y=None):
        fit_counts['n'] += 1
        return _orig_fit(self, X, y)

    ClusteringFeatureSelectionStep.fit = _counting_fit
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mem = make_pipeline_memory(os.path.join(tmp, 'cache'))
            est = ClusteringEstimator(model_name='K-Means')
            pipe = ClusteringMainPipeline.get_pipeline(
                'mean', 'Simple Imputation', {},
                'Standard Scaler', {},
                'Variance Threshold', {},
                est, n_features=3,
                memory=mem,
            )
            search = GridSearchCV(
                pipe,
                param_grid={'clustering_model__n_clusters': [2, 3, 4]},
                cv=_FullDataSplit(),
                n_jobs=1,
                scoring=silhouette_pipeline_scorer,
                refit=True,
                error_score=-1.0,
            )
            search.fit(X)
            cached_fits = fit_counts['n']

            fit_counts['n'] = 0
            pipe_nocache = ClusteringMainPipeline.get_pipeline(
                'mean', 'Simple Imputation', {},
                'Standard Scaler', {},
                'Variance Threshold', {},
                ClusteringEstimator(model_name='K-Means'),
                n_features=3,
                memory=None,
            )
            search_nocache = GridSearchCV(
                pipe_nocache,
                param_grid={'clustering_model__n_clusters': [2, 3, 4]},
                cv=_FullDataSplit(),
                n_jobs=1,
                scoring=silhouette_pipeline_scorer,
                refit=True,
                error_score=-1.0,
            )
            search_nocache.fit(X)
            uncached_fits = fit_counts['n']

        assert cached_fits < uncached_fits
    finally:
        ClusteringFeatureSelectionStep.fit = _orig_fit


def test_clustering_clamp_uses_cpu_budget_for_inner_boost():
    from shared.search.parallel_config import clamp_parallel_jobs_to_combinations

    balanced = clamp_parallel_jobs_to_combinations(
        4, 2, 1, cpu_budget=8, cv_splits=2,
    )
    assert balanced['n_jobs_outer'] == 1
    assert balanced['n_jobs_inner'] == 8
