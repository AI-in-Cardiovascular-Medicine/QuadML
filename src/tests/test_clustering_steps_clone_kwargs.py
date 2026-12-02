# -*- coding: utf-8 -*-
"""Clustering FS / DR steps keep their extra settings through sklearn clone."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'clustering', _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sklearn.base import clone  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from clustering.clustering_pipeline_transforms import (  # noqa: E402
    ClusteringDimensionalityReductionStep,
    ClusteringFeatureSelectionStep,
)


def test_clone_keeps_feature_selection_kwargs():
    step = ClusteringFeatureSelectionStep('Variance Threshold', 5, threshold=0.5)
    cloned = clone(step)
    assert cloned.kwargs == {'threshold': 0.5}
    assert cloned.get_params()['threshold'] == 0.5


def test_clone_keeps_dimensionality_reduction_kwargs():
    step = ClusteringDimensionalityReductionStep('Kernel Principal Component Analysis', 2, kernel='rbf', gamma=0.3)
    cloned = clone(step)
    assert cloned.kwargs == {'kernel': 'rbf', 'gamma': 0.3}


def test_pipeline_clone_and_set_params_route_kwargs():
    pipe = Pipeline([
        ('feature_selection', ClusteringFeatureSelectionStep('Variance Threshold', 5, threshold=0.5)),
        ('dimensionality_reduction', ClusteringDimensionalityReductionStep('Principal Component Analysis', 2)),
    ])
    cand = clone(pipe).set_params(feature_selection__threshold=0.9, dimensionality_reduction__n_features=3)
    assert cand.named_steps['feature_selection'].kwargs == {'threshold': 0.9}
    assert cand.named_steps['dimensionality_reduction'].n_features == 3
    assert pipe.named_steps['feature_selection'].kwargs == {'threshold': 0.5}


def test_cloned_threshold_is_applied_when_fitting():
    rng = np.random.RandomState(0)
    a = rng.normal(size=300)
    X = pd.DataFrame({
        'a': a,
        'a_noisy': a + 0.25 * rng.normal(size=300),  # |r| is about 0.97
        'c': rng.normal(size=300),
    })
    default = clone(ClusteringFeatureSelectionStep('Correlation Thresholding', 3))
    strict = clone(ClusteringFeatureSelectionStep('Correlation Thresholding', 3, threshold=0.99))
    assert len(default.fit(X).transform(X).columns) == 2
    assert len(strict.fit(X).transform(X).columns) == 3
