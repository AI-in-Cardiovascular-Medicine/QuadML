# -*- coding: utf-8 -*-
"""Mutual Information selection and PCA are seeded, so identical fits
select identical features / components."""
import numpy as np
import pytest

from shared.pipeline.feature_selector import FeatureSelector


def _support(fs):
    sel = fs.selector if hasattr(fs, 'selector') else fs
    return tuple(np.flatnonzero(sel.get_support())) if hasattr(sel, 'get_support') else None


def _noise(task, seed=0):
    # Tied integer-valued noise features: MI's tie-breaking jitter decides the ranking.
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 4, size=(150, 30)).astype(float)
    y = rng.randint(0, 2, 150) if task == 'classification' else rng.randn(150)
    return X, y


@pytest.mark.parametrize('task', ['classification', 'regression'])
def test_mutual_information_selection_repeatable(task):
    X, y = _noise(task)
    outputs = set()
    for _ in range(6):
        fs = FeatureSelector(method='Mutual Information', n_features=5, task_type=task)
        Xt = fs.fit(X, y).transform(X)
        outputs.add(np.asarray(Xt).tobytes())
    assert len(outputs) == 1


def test_select_k_best_with_mi_score_func_repeatable():
    X, y = _noise('classification', seed=1)
    outputs = {
        np.asarray(FeatureSelector(
            method='Select K Best', n_features=5, task_type='classification',
            score_func='mutual_info_classif',
        ).fit(X, y).transform(X)).tobytes()
        for _ in range(6)
    }
    assert len(outputs) == 1


def test_pca_randomized_solver_repeatable():
    X = np.random.RandomState(0).randn(1200, 600)
    outputs = {
        np.round(np.asarray(FeatureSelector(
            method='Principal Component Analysis', n_features=5, task_type='classification',
        ).fit(X, None).transform(X)), 10).tobytes()
        for _ in range(3)
    }
    assert len(outputs) == 1
