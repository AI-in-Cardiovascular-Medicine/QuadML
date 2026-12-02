# -*- coding: utf-8 -*-
"""OPTICS and Spectral fast paths apply the validity filters and the
documented criterion per draw, so an invalid draw never hides valid ones."""
import os
import sys
from unittest import mock

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import search_clustering as sc  # noqa: E402

N = 100
# 60% noise, two clusters: invalid (noise > 50%) even though it has the highest silhouette * (1 - noise).
INVALID = np.r_[np.full(60, -1), np.zeros(20), np.ones(20)].astype(int)
VALID = np.r_[np.full(10, -1), np.zeros(45), np.ones(45)].astype(int)
ONE_CLUSTER = np.zeros(N, dtype=int)


class _Pipe:
    def __getitem__(self, _slice):
        return self

    def fit_transform(self, X):
        return np.asarray(X, dtype=float)


def _fake_fit(pipeline, params, X, model_name):
    return ('fitted', params, {'n_clusters': 2})


def test_optics_picks_valid_draw_over_invalid_winner():
    draws = [{'clustering_model__xi': 0.01}, {'clustering_model__xi': 0.2}]
    labels = {0.01: INVALID, 0.2: VALID}
    with mock.patch.object(sc, 'build_optics_graph', return_value=object()), \
            mock.patch.object(sc, 'ParameterSampler', return_value=draws), \
            mock.patch.object(sc, 'optics_labels_from_graph', side_effect=lambda g, xi, min_cluster_size: labels[xi]), \
            mock.patch.object(sc, 'disco_score', return_value=0.3), \
            mock.patch.object(sc, '_fit_clustering_candidate', side_effect=_fake_fit):
        result = sc._best_optics_for_point(
            _Pipe(), {}, {'clustering_model__xi': [0.01, 0.2]}, 2, np.zeros((N, 2)), 'OPTICS', 0,
        )
    assert result[1]['clustering_model__xi'] == 0.2


def test_optics_none_when_no_draw_valid():
    with mock.patch.object(sc, 'build_optics_graph', return_value=object()), \
            mock.patch.object(sc, 'ParameterSampler', return_value=[{'clustering_model__xi': 0.01}]), \
            mock.patch.object(sc, 'optics_labels_from_graph', return_value=INVALID), \
            mock.patch.object(sc, '_fit_clustering_candidate', side_effect=_fake_fit):
        assert sc._best_optics_for_point(
            _Pipe(), {}, {'clustering_model__xi': [0.01]}, 1, np.zeros((N, 2)), 'OPTICS', 0,
        ) is None


def test_optics_ranks_valid_draws_by_disco():
    draws = [{'clustering_model__xi': 0.1}, {'clustering_model__xi': 0.2}]
    disco = iter([0.2, 0.6])
    with mock.patch.object(sc, 'build_optics_graph', return_value=object()), \
            mock.patch.object(sc, 'ParameterSampler', return_value=draws), \
            mock.patch.object(sc, 'optics_labels_from_graph', return_value=VALID), \
            mock.patch.object(sc, 'disco_score', side_effect=lambda X, labels: next(disco)), \
            mock.patch.object(sc, '_fit_clustering_candidate', side_effect=_fake_fit):
        result = sc._best_optics_for_point(
            _Pipe(), {}, {'clustering_model__xi': [0.1, 0.2]}, 2, np.zeros((N, 2)), 'OPTICS', 0,
        )
    assert result[1]['clustering_model__xi'] == 0.2


def test_optics_prefers_draw_within_noise_limit_over_higher_disco():
    draws = [{'clustering_model__xi': 0.1}, {'clustering_model__xi': 0.2}]
    noise = {0.1: 0.4, 0.2: 0.1}
    disco = {0.1: 0.6, 0.2: -0.1}
    with mock.patch.object(sc, 'build_optics_graph', return_value=object()), \
            mock.patch.object(sc, 'ParameterSampler', return_value=draws), \
            mock.patch.object(sc, 'optics_labels_from_graph', side_effect=lambda g, xi, min_cluster_size: xi), \
            mock.patch.object(sc, 'cluster_size_summary', side_effect=lambda xi: {
                'n_clusters': 2, 'min_cluster_size': 5, 'noise_fraction': noise[xi]}), \
            mock.patch.object(sc, 'disco_score', side_effect=lambda X, xi: disco[xi]), \
            mock.patch.object(sc, '_fit_clustering_candidate', side_effect=_fake_fit):
        result = sc._best_optics_for_point(
            _Pipe(), {}, {'clustering_model__xi': [0.1, 0.2]}, 2, np.zeros((N, 2)), 'OPTICS', 0,
        )
    assert result[1]['clustering_model__xi'] == 0.2


def test_spectral_keeps_k_when_a_valid_draw_exists():
    draws = [{'clustering_model__gamma': 0.1}, {'clustering_model__gamma': 1.0}]
    # gamma 0.1 gives a single cluster (invalid)
    labels = {0.1: ONE_CLUSTER, 1.0: VALID.clip(min=0)}
    points = [{'clustering_model__affinity': 'rbf', 'clustering_model__n_clusters': 2}]
    with mock.patch.object(sc, 'ParameterSampler', return_value=draws), \
            mock.patch.object(sc, 'spectral_affinity_matrix', side_effect=lambda X, affinity, gamma, n_neighbors: gamma), \
            mock.patch.object(sc, 'spectral_embedding_matrix', side_effect=lambda mat, k, random_state: mat), \
            mock.patch.object(sc, 'spectral_labels_from_embedding', side_effect=lambda maps, k, random_state: labels[maps]), \
            mock.patch.object(sc, '_fit_clustering_candidate', side_effect=_fake_fit):
        results = sc._run_spectral_search(
            _Pipe(), points, {'clustering_model__gamma': [0.1, 1.0]}, 2,
            np.random.RandomState(0).randn(N, 2), 'Spectral Clustering', 0, 1,
        )
    assert len(results) == 1
    assert results[0][1]['clustering_model__gamma'] == 1.0


def test_spectral_drops_k_with_no_valid_draw():
    points = [{'clustering_model__affinity': 'rbf', 'clustering_model__n_clusters': 2}]
    with mock.patch.object(sc, 'ParameterSampler', return_value=[{'clustering_model__gamma': 0.1}]), \
            mock.patch.object(sc, 'spectral_affinity_matrix', return_value=0.1), \
            mock.patch.object(sc, 'spectral_embedding_matrix', return_value=0.1), \
            mock.patch.object(sc, 'spectral_labels_from_embedding', return_value=ONE_CLUSTER), \
            mock.patch.object(sc, '_fit_clustering_candidate', side_effect=_fake_fit):
        results = sc._run_spectral_search(
            _Pipe(), points, {'clustering_model__gamma': [0.1]}, 1,
            np.zeros((N, 2)), 'Spectral Clustering', 0, 1,
        )
    assert results == []
