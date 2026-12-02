# -*- coding: utf-8 -*-
"""Clustering Random Search uses scipy distributions (not discrete lists)."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLUST_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUST_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from sklearn.model_selection import ParameterSampler

from clustering_models import (  # noqa: E402
    ClusteringModels,
    apply_search_budget_to_param_distributions,
    is_distributional_search_space,
    summarize_param_distributions,
)
from clustering_config import (  # noqa: E402
    CLUSTER_COUNT_MODE_FIXED,
    apply_fixed_cluster_count_to_grid,
    apply_fixed_dbscan_params_to_grid,
)
from shared.gui.hyperparameter_tuning_gui import coerce_random_search_n_iter  # noqa: E402


def test_param_distributions_keys_match_grids():
    models = ClusteringModels()
    assert set(models.param_grids) == set(models.param_distributions)


def test_param_distributions_are_distributional():
    models = ClusteringModels()
    for name, space in models.param_distributions.items():
        assert is_distributional_search_space(space), name


def test_param_grids_remain_discrete_lists_only():
    models = ClusteringModels()
    for name, grid in models.param_grids.items():
        assert isinstance(grid, dict), name
        assert not is_distributional_search_space(grid), name
        for key, values in grid.items():
            assert isinstance(values, (list, tuple)), f'{name}.{key}'


def test_birch_n_clusters_distribution_starts_at_three():
    space = ClusteringModels().param_distributions['Birch']
    n_clusters = space['clustering_model__n_clusters']
    assert int(n_clusters.args[0]) == 3
    assert int(n_clusters.args[1]) == 11  # exclusive high, so inclusive 3..10


def test_parameter_sampler_reproducible_with_seed():
    space = ClusteringModels().param_distributions['K-Means']
    a = list(ParameterSampler(space, n_iter=8, random_state=42))
    b = list(ParameterSampler(space, n_iter=8, random_state=42))
    c = list(ParameterSampler(space, n_iter=8, random_state=0))
    assert a == b
    assert a != c


def test_dbscan_and_optics_sampler_draw_within_balanced_bounds():
    models = ClusteringModels()
    dbscan = list(
        ParameterSampler(
            models.param_distributions['DBSCAN'], n_iter=20, random_state=7,
        )
    )
    for sample in dbscan:
        assert 0.3 <= float(sample['clustering_model__eps']) <= 1.0
        assert 5 <= int(sample['clustering_model__min_samples']) <= 10

    optics = list(
        ParameterSampler(
            models.param_distributions['OPTICS'], n_iter=20, random_state=7,
        )
    )
    for sample in optics:
        assert 10 <= int(sample['clustering_model__min_samples']) <= 20
        assert 0.01 <= float(sample['clustering_model__xi']) <= 0.1
        assert 0.01 <= float(sample['clustering_model__min_cluster_size']) <= 0.2
        assert sample['clustering_model__metric'] == 'euclidean'
        assert sample['clustering_model__cluster_method'] == 'xi'


def test_fixed_cluster_count_collapses_distribution_dim():
    space = ClusteringModels().get_param_distributions('K-Means')
    assert is_distributional_search_space(space)
    pinned = apply_fixed_cluster_count_to_grid(
        space,
        'K-Means',
        {'cluster_count_mode': CLUSTER_COUNT_MODE_FIXED, 'cluster_count': 5},
    )
    assert pinned['clustering_model__n_clusters'] == [5]
    # Remaining dims can still make the space distributional (or not); k is fixed.
    assert isinstance(pinned['clustering_model__init'], list)


def test_fixed_dbscan_params_collapse_distribution_dims():
    space = ClusteringModels().get_param_distributions('DBSCAN')
    pinned = apply_fixed_dbscan_params_to_grid(
        space,
        'DBSCAN',
        {
            'dbscan_eps_mode': CLUSTER_COUNT_MODE_FIXED,
            'dbscan_eps': 0.5,
            'dbscan_min_samples_mode': CLUSTER_COUNT_MODE_FIXED,
            'dbscan_min_samples': 5,
        },
    )
    assert pinned['clustering_model__eps'] == [0.5]
    assert pinned['clustering_model__min_samples'] == [5]
    assert not is_distributional_search_space(pinned)


def test_search_budget_does_not_widen_distributions():
    models = ClusteringModels()
    raw = models.param_distributions['DBSCAN']
    fast = apply_search_budget_to_param_distributions(raw, 'Fast')
    thorough = apply_search_budget_to_param_distributions(raw, 'Thorough')
    assert summarize_param_distributions(fast) == summarize_param_distributions(thorough)


def test_distributional_n_iter_is_not_cartesian_capped():
    # Live Random Search uses coerce when the space is distributional.
    assert coerce_random_search_n_iter(100) == 100
    assert coerce_random_search_n_iter(1000) == 1000


def test_summarize_param_distributions_is_json_friendly():
    summary = summarize_param_distributions(
        ClusteringModels().param_distributions['Birch'],
    )
    assert 'clustering_model__threshold' in summary
    assert 'clustering_model__n_clusters' in summary
    assert all(isinstance(v, str) for v in summary.values())

