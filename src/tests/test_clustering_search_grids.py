# -*- coding: utf-8 -*-
"""Clustering search grids are curated around library defaults."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CLUST_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUST_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_models import ClusteringModels, count_param_grid_combinations  # noqa: E402
from clustering_config import (  # noqa: E402
    CLUSTERING_RANDOM_SEARCH_N_ITER,
    CLUSTER_COUNT_MODE_FIXED,
    apply_fixed_cluster_count_to_grid,
    cluster_count_spin_bounds,
    clustering_random_search_n_iter,
    format_cluster_count_search_summary,
    get_fixed_cluster_count,
    supports_fixed_cluster_count,
)


_MAX_COMBOS = {
    'K-Means': 18,
    'Agglomerative Clustering': 36,  # 9 k x 4 linkages (incl. single)
    'Genie': 36,
    'DBSCAN': 8,
    'OPTICS': 40,  # 5 min_cluster_size (0.01-0.2) x 4 xi (0.01-0.1) x 2 min_samples
    'HDBSCAN': 16,
    'Gaussian Mixture Model': 36,
    'Spectral Clustering': 72,  # + gamma (placeholder value) and n_neighbors
    'Birch': 16,
}


def test_clustering_grids_include_library_defaults():
    grids = ClusteringModels().param_grids
    assert 8 in grids['K-Means']['clustering_model__n_clusters']
    assert 'k-means++' in grids['K-Means']['clustering_model__init']
    assert grids['K-Means']['clustering_model__n_init'] == [10]
    assert grids['K-Means']['clustering_model__max_iter'] == [300]
    assert 2 in grids['Agglomerative Clustering']['clustering_model__n_clusters']
    assert 'ward' in grids['Agglomerative Clustering']['clustering_model__linkage']
    assert 2 in grids['Genie']['clustering_model__n_clusters']
    assert 0.3 in grids['Genie']['clustering_model__gini_threshold']
    assert 0.5 in grids['DBSCAN']['clustering_model__eps']
    assert 5 in grids['DBSCAN']['clustering_model__min_samples']
    assert 0.05 in grids['OPTICS']['clustering_model__xi']
    assert 'full' in grids['Gaussian Mixture Model']['clustering_model__covariance_type']
    assert 8 in grids['Spectral Clustering']['clustering_model__n_clusters']
    assert 'rbf' in grids['Spectral Clustering']['clustering_model__affinity']
    assert 0.5 in grids['Birch']['clustering_model__threshold']
    assert 3 in grids['Birch']['clustering_model__n_clusters']


def test_clustering_grid_combo_counts_are_practical():
    grids = ClusteringModels().param_grids
    for name, expected_max in _MAX_COMBOS.items():
        n = count_param_grid_combinations(grids[name])
        assert n <= expected_max, f'{name}: {n} > {expected_max}'
        assert n >= 1


def test_clustering_random_n_iter_matches_sklearn_default_cap():
    """Legacy discrete-grid helper still caps at min(grid, 10)."""
    assert CLUSTERING_RANDOM_SEARCH_N_ITER == 10
    grids = ClusteringModels().param_grids
    for name, grid in grids.items():
        n = count_param_grid_combinations(grid)
        ni = clustering_random_search_n_iter(grid)
        assert ni == min(n, 10), f'{name}: n_iter={ni}, grid={n}'


def test_clustering_param_distributions_exist_alongside_grids():
    models = ClusteringModels()
    assert set(models.param_distributions) == set(models.param_grids)


def test_genie_is_registered_in_catalog_and_display_order():
    models = ClusteringModels()
    assert 'Genie' in models.list_model_names()
    assert 'Genie' in models.param_grids
    meta = models.get_model_metadata('Genie')
    assert meta.get('model_type') == 'Hierarchical'
    assert 'genieclust' in meta.get('libraries', ())
    ok, hint = models.is_available('Genie')
    assert isinstance(ok, bool)
    assert isinstance(hint, str)


def test_fixed_cluster_count_models_and_grid_override():
    assert supports_fixed_cluster_count('K-Means')
    assert supports_fixed_cluster_count('Gaussian Mixture Model')
    assert not supports_fixed_cluster_count('DBSCAN')
    assert not supports_fixed_cluster_count('OPTICS')

    grid = ClusteringModels().param_grids['K-Means'].copy()
    pinned = apply_fixed_cluster_count_to_grid(
        grid,
        'K-Means',
        {'cluster_count_mode': CLUSTER_COUNT_MODE_FIXED, 'cluster_count': 5},
    )
    assert pinned['clustering_model__n_clusters'] == [5]
    assert len(pinned['clustering_model__init']) > 1

    auto = apply_fixed_cluster_count_to_grid(
        grid,
        'K-Means',
        {'cluster_count_mode': 'auto', 'cluster_count': 5},
    )
    assert auto['clustering_model__n_clusters'] == list(grid['clustering_model__n_clusters'])

    gmm_grid = ClusteringModels().param_grids['Gaussian Mixture Model'].copy()
    gmm_pinned = apply_fixed_cluster_count_to_grid(
        gmm_grid,
        'Gaussian Mixture Model',
        {'cluster_count_mode': CLUSTER_COUNT_MODE_FIXED, 'cluster_count': 4},
    )
    assert gmm_pinned['clustering_model__n_components'] == [4]


def test_cluster_count_spin_bounds_match_search_grids():
    models = ClusteringModels()
    for name in ('K-Means', 'Birch', 'Gaussian Mixture Model'):
        lo, hi = cluster_count_spin_bounds(name)
        values = models.param_grids[name][
            'clustering_model__n_clusters'
            if name != 'Gaussian Mixture Model'
            else 'clustering_model__n_components'
        ]
        assert lo == min(values)
        assert hi == max(values)


def test_validate_fixed_cluster_count_against_sample_size():
    from clustering_config import validate_fixed_cluster_count

    ok, _ = validate_fixed_cluster_count(
        'K-Means',
        {'cluster_count_mode': CLUSTER_COUNT_MODE_FIXED, 'cluster_count': 5},
        n_samples=100,
    )
    assert ok
    bad, msg = validate_fixed_cluster_count(
        'K-Means',
        {'cluster_count_mode': CLUSTER_COUNT_MODE_FIXED, 'cluster_count': 9},
        n_samples=8,
    )
    assert not bad
    assert 'less than' in msg.lower()


def test_format_cluster_count_search_summary():
    auto = format_cluster_count_search_summary('K-Means', {'cluster_count_mode': 'auto'})
    assert 'Auto' in auto
    fixed = format_cluster_count_search_summary(
        'K-Means',
        {'cluster_count_mode': CLUSTER_COUNT_MODE_FIXED, 'cluster_count': 6},
    )
    assert '6 (fixed)' in fixed
    assert format_cluster_count_search_summary('DBSCAN') == ''


def test_fixed_dbscan_density_grid_override():
    from clustering_config import (
        CLUSTER_COUNT_MODE_FIXED,
        apply_fixed_dbscan_params_to_grid,
        format_dbscan_density_search_summary,
        strip_clustering_model_ui_keys,
        supports_dbscan_density_controls,
        validate_fixed_dbscan_params,
        get_fixed_dbscan_eps,
        get_fixed_dbscan_min_samples,
    )

    assert supports_dbscan_density_controls('DBSCAN')
    assert not supports_dbscan_density_controls('OPTICS')

    grid = ClusteringModels().param_grids['DBSCAN'].copy()
    pinned_eps = apply_fixed_dbscan_params_to_grid(
        grid,
        'DBSCAN',
        {'dbscan_eps_mode': CLUSTER_COUNT_MODE_FIXED, 'dbscan_eps': 0.7},
    )
    assert pinned_eps['clustering_model__eps'] == [0.7]
    assert len(pinned_eps['clustering_model__min_samples']) > 1

    pinned_ms = apply_fixed_dbscan_params_to_grid(
        grid,
        'DBSCAN',
        {'dbscan_min_samples_mode': CLUSTER_COUNT_MODE_FIXED, 'dbscan_min_samples': 10},
    )
    assert pinned_ms['clustering_model__min_samples'] == [10]
    assert len(pinned_ms['clustering_model__eps']) > 1

    both = apply_fixed_dbscan_params_to_grid(
        grid,
        'DBSCAN',
        {
            'dbscan_eps_mode': CLUSTER_COUNT_MODE_FIXED,
            'dbscan_eps': 0.5,
            'dbscan_min_samples_mode': CLUSTER_COUNT_MODE_FIXED,
            'dbscan_min_samples': 5,
        },
    )
    assert both['clustering_model__eps'] == [0.5]
    assert both['clustering_model__min_samples'] == [5]

    auto = apply_fixed_dbscan_params_to_grid(
        grid,
        'DBSCAN',
        {'dbscan_eps_mode': 'auto', 'dbscan_eps': 0.5},
    )
    assert auto['clustering_model__eps'] == list(grid['clustering_model__eps'])

    ok, _ = validate_fixed_dbscan_params(
        'DBSCAN',
        {'dbscan_min_samples_mode': CLUSTER_COUNT_MODE_FIXED, 'dbscan_min_samples': 5},
        n_samples=100,
    )
    assert ok
    bad, msg = validate_fixed_dbscan_params(
        'DBSCAN',
        {'dbscan_min_samples_mode': CLUSTER_COUNT_MODE_FIXED, 'dbscan_min_samples': 10},
        n_samples=8,
    )
    assert not bad
    assert 'less than' in msg.lower()

    stripped = strip_clustering_model_ui_keys({
        'dbscan_eps_mode': CLUSTER_COUNT_MODE_FIXED,
        'dbscan_eps': 0.5,
        'dbscan_min_samples_mode': 'auto',
        'dbscan_min_samples': 5,
        'cluster_count_mode': 'auto',
    })
    assert 'dbscan_eps_mode' not in stripped
    assert 'cluster_count_mode' not in stripped

    fixed_summary = format_dbscan_density_search_summary({
        'dbscan_eps_mode': CLUSTER_COUNT_MODE_FIXED,
        'dbscan_eps': 0.5,
        'dbscan_min_samples_mode': CLUSTER_COUNT_MODE_FIXED,
        'dbscan_min_samples': 10,
    })
    assert '0.5 (fixed)' in fixed_summary
    assert '10 (fixed)' in fixed_summary
    auto_summary = format_dbscan_density_search_summary({'dbscan_eps_mode': 'auto'})
    assert 'Auto' in auto_summary
    assert get_fixed_dbscan_eps({'dbscan_eps_mode': 'auto', 'dbscan_eps': 0.5}) is None
    assert get_fixed_dbscan_eps({
        'dbscan_eps_mode': CLUSTER_COUNT_MODE_FIXED,
        'dbscan_eps': 0.5,
    }) == 0.5
    assert get_fixed_dbscan_min_samples({
        'dbscan_min_samples_mode': CLUSTER_COUNT_MODE_FIXED,
        'dbscan_min_samples': 10,
    }) == 10
