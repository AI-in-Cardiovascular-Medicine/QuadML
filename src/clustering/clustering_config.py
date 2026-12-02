# -*- coding: utf-8 -*-
"""
Single source of truth for Clustering-mode constants (GUI, search, reports).

Holds the model catalog (family, library, outputs, validation metrics,
interpretability notes), GUI display order and per-model hyperparameter grids,
so search and UI stay aligned. Grids include library defaults and keep k >= 2
so internal metrics stay defined.

Feature selection then dimensionality reduction run in sequence, not as
alternatives. Cleaning, scaling and feature lists are unsupervised-only:
target-based methods (RFE, LDA, Boruta, ...) are excluded, and
clustering-specific FS (Laplacian Score, Feature Agglomeration) is hidden in
supervised modes. Default search is Random Search; ``n_iter`` comes from Search
Budget / Iterations, with scipy distributions aligned to Balanced grid endpoints.
"""
from __future__ import annotations

import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union

from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_BUDGET_BALANCED,
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_THOROUGH,
    SEARCH_METHOD_RANDOM,
    normalize_search_budget_profile,
)

DEFAULT_RANDOM_STATE = 42

CLUSTERING_GUI_SECTION_ORDER: Tuple[str, ...] = (
    'Partitioning',
    'Hierarchical',
    'Density-Based',
    'Probabilistic',
    'Other',
)

CLUSTERING_MODEL_DISPLAY_ORDER: Tuple[str, ...] = (
    'K-Means',
    'Agglomerative Clustering',
    'Genie',
    'HDBSCAN',
    'DBSCAN',
    'OPTICS',
    'Gaussian Mixture Model',
    'Spectral Clustering',
    'Birch',
)

CLUSTERING_MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    'K-Means': {
        'model_type': 'Partitioning',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels', 'Cluster centroids'),
        'measurable_metrics': (
            'Silhouette Score',
            'Calinski-Harabasz Index',
            'Davies-Bouldin Index',
            'Dunn Index',
            'Inertia (WCSS)',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Feature means per cluster'),
        'searchable': True,
    },
    'Agglomerative Clustering': {
        'model_type': 'Hierarchical',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels', 'Optional dendrogram'),
        'measurable_metrics': (
            'Silhouette Score',
            'Calinski-Harabasz Index',
            'Davies-Bouldin Index',
            'Dunn Index',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Dendrogram (hierarchical)'),
        'searchable': True,
    },
    'Genie': {
        'model_type': 'Hierarchical',
        'libraries': ('genieclust',),
        'core_outputs': ('Cluster labels', 'MST-based hierarchy'),
        'measurable_metrics': (
            'Silhouette Score',
            'Calinski-Harabasz Index',
            'Davies-Bouldin Index',
            'Dunn Index',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': (
            'Cluster profiles',
            'Size-balanced hierarchical segments',
        ),
        'searchable': True,
    },
    'DBSCAN': {
        'model_type': 'Density-Based',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels', 'Noise points (-1)'),
        'measurable_metrics': (
            'Silhouette Score (non-noise)',
            'Number of clusters',
            'Noise fraction',
            'Core Points',
            'Border Points',
            'Noise Points',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Density-based segments'),
        'searchable': True,
    },
    'OPTICS': {
        'model_type': 'Density-Based',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels', 'Reachability ordering', 'Noise points (-1)'),
        'measurable_metrics': (
            'Silhouette Score (non-noise)',
            'Number of clusters',
            'Noise fraction',
            'Core Points',
            'Border Points',
            'Noise Points',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Variable-density segments'),
        'searchable': True,
    },
    'HDBSCAN': {
        'model_type': 'Density-Based',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels', 'Membership strength', 'Noise points (-1)'),
        'measurable_metrics': (
            'Silhouette Score (non-noise)',
            'Number of clusters',
            'Noise fraction',
            'Noise Points',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Variable-density segments (no eps needed)'),
        'searchable': True,
    },
    'Gaussian Mixture Model': {
        'model_type': 'Probabilistic',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels', 'Soft cluster probabilities'),
        'measurable_metrics': (
            'Silhouette Score',
            'Calinski-Harabasz Index',
            'Davies-Bouldin Index',
            'Dunn Index',
            'BIC',
            'AIC',
            'Log-Likelihood',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Probabilistic assignment'),
        'searchable': True,
    },
    'Spectral Clustering': {
        'model_type': 'Other',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels',),
        'measurable_metrics': (
            'Silhouette Score',
            'Calinski-Harabasz Index',
            'Davies-Bouldin Index',
            'Dunn Index',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Non-convex structure'),
        'searchable': True,
    },
    'Birch': {
        'model_type': 'Other',
        'libraries': ('scikit-learn',),
        'core_outputs': ('Cluster labels', 'CF tree summary'),
        'measurable_metrics': (
            'Silhouette Score',
            'Calinski-Harabasz Index',
            'Davies-Bouldin Index',
            'Dunn Index',
            'Cluster Size Balance',
            'Cluster Size Imbalance',
        ),
        'interpretability': ('Cluster profiles', 'Efficient large-data clustering'),
        'searchable': True,
    },
}

# sklearn.cluster.KMeans defaults: n_clusters=8, init='k-means++', n_init='auto', max_iter=300.
# Search k=2-10 (metrics need k>=2; default 8 is included).
# n_init: 'auto' resolves to a single restart under k-means++, which is not
# enough restarts to reliably compare different k values against each other
# (a single unlucky/lucky restart can flip which k looks best) -- especially
# once the page-level "Number of clusters" control widens k well past 10.
KMEANS_N_CLUSTERS: Tuple[int, ...] = tuple(range(2, 11))
KMEANS_INIT: Tuple[str, ...] = ('k-means++', 'random')
KMEANS_N_INIT: Tuple[Union[int, str], ...] = (10,)
KMEANS_MAX_ITER: Tuple[int, ...] = (300,)

# sklearn.cluster.AgglomerativeClustering defaults: n_clusters=2, linkage='ward'.
AGGLOMERATIVE_N_CLUSTERS: Tuple[int, ...] = tuple(range(2, 11))
AGGLOMERATIVE_LINKAGE: Tuple[str, ...] = ('ward', 'complete', 'average', 'single')

# sklearn.cluster.DBSCAN defaults: eps=0.5, min_samples=5 (both included below).
DBSCAN_EPS: Tuple[float, ...] = (0.3, 0.5, 0.7, 1.0)
DBSCAN_MIN_SAMPLES: Tuple[int, ...] = (5, 10)
# Searched eps = scale x the k-distance knee of each candidate's own data. The
# knee is the upper limit (Ester et al. 1996; Schubert et al. 2017: eps as small
# as possible): larger eps merged touching clusters into one giant cluster, which
# DISCO rates well. Smaller scales cover data where the knee already merges.
DBSCAN_EPS_KNEE_SCALES: Tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Recommended production-safe OPTICS grid:
# larger min_cluster_size / min_samples reduce micro-cluster fragmentation.
OPTICS_MIN_SAMPLES: Tuple[int, ...] = (10, 20)
# Small xi also finds the shallow reachability valleys of touching clusters.
OPTICS_XI: Tuple[float, ...] = (0.01, 0.02, 0.05, 0.1)
OPTICS_MIN_CLUSTER_SIZE: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.15, 0.2)
OPTICS_METRIC: Tuple[str, ...] = ('euclidean',)
OPTICS_CLUSTER_METHOD: Tuple[str, ...] = ('xi',)

# sklearn.cluster.HDBSCAN: no eps to tune (mutual-reachability hierarchy +
# stability-based extraction handles that internally).
HDBSCAN_MIN_CLUSTER_SIZE: Tuple[int, ...] = (5, 10, 15, 25)
HDBSCAN_CLUSTER_SELECTION_METHOD: Tuple[str, ...] = ('eom', 'leaf')

# sklearn.mixture.GaussianMixture defaults: n_components=1, covariance_type='full'.
# Clustering search starts at 2 components (k=1 is not useful for segmentation).
GMM_N_COMPONENTS: Tuple[int, ...] = tuple(range(2, 11))
GMM_COVARIANCE_TYPE: Tuple[str, ...] = ('full', 'tied', 'diag', 'spherical')

# sklearn.cluster.SpectralClustering defaults: n_clusters=8, affinity='rbf', assign_labels='kmeans'.
SPECTRAL_N_CLUSTERS: Tuple[int, ...] = tuple(range(2, 11))
SPECTRAL_AFFINITY: Tuple[str, ...] = ('rbf', 'nearest_neighbors')
# gamma only affects affinity='rbf'; n_neighbors only affects
# affinity='nearest_neighbors'; sklearn ignores whichever doesn't apply.
# gamma is relative: the RBF kernel uses gamma / (n_features * X.var())
# (spectral_scaled_gamma.py), so the range holds for raw and scaled data.
SPECTRAL_GAMMA: Tuple[float, ...] = (0.01, 100.0)
SPECTRAL_N_NEIGHBORS: Tuple[int, ...] = (5, 10, 20, 30)

# sklearn.cluster.Birch defaults: threshold=0.5, n_clusters=3, branching_factor=50.
BIRCH_THRESHOLD: Tuple[float, ...] = (0.5, 1.0)
# Searched threshold = scale x the median 5th-nearest-neighbor distance: at 1x, high
# dimensional data can collapse into a single subcluster.
BIRCH_THRESHOLD_NN_SCALES: Tuple[float, ...] = (0.25, 0.5, 1.0)
# sklearn.cluster.Birch default is n_clusters=3; None skips final clustering and
# returns raw CF subclusters (often thousands). Search 3-10 from sklearn default upward.
BIRCH_N_CLUSTERS: Tuple[int, ...] = tuple(range(3, 11))

# genieclust.Genie defaults: n_clusters=2, gini_threshold=0.3, M=0, metric='l2'.
# Search k=2-10; gini thresholds match common Genie/GIc practice (includes 0.3).
GENIE_N_CLUSTERS: Tuple[int, ...] = tuple(range(2, 11))
GENIE_GINI_THRESHOLD: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)

# Canonical method names used by the rules that force DR to None for Laplacian.
LAPLACIAN_SCORE_METHOD = 'Laplacian Score'
FEATURE_PIPELINE_METHOD_NONE = 'None'

# Step 1, Feature Selection: remove noisy / redundant *original* features.
CLUSTERING_FEATURE_SELECTION_METHODS: Tuple[str, ...] = (
    FEATURE_PIPELINE_METHOD_NONE,
    'Variance Threshold',
    'Correlation Thresholding',
    'Feature Agglomeration',
    LAPLACIAN_SCORE_METHOD,
)

# Step 2, Dimensionality Reduction: compress remaining features for distance-based models.
CLUSTERING_DIM_REDUCTION_METHODS: Tuple[str, ...] = (
    FEATURE_PIPELINE_METHOD_NONE,
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
)

# Clustering-only DR methods (hidden in Classification / Regression / Survival).
CLUSTERING_ONLY_DIM_REDUCTION_METHODS: FrozenSet[str] = frozenset({
    'Kernel Principal Component Analysis',
})

# Union of FS and DR names: main_window's combined fallback allowlist and the
# Results feature filter defaults read it.
CLUSTERING_FEATURE_PIPELINE_METHODS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        (*CLUSTERING_FEATURE_SELECTION_METHODS, *CLUSTERING_DIM_REDUCTION_METHODS)
    )
)

# Feature methods that work without a target column (FS and DR).
CLUSTERING_UNSUPERVISED_FEATURE_METHODS: FrozenSet[str] = frozenset(
    CLUSTERING_FEATURE_PIPELINE_METHODS
)

# Shown under Feature Selection Algorithms, in the General group (Clustering mode).
CLUSTERING_GENERAL_FEATURE_METHODS: Tuple[str, ...] = (
    FEATURE_PIPELINE_METHOD_NONE,
    'Variance Threshold',
    'Correlation Thresholding',
    'Feature Agglomeration',
)

# Shown under Feature Selection Algorithms, in the Specialized group (Clustering mode).
# Title suffix makes model pairing obvious in the checkbox label.
CLUSTERING_SPECIALIZED_FEATURE_METHODS: Tuple[str, ...] = (
    LAPLACIAN_SCORE_METHOD,
)

CLUSTERING_SPECIALIZED_FS_TITLE_SUFFIX: Dict[str, str] = {
    LAPLACIAN_SCORE_METHOD: 'Specific for DBSCAN / OPTICS / Spectral',
}

# Clustering-only FS methods (hidden in Classification / Regression / Survival).
CLUSTERING_ONLY_FEATURE_SELECTION_METHODS: FrozenSet[str] = frozenset({
    'Correlation Thresholding',
    'Feature Agglomeration',
    LAPLACIAN_SCORE_METHOD,
})


def _normalize_pipeline_method_name(method: Any) -> str:
    text = str(method or '').strip()
    if not text or text.lower() in {'none', 'nan', 'null', 'n/a'}:
        return FEATURE_PIPELINE_METHOD_NONE
    return text


def is_laplacian_feature_selection(method: Any) -> bool:
    """True when Feature Selection is Laplacian Score."""
    return _normalize_pipeline_method_name(method) == LAPLACIAN_SCORE_METHOD


def dimensionality_reduction_forced_none(fs_method: Any) -> bool:
    """Laplacian Score preserves neighbourhoods; DR afterward must be None."""
    return is_laplacian_feature_selection(fs_method)


def is_valid_fs_dr_pair(fs_method: Any, dr_method: Any) -> bool:
    """False when Laplacian Score is paired with a non-None DR method."""
    if not dimensionality_reduction_forced_none(fs_method):
        return True
    return _normalize_pipeline_method_name(dr_method) == FEATURE_PIPELINE_METHOD_NONE


def coerce_dr_for_feature_selection(fs_method: Any, dr_method: Any) -> str:
    """Return DR method, forcing None when Laplacian Score is selected."""
    if dimensionality_reduction_forced_none(fs_method):
        return FEATURE_PIPELINE_METHOD_NONE
    return _normalize_pipeline_method_name(dr_method)


def filter_clustering_feature_selection_algorithms(
    algorithms,
) -> List[Tuple[str, Any]]:
    """Keep only Clustering Feature Selection methods (not dimensionality reduction)."""
    allowed = set(CLUSTERING_FEATURE_SELECTION_METHODS)
    return [
        (str(method), dict(params or {}))
        for method, params in (algorithms or [])
        if str(method) in allowed
    ]


def filter_clustering_dim_reduction_algorithms(
    algorithms,
) -> List[Tuple[str, Any]]:
    """Keep only Clustering Dimensionality Reduction methods (includes ``None``)."""
    allowed = set(CLUSTERING_DIM_REDUCTION_METHODS)
    return [
        (str(method), dict(params or {}))
        for method, params in (algorithms or [])
        if str(method) in allowed
    ]


def filter_clustering_fs_dr_pairs(
    feature_selection_algorithms,
    dim_reduction_algorithms,
) -> List[Tuple[Tuple[str, Any], Tuple[str, Any]]]:
    """
    Cartesian FS x DR pairs that obey the rule that Laplacian forces DR=None.

    Each element is ``((fs_method, fs_params), (dr_method, dr_params))``.
    """
    fs_list = filter_clustering_feature_selection_algorithms(feature_selection_algorithms)
    dr_list = filter_clustering_dim_reduction_algorithms(dim_reduction_algorithms)
    if not fs_list:
        fs_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    if not dr_list:
        dr_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    pairs: List[Tuple[Tuple[str, Any], Tuple[str, Any]]] = []
    for fs_method, fs_params in fs_list:
        for dr_method, dr_params in dr_list:
            if not is_valid_fs_dr_pair(fs_method, dr_method):
                continue
            pairs.append(((fs_method, dict(fs_params or {})), (dr_method, dict(dr_params or {}))))
    return pairs


def format_clustering_method_label(
    method: Any,
    params: Optional[Dict[str, Any]] = None,
) -> str:
    """Human label for one FS/DR step, e.g. ``Correlation Thresholding(0.95)``."""
    name = _normalize_pipeline_method_name(method)
    if name == FEATURE_PIPELINE_METHOD_NONE:
        return FEATURE_PIPELINE_METHOD_NONE
    params = dict(params or {})
    if name == 'Correlation Thresholding':
        raw = params.get('threshold', 0.95)
        try:
            return f'{name}({float(raw):g})'
        except (TypeError, ValueError):
            return f'{name}({raw})'
    if name == 'Principal Component Analysis':
        mode = str(params.get('pca_n_components_mode', '') or '').strip().lower()
        raw = params.get('n_components', params.get('n_features'))
        if raw is None or raw == '':
            return name
        if mode in {'variance', 'explained_variance', 'variance_retained'}:
            try:
                return f'{name}({float(raw):g} var)'
            except (TypeError, ValueError):
                return f'{name}({raw} var)'
        return f'{name}({raw})'
    if name == 'Kernel Principal Component Analysis':
        raw = params.get('n_components', params.get('n_features'))
        kernel = str(params.get('kernel', 'rbf') or 'rbf').strip() or 'rbf'
        if raw is None or raw == '' or str(raw).strip().lower() == 'max':
            return f'{name}({kernel})'
        return f'{name}({raw},{kernel})'
    for key in ('n_components', 'n_clusters', 'k', 'n_features', 'n_features_to_select'):
        if key not in params:
            continue
        raw = params.get(key)
        if raw is None or raw == '' or str(raw).strip().lower() == 'max':
            continue
        return f'{name}({raw})'
    return name


def format_feature_pipeline(
    fs_method: Any,
    fs_params: Optional[Dict[str, Any]] = None,
    dr_method: Any = FEATURE_PIPELINE_METHOD_NONE,
    dr_params: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Pipeline order string for the Clustering UI / results, e.g.
    ``Raw → Correlation Thresholding(0.95) → Principal Component Analysis(5)``.
    """
    fs_label = format_clustering_method_label(fs_method, fs_params)
    forced_dr = coerce_dr_for_feature_selection(fs_method, dr_method)
    dr_label = format_clustering_method_label(
        forced_dr,
        {} if forced_dr == FEATURE_PIPELINE_METHOD_NONE else dr_params,
    )
    return f'Raw → {fs_label} → {dr_label}'


CLUSTERING_EXCLUDED_FEATURE_SELECTION_METHODS: FrozenSet[str] = frozenset({
    'Linear Discriminant Analysis',
    'Select K Best',
    'Recursive Feature Elimination',
    'Select Percentile',
    'Select from Model',
    'Boruta',
    'Mutual Information',
    'Lasso',
    'Sequential Forward Selection',
    'Sequential Backward Selection',
    'Tree Based Feature Selection',
})

CLUSTERING_CLEANING_METHODS: Tuple[str, ...] = (
    'None',
    'Interquartile Range',
    'Z-Score',
    'Modified Z-Score',
)

CLUSTERING_SCALING_METHODS: Tuple[str, ...] = (
    'None',
    'Standard Scaler',
    'Min-Max Scaler',
    'Robust Scaler',
    'Max Absolute Scaler',
    'Power Transformer',
)

# Clustering-only scaling methods (hidden in Classification / Regression / Survival).
CLUSTERING_ONLY_SCALING_METHODS: FrozenSet[str] = frozenset({
    'None',
})

CLUSTERING_EXCLUDED_SCALING_METHODS: FrozenSet[str] = frozenset({
    'Quantile Transformer',
    'Normalizer',
})

DEFAULT_CLUSTERING_CONFIG: Dict[str, Any] = {
    'search_method': SEARCH_METHOD_RANDOM,
    'random_state': DEFAULT_RANDOM_STATE,
    'default_models': ('K-Means', 'Agglomerative Clustering', 'DBSCAN'),
}

CLUSTERING_RANDOM_SEARCH_N_ITER = 10

# User may pin cluster count (or GMM components) on these models only.
# DBSCAN / OPTICS discover cluster count from density parameters.
CLUSTERING_FIXED_CLUSTER_COUNT_MODELS: FrozenSet[str] = frozenset({
    'K-Means',
    'Agglomerative Clustering',
    'Genie',
    'Gaussian Mixture Model',
    'Spectral Clustering',
    'Birch',
})

CLUSTER_COUNT_MODE_AUTO = 'auto'
CLUSTER_COUNT_MODE_FIXED = 'fixed'

CLUSTERING_CLUSTER_COUNT_PARAM: Dict[str, str] = {
    'K-Means': 'clustering_model__n_clusters',
    'Agglomerative Clustering': 'clustering_model__n_clusters',
    'Genie': 'clustering_model__n_clusters',
    'Gaussian Mixture Model': 'clustering_model__n_components',
    'Spectral Clustering': 'clustering_model__n_clusters',
    'Birch': 'clustering_model__n_clusters',
}

CLUSTERING_CLUSTER_COUNT_UI_LABEL: Dict[str, str] = {
    'Gaussian Mixture Model': 'Components',
}

CLUSTER_COUNT_UI_CONFIG_KEYS: FrozenSet[str] = frozenset({
    'cluster_count_mode',
    'cluster_count',
})

DBSCAN_MODEL_NAME = 'DBSCAN'

DBSCAN_UI_CONFIG_KEYS: FrozenSet[str] = frozenset({
    'dbscan_eps_mode',
    'dbscan_eps',
    'dbscan_min_samples_mode',
    'dbscan_min_samples',
})

CLUSTERING_MODEL_UI_CONFIG_KEYS: FrozenSet[str] = (
    CLUSTER_COUNT_UI_CONFIG_KEYS | DBSCAN_UI_CONFIG_KEYS
)


def supports_fixed_cluster_count(model_name: str) -> bool:
    """True when the user may optionally fix k / n_components for this model."""
    return model_name in CLUSTERING_FIXED_CLUSTER_COUNT_MODELS


def cluster_count_grid_param(model_name: str) -> str:
    """Pipeline grid key for cluster count (raises KeyError if unsupported)."""
    return CLUSTERING_CLUSTER_COUNT_PARAM[model_name]


def cluster_count_ui_label(model_name: str) -> str:
    """Short GUI label: 'Clusters' or 'Components' (GMM)."""
    return CLUSTERING_CLUSTER_COUNT_UI_LABEL.get(model_name, 'Clusters')


def cluster_count_search_range(model_name: str) -> Tuple[int, ...]:
    """Allowed integer values used in Auto search grids for this model."""
    _ranges: Dict[str, Tuple[int, ...]] = {
        'K-Means': KMEANS_N_CLUSTERS,
        'Agglomerative Clustering': AGGLOMERATIVE_N_CLUSTERS,
        'Genie': GENIE_N_CLUSTERS,
        'Gaussian Mixture Model': GMM_N_COMPONENTS,
        'Spectral Clustering': SPECTRAL_N_CLUSTERS,
        'Birch': BIRCH_N_CLUSTERS,
    }
    return _ranges.get(model_name, tuple(range(2, 11)))


def cluster_count_spin_bounds(model_name: str) -> Tuple[int, int]:
    """Inclusive (min, max) for the Fixed cluster-count spin box."""
    values = cluster_count_search_range(model_name)
    return int(min(values)), int(max(values))


GLOBAL_CLUSTER_COUNT_MODELS: Tuple[str, ...] = tuple(
    name for name in CLUSTERING_MODEL_DISPLAY_ORDER if name in CLUSTERING_FIXED_CLUSTER_COUNT_MODELS
)


def default_global_cluster_count_range(n_samples: Optional[int]) -> Tuple[int, int]:
    """Uniform Auto default (same formula for every model): 2 - ceil(sqrt(n/2))."""
    try:
        n = int(n_samples)
    except (TypeError, ValueError):
        n = 0
    hi = max(10, math.ceil((n / 2) ** 0.5)) if n > 0 else 10
    return 2, hi


def normalize_global_cluster_count_config(
    global_config: Optional[Dict[str, Any]],
    n_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Fill in defaults for the single page-level cluster-count control."""
    config = dict(global_config or {})
    default_lo, default_hi = default_global_cluster_count_range(n_samples)

    def _int_or(key, default):
        try:
            return int(config[key])
        except (KeyError, TypeError, ValueError):
            return default

    return {
        'mode': normalize_cluster_count_mode(config.get('mode')),
        'auto_min': _int_or('auto_min', default_lo),
        'auto_max': _int_or('auto_max', default_hi),
        'fixed_value': _int_or('fixed_value', default_lo),
    }


def apply_global_cluster_count_to_grid(
    param_grid: Dict[str, Any],
    model_name: str,
    global_config: Optional[Dict[str, Any]],
    *,
    n_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Apply the one page-level "Number of clusters" control to a model's grid."""
    out = dict(param_grid or {})
    if not supports_fixed_cluster_count(model_name):
        return out
    key = cluster_count_grid_param(model_name)
    config = normalize_global_cluster_count_config(global_config, n_samples)
    if config['mode'] == CLUSTER_COUNT_MODE_FIXED:
        out[key] = [config['fixed_value']]
    else:
        lo, hi = sorted((config['auto_min'], config['auto_max']))
        out[key] = list(range(lo, hi + 1))
    return out


def validate_global_cluster_count(
    global_config: Optional[Dict[str, Any]],
    *,
    n_samples: Optional[int] = None,
) -> Tuple[bool, str]:
    """Validate the page-level cluster-count control before search."""
    config = normalize_global_cluster_count_config(global_config, n_samples)
    try:
        n = int(n_samples)
    except (TypeError, ValueError):
        n = None
    if config['mode'] == CLUSTER_COUNT_MODE_FIXED:
        value = config['fixed_value']
        if value < 2:
            return False, 'Number of clusters: fixed value must be at least 2.'
        if n is not None and value >= n:
            return False, (
                f'Number of clusters: fixed value ({value}) must be less than the '
                f'number of rows ({n}) available for clustering.'
            )
        return True, ''
    lo, hi = config['auto_min'], config['auto_max']
    if lo < 2:
        return False, 'Number of clusters: Auto minimum must be at least 2.'
    if hi < lo:
        return False, 'Number of clusters: Auto maximum must be at least the minimum.'
    if n is not None and lo >= n:
        return False, (
            f'Number of clusters: Auto minimum ({lo}) must be less than the '
            f'number of rows ({n}) available for clustering.'
        )
    return True, ''


def format_global_cluster_count_summary(
    global_config: Optional[Dict[str, Any]],
    n_samples: Optional[int] = None,
) -> str:
    """One-line summary for the page header / info dialog."""
    config = normalize_global_cluster_count_config(global_config, n_samples)
    if config['mode'] == CLUSTER_COUNT_MODE_FIXED:
        return f"Number of clusters: {config['fixed_value']} (fixed)"
    return f"Number of clusters: Auto ({config['auto_min']}–{config['auto_max']})"


def normalize_cluster_count_mode(mode: Any) -> str:
    if str(mode or '').strip().lower() == CLUSTER_COUNT_MODE_FIXED:
        return CLUSTER_COUNT_MODE_FIXED
    return CLUSTER_COUNT_MODE_AUTO


def get_fixed_cluster_count(model_params: Optional[Dict[str, Any]]) -> Optional[int]:
    """Return pinned k when mode is fixed; otherwise None (Auto search)."""
    if not model_params:
        return None
    if normalize_cluster_count_mode(model_params.get('cluster_count_mode')) != CLUSTER_COUNT_MODE_FIXED:
        return None
    raw = model_params.get('cluster_count')
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value


def apply_fixed_cluster_count_to_grid(
    param_grid: Dict[str, Any],
    model_name: str,
    model_params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    When the user pins cluster count, replace the search dimension with a
    single-element list so GridSearchCV / RandomizedSearchCV do not sweep k.
    Works for discrete grids and scipy distribution spaces.
    """
    if not supports_fixed_cluster_count(model_name):
        return dict(param_grid or {})
    fixed = get_fixed_cluster_count(model_params)
    if fixed is None:
        return dict(param_grid or {})
    out = dict(param_grid or {})
    out[cluster_count_grid_param(model_name)] = [int(fixed)]
    return out


def format_cluster_count_search_summary(
    model_name: str,
    model_params: Optional[Dict[str, Any]] = None,
) -> str:
    """One-line summary for Selected Configuration / info dialog."""
    if not supports_fixed_cluster_count(model_name):
        return ''
    label = cluster_count_ui_label(model_name)
    fixed = get_fixed_cluster_count(model_params)
    if fixed is not None:
        return f'{label}: {fixed} (fixed)'
    lo, hi = cluster_count_spin_bounds(model_name)
    return f'{label}: Auto ({lo}–{hi})'


def validate_fixed_cluster_count(
    model_name: str,
    model_params: Optional[Dict[str, Any]],
    *,
    n_samples: Optional[int] = None,
) -> Tuple[bool, str]:
    """Validate user-fixed cluster count before search."""
    if not supports_fixed_cluster_count(model_name):
        return True, ''
    fixed = get_fixed_cluster_count(model_params)
    if fixed is None:
        return True, ''
    lo, hi = cluster_count_spin_bounds(model_name)
    label = cluster_count_ui_label(model_name).lower()
    if fixed < lo or fixed > hi:
        return False, (
            f'{model_name}: {cluster_count_ui_label(model_name)} must be between '
            f'{lo} and {hi} (got {fixed}).'
        )
    if fixed < 2:
        return False, f'{model_name}: {cluster_count_ui_label(model_name)} must be at least 2.'
    if n_samples is not None:
        try:
            n = int(n_samples)
        except (TypeError, ValueError):
            n = None
        if n is not None and fixed >= n:
            return False, (
                f'{model_name}: fixed {label} ({fixed}) must be less than the number of '
                f'rows ({n}) available for clustering.'
            )
    return True, ''


def supports_dbscan_density_controls(model_name: str) -> bool:
    """True when the Models panel may pin DBSCAN eps / min_samples."""
    return model_name == DBSCAN_MODEL_NAME


def dbscan_eps_search_values() -> Tuple[float, ...]:
    return DBSCAN_EPS


def dbscan_min_samples_search_values() -> Tuple[int, ...]:
    return DBSCAN_MIN_SAMPLES


def default_dbscan_eps() -> float:
    return float(DBSCAN_EPS[1]) if len(DBSCAN_EPS) > 1 else float(DBSCAN_EPS[0])


def default_dbscan_min_samples() -> int:
    return int(DBSCAN_MIN_SAMPLES[0])


def normalize_param_mode(mode: Any) -> str:
    if str(mode or '').strip().lower() == CLUSTER_COUNT_MODE_FIXED:
        return CLUSTER_COUNT_MODE_FIXED
    return CLUSTER_COUNT_MODE_AUTO


def get_fixed_dbscan_eps(model_params: Optional[Dict[str, Any]]) -> Optional[float]:
    if not model_params:
        return None
    if normalize_param_mode(model_params.get('dbscan_eps_mode')) != CLUSTER_COUNT_MODE_FIXED:
        return None
    try:
        return float(model_params.get('dbscan_eps'))
    except (TypeError, ValueError):
        return None


def get_fixed_dbscan_min_samples(model_params: Optional[Dict[str, Any]]) -> Optional[int]:
    if not model_params:
        return None
    if normalize_param_mode(model_params.get('dbscan_min_samples_mode')) != CLUSTER_COUNT_MODE_FIXED:
        return None
    try:
        return int(model_params.get('dbscan_min_samples'))
    except (TypeError, ValueError):
        return None


def strip_clustering_model_ui_keys(model_params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Remove GUI-only keys before estimator set_params."""
    if not model_params:
        return {}
    return {
        key: value
        for key, value in model_params.items()
        if key not in CLUSTERING_MODEL_UI_CONFIG_KEYS
    }


def strip_cluster_count_ui_keys(model_params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Backward-compatible alias for search/model set_params stripping."""
    return strip_clustering_model_ui_keys(model_params)


def apply_fixed_dbscan_params_to_grid(
    param_grid: Dict[str, Any],
    model_name: str,
    model_params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Pin DBSCAN eps and/or min_samples when the user chooses Fixed."""
    if model_name != DBSCAN_MODEL_NAME:
        return dict(param_grid or {})
    out = dict(param_grid or {})
    fixed_eps = get_fixed_dbscan_eps(model_params)
    if fixed_eps is not None:
        out['clustering_model__eps'] = [float(fixed_eps)]
    fixed_ms = get_fixed_dbscan_min_samples(model_params)
    if fixed_ms is not None:
        out['clustering_model__min_samples'] = [int(fixed_ms)]
    return out


def format_dbscan_density_search_summary(
    model_params: Optional[Dict[str, Any]] = None,
) -> str:
    eps_values = dbscan_eps_search_values()
    ms_values = dbscan_min_samples_search_values()
    fixed_eps = get_fixed_dbscan_eps(model_params)
    fixed_ms = get_fixed_dbscan_min_samples(model_params)
    eps_text = (
        f'eps: {fixed_eps:g} (fixed)'
        if fixed_eps is not None
        else f'eps: Auto ({min(eps_values)}–{max(eps_values)})'
    )
    ms_text = (
        f'min_samples: {fixed_ms} (fixed)'
        if fixed_ms is not None
        else f'min_samples: Auto ({min(ms_values)}–{max(ms_values)})'
    )
    return f'{eps_text}; {ms_text}'


def validate_fixed_dbscan_params(
    model_name: str,
    model_params: Optional[Dict[str, Any]],
    *,
    n_samples: Optional[int] = None,
) -> Tuple[bool, str]:
    """Validate user-fixed DBSCAN density parameters before search."""
    if model_name != DBSCAN_MODEL_NAME:
        return True, ''
    eps_values = dbscan_eps_search_values()
    ms_values = dbscan_min_samples_search_values()
    fixed_eps = get_fixed_dbscan_eps(model_params)
    if fixed_eps is not None:
        lo, hi = float(min(eps_values)), float(max(eps_values))
        if fixed_eps < lo or fixed_eps > hi:
            return False, (
                f'DBSCAN: eps must be between {lo} and {hi} (got {fixed_eps:g}).'
            )
        if fixed_eps <= 0:
            return False, f'DBSCAN: eps must be positive (got {fixed_eps:g}).'
    fixed_ms = get_fixed_dbscan_min_samples(model_params)
    if fixed_ms is not None:
        lo, hi = int(min(ms_values)), int(max(ms_values))
        if fixed_ms < lo or fixed_ms > hi:
            return False, (
                f'DBSCAN: min_samples must be between {lo} and {hi} (got {fixed_ms}).'
            )
        if fixed_ms < 2:
            return False, 'DBSCAN: min_samples must be at least 2.'
        if n_samples is not None:
            try:
                n = int(n_samples)
            except (TypeError, ValueError):
                n = None
            if n is not None and fixed_ms >= n:
                return False, (
                    f'DBSCAN: fixed min_samples ({fixed_ms}) must be less than the number '
                    f'of rows ({n}) available for clustering.'
                )
    return True, ''


CLUSTERING_EXTERNAL_METRIC_COLUMNS: Tuple[str, ...] = (
    'Adjusted Rand Index',
    'Normalized Mutual Information',
    'Fowlkes-Mallows Index',
)

CLUSTERING_BENCHMARK_NONE_OPTION = '(None)'


def normalize_ground_truth_column(name: Any) -> Optional[str]:
    """Return a stripped column name, or None when unset / placeholder."""
    text = str(name or '').strip()
    if not text or text.lower() in {
        'none', 'nan', 'null', 'n/a', CLUSTERING_BENCHMARK_NONE_OPTION.lower(),
    }:
        return None
    return text


def get_model_catalog_entry(model_name: str) -> Dict[str, Any]:
    return dict(CLUSTERING_MODEL_CATALOG.get(model_name, {}))


def format_applicable_metrics(model_name: str, *, include_external: bool = False) -> str:
    entry = CLUSTERING_MODEL_CATALOG.get(model_name, {})
    metrics = entry.get('measurable_metrics') or ()
    parts = [str(m) for m in metrics]
    if include_external:
        parts.append('Benchmark: ARI, NMI, FM')
    return ' | '.join(parts)


def clustering_random_search_n_iter(param_grid: Dict[str, Any]) -> int:
    """
    Legacy discrete-grid Random Search draw cap: min(grid size, 10).

    Live Clustering Random Search uses scipy ``param_distributions`` and the
    Hyperparameter Tuning Search Budget / Iterations control instead. Kept for
    older info-dialog helpers and grid-size unit tests.
    """
    n = 1
    for values in (param_grid or {}).values():
        n *= max(len(values), 1)
    if n <= CLUSTERING_RANDOM_SEARCH_N_ITER:
        return n
    return CLUSTERING_RANDOM_SEARCH_N_ITER


# Budget for sampling a model's continuous hyperparameters (gini_threshold,
# xi, min_cluster_size, gamma) inside each discrete grid point, then keeping
# only the best draw. Smaller than a whole-space Random Search n_iter since
# it only tunes one small continuous sub-space per discrete combo.
CONTINUOUS_SUBPARAM_N_ITER = {
    SEARCH_BUDGET_FAST: 10,
    SEARCH_BUDGET_BALANCED: 30,
    SEARCH_BUDGET_THOROUGH: 100,
}
# Spectral Clustering's eigendecomposition, and this Genie build's per-fit
# overhead (empirically about 7 s even at n=300), are a different cost order than
# every other model here; cut their draws instead of a general cost taxonomy.
CLUSTERING_EXPENSIVE_MODELS = frozenset({'Spectral Clustering', 'Genie'})
TOTAL_FIT_BUDGET_PER_MODEL = {
    SEARCH_BUDGET_FAST: 100,
    SEARCH_BUDGET_BALANCED: 500,
    SEARCH_BUDGET_THOROUGH: 2000,
}


def resolve_total_fit_budget(model_name: str, search_budget_profile: Optional[str]) -> int:
    """Hard ceiling on this model's total fits for one combo (discrete grid
    size x continuous draws per point): the invariant both the continuous
    sampler and the discrete-grid cap below are sized against."""
    profile = normalize_search_budget_profile(search_budget_profile)
    budget = TOTAL_FIT_BUDGET_PER_MODEL[profile]
    if model_name in CLUSTERING_EXPENSIVE_MODELS:
        budget = max(9, budget // 3)
    return budget


def resolve_continuous_subparam_n_iter(
    model_name: str,
    search_budget_profile: Optional[str],
    discrete_grid_size: int,
) -> int:
    """Draws for a model's continuous hyperparameters; shrinks as the discrete
    grid grows, so total fits (grid_size x n_iter) stay within budget. Can be 1
    (no floor), since a large discrete grid alone may already fill the budget."""
    profile = normalize_search_budget_profile(search_budget_profile)
    base_n = CONTINUOUS_SUBPARAM_N_ITER[profile]
    if model_name in CLUSTERING_EXPENSIVE_MODELS:
        base_n = max(3, base_n // 3)
    total_budget = resolve_total_fit_budget(model_name, search_budget_profile)
    capped_n = max(1, total_budget // max(1, int(discrete_grid_size)))
    return min(base_n, capped_n)
