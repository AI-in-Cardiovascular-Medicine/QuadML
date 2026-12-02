# -*- coding: utf-8 -*-
"""
Clustering algorithm registry and hyperparameter spaces.

``param_grids`` are discrete lists searched exhaustively. ``param_distributions``
are scipy distributions (plus categorical lists) whose continuous keys are sampled
per grid point; bounds match Balanced Grid Search endpoints, and Search Budget
sets the number of draws, not the ranges. Keys use the ``clustering_model__``
prefix (last pipeline step). Genie is None until SEARCH builds it via
ClusteringEstimator.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from scipy.stats import loguniform, randint, uniform
from sklearn.cluster import (
    HDBSCAN,
    AgglomerativeClustering,
    Birch,
    DBSCAN,
    KMeans,
    OPTICS,
)
from sklearn.mixture import GaussianMixture

try:
    from .spectral_scaled_gamma import ScaledGammaSpectralClustering
except ImportError:
    from spectral_scaled_gamma import ScaledGammaSpectralClustering

try:
    from .clustering_config import (
        AGGLOMERATIVE_LINKAGE,
        AGGLOMERATIVE_N_CLUSTERS,
        BIRCH_N_CLUSTERS,
        BIRCH_THRESHOLD,
        CLUSTERING_MODEL_CATALOG,
        CLUSTERING_MODEL_DISPLAY_ORDER,
        DBSCAN_EPS,
        DBSCAN_MIN_SAMPLES,
        DEFAULT_RANDOM_STATE,
        GENIE_GINI_THRESHOLD,
        GENIE_N_CLUSTERS,
        GMM_COVARIANCE_TYPE,
        GMM_N_COMPONENTS,
        HDBSCAN_CLUSTER_SELECTION_METHOD,
        HDBSCAN_MIN_CLUSTER_SIZE,
        KMEANS_INIT,
        KMEANS_MAX_ITER,
        KMEANS_N_CLUSTERS,
        KMEANS_N_INIT,
        SPECTRAL_AFFINITY,
        SPECTRAL_GAMMA,
        SPECTRAL_N_CLUSTERS,
        SPECTRAL_N_NEIGHBORS,
        OPTICS_CLUSTER_METHOD,
        OPTICS_METRIC,
        OPTICS_MIN_CLUSTER_SIZE,
        OPTICS_MIN_SAMPLES,
        OPTICS_XI,
        get_model_catalog_entry,
    )
except ImportError:
    from clustering_config import (
        AGGLOMERATIVE_LINKAGE,
        AGGLOMERATIVE_N_CLUSTERS,
        BIRCH_N_CLUSTERS,
        BIRCH_THRESHOLD,
        CLUSTERING_MODEL_CATALOG,
        CLUSTERING_MODEL_DISPLAY_ORDER,
        DBSCAN_EPS,
        DBSCAN_MIN_SAMPLES,
        DEFAULT_RANDOM_STATE,
        GENIE_GINI_THRESHOLD,
        GENIE_N_CLUSTERS,
        GMM_COVARIANCE_TYPE,
        GMM_N_COMPONENTS,
        HDBSCAN_CLUSTER_SELECTION_METHOD,
        HDBSCAN_MIN_CLUSTER_SIZE,
        KMEANS_INIT,
        KMEANS_MAX_ITER,
        KMEANS_N_CLUSTERS,
        KMEANS_N_INIT,
        SPECTRAL_AFFINITY,
        SPECTRAL_GAMMA,
        SPECTRAL_N_CLUSTERS,
        SPECTRAL_N_NEIGHBORS,
        OPTICS_CLUSTER_METHOD,
        OPTICS_METRIC,
        OPTICS_MIN_CLUSTER_SIZE,
        OPTICS_MIN_SAMPLES,
        OPTICS_XI,
        get_model_catalog_entry,
    )


GENIE_MODEL_NAME = 'Genie'
_GENIECLUST_IMPORT_ERROR: Optional[str] = None

# Genuinely continuous hyperparameters: sampled (not gridded) per discrete
# combo, keeping only the best draw. Everything else is a discrete grid.
CLUSTERING_CONTINUOUS_PARAM_KEYS = frozenset({
    'clustering_model__gini_threshold',
    'clustering_model__xi',
    'clustering_model__min_cluster_size',
    'clustering_model__gamma',
})


def count_param_grid_combinations(param_grid: Dict[str, Any]) -> int:
    if not param_grid:
        return 0
    n = 1
    for values in param_grid.values():
        n *= max(len(values), 1)
    return int(n)


def _is_scipy_distribution(value: Any) -> bool:
    """True for scipy frozen continuous/discrete distributions (have ``rvs``)."""
    return hasattr(value, 'rvs') and hasattr(value, 'dist') and hasattr(value, 'args')


def is_distributional_search_space(space: Any) -> bool:
    """True when ``space`` contains at least one scipy distribution."""
    if isinstance(space, list):
        return any(is_distributional_search_space(item) for item in space)
    if not isinstance(space, Mapping):
        return False
    for value in space.values():
        if _is_scipy_distribution(value):
            return True
        if isinstance(value, list) and value and isinstance(value[0], Mapping):
            if is_distributional_search_space(value):
                return True
    return False


def apply_search_budget_to_param_distributions(
    param_distributions: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    search_budget_profile: Optional[str] = None,
    *,
    fast_max_values: int = 2,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Normalize a Clustering Random Search space.

    Distributions/lists are unchanged at every Search Budget: Random Search
    runtime is set by ``n_iter``, not by widening sampled ranges.
    """
    del search_budget_profile, fast_max_values
    if param_distributions is None:
        return {}

    def _normalize(space: Mapping) -> Dict[str, Any]:
        return {
            key: (list(val) if isinstance(val, tuple) else val)
            for key, val in dict(space).items()
        }

    if isinstance(param_distributions, list):
        return [_normalize(item) for item in param_distributions]

    return _normalize(param_distributions)


def format_distribution_for_display(value: Any) -> str:
    """Human-readable summary of one search-space entry (lists or distributions)."""
    if _is_scipy_distribution(value):
        dist_name = getattr(getattr(value, 'dist', None), 'name', '') or 'dist'
        args = tuple(value.args)
        if dist_name in ('reciprocal', 'loguniform') and len(args) >= 2:
            return f'loguniform({args[0]:g}, {args[1]:g})'
        if dist_name == 'uniform' and len(args) >= 2:
            loc, scale = float(args[0]), float(args[1])
            return f'uniform({loc:g}, {loc + scale:g})'
        if dist_name == 'randint' and len(args) >= 2:
            # scipy randint high is exclusive; show inclusive UI range.
            return f'randint({int(args[0])}, {int(args[1]) - 1})'
        return f'{dist_name}{args}'
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], Mapping):
            return ' | '.join(
                '{'
                + ', '.join(
                    f'{k}: {format_distribution_for_display(v)}' for k, v in item.items()
                )
                + '}'
                for item in value
            )
        return ', '.join(repr(v) for v in value)
    return repr(value)


def summarize_param_distributions(
    param_distributions: Union[Dict[str, Any], List[Dict[str, Any]], None],
) -> Dict[str, str]:
    """JSON-friendly string map of a distributional search space."""
    if param_distributions is None:
        return {}
    if isinstance(param_distributions, list):
        return {
            f'branch_{i}': format_distribution_for_display(branch)
            for i, branch in enumerate(param_distributions)
        }
    return {
        key: format_distribution_for_display(val)
        for key, val in dict(param_distributions).items()
    }


def genieclust_available() -> Tuple[bool, str]:
    """Return whether genieclust can be imported (and why not, if unavailable)."""
    global _GENIECLUST_IMPORT_ERROR
    try:
        import genieclust  # noqa: F401
        _GENIECLUST_IMPORT_ERROR = None
        return True, ''
    except Exception as exc:
        _GENIECLUST_IMPORT_ERROR = str(exc)
        return False, (
            'Genie requires the genieclust package '
            '(pip install genieclust). '
            f'Import error: {exc}'
        )


def _inclusive_randint(lo: int, hi: int):
    """``randint`` over inclusive ``[lo, hi]`` (scipy high is exclusive)."""
    return randint(int(lo), int(hi) + 1)


def _uniform_inclusive(lo: float, hi: float):
    """``uniform`` over inclusive ``[lo, hi]``."""
    lo_f, hi_f = float(lo), float(hi)
    return uniform(lo_f, hi_f - lo_f)


def _loguniform_inclusive(lo: float, hi: float):
    """Log-uniform over inclusive ``[lo, hi]``, for a kernel bandwidth like
    gamma, where no natural discretization exists and values span decades."""
    return loguniform(float(lo), float(hi))


class ClusteringModels:
    """Catalog of clustering algorithms, discrete grids, and Random Search spaces."""

    def __init__(self):
        self.models = self.initialize_models()
        self.param_grids = self.initialize_param_grids()
        self.param_distributions = self.initialize_param_distributions()

    def initialize_models(self) -> Dict[str, Any]:
        models: Dict[str, Any] = {
            'K-Means': KMeans(random_state=DEFAULT_RANDOM_STATE),
            'Agglomerative Clustering': AgglomerativeClustering(),
            'DBSCAN': DBSCAN(),
            'OPTICS': OPTICS(),
            'HDBSCAN': HDBSCAN(),
            # n_init=10: sklearn's own default (1) is a single EM restart, too
            # few to reliably compare different n_components against each
            # other (see KMEANS_N_INIT's comment -- same failure mode).
            'Gaussian Mixture Model': GaussianMixture(
                random_state=DEFAULT_RANDOM_STATE, n_init=10,
            ),
            'Spectral Clustering': ScaledGammaSpectralClustering(
                random_state=DEFAULT_RANDOM_STATE, assign_labels='kmeans',
            ),
            'Birch': Birch(),
        }
        # Always a placeholder (genieclust may be missing); SEARCH builds via ClusteringEstimator.
        models[GENIE_MODEL_NAME] = None
        return models

    def initialize_param_grids(self) -> Dict[str, Dict[str, Any]]:
        return {
            'K-Means': {
                'clustering_model__n_clusters': list(KMEANS_N_CLUSTERS),
                'clustering_model__init': list(KMEANS_INIT),
                'clustering_model__n_init': list(KMEANS_N_INIT),
                'clustering_model__max_iter': list(KMEANS_MAX_ITER),
            },
            'Agglomerative Clustering': {
                'clustering_model__n_clusters': list(AGGLOMERATIVE_N_CLUSTERS),
                'clustering_model__linkage': list(AGGLOMERATIVE_LINKAGE),
            },
            GENIE_MODEL_NAME: {
                'clustering_model__n_clusters': list(GENIE_N_CLUSTERS),
                'clustering_model__gini_threshold': list(GENIE_GINI_THRESHOLD),
            },
            'DBSCAN': {
                'clustering_model__eps': list(DBSCAN_EPS),
                'clustering_model__min_samples': list(DBSCAN_MIN_SAMPLES),
            },
            'OPTICS': {
                'clustering_model__min_samples': list(OPTICS_MIN_SAMPLES),
                'clustering_model__xi': list(OPTICS_XI),
                'clustering_model__min_cluster_size': list(OPTICS_MIN_CLUSTER_SIZE),
                'clustering_model__metric': list(OPTICS_METRIC),
                'clustering_model__cluster_method': list(OPTICS_CLUSTER_METHOD),
            },
            # min_samples is not searched: fixed at None (= min_cluster_size,
            # sklearn's default), listed so best_params records it for refits.
            'HDBSCAN': {
                'clustering_model__min_samples': [None],
                'clustering_model__min_cluster_size': list(HDBSCAN_MIN_CLUSTER_SIZE),
                'clustering_model__cluster_selection_method': list(
                    HDBSCAN_CLUSTER_SELECTION_METHOD,
                ),
            },
            'Gaussian Mixture Model': {
                'clustering_model__n_components': list(GMM_N_COMPONENTS),
                'clustering_model__covariance_type': list(GMM_COVARIANCE_TYPE),
            },
            'Spectral Clustering': {
                'clustering_model__n_clusters': list(SPECTRAL_N_CLUSTERS),
                'clustering_model__affinity': list(SPECTRAL_AFFINITY),
                'clustering_model__gamma': [SPECTRAL_GAMMA[-1]],
                'clustering_model__n_neighbors': list(SPECTRAL_N_NEIGHBORS),
            },
            'Birch': {
                'clustering_model__threshold': list(BIRCH_THRESHOLD),
                'clustering_model__n_clusters': list(BIRCH_N_CLUSTERS),
            },
        }

    def initialize_param_distributions(self) -> Dict[str, Any]:
        """
        Random Search spaces aligned to Balanced grid endpoints.

        Continuous/integer knobs use scipy distributions; categoricals and
        singleton curated values stay as lists. Birch ``n_clusters`` starts at 3.
        """
        return {
            'K-Means': {
                'clustering_model__n_clusters': _inclusive_randint(
                    min(KMEANS_N_CLUSTERS), max(KMEANS_N_CLUSTERS),
                ),
                'clustering_model__init': list(KMEANS_INIT),
                'clustering_model__n_init': list(KMEANS_N_INIT),
                'clustering_model__max_iter': list(KMEANS_MAX_ITER),
            },
            'Agglomerative Clustering': {
                'clustering_model__n_clusters': _inclusive_randint(
                    min(AGGLOMERATIVE_N_CLUSTERS), max(AGGLOMERATIVE_N_CLUSTERS),
                ),
                'clustering_model__linkage': list(AGGLOMERATIVE_LINKAGE),
            },
            GENIE_MODEL_NAME: {
                'clustering_model__n_clusters': _inclusive_randint(
                    min(GENIE_N_CLUSTERS), max(GENIE_N_CLUSTERS),
                ),
                'clustering_model__gini_threshold': _uniform_inclusive(
                    min(GENIE_GINI_THRESHOLD), max(GENIE_GINI_THRESHOLD),
                ),
            },
            'DBSCAN': {
                'clustering_model__eps': _uniform_inclusive(
                    min(DBSCAN_EPS), max(DBSCAN_EPS),
                ),
                'clustering_model__min_samples': _inclusive_randint(
                    min(DBSCAN_MIN_SAMPLES), max(DBSCAN_MIN_SAMPLES),
                ),
            },
            'OPTICS': {
                'clustering_model__min_samples': _inclusive_randint(
                    min(OPTICS_MIN_SAMPLES), max(OPTICS_MIN_SAMPLES),
                ),
                'clustering_model__xi': _loguniform_inclusive(
                    min(OPTICS_XI), max(OPTICS_XI),
                ),
                'clustering_model__min_cluster_size': _uniform_inclusive(
                    min(OPTICS_MIN_CLUSTER_SIZE), max(OPTICS_MIN_CLUSTER_SIZE),
                ),
                'clustering_model__metric': list(OPTICS_METRIC),
                'clustering_model__cluster_method': list(OPTICS_CLUSTER_METHOD),
            },
            'HDBSCAN': {
                'clustering_model__min_samples': [None],
                'clustering_model__min_cluster_size': _inclusive_randint(
                    min(HDBSCAN_MIN_CLUSTER_SIZE), max(HDBSCAN_MIN_CLUSTER_SIZE),
                ),
                'clustering_model__cluster_selection_method': list(
                    HDBSCAN_CLUSTER_SELECTION_METHOD,
                ),
            },
            'Gaussian Mixture Model': {
                'clustering_model__n_components': _inclusive_randint(
                    min(GMM_N_COMPONENTS), max(GMM_N_COMPONENTS),
                ),
                'clustering_model__covariance_type': list(GMM_COVARIANCE_TYPE),
            },
            'Spectral Clustering': {
                'clustering_model__n_clusters': _inclusive_randint(
                    min(SPECTRAL_N_CLUSTERS), max(SPECTRAL_N_CLUSTERS),
                ),
                'clustering_model__affinity': list(SPECTRAL_AFFINITY),
                'clustering_model__gamma': _loguniform_inclusive(
                    min(SPECTRAL_GAMMA), max(SPECTRAL_GAMMA),
                ),
                'clustering_model__n_neighbors': _inclusive_randint(
                    min(SPECTRAL_N_NEIGHBORS), max(SPECTRAL_N_NEIGHBORS),
                ),
            },
            'Birch': {
                'clustering_model__threshold': _uniform_inclusive(
                    min(BIRCH_THRESHOLD), max(BIRCH_THRESHOLD),
                ),
                'clustering_model__n_clusters': _inclusive_randint(
                    min(BIRCH_N_CLUSTERS), max(BIRCH_N_CLUSTERS),
                ),
            },
        }

    def get_param_distributions(
        self,
        model_name: str,
        search_budget_profile: Optional[str] = None,
    ) -> Any:
        """Deep-copied Random Search space for one clustering model."""
        raw = self.param_distributions.get(model_name)
        if raw is None:
            return {}
        return apply_search_budget_to_param_distributions(
            deepcopy(raw),
            search_budget_profile,
        )

    def list_model_names(self) -> List[str]:
        return [name for name in CLUSTERING_MODEL_DISPLAY_ORDER if name in self.models]

    def get_model_metadata(self, model_name: str) -> Dict[str, Any]:
        return get_model_catalog_entry(model_name)

    def is_available(self, model_name: str) -> Tuple[bool, str]:
        if model_name not in self.models:
            return False, 'Unknown clustering model.'
        if model_name == GENIE_MODEL_NAME:
            return genieclust_available()
        return True, ''

    def model_only_grid(self, model_name: str) -> Dict[str, Any]:
        return dict(self.param_grids.get(model_name, {}))
