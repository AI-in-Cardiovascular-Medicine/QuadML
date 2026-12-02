# -*- coding: utf-8 -*-
"""
Search-time clustering diagnostic PNGs and geometry helpers shared with
clustering_pipeline_visualization for live redraw.

ClusteringPlots writes white-background PNGs (stem + storage_id file_tag) into
the model folder. Caps keep plots tractable (t-SNE/UMAP subsample, feature and
sample limits, heatmap cluster cap); savefig DPI is lowered if Pillow would
reject the image. Partition / density / hierarchical sets decide which plots
SEARCH emits.
"""
from __future__ import annotations

import colorsys
import hashlib
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

try:
    from .spectral_scaled_gamma import scaled_spectral_gamma
except ImportError:
    from spectral_scaled_gamma import scaled_spectral_gamma
try:
    from .clustering_config import DEFAULT_RANDOM_STATE, GMM_N_COMPONENTS, KMEANS_N_CLUSTERS
except ImportError:
    from clustering_config import DEFAULT_RANDOM_STATE, GMM_N_COMPONENTS, KMEANS_N_CLUSTERS

_MAX_TSNE_SAMPLES = 3000
# Interactive / saved t-SNE and UMAP use a tighter sample cap than OPTICS
# reachability (which reuses _MAX_TSNE_SAMPLES). 1500 points is enough for a
# cluster scatter and cuts Barnes-Hut / UMAP graph cost sharply.
_MAX_MANIFOLD_PLOT_SAMPLES = 1500
_MAX_MANIFOLD_PCA_DIM = 50
_TSNE_MAX_ITER = 300
_UMAP_N_EPOCHS = 200
_MANIFOLD_CACHE_LIMIT = 12
_manifold_embedding_cache: Dict[tuple, np.ndarray] = {}
_MAX_FEATURE_PLOT_SAMPLES = 4000
_MAX_FEATURES_DISTRIBUTION = 8
_MAX_FEATURES_PARALLEL = 6
_MAX_HEATMAP_CLUSTERS = 50
_MAX_BAR_CHART_CLUSTERS = 50
_MAX_VOLCANO_LABELS = 12
_VOLCANO_DEFAULT_P_CUTOFF = 0.05
# Effect size on the x-axis is Cohen's d (standardized mean difference); 0.5 = medium.
_VOLCANO_DEFAULT_EFFECT_CUTOFF = 0.5
# |d| shown for features constant within both groups but different between them.
_VOLCANO_MAX_ABS_EFFECT = 10.0
_VOLCANO_MIN_GROUP_SIZE = 3
_VOLCANO_CLASS_NS = 'ns'
_VOLCANO_CLASS_EFFECT = 'effect'
_VOLCANO_CLASS_PADJ = 'padj'
_VOLCANO_CLASS_BOTH = 'both'
_VOLCANO_CLASS_COLORS = {
    _VOLCANO_CLASS_NS: '#95a5a6',
    _VOLCANO_CLASS_EFFECT: '#00b894',
    _VOLCANO_CLASS_PADJ: '#0984e3',
    _VOLCANO_CLASS_BOTH: '#d63031',
}
_VOLCANO_CLASS_LABELS = {
    _VOLCANO_CLASS_NS: 'NS',
    _VOLCANO_CLASS_EFFECT: "Cohen's d",
    _VOLCANO_CLASS_PADJ: 'padj',
    _VOLCANO_CLASS_BOTH: "padj & Cohen's d",
}
_MAX_FIGSIZE_INCHES = 20.0
# Pillow rejects images with any dimension >= 2**16 (about 65536 px at dpi=100).
_MAX_SAVE_DPI = 300
_MAX_IMAGE_PX = 65535

_SAVED_PLOT_TITLE_FONTSIZE = 10
_SAVED_PLOT_LABEL_FONTSIZE = 8
_SAVED_PLOT_TICK_FONTSIZE = 7

_PARTITION_MODELS = frozenset({
    'K-Means',
    'Agglomerative Clustering',
    'Genie',
    'Gaussian Mixture Model',
    'Spectral Clustering',
    'Birch',
})

_DENSITY_MODELS = frozenset({
    'DBSCAN',
    'OPTICS',
    'HDBSCAN',
})

_HIERARCHICAL_DENDROGRAM_MODELS = frozenset({
    'Agglomerative Clustering',
})

_MAX_DENDROGRAM_SAMPLES = 150
_DENDROGRAM_TRUNCATE_P = 40


_KMEANS_SCORE_KEYS = ('inertia', 'calinski_harabasz', 'davies_bouldin')


def kmeans_partition_scores_vs_k(
    X,
    *,
    k_values: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Fit K-Means once per k and return inertia, CH, and DB curves together.

    Thin K-Means-only wrapper around ``partition_model_scores_vs_k`` (kept for
    callers/tests pinned to K-Means specifically).
    """
    return partition_model_scores_vs_k(X, 'K-Means', None, k_values=k_values)


def _finite_score_curve(
    ks: Sequence[int],
    values: Sequence[float],
) -> Tuple[List[int], List[float]]:
    out_ks: List[int] = []
    out_vals: List[float] = []
    for k, value in zip(ks, values):
        if np.isfinite(value):
            out_ks.append(int(k))
            out_vals.append(float(value))
    return out_ks, out_vals


def kmeans_scores_vs_k(
    X,
    *,
    score: str = 'inertia',
    k_values: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[float]]:
    """
    Fit K-Means for each k and return (ks, scores).

    ``score`` is one of ``inertia``, ``calinski_harabasz``, ``davies_bouldin``.
    Uses one shared sweep so callers that need multiple metrics can use
    ``kmeans_partition_scores_vs_k`` instead.
    """
    if score not in _KMEANS_SCORE_KEYS:
        raise ValueError(f'Unknown score: {score}')
    bundle = kmeans_partition_scores_vs_k(X, k_values=k_values)
    return _finite_score_curve(bundle['ks'], bundle['scores'][score])


# Deterministic BIC/AIC curves (fixed random_state), memoised so style-only redraws
# do not refit n_init=10 GMMs per k. Keyed by the data bytes, so never stale.
_GMM_CURVE_CACHE: 'OrderedDict[Any, Dict[str, Any]]' = OrderedDict()
_GMM_CURVE_CACHE_SIZE = 8


def gmm_information_scores_vs_k(
    X,
    *,
    k_values: Optional[Sequence[int]] = None,
    covariance_type: str = 'full',
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Fit a GaussianMixture for each component count and return BIC/AIC curves.

    Returns ``{'ks': [...], 'bic': [...], 'aic': [...]}`` with aligned lists
    (only successful fits with finite scores are kept).
    """
    X_arr = _as_2d_array(X)
    empty: Dict[str, Any] = {'ks': [], 'bic': [], 'aic': []}
    if X_arr.shape[0] < 3:
        return empty

    cov = str(covariance_type or 'full').strip() or 'full'
    if cov not in ('full', 'tied', 'diag', 'spherical'):
        cov = 'full'

    import hashlib
    k_list = tuple(int(k) for k in (k_values or GMM_N_COMPONENTS))
    data = np.ascontiguousarray(X_arr, dtype=float)
    key = (hashlib.sha1(data.tobytes()).hexdigest(), data.shape, cov, k_list, random_state)
    cached = _GMM_CURVE_CACHE.get(key)
    if cached is not None:
        _GMM_CURVE_CACHE.move_to_end(key)
        return {name: list(values) for name, values in cached.items()}
    curves = _gmm_information_scores_uncached(X_arr, k_list, cov, random_state)
    _GMM_CURVE_CACHE[key] = curves
    while len(_GMM_CURVE_CACHE) > _GMM_CURVE_CACHE_SIZE:
        _GMM_CURVE_CACHE.popitem(last=False)
    return {name: list(values) for name, values in curves.items()}


def _gmm_information_scores_uncached(X_arr, k_values, cov, random_state) -> Dict[str, Any]:
    """One GaussianMixture fit per k (n_init=10, as the searched model)."""
    ks: List[int] = []
    bic_vals: List[float] = []
    aic_vals: List[float] = []
    for k in list(k_values or GMM_N_COMPONENTS):
        k_int = int(k)
        if k_int < 1 or k_int >= X_arr.shape[0]:
            continue
        try:
            # Same settings as the searched/fitted GMM (ClusteringEstimator), so the
            # curve's BIC matches the reported BIC.
            gmm = GaussianMixture(
                n_components=k_int,
                covariance_type=cov,
                random_state=random_state,
                n_init=10,
            )
            gmm.fit(X_arr)
            bic = float(gmm.bic(X_arr))
            aic = float(gmm.aic(X_arr))
        except Exception:
            continue
        if not (np.isfinite(bic) and np.isfinite(aic)):
            continue
        ks.append(k_int)
        bic_vals.append(bic)
        aic_vals.append(aic)
    return {'ks': ks, 'bic': bic_vals, 'aic': aic_vals}


# Pipeline hyperparameter that sets cluster count, per partition-based model.
_PARTITION_K_PARAM: Dict[str, str] = {
    'K-Means': 'n_clusters',
    'Agglomerative Clustering': 'n_clusters',
    'Genie': 'n_clusters',
    'Gaussian Mixture Model': 'n_components',
    'Spectral Clustering': 'n_clusters',
    'Birch': 'n_clusters',
}

# Primary hyperparameter swept for a density-based model's dependence plot.
_DENSITY_PARAM_FOR_MODEL: Dict[str, str] = {
    'DBSCAN': 'eps',
    'OPTICS': 'xi',
    'HDBSCAN': 'min_cluster_size',
}


def _cluster_wcss(X: np.ndarray, labels: np.ndarray) -> float:
    """Sum of squared distances from each point to its own cluster's mean.

    Generic within-cluster sum of squares; works for any hard partition,
    not just K-Means (whose ``inertia_`` is this same quantity).
    """
    total = 0.0
    for label in np.unique(labels):
        pts = X[labels == label]
        if pts.shape[0] == 0:
            continue
        centroid = pts.mean(axis=0)
        total += float(np.sum((pts - centroid) ** 2))
    return total


def _fixed_kwargs_for_model(model_name: str, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Non-swept hyperparameters to reuse from ``params`` when refitting for a curve."""
    p = params or {}
    if model_name == 'K-Means':
        return {
            'init': extract_str_param(p, 'init', default='k-means++') or 'k-means++',
            'n_init': p.get('n_init', p.get('clustering_model__n_init')) or 'auto',
            'max_iter': int(extract_float_param(p, 'max_iter', default=300) or 300),
        }
    if model_name == 'Agglomerative Clustering':
        return {'linkage': extract_str_param(p, 'linkage', default='ward') or 'ward'}
    if model_name == 'Genie':
        return {'gini_threshold': extract_float_param(p, 'gini_threshold', default=0.3)}
    if model_name == 'Gaussian Mixture Model':
        return {'covariance_type': extract_str_param(p, 'covariance_type', default='full') or 'full'}
    if model_name == 'Spectral Clustering':
        return {
            'affinity': extract_str_param(p, 'affinity', default='rbf') or 'rbf',
            'gamma': extract_float_param(p, 'gamma', default=1.0),
            'n_neighbors': int(extract_float_param(p, 'n_neighbors', default=10) or 10),
        }
    if model_name == 'Birch':
        return {'threshold': extract_float_param(p, 'threshold', default=0.5)}
    if model_name == 'DBSCAN':
        return {'min_samples': extract_min_samples_from_params(p, default=5)}
    if model_name == 'OPTICS':
        return {
            'min_samples': extract_min_samples_from_params(p, default=5),
            'metric': extract_str_param(p, 'metric', default='euclidean') or 'euclidean',
            'cluster_method': extract_str_param(p, 'cluster_method', default='xi') or 'xi',
            'xi': extract_float_param(p, 'xi', default=0.05),
            'min_cluster_size': extract_float_param(p, 'min_cluster_size', default=None),
        }
    if model_name == 'HDBSCAN':
        return {
            # None when unset: HDBSCAN then uses min_cluster_size, matching
            # the fitted model (min_samples is not part of the search grid).
            'min_samples': extract_min_samples_from_params(p, default=None),
            'cluster_selection_method': extract_str_param(p, 'cluster_selection_method', default='eom') or 'eom',
        }
    return {}


def default_k_sweep_range(
    model_name: str,
    n_samples: int,
    chosen_k: Optional[int] = None,
) -> Tuple[int, ...]:
    """
    Sweep range for a k-dependence curve: the curated default, widened so the
    actually-selected k always falls inside it (curated range alone can miss
    it, e.g. after a custom Auto range or a Fixed value at search time).
    """
    base = {
        'K-Means': KMEANS_N_CLUSTERS,
        'Gaussian Mixture Model': GMM_N_COMPONENTS,
    }.get(model_name, tuple(range(2, 11)))
    lo, hi = int(min(base)), int(max(base))
    try:
        k = int(chosen_k) if chosen_k is not None else None
    except (TypeError, ValueError):
        k = None
    if k is not None:
        lo = min(lo, max(2, k - 3))
        hi = max(hi, k + 3)
    hi = min(hi, max(lo + 1, int(n_samples) - 1))
    return tuple(range(lo, hi + 1))


def partition_model_scores_vs_k(
    X,
    model_name: str,
    base_params: Optional[Dict[str, Any]] = None,
    *,
    k_values: Optional[Sequence[int]] = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Refit ``model_name`` (its real algorithm, not a K-Means proxy) at each k
    and return WCSS, Calinski-Harabasz, and Davies-Bouldin curves together.

    ``base_params`` supplies the pipeline's other fitted hyperparameters
    (e.g. linkage, affinity) so only k actually varies across the sweep.
    """
    X_arr = _as_2d_array(X)
    empty = {'ks': [], 'scores': {key: [] for key in _KMEANS_SCORE_KEYS}}
    if model_name not in _PARTITION_K_PARAM or X_arr.shape[0] < 3:
        return empty

    from clustering_estimator import build_clustering_estimator

    k_param = _PARTITION_K_PARAM[model_name]
    fixed_kwargs = _fixed_kwargs_for_model(model_name, base_params)
    sweep = list(k_values) if k_values is not None else list(
        default_k_sweep_range(model_name, X_arr.shape[0], selected_partition_k_value(base_params)),
    )

    ks: List[int] = []
    scores: Dict[str, List[float]] = {key: [] for key in _KMEANS_SCORE_KEYS}
    for k in sweep:
        k_int = int(k)
        if k_int < 2 or k_int >= X_arr.shape[0]:
            continue
        try:
            est = build_clustering_estimator(
                model_name,
                random_state=random_state,
                **{k_param: k_int},
                **fixed_kwargs,
            )
            labels = np.asarray(est.fit_predict(X_arr))
            if len(np.unique(labels)) < 2:
                continue
            values = {
                'inertia': _cluster_wcss(X_arr, labels),
                'calinski_harabasz': float(calinski_harabasz_score(X_arr, labels)),
                'davies_bouldin': float(davies_bouldin_score(X_arr, labels)),
            }
        except Exception:
            continue
        if not any(np.isfinite(v) for v in values.values()):
            continue
        ks.append(k_int)
        for key in _KMEANS_SCORE_KEYS:
            value = values[key]
            scores[key].append(float(value) if np.isfinite(value) else float('nan'))
    return {'ks': ks, 'scores': scores}


# --- Shared fast paths for OPTICS / Spectral Clustering ---------------------
#
# Both search (many hyperparameter draws per fit) and the interactive
# visualization slider (many probe values) would otherwise refit each model's most
# expensive step from scratch per draw. For OPTICS, xi/min_cluster_size are
# post-hoc *extraction* parameters applied to an already-built reachability
# graph (same code sklearn's own OPTICS.fit() uses internally); for Spectral
# Clustering, the affinity matrix does not depend on n_clusters at all. Both
# helpers below reproduce sklearn's internal calls exactly (verified against
# a full re-fit), just letting the expensive part be computed once and reused.

def build_optics_graph(X, min_samples: int, metric: str = 'euclidean') -> Dict[str, Any]:
    """One-time expensive part of OPTICS: neighbor graph + reachability ordering."""
    from sklearn.cluster import compute_optics_graph

    X_arr = _as_2d_array(X)
    ordering, core_distances, reachability, predecessor = compute_optics_graph(
        X_arr, min_samples=min_samples, max_eps=np.inf, metric=metric,
        p=2, metric_params=None, algorithm='auto', leaf_size=30, n_jobs=None,
    )
    return {
        'ordering': ordering, 'core_distances': core_distances,
        'reachability': reachability, 'predecessor': predecessor,
        'min_samples': min_samples,
    }


def optics_labels_from_graph(
    graph: Dict[str, Any],
    *,
    xi: float = 0.05,
    min_cluster_size: Optional[float] = None,
) -> np.ndarray:
    """Cheap re-extraction: same graph, different xi / min_cluster_size."""
    from sklearn.cluster import cluster_optics_xi

    labels, _clusters = cluster_optics_xi(
        reachability=graph['reachability'],
        predecessor=graph['predecessor'],
        ordering=graph['ordering'],
        min_samples=graph['min_samples'],
        min_cluster_size=min_cluster_size,
        xi=xi,
        predecessor_correction=True,
    )
    return np.asarray(labels)


def spectral_affinity_matrix(
    X,
    *,
    affinity: str = 'rbf',
    gamma: float = 1.0,
    n_neighbors: int = 10,
):
    """One-time expensive part of Spectral Clustering: the affinity matrix.

    Mirrors SpectralClustering.fit()'s own construction exactly (same public
    functions), so a matrix built here reuses cleanly across n_clusters.
    """
    from sklearn.metrics.pairwise import pairwise_kernels
    from sklearn.neighbors import kneighbors_graph

    X_arr = _as_2d_array(X)
    if affinity == 'nearest_neighbors':
        connectivity = kneighbors_graph(X_arr, n_neighbors=n_neighbors, include_self=True)
        return 0.5 * (connectivity + connectivity.T)
    if affinity == 'rbf':
        gamma = scaled_spectral_gamma(X_arr, gamma)
    return pairwise_kernels(X_arr, metric=affinity, filter_params=True, gamma=gamma, degree=3, coef0=1)


def spectral_labels_from_affinity(
    affinity_matrix,
    n_clusters: int,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    """Cheap-er re-embedding: same affinity matrix, different n_clusters."""
    from sklearn.manifold import spectral_embedding
    from sklearn.cluster import k_means
    from sklearn.utils import check_random_state

    rs = check_random_state(random_state)
    maps = spectral_embedding(
        affinity_matrix, n_components=n_clusters, eigen_solver=None,
        random_state=rs, eigen_tol='auto', drop_first=False,
    )
    _, labels, _ = k_means(maps, n_clusters, random_state=rs, n_init=10)
    return np.asarray(labels)


def spectral_embedding_matrix(
    affinity_matrix,
    max_n_clusters: int,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
):
    """Diffusion-map embedding at the largest n_clusters needed in a k-sweep.

    Eigenvectors come in increasing-eigenvalue order, so the first k columns
    approximate the top-k embedding for any k <= max_n_clusters. Not always
    identical to a fresh ``spectral_embedding(..., n_components=k)`` (solver
    tolerance, random state), so labels can differ from a SpectralClustering
    refit. Eigendecomposition dominates the cost, so one call per affinity
    matrix replaces one per n_clusters candidate.
    """
    from sklearn.manifold import spectral_embedding
    from sklearn.utils import check_random_state

    rs = check_random_state(random_state)
    return spectral_embedding(
        affinity_matrix, n_components=max(1, int(max_n_clusters)), eigen_solver=None,
        random_state=rs, eigen_tol='auto', drop_first=False,
    )


def spectral_labels_from_embedding(
    maps,
    n_clusters: int,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    """K-means on a column-slice of a shared ``spectral_embedding_matrix`` result."""
    from sklearn.cluster import k_means
    from sklearn.utils import check_random_state

    rs = check_random_state(random_state)
    sliced = np.asarray(maps)[:, :max(1, int(n_clusters))]
    _, labels, _ = k_means(sliced, n_clusters, random_state=rs, n_init=10)
    return np.asarray(labels)


def selected_partition_k_value(params: Optional[Dict[str, Any]]) -> Optional[int]:
    """Chosen k/n_components from a result's best_params (both key spellings)."""
    p = params or {}
    for key in ('n_clusters', 'clustering_model__n_clusters', 'n_components', 'clustering_model__n_components'):
        if key in p and p[key] is not None:
            try:
                return int(p[key])
            except (TypeError, ValueError):
                continue
    return None


def _default_density_param_sweep(
    model_name: str,
    X_arr: np.ndarray,
    base_params: Optional[Dict[str, Any]],
) -> List[float]:
    if model_name == 'DBSCAN':
        min_samples = extract_min_samples_from_params(base_params, default=5)
        k = max(2, min(min_samples, X_arr.shape[0] - 1))
        if k < 1:
            return []
        nn = NearestNeighbors(n_neighbors=k).fit(X_arr)
        distances, _ = nn.kneighbors(X_arr)
        k_dist = np.sort(distances[:, -1])
        k_dist = k_dist[k_dist > 0]
        if k_dist.size < 2:
            return []
        # Wide raw candidate pool; density_param_scores drops the degenerate
        # ends (mostly noise at low eps, one giant cluster at high eps) so
        # only the informative middle actually gets shown.
        lo, hi = float(np.percentile(k_dist, 1)), float(np.percentile(k_dist, 99))
        if hi <= lo:
            hi = lo * 1.5 + 1e-6
        return [float(v) for v in np.linspace(lo, hi, 24)]
    if model_name == 'OPTICS':
        return [float(v) for v in np.linspace(0.01, 0.3, 10)]
    if model_name == 'HDBSCAN':
        n = X_arr.shape[0]
        hi = max(6, min(50, n // 5))
        step = max(1, (hi - 2) // 8)
        return [int(v) for v in range(2, hi + 1, step)]
    return []


def is_degenerate_density_labels(
    labels,
    n_samples: int,
    *,
    max_noise_fraction: float = 0.5,
) -> bool:
    """
    True when a density-based clustering result is degenerate: mostly noise,
    or splintered into an unreasonable number of tiny clusters. Used to keep
    eps / xi / min_cluster_size ranges from spanning into uninformative
    territory (density_param_scores, the override slider).
    """
    labels_arr = np.asarray(labels)
    if labels_arr.size == 0:
        return True
    noise_frac = float(np.mean(labels_arr < 0))
    if noise_frac >= max_noise_fraction:
        return True
    n_clusters = len(np.unique(labels_arr[labels_arr >= 0]))
    if n_clusters == 0:
        return True
    ceiling = max(20, int((max(1, n_samples)) ** 0.5))
    return n_clusters > ceiling


def density_param_scores(
    X,
    model_name: str,
    base_params: Optional[Dict[str, Any]] = None,
    *,
    param_values: Optional[Sequence[float]] = None,
    selected_value: Optional[float] = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Sweep a density-based model's primary hyperparameter (eps for DBSCAN, xi
    for OPTICS, min_cluster_size for HDBSCAN) and return Silhouette Score and
    noise-fraction curves, with other hyperparameters held at ``base_params``.

    ``selected_value`` is evaluated on its own (no degeneracy filter) and
    returned as ``selected`` = {'value', 'silhouette', 'noise_fraction'}.
    """
    X_arr = _as_2d_array(X)
    param_name = _DENSITY_PARAM_FOR_MODEL.get(model_name, '')
    empty = {'param': param_name, 'values': [], 'silhouette': [], 'noise_fraction': [], 'selected': None}
    if not param_name or X_arr.shape[0] < 3:
        return empty

    from sklearn.metrics import silhouette_score
    from clustering_estimator import build_clustering_estimator

    fixed_kwargs = _fixed_kwargs_for_model(model_name, base_params)
    fixed_kwargs.pop(param_name, None)
    sweep = list(param_values) if param_values is not None else _default_density_param_sweep(
        model_name, X_arr, base_params,
    )

    def _fit_labels(value):
        try:
            est = build_clustering_estimator(
                model_name,
                random_state=random_state,
                **{param_name: value},
                **fixed_kwargs,
            )
            return np.asarray(est.fit_predict(X_arr))
        except Exception:
            return None

    def _scores(labels):
        mask = labels >= 0
        noise_frac = float(np.mean(~mask)) if labels.size else float('nan')
        n_found = len(np.unique(labels[mask])) if np.any(mask) else 0
        if n_found < 2:
            sil = float('nan')
        else:
            try:
                sil = float(silhouette_score(X_arr[mask], labels[mask]))
            except Exception:
                sil = float('nan')
        return sil, noise_frac

    values: List[float] = []
    sil_vals: List[float] = []
    noise_vals: List[float] = []
    for value in sweep:
        labels = _fit_labels(value)
        if labels is None:
            continue
        if is_degenerate_density_labels(labels, X_arr.shape[0]):
            continue
        sil, noise_frac = _scores(labels)
        if not (np.isfinite(sil) or np.isfinite(noise_frac)):
            continue
        values.append(float(value))
        sil_vals.append(sil)
        noise_vals.append(noise_frac)

    selected = None
    if selected_value is not None:
        if model_name == 'HDBSCAN':
            selected_value = int(selected_value)
        labels = _fit_labels(selected_value)
        if labels is not None:
            sil, noise_frac = _scores(labels)
            selected = {'value': float(selected_value), 'silhouette': sil, 'noise_fraction': noise_frac}
    return {
        'param': param_name, 'values': values, 'silhouette': sil_vals,
        'noise_fraction': noise_vals, 'selected': selected,
    }


def agglomerative_linkage_matrix(
    X,
    *,
    linkage_method: str = 'ward',
    max_samples: int = _MAX_DENDROGRAM_SAMPLES,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Optional[Dict[str, Any]]:
    """
    Build a scipy hierarchical linkage matrix for dendrogram plotting.

    Returns ``{'Z': ndarray, 'n_used': int, 'subsampled': bool, 'method': str}``
    or ``None`` if linkage cannot be computed.
    """
    from scipy.cluster.hierarchy import linkage as scipy_linkage

    X_arr = _as_2d_array(X)
    n = int(X_arr.shape[0])
    if n < 3:
        return None
    idx = _subsample_indices(n, max_samples, random_state)
    X_use = X_arr[idx]
    method = str(linkage_method or 'ward').strip().lower() or 'ward'
    if method not in ('ward', 'complete', 'average', 'single'):
        method = 'ward'
    try:
        if method == 'ward':
            Z = scipy_linkage(X_use, method='ward')
        else:
            Z = scipy_linkage(X_use, method=method, metric='euclidean')
    except Exception:
        return None
    if Z is None or getattr(Z, 'size', 0) == 0:
        return None
    return {
        'Z': Z,
        'n_used': int(X_use.shape[0]),
        'subsampled': len(idx) < n,
        'method': method,
    }


def dendrogram_color_threshold(Z, n_clusters: Optional[int]) -> Optional[float]:
    """Height used to colour / cut the dendrogram for a chosen ``n_clusters``."""
    if Z is None or getattr(Z, 'size', 0) == 0:
        return None
    n_merges = int(Z.shape[0])
    n_samples = n_merges + 1
    if n_clusters is None:
        return None
    try:
        k = int(n_clusters)
    except (TypeError, ValueError):
        return None
    if k < 2 or k >= n_samples:
        return None
    # Merge that reduces cluster count to k sits at row -(k-1).
    return float(Z[-(k - 1), 2])


def _partition_curve_from_bundle(
    partition_scores: Optional[Dict[str, Any]],
    score: str,
    X,
    k_values: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[float]]:
    if partition_scores is not None:
        return _finite_score_curve(
            partition_scores.get('ks', []),
            partition_scores.get('scores', {}).get(score, []),
        )
    return kmeans_scores_vs_k(X, score=score, k_values=k_values)

# tab10 (10 vivid hues) first, then their tab20 "light" companions in the
# same hue order; clusters 1-10 always get the vivid tab10 colors unchanged;
# 11-20 fall back to a lighter shade of the same 10 hues instead of wrapping
# and reusing a color already on screen.
_CLUSTER_SCATTER_COLORS = (
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
    '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
)
_NOISE_CLUSTER_COLOR = '#636e72'


def _cluster_scatter_palette_color(index: int) -> str:
    """Color for the Nth cluster: a tab20 preset, then a golden-angle HSV cycle beyond that."""
    if 0 <= index < len(_CLUSTER_SCATTER_COLORS):
        return _CLUSTER_SCATTER_COLORS[index]
    golden_ratio_conjugate = 0.6180339887498949
    hue = (index * golden_ratio_conjugate) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.85)
    return '#{:02x}{:02x}{:02x}'.format(int(r * 255), int(g * 255), int(b * 255))


def _sorted_cluster_ids(labels: Sequence[int]) -> list:
    labels_arr = _labels_array(labels)
    unique = np.unique(labels_arr)
    return sorted(unique.tolist(), key=lambda cid: (int(cid) >= 0, int(cid) if cid >= 0 else cid))


def _cluster_scatter_color(cluster_id, index: int) -> str:
    try:
        cid = int(cluster_id)
    except (TypeError, ValueError):
        return _cluster_scatter_palette_color(index)
    if cid < 0:
        return _NOISE_CLUSTER_COLOR
    return _cluster_scatter_palette_color(index)


def _scatter_embedding_by_cluster(ax, x_coords, y_coords, labels) -> None:
    """Discrete per-cluster colors (matches live Visualization section)."""
    labels_arr = _labels_array(labels)
    for index, cluster_id in enumerate(_sorted_cluster_ids(labels_arr)):
        mask = labels_arr == cluster_id
        if not np.any(mask):
            continue
        ax.scatter(
            x_coords[mask],
            y_coords[mask],
            c=_cluster_scatter_color(cluster_id, index),
            s=24,
            alpha=0.85,
            label=format_cluster_display_name(cluster_id),
            edgecolors='none',
        )
    ax.legend(title='clusters', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)


def _as_2d_array(X) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def _labels_array(labels: Sequence[int]) -> np.ndarray:
    return np.asarray(labels).ravel()


def _valid_cluster_mask(labels: np.ndarray) -> np.ndarray:
    return labels >= 0


def format_cluster_display_name(cluster_id) -> str:
    """Short cluster label for plots and exports (C1, C2, ...; Noise for -1).

    User-facing clusters are counted from 1, while internal labels (and
    "cluster_id" columns) stay 0-indexed as produced by sklearn.
    """
    if isinstance(cluster_id, str):
        text = cluster_id.strip()
        lower = text.lower()
        if lower in ('noise', 'noise (-1)'):
            return 'Noise'
        if lower.startswith('cluster '):
            suffix = text.split()[-1]
            try:
                return f'C{int(suffix) + 1}'
            except ValueError:
                return text
        if lower.startswith('c ') and len(text) > 2:
            try:
                return f'C{int(text.split()[-1]) + 1}'
            except ValueError:
                return text
        if len(text) >= 2 and text[0] in ('C', 'c') and text[1:].isdigit():
            # Already display-formatted (1-indexed): pass through unchanged.
            return f'C{text[1:]}'
        return text
    try:
        cid = int(cluster_id)
    except (TypeError, ValueError):
        return str(cluster_id)
    if cid < 0:
        return 'Noise'
    return f'C{cid + 1}'


def _savefig_dpi(fig, dpi: int = _MAX_SAVE_DPI) -> int:
    """Lower DPI when figure inches would exceed Pillow's max image dimension."""
    try:
        width_in, height_in = fig.get_size_inches()
        max_in = max(float(width_in), float(height_in), 1e-6)
        max_px = max_in * float(dpi)
        if max_px > _MAX_IMAGE_PX:
            dpi = max(1, int(_MAX_IMAGE_PX / max_in))
            print(
                f'[CLUSTERING] Lowering savefig DPI to {dpi} '
                f'(figure {width_in:.1f}x{height_in:.1f} in) to stay within image size limits.',
            )
    except Exception:
        pass
    return int(dpi)


def _save_fig(fig, output_dir: str, stem: str, file_tag: Optional[str]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    suffix = f'_{file_tag}' if file_tag else ''
    path = os.path.join(output_dir, f'{stem}{suffix}.png')
    fig.patch.set_facecolor('#FFFFFF')
    for ax in fig.get_axes():
        ax.set_facecolor('#FFFFFF')
    dpi = _savefig_dpi(fig, _MAX_SAVE_DPI)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='#FFFFFF', edgecolor='none')
    plt.close(fig)
    return path


def _cluster_separation_scores(df: pd.DataFrame, labels) -> pd.Series:
    """Per-feature eta² (between-cluster share of variance); scale-free, NaN and noise ignored."""
    lab = pd.Series(np.asarray(labels), index=df.index)
    keep = (lab >= 0).to_numpy()
    sub, lab = df.loc[keep], lab.loc[keep]
    # One groupby over all columns; NaNs are skipped per column.
    grouped = sub.groupby(lab)
    counts = grouped.count()
    col_mean = sub.mean()
    between = (counts * (grouped.mean() - col_mean) ** 2).sum()
    total = ((sub - col_mean) ** 2).sum()
    scores = between / total.where(total > 0)
    scores[(sub.notna().sum() < 2) | ~(total > 0)] = 0.0
    return scores.reindex(sub.columns).astype(float)


def _feature_frame(
    X,
    max_features: Optional[int] = None,
    feature_names: Optional[Sequence[str]] = None,
    labels=None,
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        df = X.select_dtypes(include=[np.number]).copy()
        if df.empty:
            df = pd.DataFrame(_as_2d_array(X))
    else:
        arr = _as_2d_array(X)
        if feature_names is not None and len(feature_names) == arr.shape[1]:
            columns = [str(name) for name in feature_names]
        else:
            columns = [f'feature_{i}' for i in range(arr.shape[1])]
        df = pd.DataFrame(arr, columns=columns)
    if max_features and df.shape[1] > max_features:
        if labels is not None and len(labels) == len(df):
            # Rank by cluster separation (eta²), not raw variance, which depends on units.
            ranking = _cluster_separation_scores(df, labels).sort_values(ascending=False, kind='stable')
        else:
            ranking = df.var(axis=0).sort_values(ascending=False)
        keep = list(ranking.head(max_features).index)
        df = df[keep]
    return df


def _cluster_id_from_display_name(token: Any) -> Optional[int]:
    name = format_cluster_display_name(token)
    if name == 'Noise':
        return -1
    if len(name) >= 2 and name[0] == 'C' and name[1:].isdigit():
        return int(name[1:]) - 1
    try:
        return int(token)
    except (TypeError, ValueError):
        return None


def _normalize_volcano_group_tokens(group: Any) -> List[Any]:
    if group is None:
        return []
    if isinstance(group, (list, tuple, set)):
        return [g for g in group if g is not None and str(g).strip() != '']
    text = str(group).strip()
    if not text:
        return []
    if ',' in text:
        return [part.strip() for part in text.split(',') if part.strip()]
    return [text]


def _cohens_d(a_vals: np.ndarray, b_vals: np.ndarray) -> float:
    """Cohen's d (standardized mean difference, pooled SD): positive when group A is
    higher. Valid for any feature (negative, zero-mean, binary), unlike a fold change."""
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    diff = float(a.mean() - b.mean())
    pooled_var = ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    if pooled_var > 0:
        return float(np.clip(diff / np.sqrt(pooled_var), -_VOLCANO_MAX_ABS_EFFECT, _VOLCANO_MAX_ABS_EFFECT))
    return float(np.sign(diff) * _VOLCANO_MAX_ABS_EFFECT)


def _volcano_group_masks(
    labels: Sequence[Any],
    *,
    group_a: Any,
    group_b: Any = None,
    mode: str = 'one_vs_rest',
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Return boolean masks for groups A and B (or rest/selected) plus a comparison label."""
    labels_arr = _labels_array(labels)
    id_a = _cluster_id_from_display_name(group_a)
    if id_a is None:
        return None, None, ''
    mask_a = labels_arr == id_a
    mode_key = str(mode or 'one_vs_rest').strip().lower()
    name_a = format_cluster_display_name(id_a)

    if mode_key in ('one_vs_one', 'a_vs_b', 'vs_b'):
        id_b = _cluster_id_from_display_name(group_b)
        if id_b is None or id_b == id_a:
            return None, None, ''
        mask_b = labels_arr == id_b
        label = f'{name_a} vs {format_cluster_display_name(id_b)}'
        return mask_a, mask_b, label

    if mode_key in ('one_vs_selected', 'a_vs_selected', 'vs_selected'):
        ids_b: List[int] = []
        for token in _normalize_volcano_group_tokens(group_b):
            cid = _cluster_id_from_display_name(token)
            if cid is None or cid == id_a or cid < 0:
                continue
            if cid not in ids_b:
                ids_b.append(cid)
        if not ids_b:
            return None, None, ''
        mask_b = np.isin(labels_arr, np.asarray(ids_b, dtype=labels_arr.dtype))
        names_b = ', '.join(format_cluster_display_name(cid) for cid in ids_b)
        label = f'{name_a} vs {names_b}'
        return mask_a, mask_b, label

    # one_vs_rest: compare A against all other non-noise points
    mask_b = (labels_arr != id_a) & (labels_arr >= 0)
    label = f'{name_a} vs rest'
    return mask_a, mask_b, label


def _volcano_significance_class(
    effect: float,
    p_adj: float,
    *,
    p_cutoff: float,
    effect_cutoff: float,
) -> str:
    pass_fc = abs(float(effect)) >= float(effect_cutoff)
    pass_p = float(p_adj) <= float(p_cutoff)
    if pass_fc and pass_p:
        return _VOLCANO_CLASS_BOTH
    if pass_fc:
        return _VOLCANO_CLASS_EFFECT
    if pass_p:
        return _VOLCANO_CLASS_PADJ
    return _VOLCANO_CLASS_NS


def compute_cluster_volcano_table(
    X,
    labels: Sequence[Any],
    *,
    group_a: Any,
    group_b: Any = None,
    mode: str = 'one_vs_rest',
    max_features: Optional[int] = None,
    p_cutoff: float = _VOLCANO_DEFAULT_P_CUTOFF,
    effect_cutoff: float = _VOLCANO_DEFAULT_EFFECT_CUTOFF,
) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Per-feature differential test between two cluster groups.

    Returns ``(table, comparison_label)``. Table columns include:
    feature, effect (Cohen's d, positive = higher in group A), mean_a, mean_b, p_value, p_adj,
    neg_log10_p_adj, sig_class, significant (True when class == both).
    """
    mask_a, mask_b, comparison = _volcano_group_masks(
        labels, group_a=group_a, group_b=group_b, mode=mode,
    )
    if mask_a is None or mask_b is None:
        return None, ''
    if int(mask_a.sum()) < _VOLCANO_MIN_GROUP_SIZE or int(mask_b.sum()) < _VOLCANO_MIN_GROUP_SIZE:
        return None, comparison

    # All numeric features form the BH family; only the point labels are capped.
    df = _feature_frame(X, max_features=max_features)
    labels_arr = _labels_array(labels)
    if df.empty or len(df) != labels_arr.size:
        return None, comparison

    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        return None, comparison

    rows: List[Dict[str, Any]] = []
    for col in df.columns:
        values = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=float)
        a_vals = values[mask_a]
        b_vals = values[mask_b]
        a_vals = a_vals[np.isfinite(a_vals)]
        b_vals = b_vals[np.isfinite(b_vals)]
        if a_vals.size < _VOLCANO_MIN_GROUP_SIZE or b_vals.size < _VOLCANO_MIN_GROUP_SIZE:
            continue
        try:
            stat = mannwhitneyu(a_vals, b_vals, alternative='two-sided', method='asymptotic')
            p_value = float(stat.pvalue)
        except TypeError:
            try:
                stat = mannwhitneyu(a_vals, b_vals, alternative='two-sided')
                p_value = float(stat.pvalue)
            except Exception:
                continue
        except Exception:
            continue
        if not np.isfinite(p_value):
            continue
        mean_a = float(np.mean(a_vals))
        mean_b = float(np.mean(b_vals))
        effect = _cohens_d(a_vals, b_vals)
        if not np.isfinite(effect):
            continue
        rows.append({
            'feature': str(col),
            'mean_a': mean_a,
            'mean_b': mean_b,
            'effect': effect,
            'p_value': max(p_value, 1e-300),
        })

    if not rows:
        return None, comparison

    table = pd.DataFrame(rows)
    try:
        from statsmodels.stats.multitest import multipletests
        _reject, p_adj, _alphasid, _alphabon = multipletests(
            table['p_value'].to_numpy(dtype=float),
            alpha=float(p_cutoff),
            method='fdr_bh',
        )
        table['p_adj'] = np.asarray(p_adj, dtype=float)
    except Exception:
        table['p_adj'] = table['p_value'].to_numpy(dtype=float)

    table['neg_log10_p_adj'] = -np.log10(np.clip(table['p_adj'].to_numpy(dtype=float), 1e-300, 1.0))
    table['sig_class'] = [
        _volcano_significance_class(
            fc, padj, p_cutoff=p_cutoff, effect_cutoff=effect_cutoff,
        )
        for fc, padj in zip(table['effect'].tolist(), table['p_adj'].tolist())
    ]
    table['significant'] = table['sig_class'] == _VOLCANO_CLASS_BOTH
    table = table.assign(_abs_fc=table['effect'].abs())
    table = table.sort_values(
        ['significant', 'neg_log10_p_adj', '_abs_fc'],
        ascending=[False, False, False],
    ).drop(columns=['_abs_fc'])
    return table.reset_index(drop=True), comparison


def draw_volcano_scatter(
    ax,
    table: pd.DataFrame,
    *,
    comparison_label: str = '',
    p_cutoff: float = _VOLCANO_DEFAULT_P_CUTOFF,
    effect_cutoff: float = _VOLCANO_DEFAULT_EFFECT_CUTOFF,
    font_size: int = 8,
    ns_color: Optional[str] = None,
    max_labels: int = _MAX_VOLCANO_LABELS,
) -> List[Any]:
    """Draw an EnhancedVolcano-style scatter on ``ax``. Returns legend handles."""
    if table is None or table.empty:
        ax.text(0.5, 0.5, 'No features available for volcano plot.', ha='center', va='center')
        ax.axis('off')
        return []

    x_col = 'effect' if 'effect' in table.columns else 'log2fc'
    x = table[x_col].to_numpy(dtype=float)
    y = table['neg_log10_p_adj'].to_numpy(dtype=float)
    if 'sig_class' in table.columns:
        classes = table['sig_class'].astype(str).to_numpy()
    else:
        classes = np.array([
            _volcano_significance_class(fc, padj, p_cutoff=p_cutoff, effect_cutoff=effect_cutoff)
            for fc, padj in zip(x, table['p_adj'].to_numpy(dtype=float))
        ], dtype=object)

    color_map = dict(_VOLCANO_CLASS_COLORS)
    if ns_color:
        color_map[_VOLCANO_CLASS_NS] = str(ns_color)

    handles = []
    draw_order = (
        _VOLCANO_CLASS_NS,
        _VOLCANO_CLASS_EFFECT,
        _VOLCANO_CLASS_PADJ,
        _VOLCANO_CLASS_BOTH,
    )
    for cls in draw_order:
        mask = classes == cls
        if not np.any(mask):
            continue
        size = 46 if cls == _VOLCANO_CLASS_BOTH else 30
        alpha = 0.9 if cls == _VOLCANO_CLASS_BOTH else 0.65
        handle = ax.scatter(
            x[mask],
            y[mask],
            s=size,
            c=color_map[cls],
            alpha=alpha,
            edgecolors='white' if cls == _VOLCANO_CLASS_BOTH else 'none',
            linewidths=0.35 if cls == _VOLCANO_CLASS_BOTH else 0.0,
            label=_VOLCANO_CLASS_LABELS[cls],
            zorder=2 if cls != _VOLCANO_CLASS_BOTH else 3,
        )
        handles.append(handle)

    y_thr = -np.log10(max(float(p_cutoff), 1e-300))
    ax.axhline(y_thr, color='#636e72', linestyle='--', linewidth=1.0, alpha=0.85)
    ax.axvline(float(effect_cutoff), color='#636e72', linestyle='--', linewidth=1.0, alpha=0.85)
    ax.axvline(-float(effect_cutoff), color='#636e72', linestyle='--', linewidth=1.0, alpha=0.85)

    # Label top dual-significant features (red points).
    both_mask = classes == _VOLCANO_CLASS_BOTH
    if np.any(both_mask) and int(max_labels) > 0:
        label_df = table.loc[both_mask].copy()
        label_df = label_df.assign(
            _rank=label_df['neg_log10_p_adj'] * (1.0 + label_df[x_col].abs()),
        ).sort_values('_rank', ascending=False).head(max(0, int(max_labels)))
        for _, row in label_df.iterrows():
            ax.annotate(
                str(row['feature']),
                (float(row[x_col]), float(row['neg_log10_p_adj'])),
                textcoords='offset points',
                xytext=(4, 4),
                fontsize=max(5, int(font_size) - 1),
                color='#2d3436',
                fontstyle='italic',
            )

    ax.set_xlabel("Effect size (Cohen's d)", fontsize=font_size)
    ax.set_ylabel(r'$-$Log$_{10}$ p_adj', fontsize=font_size)
    title = comparison_label.strip() if comparison_label else 'Volcano plot'
    ax.set_title(title, fontsize=font_size + 1)
    ax.grid(True, alpha=0.2)
    return handles


def transformed_features_dataframe(
    fitted_pipeline,
    X_source: pd.DataFrame,
    X_transformed=None,
) -> pd.DataFrame:
    """Pipeline-transformed features as a DataFrame with human-readable column names.

    Pass ``X_transformed`` when the preprocess transform was already computed to
    avoid running ``fitted_pipeline[:-1].transform`` again.
    """
    if X_transformed is None:
        try:
            X_transformed = fitted_pipeline[:-1].transform(X_source)
        except Exception:
            X_transformed = X_source
    if isinstance(X_transformed, pd.DataFrame):
        df = X_transformed.select_dtypes(include=[np.number]).copy()
        if not df.empty:
            return df
    feature_names = None
    if fitted_pipeline is not None:
        dr_step = fitted_pipeline.named_steps.get('dimensionality_reduction')
        fs_step = fitted_pipeline.named_steps.get('feature_selection')
        if dr_step is not None:
            feature_names = getattr(dr_step, '_output_columns', None)
        if not feature_names and fs_step is not None:
            feature_names = getattr(fs_step, '_output_columns', None)
    return _feature_frame(X_transformed, feature_names=feature_names)


def _parallel_coordinates_label_rotation(feature_cols: Sequence[str]) -> float:
    max_len = max((len(str(c)) for c in feature_cols), default=0)
    if max_len > 18:
        return 90.0
    if max_len > 10:
        return 60.0
    return 45.0


def _parallel_coordinates_bottom_margin(
    feature_cols: Sequence[str],
    font_size: int,
    rotation: float,
) -> float:
    if not feature_cols:
        return 0.14
    max_len = max(len(str(c)) for c in feature_cols)
    char_factor = 0.0075 if rotation >= 80 else 0.0055
    base = 0.12 + char_factor * min(max_len, 48) + 0.01 * max(0, font_size - 6)
    if rotation >= 80:
        base += 0.04
    return min(0.48, base)


def apply_parallel_coordinates_xlabels(ax, feature_cols: Sequence[str], font_size: int) -> float:
    """Apply readable feature names on the x-axis; return bottom margin fraction."""
    labels = [str(c) for c in feature_cols]
    tick_fs = max(6, font_size)
    rotation = _parallel_coordinates_label_rotation(labels)
    ha = 'center' if rotation >= 80 else 'right'
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        labels,
        rotation=rotation,
        ha=ha,
        va='top',
        fontsize=tick_fs,
    )
    return _parallel_coordinates_bottom_margin(labels, tick_fs, rotation)


def _heatmap_figsize(n_cols: int, n_rows: int) -> Tuple[float, float]:
    """Figure size for cluster-profile heatmaps with safe upper bounds."""
    width = min(max(8.0, n_cols * 0.35), _MAX_FIGSIZE_INCHES)
    height = min(max(4.0, n_rows * 0.6), _MAX_FIGSIZE_INCHES)
    return (width, height)


def _weighted_profile_aggregate(
    profiles: pd.DataFrame,
    *,
    cluster_label: str,
    cluster_id: int = -2,
) -> Dict[str, Any]:
    """Build one summary row from many small clusters (for Birch subclusters, etc.)."""
    row: Dict[str, Any] = {
        'cluster': cluster_label,
        'cluster_id': cluster_id,
    }
    if 'count' in profiles.columns:
        row['count'] = int(profiles['count'].sum())
    if 'percentage' in profiles.columns:
        row['percentage'] = float(profiles['percentage'].sum())
    weights = (
        profiles['count'].astype(float).to_numpy()
        if 'count' in profiles.columns
        else None
    )
    for col in profiles.columns:
        if col.endswith((' | mean', ' | delta_vs_global', ' | z_vs_global')):
            values = profiles[col].astype(float).to_numpy()
            if weights is not None and weights.sum() > 0:
                row[col] = float(np.average(values, weights=weights))
            else:
                row[col] = float(np.nanmean(values))
    return row


PROFILE_HEATMAP_COLORBAR_LABEL = 'Cluster mean vs overall (SD units)'
_PROFILE_HEATMAP_Z_LIMIT = 3.0
_PROFILE_HEATMAP_MAX_ANNOTATED_CELLS = 150


def profile_heatmap_values(profiles: pd.DataFrame, mean_cols) -> Tuple[np.ndarray, np.ndarray]:
    """``(z, raw)`` matrices for the cluster-profile heatmap: colour by each cluster's
    mean relative to the overall mean in overall-SD units (comparable across feature
    units), annotate with the raw means. Profiles exported before the z column existed
    are standardized per feature across the cluster means."""
    raw = profiles[mean_cols].to_numpy(dtype=float)
    z_cols = [c.replace(' | mean', ' | z_vs_global') for c in mean_cols]
    if all(c in profiles.columns for c in z_cols):
        z = profiles[z_cols].to_numpy(dtype=float)
    else:
        with np.errstate(all='ignore'):
            mu = np.nanmean(raw, axis=0)
            sd = np.nanstd(raw, axis=0)
        z = np.where(sd > 0, (raw - mu) / np.where(sd > 0, sd, 1.0), 0.0)
    return np.clip(np.nan_to_num(z, nan=0.0), -_PROFILE_HEATMAP_Z_LIMIT, _PROFILE_HEATMAP_Z_LIMIT), raw


def annotate_profile_heatmap(ax, raw: np.ndarray, font_size: int) -> None:
    """Write raw cluster means in the cells when the grid is small enough to read."""
    if raw.size == 0 or raw.size > _PROFILE_HEATMAP_MAX_ANNOTATED_CELLS:
        return
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            if np.isfinite(raw[i, j]):
                ax.text(j, i, f'{raw[i, j]:.3g}', ha='center', va='center', fontsize=font_size, color='#2d3436')


def limit_profiles_for_heatmap(
    profiles: pd.DataFrame,
    max_clusters: int = _MAX_HEATMAP_CLUSTERS,
) -> Tuple[pd.DataFrame, bool]:
    """
    Reduce very large cluster counts for readable heatmaps.

    Birch with n_clusters=None can yield thousands of CF subclusters; plotting
    every row scales figure height without bound and exceeds image size limits.
    """
    if profiles is None or profiles.empty or len(profiles) <= max_clusters:
        return profiles, False

    df = profiles.copy()
    if 'count' in df.columns:
        df = df.sort_values('count', ascending=False)
    keep = max(2, int(max_clusters))
    top = df.head(keep - 1).copy()
    rest = df.iloc[keep - 1:]
    if rest.empty:
        return top, True
    other_row = _weighted_profile_aggregate(
        rest,
        cluster_label='Other (aggregated)',
        cluster_id=-2,
    )
    limited = pd.concat([top, pd.DataFrame([other_row])], ignore_index=True)
    print(
        f'[CLUSTERING] Profile heatmap truncated from {len(profiles)} to '
        f'{len(limited)} rows (top {keep - 1} clusters + aggregated remainder).',
    )
    return limited, True


def limit_cluster_size_bar_data(
    unique: np.ndarray,
    counts: np.ndarray,
    max_clusters: int = _MAX_BAR_CHART_CLUSTERS,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Keep the largest clusters for bar charts when label cardinality is huge."""
    if len(unique) <= max_clusters:
        return unique, counts, False
    order = np.argsort(counts)[::-1]
    keep = max(2, int(max_clusters))
    top_idx = order[: keep - 1]
    rest_idx = order[keep - 1:]
    top_unique = unique[top_idx]
    top_counts = counts[top_idx]
    other_count = int(counts[rest_idx].sum())
    merged_unique = np.append(top_unique, np.array(['Other (aggregated)'], dtype=object))
    merged_counts = np.append(top_counts, other_count)
    print(
        f'[CLUSTERING] Cluster-size chart truncated from {len(unique)} to '
        f'{len(merged_unique)} bars.',
    )
    return merged_unique, merged_counts, True


def compare_snapshot_figsize(category: str, n_features: int = 6) -> Tuple[float, float]:
    """Off-screen figure size for side-by-side clustering plot snapshots."""
    category = (category or '').strip().lower()
    if category == 'parallel_coordinates':
        width = max(9.0, min(16.0, max(n_features, 1) * 1.55))
        return (width, 6.5)
    if category == 'silhouette_knife':
        return (7.0, 5.5)
    if category == 'cluster_sizes':
        # Extra height for optional pie panel (<= 12 clusters).
        return (5.0, 6.2)
    return (5.0, 4.0)


def compare_display_figsize(n_panels: int) -> Tuple[float, float]:
    """On-screen size for one Compare popup row (fits the 1200x800 dialog).

    Parallel-coordinates snapshots are much wider than other plots. Using
    that inch size for the Qt canvas overflows the popup. Keep display
    figures at this size and scale snapshots into the panels.
    """
    n_panels = max(1, min(2, int(n_panels or 1)))
    if n_panels > 1:
        return (10.2, 5.0)
    return (6.5, 4.9)


def _subsample_indices(n_rows: int, max_rows: int, random_state: int) -> np.ndarray:
    if n_rows <= max_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n_rows, size=max_rows, replace=False))


def _matrix_fingerprint(X_arr: np.ndarray) -> tuple:
    """Cheap stable key so live redraws can reuse a finished embedding."""
    x = np.asarray(X_arr, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return (x.shape, 0.0, 0.0)
    step = max(1, n // 128)
    sample = x.ravel()[::step]
    # Rounded so the same matrix read back from CSV (last-digit differences) keeps
    # the same key as at search time.
    return (
        x.shape,
        float(f'{float(np.nansum(sample)):.10g}'),
        float(f'{float(np.nanmax(np.abs(sample))):.10g}'),
    )


def _manifold_cache_get(key: tuple) -> Optional[np.ndarray]:
    cached = _manifold_embedding_cache.get(key)
    return None if cached is None else np.asarray(cached)


def _manifold_cache_put(key: tuple, coords: np.ndarray) -> None:
    if len(_manifold_embedding_cache) >= _MANIFOLD_CACHE_LIMIT:
        _manifold_embedding_cache.pop(next(iter(_manifold_embedding_cache)))
    _manifold_embedding_cache[key] = np.asarray(coords)


def _prepare_manifold_features(X_arr: np.ndarray, random_state: int) -> np.ndarray:
    """PCA-reduce high-D matrices before t-SNE/UMAP (dominant cost is pairwise work)."""
    x = np.asarray(X_arr, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 2:
        return x
    max_comp = min(_MAX_MANIFOLD_PCA_DIM, x.shape[0] - 1, x.shape[1])
    if x.shape[1] > max_comp and max_comp >= 2:
        return PCA(n_components=max_comp, random_state=random_state).fit_transform(x)
    return x


def _fit_tsne_embedding(X_arr: np.ndarray, random_state: int) -> Optional[np.ndarray]:
    """2D t-SNE with PCA pre-reduction, Barnes-Hut, and a viz-oriented iteration cap."""
    x = np.asarray(X_arr, dtype=np.float64)
    if x.shape[0] < 5:
        return None
    cache_key = ('tsne', int(random_state), _matrix_fingerprint(x))
    cached = _manifold_cache_get(cache_key)
    if cached is not None:
        return cached
    x_prep = _prepare_manifold_features(x, random_state)
    perplexity = min(30, max(5, x_prep.shape[0] // 4))
    kwargs = {
        'n_components': 2,
        'random_state': random_state,
        'perplexity': perplexity,
        'init': 'pca',
        'learning_rate': 'auto',
        'method': 'barnes_hut',
    }
    try:
        try:
            coords = TSNE(max_iter=_TSNE_MAX_ITER, **kwargs).fit_transform(x_prep)
        except TypeError:
            coords = TSNE(n_iter=_TSNE_MAX_ITER, **kwargs).fit_transform(x_prep)
    except Exception:
        return None
    _manifold_cache_put(cache_key, coords)
    return coords


def _umap_embedding(X_arr: np.ndarray, random_state: int) -> Optional[np.ndarray]:
    try:
        from umap import UMAP
    except ImportError:
        return None
    x = np.asarray(X_arr, dtype=np.float64)
    if x.shape[0] < 5:
        return None
    cache_key = ('umap', int(random_state), _matrix_fingerprint(x))
    cached = _manifold_cache_get(cache_key)
    if cached is not None:
        return cached
    x_prep = _prepare_manifold_features(x, random_state)
    n_neighbors = min(15, max(2, x_prep.shape[0] - 1))
    umap_kwargs = {
        'n_components': 2,
        'random_state': random_state,
        'n_neighbors': n_neighbors,
        'min_dist': 0.1,
        'init': 'pca',
        'n_epochs': _UMAP_N_EPOCHS,
        'metric': 'euclidean',
        'verbose': False,
    }
    try:
        try:
            reducer = UMAP(**umap_kwargs)
        except TypeError:
            umap_kwargs.pop('n_epochs', None)
            umap_kwargs.pop('init', None)
            reducer = UMAP(**umap_kwargs)
        coords = reducer.fit_transform(x_prep)
    except Exception:
        return None
    _manifold_cache_put(cache_key, coords)
    return coords


# t-SNE / UMAP embeddings depend only on X_transformed (impute, scale, FS, DR),
# not on the clustering model. A sweep over each method's main knob is
# precomputed once per unique transformed matrix at search time and cached to
# disk, keyed by `preprocessing_cache_key` (method names + matrix fingerprint)
# so the GUI's override slider is instant instead of re-running t-SNE/UMAP on
# every drag.
_TSNE_PERPLEXITY_SWEEP_CANDIDATES = (5, 10, 15, 20, 30, 40, 50)
_UMAP_N_NEIGHBORS_SWEEP_CANDIDATES = (5, 10, 15, 20, 30, 50, 100)


def tsne_perplexity_sweep_values(n_samples: int) -> List[int]:
    """Perplexity candidates valid for a dataset of this (subsampled) size."""
    n = max(0, int(n_samples or 0))
    if n < 10:
        return []
    hi = max(5, min(n - 1, (n - 1) // 3))
    values = sorted({v for v in _TSNE_PERPLEXITY_SWEEP_CANDIDATES if 5 <= v <= hi})
    return values or [min(30, max(5, n // 4))]


def umap_n_neighbors_sweep_values(n_samples: int) -> List[int]:
    """n_neighbors candidates valid for a dataset of this (subsampled) size."""
    n = max(0, int(n_samples or 0))
    if n < 6:
        return []
    hi = max(2, n - 1)
    values = sorted({v for v in _UMAP_N_NEIGHBORS_SWEEP_CANDIDATES if 2 <= v <= hi})
    return values or [min(15, max(2, n - 1))]


def compute_tsne_perplexity_sweep(X_arr: np.ndarray, random_state: int) -> Dict[int, np.ndarray]:
    """2D t-SNE coordinates for every candidate perplexity value."""
    x = np.asarray(X_arr, dtype=np.float64)
    if x.shape[0] < 10:
        return {}
    x_prep = _prepare_manifold_features(x, random_state)
    sweep: Dict[int, np.ndarray] = {}
    for perplexity in tsne_perplexity_sweep_values(x.shape[0]):
        kwargs = {
            'n_components': 2, 'random_state': random_state, 'perplexity': perplexity,
            'init': 'pca', 'learning_rate': 'auto', 'method': 'barnes_hut',
        }
        try:
            try:
                coords = TSNE(max_iter=_TSNE_MAX_ITER, **kwargs).fit_transform(x_prep)
            except TypeError:
                coords = TSNE(n_iter=_TSNE_MAX_ITER, **kwargs).fit_transform(x_prep)
        except Exception:
            continue
        sweep[perplexity] = coords
    return sweep


def compute_umap_n_neighbors_sweep(X_arr: np.ndarray, random_state: int) -> Dict[int, np.ndarray]:
    """2D UMAP coordinates for every candidate n_neighbors value."""
    try:
        from umap import UMAP
    except ImportError:
        return {}
    x = np.asarray(X_arr, dtype=np.float64)
    if x.shape[0] < 6:
        return {}
    x_prep = _prepare_manifold_features(x, random_state)
    sweep: Dict[int, np.ndarray] = {}
    for n_neighbors in umap_n_neighbors_sweep_values(x.shape[0]):
        umap_kwargs = {
            'n_components': 2, 'random_state': random_state, 'n_neighbors': n_neighbors,
            'min_dist': 0.1, 'init': 'pca', 'n_epochs': _UMAP_N_EPOCHS,
            'metric': 'euclidean', 'verbose': False,
        }
        try:
            try:
                reducer = UMAP(**umap_kwargs)
            except TypeError:
                umap_kwargs.pop('n_epochs', None)
                umap_kwargs.pop('init', None)
                reducer = UMAP(**umap_kwargs)
            coords = reducer.fit_transform(x_prep)
        except Exception:
            continue
        sweep[n_neighbors] = coords
    return sweep


def preprocessing_cache_key(
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
    X_transformed=None,
) -> str:
    """Stable id for the preprocessing that determines X_transformed.

    Method names alone are not enough: the same imputer/scaler/FS/DR names can
    still produce different matrices when search tunes their hyperparameters
    (e.g. KNN ``n_neighbors``). Pass ``X_transformed`` so those variants do not
    share one t-SNE/UMAP sweep file.
    """
    parts = [
        str(imputation or 'None'),
        str(scaling_method or 'None'),
        str(feature_selection or 'None'),
        str(dimensionality_reduction or 'None'),
    ]
    if X_transformed is not None:
        parts.append(repr(_matrix_fingerprint(np.asarray(X_transformed))))
    raw = '|'.join(parts)
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]


def manifold_cache_dir(output_folder: str) -> str:
    return os.path.join(output_folder or '', 'manifold_cache')


def manifold_sweep_cache_path(output_folder: str, cache_key: str, method: str) -> str:
    return os.path.join(manifold_cache_dir(output_folder), f'{cache_key}_{method}.npz')


def save_manifold_sweep(path: str, sweep: Dict[int, np.ndarray], sample_idx: np.ndarray) -> None:
    """Persist a precomputed t-SNE/UMAP sweep next to a search run's outputs.

    Writes to a temp file then renames, since several combos sharing the same
    preprocessing may race to populate the same cache entry during search.
    """
    if not sweep:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arrays = {str(k): np.asarray(v) for k, v in sweep.items()}
        arrays['_sample_idx'] = np.asarray(sample_idx)
        tmp_path = f'{path}.{os.getpid()}.tmp.npz'
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, path)
    except Exception:
        pass


def load_manifold_sweep(path: str) -> Optional[Tuple[Dict[int, np.ndarray], np.ndarray]]:
    """Load a precomputed t-SNE/UMAP sweep saved by ``save_manifold_sweep``."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with np.load(path) as data:
            sample_idx = data['_sample_idx']
            sweep = {int(k): data[k] for k in data.files if k != '_sample_idx'}
        if not sweep:
            return None
        return sweep, sample_idx
    except Exception:
        return None


def prepare_silhouette_samples(X, labels: Sequence[int]):
    """
    Compute silhouette_samples once for valid (non-noise) points.

    Returns ``(X_use, labels_use, sample_values)`` or ``None`` when silhouette
    cannot be computed.
    """
    X_arr = _as_2d_array(X)
    labels_arr = _labels_array(labels)
    mask = _valid_cluster_mask(labels_arr)
    if mask.sum() < 3 or len(np.unique(labels_arr[mask])) < 2:
        return None
    X_use = X_arr[mask]
    labels_use = labels_arr[mask]
    try:
        sample_values = silhouette_samples(X_use, labels_use)
    except Exception:
        return None
    return X_use, labels_use, np.asarray(sample_values, dtype=float)


def _resolve_silhouette_data(X, labels: Sequence[int], silhouette_data=None):
    if silhouette_data is not None:
        return silhouette_data
    return prepare_silhouette_samples(X, labels)


class ClusteringPlots:
    def __init__(self):
        self.figsize = (8, 6)

    def plot_pca_scatter(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        X_arr = _as_2d_array(X)
        if X_arr.shape[0] < 2 or X_arr.shape[1] < 1:
            return None
        n_components = min(2, X_arr.shape[1], X_arr.shape[0])
        coords = PCA(n_components=n_components, random_state=DEFAULT_RANDOM_STATE).fit_transform(X_arr)
        if coords.shape[1] == 1:
            coords = np.column_stack([coords[:, 0], np.zeros(len(coords))])

        labels_arr = _labels_array(labels)
        fig, ax = plt.subplots(figsize=self.figsize)
        _scatter_embedding_by_cluster(ax, coords[:, 0], coords[:, 1], labels_arr)
        ax.set_title(title, fontsize=_SAVED_PLOT_TITLE_FONTSIZE)
        ax.set_xlabel('PC1', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.set_ylabel('PC2', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.tick_params(labelsize=_SAVED_PLOT_TICK_FONTSIZE)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'pca_cluster_scatter', file_tag)

    def plot_tsne_scatter(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        X_arr = _as_2d_array(X)
        if X_arr.shape[0] < 5:
            return None
        idx = _subsample_indices(X_arr.shape[0], _MAX_MANIFOLD_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
        X_use = X_arr[idx]
        labels_use = _labels_array(labels)[idx]
        coords = _fit_tsne_embedding(X_use, DEFAULT_RANDOM_STATE)
        if coords is None:
            return None
        fig, ax = plt.subplots(figsize=self.figsize)
        _scatter_embedding_by_cluster(ax, coords[:, 0], coords[:, 1], labels_use)
        ax.set_title(title, fontsize=_SAVED_PLOT_TITLE_FONTSIZE)
        ax.set_xlabel('t-SNE 1', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.set_ylabel('t-SNE 2', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.tick_params(labelsize=_SAVED_PLOT_TICK_FONTSIZE)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'tsne_cluster_scatter', file_tag)

    def plot_umap_scatter(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        X_arr = _as_2d_array(X)
        if X_arr.shape[0] < 5:
            return None
        idx = _subsample_indices(X_arr.shape[0], _MAX_MANIFOLD_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
        X_use = X_arr[idx]
        labels_use = _labels_array(labels)[idx]
        coords = _umap_embedding(X_use, DEFAULT_RANDOM_STATE)
        if coords is None:
            print('[CLUSTERING] UMAP plot skipped (install umap-learn to enable).')
            return None
        fig, ax = plt.subplots(figsize=self.figsize)
        _scatter_embedding_by_cluster(ax, coords[:, 0], coords[:, 1], labels_use)
        ax.set_title(title, fontsize=_SAVED_PLOT_TITLE_FONTSIZE)
        ax.set_xlabel('UMAP 1', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.set_ylabel('UMAP 2', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.tick_params(labelsize=_SAVED_PLOT_TICK_FONTSIZE)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'umap_cluster_scatter', file_tag)

    def plot_elbow(
        self,
        X,
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        k_values: Optional[Sequence[int]] = None,
        partition_scores: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        valid_ks, inertias = _partition_curve_from_bundle(
            partition_scores, 'inertia', X, k_values=k_values,
        )
        if len(valid_ks) < 2:
            return None
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(valid_ks, inertias, marker='o', color='#6c5ce7', linewidth=2)
        ax.set_title(title)
        ax.set_xlabel('Number of clusters (k)')
        ax.set_ylabel('Inertia (within-cluster SSE)')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'elbow_plot', file_tag)

    def plot_calinski_harabasz(
        self,
        X,
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        k_values: Optional[Sequence[int]] = None,
        partition_scores: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Calinski-Harabasz index vs k (higher is better)."""
        valid_ks, scores = _partition_curve_from_bundle(
            partition_scores, 'calinski_harabasz', X, k_values=k_values,
        )
        if len(valid_ks) < 2:
            return None
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(valid_ks, scores, marker='o', color='#00b894', linewidth=2)
        ax.set_title(title)
        ax.set_xlabel('Number of clusters (k)')
        ax.set_ylabel('Calinski–Harabasz Index')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'calinski_harabasz_plot', file_tag)

    def plot_davies_bouldin(
        self,
        X,
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        k_values: Optional[Sequence[int]] = None,
        partition_scores: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Davies-Bouldin index vs k (lower is better)."""
        valid_ks, scores = _partition_curve_from_bundle(
            partition_scores, 'davies_bouldin', X, k_values=k_values,
        )
        if len(valid_ks) < 2:
            return None
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(valid_ks, scores, marker='o', color='#e17055', linewidth=2)
        ax.set_title(title)
        ax.set_xlabel('Number of clusters (k)')
        ax.set_ylabel('Davies–Bouldin Index')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'davies_bouldin_plot', file_tag)

    def plot_k_distance(
        self,
        X,
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        min_samples: int = 5,
    ) -> Optional[str]:
        X_arr = _as_2d_array(X)
        if X_arr.shape[0] < min_samples + 1:
            return None
        k = max(2, int(min_samples))
        nn = NearestNeighbors(n_neighbors=k)
        nn.fit(X_arr)
        distances, _ = nn.kneighbors(X_arr)
        k_distances = np.sort(distances[:, -1])
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(np.arange(len(k_distances)), k_distances, color='#0984e3', linewidth=1.2)
        ax.set_title(f'{title} (k={k})')
        ax.set_xlabel('Points sorted by distance')
        ax.set_ylabel(f'{k}-NN distance')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'kdistance_graph', file_tag)

    def plot_cluster_sizes(
        self,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        labels_arr = _labels_array(labels)
        unique, counts = np.unique(labels_arr, return_counts=True)
        unique, counts, truncated = limit_cluster_size_bar_data(unique, counts)
        names = [format_cluster_display_name(u) for u in unique]
        if truncated:
            title = f'{title} (top clusters shown)'
        colors = []
        for index, cluster_id in enumerate(unique):
            if isinstance(cluster_id, str) and 'other' in str(cluster_id).lower():
                colors.append('#b2bec3')
            else:
                colors.append(_cluster_scatter_color(cluster_id, index))
        # Pie when 2-10 clusters (covers typical K-Means and denser DBSCAN solutions).
        show_pie = 1 < len(names) <= 10
        if show_pie:
            fig, (ax_bar, ax_pie) = plt.subplots(
                2,
                1,
                figsize=(self.figsize[0], max(self.figsize[1] + 2.2, 7.0)),
                gridspec_kw={'height_ratios': [1.15, 1.0]},
            )
        else:
            fig, ax_bar = plt.subplots(figsize=self.figsize)
            ax_pie = None

        ax_bar.bar(names, counts, color=colors, edgecolor='white', linewidth=0.7)
        ax_bar.set_title(title, fontsize=_SAVED_PLOT_TITLE_FONTSIZE)
        ax_bar.set_xlabel('Cluster', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax_bar.set_ylabel('Count', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax_bar.tick_params(axis='x', rotation=90, labelsize=_SAVED_PLOT_TICK_FONTSIZE)
        ax_bar.tick_params(axis='y', labelsize=_SAVED_PLOT_TICK_FONTSIZE)
        ax_bar.grid(True, alpha=0.24, axis='y', linestyle='--', linewidth=0.6)
        ax_bar.set_axisbelow(True)

        if show_pie and ax_pie is not None:
            counts_arr = np.asarray(counts, dtype=float)
            pie_counts = counts_arr if float(np.sum(counts_arr)) > 0 else np.ones_like(counts_arr)
            wedges, _texts, autotexts = ax_pie.pie(
                pie_counts,
                labels=None,
                colors=colors,
                autopct=lambda pct: f'{pct:.0f}%' if pct >= 5 else '',
                startangle=90,
                wedgeprops={'linewidth': 0.6, 'edgecolor': 'white'},
            )
            for text in autotexts:
                text.set_fontsize(_SAVED_PLOT_TICK_FONTSIZE)
            n_pie = len(names)
            legend_kwargs = {
                'title': 'Clusters',
                'fontsize': _SAVED_PLOT_TICK_FONTSIZE,
                'title_fontsize': _SAVED_PLOT_LABEL_FONTSIZE,
                'frameon': False,
                'borderaxespad': 0.0,
                'handletextpad': 0.5,
                'labelspacing': 0.45,
            }
            if n_pie <= 6:
                ax_pie.legend(
                    wedges,
                    names,
                    loc='center left',
                    bbox_to_anchor=(1.02, 0.5),
                    **legend_kwargs,
                )
                fig.tight_layout(rect=[0, 0.0, 0.88, 1])
            else:
                ax_pie.legend(
                    wedges,
                    names,
                    loc='upper center',
                    bbox_to_anchor=(0.5, -0.06),
                    ncol=min(4, n_pie),
                    columnspacing=1.1,
                    **legend_kwargs,
                )
                fig.tight_layout(rect=[0, 0.10, 1, 1])
        else:
            fig.tight_layout()
        return _save_fig(fig, output_dir, 'cluster_sizes', file_tag)

    def plot_silhouette(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        silhouette_data=None,
    ) -> Optional[str]:
        """Silhouette coefficient histogram (legacy name)."""
        return self.plot_silhouette_hist(
            X, labels, title, output_dir, file_tag, silhouette_data=silhouette_data,
        )

    def plot_silhouette_hist(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        silhouette_data=None,
    ) -> Optional[str]:
        data = _resolve_silhouette_data(X, labels, silhouette_data)
        if data is None:
            return None
        _X_use, _labels_use, sample_values = data
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.hist(sample_values, bins=20, color='#00b894', edgecolor='white')
        ax.axvline(sample_values.mean(), color='#d63031', linestyle='--', label='Mean')
        ax.set_title(title)
        ax.set_xlabel('Silhouette coefficient')
        ax.set_ylabel('Frequency')
        ax.legend()
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'silhouette_hist', file_tag)

    def plot_silhouette_knife(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        silhouette_data=None,
    ) -> Optional[str]:
        data = _resolve_silhouette_data(X, labels, silhouette_data)
        if data is None:
            return None
        _X_use, labels_use, sample_silhouette_values = data
        fig, ax = plt.subplots(figsize=(self.figsize[0], self.figsize[1] + 1))
        y_lower = 10
        unique_labels = sorted(np.unique(labels_use))
        cmap = plt.cm.tab20
        for cluster_id in unique_labels:
            cluster_sil = sample_silhouette_values[labels_use == cluster_id]
            cluster_sil.sort()
            size = cluster_sil.shape[0]
            y_upper = y_lower + size
            color = cmap(int(cluster_id) % 20)
            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                cluster_sil,
                facecolor=color,
                edgecolor=color,
                alpha=0.7,
            )
            y_lower = y_upper + 10
        ax.axvline(sample_silhouette_values.mean(), color='#d63031', linestyle='--', label='Mean')
        ax.set_title(title)
        ax.set_xlabel('Silhouette coefficient')
        ax.set_ylabel('Cluster label (sorted)')
        ax.set_yticks([])
        ax.legend(loc='best')
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'silhouette_knife', file_tag)

    def plot_cluster_profile_heatmap(
        self,
        profiles: pd.DataFrame,
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        mean_cols = [c for c in profiles.columns if c.endswith(' | mean')]
        if not mean_cols:
            return None
        profiles, truncated = limit_profiles_for_heatmap(profiles)
        if truncated:
            title = f'{title} (top clusters shown)'
        matrix, raw = profile_heatmap_values(profiles, mean_cols)
        row_labels = [format_cluster_display_name(c) for c in profiles['cluster']]
        col_labels = [c.replace(' | mean', '') for c in mean_cols]
        fig, ax = plt.subplots(figsize=_heatmap_figsize(len(col_labels), len(row_labels)))
        im = ax.imshow(
            matrix, aspect='auto', cmap='coolwarm',
            vmin=-_PROFILE_HEATMAP_Z_LIMIT, vmax=_PROFILE_HEATMAP_Z_LIMIT,
        )
        annotate_profile_heatmap(ax, raw, max(5, _SAVED_PLOT_TICK_FONTSIZE - 1))
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(
            col_labels,
            rotation=90,
            ha='right',
            va='top',
            fontsize=_SAVED_PLOT_TICK_FONTSIZE,
        )
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=_SAVED_PLOT_TICK_FONTSIZE)
        ax.set_xlabel('Features', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.set_ylabel('Clusters', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.set_title(title, fontsize=_SAVED_PLOT_TITLE_FONTSIZE)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(PROFILE_HEATMAP_COLORBAR_LABEL, fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'cluster_profile_heatmap', file_tag)

    def plot_parallel_coordinates(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        labels_arr = _labels_array(labels)
        df = _feature_frame(X, max_features=_MAX_FEATURES_PARALLEL, labels=labels_arr)
        if df.empty or labels_arr.size != len(df):
            return None
        plot_df = df.copy()
        plot_df['cluster'] = [format_cluster_display_name(lab) for lab in labels_arr]
        cluster_means = plot_df.groupby('cluster', as_index=False).mean(numeric_only=True)
        if cluster_means.empty or cluster_means.shape[0] < 1:
            return None
        feature_cols = [c for c in cluster_means.columns if c != 'cluster']
        if not feature_cols:
            return None
        from pandas.plotting import parallel_coordinates
        fig, ax = plt.subplots(figsize=(max(9, len(feature_cols) * 1.55), 6.5))
        parallel_coordinates(
            cluster_means,
            'cluster',
            ax=ax,
            colormap=plt.cm.tab20,
        )
        ax.set_title(title, fontsize=_SAVED_PLOT_TITLE_FONTSIZE)
        ax.set_xlabel('Features', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        ax.set_ylabel('Mean feature value', fontsize=_SAVED_PLOT_LABEL_FONTSIZE)
        bottom = apply_parallel_coordinates_xlabels(ax, feature_cols, _SAVED_PLOT_TICK_FONTSIZE)
        ax.tick_params(axis='y', labelsize=_SAVED_PLOT_TICK_FONTSIZE)
        ax.grid(True, alpha=0.25)
        ax.legend(loc='upper right', fontsize=_SAVED_PLOT_TICK_FONTSIZE)
        fig.subplots_adjust(bottom=bottom, top=0.88, left=0.08, right=0.96)
        return _save_fig(fig, output_dir, 'parallel_coordinates', file_tag)

    def plot_feature_boxplot(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        labels_arr = _labels_array(labels)
        df = _feature_frame(X, max_features=_MAX_FEATURES_DISTRIBUTION, labels=labels_arr)
        if df.empty or labels_arr.size != len(df):
            return None
        idx = _subsample_indices(len(df), _MAX_FEATURE_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
        plot_df = df.iloc[idx].copy()
        plot_df['_cluster'] = [format_cluster_display_name(lab) for lab in labels_arr[idx]]
        cluster_order = sorted(plot_df['_cluster'].unique())
        n_features = plot_df.shape[1] - 1
        ncols = max(1, (n_features + 1) // 2)
        fig, axes = plt.subplots(
            nrows=2,
            ncols=ncols,
            figsize=(max(8, n_features * 2.2), 7),
            squeeze=False,
        )
        feature_cols = [c for c in plot_df.columns if c != '_cluster']
        for i, col in enumerate(feature_cols):
            ax = axes[i // ncols][i % ncols]
            groups = [
                plot_df.loc[plot_df['_cluster'] == name, col].values
                for name in cluster_order
            ]
            ax.boxplot(groups, labels=cluster_order, showfliers=False)
            ax.set_xlabel('Cluster', fontsize=8)
            ax.set_ylabel(str(col), fontsize=8)
            ax.tick_params(axis='x', rotation=90, labelsize=7)
        for j in range(len(feature_cols), axes.size):
            axes[j // ncols][j % ncols].axis('off')
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'feature_boxplot', file_tag)

    def plot_feature_violin(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        labels_arr = _labels_array(labels)
        df = _feature_frame(X, max_features=_MAX_FEATURES_DISTRIBUTION, labels=labels_arr)
        if df.empty or labels_arr.size != len(df):
            return None
        idx = _subsample_indices(len(df), _MAX_FEATURE_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
        plot_df = df.iloc[idx].copy()
        plot_df['_cluster'] = [format_cluster_display_name(lab) for lab in labels_arr[idx]]
        cluster_order = sorted(plot_df['_cluster'].unique())
        n_features = plot_df.shape[1] - 1
        ncols = max(1, (n_features + 1) // 2)
        fig, axes = plt.subplots(
            nrows=2,
            ncols=ncols,
            figsize=(max(8, n_features * 2.2), 7),
            squeeze=False,
        )
        feature_cols = [c for c in plot_df.columns if c != '_cluster']
        for i, col in enumerate(feature_cols):
            ax = axes[i // ncols][i % ncols]
            groups = [
                plot_df.loc[plot_df['_cluster'] == name, col].values
                for name in cluster_order
            ]
            parts = ax.violinplot(groups, showmeans=True, showmedians=True)
            for body in parts['bodies']:
                body.set_facecolor('#74b9ff')
                body.set_alpha(0.7)
            ax.set_xticks(np.arange(1, len(cluster_order) + 1))
            ax.set_xticklabels(cluster_order, rotation=90, fontsize=7)
            ax.set_xlabel('Cluster', fontsize=8)
            ax.set_ylabel(str(col), fontsize=8)
        for j in range(len(feature_cols), axes.size):
            axes[j // ncols][j % ncols].axis('off')
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'feature_violin', file_tag)

    def plot_volcano(
        self,
        X,
        labels: Sequence[int],
        title: str,
        output_dir: str,
        file_tag: Optional[str] = None,
        *,
        group_a: Any = 'C1',
        group_b: Any = None,
        mode: str = 'one_vs_rest',
        p_cutoff: float = _VOLCANO_DEFAULT_P_CUTOFF,
        effect_cutoff: float = _VOLCANO_DEFAULT_EFFECT_CUTOFF,
    ) -> Optional[str]:
        table, comparison = compute_cluster_volcano_table(
            X,
            labels,
            group_a=group_a,
            group_b=group_b,
            mode=mode,
            p_cutoff=p_cutoff,
            effect_cutoff=effect_cutoff,
        )
        if table is None or table.empty:
            return None
        fig, ax = plt.subplots(figsize=self.figsize)
        handles = draw_volcano_scatter(
            ax,
            table,
            comparison_label=comparison,
            p_cutoff=p_cutoff,
            effect_cutoff=effect_cutoff,
            font_size=_SAVED_PLOT_LABEL_FONTSIZE,
        )
        if title:
            ax.set_title(title, fontsize=_SAVED_PLOT_TITLE_FONTSIZE)
        if handles:
            ax.legend(loc='best', fontsize=_SAVED_PLOT_TICK_FONTSIZE)
        ax.tick_params(labelsize=_SAVED_PLOT_TICK_FONTSIZE)
        fig.tight_layout()
        return _save_fig(fig, output_dir, 'volcano_plot', file_tag)


def extract_min_samples_from_params(
    params: Optional[Dict[str, Any]],
    default: Optional[int] = 5,
) -> Optional[int]:
    """min_samples from a result's params; ``default`` may be None to mean
    "leave unset" (HDBSCAN then resolves it to min_cluster_size)."""
    if not params:
        return default
    for key in ('clustering_model__min_samples', 'min_samples'):
        if key in params and params[key] is not None:
            try:
                return max(2, int(params[key]))
            except (TypeError, ValueError):
                pass
    return default


def extract_float_param(
    params: Optional[Dict[str, Any]],
    *keys: str,
    default: Optional[float] = None,
) -> Optional[float]:
    if not params:
        return default
    for key in keys:
        if key in params and params[key] is not None:
            try:
                return float(params[key])
            except (TypeError, ValueError):
                pass
        prefixed = f'clustering_model__{key}'
        if prefixed in params and params[prefixed] is not None:
            try:
                return float(params[prefixed])
            except (TypeError, ValueError):
                pass
    return default


def extract_str_param(
    params: Optional[Dict[str, Any]],
    *keys: str,
    default: str = '',
) -> str:
    if not params:
        return default
    for key in keys:
        for candidate in (key, f'clustering_model__{key}'):
            if candidate in params and params[candidate] is not None:
                text = str(params[candidate]).strip()
                if text:
                    return text
    return default
