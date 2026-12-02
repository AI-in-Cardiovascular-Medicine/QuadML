# -*- coding: utf-8 -*-
"""
Internal (unsupervised) clustering metrics for search ranking, Final_Results
and interpretability; there is no ground-truth label.

compute_internal_metrics() is the entry point. Silhouette, Calinski-Harabasz
and Davies-Bouldin ignore noise (label -1) and are NaN when k < 2 or a cluster
has too few points. Cluster counts and size balance are always included; model
extras are Dunn (partition-style), K-Means inertia, GMM BIC/AIC/log-likelihood
and DBSCAN/OPTICS core/border/noise counts. Search selection uses silhouette.
build_cluster_profiles() writes per-cluster means vs global for exports.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
    pairwise_distances,
    pairwise_distances_chunked,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture


# Models that get Dunn Index (partition-style geometry).
_PARTITION_DUNN_MODELS: Set[str] = {
    'K-Means',
    'Agglomerative Clustering',
    'Genie',
    'Gaussian Mixture Model',
    'Spectral Clustering',
    'Birch',
}

_DENSITY_ROLE_MODELS: Set[str] = {'DBSCAN', 'OPTICS', 'HDBSCAN'}


def _as_2d_array(X) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def _valid_cluster_mask(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    return labels >= 0


def count_clusters(labels: Sequence[int]) -> int:
    labels = np.asarray(labels).ravel()
    valid = labels[labels >= 0]
    if valid.size == 0:
        return 0
    return int(len(np.unique(valid)))


def noise_fraction(labels: Sequence[int]) -> float:
    labels = np.asarray(labels).ravel()
    if labels.size == 0:
        return float('nan')
    return float(np.mean(labels < 0))


def cluster_size_summary(labels: Sequence[int]) -> Dict[str, Any]:
    """
    Cluster count/size stats plus balance/imbalance.

    Balance = min_size / max_size (1 = equal sizes).
    Imbalance = max_size / min_size (1 = equal sizes; higher = more uneven).
    """
    labels = np.asarray(labels).ravel()
    valid = labels[labels >= 0]
    noise_frac = noise_fraction(labels)
    if valid.size == 0:
        return {
            'n_clusters': 0,
            'min_cluster_size': 0,
            'max_cluster_size': 0,
            'largest_cluster_fraction': float('nan'),
            'noise_fraction': noise_frac,
            'Cluster Size Balance': float('nan'),
            'Cluster Size Imbalance': float('nan'),
        }
    _, counts = np.unique(valid, return_counts=True)
    min_size = int(counts.min())
    max_size = int(counts.max())
    if min_size <= 0 or max_size <= 0:
        balance = float('nan')
        imbalance = float('nan')
    else:
        balance = float(min_size) / float(max_size)
        imbalance = float(max_size) / float(min_size)
    return {
        'n_clusters': int(len(counts)),
        'min_cluster_size': min_size,
        'max_cluster_size': max_size,
        # Share of all rows (noise included) in the largest cluster.
        'largest_cluster_fraction': float(max_size) / float(labels.size),
        'noise_fraction': noise_frac,
        'Cluster Size Balance': balance,
        'Cluster Size Imbalance': imbalance,
    }


def compute_silhouette_score(X, labels: Sequence[int]) -> float:
    """Silhouette only (for search selection). Returns NaN when not computable."""
    X_arr = _as_2d_array(X)
    labels_arr = np.asarray(labels).ravel()
    mask = _valid_cluster_mask(labels_arr)
    if mask.sum() < 3:
        return float('nan')
    X_use = X_arr[mask]
    labels_use = labels_arr[mask]
    n_clusters = count_clusters(labels_use)
    if n_clusters < 2 or n_clusters >= len(X_use):
        return float('nan')
    try:
        return float(silhouette_score(X_use, labels_use))
    except Exception:
        return float('nan')


def _iter_distance_chunks(X):
    """``(first_row, block)`` pieces of the Euclidean distance matrix of ``X``."""
    start = 0
    for block in pairwise_distances_chunked(X, metric='euclidean', working_memory=64):
        yield start, block
        start += block.shape[0]


def compute_dunn_index(X, labels: Sequence[int]) -> float:
    """
    Dunn Index = min inter-cluster distance / max intra-cluster diameter.

    Higher is better. Uses Euclidean distances. Returns NaN when undefined.
    """
    X_arr = _as_2d_array(X)
    labels_arr = np.asarray(labels).ravel()
    mask = _valid_cluster_mask(labels_arr)
    if mask.sum() < 3:
        return float('nan')
    X_use = X_arr[mask]
    labels_use = labels_arr[mask]
    unique = np.unique(labels_use)
    if unique.size < 2 or unique.size >= X_use.shape[0]:
        return float('nan')
    try:
        # Row chunks of the distance matrix keep memory bounded for large n.
        max_diameter = 0.0
        min_inter = float('inf')
        for start, block in _iter_distance_chunks(X_use):
            rows = labels_use[start:start + block.shape[0]]
            same = rows[:, None] == labels_use[None, :]
            finite = np.isfinite(block)
            intra = block[same & finite]
            if intra.size:
                max_diameter = max(max_diameter, float(np.max(intra)))
            inter = block[~same & finite]
            if inter.size:
                min_inter = min(min_inter, float(np.min(inter)))
        if max_diameter <= 0.0:
            return float('nan')
        if not np.isfinite(min_inter):
            return float('nan')
        return float(min_inter / max_diameter)
    except Exception:
        return float('nan')


def compute_inertia_wcss(X, labels: Sequence[int], fitted_estimator=None) -> float:
    """K-Means within-cluster sum of squares (lower is better)."""
    if fitted_estimator is not None and hasattr(fitted_estimator, 'inertia_'):
        try:
            return float(fitted_estimator.inertia_)
        except Exception:
            pass
    X_arr = _as_2d_array(X)
    labels_arr = np.asarray(labels).ravel()
    mask = _valid_cluster_mask(labels_arr)
    if mask.sum() < 2:
        return float('nan')
    X_use = X_arr[mask]
    labels_use = labels_arr[mask]
    try:
        total = 0.0
        for cid in np.unique(labels_use):
            pts = X_use[labels_use == cid]
            if pts.size == 0:
                continue
            center = pts.mean(axis=0)
            total += float(np.sum((pts - center) ** 2))
        return float(total)
    except Exception:
        return float('nan')


def compute_density_point_roles(
    labels: Sequence[int],
    fitted_estimator=None,
    *,
    model_name: str = '',
) -> Dict[str, Any]:
    """
    Core / border / noise point counts for DBSCAN (``core_sample_indices_``).

    OPTICS and HDBSCAN have no single-radius core points (OPTICS runs with an
    unlimited ``max_eps``, so every core distance is finite): core/border are
    left NaN and only noise (label -1) is counted.
    """
    labels_arr = np.asarray(labels).ravel()
    n = int(labels_arr.size)
    empty = {
        'Core Points': 0 if n == 0 else float('nan'),
        'Border Points': 0 if n == 0 else float('nan'),
        'Noise Points': int(np.sum(labels_arr < 0)) if n else 0,
        'Core Fraction': float('nan'),
        'Border Fraction': float('nan'),
    }
    if n == 0:
        return empty

    noise_mask = labels_arr < 0
    noise_count = int(np.sum(noise_mask))

    core_mask = np.zeros(n, dtype=bool)
    if fitted_estimator is not None:
        core_idx = getattr(fitted_estimator, 'core_sample_indices_', None)
        if core_idx is not None:
            try:
                core_mask[np.asarray(core_idx, dtype=int)] = True
            except Exception:
                core_mask[:] = False

    # Core points must also be non-noise (defensive).
    core_mask = core_mask & (~noise_mask)
    border_mask = (~noise_mask) & (~core_mask)

    core_count = int(np.sum(core_mask))
    border_count = int(np.sum(border_mask))
    # If estimator roles unavailable, still report noise; leave core/border as NaN.
    if (
        fitted_estimator is None
        or not hasattr(fitted_estimator, 'core_sample_indices_')
    ):
        return {
            'Core Points': float('nan'),
            'Border Points': float('nan'),
            'Noise Points': noise_count,
            'Core Fraction': float('nan'),
            'Border Fraction': float('nan'),
        }

    return {
        'Core Points': core_count,
        'Border Points': border_count,
        'Noise Points': noise_count,
        'Core Fraction': float(core_count) / float(n),
        'Border Fraction': float(border_count) / float(n),
    }


def compute_gmm_likelihood_metrics(X, fitted_estimator) -> Dict[str, float]:
    """BIC / AIC / average log-likelihood for a fitted GaussianMixture."""
    out = {
        'BIC': float('nan'),
        'AIC': float('nan'),
        'Log-Likelihood': float('nan'),
    }
    if fitted_estimator is None:
        return out
    gmm = fitted_estimator
    if not isinstance(gmm, GaussianMixture):
        # ClusteringEstimator stores the raw GMM in ``_fitted``.
        inner = getattr(gmm, '_fitted', None)
        if isinstance(inner, GaussianMixture):
            gmm = inner
        else:
            return out
    X_arr = _as_2d_array(X)
    try:
        out['BIC'] = float(gmm.bic(X_arr))
    except Exception:
        pass
    try:
        out['AIC'] = float(gmm.aic(X_arr))
    except Exception:
        pass
    try:
        # sklearn score = average log-likelihood per sample.
        out['Log-Likelihood'] = float(gmm.score(X_arr) * X_arr.shape[0])
    except Exception:
        pass
    return out


def _unwrap_fitted_clusterer(fitted_estimator):
    """Prefer the inner sklearn estimator when a ClusteringEstimator wrapper is passed."""
    if fitted_estimator is None:
        return None
    inner = getattr(fitted_estimator, '_fitted', None)
    return inner if inner is not None else fitted_estimator


def compute_internal_metrics(
    X,
    labels: Sequence[int],
    *,
    model_name: str = '',
    fitted_estimator=None,
    include_dunn: bool = True,
    include_silhouette: bool = True,
) -> Dict[str, Any]:
    """
    Compute internal clustering metrics for a label assignment.

    ``include_dunn=False`` skips Dunn (search candidates: it is reported only
    for the selected model, never used for selection). ``include_silhouette=False``
    does the same for silhouette (GMM / density candidates, selected by BIC /
    DISCO), leaving it NaN. Silhouette / CH / DB (when defined) and size balance
    are otherwise always included; model-specific metrics are added when
    ``fitted_estimator`` / ``model_name`` allow.
    """
    X_arr = _as_2d_array(X)
    labels_arr = np.asarray(labels).ravel()
    clusterer = _unwrap_fitted_clusterer(fitted_estimator)

    metrics: Dict[str, Any] = {
        'Clustering Model': model_name,
        **cluster_size_summary(labels_arr),
        'Silhouette Score': (
            compute_silhouette_score(X_arr, labels_arr) if include_silhouette else float('nan')
        ),
        'Calinski-Harabasz Index': float('nan'),
        'Davies-Bouldin Index': float('nan'),
        'Dunn Index': float('nan'),
        'Inertia (WCSS)': float('nan'),
        'BIC': float('nan'),
        'AIC': float('nan'),
        'Log-Likelihood': float('nan'),
        'Core Points': float('nan'),
        'Border Points': float('nan'),
        'Noise Points': float('nan'),
        'Core Fraction': float('nan'),
        'Border Fraction': float('nan'),
    }

    mask = _valid_cluster_mask(labels_arr)
    if mask.sum() >= 3:
        X_use = X_arr[mask]
        labels_use = labels_arr[mask]
        n_clusters = count_clusters(labels_use)
        if 2 <= n_clusters < len(X_use):
            try:
                metrics['Calinski-Harabasz Index'] = float(
                    calinski_harabasz_score(X_use, labels_use)
                )
            except Exception:
                pass
            try:
                metrics['Davies-Bouldin Index'] = float(
                    davies_bouldin_score(X_use, labels_use)
                )
            except Exception:
                pass
            if include_dunn and (model_name in _PARTITION_DUNN_MODELS or not model_name):
                metrics['Dunn Index'] = compute_dunn_index(X_arr, labels_arr)

    if model_name == 'K-Means':
        metrics['Inertia (WCSS)'] = compute_inertia_wcss(
            X_arr, labels_arr, fitted_estimator=clusterer,
        )

    if model_name == 'Gaussian Mixture Model' or isinstance(clusterer, GaussianMixture):
        metrics.update(compute_gmm_likelihood_metrics(X_arr, clusterer))

    if model_name in _DENSITY_ROLE_MODELS:
        metrics.update(
            compute_density_point_roles(
                labels_arr,
                fitted_estimator=clusterer,
                model_name=model_name,
            )
        )

    return metrics


def compute_external_metrics(
    y_true,
    labels: Sequence[int],
) -> Dict[str, float]:
    """
    Benchmark-only agreement scores vs a ground-truth label column.

    Not used for search ranking. Rows with missing ground truth are dropped.
    Predicted cluster labels (including DBSCAN noise -1) are compared as-is.
    """
    out: Dict[str, float] = {
        'Adjusted Rand Index': float('nan'),
        'Normalized Mutual Information': float('nan'),
        'Fowlkes-Mallows Index': float('nan'),
    }
    y_series = pd.Series(y_true).reset_index(drop=True)
    labels_arr = np.asarray(labels).ravel()
    if len(y_series) != len(labels_arr):
        return out
    valid = y_series.notna().to_numpy()
    if int(valid.sum()) < 2:
        return out
    y_use = y_series[valid]
    labels_use = labels_arr[valid]
    try:
        y_enc = pd.factorize(y_use, sort=True)[0]
    except Exception:
        return out
    if len(np.unique(y_enc)) < 1:
        return out
    try:
        out['Adjusted Rand Index'] = float(adjusted_rand_score(y_enc, labels_use))
    except Exception:
        pass
    try:
        out['Normalized Mutual Information'] = float(
            normalized_mutual_info_score(y_enc, labels_use)
        )
    except Exception:
        pass
    try:
        out['Fowlkes-Mallows Index'] = float(fowlkes_mallows_score(y_enc, labels_use))
    except Exception:
        pass
    return out


def build_cluster_profiles(
    X: pd.DataFrame,
    labels: Sequence[int],
) -> pd.DataFrame:
    """Per-cluster numeric summaries for interpretability exports."""
    labels_arr = np.asarray(labels).ravel()
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    rows = []
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist() or list(X.columns)
    global_means = X[numeric_cols].mean(numeric_only=True)
    global_sds = X[numeric_cols].std(numeric_only=True)

    for cluster_id in sorted(np.unique(labels_arr)):
        if cluster_id < 0:
            label_name = 'Noise'
        else:
            label_name = f'C{cluster_id + 1}'
        mask = labels_arr == cluster_id
        subset = X.loc[mask, numeric_cols]
        row: Dict[str, Any] = {
            'cluster': label_name,
            'cluster_id': int(cluster_id),
            'count': int(mask.sum()),
            'percentage': float(mask.mean() * 100.0),
        }
        for col in numeric_cols:
            row[f'{col} | mean'] = float(subset[col].mean()) if mask.any() else float('nan')
            row[f'{col} | delta_vs_global'] = (
                float(subset[col].mean() - global_means[col]) if mask.any() else float('nan')
            )
            # Difference in overall standard deviations: comparable across feature units.
            sd = float(global_sds[col]) if np.isfinite(global_sds[col]) else 0.0
            row[f'{col} | z_vs_global'] = (
                (row[f'{col} | delta_vs_global'] / sd if sd > 0 else 0.0) if mask.any() else float('nan')
            )
        rows.append(row)
    return pd.DataFrame(rows)
