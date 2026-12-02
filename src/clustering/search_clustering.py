# -*- coding: utf-8 -*-
"""
Combinatorial clustering search: imputation x scaling x Feature Selection x
Dimensionality Reduction x model, on final_file.csv as an all-numeric matrix
(no target, no train/test split).

Each combo runs ``run_clustering_hyperparam_search``. Selection: Silhouette for
partition/hierarchical, BIC for Gaussian Mixture, DISCO for DBSCAN, OPTICS and
HDBSCAN. Inner n_jobs fit HP trials; outer joblib runs combos with adaptive
CPU/RAM throttle. Birch retries with n_clusters=None on subcluster mismatch.
Supervised FS is rejected. Laplacian Score forces DR=None. Step cache is
per-combo, then cleared.

Workers write assignments, profiles and transformed-feature CSVs (no PNGs;
Visualization redraws from them) and return a slim dict (labels stay on disk).
Failures go to Failed_Combinations.csv; search aborts if >85% fail.
Final_Results.csv lists every combo with no cross-model "best" pick, since
internal validity indices do not define a neutral winner across clustering
paradigms; the analyst chooses from cluster-count/size/noise summaries and domain knowledge.
main_search() is the GUI worker entry.
"""
from __future__ import annotations

import os
import sys

# Headless backend before clustering_visualization (and any other pyplot import).
# Frozen search children inherit MPLBACKEND=Qt5Agg from the GUI and otherwise
# flash a tiny Qt/Tk window on each worker start.
os.environ.setdefault('MPLBACKEND', 'Agg')
try:
    import matplotlib
    matplotlib.use('Agg')
except Exception:
    pass

import json
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loguru import logger
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, ParameterSampler

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_CODE_DIR, _CLUSTERING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared.pipeline.feature_selector import (  # noqa: E402
    FEATURE_COUNT_PARAM_KEY,
    FEATURE_SELECTION_METHOD_NONE,
    FEATURE_SELECTION_UI_STRIP_KEYS,
    is_identity_feature_selection,
    merge_feature_selection_params,
)
from shared.search.parallel_config import (  # noqa: E402
    joblib_parallel_kwargs,
    log_parallel_mode_once,
    run_combinations_with_adaptive_throttle,
    shutdown_parallel_workers,
    sklearn_search_backend,
    clamp_parallel_jobs_to_combinations,
)
from clustering_estimator import ClusteringMainPipeline, build_clustering_estimator  # noqa: E402
from clustering_disco import disco_rows, disco_score  # noqa: E402
from clustering_metrics import (  # noqa: E402
    build_cluster_profiles,
    cluster_size_summary,
    compute_external_metrics,
    compute_internal_metrics,
    compute_silhouette_score,
)
from clustering_models import (  # noqa: E402
    CLUSTERING_CONTINUOUS_PARAM_KEYS,
    ClusteringModels,
)
from clustering_results_format import format_final_results_dataframe, format_best_parameters  # noqa: E402
from clustering_visualization import (  # noqa: E402
    transformed_features_dataframe,
    build_optics_graph,
    optics_labels_from_graph,
    spectral_affinity_matrix,
    spectral_labels_from_affinity,
    spectral_embedding_matrix,
    spectral_labels_from_embedding,
    compute_tsne_perplexity_sweep,
    compute_umap_n_neighbors_sweep,
    manifold_sweep_cache_path,
    preprocessing_cache_key,
    save_manifold_sweep,
    _subsample_indices,
    _MAX_MANIFOLD_PLOT_SAMPLES,
)
from clustering_model_export import (  # noqa: E402
    ASSIGNMENT_ID_COLUMNS,
    assignments_csv_path,
    model_output_dir,
    pipeline_storage_id,
    profiles_csv_path,
    transformed_features_csv_path,
)
from clustering_config import (  # noqa: E402
    BIRCH_THRESHOLD_NN_SCALES,
    DBSCAN_EPS_KNEE_SCALES,
    CLUSTERING_DIM_REDUCTION_METHODS,
    CLUSTERING_FEATURE_SELECTION_METHODS,
    DEFAULT_RANDOM_STATE,
    FEATURE_PIPELINE_METHOD_NONE,
    apply_fixed_dbscan_params_to_grid,
    apply_global_cluster_count_to_grid,
    coerce_dr_for_feature_selection,
    get_fixed_dbscan_eps,
    filter_clustering_dim_reduction_algorithms,
    filter_clustering_feature_selection_algorithms,
    format_applicable_metrics,
    format_feature_pipeline,
    is_valid_fs_dr_pair,
    normalize_ground_truth_column,
    resolve_continuous_subparam_n_iter,
    resolve_total_fit_budget,
    strip_cluster_count_ui_keys,
    validate_global_cluster_count,
    validate_fixed_dbscan_params,
)
from shared.results.abbreviations import combine_imputation_method_strategy  # noqa: E402


def ensure_manifold_sweep_cached(
    output_folder: str,
    X_transformed,
    *,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str,
) -> None:
    """Precompute + cache the t-SNE/UMAP parameter sweep for this X_transformed.

    Embeddings depend only on the transformed matrix (impute, scale, FS, DR), not
    on the clustering model. Combos that produce the same matrix share one
    sweep; different tuned preprocessing does not. Skipped once the cache file
    for this key already exists.
    """
    try:
        cache_key = preprocessing_cache_key(
            feature_selection, scaling_method, imputation,
            dimensionality_reduction=dimensionality_reduction,
            X_transformed=X_transformed,
        )
        tsne_path = manifold_sweep_cache_path(output_folder, cache_key, 'tsne')
        umap_path = manifold_sweep_cache_path(output_folder, cache_key, 'umap')
        need_tsne = not os.path.isfile(tsne_path)
        need_umap = not os.path.isfile(umap_path)
        if not need_tsne and not need_umap:
            return
        X_arr = np.asarray(X_transformed, dtype=np.float64)
        idx = _subsample_indices(X_arr.shape[0], _MAX_MANIFOLD_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
        X_use = X_arr[idx]
        if need_tsne:
            sweep = compute_tsne_perplexity_sweep(X_use, DEFAULT_RANDOM_STATE)
            save_manifold_sweep(tsne_path, sweep, idx)
        if need_umap:
            sweep = compute_umap_n_neighbors_sweep(X_use, DEFAULT_RANDOM_STATE)
            save_manifold_sweep(umap_path, sweep, idx)
    except Exception as exc:
        print(f'[CLUSTERING] Manifold sweep precompute skipped: {exc}')


def load_dataframe_from_output_dir(output_dir: str) -> Optional[pd.DataFrame]:
    input_path = os.path.join(output_dir, 'final_file.csv')
    if not os.path.exists(input_path):
        logging.error('File not found: %s', input_path)
        return None
    try:
        from shared.data.missing_values import read_csv_normalized, missing_value_report
        df = read_csv_normalized(input_path)
        miss = missing_value_report(df)
        if miss['total_missing']:
            logging.info(
                'Loaded final_file with %s missing cells (imputation runs in clustering pipeline)',
                miss['total_missing'],
            )
        return df
    except Exception as exc:
        logging.error('Error loading data: %s', exc)
        return None


def build_feature_matrix(
    df: pd.DataFrame,
    exclude_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Use numeric columns as clustering features (unsupervised)."""
    if df is None or df.empty:
        raise ValueError('Input dataframe is empty.')
    from shared.data.missing_values import (
        coerce_mostly_numeric_object_columns,
        normalize_missing_values,
    )

    X = df.copy()
    drop_cols = [
        col for col in (exclude_columns or ())
        if col and col in X.columns
    ]
    if drop_cols:
        X = X.drop(columns=drop_cols)
    # Features only: map ambiguous missing tokens (earlier load stages leave them
    # when no protect set was known). Promote mostly-numeric
    # object columns here (90%), not at read-time normalize.
    X = normalize_missing_values(X, apply_ambiguous=True)
    X = coerce_mostly_numeric_object_columns(X)
    numeric = X.select_dtypes(include=[np.number])
    if numeric.shape[1] == 0:
        raise ValueError('No numeric columns available for clustering after data preparation.')
    return numeric


def resolve_ground_truth_column(
    df: pd.DataFrame,
    ground_truth_column: Optional[str],
) -> Tuple[Optional[str], Optional[pd.Series]]:
    """Validate optional benchmark label column and return aligned y_true."""
    column = normalize_ground_truth_column(ground_truth_column)
    if not column:
        return None, None
    if column not in df.columns:
        raise ValueError(
            f'Benchmark label column "{column}" was not found in final_file.csv.'
        )
    return column, df[column].reset_index(drop=True)


def fitted_cluster_labels(estimator) -> np.ndarray:
    """Training-sample labels from a fitted pipeline/estimator (no predict/refit)."""
    model = estimator
    if hasattr(estimator, 'named_steps') and 'clustering_model' in estimator.named_steps:
        model = estimator.named_steps['clustering_model']
    labels = getattr(model, 'labels_', None)
    if labels is None:
        raise ValueError('Fitted clustering estimator has no labels_.')
    return np.asarray(labels).ravel()


def clustering_feature_matrix_for_metrics(estimator, X):
    """
    Feature matrix in the space the clusterer was fit on.

    Applies all pipeline steps before ``clustering_model`` (impute/scale/FS/DR).
    Falls back to ``X`` when there is no preprocessor or transform fails.
    """
    if (
        hasattr(estimator, 'named_steps')
        and 'clustering_model' in estimator.named_steps
        and len(getattr(estimator, 'steps', ())) > 1
    ):
        try:
            return estimator[:-1].transform(X)
        except Exception:
            pass
    return X


def resolve_clustering_fs_dr_algorithms(
    feature_selection_algorithms: Sequence,
    dimensionality_reduction_algorithms: Optional[Sequence] = None,
) -> Tuple[List[Tuple[str, dict]], List[Tuple[str, dict]]]:
    """
    Build FS and DR lists for the combinatorial search.

    When ``dimensionality_reduction_algorithms`` is None (caller has no DR panel), DR
    methods still present in the mixed FS list are moved to the DR list so
    search becomes sequential FS x DR instead of alternatives.
    """
    transitional_dr: List[Tuple[str, dict]] = []
    fs_raw: List[Tuple[str, dict]] = []
    for method, params in (feature_selection_algorithms or []):
        name = str(method)
        payload = dict(params or {})
        if name in CLUSTERING_DIM_REDUCTION_METHODS and name != FEATURE_PIPELINE_METHOD_NONE:
            if dimensionality_reduction_algorithms is None:
                transitional_dr.append((name, payload))
            continue
        fs_raw.append((name, payload))

    fs_list = filter_clustering_feature_selection_algorithms(fs_raw)
    if dimensionality_reduction_algorithms is None:
        dr_list = filter_clustering_dim_reduction_algorithms(transitional_dr)
    else:
        dr_list = filter_clustering_dim_reduction_algorithms(
            dimensionality_reduction_algorithms,
        )

    if not fs_list:
        fs_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    if not dr_list:
        dr_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    return fs_list, dr_list


def _is_birch_subcluster_failure(exc: Exception) -> bool:
    """True when Birch fails because requested n_clusters exceeds discovered subclusters."""
    msg = str(exc or '').lower()
    return (
        'birch' in msg
        and 'subcluster' in msg
        and ('less than' in msg or 'smaller than' in msg)
    )


def _birch_safe_fallback_grid(param_grid: Dict[str, Any]) -> Dict[str, Any]:
    """Fallback Birch grid: keep threshold sweep, disable final global clustering."""
    fallback = dict(param_grid or {})
    fallback['clustering_model__n_clusters'] = [None]
    return fallback


def silhouette_pipeline_scorer(estimator, X, y=None) -> float:
    """Score a fitted candidate using silhouette in the transformed feature space."""
    try:
        labels = fitted_cluster_labels(estimator)
        X_metric = clustering_feature_matrix_for_metrics(estimator, X)
        sil = compute_silhouette_score(X_metric, labels)
        if sil is None or (isinstance(sil, float) and np.isnan(sil)):
            return -1.0
        return float(sil)
    except Exception:
        return -1.0


class _FullDataSplit:
    """One fold: fit and score on the full matrix (safe for transductive clustering)."""

    def split(self, X, y=None, groups=None):
        n = int(np.asarray(X).shape[0]) if hasattr(X, 'shape') else len(X)
        idx = np.arange(n)
        yield idx, idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return 1


_CLUSTERING_DENSITY_MODELS = frozenset({'DBSCAN', 'OPTICS', 'HDBSCAN'})

# Candidates with fewer than 2 clusters, a smallest cluster below this size,
# or (density-based) more than this noise fraction, are rejected outright
# rather than scored -- a singleton/near-empty cluster can still score well
# on Silhouette/CH/DB, so those indices alone won't catch it.
MIN_CLUSTER_SIZE = 3
MAX_NOISE_FRACTION = 0.5
# Schubert et al. 2017 (DBSCAN revisited, revisited): a useful density-based
# result usually has at most 30% noise. Density candidates within this limit
# are preferred; those above it (up to MAX_NOISE_FRACTION) are only a fallback.
PREFERRED_MAX_NOISE_FRACTION = 0.3
# Schubert et al. 2017 also flag one cluster holding most points as eps too
# large. Loose version: density candidates with at most this share of all rows
# in one cluster are preferred (in the benchmark the largest true cluster is 74%).
PREFERRED_MAX_LARGEST_CLUSTER_FRACTION = 0.9

# DBCV (Moulavi et al. 2014) cost grows with dataset size; above this many
# rows, score on a fixed subsample instead (DEFAULT_RANDOM_STATE gives the same rows
# for every candidate, so scores stay comparable within a search).
_DBCV_SUBSAMPLE_SIZE = 5000


def _candidate_is_valid(model_name: str, metrics: Dict[str, Any]) -> bool:
    """Validity filters applied before any candidate is scored or ranked."""
    try:
        n_clusters = int(metrics.get('n_clusters', 0))
    except (TypeError, ValueError):
        n_clusters = 0
    if n_clusters < 2:
        logger.warning(
            f'[CLUSTERING] Rejected {model_name} candidate: '
            f'{n_clusters} cluster(s) found (need at least 2).'
        )
        return False
    try:
        min_size = int(metrics.get('min_cluster_size', 0))
    except (TypeError, ValueError):
        min_size = 0
    if min_size < MIN_CLUSTER_SIZE:
        logger.warning(
            f'[CLUSTERING] Rejected {model_name} candidate: smallest cluster has '
            f'{min_size} point(s), below MIN_CLUSTER_SIZE={MIN_CLUSTER_SIZE}.'
        )
        return False
    if model_name in _CLUSTERING_DENSITY_MODELS:
        try:
            noise = float(metrics.get('noise_fraction', 0.0))
        except (TypeError, ValueError):
            noise = 0.0
        if np.isfinite(noise) and noise > MAX_NOISE_FRACTION:
            logger.warning(
                f'[CLUSTERING] Rejected {model_name} candidate: noise fraction '
                f'{noise:.3f} exceeds MAX_NOISE_FRACTION={MAX_NOISE_FRACTION}.'
            )
            return False
    return True


def dbcv_subsample_index(labels: np.ndarray, size: int = _DBCV_SUBSAMPLE_SIZE) -> Optional[np.ndarray]:
    """Rows DBCV is computed on when there are more than ``size``: a label-
    stratified sample (noise included, proportional), in which every cluster
    keeps at least 2 rows (DBCV fails on single-row clusters). None = all rows."""
    labels = np.asarray(labels).ravel()
    n = labels.size
    if n <= size:
        return None
    rng = np.random.RandomState(DEFAULT_RANDOM_STATE)
    keep = []
    for value in np.unique(labels):
        rows = np.flatnonzero(labels == value)
        quota = int(round(rows.size * size / n))
        if value != -1:
            quota = max(quota, min(rows.size, 2))
        quota = min(quota, rows.size)
        if quota:
            keep.append(rng.choice(rows, size=quota, replace=False))
    return np.sort(np.concatenate(keep))


def _dbcv_score(X_metric: np.ndarray, labels: np.ndarray) -> float:
    """
    DBCV (Density-Based Clustering Validation; Moulavi et al. 2014) via
    ``hdbscan.validity.validity_index``. Already penalizes noise (label -1)
    directly, so density-based models need no separate noise discount.
    Above _DBCV_SUBSAMPLE_SIZE rows it is estimated on dbcv_subsample_index.
    """
    from hdbscan.validity import validity_index

    X_arr = np.asarray(X_metric, dtype=np.float64)
    labels_arr = np.asarray(labels).ravel()
    idx = dbcv_subsample_index(labels_arr)
    if idx is not None:
        X_arr = X_arr[idx]
        labels_arr = labels_arr[idx]
    # A cluster of identical points (duplicate rows in the clustering space) has
    # zero internal spread and drives DBCV close to 1.0; treat DBCV as undefined.
    for lab in np.unique(labels_arr[labels_arr >= 0]):
        pts = X_arr[labels_arr == lab]
        if len(pts) > 1 and not np.any(np.ptp(pts, axis=0) > 0):
            raise ValueError(
                'DBCV undefined: a cluster consists of identical points '
                '(duplicate rows in the clustering space)'
            )
    score = float(validity_index(X_arr, labels_arr.astype(np.intp)))
    if not np.isfinite(score):
        raise ValueError('DBCV returned a non-finite score')
    return score


def _final_candidate_dbcv(X_metric: np.ndarray, labels: np.ndarray, model_name: str) -> float:
    """
    DBCV for the final selected candidate, reported for every model. Computed
    once, after selection, so it never influences which candidate was chosen.
    """
    try:
        return _dbcv_score(X_metric, labels)
    except Exception as exc:
        logger.warning(f'[CLUSTERING] DBCV failed for {model_name} final candidate: {exc}')
        return float('nan')


def _clustering_selection_score(model_name: str, metrics: Dict[str, Any]) -> float:
    """
    Higher is better; candidates failing ``_candidate_is_valid`` score -inf.
    GMM uses -BIC. DBSCAN, OPTICS and HDBSCAN use DISCO (Beer et al. 2026),
    which unlike DBCV does not reward discarding sparse clusters as noise.
    Others use Silhouette; their real selection is the rank-average in
    ``_select_centroid_candidate``, as this score only compares draws within
    one grid point (never more than one for these models).
    """
    if not _candidate_is_valid(model_name, metrics):
        return float('-inf')
    if model_name == 'Gaussian Mixture Model':
        bic = metrics.get('BIC')
        return -float(bic) if bic is not None and np.isfinite(bic) else float('-inf')
    if model_name in _CLUSTERING_DENSITY_MODELS:
        disco = metrics.get('_disco_score')
        return float(disco) if disco is not None and np.isfinite(disco) else float('-inf')
    sil = metrics.get('Silhouette Score')
    return float(sil) if sil is not None and np.isfinite(sil) else float('-inf')


def _clustering_selection_key(model_name: str, metrics: Dict[str, Any]) -> Tuple[bool, float]:
    """
    Sort key for picking a candidate (higher is better). Density models rank
    any candidate with noise <= PREFERRED_MAX_NOISE_FRACTION and at most
    PREFERRED_MAX_LARGEST_CLUSTER_FRACTION of rows in one cluster above all
    others, then by DISCO.
    Other models: the selection score alone.
    """
    score = _clustering_selection_score(model_name, metrics)
    if model_name not in _CLUSTERING_DENSITY_MODELS:
        return True, score
    try:
        noise = float(metrics.get('noise_fraction', 0.0))
    except (TypeError, ValueError):
        noise = 0.0
    try:
        largest = float(metrics.get('largest_cluster_fraction', 0.0))
    except (TypeError, ValueError):
        largest = 0.0
    preferred = not (noise > PREFERRED_MAX_NOISE_FRACTION) and not (
        largest > PREFERRED_MAX_LARGEST_CLUSTER_FRACTION
    )
    return preferred, score


def _select_centroid_candidate(
    results: Sequence[Tuple[Any, Dict[str, Any], Dict[str, Any]]],
) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """
    Winner among centroid-based/other non-density candidates (e.g. across
    n_clusters values): average rank across Silhouette (higher better),
    Calinski-Harabasz (higher better), and Davies-Bouldin (lower better) --
    rank 1 is best on each index -- ties broken by Silhouette. Needs every
    candidate's metrics up front, since a rank is relative to the others.
    """
    n = len(results)
    if n == 1:
        return results[0]

    def _finite(value: Any, fallback: float) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return fallback
        return v if np.isfinite(v) else fallback

    sil = np.array([_finite(r[2].get('Silhouette Score'), -1.0) for r in results])
    ch = np.array([_finite(r[2].get('Calinski-Harabasz Index'), float('-inf')) for r in results])
    db = np.array([_finite(r[2].get('Davies-Bouldin Index'), float('inf')) for r in results])

    def _ranks(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
        order = np.argsort(values)
        if higher_is_better:
            order = order[::-1]
        ranks = np.empty(len(values))
        ranks[order] = np.arange(1, len(values) + 1)
        return ranks

    avg_rank = (_ranks(sil, True) + _ranks(ch, True) + _ranks(db, False)) / 3.0

    best_idx = 0
    for i in range(1, n):
        if avg_rank[i] < avg_rank[best_idx] or (
            avg_rank[i] == avg_rank[best_idx] and sil[i] > sil[best_idx]
        ):
            best_idx = i
    logger.info(
        f'[CLUSTERING] Selected candidate {best_idx + 1}/{n} by average rank '
        f'{avg_rank[best_idx]:.2f} (Silhouette={sil[best_idx]:.4f}, '
        f'Calinski-Harabasz={ch[best_idx]:.4f}, Davies-Bouldin={db[best_idx]:.4f}).'
    )
    return results[best_idx]


def _fit_clustering_candidate(pipeline, params: Dict[str, Any], X, model_name: str):
    """
    Fit one hyperparameter candidate; None on failure.

    ``metrics['_disco_score']`` here (density models only) is a selection-time
    score, discarded once the winner is picked. The DISCO and DBCV columns of
    the final row are a separate, reporting-only computation for every model.
    """
    try:
        candidate = clone(pipeline).set_params(**params)
        candidate.fit(X)
        labels = fitted_cluster_labels(candidate)
        X_metric = clustering_feature_matrix_for_metrics(candidate, X)
        cluster_step = candidate.named_steps.get('clustering_model')
        metrics = compute_internal_metrics(
            X_metric, labels, model_name=model_name, fitted_estimator=cluster_step,
            include_dunn=False,
            # O(n^2) and unused for GMM (BIC) / density models (DISCO).
            include_silhouette=not (
                model_name == 'Gaussian Mixture Model' or model_name in _CLUSTERING_DENSITY_MODELS
            ),
        )
        if model_name in _CLUSTERING_DENSITY_MODELS:
            try:
                metrics['_disco_score'] = disco_score(X_metric, labels)
            except Exception as exc:
                logger.warning(f'[CLUSTERING] DISCO failed for {model_name} candidate: {exc}')
                metrics['_disco_score'] = float('-inf')
        logger.debug(
            f'[CLUSTERING] {model_name} candidate {params}: '
            f'Silhouette={metrics.get("Silhouette Score")}, '
            f'Calinski-Harabasz={metrics.get("Calinski-Harabasz Index")}, '
            f'Davies-Bouldin={metrics.get("Davies-Bouldin Index")}, '
            f'DISCO={metrics.get("_disco_score")}, BIC={metrics.get("BIC")}, '
            f'n_clusters={metrics.get("n_clusters")}, '
            f'noise_fraction={metrics.get("noise_fraction")}.'
        )
        return candidate, params, metrics
    except Exception:
        return None


def k_distance_knee_eps(X, k: int = 5) -> float:
    """DBSCAN eps from the k-distance graph knee (Ester et al. 1996): sort each
    point's distance to its k-th nearest neighbor and pick the elbow."""
    from sklearn.neighbors import NearestNeighbors

    X_arr = np.asarray(X, dtype=float)
    n = X_arr.shape[0]
    k = max(1, min(k, n - 1))
    distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(X_arr).kneighbors(X_arr)
    k_dist = np.sort(distances[:, -1])
    if len(k_dist) < 3:
        return float(k_dist[-1]) if len(k_dist) else 1.0
    x = np.arange(len(k_dist), dtype=float)
    line = np.array([x[-1] - x[0], k_dist[-1] - k_dist[0]])
    line = line / (np.linalg.norm(line) or 1.0)
    diffs = np.column_stack([x - x[0], k_dist - k_dist[0]])
    dist_to_line = np.linalg.norm(diffs - np.outer(diffs @ line, line), axis=1)
    knee = float(k_dist[int(np.argmax(dist_to_line))])
    if knee <= 0:
        logger.warning(
            f'[CLUSTERING] k-distance knee is 0 (k={k}): many duplicate points in the '
            'clustering space; DBSCAN eps falls back to 1e-9 and may only group identical rows.'
        )
    return max(knee, 1e-9)


def dimensionality_scaled_min_samples(n_dims: int, n_rows: Optional[int] = None) -> List[int]:
    """DBSCAN/OPTICS/HDBSCAN min_samples candidates from feature count D.

    Uses D+1 (Sander et al.), 2D (Schubert et al. 2017, for D >= 3) and 2D+1 to span the
    "around 2xD" zone instead of a flat grid. For 2D data this adds 5,
    sklearn's DBSCAN default, which {3, 4} alone would never test.
    """
    d = max(1, int(n_dims))
    candidates = {max(2, d + 1), max(3, 2 * d), max(3, 2 * d + 1)}
    if n_rows:
        # On wide data min_samples can exceed any cluster's size: cap at a
        # tenth of the rows and keep the common default 5 as a fallback.
        cap = max(3, int(n_rows) // 10)
        if max(candidates) > cap:
            candidates = {min(c, cap) for c in candidates} | {min(5, cap)}
    return sorted(candidates)


def nearest_neighbor_distance_scale(X, k: int = 5) -> float:
    """Median k-th-nearest-neighbor distance: a data-relative scale for
    Birch's ``threshold``, which is otherwise an absolute distance value."""
    from sklearn.neighbors import NearestNeighbors

    X_arr = np.asarray(X, dtype=float)
    n = X_arr.shape[0]
    k = max(1, min(k, n - 1))
    distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(X_arr).kneighbors(X_arr)
    return float(max(np.median(distances[:, -1]), 1e-9))


def clustering_preprocessing_grid(model_name: str, impute_method: str, scaling_method: str) -> Dict[str, Any]:
    """Imputation / scaling grid values searched together with the model's own grid."""
    from shared.pipeline.imputation import IMPUTATION_OPTIMIZATION_GRIDS
    from shared.pipeline.scaling import SCALING_OPTIMIZATION_GRIDS

    # GMM selects by BIC, which is not comparable across imputer or scaler
    # variants (different filled cells / feature geometries): keep defaults.
    if model_name == 'Gaussian Mixture Model':
        return {}
    grid: Dict[str, Any] = dict(IMPUTATION_OPTIMIZATION_GRIDS.get(impute_method, {}))
    grid.update(SCALING_OPTIMIZATION_GRIDS.get(scaling_method, {}))
    return grid


def _preprocessing_params(point: Dict[str, Any]) -> Dict[str, Any]:
    """Grid parameters of the steps before ``clustering_model`` (imputation, scaling, ...)."""
    return {k: v for k, v in point.items() if not k.startswith('clustering_model__')}


def _preprocessing_key(point: Dict[str, Any]) -> Tuple:
    return tuple(sorted((k, repr(v)) for k, v in _preprocessing_params(point).items()))


def _preprocessed_matrix(pipeline, point: Dict[str, Any], X) -> np.ndarray:
    """X after the pre-model steps, with this point's preprocessing parameters applied."""
    params = _preprocessing_params(point)
    pre = clone(pipeline).set_params(**params) if params else pipeline
    return np.asarray(pre[:-1].fit_transform(X), dtype=float)


class _ClusteringSearchResult:
    """Stand-in for GridSearchCV's ``best_estimator_``/``best_params_``."""

    def __init__(self, best_estimator, best_params: Dict[str, Any]):
        self.best_estimator_ = best_estimator
        self.best_params_ = best_params


def _best_optics_for_point(pipeline, base_params, continuous_grid, n_iter, X, model_name, random_state):
    """
    OPTICS fast path: xi / min_cluster_size are post-hoc extraction
    parameters on an already-built reachability graph (same min_samples /
    metric for every draw at this discrete point), so build the graph once
    and only re-extract labels per draw. Draws are filtered and scored like
    every other density model (validity filters, then DISCO); one real fit is
    done for the winning draw. None when no draw is valid.
    """
    try:
        X_pre = _preprocessed_matrix(pipeline, base_params, X)
        min_samples = int(base_params.get('clustering_model__min_samples', 5))
        metric = base_params.get('clustering_model__metric', 'euclidean')
        graph = build_optics_graph(X_pre, min_samples, metric)
    except Exception:
        return None

    draws = (
        list(ParameterSampler(continuous_grid, n_iter=n_iter, random_state=random_state))
        if continuous_grid else [{}]
    )
    best_draw, best_key = None, None
    for draw in draws:
        try:
            labels = optics_labels_from_graph(
                graph,
                xi=draw.get('clustering_model__xi', 0.05),
                min_cluster_size=draw.get('clustering_model__min_cluster_size'),
            )
            metrics = cluster_size_summary(labels)
            if not _candidate_is_valid(model_name, metrics):
                continue
            metrics['_disco_score'] = disco_score(X_pre, labels)
            key = _clustering_selection_key(model_name, metrics)
        except Exception:
            continue
        if np.isfinite(key[1]) and (best_key is None or key > best_key):
            best_key, best_draw = key, draw
    if best_draw is None:
        return None
    return _fit_clustering_candidate(pipeline, {**base_params, **best_draw}, X, model_name)


def _run_spectral_search(pipeline, discrete_points, continuous_grid, n_iter, X, model_name, random_state, n_jobs):
    """
    Spectral Clustering fast path: the affinity matrix does not depend on
    n_clusters, so points are grouped by (affinity, n_neighbors, preprocessing)
    and the matrix is built once per gamma draw and reused. Per n_clusters,
    invalid draws are skipped, the rest scored with
    ``_clustering_selection_score``, and only the winner gets a real fit.
    """
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for point in discrete_points:
        key = (
            point.get('clustering_model__affinity'),
            point.get('clustering_model__n_neighbors'),
            _preprocessing_key(point),
        )
        groups.setdefault(key, []).append(point)

    def _best_for_group(key, points):
        affinity, n_neighbors, _pre_key = key
        try:
            X_pre = _preprocessed_matrix(pipeline, points[0], X)
        except Exception:
            return []
        draws = (
            list(ParameterSampler(continuous_grid, n_iter=n_iter, random_state=random_state))
            if continuous_grid else [{}]
        )
        # Eigendecomposition (not affinity construction) dominates Spectral
        # Clustering's cost and is what a k-sweep was redoing per candidate.
        # Embed once at the largest n_clusters in this group and slice for
        # every smaller k. These labels only rank the gamma draws per k; they can
        # differ from the refit SpectralClustering partition, which is what gets
        # validated again and reported.
        max_k = max((int(p.get('clustering_model__n_clusters', 8)) for p in points), default=8)
        best_by_k: Dict[int, Tuple[float, Dict[str, Any]]] = {}
        for draw in draws:
            try:
                mat = spectral_affinity_matrix(
                    X_pre,
                    affinity=affinity or 'rbf',
                    gamma=draw.get('clustering_model__gamma', 1.0),
                    n_neighbors=int(n_neighbors or 10),
                )
                maps = spectral_embedding_matrix(mat, max_k, random_state=random_state)
            except Exception:
                continue
            for point in points:
                k = int(point.get('clustering_model__n_clusters', 8))
                try:
                    labels = spectral_labels_from_embedding(maps, k, random_state=random_state)
                    metrics = cluster_size_summary(labels)
                    if not _candidate_is_valid(model_name, metrics):
                        continue
                    metrics['Silhouette Score'] = compute_silhouette_score(X_pre, labels)
                    score = _clustering_selection_score(model_name, metrics)
                except Exception:
                    continue
                current = best_by_k.get(k)
                if current is None or score > current[0]:
                    best_by_k[k] = (score, {**point, **draw})
        group_results = []
        for _score, params in best_by_k.values():
            result = _fit_clustering_candidate(pipeline, params, X, model_name)
            if result is not None:
                group_results.append(result)
        return group_results

    grouped = Parallel(n_jobs=n_jobs)(
        delayed(_best_for_group)(key, points) for key, points in groups.items()
    )
    results: List[Any] = []
    for group_result in grouped:
        results.extend(group_result or [])
    return results


def run_clustering_hyperparam_search(
    pipeline,
    param_grid: Dict[str, Any],
    model_name: str,
    X,
    *,
    n_jobs: int = 1,
    random_state: int = DEFAULT_RANDOM_STATE,
    search_budget_profile: Optional[str] = None,
    paired_grid_keys: Optional[Tuple[str, str, Dict[Any, Any]]] = None,
    derive_point_params=None,
) -> '_ClusteringSearchResult':
    """
    Exhaustive grid over discrete hyperparameters. Continuous ones (gini_threshold,
    xi, min_cluster_size, gamma; a scipy distribution in ``param_grid``) are
    sampled per discrete combo and collapsed to the best draw.

    OPTICS and Spectral Clustering use fast paths (``_best_optics_for_point`` /
    ``_run_spectral_search``) that compute their draw-independent expensive step
    once.

    ``paired_grid_keys`` ``(key_a, key_b, {value_a: value_b})`` marks two keys
    derived per value of each other (e.g. DBSCAN ``eps`` from the k-distance
    knee of each ``min_samples``); points not matching that pairing are dropped, since ``ParameterGrid``
    would otherwise cross them freely.

    ``derive_point_params(X_pre, point) -> dict`` adds data-derived parameters
    (DBSCAN ``eps``, Birch ``threshold``) from each point's own preprocessed matrix.
    """
    discrete_grid = {k: v for k, v in param_grid.items() if not hasattr(v, 'rvs')}
    continuous_grid = {k: v for k, v in param_grid.items() if hasattr(v, 'rvs')}
    discrete_points = list(ParameterGrid(discrete_grid)) or [{}]
    if paired_grid_keys is not None:
        key_a, key_b, mapping = paired_grid_keys
        discrete_points = [
            point for point in discrete_points
            if key_a not in point or key_b not in point
            or mapping.get(point[key_a]) == point[key_b]
        ]
    n_iter = (
        resolve_continuous_subparam_n_iter(model_name, search_budget_profile, len(discrete_points))
        if continuous_grid else 1
    )
    # A wide discrete grid (e.g. a widened k-range crossed with categorical
    # axes) can alone exceed the fit budget even at n_iter=1; subsample it
    # rather than let total fits (grid_size x n_iter) grow unbounded.
    total_budget = resolve_total_fit_budget(model_name, search_budget_profile)
    max_discrete = max(1, total_budget // n_iter)
    if len(discrete_points) > max_discrete:
        rng = np.random.RandomState(random_state)
        keep = sorted(rng.choice(len(discrete_points), size=max_discrete, replace=False))
        discrete_points = [discrete_points[i] for i in keep]

    if derive_point_params is not None:
        pre_cache: Dict[Tuple, np.ndarray] = {}
        derived_points = []
        for point in discrete_points:
            key = _preprocessing_key(point)
            if key not in pre_cache:
                try:
                    pre_cache[key] = _preprocessed_matrix(pipeline, point, X)
                except Exception:
                    pre_cache[key] = np.asarray(X, dtype=float)
            derived_points.append({**point, **derive_point_params(pre_cache[key], point)})
        discrete_points = derived_points

    if model_name == 'Spectral Clustering' and continuous_grid:
        results = _run_spectral_search(
            pipeline, discrete_points, continuous_grid, n_iter, X, model_name, random_state, n_jobs,
        )
    else:
        def _best_for_point(base_params):
            if model_name == 'OPTICS' and continuous_grid:
                return _best_optics_for_point(
                    pipeline, base_params, continuous_grid, n_iter, X, model_name, random_state,
                )
            draws = (
                list(ParameterSampler(continuous_grid, n_iter=n_iter, random_state=random_state))
                if continuous_grid else [{}]
            )
            best, best_key = None, None
            for draw in draws:
                result = _fit_clustering_candidate(pipeline, {**base_params, **draw}, X, model_name)
                if result is None:
                    continue
                key = _clustering_selection_key(model_name, result[2])
                if np.isfinite(key[1]) and (best_key is None or key > best_key):
                    best_key, best = key, result
            return best

        results = Parallel(n_jobs=n_jobs)(
            delayed(_best_for_point)(point) for point in discrete_points
        )
    results = [r for r in results if r is not None]
    if not results:
        raise RuntimeError(
            f'No {model_name} candidate passed the validity filters (at least 2 clusters, '
            f'smallest cluster >= {MIN_CLUSTER_SIZE}, noise <= {MAX_NOISE_FRACTION:.0%} for '
            'density models), or every fit failed.'
            + (
                ' On wide data without dimensionality reduction, min_samples (scaled to the '
                'feature count) may exceed the cluster sizes.'
                if model_name in _CLUSTERING_DENSITY_MODELS else ''
            )
        )
    valid_results = [r for r in results if _candidate_is_valid(model_name, r[2])]
    if not valid_results:
        raise RuntimeError(f'No {model_name} candidate passed the validity filters.')
    if model_name == 'Gaussian Mixture Model' or model_name in _CLUSTERING_DENSITY_MODELS:
        criterion = 'DISCO' if model_name in _CLUSTERING_DENSITY_MODELS else '-BIC'
        scored = [r for r in valid_results if np.isfinite(_clustering_selection_score(model_name, r[2]))]
        if not scored:
            raise RuntimeError(
                f'{criterion} could not be computed for any valid {model_name} candidate.'
            )
        best_pipeline, best_params, best_metrics = max(
            scored, key=lambda r: _clustering_selection_key(model_name, r[2]),
        )
        logger.info(
            f'[CLUSTERING] Selected {model_name} candidate by {criterion}: '
            f'{_clustering_selection_score(model_name, best_metrics):.4f}.'
        )
    else:
        best_pipeline, best_params, _best_metrics = _select_centroid_candidate(valid_results)
    return _ClusteringSearchResult(best_pipeline, best_params)


from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_METHOD_GRID,
    SEARCH_METHOD_RANDOM,
    normalize_search_method,
    DEFAULT_RANDOM_SEARCH_N_ITER,
    coerce_random_search_n_iter,
    resolve_random_search_n_iter,
    DEFAULT_SEARCH_BUDGET_PROFILE,
    normalize_search_budget_profile,
    apply_search_budget_to_param_grid,
)


_INTERNAL_RESULT_COLUMNS = frozenset({
    'labels',
    'best_params',
    'storage_id',
    'model_dir',
    'assignments_path',
    'profiles_path',
})

# Fat / redundant fields must not cross Parallel gather (Survival-style slim IPC).
# Labels are already on disk in the assignments CSV.
_CLUSTERING_IPC_EXCLUDE_KEYS = frozenset({
    'labels',
})
_CLUSTERING_COMBO_STATUS_KEY = '__combo_status__'
_CLUSTERING_COMBO_STATUS_FAILED = 'failed'
_CLUSTERING_FAILURE_REASON_KEY = 'Failure Reason'
_FAILED_COMBINATIONS_FILENAME = 'Failed_Combinations.csv'
_FAILED_COMBINATIONS_ABORT_THRESHOLD = 0.85


def slim_clustering_result_for_ipc(result: Optional[Dict]) -> Optional[Dict]:
    """Drop heavy arrays before pickling combination results back to the parent."""
    if result is None:
        return None
    if not result:
        return {}
    return {
        key: value
        for key, value in result.items()
        if key not in _CLUSTERING_IPC_EXCLUDE_KEYS
    }


def build_failed_combination_result(
    *,
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation_algorithm: str,
    reason: str,
    cleaning_method: Optional[str] = None,
    exception_type: Optional[str] = None,
    stage: Optional[str] = None,
    dimensionality_reduction: str = FEATURE_PIPELINE_METHOD_NONE,
    feature_pipeline: Optional[str] = None,
) -> Dict[str, Any]:
    """Structured failed-combo payload so partial failures are visible to users."""
    return {
        _CLUSTERING_COMBO_STATUS_KEY: _CLUSTERING_COMBO_STATUS_FAILED,
        'Clustering Model': model_name,
        'Cleaning Method': cleaning_method,
        'Feature Selection': feature_selection,
        'Dimensionality Reduction': dimensionality_reduction,
        'Feature Pipeline': feature_pipeline or format_feature_pipeline(
            feature_selection, {}, dimensionality_reduction, {},
        ),
        'Imputation Algorithm': imputation_algorithm,
        'Scaling Method': scaling_method,
        'Exception Type': str(exception_type or ''),
        'Stage': str(stage or ''),
        _CLUSTERING_FAILURE_REASON_KEY: str(reason or 'Unknown error'),
    }


class SearchMethodClustering:
    """Combinatorial search for clustering pipelines."""

    def __init__(
        self,
        output_folder: str,
        imputation_methods: Sequence,
        scaling_methods: Sequence,
        feature_selection_algorithms: Sequence,
        clustering_models_to_use: Dict[str, Dict],
        search_method: str = SEARCH_METHOD_RANDOM,
        selected_plots: Optional[List[str]] = None,
        cleaning_method: Optional[str] = None,
        cleaning_feature_level_method: Optional[str] = None,
        cleaning_run_kwargs: Optional[Dict[str, Any]] = None,
        correlation_analysis: bool = False,
        correlation_method: str = 'pearson',
        correlation_threshold: float = 0.99,
        random_state: int = DEFAULT_RANDOM_STATE,
        search_budget_profile=None,
        random_search_n_iter=None,
        n_jobs_outer=None,
        n_jobs_inner=None,
        n_jobs_outer_ram_cap=None,
        cpu_budget=None,
        blas_threads=None,
        adaptive_throttle_enabled: bool = True,
        ram_percent=None,
        cpu_percent=None,
        cv_splits=None,
        ram_critical: bool = False,
        ground_truth_column: Optional[str] = None,
        dimensionality_reduction_algorithms: Optional[Sequence] = None,
        global_cluster_count_config: Optional[Dict[str, Any]] = None,
    ):
        self.method = normalize_search_method(search_method)
        self.search_budget_profile = normalize_search_budget_profile(
            search_budget_profile or DEFAULT_SEARCH_BUDGET_PROFILE
        )
        self.random_search_n_iter = (
            DEFAULT_RANDOM_SEARCH_N_ITER
            if random_search_n_iter is None
            else resolve_random_search_n_iter(
                random_search_n_iter, default=DEFAULT_RANDOM_SEARCH_N_ITER,
            )
        )
        # Kept for main_window API parity; clustering plots are Visualization-only.
        self.selected_plots = selected_plots or []
        self.imputation_methods = list(imputation_methods)
        self.scaling_methods = list(scaling_methods)
        self.feature_selection_algorithms = list(feature_selection_algorithms)
        # None = derive DR from mixed FS list (transitional GUI). Explicit list
        # (including empty, which becomes None-only) comes from the sequential DR panel.
        self.dimensionality_reduction_algorithms = (
            None
            if dimensionality_reduction_algorithms is None
            else list(dimensionality_reduction_algorithms)
        )
        self.clustering_models_to_use = clustering_models_to_use
        self.global_cluster_count_config = global_cluster_count_config or {}
        self.output_folder = output_folder
        self.cleaning_method = cleaning_method
        self.cleaning_feature_level_method = cleaning_feature_level_method
        self.cleaning_run_kwargs = dict(cleaning_run_kwargs or {})
        self.cleaning_report = {}
        self.correlation_analysis = correlation_analysis
        self.correlation_method = correlation_method
        self.correlation_threshold = correlation_threshold
        self.random_state = random_state
        # Hint for parallel planning only (Clustering uses full-data search, not k-fold CV).
        try:
            self.cv_splits = max(2, int(cv_splits)) if cv_splits is not None else 2
        except (TypeError, ValueError):
            self.cv_splits = 2
        self.n_jobs_outer = n_jobs_outer
        self.n_jobs_inner = n_jobs_inner
        self.n_jobs_outer_ram_cap = n_jobs_outer_ram_cap
        self.cpu_budget = cpu_budget
        self.blas_threads = blas_threads
        self.adaptive_throttle_enabled = bool(adaptive_throttle_enabled)
        try:
            self.ram_percent = float(ram_percent) if ram_percent is not None else None
        except (TypeError, ValueError):
            self.ram_percent = None
        try:
            self.cpu_percent = float(cpu_percent) if cpu_percent is not None else None
        except (TypeError, ValueError):
            self.cpu_percent = None
        self.ram_critical = bool(ram_critical)
        print(
            f"[CONFIG] Parallelism: up to {n_jobs_outer} combinations at once"
            + (f"; up to {n_jobs_inner} search workers per combination" if n_jobs_inner else "")
        )
        print(f'[CONFIG] Search Budget: {self.search_budget_profile}')
        if self.method == SEARCH_METHOD_RANDOM:
            print(f'[CONFIG] Random Search iterations: {self.random_search_n_iter}')
        if self.adaptive_throttle_enabled:
            print(
                '[CONFIG] Adaptive parallelism enabled '
                '(CPU idle raises outer to capacity with inner >= 2; RAM red shrinks outer).'
            )
        self.clustering_registry = ClusteringModels()
        self.results_list: List[dict] = []

        self.prepared_data = load_dataframe_from_output_dir(output_folder)
        if self.prepared_data is None:
            raise ValueError(
                f'Failed to load data from {os.path.join(output_folder, "final_file.csv")}'
            )
        self.ground_truth_column, self.y_true = resolve_ground_truth_column(
            self.prepared_data,
            ground_truth_column,
        )
        exclude_columns = [self.ground_truth_column] if self.ground_truth_column else None
        self.X = build_feature_matrix(self.prepared_data, exclude_columns=exclude_columns)
        self.run_outlier_cleaning()
        if self.ground_truth_column:
            print(
                f'[CLUSTERING] Benchmark label column: {self.ground_truth_column} '
                '(evaluation only; excluded from features)'
            )
        # Clustering has no supervised train/test split; correlation UI is disabled in the GUI.
        if self.correlation_analysis:
            self.run_correlation_analysis()
        self.search_algorithm()

    def run_outlier_cleaning(self):
        """Outlier rules and missing-value thresholds on the whole (encoded)
        dataset: the same function supervised tasks fit on their training split."""
        method = self.cleaning_feature_level_method
        method_active = bool(method) and str(method).strip().lower() not in (
            '', 'none', 'no', 'skip', 'n/a',
        )
        kwargs = self.cleaning_run_kwargs
        threshold_active = bool(
            kwargs.get('row_missing_pct_enabled') or kwargs.get('col_missing_pct_enabled')
        )
        if not method_active and not kwargs.get('sample_level_method') and not threshold_active:
            return
        from shared.data.data_clean import (
            apply_train_fitted_outlier_cleaning,
            load_categorical_missing_groups,
            save_cleaning_report,
        )

        n_before = self.X.shape
        prev_feature_cols = list(self.X.columns)
        X, _, _, self.cleaning_report = apply_train_fitted_outlier_cleaning(
            self.X, None, None,
            method=method,
            categorical_groups=load_categorical_missing_groups(self.output_folder),
            **kwargs,
        )
        keep = X.index
        # Positions of the kept rows in final_file.csv / sample_id.csv.
        self.kept_rows = self.X.index.get_indexer(keep)
        self.cleaning_report['dropped_row_positions'] = np.setdiff1d(
            np.arange(n_before[0]), self.kept_rows,
        ).tolist()
        self.X = X.reset_index(drop=True)
        self.prepared_data = self.prepared_data.loc[keep].reset_index(drop=True)
        # assignments.csv / feature plots read prepared_data: drop removed feature
        # columns and copy outlier-masked values from cleaned X.
        dropped_features = [c for c in prev_feature_cols if c not in self.X.columns]
        if dropped_features:
            self.prepared_data = self.prepared_data.drop(
                columns=[c for c in dropped_features if c in self.prepared_data.columns],
            )
        for col in self.X.columns:
            self.prepared_data[col] = self.X[col].to_numpy()
        if self.y_true is not None:
            self.y_true = self.y_true.loc[keep].reset_index(drop=True)
        print(f'[CLEANING] Clustering data: {n_before} -> {self.X.shape} (rows, features).')
        save_cleaning_report(self.output_folder, self.cleaning_report)

    def _add_assignment_id_columns(self, assignments: pd.DataFrame) -> None:
        """Prepend sample_id and final_file_row, mapped through the rows kept by cleaning."""
        from shared.data.sample_id import load_sample_id_sidecar

        kept = getattr(self, 'kept_rows', None)
        rows = np.arange(len(assignments)) if kept is None else np.asarray(kept)
        sample_col, row_col = ASSIGNMENT_ID_COLUMNS
        assignments.insert(0, row_col, rows)
        sample_ids, _manifest = load_sample_id_sidecar(self.output_folder)
        if sample_ids is not None and len(rows) and len(sample_ids) > rows.max():
            assignments.insert(0, sample_col, sample_ids.to_numpy()[rows])

    def run_correlation_analysis(self):
        """Clustering does not run correlation filtering (no train/test split / no outcome)."""
        if not self.correlation_analysis:
            return
        print(
            '[CORRELATION] Skipping correlation analysis in Clustering mode '
            '(requires a supervised train split; not available here).'
        )
        self.correlation_analysis = False

    def run_single_combination(
        self,
        impute_strategy,
        impute_method,
        scaling_method,
        feature_selection,
        dimensionality_reduction,
        model_name,
        model_estimator,
    ) -> Optional[dict]:
        combo_impute = combine_imputation_method_strategy(impute_method, impute_strategy)
        feature_pipeline = format_feature_pipeline(
            feature_selection, {}, dimensionality_reduction, {},
        )
        if feature_selection not in CLUSTERING_FEATURE_SELECTION_METHODS:
            reason = (
                f'{feature_selection} is not a Clustering Feature Selection method; '
                f'use one of: {list(CLUSTERING_FEATURE_SELECTION_METHODS)}'
            )
            print(
                f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                f'{scaling_method} / {combo_impute}): {reason}'
            )
            return build_failed_combination_result(
                model_name=model_name,
                feature_selection=feature_selection,
                dimensionality_reduction=dimensionality_reduction,
                feature_pipeline=feature_pipeline,
                scaling_method=scaling_method,
                imputation_algorithm=combo_impute,
                reason=reason,
                cleaning_method=self.cleaning_method,
                exception_type='ValueError',
                stage='feature selection validation',
            )
        if dimensionality_reduction not in CLUSTERING_DIM_REDUCTION_METHODS:
            reason = (
                f'{dimensionality_reduction} is not a Clustering Dimensionality Reduction '
                f'method; use one of: {list(CLUSTERING_DIM_REDUCTION_METHODS)}'
            )
            print(
                f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                f'{scaling_method} / {combo_impute}): {reason}'
            )
            return build_failed_combination_result(
                model_name=model_name,
                feature_selection=feature_selection,
                dimensionality_reduction=dimensionality_reduction,
                feature_pipeline=feature_pipeline,
                scaling_method=scaling_method,
                imputation_algorithm=combo_impute,
                reason=reason,
                cleaning_method=self.cleaning_method,
                exception_type='ValueError',
                stage='dimensionality reduction validation',
            )
        if not is_valid_fs_dr_pair(feature_selection, dimensionality_reduction):
            reason = (
                'Laplacian Score requires Dimensionality Reduction = None '
                '(neighbourhood-preserving selection must not be recompressed).'
            )
            print(
                f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                f'{scaling_method} / {combo_impute}): {reason}'
            )
            return build_failed_combination_result(
                model_name=model_name,
                feature_selection=feature_selection,
                dimensionality_reduction=dimensionality_reduction,
                feature_pipeline=feature_pipeline,
                scaling_method=scaling_method,
                imputation_algorithm=combo_impute,
                reason=reason,
                cleaning_method=self.cleaning_method,
                exception_type='ValueError',
                stage='feature pipeline validation',
            )

        from shared.results.results_format import RUN_TIME_COLUMN, combination_run_seconds, combination_timer_start
        total_start = combination_timer_start()
        impute_params = next(
            (p for s, m, p in self.imputation_methods if s == impute_strategy and m == impute_method),
            {},
        )
        scaling_params = next((p for m, p in self.scaling_methods if m == scaling_method), {})
        fs_params = next((p for m, p in self.feature_selection_algorithms if m == feature_selection), {})
        dr_source = (
            self.dimensionality_reduction_algorithms
            if self.dimensionality_reduction_algorithms is not None
            else self.feature_selection_algorithms
        )
        dr_params = next((p for m, p in dr_source if m == dimensionality_reduction), {})
        model_params = self.clustering_models_to_use.get(model_name, {})
        ok_count, count_reason = validate_global_cluster_count(
            self.global_cluster_count_config,
            n_samples=int(self.X.shape[0]),
        )
        if not ok_count:
            print(
                f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                f'{scaling_method} / {combo_impute}): {count_reason}'
            )
            return build_failed_combination_result(
                model_name=model_name,
                feature_selection=feature_selection,
                dimensionality_reduction=dimensionality_reduction,
                feature_pipeline=feature_pipeline,
                scaling_method=scaling_method,
                imputation_algorithm=combo_impute,
                reason=count_reason,
                cleaning_method=self.cleaning_method,
                exception_type='ValueError',
                stage='cluster count validation',
            )
        ok_dbscan, dbscan_reason = validate_fixed_dbscan_params(
            model_name,
            model_params,
            n_samples=int(self.X.shape[0]),
        )
        if not ok_dbscan:
            print(
                f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                f'{scaling_method} / {combo_impute}): {dbscan_reason}'
            )
            return build_failed_combination_result(
                model_name=model_name,
                feature_selection=feature_selection,
                dimensionality_reduction=dimensionality_reduction,
                feature_pipeline=feature_pipeline,
                scaling_method=scaling_method,
                imputation_algorithm=combo_impute,
                reason=dbscan_reason,
                cleaning_method=self.cleaning_method,
                exception_type='ValueError',
                stage='DBSCAN density validation',
            )
        merged_fs = merge_feature_selection_params(feature_selection, fs_params)
        if (
            feature_selection == FEATURE_SELECTION_METHOD_NONE
            or is_identity_feature_selection(feature_selection)
        ):
            n_features = 'max'
        else:
            n_features = merged_fs.get('n_features', min(10, self.X.shape[1]))
        _fs_strip = {'n_features', *FEATURE_COUNT_PARAM_KEY.values(), *FEATURE_SELECTION_UI_STRIP_KEYS}
        fs_params_clean = {k: v for k, v in merged_fs.items() if k not in _fs_strip}

        forced_dr = coerce_dr_for_feature_selection(feature_selection, dimensionality_reduction)
        merged_dr = merge_feature_selection_params(forced_dr, dr_params)
        if (
            forced_dr == FEATURE_SELECTION_METHOD_NONE
            or is_identity_feature_selection(forced_dr)
        ):
            dr_n_features = 'max'
        else:
            dr_n_features = merged_dr.get('n_features', min(10, self.X.shape[1]))
        dr_params_clean = {k: v for k, v in merged_dr.items() if k not in _fs_strip}
        feature_pipeline = format_feature_pipeline(
            feature_selection, fs_params, forced_dr, dr_params,
        )

        bare_model_params = {
            k.replace('clustering_model__', ''): v
            for k, v in strip_cluster_count_ui_keys(model_params).items()
            if k.replace('clustering_model__', '') not in ('clustering_model', 'model_name')
        }
        if bare_model_params:
            model_estimator.set_params(**bare_model_params)

        from shared.pipeline.pipeline_cache import (
            make_pipeline_memory,
            pipeline_cache_dir,
        )

        # One cache per run: each preprocessing step is fitted once per upstream
        # configuration and shared by all combinations (cleared at search end).
        pipeline_memory = make_pipeline_memory(pipeline_cache_dir(self.output_folder))
        if pipeline_memory is not None:
            print(
                '[CLUSTERING] Pipeline step cache enabled '
                '(impute/scale/FS/DR fitted once, shared by all combinations)'
            )

        search = None
        pipeline = ClusteringMainPipeline.get_pipeline(
            impute_strategy,
            impute_method,
            impute_params,
            scaling_method,
            scaling_params,
            feature_selection,
            fs_params_clean,
            model_estimator,
            n_features,
            memory=pipeline_memory,
            dimensionality_reduction=forced_dr,
            dr_params=dr_params_clean,
            dr_n_features=dr_n_features,
        )

        derive_point_params = None
        # Discrete grid for every param; genuinely continuous ones
        # (gini_threshold, xi, min_cluster_size, gamma) swapped for their
        # distribution form, sampled per grid point in the search below.
        combined_param_grid = apply_search_budget_to_param_grid(
            self.clustering_registry.param_grids.get(model_name, {}).copy(),
            self.search_budget_profile,
        )
        continuous_dist = self.clustering_registry.param_distributions.get(model_name, {})
        for key in CLUSTERING_CONTINUOUS_PARAM_KEYS:
            if key in combined_param_grid and key in continuous_dist:
                combined_param_grid[key] = continuous_dist[key]
        # Number of clusters is a single, user-visible page-level control
        # (Auto range or Fixed value), applied uniformly across models.
        combined_param_grid = apply_global_cluster_count_to_grid(
            combined_param_grid,
            model_name,
            self.global_cluster_count_config,
            n_samples=len(self.X),
        )
        # eps / threshold are absolute distances, meaningless as a fixed
        # literal grid across datasets of different scale. Derive them from
        # the imputed, scaled, FS and DR space instead (skipped if the user
        # pinned eps below; that override still wins via the fixed-DBSCAN
        # step next). min_samples is scaled to that same space's feature
        # count instead of a flat grid that ignores dimensionality.
        if model_name in ('DBSCAN', 'OPTICS', 'Birch'):
            try:
                X_pre = pipeline[:-1].fit_transform(self.X)
                n_dims = X_pre.shape[1]
            except Exception:
                X_pre, n_dims = self.X, self.X.shape[1]
            # HDBSCAN is excluded on purpose: its min_samples stays at the
            # default (None, which equals min_cluster_size), so min_cluster_size
            # remains the single knob, as the algorithm intends.
            if model_name in ('DBSCAN', 'OPTICS'):
                ms_candidates = dimensionality_scaled_min_samples(n_dims, n_rows=len(X_pre))
                combined_param_grid['clustering_model__min_samples'] = ms_candidates
                logger.info(f'[CLUSTERING] {model_name} min_samples candidates: {ms_candidates} (D={n_dims}).')
            if model_name == 'DBSCAN' and get_fixed_dbscan_eps(model_params) is None:
                # eps = scale x the k-distance knee of each candidate's own
                # min_samples (k) and own preprocessed matrix; the grid holds the scales.
                combined_param_grid['clustering_model__eps'] = list(DBSCAN_EPS_KNEE_SCALES)

                def derive_point_params(X_point, point):
                    k = int(point.get('clustering_model__min_samples', 5))
                    scale = float(point.get('clustering_model__eps', 1.0))
                    return {'clustering_model__eps': scale * k_distance_knee_eps(X_point, k=k)}
            if model_name == 'Birch':
                combined_param_grid['clustering_model__threshold'] = list(BIRCH_THRESHOLD_NN_SCALES)

                def derive_point_params(X_point, point):
                    scale = float(point.get('clustering_model__threshold', 1.0))
                    return {
                        'clustering_model__threshold': scale * nearest_neighbor_distance_scale(X_point),
                    }
        # Fixed-DBSCAN collapses eps/min_samples to single-element lists (works
        # for both discrete grids and scipy distribution spaces).
        combined_param_grid = apply_fixed_dbscan_params_to_grid(
            combined_param_grid,
            model_name,
            model_params,
        )
        combined_param_grid.update(
            clustering_preprocessing_grid(model_name, impute_method, scaling_method)
        )

        # Inner parallelism matches Regression/Classification Resource Usage.
        search = None
        try:
            with sklearn_search_backend(self.n_jobs_inner) as n_jobs:
                search = run_clustering_hyperparam_search(
                    pipeline, combined_param_grid, model_name, self.X,
                    n_jobs=n_jobs, random_state=self.random_state,
                    search_budget_profile=self.search_budget_profile,
                    derive_point_params=derive_point_params,
                )
        except Exception as exc:
            birch_fallback_ok = (
                model_name == 'Birch'
                and _is_birch_subcluster_failure(exc)
            )
            if not birch_fallback_ok:
                print(
                    f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                    f'{scaling_method} / {combo_impute}): {exc}'
                )
                return build_failed_combination_result(
                    model_name=model_name,
                    feature_selection=feature_selection,
                    dimensionality_reduction=forced_dr,
                    feature_pipeline=feature_pipeline,
                    scaling_method=scaling_method,
                    imputation_algorithm=combo_impute,
                    reason=str(exc),
                    cleaning_method=self.cleaning_method,
                    exception_type=type(exc).__name__,
                    stage='hyperparameter search',
                )
            print(
                f'[CLUSTERING] Birch combo hit subcluster/n_clusters mismatch; '
                f'retrying with n_clusters=None ({feature_pipeline} / '
                f'{scaling_method} / {combo_impute}).'
            )
            try:
                with sklearn_search_backend(self.n_jobs_inner) as n_jobs:
                    fallback_grid = _birch_safe_fallback_grid(combined_param_grid)
                    search = run_clustering_hyperparam_search(
                        pipeline, fallback_grid, model_name, self.X,
                        n_jobs=n_jobs, random_state=self.random_state,
                        search_budget_profile=self.search_budget_profile,
                        derive_point_params=derive_point_params,
                    )
            except Exception as retry_exc:
                print(
                    f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                    f'{scaling_method} / {combo_impute}) after Birch fallback: {retry_exc}'
                )
                return build_failed_combination_result(
                    model_name=model_name,
                    feature_selection=feature_selection,
                    dimensionality_reduction=forced_dr,
                    feature_pipeline=feature_pipeline,
                    scaling_method=scaling_method,
                    imputation_algorithm=combo_impute,
                    reason=str(retry_exc),
                    cleaning_method=self.cleaning_method,
                    exception_type=type(retry_exc).__name__,
                    stage='hyperparameter search (Birch fallback)',
                )

        best_pipeline = getattr(search, 'best_estimator_', None) if search is not None else None
        if best_pipeline is None:
            reason = 'No valid fitted estimator (best_estimator_ is None).'
            print(
                f'[CLUSTERING] Failed combo ({model_name} / {feature_pipeline} / '
                f'{scaling_method} / {combo_impute}): {reason}'
            )
            return build_failed_combination_result(
                model_name=model_name,
                feature_selection=feature_selection,
                dimensionality_reduction=forced_dr,
                feature_pipeline=feature_pipeline,
                scaling_method=scaling_method,
                imputation_algorithm=combo_impute,
                reason=reason,
                cleaning_method=self.cleaning_method,
                exception_type='',
                stage='model fit',
            )

        search_best_params = getattr(search, 'best_params_', None) or {}
        labels = fitted_cluster_labels(best_pipeline)
        # Rank/search metrics must use the same space the clusterer saw
        # (impute, scale, FS, DR), not the raw input matrix.
        X_transformed = clustering_feature_matrix_for_metrics(best_pipeline, self.X)
        cluster_step = None
        if hasattr(best_pipeline, 'named_steps'):
            cluster_step = best_pipeline.named_steps.get('clustering_model')
        metrics = compute_internal_metrics(
            X_transformed,
            labels,
            model_name=model_name,
            fitted_estimator=cluster_step,
        )
        try:
            metrics['DISCO'] = disco_score(X_transformed, labels)
        except Exception as exc:
            logger.warning(f'[CLUSTERING] DISCO failed for {model_name} final candidate: {exc}')
            metrics['DISCO'] = float('nan')
        # Rows DISCO used; fewer than the dataset's rows = fixed-subsample estimate.
        metrics['DISCO Rows'] = disco_rows(len(labels))
        metrics['DBCV'] = _final_candidate_dbcv(X_transformed, labels, model_name)
        dbcv_rows = dbcv_subsample_index(labels)
        # Rows DBCV used; fewer than the dataset's rows = stratified-subsample estimate.
        metrics['DBCV Rows'] = int(len(labels) if dbcv_rows is None else len(dbcv_rows))
        if self.y_true is not None:
            metrics.update(compute_external_metrics(self.y_true, labels))

        # t-SNE/UMAP for the Visualization plots: not part of the model's run time.
        manifold_start = time.perf_counter()
        ensure_manifold_sweep_cached(
            self.output_folder, X_transformed,
            feature_selection=feature_selection,
            scaling_method=scaling_method,
            imputation=combo_impute,
            dimensionality_reduction=forced_dr,
        )
        manifold_seconds = time.perf_counter() - manifold_start

        storage_id = pipeline_storage_id(
            model_name,
            feature_selection,
            scaling_method,
            combo_impute,
            dimensionality_reduction=forced_dr,
        )
        model_dir = model_output_dir(self.output_folder, model_name)
        os.makedirs(model_dir, exist_ok=True)

        # Cleaned features (outlier-masked / column-dropped), not pre-cleaning final_file.
        assignments = self.X.copy()
        if (
            self.ground_truth_column
            and self.ground_truth_column in self.prepared_data.columns
            and self.ground_truth_column not in assignments.columns
        ):
            assignments[self.ground_truth_column] = (
                self.prepared_data[self.ground_truth_column].to_numpy()
            )
        assignments['cluster'] = labels
        self._add_assignment_id_columns(assignments)
        assignments_path = assignments_csv_path(model_dir, storage_id)
        assignments.to_csv(assignments_path, index=True)

        # Profiles stay on cleaned numeric columns for interpretability.
        profiles = build_cluster_profiles(self.X, labels)
        profiles_path = profiles_csv_path(model_dir, storage_id)
        profiles.to_csv(profiles_path, index=False)

        X_features = transformed_features_dataframe(
            best_pipeline, self.X, X_transformed=X_transformed,
        )
        try:
            X_features.to_csv(
                transformed_features_csv_path(model_dir, storage_id),
                index=True,
            )
        except Exception as exc:
            print(f'[CLUSTERING] Could not save transformed features for {storage_id}: {exc}')

        row = {
            'Clustering Model': model_name,
            'Applicable Metrics': format_applicable_metrics(
                model_name,
                include_external=self.y_true is not None,
            ),
            'Cleaning Method': self.cleaning_method,
            'Feature Selection': feature_selection,
            'Dimensionality Reduction': forced_dr,
            'Feature Pipeline': feature_pipeline,
            'Imputation Algorithm': combo_impute,
            'Scaling Method': scaling_method,
            'Best parameters': format_best_parameters(search_best_params),
            'best_params': search_best_params,
            'storage_id': storage_id,
            'model_dir': model_dir,
            'assignments_path': assignments_path,
            'profiles_path': profiles_path,
            **metrics,
        }
        if self.ground_truth_column:
            # Kept in assignments.csv for comparison; plots leave it out of the features.
            row['Benchmark Column'] = self.ground_truth_column
        # Plots are Visualization-only (live from assignments / transformed /
        # profiles CSVs). Search never writes diagnostic PNGs.
        # Slim return: metrics + paths only (labels stay in assignments CSV).
        row[RUN_TIME_COLUMN] = round(combination_run_seconds(total_start) - manifold_seconds, 3)
        print(
            f"[Timing] {model_name}, {feature_pipeline}, {scaling_method}, "
            f"{combo_impute}: {RUN_TIME_COLUMN}={row[RUN_TIME_COLUMN]}"
        )

        # Durable per-combo metrics: survive crashes before Final_Results.csv.
        try:
            from shared.search.combo_results_store import write_combo_result
            write_combo_result(
                self.output_folder,
                storage_id,
                row,
                mode='clustering',
            )
        except Exception as exc:
            print(f'[COMBO RESULTS] Failed to persist combo metrics for {storage_id}: {exc}')

        return slim_clustering_result_for_ipc(row)

    def _write_failed_combinations_report(self, failed_rows: Sequence[Dict[str, Any]]) -> Optional[str]:
        """Persist failed combinations so users can see exactly what broke."""
        if not failed_rows:
            return None
        report_path = os.path.join(self.output_folder, _FAILED_COMBINATIONS_FILENAME)
        try:
            report_cols = [
                'Clustering Model',
                'Cleaning Method',
                'Feature Selection',
                'Dimensionality Reduction',
                'Feature Pipeline',
                'Imputation Algorithm',
                'Scaling Method',
                'Exception Type',
                'Stage',
                _CLUSTERING_FAILURE_REASON_KEY,
            ]
            df = pd.DataFrame([dict(row) for row in failed_rows])
            for col in report_cols:
                if col not in df.columns:
                    df[col] = ''
            df = df[report_cols]
            df.to_csv(report_path, index=False)
            print(
                f'[CLUSTERING] WARNING: {len(df)} combination(s) failed. '
                f'Report saved: {report_path}'
            )
            return report_path
        except Exception as exc:
            print(f'[CLUSTERING] Failed writing {_FAILED_COMBINATIONS_FILENAME}: {exc}')
            return None

    def search_algorithm(self):
        fs_algorithms, dr_algorithms = resolve_clustering_fs_dr_algorithms(
            self.feature_selection_algorithms,
            self.dimensionality_reduction_algorithms,
        )
        combinations: List[Tuple] = []
        for impute_strategy, impute_method, _ in self.imputation_methods:
            for scaling_method, _ in self.scaling_methods:
                for feature_selection, _ in fs_algorithms:
                    for dimensionality_reduction, _ in dr_algorithms:
                        if not is_valid_fs_dr_pair(feature_selection, dimensionality_reduction):
                            continue
                        for model_name in self.clustering_models_to_use:
                            model = build_clustering_estimator(model_name=model_name)
                            combinations.append(
                                (
                                    impute_strategy,
                                    impute_method,
                                    scaling_method,
                                    feature_selection,
                                    dimensionality_reduction,
                                    model_name,
                                    model,
                                )
                            )

        if not combinations:
            raise ValueError('No clustering combinations to evaluate.')

        model_counts: Dict[str, int] = {}
        for combo in combinations:
            model_counts[str(combo[5])] = model_counts.get(str(combo[5]), 0) + 1
        print(
            f'[CLUSTERING] Scheduling {len(combinations)} combination(s) across '
            f'{len(model_counts)} model(s): '
            + ', '.join(f'{name}x{n}' for name, n in model_counts.items())
        )
        print(
            f'[CLUSTERING] Feature pipeline: {len(fs_algorithms)} selection × '
            f'{len(dr_algorithms)} reduction method(s) '
            f'(Laplacian×DR≠None pairs skipped).'
        )

        balanced = clamp_parallel_jobs_to_combinations(
            self.n_jobs_outer,
            self.n_jobs_inner,
            len(combinations),
            cpu_budget=getattr(self, 'cpu_budget', None),
            ram_critical=bool(getattr(self, 'ram_critical', False)),
            cv_splits=getattr(self, 'cv_splits', None),
        )
        if (
            balanced['n_jobs_outer'] != self.n_jobs_outer
            or balanced['n_jobs_inner'] != self.n_jobs_inner
        ):
            print(
                f"[CONFIG] Rebalanced parallelism for {len(combinations)} combination(s): "
                f"outer {self.n_jobs_outer}->{balanced['n_jobs_outer']}, "
                f"inner {self.n_jobs_inner}->{balanced['n_jobs_inner']}"
            )
        self.n_jobs_outer = balanced['n_jobs_outer']
        self.n_jobs_inner = balanced['n_jobs_inner']
        from shared.search.parallel_config import configure_search_blas_limits
        blas_plan = configure_search_blas_limits(
            self.cpu_budget,
            self.n_jobs_outer,
            self.n_jobs_inner,
            force=True,
        )
        self.blas_threads = blas_plan.get('blas_threads', self.blas_threads)

        from shared.search.search_progress import (
            SearchCancelledError,
            init_search_progress,
            raise_if_search_cancelled,
            run_combination_with_progress,
        )

        log_parallel_mode_once(
            self.n_jobs_outer,
            self.n_jobs_inner,
            total_combinations=len(combinations),
        )
        init_search_progress(
            self.output_folder,
            len(combinations),
            max_parallel=self.n_jobs_outer,
        )
        from shared.pipeline.pipeline_cache import clear_pipeline_cache, pipeline_cache_dir

        # Durable progress is already in combo_results/*.json. Do not write
        # Final_Results.csv while the search is still running (that would look like
        # skipped models, especially with Fixed k). A lightweight cancel watcher
        # writes Final_Results.csv only when the Stop flag appears, so an OS kill
        # can still leave a usable file. Normal completion uses _export_results().
        import threading as _threading

        _save_stop_event = _threading.Event()

        def _export_on_cancel_loop(output_folder, stop_event, interval=2):
            from shared.search.search_progress import is_search_cancelled
            from shared.search.combo_results_store import (
                dataframe_from_combo_results,
                write_final_results_csv,
            )

            while not stop_event.wait(timeout=interval):
                if not is_search_cancelled(output_folder):
                    continue
                try:
                    disk_df = dataframe_from_combo_results(output_folder)
                    if disk_df is not None and not disk_df.empty:
                        rows = disk_df.to_dict('records')
                        df = format_final_results_dataframe(rows)
                        drop = [c for c in df.columns if c in _INTERNAL_RESULT_COLUMNS]
                        if drop:
                            df = df.drop(columns=drop)
                        write_final_results_csv(df, output_folder)
                        print(
                            '[CLUSTERING] Stop detected – wrote Final_Results.csv '
                            f'from {len(df)} completed combo(s).'
                        )
                except Exception as _exc:
                    print(f'[CLUSTERING] Cancel-time Final_Results.csv save failed: {_exc}')
                break

        _save_thread = _threading.Thread(
            target=_export_on_cancel_loop,
            args=(self.output_folder, _save_stop_event),
            daemon=True,
            name='ClusteringCancelExport',
        )
        _save_thread.start()

        try:
            results = run_combinations_with_adaptive_throttle(
                self,
                'clustering',
                combinations,
                self.run_single_combination,
                user_max_outer=self.n_jobs_outer,
                adaptive_throttle_enabled=getattr(self, 'adaptive_throttle_enabled', True),
                ram_percent=getattr(self, 'ram_percent', None),
                cpu_percent=getattr(self, 'cpu_percent', None),
                output_folder=self.output_folder,
            )
            raise_if_search_cancelled(self.output_folder)
            from shared.search.search_progress import report_search_post_combo_stage
            report_search_post_combo_stage(
                self.output_folder,
                'Gathering combination results',
                detail='Collecting clustering metrics…',
                force_percent=90,
            )
            shutdown_parallel_workers()

            failed_rows = [
                r for r in results
                if isinstance(r, dict)
                and r.get(_CLUSTERING_COMBO_STATUS_KEY) == _CLUSTERING_COMBO_STATUS_FAILED
            ]
            failed_report = self._write_failed_combinations_report(failed_rows)
            self.results_list = [
                r for r in results
                if isinstance(r, dict)
                and r.get(_CLUSTERING_COMBO_STATUS_KEY) != _CLUSTERING_COMBO_STATUS_FAILED
            ]
            if failed_rows:
                preview = '; '.join(
                    f"{r.get('Clustering Model', '?')} / "
                    f"{r.get('Feature Pipeline', r.get('Feature Selection', '?'))} / "
                    f"{r.get('Scaling Method', '?')} / "
                    f"{r.get('Imputation Algorithm', '?')}"
                    for r in failed_rows[:5]
                )
                more = '' if len(failed_rows) <= 5 else f' (+{len(failed_rows) - 5} more)'
                print(f'[CLUSTERING] Failed combinations: {preview}{more}')
            total_combinations = len(combinations)
            failed_ratio = (len(failed_rows) / total_combinations) if total_combinations else 0.0
            if failed_ratio > _FAILED_COMBINATIONS_ABORT_THRESHOLD:
                pct = round(failed_ratio * 100.0, 1)
                tail = (
                    f' See {failed_report} for failed combinations.'
                    if failed_report else ''
                )
                raise RuntimeError(
                    f'Aborting clustering search: {len(failed_rows)}/{total_combinations} '
                    f'combinations failed ({pct}%), exceeding the '
                    f'{int(_FAILED_COMBINATIONS_ABORT_THRESHOLD * 100)}% limit.'
                    + tail
                )
            if not self.results_list:
                tail = (
                    f' See {failed_report} for failed combinations.'
                    if failed_report else ''
                )
                raise ValueError(
                    'No clustering results were produced. '
                    'Select Feature Selection and/or Dimensionality Reduction '
                    '(each may be None).'
                    + tail
                )

            report_search_post_combo_stage(
                self.output_folder,
                'Writing Final_Results.csv',
                detail='Saving clustering Final_Results.csv…',
                force_percent=92,
            )
            self._export_results()
            report_search_post_combo_stage(
                self.output_folder,
                'Shutting down search workers',
                detail='Releasing parallel workers so the procedure can finish…',
                force_percent=94,
            )
            shutdown_parallel_workers(kill=True)
        except SearchCancelledError:
            # User clicked "Stop Procedure" mid-run.  Save whatever completed
            # combinations we have so they are not lost.
            shutdown_parallel_workers(kill=True)
            print('[CLUSTERING] Search cancelled by user – saving partial results…')
            try:
                self._export_results()
                print('[CLUSTERING] Partial Final_Results.csv written successfully.')
            except Exception as _exc:
                print(f'[CLUSTERING] Could not write partial results: {_exc}')
            raise
        finally:
            # Stop the cancel-export background thread.
            _save_stop_event.set()
            # Remove the run's shared pipeline cache after the search.
            from shared.pipeline.pipeline_cache import log_shared_cache_stats
            log_shared_cache_stats(pipeline_cache_dir(self.output_folder), 'CLUSTERING')
            clear_pipeline_cache(pipeline_cache_dir(self.output_folder))

    def _export_results(self):
        from shared.search.combo_results_store import (
            dataframe_from_combo_results,
            write_final_results_csv,
        )

        disk_df = dataframe_from_combo_results(self.output_folder)
        if disk_df is not None and not disk_df.empty:
            print(
                f'[CLUSTERING] Rebuilding Final_Results.csv from '
                f'{len(disk_df)} durable combo_results JSON file(s)'
            )
            rows = disk_df.to_dict('records')
        else:
            rows = self.results_list

        df = format_final_results_dataframe(rows)
        drop_cols = [c for c in df.columns if c in _INTERNAL_RESULT_COLUMNS]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        write_final_results_csv(df, self.output_folder)

        from shared.results.environment_manifest import build_environment_manifest
        from shared.data.external_columns import read_external_alignment

        config = {
            'schema_version': 3,
            'mode': 'clustering',
            'environment': build_environment_manifest(),
            'external_column_alignment': read_external_alignment(self.output_folder),
            # Clustering does not use the Grid/Random Search settings or the
            # registry distributions; describe the search it actually runs.
            'search_method': 'QuadML clustering search (see search_notes)',
            'search_budget_profile': self.search_budget_profile,
            'n_combinations': len(rows),
            'search_notes': [
                'Discrete hyperparameters are crossed exhaustively; continuous ones '
                'are sampled per discrete point, with the number of draws set by the '
                'budget profile. A grid larger than the fit budget is randomly '
                'subsampled (fixed seed).',
                'Data-derived values, computed on each candidate\'s preprocessed '
                'matrix: DBSCAN eps from the k-distance knee for its min_samples; '
                'DBSCAN/OPTICS min_samples from the number of dimensions (D+1, 2D, '
                '2D+1); Birch threshold from the nearest-neighbour distance scale; '
                'number of clusters over the global range set in the interface.',
                'Values actually used by each configuration: "Best Parameters" '
                'column of Final_Results.csv.',
            ],
        }
        try:
            with open(os.path.join(self.output_folder, 'clustering_config.json'), 'w', encoding='utf-8') as fh:
                json.dump(config, fh, indent=2)
        except OSError as exc:
            logger.warning(f'Could not write clustering run config: {exc}')

        print(f'[CLUSTERING] Saved Final_Results.csv ({len(df)} rows) to {self.output_folder}')

def main_search(
    output_folder,
    imputation_methods,
    scaling_methods,
    feature_selection_algorithms,
    clustering_models_to_use,
    search_method=SEARCH_METHOD_RANDOM,
    selected_plots=None,
    cleaning_method=None,
    cleaning_feature_level_method=None,
    cleaning_run_kwargs=None,
    correlation_analysis=False,
    correlation_method='pearson',
    correlation_threshold=0.99,
    random_state=DEFAULT_RANDOM_STATE,
    search_budget_profile=None,
    random_search_n_iter=None,
    n_jobs_outer=None,
    n_jobs_inner=None,
    n_jobs_outer_ram_cap=None,
    cpu_budget=None,
    blas_threads=None,
    adaptive_throttle_enabled=True,
    ram_percent=None,
    cpu_percent=None,
    cv_splits=None,
    ram_critical=False,
    ground_truth_column=None,
    dimensionality_reduction_algorithms=None,
    global_cluster_count_config=None,
    **_ignored,
):
    """Entry point used by the GUI worker thread."""
    logging.basicConfig(level=logging.INFO)
    SearchMethodClustering(
        output_folder=output_folder,
        imputation_methods=imputation_methods,
        scaling_methods=scaling_methods,
        feature_selection_algorithms=feature_selection_algorithms,
        dimensionality_reduction_algorithms=dimensionality_reduction_algorithms,
        clustering_models_to_use=clustering_models_to_use,
        search_method=search_method,
        selected_plots=selected_plots,
        cleaning_method=cleaning_method,
        cleaning_feature_level_method=cleaning_feature_level_method,
        cleaning_run_kwargs=cleaning_run_kwargs,
        correlation_analysis=correlation_analysis,
        correlation_method=correlation_method,
        correlation_threshold=correlation_threshold,
        random_state=random_state,
        search_budget_profile=search_budget_profile,
        random_search_n_iter=random_search_n_iter,
        n_jobs_outer=n_jobs_outer,
        n_jobs_inner=n_jobs_inner,
        n_jobs_outer_ram_cap=n_jobs_outer_ram_cap,
        cpu_budget=cpu_budget,
        blas_threads=blas_threads,
        adaptive_throttle_enabled=adaptive_throttle_enabled,
        ram_percent=ram_percent,
        cpu_percent=cpu_percent,
        cv_splits=cv_splits,
        ram_critical=ram_critical,
        ground_truth_column=ground_truth_column,
        global_cluster_count_config=global_cluster_count_config,
    )
