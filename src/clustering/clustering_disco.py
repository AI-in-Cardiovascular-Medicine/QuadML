# -*- coding: utf-8 -*-
"""
DISCO internal validity index for density-based clusterings with noise.

Beer, Krieger, Weber, Ritzert, Assent, Plant. "Internal Evaluation of
Density-Based Clusterings with Noise." ICLR 2026 (arXiv:2503.00127).
Written from Eqs. 1-8; matches the authors' code (github.com/pasiweber/DISCO)
to 4 decimals on the benchmark datasets.

Cluster points get Silhouette on the density-connectivity distance (dc-dist).
Noise points score only when sparser than every cluster (rho_sparse) and not
density-connected to any (rho_far). Score is the mean over all points, in
[-1, 1], deterministic. The dc-dist matrix depends only on data and mu, so it is
cached across candidate labelings. Above DISCO_SUBSAMPLE_SIZE rows DISCO uses a
fixed row subsample (core distances from all rows).
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors

# Paper default: core distance to the 5th nearest neighbour (point itself counted).
DISCO_MIN_POINTS = 5
# dc-dist is a dense n x n matrix: 3000 rows take about 72 MB.
DISCO_SUBSAMPLE_SIZE = 3000
_DISCO_RANDOM_STATE = 42
_CACHE_SIZE = 4

_cache: 'OrderedDict[Tuple, Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]]' = OrderedDict()
_cache_lock = threading.Lock()


def disco_subsample_index(n_rows: int, size: int = DISCO_SUBSAMPLE_SIZE) -> Optional[np.ndarray]:
    """Fixed rows DISCO is computed on (same for every candidate); None = all rows."""
    if n_rows <= size:
        return None
    rng = np.random.RandomState(_DISCO_RANDOM_STATE)
    return np.sort(rng.choice(n_rows, size=size, replace=False))


def core_distances(X: np.ndarray, min_points: int = DISCO_MIN_POINTS) -> np.ndarray:
    """kappa(x): Euclidean distance to the min_points-th nearest neighbour, x itself counted."""
    k = max(1, min(int(min_points), len(X)))
    dist, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return dist[:, -1]


def dc_distances(X: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """dc-dist (Eq. 1): minimax path over mutual reachability distances, i.e. the
    single-linkage cophenetic distance on max(kappa_i, kappa_j, d_ij)."""
    n = len(X)
    if n < 2:
        return np.zeros((n, n))
    d = pdist(X)
    i, j = np.triu_indices(n, 1)
    mrd = np.maximum(d, np.maximum(kappa[i], kappa[j]))
    return squareform(cophenet(linkage(mrd, 'single')))


def _disco_inputs(X: np.ndarray, min_points: int):
    """(subsample rows or None, kappa on those rows, dc-dist on those rows), cached per matrix."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    key = (X.shape, int(min_points), hashlib.blake2b(X.tobytes(), digest_size=16).hexdigest())
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    rows = disco_subsample_index(len(X))
    kappa = core_distances(X, min_points)
    X_use, kappa_use = (X, kappa) if rows is None else (X[rows], kappa[rows])
    value = (rows, kappa_use, dc_distances(X_use, kappa_use))
    with _cache_lock:
        _cache[key] = value
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return value


def _ratio(num: np.ndarray, other: np.ndarray) -> np.ndarray:
    """(num - other) / max(num, other); 0 where both are 0 (duplicate points)."""
    den = np.maximum(num, other)
    safe = np.where(den > 0, den, 1.0)
    return np.where(den > 0, (num - other) / safe, 0.0)


def disco_samples_from_dc(dc: np.ndarray, kappa: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Pointwise DISCO (Eqs. 3-8) given precomputed dc-dist and core distances."""
    labels = np.asarray(labels).ravel()
    noise = labels < 0
    clustered = ~noise
    ids = np.unique(labels[clustered])
    rho = np.zeros(len(labels))
    if ids.size == 0:
        return rho - 1.0  # only noise: no clustering value
    if ids.size >= 2:
        sub_labels = labels[clustered]
        if ids.size < sub_labels.size:
            # Eq. 4: Silhouette on dc-dist; singleton clusters score 0.
            rho[clustered] = silhouette_samples(
                dc[np.ix_(clustered, clustered)], sub_labels, metric='precomputed',
            )
    elif noise.any():
        # Eq. 8: one cluster plus noise, separation to the closest noise point.
        within = dc[np.ix_(clustered, clustered)].sum(axis=1) / max(int(clustered.sum()) - 1, 1)
        to_noise = dc[np.ix_(clustered, noise)].min(axis=1)
        rho[clustered] = _ratio(to_noise, within)
    # One cluster and no noise: rho stays 0.
    if noise.any():
        kappa_c = np.array([kappa[labels == c].max() for c in ids])
        sparse = _ratio(kappa[noise][:, None], kappa_c[None, :]).min(axis=1)        # Eq. 5
        to_cluster = np.stack([dc[np.ix_(noise, labels == c)].min(axis=1) for c in ids], axis=1)
        far = _ratio(to_cluster, kappa_c[None, :]).min(axis=1)                       # Eq. 6
        rho[noise] = np.minimum(sparse, far)                                         # Eq. 7
    return rho


def disco_score(X: np.ndarray, labels: np.ndarray, min_points: int = DISCO_MIN_POINTS) -> float:
    """Mean DISCO over all points (noise included); on a fixed subsample above DISCO_SUBSAMPLE_SIZE rows."""
    labels = np.asarray(labels).ravel()
    if len(labels) != len(X):
        raise ValueError('DISCO: labels and data have different lengths.')
    rows, kappa, dc = _disco_inputs(X, min_points)
    labels_use = labels if rows is None else labels[rows]
    return float(disco_samples_from_dc(dc, kappa, labels_use).mean())


def disco_rows(n_rows: int) -> int:
    """Rows DISCO is computed on for a dataset of n_rows."""
    rows = disco_subsample_index(n_rows)
    return int(n_rows if rows is None else len(rows))
