# -*- coding: utf-8 -*-
"""
Data cleaning, in two parts.

1. Hygiene (DataCleaner.clean_data, run_data_cleaning) runs on the whole file,
   after data_reading's column screen and before encoding, and fits nothing.
   It normalizes missing tokens and drops user-excluded columns, duplicate
   rows when enabled (record ID included, so rows differing only by ID are
   kept and reported) and all-missing rows, re-aligning sample IDs. Without a
   record ID, duplicate removal can collapse low-dimensional discrete tables
   and shift prevalence, so it can be disabled or confirmed when large.

2. Data-fitted cleaning runs on encoded data. Supervised searches fit it in
   each CV fold via FeatureOutlierTransformer (cell masking, column drops) and
   SampleOutlierSampler (row drops, imblearn Pipeline);
   apply_train_fitted_outlier_cleaning reuses them for clustering, reports and
   tests. Feature rules (IQR, Z-Score, Modified Z-Score) mask outlier cells on
   continuous features only. Sample detectors (Isolation Forest, LOF, DBSCAN,
   One-Class SVM) drop training rows, tuned to flag about
   TARGET_SAMPLE_OUTLIER_RATE (5%). Optional missing-value thresholds then drop
   columns (decided on train) and rows (per frame), counting each encoded
   categorical once.

Also holds the target-column helpers used by File Selection.
"""
import os
import re
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import numpy as np
from loguru import logger
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import RobustScaler
from scipy import stats
from itertools import product
from sklearn.utils.validation import check_is_fitted
from shared.data.data_reading import DataLoader, run_data_reading
from shared.data.categorical_preprocessing import detect_identifier_columns  # noqa: F401 (re-export)
from shared.data.sample_id import (
    detect_record_id_columns,
    extract_sample_id_series_from_dataframe,
    resolve_record_id_column,
    save_sample_id_artifacts,
    subset_sample_id_series,
)
from shared.data.missing_values import normalize_missing_values, read_csv_normalized, missing_value_report
from shared.app.random_seed import SEED

# Numeric columns with more distinct values count as continuous (duplicate-ID warning).
CONTINUOUS_MIN_DISTINCT_VALUES = 10
# Fraction of rows that would be dropped as exact duplicates before the GUI
# asks to confirm on a table without an ID.
DUPLICATE_COLLAPSE_WARN_FRACTION = 0.05
from scipy.stats import zscore
import matplotlib.pyplot as plt


def _binary_outcome_prevalence(df: pd.DataFrame, label_columns) -> Optional[float]:
    """Positive-class rate for a binary label/event column, else None."""
    cols = [c for c in (label_columns or []) if c in df.columns]
    if not cols:
        return None
    series = df[cols[0]].dropna()
    if series.empty:
        return None
    unique = pd.unique(series)
    if len(unique) != 2:
        return None
    for positive in (1, True, '1', 'true', 'yes', 'y', 'pos', 'positive', 'event'):
        for value in unique:
            if value == positive or str(value).strip().lower() == str(positive).lower():
                return float((series == value).mean())
    # Fall back to the lexicographically later label as the "positive" class.
    ordered = sorted(unique, key=lambda v: str(v))
    return float((series == ordered[-1]).mean())


def assess_exact_duplicate_collapse(
    df: pd.DataFrame,
    label_columns=None,
    columns_to_drop=None,
) -> Dict[str, Any]:
    """Count exact duplicate rows and optional binary prevalence before/after drop."""
    work = df
    drop = [c for c in (columns_to_drop or []) if c in work.columns]
    if drop:
        work = work.drop(columns=drop)
    rows_before = int(len(work))
    duplicate_rows = int(work.duplicated().sum()) if rows_before else 0
    fraction = (duplicate_rows / rows_before) if rows_before else 0.0
    prevalence_before = _binary_outcome_prevalence(work, label_columns)
    if duplicate_rows:
        after = work.drop_duplicates(keep='first')
        prevalence_after = _binary_outcome_prevalence(after, label_columns)
        rows_after = int(len(after))
    else:
        prevalence_after = prevalence_before
        rows_after = rows_before
    return {
        'rows_before': rows_before,
        'rows_after': rows_after,
        'duplicate_rows': duplicate_rows,
        'fraction': float(fraction),
        'percent': round(100.0 * fraction, 2),
        'prevalence_before': (
            None if prevalence_before is None else round(float(prevalence_before), 6)
        ),
        'prevalence_after': (
            None if prevalence_after is None else round(float(prevalence_after), 6)
        ),
    }


# Sample-level cleaners search their parameters automatically (SAMPLE_LEVEL_CLEANING_PARAM_GRIDS,
# not set by the user), keeping the combination whose outlier rate is closest to
# TARGET_SAMPLE_OUTLIER_RATE within the min/max outlier-rate bounds.
SAMPLE_LEVEL_CLEANING_METHODS = (
    'Isolation Forest',
    'Local Outlier Factor',
    'DBSCAN',
    'One-Class SVM',
)

FEATURE_LEVEL_CLEANING_METHODS = (
    'Interquartile Range',
    'Z-Score',
    'Modified Z-Score',
)

TARGET_SAMPLE_OUTLIER_RATE = 0.05
_MIN_SAMPLE_OUTLIER_RATE = 0.005
_MAX_SAMPLE_OUTLIER_RATE = 0.25


_FEATURE_LEVEL_PARAM_KEYS = (
    'constant_value',
    'threshold',
)

SAMPLE_LEVEL_CLEANING_PARAM_GRIDS = {
    'Isolation Forest': {
        'contamination': [0.01, 0.02, 0.05, 0.08, 0.10],
    },
    'Local Outlier Factor': {
        'n_neighbors': [10, 15, 20, 30, 40],
        'contamination': [0.01, 0.05, 0.10],
    },
    'DBSCAN': {
        # eps candidates are data-driven (k-distance percentiles); min_samples from this list
        # after clamping to n_samples.
        'min_samples': [5, 8, 10],
        'eps_percentile': [50, 60, 70, 80, 90],
    },
    'One-Class SVM': {
        'nu': [0.01, 0.05, 0.10, 0.15],
    },
}


def _sample_level_param_keys(method: str):
    grid = SAMPLE_LEVEL_CLEANING_PARAM_GRIDS.get(method, {})
    if method == 'DBSCAN':
        return ('eps', 'min_samples')
    return tuple(grid.keys())


def sample_level_kwargs_are_complete(method: str, kwargs: dict) -> bool:
    """True when the caller supplied every tunable key (manual override)."""
    if not kwargs:
        return False
    return all(k in kwargs for k in _sample_level_param_keys(method))


def _score_sample_outlier_rate(outlier_rate: float, target: float = TARGET_SAMPLE_OUTLIER_RATE) -> float:
    """Higher is better. Prefer rates near target; reject empty / mass-drop configs."""
    if outlier_rate < _MIN_SAMPLE_OUTLIER_RATE or outlier_rate > _MAX_SAMPLE_OUTLIER_RATE:
        return -1e6 - abs(outlier_rate - target)
    return -abs(outlier_rate - target)


def _predict_sample_level_labels(method: str, X_scaled: np.ndarray, params: dict) -> np.ndarray:
    """Fit detector on scaled matrix; return labels (inlier=1, outlier=-1)."""
    n_samples = X_scaled.shape[0]
    if method == 'Isolation Forest':
        cont = float(np.clip(float(params['contamination']), 1e-6, 0.49))
        model = IsolationForest(contamination=cont, random_state=SEED, n_jobs=1)
        return model.fit_predict(X_scaled)
    if method == 'Local Outlier Factor':
        k = int(params['n_neighbors'])
        k = max(1, min(k, n_samples - 1))
        cont = float(np.clip(float(params['contamination']), 1e-6, 0.49))
        return LocalOutlierFactor(n_neighbors=k, contamination=cont).fit_predict(X_scaled)
    if method == 'DBSCAN':
        ms = int(params['min_samples'])
        ms = max(1, min(ms, n_samples))
        eps_val = float(np.clip(float(params['eps']), 0.01, 50.0))
        # Noise points (-1) are outliers
        labels = DBSCAN(eps=eps_val, min_samples=ms).fit_predict(X_scaled)
        return np.where(labels == -1, -1, 1)
    if method == 'One-Class SVM':
        nu_val = float(np.clip(float(params['nu']), 1e-6, 0.99))
        return OneClassSVM(nu=nu_val, kernel='rbf', gamma='scale').fit_predict(X_scaled)
    raise ValueError(f'Unknown sample-level method: {method}')


def _dbscan_eps_candidates(X_scaled: np.ndarray, min_samples: int, percentiles) -> list:
    """k-distance percentiles (standard DBSCAN heuristic) as eps grid."""
    n_samples = X_scaled.shape[0]
    k = max(1, min(int(min_samples), n_samples))
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X_scaled)
    dists, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(dists[:, -1])
    vals = np.percentile(k_dists, list(percentiles))
    eps_list = []
    for v in vals:
        ev = float(np.clip(float(v), 0.01, 50.0))
        if not eps_list or abs(ev - eps_list[-1]) > 1e-6:
            eps_list.append(ev)
    if not eps_list:
        eps_list = [0.5]
    return eps_list


def select_sample_level_cleaning_params(method: str, X_scaled: np.ndarray) -> dict:
    """
    Choose hyperparameters from SAMPLE_LEVEL_CLEANING_PARAM_GRIDS.

    Like feature-selection grids: the user does not pick eps/nu/contamination;
    the backend tries candidates and keeps the combo whose outlier rate is
    closest to TARGET_SAMPLE_OUTLIER_RATE (within safe bounds).
    """
    if method not in SAMPLE_LEVEL_CLEANING_PARAM_GRIDS:
        raise ValueError(f'No param grid for sample-level method: {method}')
    if X_scaled is None or len(X_scaled) < 3:
        # Sensible fallbacks when auto-search cannot run
        defaults = {
            'Isolation Forest': {'contamination': 0.05},
            'Local Outlier Factor': {'n_neighbors': 20, 'contamination': 0.05},
            'DBSCAN': {'eps': 0.5, 'min_samples': 5},
            'One-Class SVM': {'nu': 0.10},
        }
        return dict(defaults[method])

    n_samples, n_features = X_scaled.shape
    grid = SAMPLE_LEVEL_CLEANING_PARAM_GRIDS[method]
    candidates = []

    if method == 'DBSCAN':
        min_samples_opts = [
            max(2, min(int(ms), n_samples))
            for ms in grid['min_samples']
        ]
        # Also try a dimensionality-aware option (common rule of thumb)
        dim_ms = max(5, min(2 * max(1, n_features), max(2, n_samples // 10)))
        min_samples_opts = sorted(set(min_samples_opts + [dim_ms]))
        for ms in min_samples_opts:
            for eps in _dbscan_eps_candidates(X_scaled, ms, grid['eps_percentile']):
                candidates.append({'eps': eps, 'min_samples': ms})
    elif method == 'Local Outlier Factor':
        k_opts = [
            max(1, min(int(k), n_samples - 1))
            for k in grid['n_neighbors']
        ]
        k_opts = sorted(set(k_opts))
        for k, cont in product(k_opts, grid['contamination']):
            candidates.append({'n_neighbors': k, 'contamination': float(cont)})
    else:
        keys = list(grid.keys())
        for values in product(*(grid[k] for k in keys)):
            candidates.append({k: v for k, v in zip(keys, values)})

    best_params = None
    best_score = -np.inf
    best_rate = None
    for params in candidates:
        try:
            preds = _predict_sample_level_labels(method, X_scaled, params)
        except Exception as exc:
            logger.debug(f'{method} candidate {params} failed: {exc}')
            continue
        rate = float(np.mean(np.asarray(preds) == -1))
        score = _score_sample_outlier_rate(rate)
        # On ties, prefer the config that drops fewer rows
        if score > best_score or (
            np.isclose(score, best_score) and (best_rate is None or rate < best_rate)
        ):
            best_score = score
            best_params = dict(params)
            best_rate = rate

    if best_params is None:
        return select_sample_level_cleaning_params(method, None)

    logger.info(
        f"[CLEAN] {method} auto-selected {best_params} "
        f"(outlier rate ≈ {best_rate:.1%}, target {TARGET_SAMPLE_OUTLIER_RATE:.0%})"
    )
    return best_params


def build_cleaning_run_config(
    method: Optional[str],
    *,
    parameters: Optional[Dict[str, Any]] = None,
    parameter_selection: str = 'none',
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Structured cleaning summary embedded in classification/regression/survival run config."""
    method_name = str(method or 'None').strip() or 'None'
    payload: Dict[str, Any] = {
        'method': method_name,
        'parameters': dict(parameters or {}),
        'parameter_selection': parameter_selection,
    }
    if notes:
        payload['notes'] = notes
    return payload


# Split CamelCase and acronyms before lowercasing (SalePrice becomes sale, price).
_CAMEL_BOUNDARY = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')


def _normalize_column_name_tokens(name: str):
    """Split a column name into lowercase alphanumeric tokens (incl. CamelCase)."""
    spaced = _CAMEL_BOUNDARY.sub(' ', str(name or '').strip())
    return [tok for tok in re.split(r'[^a-z0-9]+', spaced.lower()) if tok]


# Tokens that often identify label/target columns (exact token match preferred).
_TARGET_NAME_TOKENS = (
    'target', 'label', 'class', 'outcome', 'response', 'dependent',
    'price', 'value', 'score', 'rating', 'amount', 'cost', 'revenue',
    'y',
)

_TARGET_NAME_EXACT = (
    'class', 'target', 'label', 'y', 'outcome', 'malignancy', 'diagnosis',
    'category', 'type', 'result', 'price', 'value', 'score', 'rating',
    'response', 'dependent', 'amount', 'cost', 'revenue',
)

# The clustering benchmark is optional and only used for evaluation. It is
# matched by name only, never by falling back to the first binary column (which
# would pick covariates like sex). Exact headers auto-select; compound names only
# when the last token is label-like (true_label, predicted_class), so names like
# BloodGroup, age_group or class_size are not selected.
_CLUSTERING_BENCHMARK_NAME_EXACT = (
    'class', 'classes', 'label', 'labels', 'target', 'cluster', 'clusters',
    'group', 'groups', 'diagnosis', 'ground_truth', 'groundtruth',
)
_CLUSTERING_BENCHMARK_LAST_TOKENS = (
    'class', 'classes', 'label', 'labels', 'target', 'cluster', 'clusters',
    'diagnosis',
)
_CLUSTERING_BENCHMARK_NAME_TOKENS = (
    'class', 'label', 'target', 'cluster', 'diagnosis',
)


def score_column_as_clustering_benchmark_name(name: str) -> int:
    """Heuristic score for an optional clustering ARI/NMI benchmark column name.

    Exact header names score highest. Compound names only score when the last
    token is label-like; ``group`` only matches as the exact header.
    """
    raw = str(name or '').strip()
    if not raw:
        return 0
    lower = raw.lower()
    tokens = _normalize_column_name_tokens(raw)
    if not tokens:
        return 0

    score = 0
    if lower in _CLUSTERING_BENCHMARK_NAME_EXACT:
        score += 50
    # Covariates such as BloodGroup / class_size must not clear the threshold.
    if tokens[-1] not in _CLUSTERING_BENCHMARK_LAST_TOKENS:
        return score
    for token in _CLUSTERING_BENCHMARK_NAME_TOKENS:
        if token in tokens:
            score += 12
    if tokens[-1] in _CLUSTERING_BENCHMARK_LAST_TOKENS:
        score += 8
    return score


def suggest_clustering_benchmark_column(df):
    """
    Suggest an optional clustering benchmark label column (name-only).

    Returns the column name or None. Unlike ``suggest_target_column_name``, it
    never falls back on dtype or cardinality, so binary covariates are not
    picked as ground truth. Words like ``group`` or ``class`` inside a covariate
    name do not select it either.
    """
    if df is None or getattr(df, 'empty', True):
        return None
    columns = [c for c in df.columns if str(c).strip()]
    if not columns:
        return None

    lowered = {str(c).lower(): c for c in columns}
    for name in _CLUSTERING_BENCHMARK_NAME_EXACT:
        if name in lowered:
            return lowered[name]

    scored = [(score_column_as_clustering_benchmark_name(c), c) for c in columns]
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored or scored[0][0] < 12:
        return None
    best_score = scored[0][0]
    candidates = [c for s, c in scored if s == best_score]
    if len(candidates) == 1:
        return candidates[0]
    return None


def score_column_as_target_name(name: str) -> int:
    """
    Heuristic score for whether a column name looks like a target/label.

    Supports names with underscores/camelCase such as median_house_value.
    """
    raw = str(name or '').strip()
    if not raw:
        return 0
    lower = raw.lower()
    tokens = _normalize_column_name_tokens(raw)
    if not tokens:
        return 0

    score = 0
    if lower in _TARGET_NAME_EXACT:
        score += 50
    for token in _TARGET_NAME_TOKENS:
        if token in tokens:
            score += 12
    # Common compound regression targets
    if 'value' in tokens and any(t in tokens for t in ('house', 'home', 'sale', 'market')):
        score += 20
    if 'price' in tokens:
        score += 15
    if tokens[-1] in ('target', 'label', 'class', 'y', 'outcome', 'price', 'value'):
        score += 8
    return score


def _classification_target_eligible(series: pd.Series, n_rows: int) -> bool:
    """True when a column looks like a class label (binary / low-cardinality)."""
    n_unique = series.nunique(dropna=True)
    if n_unique < 2:
        return False
    is_cat = series.dtype == object or str(series.dtype) == 'category'
    max_unique = min(50, max(10, int(n_rows * 0.2)))
    if is_cat:
        return n_unique <= max_unique
    return 2 <= n_unique <= max_unique


def _regression_target_eligible(series: pd.Series) -> bool:
    """True when a column looks like a continuous numeric target (no upper cap on distinct values)."""
    if not pd.api.types.is_numeric_dtype(series):
        return False
    return series.nunique(dropna=True) >= 10


def suggest_target_column_name(df, mode: str = 'classification'):
    """
    Suggest the most likely target/label column for the active task mode.

    Mode dtype/cardinality is applied first; name heuristics only rank
    among columns that suit classification or regression.
    """
    if df is None or getattr(df, 'empty', True):
        return None
    columns = [c for c in df.columns if str(c).strip()]
    if not columns:
        return None

    n_rows = len(df)
    if mode == 'regression':
        eligible = [c for c in columns if _regression_target_eligible(df[c])]
    else:
        eligible = [
            c for c in columns if _classification_target_eligible(df[c], n_rows)
        ]
    if not eligible:
        return None

    # 1) Exact common names among the eligible columns
    lowered = {str(c).lower(): c for c in eligible}
    for name in _TARGET_NAME_EXACT:
        if name in lowered:
            return lowered[name]

    # 2) Name-token scores (median_house_value, SalePrice, ...)
    scored = [(score_column_as_target_name(c), c) for c in eligible]
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored and scored[0][0] >= 12:
        best_score = scored[0][0]
        candidates = [c for s, c in scored if s == best_score]
        if len(candidates) == 1:
            return candidates[0]
        eligible = candidates

    # 3) Mode-specific tie-break or fallback among the remaining eligible columns
    if mode == 'regression':
        ranked = [
            (score_column_as_target_name(c), df[c].nunique(dropna=True), c)
            for c in eligible
        ]
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return ranked[0][2]

    binary = []
    multi = []
    for col in eligible:
        n_unique = df[col].nunique(dropna=True)
        if n_unique == 2:
            binary.append(col)
        else:
            multi.append(col)
    ordered = binary + multi
    return ordered[0] if ordered else None


def detect_label_columns(df, common_names=None):
    """
    Detect likely label columns for classification (categorical) or regression
    (numeric) targets.

    ``common_names`` lists label names to check. Returns a list of column names.
    """
    if common_names is None:
        # Include both classification and regression common names
        common_names = list(_TARGET_NAME_EXACT)
    
    detected_columns = []
    
    for col in df.columns:
        if col.lower() in [name.lower() for name in common_names]:
            detected_columns.append(col)

    # Token / compound-name matches (e.g. median_house_value)
    for col in df.columns:
        if col in detected_columns:
            continue
        if score_column_as_target_name(col) >= 12:
            detected_columns.append(col)
    
    # Check for columns with low cardinality (potential categorical labels for classification)
    for col in df.columns:
        if col not in detected_columns:
            unique_ratio = df[col].nunique() / len(df)
            # For classification: low cardinality (categorical)
            if unique_ratio < 0.1 and df[col].nunique() < 20:
                detected_columns.append(col)
                logger.debug(
                    f"Detected potential categorical label by cardinality: {col} "
                    f"(unique ratio: {unique_ratio:.3f})"
                )
    
    # Numeric columns with many unique values (potential regression targets)
    for col in df.columns:
        if col not in detected_columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                n_unique = df[col].nunique()
                # At least 10 unique values, but at most 90% of rows (to avoid ID columns)
                if 10 <= n_unique <= len(df) * 0.9:
                    detected_columns.append(col)
                    logger.debug(
                        f"Detected potential regression label (numeric): {col} "
                        f"(unique values: {n_unique})"
                    )
    
    return detected_columns


class DataCleaner:
    """Cleans data by handling missing values and removing outliers."""
    def __init__(self, df=None, input_path=None):
        self._frame = None
        self.saved_path = None
        self.threshold = None
        self._sample_id_by_index = None
        self._sample_id_source_column = None
        self.last_sample_level_params = None
        self.last_sample_level_param_selection = None
        self.last_sample_level_drop_note = None
        self.last_cleaning_config = None
        self.last_id_only_duplicates = None
        if df is not None:
            self._frame = df
        elif input_path is not None:
            self._load_previous_data(input_path)
        else:
            logger.error("No input_path provided to DataCleaner. Please specify the path to the data file.")
            print("[DEBUG] No input_path provided to DataCleaner. Please specify the path to the data file.")
            self._frame = None

    def _load_previous_data(self, input_path=None):
        
        """Load the data from a given path. No fallback to hardcoded Results folder."""
        if input_path is None:
            logger.error("No input_path provided to _load_previous_data. Please specify the path to the data file.")
            print("[DEBUG] No input_path provided to _load_previous_data. Please specify the path to the data file.")
            self._frame = None
            return None
        results_file = input_path
        if not os.path.exists(results_file):
            logger.error(f"Previous data file not found at: {results_file}")
            print(f"[DEBUG] Previous data file not found at: {results_file}")
            self._frame = None
            return None
        try:
            self._frame = read_csv_normalized(results_file)
            logger.info(f"Successfully loaded data from: {results_file}")
            print(f"[DEBUG] Successfully loaded data from: {results_file}")
        except Exception as e:
            logger.error(f"Error loading previous data: {e}")
            print(f"[DEBUG] Error loading previous data: {e}")
            self._frame = None
            return None

    def clean_data(
        self,
        label_columns=None,
        columns_to_auto_remove=None,
        record_id_column=None,
        remove_duplicate_rows=True,
    ):
        """Hygiene on the whole file (nothing fitted, so leakage-free for every task):
        drop user-excluded columns, duplicate rows (when enabled) and rows whose
        features are all missing. Outlier rules and missing-value thresholds run
        later, in apply_train_fitted_outlier_cleaning (after the split; whole data
        in clustering).
        """
        if self._frame is None:
            logger.error('No data to clean')
            return None

        self._record_id_column_user = record_id_column
        raw = self._frame.copy()
        # Labels given by the user or GUI are protected (clustering without a
        # benchmark passes []). None means the target is not chosen yet: detected
        # label columns are shielded from ambiguous missing tokens, but they do not
        # shrink the feature set used by the empty-row and ID logic, since a false
        # label like sex would then drop patients that still have most features.
        if label_columns is None:
            peek = normalize_missing_values(raw, apply_ambiguous=False)
            missing_protect = detect_label_columns(peek)
            explicit_protect: list = []
        elif isinstance(label_columns, str):
            missing_protect = explicit_protect = [label_columns]
        else:
            missing_protect = explicit_protect = list(label_columns or [])

        self.protected_label_columns = explicit_protect
        # With an empty protect list, every non-ID column is a feature.
        df = normalize_missing_values(
            raw, exclude_columns=missing_protect, apply_ambiguous=True,
        )
        logger.info(f"Cleaning start shape: {df.shape}")

        resolved_id = resolve_record_id_column(
            df,
            exclude=explicit_protect,
            user_column=record_id_column,
        )
        extracted = extract_sample_id_series_from_dataframe(
            df,
            exclude=explicit_protect,
            id_column=record_id_column,
        )
        if extracted is not None:
            self._sample_id_by_index = extracted
            self._sample_id_source_column = resolved_id

        df = self._handle_missing_values(df, columns_to_auto_remove=columns_to_auto_remove)
        collapse = assess_exact_duplicate_collapse(df, label_columns=explicit_protect)
        had_record_id = resolved_id is not None
        n_rows = len(df)
        if remove_duplicate_rows:
            if (
                not had_record_id
                and collapse['fraction'] >= DUPLICATE_COLLAPSE_WARN_FRACTION
            ):
                logger.warning(
                    f"Exact duplicate removal would drop {collapse['duplicate_rows']} "
                    f"of {collapse['rows_before']} rows ({collapse['percent']:.1f}%) "
                    f"with no record ID column; prevalence "
                    f"{collapse['prevalence_before']} -> {collapse['prevalence_after']}."
                )
            df = self._remove_duplicates(df)
            n_duplicates = n_rows - len(df)
        else:
            self.last_id_only_duplicates = None
            if collapse['duplicate_rows']:
                logger.info(
                    f"Exact duplicate row removal skipped "
                    f"({collapse['duplicate_rows']} duplicate row(s) left in place)."
                )
            else:
                logger.info("Exact duplicate row removal skipped (none detected).")
            n_duplicates = 0
        self._sync_sample_ids(df)
        n_rows = len(df)
        df = self._remove_empty_feature_rows(df)
        self._sync_sample_ids(df)
        n_empty = n_rows - len(df)
        logger.info(f"Shape after cleaning: {df.shape}")

        self.last_cleaning_config = {
            'duplicate_rows_removed': int(n_duplicates),
            'duplicate_rows_detected': int(collapse['duplicate_rows']),
            'duplicate_rows_percent': float(collapse['percent']),
            'rows_before_dedup': int(collapse['rows_before']),
            'outcome_prevalence_before': collapse['prevalence_before'],
            'outcome_prevalence_after': (
                collapse['prevalence_after'] if remove_duplicate_rows
                else collapse['prevalence_before']
            ),
            'had_record_id': bool(had_record_id),
            'remove_duplicate_rows': bool(remove_duplicate_rows),
            'empty_feature_rows_removed': int(n_empty),
            'id_only_duplicates': getattr(self, 'last_id_only_duplicates', None),
        }
        self._frame = df
        return self._frame

    def _remove_empty_feature_rows(self, df):
        """Drop rows whose feature columns (not labels or record ID) are all missing."""
        excluded = set(getattr(self, 'protected_label_columns', None) or [])
        id_col = getattr(self, '_sample_id_source_column', None)
        if id_col:
            excluded.add(id_col)
        features = [c for c in df.columns if c not in excluded]
        if not features:
            return df
        empty = df[features].isna().all(axis=1)
        if empty.any():
            logger.info(f"Removed {int(empty.sum())} row(s) with all feature values missing.")
            df = df.loc[~empty]
        return df

    def _sync_sample_ids(self, df: pd.DataFrame) -> None:
        """Keep extracted sample IDs aligned when cleaning drops rows."""
        if self._sample_id_by_index is None:
            return
        self._sample_id_by_index = subset_sample_id_series(self._sample_id_by_index, df)


    def _handle_missing_values(self, df, columns_to_auto_remove=None, label_columns=None, record_id_column=None):
        """Handle missing values and remove specified columns.

        ``columns_to_auto_remove=None`` (direct ``DataCleaner`` use) detects and
        drops the record-ID column. ``[]`` (the GUI) removes nothing extra: the
        record ID counts in duplicate detection (``_remove_duplicates``) and is
        dropped later by ``prepare_dataframe_for_ml(drop_identifiers=True, ...)``
        before ``final_file.csv`` is written.
        """
        '''Check for missing values'''
        self.data_frame = df
        if self.data_frame.isnull().values.any():
            num_of_missing = self.data_frame.isnull().sum().sum()
            logger.info(f"Your data has some NaN values. The number of missing values: {num_of_missing}")
        if columns_to_auto_remove is not None:
            if columns_to_auto_remove == []:
                logger.info("Empty column removal list provided - no columns will be auto-removed")
            else:
                if isinstance(columns_to_auto_remove, str):
                    columns_to_auto_remove = [columns_to_auto_remove]

                existing_columns_to_remove = [col for col in columns_to_auto_remove if col in self.data_frame.columns]
                if existing_columns_to_remove:
                    self.data_frame.drop(columns=existing_columns_to_remove, axis=1, inplace=True, errors='ignore')
                    logger.info(f"Removed auto-specified columns: {existing_columns_to_remove}")
        else:
            label_protect = label_columns if isinstance(label_columns, list) else (
                [label_columns] if label_columns else []
            )
            from shared.data.sample_id import is_no_id_column_selection

            explicit_id = (record_id_column or '').strip()
            if is_no_id_column_selection(record_id_column):
                # User opted out of using any ID column for sample_id; still
                # drop likely identifier features so they are not treated as ML inputs.
                to_remove = detect_record_id_columns(
                    self.data_frame,
                    exclude=label_protect,
                )
            elif explicit_id and explicit_id in self.data_frame.columns:
                to_remove = [explicit_id]
            else:
                to_remove = detect_record_id_columns(
                    self.data_frame,
                    exclude=label_protect,
                )
            if to_remove:
                self.data_frame.drop(columns=to_remove, axis=1, inplace=True, errors='ignore')
                logger.info(f"Removed record ID columns: {to_remove}")

        return self.data_frame


    def _remove_duplicates(self, df):
        """Remove exact duplicate rows across all columns, record-ID included.

        Rows identical except for their ID are kept (usually distinct
        patients) and reported by _report_id_only_duplicates.
        """
        self.data_frame = df
        duplicate_count = int(self.data_frame.duplicated().sum())
        if duplicate_count > 0:
            self.data_frame.drop_duplicates(keep='first', inplace=True)
            logger.info(f"Removed {duplicate_count} duplicate row(s).")
        else:
            logger.info("No duplicate values found.")
        self._report_id_only_duplicates(self.data_frame)
        return self.data_frame

    def _report_id_only_duplicates(self, df):
        """Warn (number and % of rows) about rows matching another row on every
        column except the record ID; stronger when they share continuous values."""
        self.last_id_only_duplicates = None
        id_col = getattr(self, '_sample_id_source_column', None)
        if not id_col or id_col not in df.columns or df.shape[1] < 2 or df.empty:
            return
        compare_cols = [c for c in df.columns if c != id_col]
        mask = df.duplicated(subset=compare_cols, keep=False)
        n_rows = int(mask.sum())
        if n_rows == 0:
            return
        labels = set(getattr(self, 'protected_label_columns', None) or [])
        dup = df.loc[mask, compare_cols]
        continuous = [
            c for c in compare_cols
            if c not in labels
            and pd.api.types.is_numeric_dtype(df[c])
            and df[c].nunique(dropna=True) > CONTINUOUS_MIN_DISTINCT_VALUES
            and dup[c].notna().any()
        ]
        n_groups = int(dup.drop_duplicates().shape[0])
        pct = 100.0 * n_rows / len(df)
        self.last_id_only_duplicates = {
            'rows': n_rows, 'percent': round(pct, 2), 'groups': n_groups,
            'continuous_columns': continuous,
        }
        message = (
            f"{n_rows} of {len(df)} rows ({pct:.1f}%) in {n_groups} group(s) are identical "
            f"except for their ID ('{id_col}'); kept as distinct patients."
        )
        if continuous:
            shown = ', '.join(map(str, continuous[:5])) + (', ...' if len(continuous) > 5 else '')
            message = (
                f"CHECK FOR DUPLICATE PATIENTS: {message} They match exactly on continuous "
                f"feature(s) ({shown}), where coincidence is implausible: these are likely "
                f"the same patients under different IDs. If so, remove them or split by patient."
            )
        else:
            message += " If they are the same patients, remove them or split by patient."
        logger.warning(message)
        print(f"[WARNING] {message}")

    @staticmethod
    def _select_excessive_missing_columns(df, checked_cols, col_pct, protected=()):
        """Return the subset of ``checked_cols`` whose NaN fraction exceeds
        ``col_pct``, excluding ``protected`` columns and never returning
        every checked column (never empty the table)."""
        protected = set(protected or ())
        missing_frac = df[checked_cols].isna().mean(axis=0)
        cols_to_drop = [
            c for c in checked_cols
            if c not in protected and missing_frac[c] * 100 > col_pct
        ]
        if cols_to_drop and len(cols_to_drop) >= len(checked_cols):
            logger.warning(
                "Column missing-value threshold would drop every checked "
                "column — keeping all columns."
            )
            return []
        return cols_to_drop

    @staticmethod
    def _select_excessive_missing_rows(df, checked_cols, row_pct, categorical_groups=None):
        """Return the index of rows (within ``df``) whose NaN fraction over
        ``checked_cols`` exceeds ``row_pct``, never returning every row.

        With ``categorical_groups`` the fraction is over original features:
        each encoded categorical counts once, as missing when its "missing"
        dummy is 1 (or its factorized code is the missing code).
        """
        row_checked_cols = [c for c in checked_cols if c in df.columns]
        if not row_checked_cols:
            return df.index[:0]
        missing_frac = _row_missing_fraction_by_original_feature(
            df, row_checked_cols, categorical_groups,
        )
        rows_to_drop = missing_frac[missing_frac * 100 > row_pct].index
        if len(rows_to_drop) and len(rows_to_drop) >= len(df):
            logger.warning(
                "Row missing-value threshold would drop every row — keeping all rows."
            )
            return df.index[:0]
        return rows_to_drop

    def _prepare_sample_level_scoring_matrix(self, df, columns):
        """
        Build a temporary scoring matrix for sample-level outlier detectors.

        Numeric feature columns only (no labels or IDs), median-filled on a copy
        and RobustScaled for comparable scales; the data is not changed.

        Returns:
            (X_scaled, feature_columns) or (None, None) if scoring is not possible.
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        exclude = set(getattr(self, 'protected_label_columns', None) or [])
        id_col = getattr(self, '_sample_id_source_column', None)
        if id_col:
            exclude.add(id_col)

        feature_cols = [
            c for c in columns
            if c in df.columns and c not in exclude and pd.api.types.is_numeric_dtype(df[c])
        ]
        # Drop constant and all-NaN columns: they add no signal and can break scaling
        usable = []
        for c in feature_cols:
            series = df[c]
            if series.notna().sum() == 0:
                continue
            if series.nunique(dropna=True) <= 1:
                continue
            usable.append(c)

        if not usable:
            logger.warning(
                "Sample-level outlier detection skipped: no usable numeric feature columns."
            )
            print("[WARNING] Sample-level outlier detection skipped: no usable numeric features.")
            return None, None

        if len(df) < 2:
            logger.warning(
                "Sample-level outlier detection skipped: need at least 2 samples."
            )
            print("[WARNING] Sample-level outlier detection skipped: need at least 2 samples.")
            return None, None

        X = df[usable].copy()
        X = X.fillna(X.median(numeric_only=True))
        # Safety net: any NaN left after the median fill becomes 0, for scoring only
        X = X.fillna(0.0)

        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X.values)
        logger.info(
            f"Sample-level scoring matrix: {X_scaled.shape[0]} samples × "
            f"{X_scaled.shape[1]} features (median-filled + RobustScaler; CSV unchanged)"
        )
        return X_scaled, usable

    def _run_sample_level_cleaning(self, df, columns, method, kwargs):
        """Drop whole outlier rows with one sample-level detector.

        Used when ``method`` is sample-level and for the optional extra step
        after a feature-level ``method``. Sets ``self.last_sample_level_params``,
        ``last_sample_level_param_selection`` and ``last_sample_level_drop_note``
        (latest call wins). Drops nothing if the flagged rate exceeds
        _MAX_SAMPLE_OUTLIER_RATE.

        Returns (df, effective_params, param_selection, cleaning_notes).
        """
        X_scaled, _ = self._prepare_sample_level_scoring_matrix(df, columns)
        if X_scaled is None:
            logger.warning(f"{method} skipped: no usable numeric features for scoring.")
            return df, {}, 'none', f'{method} skipped: no usable numeric features for scoring.'
        cleaning_notes = None
        if sample_level_kwargs_are_complete(method, kwargs):
            chosen = {k: kwargs[k] for k in _sample_level_param_keys(method)}
            logger.info(f"[CLEAN] {method} using user-specified params: {chosen}")
            self.last_sample_level_param_selection = 'user'
        else:
            chosen = select_sample_level_cleaning_params(method, X_scaled)
            self.last_sample_level_param_selection = 'auto'
            cleaning_notes = (
                'Hyperparameters auto-selected from backend ranges '
                f'(target outlier rate ≈ {int(TARGET_SAMPLE_OUTLIER_RATE * 100)}%).'
            )
        self.last_sample_level_params = dict(chosen)
        preds = _predict_sample_level_labels(method, X_scaled, chosen)
        df = self._drop_outlier_rows(df, preds, method)
        cleaning_notes = ' '.join(n for n in (cleaning_notes, self.last_sample_level_drop_note) if n)
        return df, dict(chosen), self.last_sample_level_param_selection, cleaning_notes or None

    def _drop_outlier_rows(self, df, preds, method_name):
        """Drop rows where preds == -1; keep original cell values for retained rows."""
        preds = np.asarray(preds)
        if len(preds) != len(df):
            raise ValueError(
                f"{method_name}: prediction length {len(preds)} != rows {len(df)}"
            )
        outlier_mask = preds == -1
        n_out = int(outlier_mask.sum())
        rate = n_out / len(df) if len(df) else 0.0
        if rate > _MAX_SAMPLE_OUTLIER_RATE:
            self.last_sample_level_drop_note = (
                f'{method_name} flagged {n_out} of {len(df)} rows ({rate:.0%}), more than '
                f'the {_MAX_SAMPLE_OUTLIER_RATE:.0%} limit; no rows were dropped.'
            )
            logger.warning(self.last_sample_level_drop_note)
            return df.copy()
        self.last_sample_level_drop_note = f'Dropped {n_out} of {len(df)} rows ({rate:.1%}).'
        logger.info(f"{method_name} (sample-level): {self.last_sample_level_drop_note}")
        return df.loc[~outlier_mask].copy()

    def _remove_outliers_iqr(self, df, columns, constant_value=1.5, bounds=None):
        """Mask outlier cells to NaN using IQR bounds.

        ``bounds`` (``{col: (lower, upper)}``) reuses bounds fitted on another
        frame, so test and external data get the training rule. Returns the
        bounds used. Row and column drops are left to the missing-value
        thresholds in apply_train_fitted_outlier_cleaning.
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        if columns is None:
            columns = df.columns
        df_cleaned = df.copy()
        outlier_mask = pd.DataFrame(False, index=df.index, columns=columns)
        bounds_used = {}
        for col in columns:
            if bounds is not None and col in bounds:
                lower_bound, upper_bound = bounds[col]
            else:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - constant_value * IQR
                upper_bound = Q3 + constant_value * IQR
            bounds_used[col] = (lower_bound, upper_bound)
            outlier_mask[col] = (df[col] < lower_bound) | (df[col] > upper_bound)
        df_cleaned[columns] = df_cleaned[columns].mask(outlier_mask)
        return df_cleaned, bounds_used

    def _remove_outliers_zscore(self, df, columns, threshold=3, bounds=None):
        """Mask outlier cells to NaN using Z-Score. ``bounds`` (optional
        ``{col: (mean, std)}``) reuses stats fitted on another frame instead
        of recomputing from ``df`` (see _remove_outliers_iqr)."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        if columns is None:
            columns = df.columns

        outlier_mask = pd.DataFrame(False, index=df.index, columns=columns)
        bounds_used = {}
        for col in columns:
            if bounds is not None and col in bounds:
                mean, std = bounds[col]
            else:
                # ddof=0 to match scipy.stats.zscore (population std), not
                # pandas' sample std.
                mean = df[col].mean(skipna=True)
                std = df[col].std(skipna=True, ddof=0)
            bounds_used[col] = (mean, std)
            if not std or pd.isna(std):
                outlier_mask[col] = False
            else:
                outlier_mask[col] = (np.abs((df[col] - mean) / std)) > threshold
        logger.debug(
            f"[Z-Score] outlier cells: rows_touched="
            f"{int((outlier_mask.sum(axis=1) > 0).sum())}, cols_touched="
            f"{int((outlier_mask.sum(axis=0) > 0).sum())}"
        )

        """Replace only the outlier cells with NaN"""
        df_cleaned = df.copy()
        df_cleaned[columns] = df_cleaned[columns].mask(outlier_mask)
        return df_cleaned, bounds_used

    def _remove_outliers_modified_zscore(self, df, columns, threshold=3.5, bounds=None):
        """Mask outlier cells to NaN using Modified Z-Score. ``bounds``
        (optional ``{col: (median, mad)}``) reuses stats fitted on another
        frame instead of recomputing from ``df`` (see _remove_outliers_iqr).
        Row and column drops are decided later, once for all feature-level
        methods."""

        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")

        if columns is None:
            columns = df.columns

        """Initialize mask for all outlier cells"""
        outlier_mask = pd.DataFrame(False, index=df.index, columns=columns)
        bounds_used = {}

        """Compute modified z-scores column by column"""
        for col in columns:
            if bounds is not None and col in bounds:
                median, mad = bounds[col]
            else:
                median = np.nanmedian(df[col])
                mad = np.nanmedian(np.abs(df[col] - median))
            bounds_used[col] = (median, mad)

            if mad == 0:
                # Avoid division by zero when MAD is 0 (constant values)
                outlier_mask[col] = False
            else:
                mod_z_scores = 0.6745 * (df[col] - median) / mad
                outlier_mask[col] = np.abs(mod_z_scores) > threshold
        logger.debug(
            f"[Modified Z-Score] outlier cells: rows_touched="
            f"{int((outlier_mask.sum(axis=1) > 0).sum())}, cols_touched="
            f"{int((outlier_mask.sum(axis=0) > 0).sum())}"
        )

        """Replace outliers with NaN"""
        df_cleaned = df.copy()
        df_cleaned[columns] = df_cleaned[columns].mask(outlier_mask)
        return df_cleaned, bounds_used


    def _remove_outliers_isolation_forest(self, df, columns, contamination=0.05):
        """
        Sample-level Isolation Forest: fit one multivariate model and drop outlier rows.
        Scoring uses a temporary median-filled, RobustScaler-transformed copy.
        """
        X_scaled, _ = self._prepare_sample_level_scoring_matrix(df, columns)
        if X_scaled is None:
            return df.copy()

        cont = float(np.clip(float(contamination), 1e-6, 0.49))
        model = IsolationForest(contamination=cont, random_state=SEED)
        preds = model.fit_predict(X_scaled)
        return self._drop_outlier_rows(df, preds, 'IsolationForest')

    def _remove_outliers_lof(self, df, columns, n_neighbors=20, contamination=0.05):
        """
        Sample-level Local Outlier Factor: fit one multivariate model and drop outlier rows.
        Scoring uses a temporary median-filled, RobustScaler-transformed copy.
        """
        X_scaled, _ = self._prepare_sample_level_scoring_matrix(df, columns)
        if X_scaled is None:
            return df.copy()

        n_samples = X_scaled.shape[0]
        if n_samples < 3:
            logger.warning("LOF skipped: need at least 3 samples.")
            print("[WARNING] LOF skipped: need at least 3 samples.")
            return df.copy()

        k = int(n_neighbors)
        k = max(1, min(k, n_samples - 1))
        cont = float(np.clip(float(contamination), 1e-6, 0.49))
        lof = LocalOutlierFactor(n_neighbors=k, contamination=cont)
        preds = lof.fit_predict(X_scaled)
        return self._drop_outlier_rows(df, preds, 'LOF')

    def _remove_outliers_dbscan(self, df, columns, eps=0.5, min_samples=5):
        """
        Sample-level DBSCAN: fit one multivariate model; rows labeled -1 (noise) are dropped.
        Scoring uses a temporary median-filled, RobustScaler-transformed copy.
        """
        X_scaled, _ = self._prepare_sample_level_scoring_matrix(df, columns)
        if X_scaled is None:
            return df.copy()

        n_samples = X_scaled.shape[0]
        ms = int(min_samples)
        ms = max(1, min(ms, n_samples))
        # Keep eps in a safe range
        eps_val = float(np.clip(float(eps), 0.01, 50.0))
        dbscan = DBSCAN(eps=eps_val, min_samples=ms)
        preds = dbscan.fit_predict(X_scaled)
        return self._drop_outlier_rows(df, preds, 'DBSCAN')

    def _remove_outliers_one_class_svm(self, df, columns, nu=0.1):
        """
        Sample-level One-Class SVM: fit one multivariate model and drop outlier rows.
        Scoring uses a temporary median-filled, RobustScaler-transformed copy.
        """
        X_scaled, _ = self._prepare_sample_level_scoring_matrix(df, columns)
        if X_scaled is None:
            return df.copy()

        nu_val = float(np.clip(float(nu), 1e-6, 0.99))
        svm = OneClassSVM(nu=nu_val, kernel='rbf', gamma='scale')
        preds = svm.fit_predict(X_scaled)
        return self._drop_outlier_rows(df, preds, 'OneClassSVM')


    def save_cleaned_data(self, save_path=None, output_folder=None):
        """Save the transformed data to a CSV file."""
        if self._frame is None:
            logger.error('No transformed data to save')
            return None
        # Use the given path if any
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        elif output_folder is not None:
            os.makedirs(output_folder, exist_ok=True)
            save_path = os.path.join(output_folder, 'cleaned_data.csv')
        else:
            # Otherwise use the current directory
            save_path = os.path.join('.', 'cleaned_data.csv')
            os.makedirs('.', exist_ok=True)
        try:
            self._frame.to_csv(save_path, index=False)
            logger.info(f'Saved transformed data to: {save_path}')
            self.saved_path = save_path
            if self._sample_id_by_index is not None:
                aligned = subset_sample_id_series(self._sample_id_by_index, self._frame)
                if aligned is not None:
                    from shared.data.sample_id import sample_id_detection_mode

                    detection = sample_id_detection_mode(
                        source_column=self._sample_id_source_column,
                        user_column=getattr(self, '_record_id_column_user', None),
                    )
                    save_sample_id_artifacts(
                        os.path.dirname(os.path.abspath(save_path)) or '.',
                        aligned,
                        source_column=self._sample_id_source_column,
                        detection=detection,
                    )
            return save_path
        except Exception as e:
            logger.error(f'Error saving transformed data: {e}')
            return None


def cleaning_main():
    """Main function to run the data cleaning process."""
    logger.info("Starting data loading process from data_reading.py")
    run_data_reading()
    logger.info("Starting data cleaning process")
    cleaner = DataCleaner()
    if cleaner._frame is not None:
        
        df_cleaned = cleaner.clean_data(method='Interquartile Range', threshold=3)
        
        if df_cleaned is not None:
            logger.info(f"Original data shape: {cleaner._frame.shape}")
            logger.info(f"Cleaned data shape: {df_cleaned.shape}")
            logger.info(f"Number of rows removed: {cleaner._frame.shape[0] - df_cleaned.shape[0]}")
            
            cleaner.save_cleaned_data()


def run_data_cleaning(
    input_path,
    output_path=None,
    label_columns=None,
    columns_to_auto_remove=None,
    record_id_column=None,
    remove_duplicate_rows=True,
):
    """
    Hygiene-clean a file (clean_data) and save it as CSV.

    Row counts removed are kept on ``run_data_cleaning.last_cleaning_config``.
    """
    logger.info(
        f"run_data_cleaning input={input_path}, auto_remove={columns_to_auto_remove}, "
        f"remove_duplicate_rows={remove_duplicate_rows}"
    )
    run_data_cleaning.last_cleaning_config = None
    cleaner = DataCleaner(input_path=input_path)
    if cleaner._frame is None:
        logger.error('No data to clean.')
        return None
    logger.info(f"Data shape before cleaning: {cleaner._frame.shape}")
    df_cleaned = cleaner.clean_data(
        label_columns=label_columns,
        columns_to_auto_remove=columns_to_auto_remove,
        record_id_column=record_id_column,
        remove_duplicate_rows=remove_duplicate_rows,
    )
    if df_cleaned is not None:
        logger.info(f"Data shape after cleaning: {df_cleaned.shape}")
        run_data_cleaning.last_cleaning_config = cleaner.last_cleaning_config
        if output_path is not None:
            cleaner._frame = df_cleaned
            cleaner.save_cleaned_data(output_path)
            logger.info(f"Cleaned data saved to {output_path}")
            return output_path
        save_path = os.path.join('.', 'cleaned_data.csv')
        cleaner._frame = df_cleaned
        cleaner.save_cleaned_data(save_path)
        logger.info(f"Cleaned data saved to {save_path}")
        return save_path
    logger.warning("df_cleaned is None after cleaning.")
    return None


run_data_cleaning.last_cleaning_config = None


_FEATURE_LEVEL_METHOD_FUNCS = {
    'Interquartile Range': '_remove_outliers_iqr',
    'Z-Score': '_remove_outliers_zscore',
    'Modified Z-Score': '_remove_outliers_modified_zscore',
}
_FEATURE_LEVEL_METHOD_PARAM_KEY = {
    'Interquartile Range': 'constant_value',
    'Z-Score': 'threshold',
    'Modified Z-Score': 'threshold',
}


def _zero_spread(series, method_key):
    """True when the rule's spread on ``series`` is 0 (bounds would collapse)."""
    values = pd.to_numeric(series, errors='coerce').dropna()
    if values.empty:
        return True
    if method_key == 'Interquartile Range':
        return values.quantile(0.75) - values.quantile(0.25) == 0
    if method_key == 'Modified Z-Score':
        return float(np.median(np.abs(values - values.median()))) == 0
    return float(values.std()) == 0


# Integer columns with at most this many levels are treated as ordinal codes (e.g. NYHA 1-4).
ORDINAL_CODE_MAX_LEVELS = 10


def _is_low_cardinality_integer(series) -> bool:
    values = pd.to_numeric(series, errors='coerce').dropna()
    if values.empty or values.nunique() > ORDINAL_CODE_MAX_LEVELS:
        return False
    return bool(np.all(np.isclose(values, np.round(values))))


def _feature_level_outlier_columns(X_train, columns, categorical_groups=None, method_key=None):
    """``(continuous, skipped)``: per-feature outlier rules skip encoded
    categoricals (groups' columns, e.g. factorized codes), columns with
    <= 2 distinct values (one-hot dummies, binaries, raw 0/1 flags), integer
    codes with <= ORDINAL_CODE_MAX_LEVELS levels (ordinal scores, whose rare
    levels are real values) and columns whose spread under ``method_key`` is 0
    on ``X_train``."""
    encoded = {
        c for group in (categorical_groups or {}).values() for c in group.get('columns') or []
    }
    continuous, skipped = [], []
    for col in columns:
        if (
            col in encoded
            or X_train[col].nunique(dropna=True) <= 2
            or _is_low_cardinality_integer(X_train[col])
            or _zero_spread(X_train[col], method_key)
        ):
            skipped.append(col)
        else:
            continuous.append(col)
    return continuous, skipped


def _row_missing_fraction_by_original_feature(df, cols, categorical_groups=None):
    """Per-row missing share over original features (encoded categoricals count once)."""
    flags = []
    grouped = set()
    for group in (categorical_groups or {}).values():
        group_cols = [c for c in group.get('columns') or [] if c in df.columns]
        if not group_cols:
            continue
        grouped.update(group_cols)
        missing_column = group.get('missing_column')
        missing_value = group.get('missing_value')
        if missing_column in df.columns:
            flag = df[missing_column] == 1
        elif missing_value is not None:
            flag = df[group_cols[0]] == missing_value
        else:
            flag = pd.Series(False, index=df.index)
        flags.append(flag | df[group_cols].isna().any(axis=1))
    plain = [c for c in cols if c not in grouped]
    n_features = len(plain) + len(flags)
    if n_features == 0:
        return pd.Series(0.0, index=df.index)
    n_missing = df[plain].isna().sum(axis=1) if plain else pd.Series(0, index=df.index)
    for flag in flags:
        n_missing = n_missing + flag.astype(int)
    return n_missing / n_features


CLEANING_REPORT_FILENAME = 'cleaning_report.json'


def save_cleaning_report(output_folder: Optional[str], report: Optional[Dict[str, Any]]) -> Optional[str]:
    """Write the data-fitted cleaning report (what was masked/dropped) to the run folder."""
    import json

    if not output_folder or report is None:
        return None
    path = os.path.join(output_folder, CLEANING_REPORT_FILENAME)
    try:
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, default=str)
    except OSError as exc:
        logger.warning(f'Could not save cleaning report: {exc}')
        return None
    return path


def load_categorical_missing_groups(output_folder: Optional[str]) -> Optional[Dict[str, Dict[str, Any]]]:
    """Read ``categorical_missing_groups.json`` saved beside ``final_file.csv`` (or None)."""
    import json

    path = os.path.join(output_folder or '', 'categorical_missing_groups.json')
    if not output_folder or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as handle:
            groups = json.load(handle)
    except (OSError, ValueError):
        return None
    return groups if isinstance(groups, dict) else None


def _select_excessive_missing_categorical_groups(
    X_train: pd.DataFrame,
    categorical_groups: Optional[Dict[str, Dict[str, Any]]],
    col_pct: float,
) -> Dict[str, list]:
    """``{source_col: encoded columns}`` for categoricals missing in > ``col_pct``% of train rows."""
    to_drop: Dict[str, list] = {}
    for source, group in (categorical_groups or {}).items():
        cols = [c for c in group.get('columns') or [] if c in X_train.columns]
        if not cols:
            continue
        missing_column = group.get('missing_column')
        missing_value = group.get('missing_value')
        if missing_column:
            if missing_column not in X_train.columns:
                continue
            frac = float((X_train[missing_column] == 1).mean())
        elif missing_value is not None:
            frac = float((X_train[cols[0]] == missing_value).mean())
        else:
            continue
        if frac * 100 > col_pct:
            to_drop[source] = cols
    return to_drop


def _is_inactive_cleaning_method(method: Optional[str]) -> bool:
    return str(method or '').strip().lower() in ('', 'none', 'no', 'skip', 'n/a')


def resolve_outlier_cleaning_methods(
    method: Optional[str] = None,
    sample_level_method: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Normalize GUI/search cleaning method names into (feature_level, sample_level)."""
    method_key = str(method or '').strip()
    feature_method = None
    sample_method = sample_level_method or None
    if sample_method == method:
        sample_method = None
    if not _is_inactive_cleaning_method(method_key):
        if method_key in _FEATURE_LEVEL_METHOD_FUNCS:
            feature_method = method_key
        elif method_key in SAMPLE_LEVEL_CLEANING_METHODS:
            if sample_method is None:
                sample_method = method_key
    if sample_method and sample_method not in SAMPLE_LEVEL_CLEANING_METHODS:
        sample_method = None
    if sample_method and _is_inactive_cleaning_method(sample_method):
        sample_method = None
    return feature_method, sample_method


def _as_feature_frame(X, columns=None, index=None) -> pd.DataFrame:
    """Coerce pipeline inputs to a DataFrame; preserve names when present."""
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if columns is None:
        columns = [f'f{i}' for i in range(arr.shape[1])]
    elif len(columns) != arr.shape[1]:
        columns = [f'f{i}' for i in range(arr.shape[1])]
    if index is None:
        return pd.DataFrame(arr, columns=list(columns))
    return pd.DataFrame(arr, columns=list(columns), index=index)


class _MethodKwargsParams:
    """Expose ``**method_kwargs`` to sklearn get_params / set_params so clone keeps them."""

    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        params.update(self.method_kwargs or {})
        return params

    def set_params(self, **params):
        own = set(super().get_params(deep=False))
        extra = {k: params.pop(k) for k in list(params) if k not in own}
        self.method_kwargs = {**(self.method_kwargs or {}), **extra}
        return super().set_params(**params)


class FeatureOutlierTransformer(_MethodKwargsParams, BaseEstimator, TransformerMixin):
    """Fit feature-level outlier bounds (+ optional column missing drops) on train.

    Intended as the first supervised-pipeline step so each CV fold fits bounds
    on its training rows only. ``transform`` masks cells to NaN and drops the
    fitted columns; never drops rows.
    """

    def __init__(
        self,
        method: Optional[str] = None,
        columns=None,
        col_missing_pct_enabled: bool = False,
        col_missing_pct: float = 50.0,
        categorical_groups: Optional[Dict[str, Dict[str, Any]]] = None,
        constant_value=None,
        threshold=None,
        **method_kwargs: Any,
    ):
        self.method = method
        self.columns = columns
        self.col_missing_pct_enabled = col_missing_pct_enabled
        self.col_missing_pct = col_missing_pct
        self.categorical_groups = categorical_groups
        self.constant_value = constant_value
        self.threshold = threshold
        self.method_kwargs = method_kwargs

    def is_active(self) -> bool:
        feature_method, _ = resolve_outlier_cleaning_methods(self.method, None)
        return bool(feature_method) or bool(self.col_missing_pct_enabled)

    def _method_call_kwargs(self, method_key: str) -> dict:
        param_key = _FEATURE_LEVEL_METHOD_PARAM_KEY[method_key]
        merged = dict(self.method_kwargs or {})
        if self.constant_value is not None:
            merged.setdefault('constant_value', self.constant_value)
        if self.threshold is not None:
            merged.setdefault('threshold', self.threshold)
        param_value = merged.get(param_key)
        return {param_key: param_value} if param_value is not None else {}

    def fit(self, X, y=None):
        X_df = _as_feature_frame(X)
        self.feature_names_in_ = list(X_df.columns)
        self.n_features_in_ = X_df.shape[1]
        columns = (
            list(self.columns)
            if self.columns is not None
            else list(X_df.select_dtypes(include=[np.number]).columns)
        )
        columns = [c for c in columns if c in X_df.columns]
        self.columns_checked_ = columns

        feature_method, _ = resolve_outlier_cleaning_methods(self.method, None)
        self.feature_method_ = feature_method
        self.bounds_ = {}
        self.outlier_columns_ = []
        self.skipped_columns_ = []
        self.columns_to_drop_ = []
        self.excessive_missing_categoricals_dropped_ = []
        self.report_ = {}

        cleaner = DataCleaner(df=X_df)
        cleaner.protected_label_columns = []

        work = X_df
        if feature_method:
            func = getattr(cleaner, _FEATURE_LEVEL_METHOD_FUNCS[feature_method])
            call_kwargs = self._method_call_kwargs(feature_method)
            outlier_cols, skipped_cols = _feature_level_outlier_columns(
                work, columns, self.categorical_groups, feature_method,
            )
            self.outlier_columns_ = list(outlier_cols)
            self.skipped_columns_ = list(skipped_cols)
            bounds = {}
            if outlier_cols:
                work, bounds = func(work, outlier_cols, **call_kwargs)
            self.bounds_ = bounds
            self.report_['feature_level'] = {
                'method': feature_method,
                'bounds_columns': list(bounds.keys()),
                'skipped_columns': skipped_cols,
            }
            logger.info(
                f"{feature_method}: {len(outlier_cols)} continuous column(s) checked; "
                f"{len(skipped_cols)} categorical/binary/ordinal/zero-spread column(s) skipped"
            )

        checked_cols = [c for c in columns if c in work.columns]
        if self.col_missing_pct_enabled and checked_cols:
            cols_to_drop = DataCleaner._select_excessive_missing_columns(
                work, checked_cols, self.col_missing_pct,
            )
            group_drop = _select_excessive_missing_categorical_groups(
                work, self.categorical_groups, self.col_missing_pct,
            )
            group_cols = [c for cols in group_drop.values() for c in cols if c not in cols_to_drop]
            if group_cols and len(cols_to_drop) + len(group_cols) < work.shape[1]:
                cols_to_drop = cols_to_drop + group_cols
                self.excessive_missing_categoricals_dropped_ = sorted(group_drop)
            self.columns_to_drop_ = list(cols_to_drop)
            if cols_to_drop:
                self.report_['excessive_missing_columns_dropped'] = list(cols_to_drop)
                if self.excessive_missing_categoricals_dropped_:
                    self.report_['excessive_missing_categoricals_dropped'] = (
                        self.excessive_missing_categoricals_dropped_
                    )
                logger.info(
                    f"Column missing threshold (>{self.col_missing_pct:g}% on train): dropped "
                    f"{len(cols_to_drop)} column(s); categoricals: "
                    f"{self.report_.get('excessive_missing_categoricals_dropped') or 'none'}"
                )
        self._is_fitted = True
        return self

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        was_dataframe = isinstance(X, pd.DataFrame)
        X_df = _as_feature_frame(
            X,
            columns=self.feature_names_in_ if not was_dataframe else None,
            index=getattr(X, 'index', None) if was_dataframe else None,
        )
        if not was_dataframe and list(X_df.columns) != list(self.feature_names_in_):
            # ndarray path: force training feature names when width matches.
            if X_df.shape[1] == len(self.feature_names_in_):
                X_df.columns = list(self.feature_names_in_)

        cleaner = DataCleaner(df=X_df)
        cleaner.protected_label_columns = []
        out = X_df

        if self.feature_method_ and self.bounds_:
            func = getattr(cleaner, _FEATURE_LEVEL_METHOD_FUNCS[self.feature_method_])
            call_kwargs = self._method_call_kwargs(self.feature_method_)
            cols = [c for c in self.outlier_columns_ if c in out.columns]
            if cols:
                out, _ = func(out, cols, bounds=self.bounds_, **call_kwargs)

        if self.columns_to_drop_:
            drop = [c for c in self.columns_to_drop_ if c in out.columns]
            if drop:
                out = out.drop(columns=drop)

        if was_dataframe:
            return out
        return out.to_numpy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_in_')
        names = list(input_features) if input_features is not None else list(self.feature_names_in_)
        drop = set(self.columns_to_drop_ or [])
        return np.asarray([n for n in names if n not in drop], dtype=object)


class SampleOutlierSampler(_MethodKwargsParams, BaseEstimator):
    """Drop outlier / high-missing training rows inside an imblearn Pipeline.

    Implements ``fit_resample`` only (no ``transform``) so imblearn skips this
    step on validation/test during ``predict``. Sample-level detectors never
    remove held-out rows. Row-missing threshold uses each frame's own rates;
    use :meth:`apply_row_missing` for test/external outside the pipeline.
    """

    def __init__(
        self,
        method: Optional[str] = None,
        sample_level_method: Optional[str] = None,
        columns=None,
        row_missing_pct_enabled: bool = False,
        row_missing_pct: float = 50.0,
        categorical_groups: Optional[Dict[str, Dict[str, Any]]] = None,
        **method_kwargs: Any,
    ):
        self.method = method
        self.sample_level_method = sample_level_method
        self.columns = columns
        self.row_missing_pct_enabled = row_missing_pct_enabled
        self.row_missing_pct = row_missing_pct
        self.categorical_groups = categorical_groups
        self.method_kwargs = method_kwargs

    def is_active(self) -> bool:
        _, sample_method = resolve_outlier_cleaning_methods(
            self.method, self.sample_level_method,
        )
        return bool(sample_method) or bool(self.row_missing_pct_enabled)

    def _resolved_sample_method(self) -> Optional[str]:
        _, sample_method = resolve_outlier_cleaning_methods(
            self.method, self.sample_level_method,
        )
        return sample_method

    def fit(self, X, y=None):
        # The real work is in fit_resample (imblearn convention).
        X_df = _as_feature_frame(X)
        self.feature_names_in_ = list(X_df.columns)
        self.n_features_in_ = X_df.shape[1]
        self.report_ = {}
        return self

    def fit_resample(self, X, y):
        was_dataframe = isinstance(X, pd.DataFrame)
        index = X.index if was_dataframe else None
        X_df = _as_feature_frame(
            X,
            columns=getattr(self, 'feature_names_in_', None),
            index=index,
        )
        if y is None:
            y_aligned = pd.Series(np.zeros(len(X_df), dtype=int), index=X_df.index)
        elif isinstance(y, (pd.Series, pd.DataFrame)):
            y_aligned = y.loc[X_df.index] if set(X_df.index).issubset(set(y.index)) else y
        else:
            y_aligned = pd.Series(np.asarray(y), index=X_df.index)

        self.feature_names_in_ = list(X_df.columns)
        self.n_features_in_ = X_df.shape[1]
        columns = (
            list(self.columns)
            if self.columns is not None
            else list(X_df.select_dtypes(include=[np.number]).columns)
        )
        columns = [c for c in columns if c in X_df.columns]
        self.report_ = {}

        cleaner = DataCleaner(df=X_df)
        cleaner.protected_label_columns = []
        work = X_df

        sample_method = self._resolved_sample_method()
        if sample_method:
            n_before = len(work)
            work, sl_params, sl_selection, sl_notes = cleaner._run_sample_level_cleaning(
                work, columns, sample_method, dict(self.method_kwargs or {}),
            )
            self.report_['sample_level'] = {
                'method': sample_method,
                'parameters': sl_params,
                'parameter_selection': sl_selection,
                'notes': sl_notes,
                'rows_dropped': n_before - len(work),
                'rows_dropped_pct': round(100.0 * (n_before - len(work)) / n_before, 1) if n_before else 0.0,
            }

        checked_cols = [c for c in columns if c in work.columns]
        if self.row_missing_pct_enabled and checked_cols:
            rows_to_drop = DataCleaner._select_excessive_missing_rows(
                work, checked_cols, self.row_missing_pct, self.categorical_groups,
            )
            if len(rows_to_drop):
                work = work.drop(index=rows_to_drop)
                self.report_['excessive_missing_rows_dropped_train'] = int(len(rows_to_drop))

        if isinstance(y_aligned, (pd.Series, pd.DataFrame)):
            y_out = y_aligned.loc[work.index]
        else:
            keep = X_df.index.isin(work.index)
            y_out = np.asarray(y_aligned)[np.asarray(keep)]

        self.sample_indices_ = (
            X_df.index.get_indexer(work.index)
            if hasattr(X_df.index, 'get_indexer')
            else np.arange(len(work))
        )
        X_out = work if was_dataframe else work.to_numpy()
        return X_out, y_out

    def apply_row_missing(self, X: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        """Drop high-missing rows on a held-out frame (independent per-row rule)."""
        if X is None or not self.row_missing_pct_enabled:
            return X
        X_df = X.copy()
        columns = (
            list(self.columns)
            if self.columns is not None
            else list(X_df.select_dtypes(include=[np.number]).columns)
        )
        checked_cols = [c for c in columns if c in X_df.columns]
        if not checked_cols:
            return X_df
        rows_to_drop = DataCleaner._select_excessive_missing_rows(
            X_df, checked_cols, self.row_missing_pct, self.categorical_groups,
        )
        if len(rows_to_drop):
            X_df = X_df.drop(index=rows_to_drop)
        return X_df


def drop_held_out_rows_by_original_missing(
    feat: Optional['FeatureOutlierTransformer'],
    samp: Optional['SampleOutlierSampler'],
    X: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """
    Drop held-out rows whose **original** missingness exceeds the row threshold.

    Outlier-masked cells from ``feat.transform`` are not counted, as CV
    validation folds also keep those rows and only mask and impute them (train
    may still apply the row % after masking in ``fit_resample``). Train-fitted
    column drops are applied to a working copy so the denominator matches; the
    returned frame keeps original columns/values for the ``outlier_feature`` step.
    """
    if X is None or samp is None or not samp.row_missing_pct_enabled:
        return X
    work = X
    if feat is not None:
        drop = [
            c for c in (getattr(feat, 'columns_to_drop_', None) or [])
            if c in work.columns
        ]
        if drop:
            work = work.drop(columns=drop)
    filtered = samp.apply_row_missing(work)
    if filtered is None:
        return X
    return X.loc[filtered.index].copy()


def drop_held_out_rows_by_transformed_missing(
    feat: Optional['FeatureOutlierTransformer'],
    samp: Optional['SampleOutlierSampler'],
    X: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Alias for :func:`drop_held_out_rows_by_original_missing'."""
    return drop_held_out_rows_by_original_missing(feat, samp, X)


def summarize_held_out_row_drops(
    before: Optional[pd.DataFrame],
    after: Optional[pd.DataFrame],
    sample_ids: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Count and identify rows removed by held-out row-missing."""
    if before is None or after is None:
        return {}
    dropped = before.index.difference(after.index)
    if len(dropped) == 0:
        return {}
    if sample_ids is not None:
        aligned = sample_ids.reindex(dropped)
        ids = [str(v) for v in aligned.tolist()]
    else:
        ids = [str(i) for i in dropped.tolist()]
    return {
        'count': int(len(dropped)),
        'ids': ids,
        'index': [str(i) for i in dropped.tolist()],
    }


def apply_held_out_row_missing_after_feature_transform(
    feat: Optional['FeatureOutlierTransformer'],
    samp: Optional['SampleOutlierSampler'],
    X_test: Optional[pd.DataFrame] = None,
    X_external: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Apply :func:`drop_held_out_rows_by_original_missing` to test and external."""
    return (
        drop_held_out_rows_by_original_missing(feat, samp, X_test),
        drop_held_out_rows_by_original_missing(feat, samp, X_external),
    )


def fit_outlier_cleaning_report_estimators(
    X_train: pd.DataFrame,
    feat: Optional['FeatureOutlierTransformer'],
    samp: Optional['SampleOutlierSampler'],
    groups: Optional[pd.Series] = None,
    group_label: str = 'class',
) -> Dict[str, Any]:
    """
    Fit feature then sample cleaners in pipeline order for ``cleaning_report.json``.

    Sample-level fit must see feature-masked / column-dropped training data,
    matching CV refit and :func:`apply_train_fitted_outlier_cleaning`. Does not
    mutate ``X_train``.
    """
    report: Dict[str, Any] = {}
    X = X_train
    if feat is not None:
        feat.fit(X_train)
        report.update(getattr(feat, 'report_', {}) or {})
        transformed = feat.transform(X_train)
        if isinstance(transformed, pd.DataFrame):
            X = transformed
        else:
            X = _as_feature_frame(
                transformed,
                columns=list(getattr(feat, 'feature_names_in_', []) or []),
                index=X_train.index,
            )
    if samp is not None:
        dummy_y = pd.Series(np.zeros(len(X), dtype=int), index=X.index)
        work = X.copy() if isinstance(X, pd.DataFrame) else X
        kept, _ = samp.fit_resample(work, dummy_y)
        report.update(getattr(samp, 'report_', {}) or {})
        if groups is not None and isinstance(kept, pd.DataFrame) and len(kept) < len(X):
            try:
                report['rows_dropped_by_group'] = _rows_dropped_by_group(
                    X.index, kept.index, groups, group_label,
                )
            except Exception as exc:  # diagnostics only; never block the run
                logger.warning(f'Per-{group_label} dropped-row summary failed: {exc}')
    return report


def _rows_dropped_by_group(index_before, index_after, groups: pd.Series, group_label: str) -> Dict[str, str]:
    """Training rows removed by row cleaning per class or event status, logged once."""
    if isinstance(groups, pd.Series):
        g = groups.reindex(index_before)
    else:
        g = pd.Series(np.asarray(groups).ravel(), index=index_before)
    dropped = g[~index_before.isin(index_after)]
    out: Dict[str, str] = {}
    for level in sorted(g.dropna().unique().tolist(), key=str):
        n_total = int((g == level).sum())
        n_drop = int((dropped == level).sum())
        out[str(level)] = f'{n_drop}/{n_total} ({100.0 * n_drop / n_total:.1f}%)' if n_total else '0/0'
    print(
        f'[CLEANING] Training rows dropped by row cleaning per {group_label}: '
        + ', '.join(f'{k}: {v}' for k, v in out.items())
    )
    return out


# Pre-imputation steps applied at prediction (the outlier row sampler is fit-only).
PRE_IMPUTATION_TRANSFORM_STEPS = ('outlier_feature', 'correlation_filter')


def has_pre_imputation_steps(pipeline) -> bool:
    steps = getattr(pipeline, 'named_steps', None) or {}
    return any(name in steps for name in PRE_IMPUTATION_TRANSFORM_STEPS)


def apply_pre_imputation_steps(pipeline, X):
    """Apply a fitted pipeline's pre-imputation steps (outlier masking and column drops,
    correlation filter) to ``X``, as ``Pipeline.predict`` does.

    Use before running pipeline steps by hand from the imputer onwards.
    """
    for name, step in getattr(pipeline, 'steps', None) or []:
        if name in PRE_IMPUTATION_TRANSFORM_STEPS:
            X = step.transform(X)
    return X


def pre_imputation_dropped_columns(pipeline) -> list:
    """Columns the fitted pre-imputation steps drop (missing threshold, correlation)."""
    steps = getattr(pipeline, 'named_steps', None) or {}
    dropped = list(getattr(steps.get('outlier_feature'), 'columns_to_drop_', None) or [])
    dropped += list(getattr(steps.get('correlation_filter'), 'removed_features_', None) or [])
    return dropped


def pre_imputation_input_columns(pipeline):
    """Column names seen by the first pre-imputation step, or None."""
    for name, step in getattr(pipeline, 'steps', None) or []:
        if name in PRE_IMPUTATION_TRANSFORM_STEPS + ('outlier_sampler',):
            cols = getattr(step, 'feature_names_in_', None)
            if cols is not None:
                return list(cols)
    return None


def make_outlier_cleaning_estimators(
    method: Optional[str] = None,
    sample_level_method: Optional[str] = None,
    columns=None,
    row_missing_pct_enabled: bool = False,
    row_missing_pct: float = 50.0,
    col_missing_pct_enabled: bool = False,
    col_missing_pct: float = 50.0,
    categorical_groups: Optional[Dict[str, Dict[str, Any]]] = None,
    **method_kwargs: Any,
) -> Tuple[Optional[FeatureOutlierTransformer], Optional[SampleOutlierSampler]]:
    """Build pipeline-ready cleaning estimators (``None`` when inactive)."""
    feature_method, sample_method = resolve_outlier_cleaning_methods(
        method, sample_level_method,
    )
    # When the primary GUI method is sample-level only, FeatureOutlierTransformer
    # must not see that name as a feature-level method.
    feature_estimator = FeatureOutlierTransformer(
        method=feature_method,
        columns=columns,
        col_missing_pct_enabled=col_missing_pct_enabled,
        col_missing_pct=col_missing_pct,
        categorical_groups=categorical_groups,
        **method_kwargs,
    )
    sample_estimator = SampleOutlierSampler(
        method=None,
        sample_level_method=sample_method,
        columns=columns,
        row_missing_pct_enabled=row_missing_pct_enabled,
        row_missing_pct=row_missing_pct,
        categorical_groups=categorical_groups,
        **method_kwargs,
    )
    feat = feature_estimator if feature_estimator.is_active() else None
    samp = sample_estimator if sample_estimator.is_active() else None
    return feat, samp


def build_outlier_cleaning_pipeline_steps(
    method: Optional[str] = None,
    sample_level_method: Optional[str] = None,
    columns=None,
    row_missing_pct_enabled: bool = False,
    row_missing_pct: float = 50.0,
    col_missing_pct_enabled: bool = False,
    col_missing_pct: float = 50.0,
    categorical_groups: Optional[Dict[str, Dict[str, Any]]] = None,
    **method_kwargs: Any,
) -> Tuple[list, bool]:
    """Return ``(steps, needs_imblearn_pipeline)`` for supervised search pipelines."""
    feat, samp = make_outlier_cleaning_estimators(
        method=method,
        sample_level_method=sample_level_method,
        columns=columns,
        row_missing_pct_enabled=row_missing_pct_enabled,
        row_missing_pct=row_missing_pct,
        col_missing_pct_enabled=col_missing_pct_enabled,
        col_missing_pct=col_missing_pct,
        categorical_groups=categorical_groups,
        **method_kwargs,
    )
    steps = []
    if feat is not None:
        steps.append(('outlier_feature', feat))
    if samp is not None:
        steps.append(('outlier_sampler', samp))
    return steps, samp is not None


def build_pre_imputation_steps(
    method: Optional[str] = None,
    categorical_groups: Optional[Dict[str, Dict[str, Any]]] = None,
    correlation: Optional[Dict[str, Any]] = None,
    **cleaning_kwargs: Any,
) -> Tuple[list, bool]:
    """Outlier cleaning steps plus the optional correlation filter
    (``correlation={'method': ..., 'threshold': ...}``; None when disabled)."""
    steps, needs_imb = build_outlier_cleaning_pipeline_steps(
        method=method, categorical_groups=categorical_groups, **cleaning_kwargs,
    )
    if correlation:
        from shared.data.correlation_methods import CorrelationFilterTransformer

        steps.append(('correlation_filter', CorrelationFilterTransformer(
            method=correlation.get('method', 'pearson'),
            threshold=float(correlation.get('threshold', 0.99)),
            categorical_outcome=bool(correlation.get('categorical_outcome', False)),
        )))
    return steps, needs_imb


def write_correlation_filter_report(
    X_train,
    y_train,
    correlation: Dict[str, Any],
    output_folder: str,
    method: Optional[str] = None,
    categorical_groups: Optional[Dict[str, Dict[str, Any]]] = None,
    **cleaning_kwargs: Any,
) -> list:
    """Fit the pre-imputation steps on the training partition, as the final refit does,
    and write the correlation report there. Returns the removed features."""
    steps, _ = build_pre_imputation_steps(
        method=method, categorical_groups=categorical_groups,
        correlation=correlation, **cleaning_kwargs,
    )
    X, y = X_train, y_train
    for name, step in steps:
        if name == 'correlation_filter':
            step.set_params(report_folder=output_folder).fit(X, y)
            return list(step.removed_features_)
        if hasattr(step, 'fit_resample'):
            X, y = step.fit_resample(X, y)
        else:
            X = step.fit(X, y).transform(X)
    return []


def apply_train_fitted_outlier_cleaning(
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    X_external: Optional[pd.DataFrame] = None,
    *,
    method: Optional[str] = None,
    sample_level_method: Optional[str] = None,
    columns=None,
    row_missing_pct_enabled: bool = False,
    row_missing_pct: float = 50.0,
    col_missing_pct_enabled: bool = False,
    col_missing_pct: float = 50.0,
    categorical_groups: Optional[Dict[str, Dict[str, Any]]] = None,
    **method_kwargs: Any,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame], Dict[str, Any]]:
    """Fit cleaning rules and thresholds on ``X_train`` only and apply the
    fitted feature-level transform to ``X_test`` and ``X_external``.
    Sample-level outlier detection removes rows only from ``X_train``. The
    missing-value column drop is decided on train and applied everywhere; the
    row drop is a fixed user-set percentage of each frame's **original**
    missingness (not outlier-masked cells), applied to ``X_train`` inside
    ``fit_resample`` and to ``X_test``/``X_external`` before transform, so
    there is no leakage. Uses the same :class:`FeatureOutlierTransformer` and
    :class:`SampleOutlierSampler` as the CV pipelines.

    Returns ``(X_train_cleaned, X_test_cleaned, X_external_cleaned, report)``;
    ``X_test_cleaned``/``X_external_cleaned`` are ``None`` iff their input was.
    """
    report: Dict[str, Any] = {}
    X_train = X_train.copy()
    X_test = X_test.copy() if X_test is not None else None
    X_external = X_external.copy() if X_external is not None else None

    feat, samp = make_outlier_cleaning_estimators(
        method=method,
        sample_level_method=sample_level_method,
        columns=columns,
        row_missing_pct_enabled=row_missing_pct_enabled,
        row_missing_pct=row_missing_pct,
        col_missing_pct_enabled=col_missing_pct_enabled,
        col_missing_pct=col_missing_pct,
        categorical_groups=categorical_groups,
        **method_kwargs,
    )

    if feat is not None:
        feat.fit(X_train)
        report.update(getattr(feat, 'report_', {}) or {})

    # The held-out row % uses the original missingness, before outlier masking.
    if samp is not None:
        n_test_before = len(X_test) if X_test is not None else 0
        n_ext_before = len(X_external) if X_external is not None else 0
        X_test = drop_held_out_rows_by_original_missing(feat, samp, X_test)
        X_external = drop_held_out_rows_by_original_missing(feat, samp, X_external)
        if X_test is not None and len(X_test) != n_test_before:
            report['excessive_missing_rows_dropped_test'] = n_test_before - len(X_test)
        if X_external is not None and len(X_external) != n_ext_before:
            report['excessive_missing_rows_dropped_external'] = n_ext_before - len(X_external)

    if feat is not None:
        X_train = feat.transform(X_train)
        if X_test is not None:
            X_test = feat.transform(X_test)
        if X_external is not None:
            X_external = feat.transform(X_external)

    if samp is not None:
        dummy_y = pd.Series(np.zeros(len(X_train), dtype=int), index=X_train.index)
        X_train, _ = samp.fit_resample(X_train, dummy_y)
        if not isinstance(X_train, pd.DataFrame):
            X_train = _as_feature_frame(X_train, columns=samp.feature_names_in_)
        report.update(getattr(samp, 'report_', {}) or {})

    return X_train, X_test, X_external, report
