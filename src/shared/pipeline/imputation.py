# -*- coding: utf-8 -*-
"""
Imputation step that fills the remaining NaNs inside the search pipelines.

Methods: Simple, KNN, Iterative, MissForest (IterativeImputer with a small,
untuned random forest) and Matrix Completion (SoftImpute). Imputers get numeric
NaNs and leftover gaps are filled afterwards. IMPUTATION_PARAM_GRIDS lists the
GUI methods; only Simple Imputation has settings (strategy mean, median,
most_frequent or constant, and fill_value); IMPUTATION_OPTIMIZATION_GRIDS is merged into
the search grids. ImputationTransformer is the pipeline step;
SurvivalImputationStep wraps it to return named columns. Imputer and
run_imputation are for standalone use.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from sklearn.impute import SimpleImputer, KNNImputer
import pandas as pd
import warnings
import numpy as np
from fancyimpute import SoftImpute, NuclearNormMinimization
from loguru import logger
import os
from sklearn.base import BaseEstimator, TransformerMixin

from shared.data.missing_values import (
    prepare_matrix_for_imputation,
    fill_remaining_nan,
    normalize_missing_values,
    read_csv_normalized,
    missing_value_report,
)
from shared.app.random_seed import SEED

IMPUTATION_PARAM_GRIDS = {
    'Simple Imputation': {
        'strategy': {'type': 'combo', 'values': ['mean', 'median', 'most_frequent', 'constant'], 'default': 'median'},
        'fill_value': {'type': 'entry', 'default': 0},
    },
    'K-Nearest Neighbors Imputation': {
        # Not set by the user; tuned by the search
        'auto_optimized': True,
    },
    'Matrix Completion': {
        # Not set by the user; tuned by the search
        'auto_optimized': True,
    },
    'Iterative Imputation': {
        # Not set by the user; tuned by the search
        'auto_optimized': True,
    },
    'MissForest Imputation': {
        # Fixed lightweight RF settings (not searched)
        'auto_optimized': True,
    },
}

# Parameter grids for hyperparameter optimization
IMPUTATION_OPTIMIZATION_GRIDS = {
    'K-Nearest Neighbors Imputation': {
        'imputation_method__n_neighbors': [3, 5, 7, 10, 15, 20, 25, 30],
        'imputation_method__weights': ['uniform', 'distance'],
    },
    'Matrix Completion': {
        # SoftImpute is the only Matrix Completion backend.
        'imputation_method__method_matrix': ['softimpute'],
        'imputation_method__max_iters': [50, 100],
    },
    'Iterative Imputation': {
        # sklearn default max_iter is 10; random_state is fixed at 42
        'imputation_method__max_iter': [5, 10],
    },
    # MissForest Imputation has fixed settings, so no grid.
}


def standardization_stats(X) -> tuple[np.ndarray, np.ndarray]:
    """Per-column nanmean / nanstd; all-missing columns get 0 / 1, constant columns scale 1."""
    arr = np.asarray(X, dtype=float)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(arr, axis=0)
        scale = np.nanstd(arr, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return mean, scale


def softimpute_standardized(X, mean, scale, **softimpute_kwargs) -> np.ndarray:
    """SoftImpute on standardized data (mean init, scale-relative shrinkage), back-transformed."""
    Z = (np.asarray(X, dtype=float) - mean) / scale
    Z[:, np.isnan(Z).all(axis=0)] = 0.0
    kwargs = {'init_fill_method': 'mean', 'verbose': False, **softimpute_kwargs}
    return SoftImpute(**kwargs).fit_transform(Z) * scale + mean


def fit_softimpute_components(X, mean, scale, **softimpute_kwargs):
    """Complete the standardized training matrix with SoftImpute and keep its factors.

    Returns ``(factors, shrinkage)``: ``factors`` = V * sqrt(s - shrinkage) over the
    kept rank (n_features x rank), the ``B`` of SoftImpute's equivalent
    ridge-penalized factorization (Hastie et al., 2015).
    """
    Z = (np.asarray(X, dtype=float) - mean) / scale
    Z[:, np.isnan(Z).all(axis=0)] = 0.0
    kwargs = {'init_fill_method': 'mean', 'verbose': False, **softimpute_kwargs}
    if kwargs.get('shrinkage_value') is None:
        # SoftImpute's own default (max singular value / 50), computed here so the
        # kept factors use the same shrinkage as the completion.
        Z0 = np.where(np.isnan(Z), 0.0, Z)
        kwargs['shrinkage_value'] = float(np.linalg.svd(Z0, compute_uv=False)[0]) / 50.0 if Z0.size else 0.0
    shrinkage = float(kwargs['shrinkage_value'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)  # "not missing any values"
        Z_filled = SoftImpute(**kwargs).fit_transform(Z) if np.isnan(Z).any() else Z
    _, s, Vt = np.linalg.svd(Z_filled, full_matrices=False)
    d = np.maximum(s - shrinkage, 0.0)
    rank = int((d > 0).sum())
    return Vt[:rank].T * np.sqrt(d[:rank]), shrinkage


def softimpute_project(X, mean, scale, factors, shrinkage) -> np.ndarray:
    """Impute each row from its own observed values and the training factors: ridge
    fit of the observed (standardized) values on ``factors`` with the SoftImpute
    shrinkage as penalty (fold-in), missing cells filled from the fit. Rows are
    independent of each other; with nothing observed (or rank 0) a cell gets the
    training mean."""
    Z = (np.asarray(X, dtype=float) - mean) / scale
    out = Z.copy()
    missing = np.isnan(Z)
    if not missing.any():
        return out * scale + mean
    rank = factors.shape[1]
    patterns = {}
    for i in np.flatnonzero(missing.any(axis=1)):
        patterns.setdefault(missing[i].tobytes(), []).append(i)
    for idx in patterns.values():
        miss = np.flatnonzero(missing[idx[0]])
        obs = np.flatnonzero(~missing[idx[0]])
        if rank == 0 or obs.size == 0:
            out[np.ix_(idx, miss)] = 0.0
            continue
        B_obs = factors[obs]
        coef = np.linalg.solve(
            B_obs.T @ B_obs + shrinkage * np.eye(rank), B_obs.T @ Z[np.ix_(idx, obs)].T,
        )
        out[np.ix_(idx, miss)] = (factors[miss] @ coef).T
    return out * scale + mean


class _IterativeKeepEmpty:
    """
    IterativeImputer that keeps all-NaN columns without sklearn 1.5.2's
    ``keep_empty_features=True`` bug (which skips the iterations and returns only
    the initial mean fill).

    Non-empty columns are imputed with ``keep_empty_features=False``, and columns
    that were all NaN at fit time are put back as zeros.
    """

    def __init__(self, **iterative_kwargs):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

        kwargs = dict(iterative_kwargs)
        kwargs['keep_empty_features'] = False
        self._imputer = IterativeImputer(**kwargs)
        self.empty_mask_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.empty_mask_ = np.all(np.isnan(X), axis=0)
        keep = ~self.empty_mask_
        if not keep.any():
            self._imputer = None
            return self
        self._imputer.fit(X[:, keep])
        return self

    def transform(self, X):
        if self.empty_mask_ is None:
            raise ValueError('Iterative imputer has not been fitted yet.')
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[1] != self.empty_mask_.shape[0]:
            raise ValueError(
                f'Expected {self.empty_mask_.shape[0]} column(s), got {X.shape[1]}.'
            )
        out = np.zeros((X.shape[0], X.shape[1]), dtype=float)
        keep = ~self.empty_mask_
        if self._imputer is not None and keep.any():
            out[:, keep] = self._imputer.transform(X[:, keep])
        return out

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class Imputer:
    def __init__(self, data: pd.DataFrame, task_type: str = 'classification'):
        """
        Parameters:
        -----------
        data : pd.DataFrame
            Input data with missing values
        task_type : str
            'classification' or 'regression'
        """
        self.data = normalize_missing_values(data.copy())
        self.task_type = task_type
        self.imputed_data = None
        
        if task_type not in ['classification', 'regression']:
            raise ValueError("task_type must be 'classification' or 'regression'")
    
    def simple_imputation(self, strategy: str = 'median', **kwargs) -> pd.DataFrame:
        """
        Apply simple imputation.

        Parameters:
        -----------
        strategy : str
            'mean', 'median', 'most_frequent' or 'constant'
        **kwargs : dict
            fill_value (for 'constant'), copy

        Returns:
        --------
        pd.DataFrame
        """
        numeric_data = prepare_matrix_for_imputation(self.data)
        if strategy == 'mean':
            imputer = SimpleImputer(strategy='mean', **kwargs)
            transformed = imputer.fit_transform(numeric_data)
            self.data = pd.DataFrame(
                fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
            )
            self.save_imputed_data('mean_imputed_data.csv')
            
        elif strategy == 'median':
            imputer = SimpleImputer(strategy='median', **kwargs)
            transformed = imputer.fit_transform(numeric_data)
            self.data = pd.DataFrame(
                fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
            )
            self.save_imputed_data('median_imputed_data.csv')
            
        elif strategy == 'most_frequent':
            imputer = SimpleImputer(strategy='most_frequent', **kwargs)
            transformed = imputer.fit_transform(numeric_data)
            self.data = pd.DataFrame(
                fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
            )
            self.save_imputed_data('most_frequent_imputed_data.csv')
            
        elif strategy == 'constant':
            fill_value = kwargs.get('fill_value', 0)
            imputer = SimpleImputer(strategy='constant', fill_value=fill_value, **kwargs)
            transformed = imputer.fit_transform(numeric_data)
            self.data = pd.DataFrame(
                fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
            )
            self.save_imputed_data('constant_imputed_data.csv')
            
        else:
            raise ValueError(f"Invalid strategy: {strategy}. Choose from: mean, median, most_frequent, constant")
        
        return self.data
    
    
    def knn_imputation(self, n_neighbors: int = 10, **kwargs) -> pd.DataFrame:
        """
        Apply KNN imputation.

        Parameters:
        -----------
        n_neighbors : int
        **kwargs : dict
            weights (prediction weight function), copy

        Returns:
        --------
        pd.DataFrame
        """
        # The metric is not a user setting; nan_euclidean handles missing values.
        if 'metric' not in kwargs:
            kwargs['metric'] = 'nan_euclidean'
        
        numeric_data = prepare_matrix_for_imputation(self.data)
        imputer = KNNImputer(n_neighbors=n_neighbors, **kwargs)
        transformed = imputer.fit_transform(numeric_data)
        self.data = pd.DataFrame(
            fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
        )
        self.save_imputed_data('knn_imputed_data.csv')
        return self.data
    
    def matrix_completion(self, method: str = 'softimpute', **kwargs) -> pd.DataFrame:
        """
        Apply matrix completion.

        Parameters:
        -----------
        method : str
            'softimpute'
        **kwargs : dict
            convergence_threshold, max_iters

        Returns:
        --------
        pd.DataFrame
        """
        numeric_data = prepare_matrix_for_imputation(self.data)
        if method == 'softimpute':
            mean, scale = standardization_stats(numeric_data)
            transformed = softimpute_standardized(numeric_data, mean, scale, **kwargs)
            self.data = pd.DataFrame(
                fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
            )
            self.save_imputed_data('softimpute_imputed_data.csv')
        else:
            raise ValueError(f"Unknown matrix completion method: {method}. Choose from: softimpute")
        
        return self.data

    def iterative_imputation(self, **kwargs) -> pd.DataFrame:
        """
        Apply sklearn's IterativeImputer; ``kwargs`` (max_iter, estimator, ...)
        are passed to it.

        Returns:
        --------
        pd.DataFrame
        """
        # random_state is fixed (not searched) for reproducibility
        if 'random_state' not in kwargs:
            kwargs['random_state'] = 42

        numeric_data = prepare_matrix_for_imputation(self.data)
        transformed = _IterativeKeepEmpty(**kwargs).fit_transform(numeric_data)
        self.data = pd.DataFrame(
            fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
        )
        self.save_imputed_data('iterative_imputed_data.csv')
        return self.data

    def missforest_imputation(self, **kwargs) -> pd.DataFrame:
        """
        MissForest-style imputation via IterativeImputer + RandomForestRegressor.

        Uses a lightweight random forest (settings from sklearn's MissForest-style
        example) to keep the search runtime practical.
        """
        from sklearn.ensemble import RandomForestRegressor

        numeric_data = prepare_matrix_for_imputation(self.data)
        estimator = kwargs.pop('estimator', None) or RandomForestRegressor(
            n_estimators=5,
            max_depth=10,
            bootstrap=True,
            max_samples=0.5,
            random_state=SEED,
        )
        if 'random_state' not in kwargs:
            kwargs['random_state'] = 42
        if 'max_iter' not in kwargs:
            kwargs['max_iter'] = 10
        transformed = _IterativeKeepEmpty(estimator=estimator, **kwargs).fit_transform(numeric_data)
        self.data = pd.DataFrame(
            fill_remaining_nan(transformed), columns=numeric_data.columns, index=self.data.index,
        )
        self.save_imputed_data('missforest_imputed_data.csv')
        return self.data

    def get_missing_stats(self) -> dict:
        """
        Get statistics about missing values.
        
        Returns:
        --------
        dict
            Dictionary containing missing value statistics
        """
        missing_stats = {
            'total_missing': self.data.isnull().sum().sum(),
            'missing_by_column': self.data.isnull().sum().to_dict(),
            'missing_percentage': (self.data.isnull().sum() / len(self.data) * 100).to_dict()
        }
        return missing_stats

    def save_imputed_data(self, filename: str):
        """Save the imputed data to a CSV file in the Results directory."""
        if self.data is None:
            logger.error('No imputed data to save')
            return None

        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        save_path = os.path.join(project_root, 'Results', filename)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        try:
            self.data.to_csv(save_path, index=False)
            logger.info(f'Saved imputed data to: {save_path}')
            return save_path
        except Exception as e:
            logger.error(f'Error saving imputed data: {e}')
            return None


class ImputationTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible imputation transformer for use in pipelines.
    """
    
    def __init__(self, strategy='mean', method='simple', n_neighbors=5, weights='uniform', max_iter=10, random_state=SEED, max_iters=100, method_matrix='softimpute', **kwargs):
        """
        Parameters:
        -----------
        strategy : str
            Simple imputation strategy ('mean', 'median', 'most_frequent', 'constant')
        method : str
            'simple', 'knn' or 'iterative'
        n_neighbors, weights : int, str
            KNN settings (weights 'uniform' or 'distance')
        max_iter : int
            Iterative imputation iterations
        random_state : int
            For Iterative / MissForest (fixed default: 42)
        max_iters : int
            Matrix Completion iterations (default 100)
        method_matrix : str
            Matrix Completion backend (search uses softimpute only)
        **kwargs : dict
            Passed to the imputation method
        """
        self.strategy = strategy
        self.method = method
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.max_iter = max_iter
        self.random_state = random_state
        self.max_iters = max_iters
        self.method_matrix = method_matrix
        self.kwargs = kwargs
        self.imputer = None
        self._feature_columns_ = None

    def get_params(self, deep=True):
        # Extra settings (e.g. fill_value) are part of the params, so clone keeps them.
        params = super().get_params(deep=deep)
        params.update(self.kwargs or {})
        return params

    def set_params(self, **params):
        own = set(super().get_params(deep=False))
        extra = {k: params.pop(k) for k in list(params) if k not in own}
        self.kwargs = {**(self.kwargs or {}), **extra}
        return super().set_params(**params)

    @staticmethod
    def _matrix_completion_backend_kwargs(raw_kwargs):
        """Strip QuadML/search keys that fancyimpute backends do not accept."""
        skip = {
            'method',
            'method_matrix',
            'max_iters',
            'strategy',
            'n_neighbors',
            'weights',
            'max_iter',
            'random_state',
        }
        return {k: v for k, v in dict(raw_kwargs or {}).items() if k not in skip}

    def _prepare_X(self, X):
        """Normalize missing tokens and coerce features to numeric."""
        if isinstance(X, pd.DataFrame):
            self._feature_columns_ = list(X.columns)
            return prepare_matrix_for_imputation(X, columns=self._feature_columns_)
        self._feature_columns_ = None
        return prepare_matrix_for_imputation(X)

    def _finalize_output(self, X_prep, transformed):
        """Ensure no NaN remains; one output column per input column, in order."""
        arr = fill_remaining_nan(transformed)
        if arr.shape[1] != X_prep.shape[1]:
            raise ValueError(
                f'Imputation returned {arr.shape[1]} column(s) for {X_prep.shape[1]} input column(s).'
            )
        return arr

    def fit(self, X, y=None):
        """Fit the imputer to the data."""
        X_prep = self._prepare_X(X)
        if X_prep.isna().all().any():
            all_nan = [c for c in X_prep.columns if X_prep[c].isna().all()]
            logger.warning(
                f'Columns with only missing values before imputation fit (kept, filled with a '
                f'constant: 0, or fill_value for the constant strategy): {all_nan}'
            )

        if self.method == 'Simple Imputation':
            self.imputer = SimpleImputer(strategy=self.strategy, keep_empty_features=True, **self.kwargs)
        elif self.method == 'K-Nearest Neighbors Imputation':
            # Instance attributes (set by sklearn via set_params), else kwargs or defaults
            n_neighbors = getattr(self, 'n_neighbors', self.kwargs.get('n_neighbors', 5))
            weights = getattr(self, 'weights', self.kwargs.get('weights', 'uniform'))
            # Default metric (not a user setting, not stored in self.kwargs).
            knn_kwargs = {'metric': 'nan_euclidean', 'keep_empty_features': True, **self.kwargs}
            self.imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights, **knn_kwargs)
        elif self.method == 'Iterative Imputation':
            # Instance attributes (set by sklearn via set_params), else kwargs or defaults.
            # Avoid IterativeImputer(keep_empty_features=True) on sklearn 1.5.2 (sklearn #29375).
            max_iter = getattr(self, 'max_iter', self.kwargs.get('max_iter', 10))
            random_state = getattr(self, 'random_state', self.kwargs.get('random_state', 42))
            self.imputer = _IterativeKeepEmpty(
                max_iter=max_iter, random_state=random_state, **self.kwargs,
            )
        elif self.method == 'MissForest Imputation':
            # Lightweight RF (sklearn MissForest-style example settings) to keep the search fast.
            from sklearn.ensemble import RandomForestRegressor
            self.imputer = _IterativeKeepEmpty(
                estimator=RandomForestRegressor(
                    n_estimators=5,
                    max_depth=10,
                    bootstrap=True,
                    max_samples=0.5,
                    random_state=SEED,
                ),
                max_iter=10,
                random_state=SEED,
            )
        elif self.method == 'Matrix Completion':
            # SoftImpute is the search default.
            matrix_method = getattr(self, 'method_matrix', self.kwargs.get('method', 'softimpute'))
            try:
                max_iters = int(getattr(self, 'max_iters', self.kwargs.get('max_iters', 100)))
            except (TypeError, ValueError):
                max_iters = 100
            max_iters = max(1, min(max_iters, 100))  # Cap for combo-search stability
            backend_kwargs = self._matrix_completion_backend_kwargs(self.kwargs)
            if matrix_method != 'softimpute':
                raise ValueError(f"Unknown matrix completion method: {matrix_method}")
            self.imputer = {'max_iters': max_iters, **backend_kwargs}
        elif self.method == 'softimpute':
            self.imputer = self._matrix_completion_backend_kwargs(self.kwargs)
        else:
            raise ValueError(f"Unknown imputation method: {self.method}")

        if self.method in ['softimpute', 'Matrix Completion']:
            # Standardize with training statistics; keep the training low-rank structure
            # so new rows are imputed from it (SoftImpute itself has no transform).
            self.softimpute_mean_, self.softimpute_scale_ = standardization_stats(X_prep)
            self.softimpute_factors_, self.softimpute_shrinkage_ = fit_softimpute_components(
                X_prep, self.softimpute_mean_, self.softimpute_scale_, **self.imputer,
            )
            return self
        self.imputer.fit(X_prep)
        return self
    
    def transform(self, X):
        """Transform the data using the fitted imputer."""
        if self.imputer is None:
            raise ValueError("Imputer has not been fitted yet.")
        X_prep = self._prepare_X(X)
        # Matrix Completion imputes rows from the training low-rank structure; older
        # saved models complete the incoming matrix itself.
        if self.method in ['softimpute', 'Matrix Completion'] and not hasattr(self, 'softimpute_mean_'):
            transformed = self.imputer.fit_transform(X_prep)  # model saved before standardization
        elif self.method in ['softimpute', 'Matrix Completion'] and hasattr(self, 'softimpute_factors_'):
            transformed = softimpute_project(
                X_prep, self.softimpute_mean_, self.softimpute_scale_,
                self.softimpute_factors_, self.softimpute_shrinkage_,
            )
        elif self.method in ['softimpute', 'Matrix Completion']:  # saved before inductive transform
            transformed = softimpute_standardized(
                X_prep, self.softimpute_mean_, self.softimpute_scale_, **self.imputer,
            )
        else:
            transformed = self.imputer.transform(X_prep)
        out = self._finalize_output(X_prep, transformed)
        remaining = int(np.isnan(out).sum())
        if remaining:
            logger.warning(f'Imputation left {remaining} NaN values; applied fallback fill.')
        return out


def imputation(strategy='mean', method='simple', **kwargs):
    """
    Create an ImputationTransformer for scikit-learn pipelines.

    Parameters:
    -----------
    strategy : str
        Simple imputation strategy ('mean', 'median', 'most_frequent', 'constant')
    method : str
        'simple', 'knn' or 'iterative'
    **kwargs : dict
        Passed to the imputation method
    """
    return ImputationTransformer(strategy=strategy, method=method, **kwargs)


def _as_2d_array(X) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def coerce_survival_feature_frame(
    X,
    columns: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, List[str]]:
    """Ensure a 2-D float DataFrame with stable column names (survival pipelines)."""
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        return df, list(df.columns)

    arr = _as_2d_array(X)
    n = arr.shape[1]
    if columns is None or len(columns) != n:
        columns = [f'feature_{i}' for i in range(n)]
    cols = list(columns)
    return pd.DataFrame(arr, columns=cols), cols


class SurvivalImputationStep(BaseEstimator, TransformerMixin):
    """
    Survival-only wrapper around :class:`ImputationTransformer` that returns a
    DataFrame, because its numpy output would make sklearn record columns as
    ``feature_0``, ``feature_1``, ... Classification and regression pipelines
    use :func:`imputation` directly.
    """

    def __init__(self, strategy='mean', method='Simple Imputation', **kwargs):
        self.strategy = strategy
        self.method = method
        self.kwargs = dict(kwargs)
        self._inner = None
        self.feature_columns_: List[str] = []

    def fit(self, X, y=None):
        X_df, cols = coerce_survival_feature_frame(X)
        self.feature_columns_ = cols
        self._inner = imputation(
            strategy=self.strategy,
            method=self.method,
            **self.kwargs,
        )
        self._inner.fit(X_df)
        return self

    def transform(self, X):
        if self._inner is None:
            raise ValueError('SurvivalImputationStep is not fitted.')
        X_df, _ = coerce_survival_feature_frame(X, columns=self.feature_columns_)
        out = self._inner.transform(X_df)
        arr = _as_2d_array(out)
        cols = list(self.feature_columns_)
        if arr.shape[1] != len(cols):
            cols = [f'feature_{i}' for i in range(arr.shape[1])]
        index = X_df.index if isinstance(X_df, pd.DataFrame) else None
        return pd.DataFrame(arr, columns=cols, index=index)

    def get_params(self, deep=True):
        return {'strategy': self.strategy, 'method': self.method, **self.kwargs}

    def set_params(self, **params):
        for key, value in params.items():
            if key in ('strategy', 'method'):
                setattr(self, key, value)
            else:
                self.kwargs[key] = value
        return self


def survival_imputation(strategy='mean', method='Simple Imputation', **kwargs) -> SurvivalImputationStep:
    """Factory for survival search pipelines (all GUI imputation methods supported)."""
    return SurvivalImputationStep(strategy=strategy, method=method, **kwargs)


def run_imputation(input_path, output_path=None, method='Simple Imputation', strategy='mean', **kwargs):
    """
    GUI helper: impute a csv/xlsx file and save it to ``output_path`` (optional).
    ``method`` is 'Simple Imputation', 'K-Nearest Neighbors Imputation',
    'Matrix Completion', 'Iterative Imputation' or 'MissForest Imputation'
    (else ValueError); ``strategy`` is for simple; ``kwargs`` go to the imputer.
    Returns the output path (default under GUI/Results).
    """
    if str(input_path).lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(input_path, engine='openpyxl')
        df = normalize_missing_values(df)
    else:
        df = read_csv_normalized(input_path)
    imputer = Imputer(df)
    valid_params = {
        'simple': {'strategy', 'fill_value', 'copy'},
        'knn_imputer': {'n_neighbors', 'weights', 'copy'},
        'matrix': {'matrix_method', 'max_iters', 'convergence_threshold'},
        'iterative': {'max_iter', 'estimator', 'initial_strategy', 'skip_complete', 'min_value', 'max_value', 'verbose', 'sample_posterior', 'tol', 'n_nearest_features', 'imputation_order'},
    }
    filtered_kwargs = {}
    if method == 'Simple Imputation':
        for k in kwargs:
            if k in valid_params['simple']:
                filtered_kwargs[k] = kwargs[k]
            else:
                logger.warning(f'Ignoring irrelevant parameter for simple imputer: {k}')
        imputed_data = imputer.simple_imputation(strategy=strategy, **filtered_kwargs)
        filename = 'simple_imputed_data.csv'
    elif method == 'K-Nearest Neighbors Imputation':
        for k in kwargs:
            if k in valid_params['knn_imputer']:
                filtered_kwargs[k] = kwargs[k]
            else:
                logger.warning(f'Ignoring irrelevant parameter for knn_imputer: {k}')
        n_neighbors = filtered_kwargs.get('n_neighbors', 5)
        imputed_data = imputer.knn_imputation(n_neighbors=n_neighbors, **filtered_kwargs)
        filename = 'knn_imputed_data.csv'
    elif method == 'Matrix Completion':
        for k in kwargs:
            if k in valid_params['matrix']:
                filtered_kwargs[k] = kwargs[k]
            else:
                logger.warning(f'Ignoring irrelevant parameter for matrix imputer: {k}')
        matrix_method = filtered_kwargs.get('matrix_method', 'softimpute')
        imputed_data = imputer.matrix_completion(method=matrix_method, **filtered_kwargs)
        filename = f'{matrix_method}_imputed_data.csv'
    elif method == 'Iterative Imputation':
        for k in kwargs:
            if k in valid_params['iterative']:
                filtered_kwargs[k] = kwargs[k]
            else:
                logger.warning(f'Ignoring irrelevant parameter for iterative imputer: {k}')
        imputed_data = imputer.iterative_imputation(**filtered_kwargs)
        filename = 'iterative_imputed_data.csv'
    elif method == 'MissForest Imputation':
        # Fixed lightweight RF settings (not searched)
        imputed_data = imputer.missforest_imputation()
        filename = 'missforest_imputed_data.csv'
    else:
        raise ValueError(
            f"Unknown imputation method: {method}. Choose from: Simple Imputation, "
            f"K-Nearest Neighbors Imputation, Matrix Completion, Iterative Imputation, "
            f"MissForest Imputation"
        )
    if output_path is None:
        output_path = os.path.join('GUI/Results', filename)
    imputed_data.to_csv(output_path, index=False)
    return output_path



