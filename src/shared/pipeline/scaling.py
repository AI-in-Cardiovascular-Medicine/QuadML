# -*- coding: utf-8 -*-
"""
Feature scaling step for the search pipelines (runs after imputation).

Methods: None, Standard, Min-Max, Robust, Max Absolute, Power Transformer
(always Yeo-Johnson, which unlike Box-Cox accepts zero and negative values, so
a held-out fold cannot break it), Quantile Transformer (n_quantiles capped to
n_samples) and Normalizer. SCALING_PARAM_GRIDS lists methods for the GUI;
SCALING_OPTIMIZATION_GRIDS options are merged into the search grids.

ScalingTransformer is the pipeline step (from make_scaling());
SurvivalScalingStep wraps it to return a DataFrame with named columns. Scaler
and run_scaling are for standalone use.
"""
from __future__ import annotations

from typing import List

from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler,
    PowerTransformer, QuantileTransformer, Normalizer
)
import numpy as np
import pandas as pd

from shared.pipeline.imputation import coerce_survival_feature_frame
from shared.app.random_seed import SEED
from loguru import logger
import os
from sklearn.base import BaseEstimator, TransformerMixin


# Yeo-Johnson columns with |lambda| above this or a collapsed output are refit
# on standardized values (year / date / large-offset features).
_YJ_MAX_ABS_LAMBDA = 5.0


class SafeYeoJohnson(BaseEstimator, TransformerMixin):
    """Yeo-Johnson (then standardization) per column. A column whose raw fit fails,
    collapses or picks an extreme lambda is refit on standardized values, and is
    only standardized if that also fails. Other columns are unchanged."""

    method = 'yeo-johnson'

    @staticmethod
    def _fit_yj(col):
        """Fitted Yeo-Johnson for one column, or None when unusable."""
        try:
            with np.errstate(all='ignore'):
                yj = PowerTransformer(method='yeo-johnson').fit(col)
                z = yj.transform(col)
        except Exception:
            return None
        if not (
            np.all(np.isfinite(z))
            and abs(float(np.std(z)) - 1.0) < 1e-3
            and abs(float(yj.lambdas_[0])) <= _YJ_MAX_ABS_LAMBDA
        ):
            return None
        return yj

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.steps_ = []
        refit = []
        for j in range(X.shape[1]):
            col = X[:, [j]]
            yj = self._fit_yj(col)
            if yj is not None:
                self.steps_.append((None, yj))
                continue
            refit.append(j)
            centre = StandardScaler().fit(col)
            self.steps_.append((centre, self._fit_yj(centre.transform(col))))
        if refit:
            logger.warning(
                'Power Transformer: {} column(s) refit on standardized values '
                '(raw Yeo-Johnson failed, collapsed or gave an extreme lambda): {}',
                len(refit), refit,
            )
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty_like(X)
        for j, (centre, yj) in enumerate(self.steps_):
            col = X[:, [j]] if centre is None else centre.transform(X[:, [j]])
            with np.errstate(all='ignore'):
                out[:, [j]] = yj.transform(col) if yj is not None else col
        return out


class QuantileKeepBinary(BaseEstimator, TransformerMixin):
    """Quantile transform of the columns with more than two training values;
    binary and constant columns are min-max scaled to 0/1 instead of being
    pushed to the +-5.2 tails of the normal output."""

    def __init__(self, output_distribution='normal', n_quantiles=1000, subsample=10_000, random_state=None):
        self.output_distribution = output_distribution
        self.n_quantiles = n_quantiles
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        n_levels = [len(np.unique(c[np.isfinite(c)])) for c in X.T]
        self.binary_ = [j for j, n in enumerate(n_levels) if n <= 2]
        self.other_ = [j for j, n in enumerate(n_levels) if n > 2]
        with np.errstate(all='ignore'):
            self.min_ = np.nanmin(X[:, self.binary_], axis=0) if self.binary_ else np.array([])
            span = np.nanmax(X[:, self.binary_], axis=0) - self.min_ if self.binary_ else np.array([])
        self.span_ = np.where(np.isfinite(span) & (span > 0), span, 1.0)
        self.min_ = np.where(np.isfinite(self.min_), self.min_, 0.0)
        self.qt_ = None
        if self.other_:
            self.qt_ = QuantileTransformer(
                output_distribution=self.output_distribution, n_quantiles=self.n_quantiles,
                subsample=self.subsample, random_state=self.random_state,
            ).fit(X[:, self.other_])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty_like(X)
        if self.other_:
            out[:, self.other_] = self.qt_.transform(X[:, self.other_])
        if self.binary_:
            out[:, self.binary_] = (X[:, self.binary_] - self.min_) / self.span_
        return out


class IdentityScaler(BaseEstimator, TransformerMixin):
    """Passthrough scaler for the Scaling method ``None``."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


class Scaler:
    def __init__(self, data: pd.DataFrame, task_type: str = 'classification'):
        """
        Parameters:
        -----------
        data : pd.DataFrame
            Data to scale.
        task_type : str
            'classification' or 'regression'.
        """
        self.data = data
        self.task_type = task_type
        self.scaled_data = None
        
        if task_type not in ['classification', 'regression']:
            raise ValueError("task_type must be 'classification' or 'regression'")
    
    def standard_scaling(self, **kwargs) -> pd.DataFrame:
        """
        Apply standard (z-score) scaling.

        Parameters:
        -----------
        **kwargs : dict
            Passed to StandardScaler.
        """
        scaler = StandardScaler(**kwargs)
        self.data = pd.DataFrame(scaler.fit_transform(self.data), columns=self.data.columns, index=self.data.index)
        self.save_scaled_data('standard_scaled_data.csv')
        return self.data
    
    def minmax_scaling(self, **kwargs) -> pd.DataFrame:
        """
        Apply min-max scaling to [0, 1].

        Parameters:
        -----------
        **kwargs : dict
            Passed to MinMaxScaler.
        """
        scaler = MinMaxScaler(**kwargs)
        self.data = pd.DataFrame(scaler.fit_transform(self.data), columns=self.data.columns, index=self.data.index)
        self.save_scaled_data('minmax_scaled_data.csv')
        return self.data
    
    def robust_scaling(self, **kwargs) -> pd.DataFrame:
        """
        Apply robust (percentile-based) scaling.

        Parameters:
        -----------
        **kwargs : dict
            Passed to RobustScaler.
        """
        scaler = RobustScaler(**kwargs)
        self.data = pd.DataFrame(scaler.fit_transform(self.data), columns=self.data.columns, index=self.data.index)
        self.save_scaled_data('robust_scaled_data.csv')
        return self.data
    
    def maxabs_scaling(self, **kwargs) -> pd.DataFrame:
        """
        Apply max absolute scaling.

        Parameters:
        -----------
        **kwargs : dict
            Passed to MaxAbsScaler.
        """
        scaler = MaxAbsScaler(**kwargs)
        self.data = pd.DataFrame(scaler.fit_transform(self.data), columns=self.data.columns, index=self.data.index)
        self.save_scaled_data('maxabs_scaled_data.csv')
        return self.data

    def power_transformation(self, method: str = 'yeo-johnson', **kwargs) -> pd.DataFrame:
        """
        Apply a power transformation.

        Parameters:
        -----------
        method : str
            'yeo-johnson' or 'box-cox'.
        **kwargs : dict
            Passed to PowerTransformer.
        """
        scaler = PowerTransformer(method=method, **kwargs)
        self.data = pd.DataFrame(scaler.fit_transform(self.data), columns=self.data.columns, index=self.data.index)
        self.save_scaled_data(f'power_{method}_transformed_data.csv')
        return self.data

    def quantile_transformation(self, output_distribution: str = 'normal', **kwargs) -> pd.DataFrame:
        """
        Apply a quantile transformation to a target distribution.

        Parameters:
        -----------
        output_distribution : str
            'normal' or 'uniform'.
        **kwargs : dict
            Passed to QuantileTransformer.
        """
        kwargs.setdefault('random_state', SEED)
        scaler = QuantileTransformer(output_distribution=output_distribution, **kwargs)
        self.data = pd.DataFrame(scaler.fit_transform(self.data), columns=self.data.columns, index=self.data.index)
        self.save_scaled_data(f'quantile_{output_distribution}_transformed_data.csv')
        return self.data

    def normalization(self, norm: str = 'l2', **kwargs) -> pd.DataFrame:
        """
        Scale individual samples to unit norm.

        Parameters:
        -----------
        norm : str
            'l1', 'l2' or 'max'.
        **kwargs : dict
            Passed to Normalizer.
        """

        scaler = Normalizer(norm=norm, **kwargs)
        self.data = pd.DataFrame(scaler.fit_transform(self.data), columns=self.data.columns, index=self.data.index)
        self.save_scaled_data(f'{norm}_normalized_data.csv')
        return self.data
    
    def save_scaled_data(self, filename: str):
        """Save the scaled data to a CSV file in the Results directory."""
        if self.data is None:
            logger.error('No scaled data to save')
            return None

        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        save_path = os.path.join(project_root, 'Results', filename)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        try:
            self.data.to_csv(save_path, index=False)
            logger.info(f'Saved scaled data to: {save_path}')
            return save_path
        except Exception as e:
            logger.error(f'Error saving scaled data: {e}')
            return None
        



class ScalingTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible scaling transformer for use in pipelines.
    """
    
    def __init__(
        self,
        method='Standard Scaler',
        norm='l2',
        output_distribution='normal',
        power_method='yeo-johnson',
        **kwargs,
    ):
        """
        Parameters:
        -----------
        method : str
            Scaling method name (e.g. Standard Scaler, Power Transformer).
        norm : str
            Normalizer norm (l1, l2, max), tuned by the search.
        output_distribution : str
            Quantile Transformer output distribution, tuned by the search.
        power_method : str
            Ignored, since Power Transformer always uses Yeo-Johnson; accepted
            so old saved configs with a ``power_method`` value still load.
        **kwargs : dict
            Passed to the scaling method.
        """
        self.method = method
        self.norm = norm
        self.output_distribution = output_distribution
        self.power_method = power_method
        self.kwargs = kwargs
        self.scaler = None
        
    def fit(self, X, y=None):
        """Fit the scaler to the data."""
        if self.method == 'Standard Scaler':
            self.scaler = StandardScaler(**self.kwargs)
        elif self.method == 'Min-Max Scaler':
            self.scaler = MinMaxScaler(**self.kwargs)
        elif self.method == 'Robust Scaler':
            self.scaler = RobustScaler(**self.kwargs)
        elif self.method == 'Max Absolute Scaler':
            self.scaler = MaxAbsScaler(**self.kwargs)
        elif self.method == 'Power Transformer':
            # Always Yeo-Johnson: unlike Box-Cox it accepts values <= 0, so a
            # held-out value <= 0 cannot break a transform fit on strictly
            # positive training data. self.power_method is ignored.
            self.scaler = SafeYeoJohnson()
        elif self.method == 'Quantile Transformer':
            output_dist = getattr(self, 'output_distribution', 'normal')
            extra = {k: v for k, v in self.kwargs.items() if k != 'output_distribution'}
            # Keep n_quantiles valid for small datasets (avoids an sklearn warning).
            try:
                n_samples = int(len(X))
            except Exception:
                n_samples = 0
            if n_samples > 0:
                user_q = int(extra.get('n_quantiles', 1000))
                extra['n_quantiles'] = max(1, min(user_q, n_samples))
            extra.setdefault('random_state', SEED)
            extra = {k: v for k, v in extra.items() if k in ('n_quantiles', 'subsample', 'random_state')}
            self.scaler = QuantileKeepBinary(output_distribution=output_dist, **extra)
        elif self.method == 'Normalizer':
            norm = getattr(self, 'norm', 'l2')
            extra = {k: v for k, v in self.kwargs.items() if k != 'norm'}
            self.scaler = Normalizer(norm=norm, **extra)
        elif self.method in (None, 'None') or str(self.method).strip().lower() == 'none':
            self.scaler = IdentityScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")
        
        self.scaler.fit(X)
        return self
    
    def transform(self, X):
        """Transform the data using the fitted scaler."""
        if self.scaler is None:
            raise ValueError("Scaler has not been fitted yet.")
        return self.scaler.transform(X)


def make_scaling(method='StadardScaler', **kwargs):
    """
    Create a scaling transformer for scikit-learn pipelines.

    Parameters:
    -----------
    method : str
        Name as in SCALING_PARAM_GRIDS ('Standard Scaler', ..., 'None').
    **kwargs : dict
        Passed to the scaling method.

    Returns:
    --------
    ScalingTransformer
    """
    return ScalingTransformer(method=method, **kwargs)


class SurvivalScalingStep(BaseEstimator, TransformerMixin):
    """
    Survival-only wrapper around :func:`make_scaling`.

    Always emits a DataFrame with the same column names as at fit time.
    Classification and regression pipelines use :func:`make_scaling` directly.
    """

    def __init__(self, method='Standard Scaler', norm='l2', output_distribution='normal', power_method='yeo-johnson', **kwargs):
        self.method = method
        self.norm = norm
        self.output_distribution = output_distribution
        self.power_method = power_method
        self.kwargs = kwargs
        self._inner = None
        self.feature_columns_: List[str] = []

    def fit(self, X, y=None):
        X_df, cols = coerce_survival_feature_frame(X)
        self.feature_columns_ = cols
        self._inner = make_scaling(
            method=self.method,
            norm=self.norm,
            output_distribution=self.output_distribution,
            power_method=self.power_method,
            **self.kwargs,
        )
        self._inner.fit(X_df)
        return self

    def transform(self, X):
        if self._inner is None:
            raise ValueError('SurvivalScalingStep is not fitted.')
        X_df, _ = coerce_survival_feature_frame(X, columns=self.feature_columns_)
        Xt = self._inner.transform(X_df)
        out_df, _ = coerce_survival_feature_frame(Xt, columns=self.feature_columns_)
        return out_df


    def get_params(self, deep=True):
        return {
            'method': self.method,
            'norm': self.norm,
            'output_distribution': self.output_distribution,
            'power_method': self.power_method,
            **self.kwargs,
        }

    def set_params(self, **params):
        for key, value in params.items():
            if key in ('method', 'norm', 'output_distribution', 'power_method'):
                setattr(self, key, value)
            else:
                self.kwargs[key] = value
        return self


def survival_scaling(method='Standard Scaler', **kwargs) -> SurvivalScalingStep:
    """Factory for survival search pipelines (all GUI scaling methods supported)."""
    return SurvivalScalingStep(method=method, **kwargs)


def run_scaling(input_path, output_path=None, method='Standard Scaler', **kwargs):
    """
    Standalone helper: scale a CSV file and save the scaled data.
    input_path: path to the input CSV file
    output_path: path to save the scaled data (optional)
    method: scaling method name ('Standard Scaler', 'Min-Max Scaler', ..., 'Normalizer')
    kwargs: additional arguments for the scaler
    Returns the output path; raises ValueError for an unknown method.
    """
    df = pd.read_csv(input_path)
    scaler = Scaler(df)
    if method == 'Standard Scaler':
        scaled_data = scaler.standard_scaling(**kwargs)
        filename = 'standard_scaled_data.csv'
    elif method == 'Min-Max Scaler':
        scaled_data = scaler.minmax_scaling(**kwargs)
        filename = 'minmax_scaled_data.csv'
    elif method == 'Robust Scaler':
        scaled_data = scaler.robust_scaling(**kwargs)
        filename = 'robust_scaled_data.csv'
    elif method == 'Max Absolute Scaler':
        scaled_data = scaler.maxabs_scaling(**kwargs)
        filename = 'maxabs_scaled_data.csv'
    elif method == 'Power Transformer':
        power_method = kwargs.get('method', 'yeo-johnson')
        scaled_data = scaler.power_transformation(method=power_method, **kwargs)
        filename = f'power_{power_method}_transformed_data.csv'
    elif method == 'Quantile Transformer':
        output_dist = kwargs.get('output_distribution', 'normal')
        scaled_data = scaler.quantile_transformation(output_distribution=output_dist, **kwargs)
        filename = f'quantile_{output_dist}_transformed_data.csv'
    elif method == 'Normalizer':
        norm = kwargs.get('norm', 'l2')
        scaled_data = scaler.normalization(norm=norm, **kwargs)
        filename = f'{norm}_normalized_data.csv'
    else:
        raise ValueError(f"Unknown scaling method: {method}. Choose from: standard, minmax, robust, maxabs, power, quantile, normalize")
    if output_path is None:
        output_path = os.path.join('GUI/Results', filename)
    scaled_data.to_csv(output_path, index=False)
    return output_path

SCALING_PARAM_GRIDS = {
    'None': {},
    'Standard Scaler': {},
    'Min-Max Scaler': {},
    'Robust Scaler': {},
    'Max Absolute Scaler': {},
    'Power Transformer': {},
    'Quantile Transformer': {},
    'Normalizer': {},
}

# Hyperparameters tuned by GridSearchCV / RandomizedSearchCV (no GUI config)
SCALING_OPTIMIZATION_GRIDS = {
    # Power Transformer has nothing to tune (always Yeo-Johnson).
    'Quantile Transformer': {
        'scaling_method__output_distribution': ['normal', 'uniform'],
    },
    'Normalizer': {
        'scaling_method__norm': ['l1', 'l2', 'max'],
    },
}



# def run_scaling(input_path, output_path=None, method='standard', **kwargs):
#     """
#     For GUI: Use this function to perform scaling and save the scaled data.
#     input_path: path to the input file (csv/xlsx)
#     output_path: path to save the scaled data (optional)
#     method: scaling method ('standard', 'minmax', 'robust', 'maxabs', 'power', 'quantile', 'normalize')
#     kwargs: additional arguments for the scaler
#     Returns the output path if successful, else None.
#     """
#     df = pd.read_csv(input_path)
#     scaler = Scaler(df)
#     if method == 'standard':
#         scaled_data = scaler.standard_scaling(**kwargs)
#         filename = 'standard_scaled_data.csv'
#     elif method == 'minmax':
#         scaled_data = scaler.minmax_scaling(**kwargs)
#         filename = 'minmax_scaled_data.csv'
#     elif method == 'robust':
#         scaled_data = scaler.robust_scaling(**kwargs)
#         filename = 'robust_scaled_data.csv'
#     elif method == 'maxabs':
#         scaled_data = scaler.maxabs_scaling(**kwargs)
#         filename = 'maxabs_scaled_data.csv'
#     elif method == 'power':
#         power_method = kwargs.get('method', 'yeo-johnson')
#         scaled_data = scaler.power_transformation(method=power_method, **kwargs)
#         filename = f'power_{power_method}_transformed_data.csv'
#     elif method == 'quantile':
#         output_dist = kwargs.get('output_distribution', 'normal')
#         scaled_data = scaler.quantile_transformation(output_distribution=output_dist, **kwargs)
#         filename = f'quantile_{output_dist}_transformed_data.csv'
#     elif method == 'normalize':
#         norm = kwargs.get('norm', 'l2')
#         scaled_data = scaler.normalization(norm=norm, **kwargs)
#         filename = f'{norm}_normalized_data.csv'
#     else:
#         raise ValueError(f"Unknown scaling method: {method}. Choose from: standard, minmax, robust, maxabs, power, quantile, normalize")
#     if output_path is None:
#         output_path = os.path.join('GUI/Results', filename)
#     scaled_data.to_csv(output_path, index=False)
#     return output_path

# SCALING_PARAM_GRIDS = {
#     'StandardScaler': {},
#     'MinMaxScaler': {},
#     'RobustScaler': {},
#     'MaxAbsScaler': {},
#     'PowerTransformer': {
#         'method': {'type': 'combo', 'values': ['yeo-johnson', 'box-cox'], 'default': 'yeo-johnson'},
#     },
#     'QuantileTransformer': {
#         'output_distribution': {'type': 'combo', 'values': ['normal', 'uniform'], 'default': 'normal'},
#     },
#     'Normalizer': {
#         'norm': {'type': 'combo', 'values': ['l1', 'l2', 'max'], 'default': 'l2'},
#     },
# }
