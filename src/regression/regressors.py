# -*- coding: utf-8 -*-
"""
Regressor catalog and hyperparameter spaces for regression ML search.

``param_grids`` are discrete lists for GridSearchCV.
``param_distributions`` are scipy distributions (and categorical lists) for
RandomizedSearchCV. Bounds are aligned with the curated Grid Search endpoints
so Random Search runtime stays comparable. Search Budget does not change
distribution width; it sets ``n_iter`` in the Hyperparameter Tuning UI.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Union

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR, LinearSVR
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    ExtraTreesRegressor,
    BaggingRegressor,
    GradientBoostingRegressor,
    StackingRegressor,
)
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
from scipy.stats import loguniform, randint, uniform

from shared.app.random_seed import SEED


# Legacy discrete-grid Random Search draw cap helper (Grid-size capping).
REGRESSION_RANDOM_SEARCH_N_ITER = 10

# Regression-only Random Search spaces for auto-optimized imputation.
# Shared IMPUTATION_OPTIMIZATION_GRIDS stay discrete for Grid Search / other tasks.
REGRESSION_IMPUTATION_RANDOM_DISTRIBUTIONS: Dict[str, Dict[str, Any]] = {
    'K-Nearest Neighbors Imputation': {
        'imputation_method__n_neighbors': randint(3, 31),
        'imputation_method__weights': ['uniform', 'distance'],
    },
    'Matrix Completion': {
        'imputation_method__method_matrix': ['softimpute'],
        'imputation_method__max_iters': randint(50, 101),
    },
    'Iterative Imputation': {
        'imputation_method__max_iter': randint(5, 11),
    },
}


SVR_MODEL_NAME = "Support Vector Regressor"
# Training rows above which SVR switches from exact RBF to Nystroem + LinearSVR.
SVR_APPROX_THRESHOLD = 20_000
SVR_NYSTROEM_COMPONENTS = 1000
SVR_CACHE_SIZE_MB = 500
SVR_VARIANT_EXACT = "Exact"
SVR_VARIANT_NYSTROEM = "Nystroem"
SVR_VARIANT_COLUMN = "SVR Variant"


def svr_variant_for_training_size(n_train: int) -> str:
    """Exact RBF SVR up to SVR_APPROX_THRESHOLD training rows, Nystroem above."""
    return SVR_VARIANT_NYSTROEM if int(n_train) > SVR_APPROX_THRESHOLD else SVR_VARIANT_EXACT


def build_svr(variant: str = SVR_VARIANT_EXACT, random_state: int = SEED):
    """SVR with the target standardized; predictions are in original units."""
    if variant == SVR_VARIANT_NYSTROEM:
        inner = Pipeline([
            ("nystroem", Nystroem(kernel="rbf", n_components=SVR_NYSTROEM_COMPONENTS,
                                  random_state=random_state)),
            ("svr", LinearSVR(dual="auto", max_iter=10000, random_state=random_state)),
        ])
    else:
        inner = SVR(max_iter=1_000_000, cache_size=SVR_CACHE_SIZE_MB)
    return TransformedTargetRegressor(regressor=inner, transformer=StandardScaler())


def svr_param_grid(variant: str = SVR_VARIANT_EXACT) -> Dict[str, Any]:
    """Grid Search space for build_svr(variant)."""
    if variant == SVR_VARIANT_NYSTROEM:
        # gamma=None is Nystroem's 1/n_features ('auto'; close to 'scale' on standardized X).
        return {
            "regressor__regressor__nystroem__gamma": [None, 0.01, 0.1],
            "regressor__regressor__svr__C": [0.1, 1.0, 10.0],
            "regressor__regressor__svr__epsilon": [0.01, 0.1],
        }
    return {
        "regressor__regressor__C": [0.1, 1.0, 10.0],
        "regressor__regressor__gamma": ['scale', 'auto', 0.01, 0.1],
        "regressor__regressor__kernel": ['rbf'],
        "regressor__regressor__epsilon": [0.01, 0.1],
    }


def svr_param_distributions(variant: str = SVR_VARIANT_EXACT) -> List[Dict[str, Any]]:
    """Random Search space for build_svr(variant); list-of-dicts keeps symbolic gamma apart."""
    if variant == SVR_VARIANT_NYSTROEM:
        common = {
            "regressor__regressor__svr__C": loguniform(0.1, 10.0),
            "regressor__regressor__svr__epsilon": loguniform(0.01, 0.1),
        }
        return [
            {"regressor__regressor__nystroem__gamma": [None], **common},
            {"regressor__regressor__nystroem__gamma": loguniform(0.01, 0.1), **common},
        ]
    common = {
        "regressor__regressor__C": loguniform(0.1, 10.0),
        "regressor__regressor__kernel": ['rbf'],
        "regressor__regressor__epsilon": loguniform(0.01, 0.1),
    }
    return [
        {"regressor__regressor__gamma": ['scale', 'auto'], **common},
        {"regressor__regressor__gamma": loguniform(0.01, 0.1), **common},
    ]


def count_param_grid_combinations(param_grid: Dict[str, Any]) -> int:
    """
    Count how many hyperparameter combinations a discrete param grid defines.

    Multiplies the length of each parameter's candidate list (Cartesian product).
    Empty grids return ``0``.
    """
    if not param_grid:
        return 0
    n = 1
    for values in param_grid.values():
        n *= max(len(list(values)), 1)
    return int(n)


def regression_random_search_n_iter(param_grid: Dict[str, Any]) -> int:
    """
    Random Search draws for a discrete regression grid: sklearn default (10),
    capped by grid size. Used for legacy discrete-only sizing / tests.
    """
    n = count_param_grid_combinations(param_grid)
    if n <= 0:
        return 1
    if n <= REGRESSION_RANDOM_SEARCH_N_ITER:
        return n
    return REGRESSION_RANDOM_SEARCH_N_ITER


def _is_scipy_distribution(value: Any) -> bool:
    """True for scipy frozen continuous/discrete distributions (have ``rvs``)."""
    return hasattr(value, 'rvs') and hasattr(value, 'dist') and hasattr(value, 'args')


def is_distributional_search_space(space: Any) -> bool:
    """
    True when ``space`` contains at least one scipy distribution.

    Supports a single dict, or a list of dicts (sklearn list-of-dicts style).
    """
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
    Regression: normalize a Random Search space for use in a search.

    Distributions/lists are returned unchanged at every Search Budget. Random
    Search runtime is set by ``n_iter``, not by how wide the sampled ranges are.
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
            return f'randint({int(args[0])}, {int(args[1]) - 1})'  # inclusive
        return f'{dist_name}{args}'
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], Mapping):
            return ' | '.join(
                '{'
                + ', '.join(f'{k}: {format_distribution_for_display(v)}' for k, v in item.items())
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


class Regressors:
    """
    Regressor instances plus Grid Search lists and Random Search distributions.
    """

    def __init__(self):
        """Initialize regressors, discrete grids, and Random Search distributions."""
        self.regressors = self.initialize_regressors()
        self.param_grids = self.initialize_param_grids()
        self.param_distributions = self.initialize_param_distributions()

    def initialize_regressors(self) -> Dict[str, Any]:
        """Return regressor instances with default configurations."""
        return {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(random_state=SEED),
            "Lasso Regression": Lasso(random_state=SEED),
            "Elastic Net": ElasticNet(random_state=SEED),
            "Decision Tree": DecisionTreeRegressor(random_state=SEED),
            "K-Nearest Neighbors": KNeighborsRegressor(),
            SVR_MODEL_NAME: build_svr(SVR_VARIANT_EXACT),
            "Random Forest": RandomForestRegressor(max_depth=4, random_state=SEED),
            "AdaBoost": AdaBoostRegressor(random_state=SEED),
            "Extra Trees": ExtraTreesRegressor(random_state=SEED),
            'Bagging': BaggingRegressor(random_state=SEED),
            'Gradient Boosting': GradientBoostingRegressor(random_state=SEED),
            'XGBoost': xgb.XGBRegressor(random_state=SEED),
            'Multi-Layer Perceptron': MLPRegressor(max_iter=500, random_state=SEED),
            'Stacking': StackingRegressor(
                estimators=[
                    ('rf', RandomForestRegressor(n_estimators=100, random_state=SEED)),
                    ('gb', GradientBoostingRegressor(random_state=SEED)),
                    ('svr', SVR(max_iter=1_000_000))
                ],
                final_estimator=LinearRegression()
            )
        }

    def initialize_param_grids(self) -> Dict[str, Dict[str, Any]]:
        """
        Curated large-but-safe Grid Search spaces centered on library defaults.

        Each list includes the typical sklearn / XGBoost default where applicable so
        exhaustive search stays practical (tens to low hundreds of combos, not thousands).
        """
        n_estimators_ensemble = [50, 100, 200]
        n_estimators_bagging = [10, 50, 100]  # BaggingRegressor default = 10
        n_estimators_adaboost = [50, 100, 200]  # AdaBoostRegressor default = 50

        return {
            "Linear Regression": {
                "regressor__fit_intercept": [True, False],
            },
            "Ridge Regression": {
                "regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
                "regressor__fit_intercept": [True, False],
                "regressor__solver": ['auto'],
            },
            "Lasso Regression": {
                "regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
                "regressor__fit_intercept": [True, False],
                "regressor__selection": ['cyclic'],
            },
            "Elastic Net": {
                "regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
                "regressor__l1_ratio": [0.15, 0.5, 0.85],
                "regressor__fit_intercept": [True],
            },
            "Decision Tree": {
                "regressor__max_depth": [None, 5, 10, 20],
                "regressor__criterion": ['squared_error', 'friedman_mse'],
                "regressor__min_samples_split": [2, 10],
                "regressor__min_samples_leaf": [1, 4],
            },
            "K-Nearest Neighbors": {
                "regressor__n_neighbors": [3, 5, 7, 11, 15, 20, 25, 30, 35, 40],
                "regressor__weights": ['uniform', 'distance'],
                "regressor__metric": ['minkowski', 'euclidean', 'manhattan'],
            },
            SVR_MODEL_NAME: svr_param_grid(SVR_VARIANT_EXACT),
            "Random Forest": {
                "regressor__n_estimators": n_estimators_ensemble,
                "regressor__max_features": [1.0, 'sqrt', 'log2'],
                "regressor__min_samples_split": [2, 10],
                "regressor__min_samples_leaf": [1, 4],
                "regressor__max_depth": [None, 10, 20],
                "regressor__criterion": ['squared_error'],
            },
            "AdaBoost": {
                "regressor__n_estimators": n_estimators_adaboost,
                "regressor__learning_rate": [0.1, 0.5, 1.0],
                "regressor__loss": ['linear', 'square'],
                "regressor__estimator": [
                    DecisionTreeRegressor(max_depth=1, random_state=SEED),
                    DecisionTreeRegressor(max_depth=3, random_state=SEED),
                ],
            },
            "Extra Trees": {
                "regressor__n_estimators": n_estimators_ensemble,
                "regressor__max_features": [1.0, 'sqrt', 'log2'],
                "regressor__max_depth": [None, 10, 20],
                "regressor__min_samples_split": [2, 10],
                "regressor__criterion": ['squared_error'],
            },
            "Bagging": {
                "regressor__n_estimators": n_estimators_bagging,
                "regressor__max_samples": [0.5, 0.8, 1.0],
                "regressor__max_features": [0.5, 0.8, 1.0],
            },
            "Gradient Boosting": {
                "regressor__n_estimators": [100, 200],
                "regressor__learning_rate": [0.05, 0.1, 0.2],
                "regressor__max_depth": [2, 3, 5],
                "regressor__subsample": [0.8, 1.0],
            },
            "XGBoost": {
                "regressor__n_estimators": [100, 200],
                "regressor__learning_rate": [0.1, 0.3],
                "regressor__max_depth": [3, 6],
                "regressor__subsample": [0.8, 1.0],
                "regressor__colsample_bytree": [0.8, 1.0],
            },
            "Multi-Layer Perceptron": {
                "regressor__hidden_layer_sizes": [(100,), (50, 50), (100, 50)],
                "regressor__activation": ['relu', 'tanh'],
                "regressor__alpha": [0.0001, 0.001],
                "regressor__learning_rate": ['constant', 'adaptive'],
                "regressor__solver": ['adam'],
            },
            "Stacking": {
                "regressor__final_estimator__fit_intercept": [True, False],
            },
        }

    def initialize_param_distributions(self) -> Dict[str, Any]:
        """
        Random Search spaces: scipy distributions for continuous/integer knobs.

        Bounds match Grid Search endpoints. Categoricals stay lists.
        SVR uses a list-of-dicts so symbolic and numeric ``gamma`` are not mixed.
        Depths that include ``None`` use ``[None] + range(5, 21)``.
        """
        return {
            "Linear Regression": {
                "regressor__fit_intercept": [True, False],
            },
            "Ridge Regression": {
                "regressor__alpha": loguniform(0.01, 100.0),
                "regressor__fit_intercept": [True, False],
                "regressor__solver": ['auto'],
            },
            "Lasso Regression": {
                "regressor__alpha": loguniform(0.01, 100.0),
                "regressor__fit_intercept": [True, False],
                "regressor__selection": ['cyclic'],
            },
            "Elastic Net": {
                "regressor__alpha": loguniform(0.01, 100.0),
                "regressor__l1_ratio": uniform(0.05, 0.90),  # [0.05, 0.95]
                "regressor__fit_intercept": [True],
            },
            "Decision Tree": {
                "regressor__max_depth": [None] + list(range(5, 21)),
                "regressor__criterion": ['squared_error', 'friedman_mse'],
                "regressor__min_samples_split": randint(2, 21),
                "regressor__min_samples_leaf": randint(1, 11),
            },
            "K-Nearest Neighbors": {
                "regressor__n_neighbors": randint(3, 41),
                "regressor__weights": ['uniform', 'distance'],
                "regressor__metric": ['minkowski', 'euclidean', 'manhattan'],
            },
            SVR_MODEL_NAME: svr_param_distributions(SVR_VARIANT_EXACT),
            "Random Forest": {
                "regressor__n_estimators": randint(50, 201),
                "regressor__max_features": [1.0, 'sqrt', 'log2'],
                "regressor__min_samples_split": randint(2, 11),
                "regressor__min_samples_leaf": randint(1, 5),
                "regressor__max_depth": [None] + list(range(5, 21)),
                "regressor__criterion": ['squared_error'],
            },
            "AdaBoost": {
                "regressor__n_estimators": randint(50, 201),
                "regressor__learning_rate": loguniform(0.1, 1.0),
                "regressor__loss": ['linear', 'square'],
                "regressor__estimator": [
                    DecisionTreeRegressor(max_depth=1, random_state=SEED),
                    DecisionTreeRegressor(max_depth=3, random_state=SEED),
                ],
            },
            "Extra Trees": {
                "regressor__n_estimators": randint(50, 201),
                "regressor__max_features": [1.0, 'sqrt', 'log2'],
                "regressor__max_depth": [None] + list(range(5, 21)),
                "regressor__min_samples_split": randint(2, 11),
                "regressor__criterion": ['squared_error'],
            },
            "Bagging": {
                "regressor__n_estimators": randint(10, 101),
                "regressor__max_samples": uniform(0.5, 0.5),  # [0.5, 1.0]
                "regressor__max_features": uniform(0.5, 0.5),
            },
            "Gradient Boosting": {
                "regressor__n_estimators": randint(100, 201),
                "regressor__learning_rate": loguniform(0.05, 0.2),
                "regressor__max_depth": randint(2, 6),
                "regressor__subsample": uniform(0.8, 0.2),  # [0.8, 1.0]
            },
            "XGBoost": {
                "regressor__n_estimators": randint(100, 201),
                "regressor__learning_rate": loguniform(0.1, 0.3),
                "regressor__max_depth": randint(3, 7),
                "regressor__subsample": uniform(0.8, 0.2),
                "regressor__colsample_bytree": uniform(0.8, 0.2),
            },
            "Multi-Layer Perceptron": {
                "regressor__hidden_layer_sizes": [(100,), (50, 50), (100, 50)],
                "regressor__activation": ['relu', 'tanh'],
                "regressor__alpha": loguniform(0.0001, 0.001),
                "regressor__learning_rate": ['constant', 'adaptive'],
                "regressor__solver": ['adam'],
            },
            "Stacking": {
                "regressor__final_estimator__fit_intercept": [True, False],
            },
        }

    def get_param_distributions(
        self,
        reg_name: str,
        search_budget_profile: Optional[str] = None,
    ) -> Any:
        """Deep-copied Random Search space for one regressor (budget ignored)."""
        raw = self.param_distributions.get(reg_name)
        if raw is None:
            return {}
        return apply_search_budget_to_param_distributions(
            deepcopy(raw),
            search_budget_profile,
        )
