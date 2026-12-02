# -*- coding: utf-8 -*-
"""
Survival model registry and hyperparameter spaces.

``param_grids`` are discrete GridSearchCV lists (adapted to cohort and budget by
``adaptive_survival_model_grid``). ``param_distributions`` serve
RandomizedSearchCV, with bounds matching Balanced/medium Grid endpoints; Search
Budget sets ``n_iter`` in the Tuning UI, not the distribution width.

Order follows the Master Survival Analysis Matrix. Fitting lives in
SurvivalEstimator and search_survival. On Train / Test / External, AFT models
use survival_plots diagnostics (QQ, P-P, accelerated timeline;
survival_config.AFT_DIAGNOSTIC_PLOT_TYPES) and RSF / Extra Survival Trees use
ML_EVALUATION_PLOT_TYPES (td-AUC, risk KM, calibration).
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from scipy.stats import loguniform, randint, uniform

try:
    from .survival_config import (
        AFT_DIAGNOSTIC_PLOT_TYPES,
        COX_AFT_L1_RATIO,
        COX_AFT_PENALIZER,
        DEEPSURV_BATCH_SIZES,
        DEEPSURV_EPOCHS,
        DEEPSURV_HIDDEN_DIMS,
        DEEPSURV_LEARNING_RATES,
        DEEPSURV_MODEL_NAME,
        EXTRA_SURVIVAL_TREES_MAX_DEPTH,
        EXTRA_SURVIVAL_TREES_MAX_FEATURES,
        EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF,
        EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT,
        EXTRA_SURVIVAL_TREES_N_ESTIMATORS,
        ML_EVALUATION_PLOT_TYPES,
        RSF_MAX_DEPTH,
        RSF_MAX_FEATURES,
        RSF_MIN_SAMPLES_LEAF,
        RSF_MIN_SAMPLES_SPLIT,
        RSF_N_ESTIMATORS,
        SSVM_ALPHA,
        SSVM_FIT_INTERCEPT,
        SSVM_FIT_INTERCEPT_KEY,
        SSVM_MAX_ITER,
        SSVM_MODEL_NAME,
        SSVM_RANK_RATIO,
        SSVM_RANK_RATIO_KEY,
        SGBM_LEARNING_RATES,
        SGBM_MAX_DEPTH,
        SGBM_MAX_FEATURES,
        SGBM_MIN_SAMPLES_LEAF,
        SGBM_MIN_SAMPLES_SPLIT,
        SGBM_MODEL_NAME,
        SGBM_N_ESTIMATORS,
        SGBM_SUBSAMPLE,
        SKSURV_GRADIENT_BOOSTING_MODEL_NAMES,
        SKSURV_ML_MODEL_NAMES,
        SKSURV_SVM_MODEL_NAMES,
        SKSURV_TREE_MODEL_NAMES,
        SURVIVAL_MODEL_CATALOG,
        SURVIVAL_MODEL_DISPLAY_ORDER,
        SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
        SURVIVAL_MODELS_REQUIRING_FEATURES,
        adaptive_survival_gridsearch_warn_combos,
        adaptive_survival_model_grid,
        get_model_catalog_entry,
    )
except ImportError:
    from survival_config import (
        AFT_DIAGNOSTIC_PLOT_TYPES,
        COX_AFT_L1_RATIO,
        COX_AFT_PENALIZER,
        DEEPSURV_BATCH_SIZES,
        DEEPSURV_EPOCHS,
        DEEPSURV_HIDDEN_DIMS,
        DEEPSURV_LEARNING_RATES,
        DEEPSURV_MODEL_NAME,
        EXTRA_SURVIVAL_TREES_MAX_DEPTH,
        EXTRA_SURVIVAL_TREES_MAX_FEATURES,
        EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF,
        EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT,
        EXTRA_SURVIVAL_TREES_N_ESTIMATORS,
        ML_EVALUATION_PLOT_TYPES,
        RSF_MAX_DEPTH,
        RSF_MAX_FEATURES,
        RSF_MIN_SAMPLES_LEAF,
        RSF_MIN_SAMPLES_SPLIT,
        RSF_N_ESTIMATORS,
        SSVM_ALPHA,
        SSVM_FIT_INTERCEPT,
        SSVM_FIT_INTERCEPT_KEY,
        SSVM_MAX_ITER,
        SSVM_MODEL_NAME,
        SSVM_RANK_RATIO,
        SSVM_RANK_RATIO_KEY,
        SGBM_LEARNING_RATES,
        SGBM_MAX_DEPTH,
        SGBM_MAX_FEATURES,
        SGBM_MIN_SAMPLES_LEAF,
        SGBM_MIN_SAMPLES_SPLIT,
        SGBM_MODEL_NAME,
        SGBM_N_ESTIMATORS,
        SGBM_SUBSAMPLE,
        SKSURV_GRADIENT_BOOSTING_MODEL_NAMES,
        SKSURV_ML_MODEL_NAMES,
        SKSURV_SVM_MODEL_NAMES,
        SKSURV_TREE_MODEL_NAMES,
        SURVIVAL_MODEL_CATALOG,
        SURVIVAL_MODEL_DISPLAY_ORDER,
        SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
        SURVIVAL_MODELS_REQUIRING_FEATURES,
        adaptive_survival_gridsearch_warn_combos,
        adaptive_survival_model_grid,
        get_model_catalog_entry,
    )


# Survival-only Random Search spaces for auto-optimized imputation.
# Shared IMPUTATION_OPTIMIZATION_GRIDS stay discrete for Grid Search / other tasks.
SURVIVAL_IMPUTATION_RANDOM_DISTRIBUTIONS: Dict[str, Dict[str, Any]] = {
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
    Survival: normalize a Random Search space for use in a search.

    Distributions/lists are returned unchanged at every Search Budget: Random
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


_LIFELINES_AVAILABLE = None
_SKSURV_AVAILABLE = None
_PYCOX_AVAILABLE = None


def _check_lifelines(*, force: bool = False) -> bool:
    global _LIFELINES_AVAILABLE
    if _LIFELINES_AVAILABLE is not None and not force:
        return bool(_LIFELINES_AVAILABLE)
    try:
        import lifelines  # noqa: F401
        _LIFELINES_AVAILABLE = True
    except ImportError:
        _LIFELINES_AVAILABLE = False
    return bool(_LIFELINES_AVAILABLE)


def _check_sksurv(*, force: bool = False) -> bool:
    global _SKSURV_AVAILABLE
    if _SKSURV_AVAILABLE is not None and not force:
        return bool(_SKSURV_AVAILABLE)
    try:
        import sksurv  # noqa: F401
        _SKSURV_AVAILABLE = True
    except ImportError:
        _SKSURV_AVAILABLE = False
    return bool(_SKSURV_AVAILABLE)


def count_param_grid_combinations(param_grid) -> int:
    """Product of list lengths; sums products when ``param_grid`` is a list of dicts."""
    if not param_grid:
        return 0
    if isinstance(param_grid, list):
        return int(sum(count_param_grid_combinations(g) for g in param_grid))
    n = 1
    for values in param_grid.values():
        n *= max(len(values), 1)
    return int(n)


def _check_pycox(*, force: bool = False) -> bool:
    global _PYCOX_AVAILABLE
    if _PYCOX_AVAILABLE is not None and not force:
        return bool(_PYCOX_AVAILABLE)
    try:
        # Ensure writable datasets path before import (frozen Program Files installs).
        try:
            from shared.app.app_paths import ensure_pycox_writable_data_dir
            ensure_pycox_writable_data_dir()
        except Exception:
            pass
        import pycox  # noqa: F401
        import torch  # noqa: F401
        import torchtuples  # noqa: F401
        _PYCOX_AVAILABLE = True
    except (ImportError, OSError, PermissionError):
        _PYCOX_AVAILABLE = False
    return bool(_PYCOX_AVAILABLE)


class SurvivalModels:
    """
    Catalog of survival models and search grids for the GUI and search_survival.

    Models (matrix order): Kaplan-Meier, Nelson-Aalen (non-parametric,
    descriptive); Cox PH (semi-parametric); Weibull, Log-Normal, Log-Logistic
    (parametric AFT); RSF, Extra Survival Trees, SGBM, SSVM, DeepSurv (ML).
    """

    def __init__(self):
        self.models = self.initialize_models()
        self.param_grids = self.initialize_param_grids()
        self.param_distributions = self.initialize_param_distributions()
        self._availability_ready = False
        self._refresh_availability()

    def _refresh_availability(self, *, force: bool = False) -> None:
        """Probe optional deps once per process (unless ``force=True``)."""
        if self._availability_ready and not force:
            return
        prev_sksurv = getattr(self, '_has_sksurv', False)
        prev_pycox = getattr(self, '_has_pycox', False)
        self._has_lifelines = _check_lifelines(force=force)
        self._has_sksurv = _check_sksurv(force=force)
        self._has_pycox = _check_pycox(force=force)
        if self._has_sksurv and not prev_sksurv:
            self._inject_sksurv_param_grids()
            self._inject_sksurv_param_distributions()
        if self._has_pycox and not prev_pycox:
            self._inject_deepsurv_param_grid()
            self._inject_deepsurv_param_distributions()
        self._availability_ready = True

    @staticmethod
    def _cox_aft_param_distributions() -> Dict[str, Any]:
        """Balanced Cox/AFT endpoints: penalizer 1e-4..10, l1_ratio 0..1."""
        return {
            'survival_model__penalizer': loguniform(
                float(COX_AFT_PENALIZER[0]), float(COX_AFT_PENALIZER[-1]),
            ),
            'survival_model__l1_ratio': uniform(0.0, 1.0),
        }

    @staticmethod
    def _rsf_param_grid() -> Dict[str, Any]:
        """Tuned in survival_config (RSF_*); keys match SurvivalEstimator.__init__."""
        return {
            'survival_model__n_estimators': list(RSF_N_ESTIMATORS),
            'survival_model__min_samples_split': list(RSF_MIN_SAMPLES_SPLIT),
            'survival_model__min_samples_leaf': list(RSF_MIN_SAMPLES_LEAF),
            'survival_model__max_features': list(RSF_MAX_FEATURES),
            'survival_model__max_depth': list(RSF_MAX_DEPTH),
        }

    @staticmethod
    def _rsf_param_distributions() -> Dict[str, Any]:
        """Finite max_depth only; never sample None (pickle blow-up)."""
        return {
            'survival_model__n_estimators': randint(
                int(RSF_N_ESTIMATORS[0]), int(RSF_N_ESTIMATORS[-1]) + 1,
            ),
            'survival_model__min_samples_split': randint(
                int(RSF_MIN_SAMPLES_SPLIT[0]), int(RSF_MIN_SAMPLES_SPLIT[-1]) + 1,
            ),
            'survival_model__min_samples_leaf': randint(
                int(RSF_MIN_SAMPLES_LEAF[0]), int(RSF_MIN_SAMPLES_LEAF[-1]) + 1,
            ),
            'survival_model__max_features': list(RSF_MAX_FEATURES),
            'survival_model__max_depth': randint(
                int(RSF_MAX_DEPTH[0]), int(RSF_MAX_DEPTH[-1]) + 1,
            ),
        }

    @staticmethod
    def _extra_survival_trees_param_grid() -> Dict[str, Any]:
        return {
            'survival_model__n_estimators': list(EXTRA_SURVIVAL_TREES_N_ESTIMATORS),
            'survival_model__min_samples_split': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT),
            'survival_model__min_samples_leaf': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF),
            'survival_model__max_features': list(EXTRA_SURVIVAL_TREES_MAX_FEATURES),
            'survival_model__max_depth': list(EXTRA_SURVIVAL_TREES_MAX_DEPTH),
        }

    @staticmethod
    def _extra_survival_trees_param_distributions() -> Dict[str, Any]:
        return {
            'survival_model__n_estimators': randint(
                int(EXTRA_SURVIVAL_TREES_N_ESTIMATORS[0]),
                int(EXTRA_SURVIVAL_TREES_N_ESTIMATORS[-1]) + 1,
            ),
            'survival_model__min_samples_split': randint(
                int(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT[0]),
                int(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT[-1]) + 1,
            ),
            'survival_model__min_samples_leaf': randint(
                int(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF[0]),
                int(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF[-1]) + 1,
            ),
            'survival_model__max_features': list(EXTRA_SURVIVAL_TREES_MAX_FEATURES),
            'survival_model__max_depth': randint(
                int(EXTRA_SURVIVAL_TREES_MAX_DEPTH[0]),
                int(EXTRA_SURVIVAL_TREES_MAX_DEPTH[-1]) + 1,
            ),
        }

    @staticmethod
    def _sgbm_param_grid() -> Dict[str, Any]:
        return {
            'survival_model__n_estimators': list(SGBM_N_ESTIMATORS),
            'survival_model__learning_rate': list(SGBM_LEARNING_RATES),
            'survival_model__max_depth': list(SGBM_MAX_DEPTH),
            'survival_model__min_samples_split': list(SGBM_MIN_SAMPLES_SPLIT),
            'survival_model__min_samples_leaf': list(SGBM_MIN_SAMPLES_LEAF),
            'survival_model__max_features': list(SGBM_MAX_FEATURES),
            'survival_model__subsample': list(SGBM_SUBSAMPLE),
        }

    @staticmethod
    def _sgbm_param_distributions() -> Dict[str, Any]:
        return {
            'survival_model__n_estimators': randint(
                int(SGBM_N_ESTIMATORS[0]), int(SGBM_N_ESTIMATORS[-1]) + 1,
            ),
            'survival_model__learning_rate': loguniform(
                float(SGBM_LEARNING_RATES[0]), float(SGBM_LEARNING_RATES[-1]),
            ),
            'survival_model__max_depth': randint(
                int(SGBM_MAX_DEPTH[0]), int(SGBM_MAX_DEPTH[-1]) + 1,
            ),
            'survival_model__min_samples_split': randint(
                int(SGBM_MIN_SAMPLES_SPLIT[0]), int(SGBM_MIN_SAMPLES_SPLIT[-1]) + 1,
            ),
            'survival_model__min_samples_leaf': randint(
                int(SGBM_MIN_SAMPLES_LEAF[0]), int(SGBM_MIN_SAMPLES_LEAF[-1]) + 1,
            ),
            'survival_model__max_features': list(SGBM_MAX_FEATURES),
            'survival_model__subsample': uniform(
                float(SGBM_SUBSAMPLE[0]),
                float(SGBM_SUBSAMPLE[-1]) - float(SGBM_SUBSAMPLE[0]),
            ),
        }

    @staticmethod
    def _ssvm_param_grid() -> Dict[str, Any]:
        return {
            'survival_model__alpha': list(SSVM_ALPHA),
            'survival_model__rank_ratio': list(SSVM_RANK_RATIO),
            'survival_model__max_iter': list(SSVM_MAX_ITER),
            'survival_model__fit_intercept': list(SSVM_FIT_INTERCEPT),
        }

    @staticmethod
    def _ssvm_param_distributions() -> List[Dict[str, Any]]:
        """
        List-of-dicts so fit_intercept=True never pairs with rank_ratio >= 1.

        Continuous ``alpha`` / ``max_iter``; discrete valid product branches.
        """
        alpha = loguniform(float(SSVM_ALPHA[0]), float(SSVM_ALPHA[-1]))
        max_iter = randint(int(SSVM_MAX_ITER[0]), int(SSVM_MAX_ITER[-1]) + 1)
        lt1 = [r for r in SSVM_RANK_RATIO if float(r) < 1.0]
        ge1 = [r for r in SSVM_RANK_RATIO if float(r) >= 1.0]
        branches: List[Dict[str, Any]] = []
        if lt1:
            branches.append({
                'survival_model__alpha': alpha,
                SSVM_RANK_RATIO_KEY: list(lt1),
                'survival_model__max_iter': max_iter,
                SSVM_FIT_INTERCEPT_KEY: list(SSVM_FIT_INTERCEPT),
            })
        if ge1:
            branches.append({
                'survival_model__alpha': alpha,
                SSVM_RANK_RATIO_KEY: list(ge1),
                'survival_model__max_iter': max_iter,
                SSVM_FIT_INTERCEPT_KEY: [False],
            })
        return branches

    @classmethod
    def _sksurv_tree_param_grids(cls) -> Dict[str, Dict[str, Any]]:
        return {
            'Random Survival Forest (RSF)': cls._rsf_param_grid(),
            'Extra Survival Trees': cls._extra_survival_trees_param_grid(),
        }

    @classmethod
    def _sksurv_tree_param_distributions(cls) -> Dict[str, Dict[str, Any]]:
        return {
            'Random Survival Forest (RSF)': cls._rsf_param_distributions(),
            'Extra Survival Trees': cls._extra_survival_trees_param_distributions(),
        }

    @staticmethod
    def _deepsurv_param_grid() -> Dict[str, Any]:
        """Tuned in survival_config (DEEPSURV_*); keys match SurvivalEstimator.__init__."""
        return {
            'survival_model__learning_rate': list(DEEPSURV_LEARNING_RATES),
            'survival_model__epochs': list(DEEPSURV_EPOCHS),
            'survival_model__batch_size': list(DEEPSURV_BATCH_SIZES),
            'survival_model__hidden_dim': list(DEEPSURV_HIDDEN_DIMS),
        }

    @staticmethod
    def _deepsurv_param_distributions() -> Dict[str, Any]:
        return {
            'survival_model__learning_rate': loguniform(
                float(DEEPSURV_LEARNING_RATES[0]), float(DEEPSURV_LEARNING_RATES[-1]),
            ),
            'survival_model__epochs': randint(
                int(DEEPSURV_EPOCHS[0]), int(DEEPSURV_EPOCHS[-1]) + 1,
            ),
            'survival_model__batch_size': list(DEEPSURV_BATCH_SIZES),
            'survival_model__hidden_dim': list(DEEPSURV_HIDDEN_DIMS),
        }

    @classmethod
    def _sksurv_ml_param_grids(cls) -> Dict[str, Dict[str, Any]]:
        grids = cls._sksurv_tree_param_grids()
        grids[SGBM_MODEL_NAME] = cls._sgbm_param_grid()
        grids[SSVM_MODEL_NAME] = cls._ssvm_param_grid()
        return grids

    @classmethod
    def _sksurv_ml_param_distributions(cls) -> Dict[str, Any]:
        spaces = cls._sksurv_tree_param_distributions()
        spaces[SGBM_MODEL_NAME] = cls._sgbm_param_distributions()
        spaces[SSVM_MODEL_NAME] = cls._ssvm_param_distributions()
        return spaces

    @staticmethod
    def deepsurv_model_only_grid() -> Dict[str, Any]:
        """Hyperparameters for the survival_model step only (no imputation keys)."""
        return SurvivalModels._deepsurv_param_grid()

    @staticmethod
    def sksurv_model_only_grid(model_name: str) -> Dict[str, Any]:
        """Hyperparameters for the survival_model step only (no imputation keys)."""
        grids = SurvivalModels._sksurv_ml_param_grids()
        return dict(grids.get(model_name, {}))

    @staticmethod
    def gridsearch_combo_warning(
        model_name: str,
        param_grid,
        n_subjects: Optional[int] = None,
    ) -> Optional[str]:
        """Advise Random Search when the full Grid Search space is very large."""
        if not param_grid:
            return None
        if model_name in SKSURV_TREE_MODEL_NAMES:
            model_keys = tuple(SurvivalModels._sksurv_tree_param_grids().get(model_name, {}).keys())
            warn_at = adaptive_survival_gridsearch_warn_combos(model_name, n_subjects)
            label = 'RSF/EST'
        elif model_name in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES:
            model_keys = tuple(SurvivalModels._sgbm_param_grid().keys())
            warn_at = adaptive_survival_gridsearch_warn_combos(model_name, n_subjects)
            label = 'SGBM'
        elif model_name in SKSURV_SVM_MODEL_NAMES:
            model_keys = tuple(SurvivalModels._ssvm_param_grid().keys())
            warn_at = adaptive_survival_gridsearch_warn_combos(model_name, n_subjects)
            label = 'SSVM'
        elif model_name == DEEPSURV_MODEL_NAME:
            model_keys = tuple(SurvivalModels._deepsurv_param_grid().keys())
            warn_at = adaptive_survival_gridsearch_warn_combos(model_name, n_subjects)
            label = 'DeepSurv'
        else:
            return None
        if isinstance(param_grid, list):
            sub = [
                {k: v for k, v in g.items() if k in model_keys}
                for g in param_grid
            ]
            n = count_param_grid_combinations(sub)
        else:
            sub = {k: v for k, v in param_grid.items() if k in model_keys}
            n = count_param_grid_combinations(sub) if sub else count_param_grid_combinations(param_grid)
        if n <= warn_at:
            return None
        return (
            f'{model_name}: Grid Search would try ~{n} survival-model combinations '
            f'(>{warn_at}). Prefer Random Search for {label}.'
        )

    def _inject_sksurv_param_grids(self) -> None:
        """Re-enable scikit-survival ML grids after pip install without restarting the GUI."""
        for name, grid in self._sksurv_ml_param_grids().items():
            if grid:
                self.param_grids[name] = grid

    def _inject_sksurv_param_distributions(self) -> None:
        """Re-enable scikit-survival Random Search spaces after pip install."""
        for name, space in self._sksurv_ml_param_distributions().items():
            if space:
                self.param_distributions[name] = space

    def _inject_deepsurv_param_grid(self) -> None:
        """Re-enable DeepSurv grid after pip install without restarting the GUI."""
        if _check_pycox():
            self.param_grids[DEEPSURV_MODEL_NAME] = self._deepsurv_param_grid()

    def _inject_deepsurv_param_distributions(self) -> None:
        """Re-enable DeepSurv Random Search space after pip install."""
        if _check_pycox():
            self.param_distributions[DEEPSURV_MODEL_NAME] = (
                self._deepsurv_param_distributions()
            )

    def initialize_models(self) -> Dict[str, Any]:
        """Placeholder entries; search_survival constructs fitted estimators per name."""
        names = list(self.initialize_param_grids().keys())
        return {name: None for name in names}

    def initialize_param_grids(self) -> Dict[str, Dict[str, Any]]:
        """
        Hyperparameter grids keyed by model display name.
        Prefix 'survival_model__' matches the final Pipeline step name in search_survival.

        Values are the medium-cohort baseline from survival_config; SEARCH applies
        adaptive_survival_model_grid(n_train) which may shrink/expand for small/large.
        """
        grids: Dict[str, Dict[str, Any]] = {
            'Kaplan-Meier': {},
            'Nelson-Aalen': {},
            'Cox Proportional Hazards': {
                'survival_model__penalizer': list(COX_AFT_PENALIZER),
                'survival_model__l1_ratio': list(COX_AFT_L1_RATIO),
            },
            'Weibull AFT': {
                'survival_model__penalizer': list(COX_AFT_PENALIZER),
                'survival_model__l1_ratio': list(COX_AFT_L1_RATIO),
            },
            'Log-Normal AFT': {
                'survival_model__penalizer': list(COX_AFT_PENALIZER),
                'survival_model__l1_ratio': list(COX_AFT_L1_RATIO),
            },
            'Log-Logistic AFT': {
                'survival_model__penalizer': list(COX_AFT_PENALIZER),
                'survival_model__l1_ratio': list(COX_AFT_L1_RATIO),
            },
        }

        for name, grid in self._sksurv_ml_param_grids().items():
            grids[name] = grid if _check_sksurv() else {}

        grids[DEEPSURV_MODEL_NAME] = (
            self._deepsurv_param_grid() if _check_pycox() else {}
        )

        return grids

    def initialize_param_distributions(self) -> Dict[str, Any]:
        """
        Random Search spaces: scipy distributions for continuous/integer knobs.

        Bounds match Balanced/medium Grid Search endpoints. Categoricals stay lists.
        SSVM uses list-of-dicts so invalid fit_intercept x rank_ratio products never appear.
        Tree max_depth is always finite (never None).
        """
        cox_aft = self._cox_aft_param_distributions()
        spaces: Dict[str, Any] = {
            'Kaplan-Meier': {},
            'Nelson-Aalen': {},
            'Cox Proportional Hazards': dict(cox_aft),
            'Weibull AFT': dict(cox_aft),
            'Log-Normal AFT': dict(cox_aft),
            'Log-Logistic AFT': dict(cox_aft),
        }

        for name, space in self._sksurv_ml_param_distributions().items():
            spaces[name] = space if _check_sksurv() else {}

        spaces[DEEPSURV_MODEL_NAME] = (
            self._deepsurv_param_distributions() if _check_pycox() else {}
        )
        return spaces

    def list_model_names(self) -> List[str]:
        """Models in matrix display order (only names present in param grids)."""
        known = set(self.param_grids.keys())
        return [n for n in SURVIVAL_MODEL_DISPLAY_ORDER if n in known]

    def list_searchable_models(self) -> List[str]:
        """Models in imputation x scaling x FS x model combinations."""
        return [
            n for n in self.list_model_names()
            if n not in SURVIVAL_MODELS_DESCRIPTIVE_ONLY
        ]

    def get_model_metadata(self, model_name: str) -> Dict[str, Any]:
        """Catalog entry (type, libraries, outputs, interpretability)."""
        return get_model_catalog_entry(model_name)

    def is_descriptive_only(self, model_name: str) -> bool:
        return model_name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY

    def requires_features(self, model_name: str) -> bool:
        return model_name in SURVIVAL_MODELS_REQUIRING_FEATURES

    def is_available(self, model_name: str) -> Tuple[bool, str]:
        """Whether the model can run with currently installed libraries."""
        if not getattr(self, '_availability_ready', False):
            self._refresh_availability()

        if model_name in ('Kaplan-Meier', 'Nelson-Aalen'):
            if self._has_lifelines:
                return True, ''
            return False, 'Install lifelines: pip install lifelines'

        lifelines_models = {
            'Cox Proportional Hazards',
            'Weibull AFT',
            'Log-Normal AFT',
            'Log-Logistic AFT',
        }
        if model_name in lifelines_models:
            if self._has_lifelines:
                return True, ''
            return False, 'Install lifelines: pip install lifelines'

        if model_name in SKSURV_ML_MODEL_NAMES:
            if self._has_sksurv:
                return True, ''
            return False, 'Install scikit-survival: pip install scikit-survival'

        if model_name == 'DeepSurv':
            if self._has_pycox:
                return True, ''
            return False, 'Install pycox and PyTorch: pip install pycox torch torchtuples'

        if model_name in ('RSF', 'Random Survival Forest'):
            return self.is_available('Random Survival Forest (RSF)')

        if model_name not in SURVIVAL_MODEL_CATALOG:
            return False, f'Unknown survival model: {model_name}'
        return False, f'Model "{model_name}" is not configured for this build.'

    @staticmethod
    def list_aft_diagnostic_plot_types() -> List[str]:
        """Plot labels for parametric AFT QQ / probability / accelerated-timeline."""
        return list(AFT_DIAGNOSTIC_PLOT_TYPES)

    @staticmethod
    def list_ml_evaluation_plot_types() -> List[str]:
        """Plot labels for td-AUC, risk KM, and calibration (test split; all searchable ML models)."""
        return list(ML_EVALUATION_PLOT_TYPES)

    @staticmethod
    def is_sksurv_tree_model(model_name: str) -> bool:
        return model_name in SKSURV_TREE_MODEL_NAMES

    @staticmethod
    def is_sksurv_ml_model(model_name: str) -> bool:
        return model_name in SKSURV_ML_MODEL_NAMES

    def available_models_report(self) -> Dict[str, Dict[str, Any]]:
        """Summary for GUI info dialogs / logging."""
        report = {}
        for name in self.list_model_names():
            ok, hint = self.is_available(name)
            meta = self.get_model_metadata(name)
            report[name] = {
                'available': ok,
                'hint': hint,
                'model_type': meta.get('model_type', ''),
                'descriptive_only': self.is_descriptive_only(name),
                'searchable': name in self.list_searchable_models(),
            }
        return report

    def get_param_grid(
        self,
        model_name: str,
        n_subjects: Optional[int] = None,
        search_budget_profile: Optional[str] = None,
    ):
        if model_name not in self.param_grids:
            raise KeyError(
                f'Survival model "{model_name}" not found. '
                f'Available: {self.list_model_names()}'
            )
        base = self.param_grids[model_name]
        return adaptive_survival_model_grid(
            model_name,
            base,
            n_subjects=n_subjects,
            search_budget_profile=search_budget_profile,
        )

    def get_param_distributions(
        self,
        model_name: str,
        search_budget_profile: Optional[str] = None,
    ) -> Any:
        """Deep-copied Random Search space for one model (budget ignored for width)."""
        if model_name not in self.param_distributions:
            raise KeyError(
                f'Survival model "{model_name}" not found. '
                f'Available: {self.list_model_names()}'
            )
        raw = self.param_distributions[model_name]
        return apply_search_budget_to_param_distributions(
            deepcopy(raw),
            search_budget_profile,
        )

    def describe_search_space(
        self,
        model_name: str,
        n_subjects: Optional[int] = None,
        search_budget_profile: Optional[str] = None,
    ) -> str:
        """Short summary for logs / GUI (RSF / EST / SGBM / SSVM / DeepSurv hyperparameters)."""
        if model_name in SKSURV_ML_MODEL_NAMES:
            grid = adaptive_survival_model_grid(
                model_name,
                self.sksurv_model_only_grid(model_name),
                n_subjects=n_subjects,
                search_budget_profile=search_budget_profile,
            )
            if not grid:
                return f'{model_name}: no hyperparameter grid (install scikit-survival).'
        elif model_name == DEEPSURV_MODEL_NAME:
            grid = adaptive_survival_model_grid(
                model_name,
                self.deepsurv_model_only_grid(),
                n_subjects=n_subjects,
                search_budget_profile=search_budget_profile,
            )
            if not grid:
                return f'{model_name}: no hyperparameter grid (install pycox torch torchtuples).'
        else:
            return ''
        if isinstance(grid, list):
            key_vals: Dict[str, set] = {}
            for g in grid:
                for k, v in g.items():
                    key_vals.setdefault(k, set()).update(
                        [repr(x) for x in (v if isinstance(v, (list, tuple)) else [v])],
                    )
            parts = [
                f'{k.split("__", 1)[-1]} ({len(vals)} values)'
                for k, vals in key_vals.items()
            ]
        else:
            parts = [f'{k.split("__", 1)[-1]} ({len(v)} values)' for k, v in grid.items()]
        combos = count_param_grid_combinations(grid)
        return f'{model_name}: ~{combos} model combos — {", ".join(parts)}'
        
