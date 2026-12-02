"""Survival Analysis interpretability helpers.

Centralizes survival-specific data loading, model wrapping, plot configs, and
risk-based explanation logic. Called from ``InterpretabilityGUI``.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared.interpretability.interpretability_pipeline import is_survival_pipeline
from shared.data.sample_id import feature_columns_excluding_metadata

try:
    from survival_interpretability_pipeline import (
        prepare_survival_interpretability_data,
        run_survival_pipeline_predict,
        transform_survival_to_model_input,
    )
except ImportError:
    from .survival_interpretability_pipeline import (
        prepare_survival_interpretability_data,
        run_survival_pipeline_predict,
        transform_survival_to_model_input,
    )

try:
    from survival_config import (
        SURVIVAL_DURATION_XLABEL,
        SURVIVAL_EVAL_HORIZON_XLABEL,
        SURVIVAL_FOLLOWUP_TIME_XLABEL,
        SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
    )
except ImportError:
    from .survival_config import (
        SURVIVAL_DURATION_XLABEL,
        SURVIVAL_EVAL_HORIZON_XLABEL,
        SURVIVAL_FOLLOWUP_TIME_XLABEL,
        SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
    )

# Classification interpretability methods removed from DEFAULT list (use Visualization for ROC/CM)
CLASSIFICATION_ONLY_METHODS = frozenset()

# Classification interpretability methods not supported for multi-class tasks
MULTICLASS_EXCLUDED_INTERPRETABILITY_METHODS = frozenset({
    'Partial Dependence Plot',
    'ICE',
})

# Survival XAI explains predicted risk and/or horizon event probability 1−S(t|x).
SURVIVAL_XAI_EXPLANATION_TARGET = 'predicted_risk_score_and_horizon_event_probability'
# Display label for horizon event probability (aligned across SurvSHAP / SurvivalLIME / PDP / ICE).
_SURVSHAP_DEPENDENCE_HIST_Y_FRAC = 0.04
_SURVSHAP_DEPENDENCE_HIST_FACE = '#000000'
_SURVSHAP_DEPENDENCE_HIST_ALPHA = 0.10
HORIZON_EVENT_PROB_LABEL = '1−S(t)'
HORIZON_EVENT_PROB_SECTION = f'Event probability {HORIZON_EVENT_PROB_LABEL}'

# Methods shown when the GUI is in survival mode (legacy full list; per-model list is narrower).
# Risk-score SHAP / Kernel SHAP / LIME are intentionally omitted; use SurvSHAP / SurvivalLIME.
SURVIVAL_INTERPRETABILITY_METHODS = [
    'SurvSHAP',
    'SurvivalLIME',
    'Permutation Importance',
    'Partial Dependence Plot',
    'ICE',
]

DEFAULT_INTERPRETABILITY_METHODS = [
    'SHAP',
    'Kernel SHAP',
    'LIME',
    'Permutation Importance',
    'Partial Dependence Plot',
    'ICE',
]


DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE = (
    'Interpretability methods are not available for descriptive survival models '
    '(Kaplan–Meier, Nelson–Aalen).\n\n'
    'These estimators do not use covariates or features — there is nothing to '
    'perturb or explain with SurvSHAP, SurvivalLIME, or PDP.\n\n'
    'Use the Visualization step for KM / cumulative hazard curves from search results.'
)

# Backward-compatible alias
KAPLAN_MEIER_INTERPRETABILITY_MESSAGE = DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE

# Kernel SHAP coalition budget (R survex-style). SHAP default is 2*p+2048.
KERNEL_SHAP_NSAMPLES = 60

# Fast defaults for RSF / Extra Survival Trees (Kernel SHAP on S(t) / risk).
HEAVY_SURVSHAP_MAX_BACKGROUND = 25
HEAVY_SURVSHAP_MAX_EVAL = 20
HEAVY_SURVSHAP_NSAMPLES = 40
HEAVY_SURVSHAP_MAX_HORIZONS = 1

# Survival Kernel SHAP (risk-score) caps applied in Interpret._run_shap_kernel.
SURVIVAL_KERNEL_SHAP_MAX_BACKGROUND = 20
SURVIVAL_KERNEL_SHAP_MAX_EVAL = 30

# Native SurvSHAP(t) engine (Survival only).
try:
    from survshap_explainer import (  # noqa: F401
        SURVSHAP_DEFAULT_N_JOBS,
        SURVSHAP_DEFAULT_N_PATIENTS,
        SURVSHAP_DEFAULT_N_TRAIN_SAMPLES,
        survshap_coalition_budget,
        survshap_method_description,
        SurvivalSHAPExplainer,
        SurvSHAPCancelled,
        apply_survshap_cache_to_interpret,
        build_survival_shap_explainer,
        format_survshap_duration,
        load_survshap_cache,
        persist_survshap_session_cache,
        resolve_survshap_cache_paths,
        resolve_survshap_n_jobs,
        resolve_survshap_n_train_samples,
        resolve_survshap_results_root,
        save_survshap_cache,
        save_survshap_npz,
        load_survshap_npz,
        survshap_user_archive_filename,
        survshap_archive_name_matches,
        survshap_archive_identity,
        survshap_archive_rows_match,
        combo_stem_from_pkl_path,
        ensure_survshap_npz_path,
        select_survshap_explain_rows,
        select_survshap_time_keys,
        shutdown_survshap_loky_workers,
        survshap_cache_directory,
        survshap_cache_fingerprint,
        survshap_matrices_to_by_horizon,
        survshap_matrices_to_risk_arrays,
        try_load_survshap_session_cache,
    )
except ImportError:
    from .survshap_explainer import (  # noqa: F401
        SURVSHAP_DEFAULT_N_JOBS,
        SURVSHAP_DEFAULT_N_PATIENTS,
        SURVSHAP_DEFAULT_N_TRAIN_SAMPLES,
        survshap_coalition_budget,
        survshap_method_description,
        SurvivalSHAPExplainer,
        SurvSHAPCancelled,
        apply_survshap_cache_to_interpret,
        build_survival_shap_explainer,
        format_survshap_duration,
        load_survshap_cache,
        persist_survshap_session_cache,
        resolve_survshap_cache_paths,
        resolve_survshap_n_jobs,
        resolve_survshap_n_train_samples,
        resolve_survshap_results_root,
        save_survshap_cache,
        save_survshap_npz,
        load_survshap_npz,
        survshap_user_archive_filename,
        survshap_archive_name_matches,
        survshap_archive_identity,
        survshap_archive_rows_match,
        combo_stem_from_pkl_path,
        ensure_survshap_npz_path,
        select_survshap_explain_rows,
        select_survshap_time_keys,
        shutdown_survshap_loky_workers,
        survshap_cache_directory,
        survshap_cache_fingerprint,
        survshap_matrices_to_by_horizon,
        survshap_matrices_to_risk_arrays,
        try_load_survshap_session_cache,
    )


class KaplanMeierInterpretabilityError(Exception):
    """Interpretability cannot run on descriptive (non-covariate) survival models."""


def _normalize_model_label(name: str) -> str:
    return re.sub(r'\s+', ' ', str(name).replace('–', '-').replace('_', ' ').strip().lower())


def is_heavy_survshap_kernel_model(model_name: Optional[str]) -> bool:
    """True for RSF / Extra Survival Trees where Kernel SHAP is especially expensive."""
    if not model_name:
        return False
    try:
        from survival_config import SKSURV_TREE_MODEL_NAMES
    except ImportError:
        try:
            from .survival_config import SKSURV_TREE_MODEL_NAMES
        except ImportError:
            SKSURV_TREE_MODEL_NAMES = frozenset({
                'Random Survival Forest (RSF)',
                'Extra Survival Trees',
            })
    if model_name in SKSURV_TREE_MODEL_NAMES:
        return True
    label = _normalize_model_label(model_name)
    return label in (
        'random survival forest (rsf)',
        'random survival forest',
        'rsf',
        'extra survival trees',
        'extra survival tree',
    )


def resolve_survshap_kernel_budgets(
    model_name: Optional[str] = None,
    *,
    max_background: int = 40,
    max_eval: int = 60,
    nsamples: int = KERNEL_SHAP_NSAMPLES,
) -> Tuple[int, int, int, Optional[int]]:
    """Return ``(max_background, max_eval, nsamples, max_horizons)``.

    For RSF/EST, budgets are clamped and ``max_horizons`` is 1 (middle eval time).
    ``max_horizons is None`` means use every evaluation time.
    """
    bg = int(max_background)
    n_eval = int(max_eval)
    n_samp = int(nsamples)
    if not is_heavy_survshap_kernel_model(model_name):
        return bg, n_eval, n_samp, None
    return (
        min(bg, HEAVY_SURVSHAP_MAX_BACKGROUND),
        min(n_eval, HEAVY_SURVSHAP_MAX_EVAL),
        min(n_samp, HEAVY_SURVSHAP_NSAMPLES),
        HEAVY_SURVSHAP_MAX_HORIZONS,
    )


def select_survshap_eval_times(
    eval_times: Optional[Sequence[float]],
    max_horizons: Optional[int],
) -> np.ndarray:
    """Optionally keep only the middle horizon(s) for heavy-model Prepare."""
    times = np.asarray(
        eval_times if eval_times is not None else default_survival_eval_times(),
        dtype=float,
    ).ravel()
    if max_horizons is None or int(max_horizons) <= 0 or len(times) <= int(max_horizons):
        return times
    n = int(max_horizons)
    mid = max(0, (len(times) - n) // 2)
    return times[mid:mid + n]


def is_descriptive_survival_model_name(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    label = _normalize_model_label(model_name)
    return label in (
        'kaplan-meier', 'kaplan meier',
        'nelson-aalen', 'nelson aalen',
    )


def is_kaplan_meier_model_name(model_name: Optional[str]) -> bool:
    """Backward-compatible alias."""
    if not model_name:
        return False
    return _normalize_model_label(model_name) in ('kaplan-meier', 'kaplan meier')


def get_survival_model_name(model) -> Optional[str]:
    """Return the display name of the fitted survival model step, if present."""
    if not is_survival_pipeline(model):
        return None
    surv_step = model.named_steps.get('survival_model')
    if surv_step is None:
        return None
    return getattr(surv_step, 'model_name', None) or getattr(surv_step, 'model_name_', None)


def _model_name_from_pkl_stem(pkl_path: str) -> Optional[str]:
    try:
        from survival_config import SURVIVAL_MODEL_DISPLAY_ORDER
    except ImportError:
        from .survival_config import SURVIVAL_MODEL_DISPLAY_ORDER

    stem_lower = os.path.splitext(os.path.basename(pkl_path))[0].lower()
    for name in SURVIVAL_MODEL_DISPLAY_ORDER:
        token = name.lower().replace('(', '').replace(')', '')
        if token in stem_lower or token.replace(' ', '_') in stem_lower:
            return name
    if 'cox' in stem_lower:
        return 'Cox Proportional Hazards'
    if 'weibull' in stem_lower and 'aft' in stem_lower:
        return 'Weibull AFT'
    if 'log_normal' in stem_lower or 'lognormal' in stem_lower:
        return 'Log-Normal AFT'
    if 'log_logistic' in stem_lower or 'loglogistic' in stem_lower:
        return 'Log-Logistic AFT'
    if 'rsf' in stem_lower or 'random_survival' in stem_lower:
        return 'Random Survival Forest (RSF)'
    if 'extra_survival' in stem_lower:
        return 'Extra Survival Trees'
    if 'sgbm' in stem_lower or 'gradient_boosting' in stem_lower or 'gradient boosting' in stem_lower:
        return 'Survival Gradient Boosting Machine (SGBM)'
    if 'ssvm' in stem_lower or 'fast_survival_svm' in stem_lower or 'survival_svm' in stem_lower:
        return 'Survival Support Vector Machine (SSVM)'
    if 'deepsurv' in stem_lower:
        return 'DeepSurv'
    if 'kaplan' in stem_lower and 'meier' in stem_lower:
        return 'Kaplan-Meier'
    if 'nelson' in stem_lower and 'aalen' in stem_lower:
        return 'Nelson-Aalen'
    return None


def detect_survival_model_name_from_pkl(pkl_path: str) -> Optional[str]:
    """Infer survival model display name from a fitted pipeline ``.pkl``."""
    if not pkl_path or not os.path.isfile(pkl_path):
        return None
    try:
        from shared.interpretability.interpretability_session import ModelHandler

        model = ModelHandler(pkl_path).load()
        name = get_survival_model_name(model)
        if name:
            return name
    except Exception:
        pass
    return _model_name_from_pkl_stem(pkl_path)


def _risk_and_survival_global_methods() -> List[str]:
    return [
        'SurvSHAP',
        'SurvivalLIME',
        'Permutation Importance',
        'Partial Dependence Plot',
        'ICE',
    ]


def survshap_missing_survival_function_message(model_name: Optional[str] = None) -> str:
    """User-facing error when native SurvSHAP(t) is requested without S(t)."""
    label = (model_name or '').strip() or 'This model'
    return (
        f'SurvSHAP(t) requires predicted survival curves S(t). '
        f'{label} outputs risk rankings only and does not provide S(t) '
        f'(FastSurvivalSVM / SSVM has no predict_survival_function). '
        'Use SurvivalLIME, Permutation Importance, PDP, or ICE instead.'
    )


def survival_model_supports_survshap(
    model_name: Optional[str] = None,
    estimator: Any = None,
) -> bool:
    """
    True when native SurvSHAP(t) can run (model must expose S(t) curves).

    SSVM / FastSurvivalSVM is risk-ranking only and cannot be explained with
    SurvSHAP(t). SGBM / RSF / Cox / AFT / DeepSurv provide S(t) and are supported.
    """
    name = (model_name or '').strip()
    inner = estimator
    if inner is not None and hasattr(inner, 'estimator') and not hasattr(inner, 'get_fitted_estimator'):
        inner = getattr(inner, 'estimator', inner)
    if not name and inner is not None:
        name = getattr(inner, 'model_name', '') or ''
    try:
        from survival_config import SKSURV_SVM_MODEL_NAMES
    except ImportError:
        from .survival_config import SKSURV_SVM_MODEL_NAMES
    if name in SKSURV_SVM_MODEL_NAMES:
        return False
    label = _normalize_model_label(name)
    if label in (
        'survival support vector machine (ssvm)',
        'survival support vector machine',
        'ssvm',
        'fast survival svm',
        'fastsurvivalsvm',
    ):
        return False
    if inner is not None and hasattr(inner, 'get_fitted_estimator'):
        fitted = inner.get_fitted_estimator()
        if getattr(inner, '_sksurv_mode', False) and fitted is not None:
            return hasattr(fitted, 'predict_survival_function')
    return True


def interpretability_methods_for_survival_model(model_name: Optional[str]) -> List[str]:
    """
    Interpretability methods for the GUI combo for one survival model.

    Explanations target **predicted risk** and/or **horizon event probability 1−S(t|x)**,
    not classification labels or continuous regression targets.
    Risk-score SHAP / Kernel SHAP / LIME are not offered; use SurvSHAP / SurvivalLIME.
    """
    if not model_name or is_descriptive_survival_model_name(model_name):
        return []

    try:
        from survival_config import LIFELINES_AFT_MODEL_NAMES
    except ImportError:
        from .survival_config import LIFELINES_AFT_MODEL_NAMES

    base = _risk_and_survival_global_methods()
    if not survival_model_supports_survshap(model_name):
        # SurvivalLIME (native Cox-surrogate fit and its S(t) horizon views
        # alike) also needs predict_survival_function/CHF, same as SurvSHAP(t)
        # (see run_survival_lime_explainer's predict_cumulative_hazard_matrix
        # call). PDP/ICE/Permutation Importance stay available (risk-score only).
        base = [m for m in base if m not in ('SurvSHAP', 'SurvivalLIME')]

    if model_name == 'Cox Proportional Hazards':
        return base + ['Cox Coefficients']
    if model_name in LIFELINES_AFT_MODEL_NAMES:
        return base + ['AFT Acceleration Factors']
    if model_name == 'DeepSurv':
        return list(base)
    return base


class SurvivalExplainableModel:
    """
    Wrapper for survival estimators used by SHAP / LIME / PDP / SurvSHAP.

    ``predict`` returns the same risk score as the fitted ``SurvivalEstimator``.
    ``predict_survival_at`` returns S(t|x); ``predict_event_at`` returns 1−S(t|x)
    (horizon event probability; preferred XAI target for signed attributions).
    """

    def __init__(self, survival_estimator, reference_columns: Optional[Sequence[str]] = None):
        self.estimator = survival_estimator
        self.model_name = getattr(survival_estimator, 'model_name', '') or ''
        self.reference_columns = list(reference_columns or [])

    def _as_dataframe(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        cols = None
        if self.reference_columns and arr.shape[1] == len(self.reference_columns):
            cols = self.reference_columns
        return pd.DataFrame(arr, columns=cols)

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.estimator.predict(self._as_dataframe(X)), dtype=float).ravel()

    def predict_survival_at(self, X, time: float) -> np.ndarray:
        return predict_survival_probability_at_time(self.estimator, self._as_dataframe(X), time)

    def predict_event_at(self, X, time: float) -> np.ndarray:
        return predict_event_probability_at_time(self.estimator, self._as_dataframe(X), time)

    def __getattr__(self, name):
        return getattr(self.estimator, name)


def predict_survival_probability_at_time(survival_estimator, X: pd.DataFrame, time: float) -> np.ndarray:
    """Return S(t|x) for each row when the fitted estimator supports survival curves."""
    from survival_metrics import align_lifelines_predictors

    try:
        from survival_config import LIFELINES_AFT_MODEL_NAMES
    except ImportError:
        from .survival_config import LIFELINES_AFT_MODEL_NAMES

    model_name = getattr(survival_estimator, 'model_name', '') or ''
    fitted = survival_estimator.get_fitted_estimator()
    if fitted is None:
        raise RuntimeError('Survival model is not fitted.')

    t = float(time)
    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=float))

    if model_name == 'Cox Proportional Hazards':
        X_aligned = align_lifelines_predictors(X_df, fitted, model_name)
        sf = fitted.predict_survival_function(X_aligned)
        return np.array([float(np.interp(t, sf.index.values.astype(float), sf[col].values)) for col in sf.columns])

    if model_name in LIFELINES_AFT_MODEL_NAMES:
        X_aligned = align_lifelines_predictors(X_df, fitted, model_name)
        sf = fitted.predict_survival_function(X_aligned)
        return np.array([float(np.interp(t, sf.index.values.astype(float), sf.iloc[:, i].values)) for i in range(sf.shape[1])])

    if getattr(survival_estimator, '_sksurv_mode', False):
        if not hasattr(fitted, 'predict_survival_function'):
            raise ValueError(survshap_missing_survival_function_message(model_name))
        sf_list = fitted.predict_survival_function(np.asarray(X_df, dtype=float))
        out = []
        for sf in sf_list:
            try:
                out.append(float(sf(t)))
            except Exception:
                out.append(float(sf.y[np.searchsorted(sf.x, t, side='right') - 1]) if len(sf.x) else 1.0)
        return np.asarray(out, dtype=float)

    if getattr(survival_estimator, '_deepsurv_mode', False):
        import torch
        X_arr = np.asarray(X_df, dtype=np.float32)
        surv = fitted.predict_surv_df(X_arr)
        times = surv.index.values.astype(float)
        cols = surv.columns
        return np.array([float(np.interp(t, times, surv[c].values)) for c in cols], dtype=float)

    raise ValueError(
        f'Survival probability S(t) is not available for model "{model_name}". '
        'Use risk-score methods (SHAP, LIME, PFI) instead.',
    )


def predict_event_probability_at_time(survival_estimator, X: pd.DataFrame, time: float) -> np.ndarray:
    """Return horizon event probability 1−S(t|x) for each row."""
    survival = predict_survival_probability_at_time(survival_estimator, X, time)
    return np.clip(1.0 - np.asarray(survival, dtype=float), 0.0, 1.0)


def interpolate_survival_grid(
    grid_t: Sequence[float],
    values: Any,
    times: Sequence[float],
) -> np.ndarray:
    """
    Interpolate a time-by-row survival grid onto ``times``.

    ``values`` is ``(n_grid, n_rows)`` (lifelines / pycox layout).
    Returns ``(n_rows, len(times))``. Uses ``np.interp`` on a NumPy view
    instead of per-column pandas ``iloc`` (SurvSHAP KernelExplainer batches
    are thousands of rows).
    """
    t_arr = np.asarray(times, dtype=float).ravel()
    g = np.asarray(grid_t, dtype=float).ravel()
    vals = np.asarray(values, dtype=float)
    if vals.ndim == 1:
        vals = vals.reshape(-1, 1)
    n_rows = int(vals.shape[1])
    out = np.empty((n_rows, len(t_arr)), dtype=float)
    if g.size == 0:
        out.fill(1.0)
        return out
    for i in range(n_rows):
        out[i] = np.interp(t_arr, g, vals[:, i])
    return out


def predict_survival_curve_matrix(survival_estimator, X: pd.DataFrame, times: Sequence[float]) -> np.ndarray:
    """
    Return S(t|x) for every row in ``X`` at every time in ``times``.

    Vectorized generalization of :func:`predict_survival_probability_at_time` that
    computes the model's full survival curve once per row instead of re-querying
    the fitted model for each requested horizon. Shape: ``(n_rows, len(times))``.
    """
    from survival_metrics import align_lifelines_predictors

    try:
        from survival_config import LIFELINES_AFT_MODEL_NAMES
    except ImportError:
        from .survival_config import LIFELINES_AFT_MODEL_NAMES

    model_name = getattr(survival_estimator, 'model_name', '') or ''
    fitted = survival_estimator.get_fitted_estimator()
    if fitted is None:
        raise RuntimeError('Survival model is not fitted.')

    t_arr = np.asarray(times, dtype=float).ravel()

    if model_name == 'Cox Proportional Hazards' or model_name in LIFELINES_AFT_MODEL_NAMES:
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=float))
        X_aligned = align_lifelines_predictors(X_df, fitted, model_name)
        sf = fitted.predict_survival_function(X_aligned)
        grid_t = np.asarray(sf.index.values, dtype=float)
        vals = sf.to_numpy(dtype=float, copy=False) if hasattr(sf, 'to_numpy') else np.asarray(sf, dtype=float)
        return interpolate_survival_grid(grid_t, vals, t_arr)

    if getattr(survival_estimator, '_sksurv_mode', False):
        if not hasattr(fitted, 'predict_survival_function'):
            raise ValueError(survshap_missing_survival_function_message(model_name))
        # KernelExplainer passes ndarray batches; skip a throwaway DataFrame wrap.
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        sf_list = fitted.predict_survival_function(X_arr)
        out = np.empty((len(sf_list), len(t_arr)), dtype=float)
        # Vectorized StepFunction evaluation (one call per row). Nested sf(t)
        # per timestamp is much slower on RSF/EST SurvSHAP hot paths.
        for i, sf in enumerate(sf_list):
            try:
                out[i] = np.asarray(sf(t_arr), dtype=float).ravel()
            except Exception:
                # Fallback for edge times outside the step-function domain.
                row = np.empty(len(t_arr), dtype=float)
                for j, t in enumerate(t_arr):
                    try:
                        row[j] = float(sf(t))
                    except Exception:
                        row[j] = (
                            float(sf.y[np.searchsorted(sf.x, t, side='right') - 1])
                            if len(getattr(sf, 'x', ()))
                            else 1.0
                        )
                out[i] = row
        return out

    if getattr(survival_estimator, '_deepsurv_mode', False):
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        surv = fitted.predict_surv_df(X_arr)
        grid_t = np.asarray(surv.index.values, dtype=float)
        vals = surv.to_numpy(dtype=float, copy=False) if hasattr(surv, 'to_numpy') else np.asarray(surv, dtype=float)
        return interpolate_survival_grid(grid_t, vals, t_arr)

    raise ValueError(
        f'Survival probability S(t) is not available for model "{model_name}". '
        'Use risk-score methods (SHAP, LIME, PFI) instead.',
    )


def predict_cumulative_hazard_matrix(
    survival_estimator,
    X: pd.DataFrame,
    times: Sequence[float],
    eps: float = 1e-6,
) -> np.ndarray:
    """Return H(t|x) = -ln S(t|x) for every row in ``X`` at every time in ``times``."""
    s = predict_survival_curve_matrix(survival_estimator, X, times)
    return -np.log(np.clip(s, eps, 1.0))


class SurvivalHorizonEstimator:
    """
    Sklearn-compatible adapter exposing 1−S(t|x) at one fixed horizon as ``predict``.

    ``sklearn.inspection.PartialDependenceDisplay`` only knows how to call
    ``estimator.predict(X)``; this wrapper lets PDP/ICE target horizon event
    probability (risk-aligned with SurvSHAP / SurvivalLIME attributions) instead
    of the raw model risk score or S(t).
    """

    _estimator_type = 'regressor'

    def __init__(self, survival_estimator, horizon_time: float, X_reference: Optional[pd.DataFrame] = None):
        self.survival_estimator = survival_estimator
        self.horizon_time = float(horizon_time)
        self.reference_columns: List[str] = []
        if X_reference is not None:
            self.n_features_in_ = int(X_reference.shape[1])
            if hasattr(X_reference, 'columns'):
                self.reference_columns = list(X_reference.columns)
                self.feature_names_in_ = np.asarray(self.reference_columns, dtype=object)

    def _as_dataframe(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        cols = self.reference_columns if (self.reference_columns and arr.shape[1] == len(self.reference_columns)) else None
        return pd.DataFrame(arr, columns=cols)

    def get_params(self, deep: bool = True) -> dict:
        return {'survival_estimator': self.survival_estimator, 'horizon_time': self.horizon_time}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X, y=None):
        """No-op: the wrapped survival estimator is already fitted."""
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(
            predict_event_probability_at_time(
                self.survival_estimator, self._as_dataframe(X), self.horizon_time,
            ),
            dtype=float,
        ).ravel()


def default_survival_eval_times() -> np.ndarray:
    try:
        from survival_config import DEFAULT_EVAL_TIMES
    except ImportError:
        from .survival_config import DEFAULT_EVAL_TIMES
    return np.asarray(DEFAULT_EVAL_TIMES, dtype=float)


def eval_times_from_results_row(row: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Parse ``Eval horizons (days)`` from a Final_Results row when present."""
    if not row:
        return None
    raw = row.get('Eval horizons (days)')
    if raw is None or raw == '':
        return None
    try:
        from survival_config import parse_custom_eval_times_days
        return np.asarray(parse_custom_eval_times_days(str(raw).replace(';', ',')), dtype=float)
    except Exception:
        parts = []
        for tok in str(raw).replace(';', ',').split(','):
            tok = tok.strip()
            if not tok:
                continue
            try:
                parts.append(float(tok))
            except ValueError:
                continue
        return np.asarray(parts, dtype=float) if parts else None


def _finite_positive_eval_times(values: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    """Return unique positive finite horizons (days), preserving first-seen order."""
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    out: List[float] = []
    seen = set()
    for v in arr:
        if not np.isfinite(v) or float(v) <= 0:
            continue
        key = float(v)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return np.asarray(out, dtype=float) if out else None


def resolve_interpret_eval_times(
    *,
    explicit_eval_times: Optional[Sequence[float]] = None,
    results_row: Optional[Dict[str, Any]] = None,
    results_eval_times: Optional[Sequence[float]] = None,
    horizon_settings: Optional[Dict[str, Any]] = None,
    interpret: Any = None,
    duration_train: Optional[Sequence[float]] = None,
    event_train: Optional[Sequence[float]] = None,
    clip_to_followup: bool = True,
) -> np.ndarray:
    """
    Single source of truth for interpretability evaluation horizons (days).

    First non-empty wins, then an optional follow-up clip: ``explicit_eval_times``,
    ``results_eval_times`` or ``Eval horizons (days)`` on ``results_row``, File
    Selection ``horizon_settings``, ``interpret.eval_times``, then clinical 1y-5y
    defaults (optionally from ``duration_train``). Returns a non-empty 1-D float array
of positive day horizons.
    """
    candidates: Optional[np.ndarray] = _finite_positive_eval_times(explicit_eval_times)

    if candidates is None and results_eval_times is not None:
        candidates = _finite_positive_eval_times(results_eval_times)

    if candidates is None and results_row is not None:
        candidates = _finite_positive_eval_times(eval_times_from_results_row(results_row))

    if candidates is None and horizon_settings:
        mode = str(horizon_settings.get('eval_horizon_mode') or '').strip()
        settings_times = _finite_positive_eval_times(horizon_settings.get('eval_times'))
        custom_text = str(horizon_settings.get('eval_times_custom') or '').strip()
        if mode and mode != 'auto' and settings_times is not None:
            candidates = settings_times
        elif mode == 'auto' and duration_train is not None:
            try:
                from survival_metrics import resolve_eval_times_for_mode
                candidates = _finite_positive_eval_times(
                    resolve_eval_times_for_mode(
                        duration_train, event_train=event_train, mode='auto',
                    ),
                )
            except Exception:
                candidates = None
        elif mode and mode != 'auto' and settings_times is None and custom_text:
            try:
                from survival_config import eval_times_candidates_for_mode
                candidates = _finite_positive_eval_times(
                    eval_times_candidates_for_mode(mode, custom_text=custom_text),
                )
            except Exception:
                candidates = None
        elif settings_times is not None:
            candidates = settings_times

    if candidates is None and interpret is not None:
        candidates = _finite_positive_eval_times(getattr(interpret, 'eval_times', None))

    duration = duration_train
    if duration is None and interpret is not None:
        duration = getattr(interpret, 'duration_train', None)

    if candidates is None:
        if duration is not None:
            try:
                from survival_metrics import resolve_eval_times
                candidates = _finite_positive_eval_times(resolve_eval_times(duration))
            except Exception:
                candidates = None
        if candidates is None:
            candidates = default_survival_eval_times()

    if clip_to_followup and duration is not None:
        try:
            from survival_metrics import resolve_eval_times
            clipped = _finite_positive_eval_times(resolve_eval_times(duration, candidates))
            if clipped is not None:
                candidates = clipped
        except Exception:
            pass

    if candidates is None or len(candidates) == 0:
        return default_survival_eval_times()
    return np.asarray(candidates, dtype=float).ravel()


SURVSHAP_CURVE_TARGET_TIME_POINTS = 25

# Shown in plot titles/xlabels for the signed, time-weighted "mean over horizons"
# aggregate (see _survshap_aggregated_risk_values).
SURVSHAP_TIME_WEIGHTED_MEAN_LABEL = 'time-weighted average'


def densify_survshap_eval_times(
    eval_times: Optional[Sequence[float]],
    target_count: int = SURVSHAP_CURVE_TARGET_TIME_POINTS,
    *,
    duration_train: Optional[Sequence[float]] = None,
    event_train: Optional[Sequence[int]] = None,
    n_early_points: int = 2,
) -> np.ndarray:
    """Add points between eval horizons for smoother SurvSHAP(t) curves.

    Keeps every original horizon and bisects the largest gap until
    ``target_count``. With ``duration_train``/``event_train``, also seeds up to
    ``n_early_points`` before the earliest horizon at quantiles of observed event
    times, so early points have data support. Cheap: SHAP's coalition count does
    not depend on the number of timestamps.
    """
    times = np.asarray(eval_times, dtype=float).ravel()
    times = np.unique(times[np.isfinite(times) & (times > 0)])
    if times.size == 0:
        return times
    points = list(times)

    if duration_train is not None and event_train is not None and n_early_points > 0:
        min_t = float(times[0])
        dur = np.asarray(duration_train, dtype=float).ravel()
        ev = np.asarray(event_train, dtype=float).ravel().astype(bool)
        if dur.size == ev.size and dur.size:
            early_events = dur[ev & np.isfinite(dur) & (dur > 0) & (dur < min_t)]
            if early_events.size > 0:
                quantiles = np.linspace(0.0, 1.0, n_early_points + 2)[1:-1]
                for p in np.unique(np.quantile(early_events, quantiles)):
                    if 0 < p < min_t:
                        points.append(float(p))

    points = sorted(set(points))
    if len(points) == 1:
        # Single horizon with no earlier events: anchor the grid at half of it.
        points.insert(0, points[0] / 2.0)
    for _ in range(max(0, target_count - len(points))):
        gaps = [(points[i + 1] - points[i], i) for i in range(len(points) - 1)]
        if not gaps:
            break
        _, i = max(gaps)
        points.insert(i + 1, (points[i] + points[i + 1]) / 2.0)
    return np.asarray(points, dtype=float)


def _kernel_shap_l1_reg(n_features: int) -> str:
    """Keep all features in the Kernel SHAP linear fit (matches R-style SurvSHAP)."""
    return f'num_features({max(1, int(n_features))})'


def explain_with_capped_kernel_shap(
    explainer,
    X,
    *,
    nsamples: int = KERNEL_SHAP_NSAMPLES,
    silent: bool = True,
):
    """KernelExplainer.__call__ equivalent with a capped ``nsamples`` budget.

    shap 0.45 ``__call__`` does not forward ``nsamples`` (default stays
    ``2 * n_features + 2048``), so call ``shap_values`` and wrap the result in an
    ``Explanation``. ``silent=False`` keeps shap's per-row tqdm bar, which the GUI
    can mirror (see ``Interpretability._capture_tqdm_row_progress``).
    """
    import time
    from shap import Explanation

    if isinstance(X, pd.DataFrame):
        feature_names = list(X.columns)
        n_features = int(X.shape[1])
        data = X.to_numpy()
    else:
        feature_names = getattr(explainer, 'data_feature_names', None)
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n_features = int(arr.shape[1])
        data = arr

    start_time = time.time()
    values = explainer.shap_values(
        X,
        nsamples=int(nsamples),
        l1_reg=_kernel_shap_l1_reg(n_features),
        silent=silent,
    )
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    expected = getattr(explainer, 'expected_value', 0.0)
    n_rows = int(np.asarray(values).shape[0])
    if hasattr(expected, '__len__'):
        base_values = np.tile(expected, (n_rows, 1))
    else:
        base_values = np.tile(expected, n_rows)
    return Explanation(
        values,
        base_values=base_values,
        data=data,
        feature_names=feature_names,
        compute_time=time.time() - start_time,
    )


def run_survshap_explainer(
    explain_model: SurvivalExplainableModel,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    eval_times: Optional[Sequence[float]] = None,
    max_background: int = 40,
    max_eval: int = 60,
    nsamples: int = KERNEL_SHAP_NSAMPLES,
    model_name: Optional[str] = None,
) -> Tuple[Dict[float, Any], pd.DataFrame]:
    """
    Legacy fallback: horizon-wise Kernel SHAP on event probability 1-S(t|x).

    Global SurvSHAP uses native SurvSHAP(t); this stays for fallback, local use
    and tests. Coalitions are capped at ``nsamples`` (default 60, R-style). For
    RSF / Extra Survival Trees, budgets shrink and only the middle horizon is
    computed by default.

    Returns
    -------
    by_horizon :
        ``horizon_days`` to ``shap.Explanation`` (or array-like).
    X_explain :
        Rows explained; must match the SHAP matrix row count for summary plots.
    """
    import shap

    resolved_name = model_name
    if not resolved_name:
        resolved_name = getattr(explain_model, 'model_name', None) or getattr(
            getattr(explain_model, 'estimator', None), 'model_name', None,
        )
    max_background, max_eval, nsamples, max_horizons = resolve_survshap_kernel_budgets(
        resolved_name,
        max_background=max_background,
        max_eval=max_eval,
        nsamples=nsamples,
    )
    times = select_survshap_eval_times(eval_times, max_horizons)
    bg = shap.sample(X_train, min(max_background, len(X_train)))
    sample = shap.sample(X_test, min(max_eval, len(X_test)))
    if not isinstance(sample, pd.DataFrame):
        sample = pd.DataFrame(np.asarray(sample), columns=list(X_test.columns))
    by_horizon: Dict[float, Any] = {}

    for t in times:
        horizon = float(t)

        def predict_event(X, _h=horizon):
            return explain_model.predict_event_at(X, _h)

        explainer = shap.KernelExplainer(predict_event, bg)
        by_horizon[horizon] = explain_with_capped_kernel_shap(
            explainer, sample, nsamples=nsamples,
        )
    return by_horizon, sample


def _first_loaded_frame(*frames) -> Optional[pd.DataFrame]:
    """Return the first non-None frame (never uses DataFrame truthiness)."""
    for frame in frames:
        if frame is not None:
            return frame
    return None


def _survival_explain_frame(interpret) -> Optional[pd.DataFrame]:
    """Feature rows for the active explain split (Train / Test / External)."""
    getter = getattr(interpret, '_X_for_explain_split', None)
    if callable(getter):
        try:
            frame = getter()
            if frame is not None:
                return frame
        except Exception:
            pass
    split = str(getattr(interpret, 'explain_split', 'test') or 'test').strip().lower()
    if split.startswith('train'):
        return _first_loaded_frame(
            getattr(interpret, 'X_train', None),
        )
    if split.startswith('external'):
        return _first_loaded_frame(
            getattr(interpret, 'X_external', None),
            getattr(interpret, 'X_test', None),
            getattr(interpret, 'X_train', None),
        )
    return _first_loaded_frame(
        getattr(interpret, 'X_test', None),
        getattr(interpret, 'X_external', None),
        getattr(interpret, 'X_train', None),
    )


def _survshap_explain_frame(interpret) -> Optional[pd.DataFrame]:
    """Rows SurvSHAP explained: stored sample, then External/Test/Train."""
    stored = getattr(interpret, 'survshap_X_explain', None)
    if stored is not None:
        return stored
    return _survival_explain_frame(interpret)


def _survshap_display_frame(interpret) -> Optional[pd.DataFrame]:
    """
    Pre-scale feature rows aligned to the SurvSHAP explain sample.

    Returns None when no genuine ``X_display_*`` / cached display matrix exists
    (callers then fall back to scaled explain rows / ``shv.data``).
    """
    stored = getattr(interpret, 'survshap_X_display', None)
    if stored is not None:
        return stored

    # Genuine pre-scale only; do not soft-fail to model-scale X here.
    key = str(getattr(interpret, 'explain_split', 'test') or 'test').strip().lower()
    if key.startswith('train'):
        X_disp = getattr(interpret, 'X_display_train', None)
    elif key.startswith('external'):
        X_disp = getattr(interpret, 'X_display_external', None)
    else:
        X_disp = getattr(interpret, 'X_display_test', None)
    if X_disp is None:
        return None

    X_explain = _survshap_explain_frame(interpret)
    if X_explain is None:
        return X_disp
    try:
        aligned = X_disp.reindex(index=X_explain.index, columns=list(X_explain.columns))
        if aligned.isna().all().all():
            return None
        if aligned.isna().any().any():
            aligned = aligned.fillna(X_explain)
        return aligned
    except Exception:
        return None


def _survshap_integrated_shap_values(by_horizon: Dict[float, Any]) -> np.ndarray:
    """Time-weighted mean SHAP over evaluation horizons (legacy ``by_horizon`` fallback).

    Same trapezoidal ``∫φ(t)dt / (t_max - t_min)`` as ``_survshap_aggregated_risk_values``'s
    native-matrix path, so "mean over horizons" means the same thing regardless of
    which code path produced it.
    """
    if not by_horizon:
        raise ValueError('No SurvSHAP values available for integrated Dependence.')
    times = sorted(by_horizon.keys())
    mats = []
    for t in times:
        vals = np.asarray(getattr(by_horizon[t], 'values', by_horizon[t]), dtype=float)
        if vals.ndim == 1:
            vals = vals.reshape(1, -1)
        mats.append(vals)
    stacked = np.stack(mats, axis=0)
    if len(times) == 1:
        return stacked[0]
    from scipy.integrate import trapezoid
    times_arr = np.asarray(times, dtype=float)
    integral = trapezoid(stacked, x=times_arr, axis=0)
    span = float(times_arr[-1] - times_arr[0])
    return integral / span if span > 0 else np.mean(stacked, axis=0)


def _survshap_feature_names(interpret, by_horizon=None) -> List[str]:
    """Feature names for SurvSHAP plots (Test may be missing after train-on-all)."""
    mats = _survshap_native_matrices(interpret)
    if mats:
        first = next(iter(mats.values()))
        if hasattr(first, 'columns'):
            return [str(c) for c in first.columns]
    frame = _survshap_explain_frame(interpret)
    if frame is not None and hasattr(frame, 'columns'):
        return [str(c) for c in frame.columns]
    if by_horizon:
        first = next(iter(by_horizon.values()), None)
        names = getattr(first, 'feature_names', None)
        if names is not None:
            return [str(n) for n in list(names)]
    raise ValueError(
        'No selected-features data is loaded for SurvSHAP. '
        'Load External (or Test) CSV and Prepare Explainer again.'
    )


def _survshap_native_matrices(interpret) -> Optional[Dict[str, Any]]:
    """Return native SurvSHAP(t) matrices when Compute/cache populated them."""
    mats = getattr(interpret, 'survshap_matrices', None)
    if isinstance(mats, dict) and mats:
        return mats
    return None


def _survshap_baseline_risk_by_key(interpret) -> Dict[str, float]:
    """``{'t = ...': baseline 1-S(t)}`` from the population background curve.

    ``survshap_baseline_function`` is aligned by position with the 't = ...' keys
    in insertion order, as ``explain_single`` produced them. Missing or mismatched
    data returns ``{}`` (callers then use 0.0, a wrong hardcoded baseline) rather
    than raising.
    """
    mats = _survshap_native_matrices(interpret)
    baseline = getattr(interpret, 'survshap_baseline_function', None)
    if mats is None or baseline is None:
        return {}
    time_keys = [k for k in mats.keys() if str(k).startswith('t = ')]
    baseline_arr = np.asarray(baseline, dtype=float).ravel()
    if len(time_keys) != baseline_arr.size:
        return {}
    return {
        key: float(np.clip(1.0 - baseline_arr[i], 0.0, 1.0))
        for i, key in enumerate(time_keys)
    }


def _survshap_sorted_time_keys(matrices: Dict[str, Any]) -> List[str]:
    """Reference ``_sorted_time_keys``: ``'t = ...'`` keys ascending by time."""
    return sorted(
        [str(k) for k in matrices if str(k).startswith('t = ')],
        key=lambda k: float(str(k).replace('t = ', '')),
    )


def _survshap_cohort_caption(interpret) -> str:
    """Subtitle: ``SurvSHAP(t)``, a dash, then ``N patients (sample of M), background n=K``."""
    X_exp = _survshap_explain_frame(interpret)
    n = int(len(X_exp)) if X_exp is not None else 0
    X_full = _survival_explain_frame(interpret)
    n_full = int(len(X_full)) if X_full is not None else n
    opts = getattr(interpret, 'survshap_compute_options', None) or {}
    bg = getattr(interpret, 'survshap_n_train_samples_used', None)
    if bg is None:
        bg = opts.get('n_train_samples')
    if n > 0 and n_full > n:
        core = f'SurvSHAP(t) — {n} patients (sample of {n_full})'
    else:
        core = f'SurvSHAP(t) — {n} patients'
    if bg is not None:
        try:
            core += f', background n={int(bg)}'
        except (TypeError, ValueError):
            pass
    return core


def _survshap_title(base: str, interpret, *, shap_plot_title_fn=None) -> str:
    """Plot title with optional model prefix and cohort caption."""
    if shap_plot_title_fn is not None:
        titled = shap_plot_title_fn(base, interpret)
    else:
        titled = base
    caption = _survshap_cohort_caption(interpret)
    if caption and caption not in titled:
        return f'{titled}\n{caption}'
    return titled


def _reorder_columns_to_names(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Reindex ``frame`` columns by ``names`` to line up with a SHAP matrix.

    Display frames may keep dataset order while SHAP follows pipeline order, so
    combining by position would plot values under the wrong feature. Returns the
    frame unchanged if its columns are not the same set as ``names``.
    """
    names = [str(n) for n in names]
    if list(frame.columns) == names:
        return frame
    if set(str(c) for c in frame.columns) == set(names):
        return frame.set_axis([str(c) for c in frame.columns], axis=1)[names]
    return frame


def _survshap_matrix_feature_frame(interpret, n_rows: int) -> pd.DataFrame:
    """Feature values for colouring / dependence: prefer display, then feature_matrix."""
    X_disp = _survshap_display_frame(interpret)
    if X_disp is not None:
        if len(X_disp) >= n_rows:
            return X_disp.iloc[:n_rows].copy()
        return X_disp.copy()
    feat = getattr(interpret, 'survshap_feature_matrix', None)
    if feat is not None:
        if len(feat) >= n_rows:
            return feat.iloc[:n_rows].copy()
        return feat.copy()
    stored = getattr(interpret, 'survshap_X_explain', None)
    if stored is not None:
        return stored.iloc[:n_rows] if len(stored) >= n_rows else stored.copy()
    frame = _survshap_explain_frame(interpret)
    if frame is None:
        raise ValueError(
            'No selected-features data is loaded for SurvSHAP. '
            'Load External (or Test) CSV and Prepare Explainer again.',
        )
    return frame.iloc[:n_rows].copy()


def _survshap_make_explanation(interpret, matrix_key: str):
    """
    Build ``shap.Explanation`` from a native matrix key (reference ``_make_explanation``).

    SurvSHAP(t) stores attributions on S(t); values are negated so positive =
    higher event risk (matches QuadML and the reference risk-oriented plots).
    """
    from shap import Explanation

    mats = _survshap_native_matrices(interpret)
    if mats is None or matrix_key not in mats:
        raise KeyError(f'SurvSHAP matrix key missing: {matrix_key}')
    frame = mats[matrix_key]
    values = -np.asarray(frame.values, dtype=float)
    n_rows = int(values.shape[0])
    X_data = _survshap_matrix_feature_frame(interpret, n_rows)
    names = [str(c) for c in frame.columns]
    X_data = _reorder_columns_to_names(X_data, names)
    data = np.asarray(X_data.values, dtype=float)
    if data.shape[0] != n_rows:
        data = data[:n_rows]
    if data.shape[1] != values.shape[1]:
        data = data[:, : values.shape[1]]
    base_risk = _survshap_baseline_risk_by_key(interpret).get(matrix_key, 0.0)
    return Explanation(
        values=values,
        data=data,
        feature_names=names,
        base_values=np.full(n_rows, base_risk, dtype=float),
    )


def _survshap_aggregated_risk_values(interpret, by_horizon=None) -> np.ndarray:
    """
    Cross-horizon SurvSHAP for Summary / Dependence beeswarms ("mean over horizons").

    Trapezoidal time-weighted average :math:`\\int \\phi(t)\\,dt / (t_{max} - t_{min})`
    over all time points, including ``densify_survshap_eval_times`` extras; uneven
    spacing does not bias it. Same 0-1 scale as a single horizon, without the
    ``dt`` units of the native ``aggregated`` integral.
    """
    mats = _survshap_native_matrices(interpret)
    if mats is not None:
        time_keys = _survshap_sorted_time_keys(mats)
        if time_keys:
            risk = survshap_matrices_to_risk_arrays(mats, function_type='sf')
            stacked = [
                np.asarray(risk[k], dtype=float)
                for k in time_keys
                if k in risk
            ]
            if stacked:
                if len(stacked) == 1:
                    return stacked[0]
                from scipy.integrate import trapezoid
                times = np.asarray(
                    [float(str(k).replace('t = ', '')) for k in time_keys if k in risk],
                    dtype=float,
                )
                integral = trapezoid(np.stack(stacked, axis=0), x=times, axis=0)
                span = float(times[-1] - times[0])
                return integral / span if span > 0 else np.mean(np.stack(stacked, axis=0), axis=0)
    if by_horizon:
        return _survshap_integrated_shap_values(by_horizon)
    raise ValueError('No SurvSHAP horizon / by-horizon values available.')


def _survshap_make_mean_horizon_explanation(interpret):
    """``shap.Explanation`` from mean risk-oriented SurvSHAP(t) across horizons."""
    from shap import Explanation

    values = np.asarray(_survshap_aggregated_risk_values(interpret), dtype=float)
    n_rows = int(values.shape[0])
    X_data = _survshap_matrix_feature_frame(interpret, n_rows)
    mats = _survshap_native_matrices(interpret)
    base_risk = 0.0
    if mats:
        time_keys = _survshap_sorted_time_keys(mats)
        first_key = next(iter(time_keys), next(iter(mats.keys()), None))
        names = (
            [str(c) for c in mats[first_key].columns]
            if first_key is not None else [f'f{i}' for i in range(values.shape[1])]
        )
        # Same trapezoidal time-weighting as the values above (_survshap_aggregated_risk_values).
        baseline_by_key = _survshap_baseline_risk_by_key(interpret)
        base_keys = [k for k in time_keys if k in baseline_by_key]
        base_vals = [baseline_by_key[k] for k in base_keys]
        if len(base_vals) == 1:
            base_risk = float(base_vals[0])
        elif len(base_vals) > 1:
            from scipy.integrate import trapezoid
            times = np.asarray(
                [float(str(k).replace('t = ', '')) for k in base_keys], dtype=float,
            )
            span = float(times[-1] - times[0])
            base_risk = (
                float(trapezoid(base_vals, x=times) / span) if span > 0
                else float(np.mean(base_vals))
            )
    else:
        names = [f'f{i}' for i in range(int(values.shape[1]))]
    X_data = _reorder_columns_to_names(X_data, names)
    data = np.asarray(X_data.values, dtype=float)
    if data.shape[0] != n_rows:
        data = data[:n_rows]
    if data.shape[1] != values.shape[1]:
        data = data[:, : values.shape[1]]
    return Explanation(
        values=values,
        data=data,
        feature_names=names,
        base_values=np.full(n_rows, base_risk, dtype=float),
    )


def _survshap_resolve_horizon_explanation(interpret, horizon_days: float, by_horizon=None):
    """
    Resolve nearest horizon Explanation.

    Prefers native ``'t = ...'`` matrices via ``select_survshap_time_keys``;
    falls back to legacy ``survshap_by_horizon``.
    """
    mats = _survshap_native_matrices(interpret)
    if mats is not None:
        keys = select_survshap_time_keys(mats, [float(horizon_days)])
        if keys:
            key = keys[0]
            matched = float(str(key).replace('t = ', ''))
            return _survshap_make_explanation(interpret, key), matched, key
    if by_horizon:
        matched = nearest_horizon_time(list(by_horizon.keys()), horizon_days)
        if matched is None:
            return None, None, None
        shv = by_horizon.get(matched)
        if shv is None:
            key = min(by_horizon.keys(), key=lambda k: abs(float(k) - float(matched)))
            shv = by_horizon[key]
            matched = float(key)
        return shv, matched, None
    return None, None, None


def _survshap_cached_patient_native_result(
    interpret,
    patient_idx: int,
) -> Optional[Dict[str, Any]]:
    """
    Rebuild one-patient native SurvSHAP(t) arrays from Compute cache (reference local plots).

    Returns None when matrices are missing or the index is out of range.
    """
    mats = _survshap_native_matrices(interpret)
    if mats is None:
        return None
    time_keys = _survshap_sorted_time_keys(mats)
    if not time_keys:
        return None
    n_rows = int(len(mats[time_keys[0]]))
    idx = int(patient_idx)
    if idx < 0 or idx >= n_rows:
        return None
    timestamps = np.asarray(
        [float(str(k).replace('t = ', '')) for k in time_keys],
        dtype=float,
    )
    # Reference plot_local_time_series: negate S(t) attributions to get event-risk space.
    shap_matrix = -np.asarray(
        [mats[k].iloc[idx].values for k in time_keys],
        dtype=float,
    ).T
    feature_names = [str(c) for c in mats[time_keys[0]].columns]
    return {
        'timestamps': timestamps,
        'feature_names': feature_names,
        'shap_values': shap_matrix,
        'function_type': 'sf',
        'from_cache': True,
    }



def _clear_survshap_dependence_density(ax) -> None:
    """Drop SHAP-library twin histogram axes and prior survival density bars."""
    try:
        fig = ax.get_figure()
        if fig is not None:
            for other_ax in list(fig.axes):
                if other_ax is ax:
                    continue
                try:
                    if other_ax.get_shared_x_axes().joined(ax, other_ax):
                        other_ax.remove()
                except Exception:
                    pass
    except Exception:
        pass
    try:
        for patch in list(ax.patches):
            if patch.get_zorder() <= 0:
                patch.remove()
    except Exception:
        pass


def _style_survshap_dependence_like_classic(
    ax, X_plot, feature_name: str, *, show_density: bool = True,
) -> None:
    """Match classic SHAP dependence look (Survival SurvSHAP only): labels, zero line, density strip."""
    name = str(feature_name)
    ax.set_xlabel(name)
    ax.set_ylabel(f'SHAP value for {name}')
    ax.axhline(0.0, color='#b2bec3', linestyle=':', linewidth=1.0, zorder=0)

    if not show_density:
        _clear_survshap_dependence_density(ax)
        return
    _clear_survshap_dependence_density(ax)
    try:
        if hasattr(X_plot, 'columns') and name in list(map(str, X_plot.columns)):
            x_vals = np.asarray(X_plot[name], dtype=float).ravel()
        elif hasattr(X_plot, 'iloc'):
            x_vals = np.asarray(X_plot.iloc[:, 0], dtype=float).ravel()
        else:
            x_vals = np.asarray(X_plot, dtype=float).ravel()
        x_vals = x_vals[np.isfinite(x_vals)]
        if x_vals.size < 2:
            return
        ylim = ax.get_ylim()
        y_span = float(ylim[1] - ylim[0]) if ylim[1] != ylim[0] else 1.0
        hist_height = _SURVSHAP_DEPENDENCE_HIST_Y_FRAC * y_span
        counts, edges = np.histogram(x_vals, bins=min(40, max(8, int(np.sqrt(x_vals.size)))))
        if counts.max() <= 0:
            return
        scaled = counts.astype(float) / float(counts.max()) * hist_height
        bottoms = np.full(len(counts), ylim[0], dtype=float)
        ax.bar(
            (edges[:-1] + edges[1:]) * 0.5,
            scaled,
            width=np.diff(edges) * 0.9,
            bottom=bottoms,
            color=_SURVSHAP_DEPENDENCE_HIST_FACE,
            edgecolor='none',
            alpha=_SURVSHAP_DEPENDENCE_HIST_ALPHA,
            zorder=0,
            align='center',
        )
        ax.set_ylim(ylim[0], ylim[1])
    except Exception:
        pass


def _survshap_features_for_summary(shv, interpret) -> pd.DataFrame:
    """Feature matrix for SurvSHAP summary colouring; prefers pre-scale display values."""
    vals = getattr(shv, 'values', shv)
    n_rows = int(np.asarray(vals).shape[0])

    X_disp = _survshap_display_frame(interpret)
    if X_disp is not None:
        if len(X_disp) >= n_rows:
            return X_disp.iloc[:n_rows].copy()
        return X_disp.copy()

    stored = getattr(interpret, 'survshap_X_explain', None)
    if stored is not None:
        return stored.iloc[:n_rows] if len(stored) >= n_rows else stored
    data = getattr(shv, 'data', None)
    frame = _survshap_explain_frame(interpret)
    if frame is None:
        raise ValueError(
            'No selected-features data is loaded for SurvSHAP. '
            'Load External (or Test) CSV and Prepare Explainer again.'
        )
    cols = list(frame.columns)
    if data is not None:
        if isinstance(data, pd.DataFrame):
            return data
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return pd.DataFrame(arr, columns=cols[: arr.shape[1]])
    return frame.iloc[:n_rows]


def _survshap_split_frame(interpret, split: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Full feature frame of the split the patient selector indexes."""
    try:
        frame = interpret._X_for_explain_split(split)
    except Exception:
        frame = None
    if frame is None:
        frame = _survival_explain_frame(interpret)
    return frame


def survshap_sample_position(interpret, instance_index: int, split: Optional[str] = None) -> Optional[int]:
    """Row of the SurvSHAP-explained rows holding the selected patient
    (``instance_index`` into the ``split`` frame), matched by index label;
    None when that patient was not explained (sampled out or another split)."""
    X_explain = getattr(interpret, 'survshap_X_explain', None)
    idx = int(instance_index)
    if X_explain is None:
        return idx
    explained = getattr(interpret, 'survshap_explain_split', None)
    normalize = getattr(interpret, 'normalize_explain_split', None)
    if split and explained and callable(normalize) and normalize(split) != normalize(explained):
        return None
    full = _survshap_split_frame(interpret, split)
    if full is None or not 0 <= idx < len(full):
        return None
    label = full.index[idx]
    if label not in X_explain.index:
        return None
    loc = X_explain.index.get_loc(label)
    return int(loc) if isinstance(loc, (int, np.integer)) else None


def _survshap_not_explained_message(interpret, inst_label: str) -> str:
    X_explain = getattr(interpret, 'survshap_X_explain', None)
    n = len(X_explain) if X_explain is not None else 0
    return (
        f'{inst_label} is not among the {n} patients explained by SurvSHAP.\n'
        'Choose an explained patient, or Compute SurvSHAP on all patients of this split.'
    )


def _survshap_explanation_for_waterfall(shv, interpret, instance_index: int = 0):
    """Single-row SHAP Explanation with pre-scale feature values for waterfall labels.

    ``instance_index`` is a row of the explained rows (see survshap_sample_position).
    """
    from shap import Explanation

    idx = int(instance_index)
    row = shv[idx]
    X_disp = _survshap_display_frame(interpret)
    if X_disp is None or len(X_disp) <= idx:
        return row
    try:
        data = np.asarray(X_disp.iloc[idx], dtype=float).reshape(1, -1)
        values = np.asarray(row.values, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        base = getattr(row, 'base_values', getattr(shv, 'base_values', 0.0))
        if hasattr(base, '__len__') and np.ndim(base) > 0:
            base_values = np.asarray(base).reshape(-1)[0]
        else:
            base_values = float(base)
        names = list(getattr(row, 'feature_names', None) or list(X_disp.columns))
        return Explanation(
            values.reshape(-1),
            base_values=base_values,
            data=data.reshape(-1),
            feature_names=names[: values.shape[-1]],
        )
    except Exception:
        return row


def run_survshap_native_explainer(
    explain_model: SurvivalExplainableModel,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    duration_train: Sequence[float],
    event_train: Sequence[int],
    *,
    instance_index: int = 0,
    function_type: str = 'sf',
    max_bins: int = 30,
    max_background: int = 60,
    max_shap_value_inputs: int = KERNEL_SHAP_NSAMPLES,
) -> Dict[str, Any]:
    """
    Native SurvSHAP(t) for one test instance via the MIT-licensed ``survshap``
    package (Krzyzinski et al., 2023, Knowledge-Based Systems 262:110234).

    Unlike :func:`run_survshap_explainer` (Kernel SHAP at a few fixed horizons),
    computes the published algorithm over a fine grid of observed times and
    converts attributions to 1-S(t) so signs align with risk. Callers should
    catch ``ImportError`` and any other exception and fall back to
    :func:`run_survshap_explainer`.

    Returns a dict: ``timestamps``, ``feature_names``, ``shap_values``
    (``(n_features, n_timestamps)``), ``predicted_function``,
    ``baseline_function``, ``function_type``.
    """
    from survshap import PredictSurvSHAP, SurvivalModelExplainer
    from sksurv.functions import StepFunction
    from sksurv.util import Surv

    try:
        from survshap_explainer import (
            bind_quadml_curve_matrix_to_explainer,
            install_survshap_shap_kernel_patches,
        )
    except ImportError:
        from .survshap_explainer import (  # type: ignore
            bind_quadml_curve_matrix_to_explainer,
            install_survshap_shap_kernel_patches,
        )
    # shap>=0.45 orientation + matrix coalition predict (faster RSF/EST).
    install_survshap_shap_kernel_patches()

    feature_names = list(X_train.columns)
    duration_arr = np.asarray(duration_train, dtype=float).ravel()
    event_arr = np.asarray(event_train, dtype=int).ravel().astype(bool)
    if len(duration_arr) != len(X_train) or len(event_arr) != len(X_train):
        raise ValueError(
            f'Training duration/event length ({len(duration_arr)}/{len(event_arr)}) '
            f'must match X_train rows ({len(X_train)}).',
        )

    event_times = np.sort(np.unique(duration_arr[event_arr]))
    if len(event_times) > max_bins:
        idx = np.linspace(0, len(event_times) - 1, max_bins)
        event_times = event_times[np.unique(idx.round().astype(int))]
    if len(event_times) < 2:
        raise ValueError('Not enough distinct event times in training data for SurvSHAP.')

    n_bg = min(max_background, len(X_train))
    X_bg = X_train.iloc[:n_bg].reset_index(drop=True)
    y_bg = Surv.from_arrays(event=event_arr[:n_bg], time=duration_arr[:n_bg])
    estimator = explain_model.estimator

    def _predict_curve_matrix(X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(
            np.asarray(X, dtype=float), columns=feature_names,
        )
        if list(X_df.columns) != feature_names and X_df.shape[1] == len(feature_names):
            X_df = pd.DataFrame(np.asarray(X_df, dtype=float), columns=feature_names)
        if function_type == 'sf':
            return predict_survival_curve_matrix(estimator, X_df, event_times)
        return predict_cumulative_hazard_matrix(estimator, X_df, event_times)

    def _predict_step_functions(model, X):
        _ = model
        curves = _predict_curve_matrix(X)
        return np.array(
            [StepFunction(x=event_times, y=np.asarray(row, dtype=float)) for row in curves],
            dtype=object,
        )

    explainer_kwargs = (
        {'predict_survival_function': _predict_step_functions}
        if function_type == 'sf'
        else {'predict_cumulative_hazard_function': _predict_step_functions}
    )
    explainer = SurvivalModelExplainer(model=estimator, data=X_bg, y=y_bg, **explainer_kwargs)
    bind_quadml_curve_matrix_to_explainer(explainer, _predict_curve_matrix, event_times)

    n_test = len(X_test)
    idx = max(0, min(int(instance_index), max(n_test - 1, 0)))
    new_obs = X_test.iloc[[idx]].reset_index(drop=True)

    # Reference-aligned: shap.KernelExplainer via survshap ('shap_kernel').
    # Orientation patch (install_survshap_shap_kernel_orientation_patch) handles
    # shap>=0.45 multi-output layouts. max_shap_value_inputs is unused here.
    predict_survshap_obj = PredictSurvSHAP(
        function_type=function_type,
        calculation_method='shap_kernel',
    )
    predict_survshap_obj.fit(explainer=explainer, new_observation=new_obs, timestamps=event_times)

    result_df = predict_survshap_obj.result
    shap_values = result_df.iloc[:, 5:].to_numpy(dtype=float)
    order_names = result_df['variable_name'].tolist()

    predicted = np.asarray(predict_survshap_obj.predicted_function, dtype=float)
    baseline = np.asarray(predict_survshap_obj.baseline_function, dtype=float)
    # Package computes SurvSHAP(t) on S(t); flip to 1−S(t) so positive = higher event risk.
    if function_type == 'sf':
        shap_values = -shap_values
        predicted = np.clip(1.0 - predicted, 0.0, 1.0)
        baseline = np.clip(1.0 - baseline, 0.0, 1.0)
        reported_type = '1-sf'
    else:
        reported_type = function_type

    return {
        'timestamps': np.asarray(predict_survshap_obj.timestamps, dtype=float),
        'feature_names': order_names,
        'shap_values': shap_values,
        'predicted_function': predicted,
        'baseline_function': baseline,
        'function_type': reported_type,
    }


def run_survival_lime_explainer(
    explain_model: SurvivalExplainableModel,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    horizon_time: float = 365.0,
    instance_index: int = 0,
) -> Tuple[Any, float]:
    """LIME local explanation for horizon event probability 1−S(t|x)."""
    from lime import lime_tabular

    t = float(horizon_time)

    def predict_event(X):
        return explain_model.predict_event_at(X, t)

    explainer = lime_tabular.LimeTabularExplainer(
        np.asarray(X_train, dtype=float),
        feature_names=list(X_train.columns),
        mode='regression',
        feature_selection='auto',
    )
    explanation = explainer.explain_instance(
        np.asarray(X_test.iloc[instance_index], dtype=float),
        predict_event,
        num_features=len(X_train.columns),
    )
    return explanation, t


def run_survival_lime_native_explainer(
    explain_model: SurvivalExplainableModel,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    duration_train: Sequence[float],
    event_train: Sequence[int],
    *,
    instance_index: int = 0,
    num_samples: int = 500,
    max_bins: int = 30,
    kernel_width: Optional[float] = None,
    random_state: int = 0,
) -> Tuple[np.ndarray, List[str]]:
    """
    Native SurvLIME: explain one test instance with a locally weighted Cox
    surrogate (Kovalev, Utkin & Kasimov, 2020, Knowledge-Based Systems 203:106164).

    Returns ``b`` such that ``H0(t) * exp(b^T x)`` best fits, in weighted L2 over
    log cumulative hazards, the model's CHF near the instance. From-scratch
    implementation using numpy and scikit-survival's Nelson-Aalen estimator; no
    GPL SurvLIME package. The objective (paper eq. 21) is unconstrained and
    linear in ``b``, so it is solved with ``numpy.linalg.lstsq``.
    """
    from sksurv.nonparametric import nelson_aalen_estimator

    feature_names = list(X_train.columns)
    n_features = len(feature_names)
    if instance_index < 0 or instance_index >= len(X_test):
        instance_index = 0
    x0 = np.asarray(X_test.iloc[instance_index], dtype=float)

    # Baseline cumulative hazard H0(t) via Nelson-Aalen on training data.
    duration_arr = np.asarray(duration_train, dtype=float)
    event_arr = np.asarray(event_train, dtype=int)
    na_times, na_chf = nelson_aalen_estimator(event_arr.astype(bool), duration_arr)

    event_times = np.sort(np.unique(duration_arr[event_arr == 1]))
    if len(event_times) > max_bins:
        idx = np.linspace(0, len(event_times) - 1, max_bins)
        event_times = event_times[np.unique(idx.round().astype(int))]
    if len(event_times) < 2:
        raise ValueError('Not enough distinct event times in training data for SurvLIME.')

    bin_starts = event_times[:-1]
    bin_widths = np.diff(event_times)

    h0_idx = np.searchsorted(na_times, bin_starts, side='right') - 1
    H0j = np.where(h0_idx >= 0, na_chf[np.clip(h0_idx, 0, len(na_chf) - 1)], 0.0)
    H0j = np.clip(H0j, 1e-6, None)

    # Generate N-1 perturbed neighbours around x0 (x0 itself is the N-th point).
    rng = np.random.default_rng(random_state)
    feature_std = np.asarray(X_train, dtype=float).std(axis=0)
    feature_std = np.where(feature_std > 1e-9, feature_std, 1.0)
    bandwidth = 0.5
    n_perturbed = max(int(num_samples) - 1, 1)
    noise = rng.normal(loc=0.0, scale=bandwidth * feature_std, size=(n_perturbed, n_features))
    neighbours = np.vstack([x0[np.newaxis, :] + noise, x0[np.newaxis, :]])
    X_neighbours = pd.DataFrame(neighbours, columns=feature_names)

    # Kernel weights (paper eq. 24-style) on standardized Euclidean distance to x0.
    sigma = float(kernel_width) if kernel_width is not None else float(np.sqrt(n_features) * 0.75)
    standardized_diff = (neighbours - x0[np.newaxis, :]) / feature_std
    dist = np.linalg.norm(standardized_diff, axis=1)
    w_k = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))

    # Black-box CHF for every neighbour at every bin boundary.
    H_kj = predict_cumulative_hazard_matrix(explain_model.estimator, X_neighbours, bin_starts)
    H_kj = np.clip(H_kj, 1e-6, None)

    # "Straightening" (paper eq. 20) weights v_kj = H_kj / ln(H_kj).
    ln_H_kj = np.log(H_kj)
    safe_ln = np.where(np.abs(ln_H_kj) > 1e-6, ln_H_kj, 1e-6)
    v_kj = H_kj / safe_ln

    # Weighted least squares for b (paper eq. 21), linear (hence convex) in b.
    ln_H0j = np.log(H0j)
    target = ln_H_kj - ln_H0j[np.newaxis, :]
    weight = w_k[:, np.newaxis] * (v_kj ** 2) * bin_widths[np.newaxis, :]

    n_rows, m_bins = target.shape
    design = np.repeat(neighbours, m_bins, axis=0)
    y = target.reshape(-1)
    sw = np.sqrt(np.clip(weight.reshape(-1), 0.0, None))
    design_weighted = design * sw[:, np.newaxis]
    y_weighted = y * sw

    b, _residuals, _rank, _sv = np.linalg.lstsq(design_weighted, y_weighted, rcond=None)
    return b, feature_names


def is_descriptive_survival_model(model, pkl_path: Optional[str] = None) -> bool:
    """True when the loaded pipeline is descriptive (no feature-based risk)."""
    if is_descriptive_survival_model_name(get_survival_model_name(model)):
        return True
    if pkl_path and pkl_path_suggests_descriptive_survival(pkl_path):
        return True
    return False


def is_kaplan_meier_survival_model(model, pkl_path: Optional[str] = None) -> bool:
    """Backward-compatible alias."""
    return is_descriptive_survival_model(model, pkl_path)


def pkl_path_suggests_descriptive_survival(pkl_path: str) -> bool:
    stem = os.path.splitext(os.path.basename(pkl_path))[0].lower()
    compact = stem.replace('_', '').replace('-', '').replace(' ', '')
    if 'kaplan' in compact and 'meier' in compact:
        return True
    if 'nelson' in compact and 'aalen' in compact:
        return True
    return False


def pkl_path_suggests_kaplan_meier(pkl_path: str) -> bool:
    """Backward-compatible alias."""
    return pkl_path_suggests_descriptive_survival(pkl_path)


def gui_has_descriptive_only_selection(parent_gui) -> bool:
    """True when only descriptive models (KM, Nelson-Aalen) are selected in the GUI."""
    checkboxes = getattr(parent_gui, 'survival_checkboxes', {}) or {}
    selected = [
        name for name, cb in checkboxes.items()
        if cb.isChecked() and cb.isEnabled()
    ]
    if not selected:
        return False
    descriptive_selected = [
        name for name in selected
        if name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY or is_descriptive_survival_model_name(name)
    ]
    return len(descriptive_selected) == len(selected) and len(descriptive_selected) > 0


def gui_has_kaplan_meier_only_selection(parent_gui) -> bool:
    """Backward-compatible alias."""
    return gui_has_descriptive_only_selection(parent_gui)


def is_kaplan_meier_interpretability_blocked(
    model=None,
    pkl_path: Optional[str] = None,
    parent_gui=None,
) -> Tuple[bool, str]:
    """
    Return (blocked, message).

    Descriptive models have no covariates, so SHAP/LIME/PDP do not apply.
    """
    if model is not None and is_descriptive_survival_model(model, pkl_path):
        return True, DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE
    if pkl_path and pkl_path_suggests_descriptive_survival(pkl_path):
        return True, DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE
    if parent_gui is not None and gui_has_descriptive_only_selection(parent_gui):
        return True, DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE
    return False, ''


def assert_survival_model_supports_interpretability(
    model,
    pkl_path: Optional[str] = None,
    parent_gui=None,
) -> None:
    blocked, message = is_kaplan_meier_interpretability_blocked(
        model=model,
        pkl_path=pkl_path,
        parent_gui=parent_gui,
    )
    if blocked:
        raise KaplanMeierInterpretabilityError(message)


def is_survival_interpretability_mode(model, gui_mode: Optional[str] = None) -> bool:
    """True when interpretability should use survival risk-score explanations."""
    if is_survival_pipeline(model):
        return True
    return gui_mode == 'survival'


def run_prediction_smoke_test(model, X_pred: pd.DataFrame, pkl_path: str):
    """Run a one-sample prediction test for pipeline compatibility checks."""
    if hasattr(model, 'named_steps') and 'classifier' in model.named_steps:
        from shared.interpretability.interpretability_pipeline import transform_to_model_input

        X_model = transform_to_model_input(model, X_pred, pkl_path=pkl_path)
        return model.named_steps['classifier'].predict(X_model)

    if hasattr(model, 'named_steps') and 'regressor' in model.named_steps:
        from shared.interpretability.interpretability_pipeline import transform_to_model_input

        X_model = transform_to_model_input(model, X_pred, pkl_path=pkl_path)
        return model.named_steps['regressor'].predict(X_model)

    if is_survival_pipeline(model):
        return run_survival_pipeline_predict(model, X_pred, pkl_path=pkl_path)

    return model.predict(X_pred)


def select_estimator_for_interpretability(model):
    """Return the final estimator used by SHAP/LIME for the current pipeline."""
    if hasattr(model, 'named_steps') and 'classifier' in model.named_steps:
        return model.named_steps['classifier']

    if hasattr(model, 'named_steps') and 'regressor' in model.named_steps:
        return model.named_steps['regressor']

    if is_survival_pipeline(model):
        return model.named_steps['survival_model']

    return model


class DataFrameModelWrapper:
    """Preserve DataFrame column names for survival/sklearn compatibility."""

    def __init__(self, inner_model, reference_columns=None):
        self.model = inner_model
        self.reference_columns = list(reference_columns or [])

    def _as_dataframe(self, X):
        if isinstance(X, pd.DataFrame):
            return X

        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        cols = None
        if self.reference_columns and arr.shape[1] == len(self.reference_columns):
            cols = self.reference_columns

        return pd.DataFrame(arr, columns=cols)

    def predict(self, X):
        X_df = self._as_dataframe(X)
        return np.asarray(self.model.predict(X_df)).ravel()

    def predict_proba(self, X):
        X_df = self._as_dataframe(X)
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_df)
        raise AttributeError('predict_proba not available for this model')

    def __getattr__(self, name):
        return getattr(self.model, name)


def _normalize_col(name: str) -> str:
    return str(name).strip().lower()


def _outcome_meta_path_for_csv(csv_path: str) -> Optional[str]:
    """Map ``... selected features train.csv`` to ``... selected features meta.json``."""
    if not csv_path:
        return None
    base = os.path.basename(csv_path)
    lower = base.lower()
    for suffix in (' train.csv', ' test.csv', ' external.csv'):
        if lower.endswith(suffix):
            stem = base[: -len(suffix)]
            return os.path.join(os.path.dirname(csv_path), f'{stem} meta.json')
    # Same directory generic meta next to any selected-features file
    folder = os.path.dirname(csv_path)
    if 'selected features' in lower:
        stem = re.sub(r'\s+(train|test|external)\.csv$', '', base, flags=re.IGNORECASE)
        candidate = os.path.join(folder, f'{stem} meta.json')
        if os.path.isfile(candidate):
            return candidate
    return None


def _load_outcome_columns_from_meta(csv_path: str) -> Tuple[Optional[str], Optional[str]]:
    meta_path = _outcome_meta_path_for_csv(csv_path)
    if not meta_path or not os.path.isfile(meta_path):
        return None, None
    try:
        with open(meta_path, 'r', encoding='utf-8') as fh:
            meta = json.load(fh)
    except (OSError, json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(meta, dict):
        return None, None
    duration = meta.get('duration_column') or meta.get('duration')
    event = meta.get('event_column') or meta.get('event')
    duration = str(duration).strip() if duration else None
    event = str(event).strip() if event else None
    return duration or None, event or None


def _resolve_column_in_frame(columns: Sequence[str], wanted: Optional[str]) -> Optional[str]:
    if not wanted:
        return None
    wanted_n = _normalize_col(wanted)
    for col in columns:
        if _normalize_col(col) == wanted_n:
            return col
    return None


def _resolve_survival_outcome_columns(
    train_df: pd.DataFrame,
    *,
    duration_column: Optional[str] = None,
    event_column: Optional[str] = None,
    train_path: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Resolve duration/event columns without a hardcoded name whitelist.

    Uses explicit names (e.g. GUI File Selection roles), then
    ``* selected features meta.json`` from search export, then
    ``suggest_time_column`` / ``suggest_event_column`` on the loaded CSV.
    """
    columns = list(train_df.columns)

    dur = _resolve_column_in_frame(columns, duration_column)
    evt = _resolve_column_in_frame(columns, event_column)

    if (dur is None or evt is None) and train_path:
        meta_dur, meta_evt = _load_outcome_columns_from_meta(train_path)
        if dur is None:
            dur = _resolve_column_in_frame(columns, meta_dur)
        if evt is None:
            evt = _resolve_column_in_frame(columns, meta_evt)

    if dur is None or evt is None:
        try:
            from survival_validation import suggest_event_column, suggest_time_column
        except ImportError:
            from .survival_validation import suggest_event_column, suggest_time_column
        if dur is None:
            dur = suggest_time_column(train_df)
        if evt is None:
            evt = suggest_event_column(train_df, exclude=[dur] if dur else None)

    if dur is None or evt is None:
        raise ValueError(
            'Survival interpretability CSVs must include duration and event columns. '
            'Use the selected-features train/test (or train/external) CSVs exported after '
            'survival search (they include a matching "* selected features meta.json" '
            'with the column names). '
            f'Columns found: {", ".join(map(str, columns)) or "(none)"}.'
        )
    if dur == evt:
        raise ValueError(
            f'Duration and event columns resolved to the same name ({dur}). '
            'Check File Selection mapping or re-export selected-features CSVs.'
        )
    return dur, evt


def _existing_csv_path(path: Optional[str]) -> Optional[str]:
    text = str(path or '').strip()
    return text if text and os.path.isfile(text) else None


def load_survival_interpretability_tables(
    train_path: str,
    test_path: Optional[str] = None,
    *,
    duration_column: Optional[str] = None,
    event_column: Optional[str] = None,
    external_path: Optional[str] = None,
    allow_schema_auto_align: bool = False,
) -> dict:
    """Load exported survival CSVs and split features from duration/event.

    *test_path* may be omitted after train-on-all-data; then *external_path* is
    required as hold-out. Missing training features in Test/External raise
    ``InterpretabilitySchemaMismatchError`` unless ``allow_schema_auto_align``
    (train/test keep common columns, External is NaN-padded).
    """
    from loguru import logger
    from shared.interpretability.interpretability_session import DataLoader, InterpretabilitySchemaMismatchError

    def _check_schema(other: pd.DataFrame, label: str) -> None:
        other_cols = [c.strip() for c in feature_columns_excluding_metadata(
            other, outcome_columns=[duration_col, event_col],
        )]
        train_cols = [c.strip() for c in feature_cols]
        missing = [c for c in train_cols if c not in other_cols]
        if not missing:
            return
        if not allow_schema_auto_align:
            common = [c for c in train_cols if c in other_cols]
            raise InterpretabilitySchemaMismatchError(
                DataLoader._schema_mismatch_message(train_cols, other_cols, common)
                .replace('Test feature count', f'{label} feature count')
                .replace('Missing in test', f'Missing in {label.lower()}')
                .replace('Extra in test', f'Extra in {label.lower()}')
            )
        logger.warning(
            'Survival interpretability auto-align: {} lacks {} training feature(s): {}',
            label, len(missing), missing,
        )
    train = pd.read_csv(train_path)
    test_csv = _existing_csv_path(test_path)
    external_csv = _existing_csv_path(external_path)
    test = pd.read_csv(test_csv) if test_csv else None
    duration_col, event_col = _resolve_survival_outcome_columns(
        train,
        duration_column=duration_column,
        event_column=event_column,
        train_path=train_path,
    )

    if test is not None and (
        duration_col not in test.columns or event_col not in test.columns
    ):
        raise ValueError(
            f'Test CSV must contain the same outcome columns ({duration_col}, {event_col}).'
        )
    if test is None and not external_csv:
        raise ValueError(
            'No test selected-features CSV was provided. '
            'Load an external selected-features CSV when the model was trained on all data.'
        )

    feature_cols = feature_columns_excluding_metadata(
        train,
        outcome_columns=[duration_col, event_col],
    )
    if not feature_cols:
        raise ValueError('No feature columns found after removing duration/event.')

    X_train = train[feature_cols].copy()
    X_train.columns = X_train.columns.str.strip()
    if test is not None:
        _check_schema(test, 'Test')
        X_test = test[[c for c in feature_cols if c in test.columns]].copy()
        X_test.columns = X_test.columns.str.strip()
        common = [c for c in X_train.columns if c in X_test.columns]
        X_train = X_train[common]
        X_test = X_test[X_train.columns]
        duration_test = test[duration_col].astype(float)
        event_test = test[event_col].astype(int)
    else:
        X_test = None
        duration_test = None
        event_test = None

    payload = {
        'X_train': X_train,
        'X_test': X_test,
        'duration_train': train[duration_col].astype(float),
        'duration_test': duration_test,
        'event_train': train[event_col].astype(int),
        'event_test': event_test,
        'duration_column': duration_col,
        'event_column': event_col,
        'X_external': None,
        'duration_external': None,
        'event_external': None,
    }

    if external_csv:
        ext = pd.read_csv(external_csv)
        ext.columns = ext.columns.str.strip()
        if duration_col not in ext.columns or event_col not in ext.columns:
            raise ValueError(
                f'External CSV must contain the same outcome columns ({duration_col}, {event_col}).'
            )
        _check_schema(ext, 'External')
        X_ext = ext[[c for c in feature_cols if c in ext.columns]].copy()
        X_ext.columns = X_ext.columns.str.strip()
        X_ext = X_ext.reindex(columns=X_train.columns)
        payload['X_external'] = X_ext
        payload['duration_external'] = ext[duration_col].astype(float)
        payload['event_external'] = ext[event_col].astype(int)

    return payload


def get_interpretability_methods(
    gui_mode: Optional[str] = None,
    *,
    is_multiclass: bool = False,
) -> List[str]:
    if gui_mode == 'survival':
        return list(SURVIVAL_INTERPRETABILITY_METHODS)
    methods = list(DEFAULT_INTERPRETABILITY_METHODS)
    if gui_mode == 'regression':
        methods = [m for m in methods if m not in CLASSIFICATION_ONLY_METHODS]
    if is_multiclass:
        methods = [
            m for m in methods
            if m not in MULTICLASS_EXCLUDED_INTERPRETABILITY_METHODS
        ]
    return methods


def select_interpret_plot_horizons(
    eval_times: Optional[Sequence[float]] = None,
    *,
    max_buttons: int = 5,
) -> List[float]:
    """
    Choose which day horizons get dedicated interpretability plot buttons.

    Uses all times when ``len <= max_buttons``; otherwise keeps first/last and
    evenly spaced intermediates (including endpoints).
    """
    times = _finite_positive_eval_times(eval_times)
    if times is None or len(times) == 0:
        times = default_survival_eval_times()
    values = [float(t) for t in times]
    n = len(values)
    limit = max(1, int(max_buttons))
    if n <= limit:
        return values
    if limit == 1:
        return [values[0]]
    if limit == 2:
        return [values[0], values[-1]]

    indices = [0]
    inner = limit - 2
    for i in range(1, inner + 1):
        idx = int(round(i * (n - 1) / (inner + 1)))
        indices.append(idx)
    indices.append(n - 1)

    out: List[float] = []
    seen = set()
    for idx in indices:
        idx = max(0, min(int(idx), n - 1))
        if idx in seen:
            continue
        seen.add(idx)
        out.append(values[idx])
    return out


def _horizon_button_label(template: str, days: float) -> str:
    return template.format(label=horizon_label_days(days), days=days)


def build_horizon_plot_entries(
    *,
    base: str,
    label_template: str,
    colors: Sequence[str],
    eval_times: Optional[Sequence[float]] = None,
    max_buttons: int = 5,
) -> List[Tuple[str, str, str, str]]:
    """Build ``(label, color, '', plot_id)`` rows for ``base@days`` plot buttons."""
    horizons = select_interpret_plot_horizons(eval_times, max_buttons=max_buttons)
    palette = list(colors) if colors else ['#6c5ce7']
    entries: List[Tuple[str, str, str, str]] = []
    for i, days in enumerate(horizons):
        color = palette[i % len(palette)]
        entries.append((
            _horizon_button_label(label_template, days),
            color,
            '',
            encode_horizon_plot_id(base, days),
        ))
    return entries


def get_plot_configs(
    method: str,
    gui_mode: Optional[str] = None,
    eval_times: Optional[Sequence[float]] = None,
) -> List[Tuple[str, str, str, str]]:
    """Return (label, color, icon, plot_id) tuples for the given method.

    For survival horizon-dependent plots (SurvSHAP approx, SurvivalLIME approx,
    PDP/ICE S(t)), pass ``eval_times`` (days) from
    :func:`resolve_interpret_eval_times`. When omitted, clinical defaults are used.
    """
    shared = {
        'SHAP': [
            ('Summary Plot', '#28a745', '', 'shap_summary'),
            ('Waterfall Plot', '#6c5ce7', '', 'shap_waterfall'),
            ('Force Plot', '#fd7e14', '', 'shap_force'),
            ('Bar Plot', '#17a2b8', '', 'shap_bar'),
            ('Heatmap', '#dc3545', '', 'shap_heatmap'),
            ('Dependence Scatter Plot', '#20c997', '', 'shap_pdp'),
            ('Violin Plot', '#e83e8c', '', 'shap_violin'),
            ('Decision Plot', '#fd7e14', '', 'shap_decision'),
        ],
        'Kernel SHAP': [
            ('Summary Plot', '#28a745', '', 'kernel_shap_summary'),
            ('Waterfall Plot', '#6c5ce7', '', 'kernel_shap_waterfall'),
            ('Force Plot', '#fd7e14', '', 'kernel_shap_force'),
            ('Bar Plot', '#17a2b8', '', 'kernel_shap_bar'),
            ('Heatmap', '#dc3545', '', 'kernel_shap_heatmap'),
            ('Dependence Scatter Plot', '#20c997', '', 'kernel_shap_pdp'),
        ],
        'LIME': [
            ('Local Explanation', '#28a745', '', 'lime_local'),
            ('Feature Importance', '#6c5ce7', '', 'lime_importance'),
            ('Explanation Table', '#fd7e14', '', 'lime_table'),
        ],
        'Permutation Importance': [
            ('Feature Importance', '#28a745', '', 'perm_plot'),
        ],
        'Partial Dependence Plot': [
            ('Single Feature PDP', '#28a745', '', 'pdp_single'),
            ('Two Feature PDP', '#6c5ce7', '', 'pdp_two'),
            ('PDP Grid', '#fd7e14', '', 'pdp_grid'),
        ],
        'ICE': [
            ('ICE Plot', '#17a2b8', '', 'ice_plot'),
        ],
    }

    if gui_mode != 'survival':
        entries = shared.get(method, [])
        if gui_mode == 'classification' and method == 'SHAP':
            return _classification_shap_plot_configs(entries)
        if gui_mode == 'regression' and method == 'SHAP':
            return _regression_shap_plot_configs(entries)
        return entries

    times = eval_times
    if times is None:
        times = default_survival_eval_times()

    if method == 'SurvSHAP':
        entries: List[Tuple[str, str, str, str]] = [
            ('Time-dependent SHAP(t)', '#0984e3', '', 'survshap_native_lines'),
        ]
        # Summary / Waterfall / Dependence horizons are chosen via time combo + Show
        # button in the GUI (not one button per horizon).
        entries.append(
            ('Mean |SHAP| Heatmap', '#6c5ce7', '', 'survshap_horizon_heatmap'),
        )
        entries.append(
            ('Mean |SHAP| vs Time', '#a29bfe', '', 'survshap_horizon_lines'),
        )
        return entries

    if method == 'SurvivalLIME':
        # Local 1−S(t) / table horizons are chosen via time combo + Show button in the GUI
        # (not one button per horizon).
        return [
            ('Cox Surrogate Coefficients', '#00b894', '', 'survival_lime_native_bar'),
            ('Coefficient Table', '#0984e3', '', 'survival_lime_native_table'),
        ]

    if method == 'Cox Coefficients':
        return [
            ('Hazard Ratio Forest', '#e17055', '', 'cox_hr_forest'),
            ('Coefficient Bar (β)', '#0984e3', '', 'cox_coef_bar'),
            ('Coefficient Table', '#636e72', '', 'cox_coef_table'),
        ]

    if method == 'AFT Acceleration Factors':
        return [
            ('Acceleration Factor Forest', '#00b894', '', 'aft_af_forest'),
            ('Coefficient Bar (β)', '#0984e3', '', 'aft_coef_bar'),
            ('Coefficient Table', '#636e72', '', 'aft_coef_table'),
        ]

    if method == 'Partial Dependence Plot':
        entries = [
            ('Single Feature PDP (risk score)', '#28a745', '', 'pdp_single'),
            ('Two Feature PDP (risk score)', '#6c5ce7', '', 'pdp_two'),
            ('PDP Grid (risk score)', '#fd7e14', '', 'pdp_grid'),
        ]
        if gui_mode == 'survival':
            # 1−S(t) horizons are chosen via time combo + PDP Plot button in the GUI.
            return entries
        entries.extend(build_horizon_plot_entries(
            base='pdp_survival',
            label_template=f'PDP — {HORIZON_EVENT_PROB_LABEL} at {{label}}',
            colors=('#00b894', '#0984e3', '#6c5ce7', '#00cec9', '#74b9ff'),
            eval_times=times,
        ))
        return entries

    if method == 'ICE':
        entries = [
            ('ICE Plot (risk score)', '#17a2b8', '', 'ice_plot'),
        ]
        if gui_mode == 'survival':
            # 1−S(t) horizons are chosen via time combo + ICE Plot button in the GUI.
            return entries
        entries.extend(build_horizon_plot_entries(
            base='ice_survival',
            label_template=f'ICE — {HORIZON_EVENT_PROB_LABEL} at {{label}}',
            colors=('#00b894', '#0984e3', '#6c5ce7', '#00cec9', '#74b9ff'),
            eval_times=times,
        ))
        return entries

    return shared.get(method, [])


def _classification_shap_plot_configs(
    entries: Sequence[Tuple[str, str, str, str]],
) -> List[Tuple[str, str, str, str]]:
    """Classification SHAP: global + local decision plot buttons."""
    out: List[Tuple[str, str, str, str]] = []
    for label, color, icon, pid in entries:
        if pid == 'shap_decision':
            out.append(('Decision Plot', color, icon, 'shap_decision_global'))
            out.append(('Decision Plot', color, icon, 'shap_decision'))
        else:
            out.append((label, color, icon, pid))
    return out


def _regression_shap_plot_configs(
    entries: Sequence[Tuple[str, str, str, str]],
) -> List[Tuple[str, str, str, str]]:
    """Regression SHAP: global + local decision plot buttons."""
    out: List[Tuple[str, str, str, str]] = []
    for label, color, icon, pid in entries:
        if pid == 'shap_decision':
            out.append(('Decision Plot', color, icon, 'shap_decision_global'))
            out.append(('Decision Plot', color, icon, 'shap_decision'))
        else:
            out.append((label, color, icon, pid))
    return out


_CLASSIFICATION_SHAP_PLOT_GROUP_SPECS: List[Tuple[str, List[str]]] = [
    ('Global Explanations', [
        'shap_summary', 'shap_bar', 'shap_heatmap', 'shap_violin', 'shap_decision_global',
    ]),
    ('Local Explanations', [
        'shap_waterfall', 'shap_force', 'shap_decision',
    ]),
    ('Dependence Scatter Plot', [
        'shap_pdp',
    ]),
]

_REGRESSION_SHAP_PLOT_GROUP_SPECS: List[Tuple[str, List[str]]] = [
    ('Global Explanations', [
        'shap_summary', 'shap_bar', 'shap_heatmap', 'shap_violin', 'shap_decision_global',
    ]),
    ('Local Explanations', [
        'shap_waterfall', 'shap_force', 'shap_decision',
    ]),
    ('Dependence Scatter Plot', [
        'shap_pdp',
    ]),
]


# Section titles and plot_id order for grouped plot buttons.
# Horizon-dependent survival methods rebuild sections from live configs
# (see :func:`get_interpretability_plot_groups`).
_INTERPRETABILITY_PLOT_GROUP_SPECS: Dict[str, List[Tuple[str, List[str]]]] = {
    'SHAP': [
        ('Global Explanations', [
            'shap_summary', 'shap_bar', 'shap_heatmap', 'shap_violin',
        ]),
        ('Local Explanations', [
            'shap_waterfall', 'shap_force', 'shap_decision',
        ]),
        ('Dependence Scatter Plot', [
            'shap_pdp',
        ]),
    ],
    'Kernel SHAP': [
        ('Global Explanations', [
            'kernel_shap_summary', 'kernel_shap_bar', 'kernel_shap_heatmap',
        ]),
        ('Local Explanations', [
            'kernel_shap_waterfall', 'kernel_shap_force',
        ]),
        ('Dependence Scatter Plot', [
            'kernel_shap_pdp',
        ]),
    ],
    'LIME': [
        ('Global Explanations', [
            'lime_importance',
        ]),
        ('Local Explanations', [
            'lime_local', 'lime_table',
        ]),
    ],
    'Permutation Importance': [
        ('Feature Importance', [
            'perm_plot',
        ]),
    ],
    'Cox Coefficients': [
        ('Coefficient Views', [
            'cox_hr_forest', 'cox_coef_bar', 'cox_coef_table',
        ]),
    ],
    'AFT Acceleration Factors': [
        ('Coefficient Views', [
            'aft_af_forest', 'aft_coef_bar', 'aft_coef_table',
        ]),
    ],
    'Partial Dependence Plot': [
        ('Plots', [
            'pdp_single', 'pdp_two', 'pdp_grid',
        ]),
    ],
    'ICE': [
        ('Plots', [
            'ice_plot',
        ]),
    ],
}


def _group_plot_ids_by_prefix(
    plot_ids: Sequence[str],
    *,
    prefixes: Sequence[str],
) -> List[str]:
    out: List[str] = []
    for pid in plot_ids:
        for prefix in prefixes:
            if pid == prefix or pid.startswith(prefix + '@') or pid.startswith(prefix + '_'):
                out.append(pid)
                break
    return out


def _survival_horizon_plot_groups(
    method: str,
    configs: Sequence[Tuple[str, str, str, str]],
    *,
    supports_survival_function: bool = True,
) -> List[Tuple[str, List[str]]]:
    """Section layout for methods whose horizon buttons are built dynamically.

    ``supports_survival_function=False`` (no predict_survival_function, e.g. SSVM)
    drops every S(t)-dependent section. SurvSHAP(t) and SurvivalLIME are already
    excluded upstream (interpretability_methods_for_survival_model), so this
    mainly affects PDP/ICE, which keep a risk-score view.
    """
    ids = [entry[3] for entry in configs]
    if method == 'SurvSHAP':
        if not supports_survival_function:
            return []
        # Horizon Summary / Waterfall use a time combo + Show button in the GUI
        # (sentinels below); Mean |SHAP| / lines stay as normal buttons.
        sections = [
            ('Global Explanation', (
                ['__survshap_summary_horizon__', '__survshap_dependence_horizon__']
                + _group_plot_ids_by_prefix(
                    ids, prefixes=('survshap_horizon_heatmap', 'survshap_horizon_lines'),
                )
            )),
            ('Local Explanation', (
                ['__survshap_waterfall_horizon__']
                + _group_plot_ids_by_prefix(ids, prefixes=('survshap_native_lines',))
            )),
        ]
    elif method == 'SurvivalLIME':
        if not supports_survival_function:
            return []
        # Local curves / tables use a time combo + Show button (sentinels below).
        sections = [
            ('Local Cox Surrogate', _group_plot_ids_by_prefix(
                ids, prefixes=('survival_lime_native_bar', 'survival_lime_native_table'),
            )),
            ('Local Survival Plot', ['__survival_lime_local_horizon__']),
            ('Local Tables', ['__survival_lime_table_horizon__']),
        ]
    elif method == 'Partial Dependence Plot':
        sections = [
            ('Single Feature', _group_plot_ids_by_prefix(ids, prefixes=('pdp_single',))),
            ('Multiple Features', _group_plot_ids_by_prefix(
                ids, prefixes=('pdp_two', 'pdp_grid'),
            )),
        ]
        if supports_survival_function:
            sections.append((HORIZON_EVENT_PROB_SECTION, ['__pdp_survival_horizon__']))
    elif method == 'ICE':
        sections = [
            ('Individual Curves', _group_plot_ids_by_prefix(ids, prefixes=('ice_plot',))),
        ]
        if supports_survival_function:
            sections.append((HORIZON_EVENT_PROB_SECTION, ['__ice_survival_horizon__']))
    else:
        return []
    return [(title, pids) for title, pids in sections if pids]


def interpretability_plot_label(
    method: str,
    plot_id: str,
    gui_mode: Optional[str] = None,
    eval_times: Optional[Sequence[float]] = None,
) -> str:
    """Human-readable plot label for popups and exports."""
    for label, _color, _icon, pid in get_plot_configs(method, gui_mode, eval_times=eval_times):
        if pid == plot_id:
            return label
    if plot_id == 'survshap_dependence':
        return f'Dependence (mean over horizons {HORIZON_EVENT_PROB_LABEL})'
    if plot_id == 'survshap_summary_integrated':
        return 'SHAP Summary (mean over horizons)'
    base, days = parse_horizon_plot_id(plot_id)
    if base is not None and days is not None:
        label = horizon_label_days(days)
        if base == 'survshap_summary':
            return f'SHAP Summary ({label})'
        if base == 'survshap_waterfall':
            return f'Waterfall ({label} {HORIZON_EVENT_PROB_LABEL})'
        if base == 'survshap_dependence':
            return f'Dependence (mean over horizons {HORIZON_EVENT_PROB_LABEL})'
        if base == 'survival_lime_local':
            return f'Local {HORIZON_EVENT_PROB_LABEL} at {label}'
        if base == 'survival_lime_table':
            return f'Explanation Table ({label})'
        if base == 'pdp_survival':
            return f'PDP — {HORIZON_EVENT_PROB_LABEL} at {label}'
        if base == 'ice_survival':
            return f'ICE — {HORIZON_EVENT_PROB_LABEL} at {label}'
    return (plot_id or '').replace('_', ' ').title()


def get_interpretability_plot_groups(
    method: str,
    gui_mode: Optional[str] = None,
    eval_times: Optional[Sequence[float]] = None,
    *,
    supports_survival_function: bool = True,
) -> List[Tuple[str, List[str]]]:
    """
    Return ``(section_title, [plot_id, ...])`` for grouped plot buttons.

    Unknown plot_ids from ``get_plot_configs`` are appended under ``Other plots``.
    ``supports_survival_function=False`` drops S(t)-dependent sections (see
    ``_survival_horizon_plot_groups``); pass
    ``survival_model_supports_survshap(model_name)`` for the current model.
    """
    configs = get_plot_configs(method, gui_mode, eval_times=eval_times)
    available = {entry[3] for entry in configs}
    if not available:
        return []

    if gui_mode == 'survival' and method in ('SurvSHAP', 'SurvivalLIME') and not supports_survival_function:
        # Every config entry for these two methods is itself S(t)-dependent
        # (unlike PDP/ICE, which still have a risk-score config); falling
        # through to "Other plots" below would resurface them as plain
        # buttons, so stop here instead. Unreachable in the normal GUI flow
        # once interpretability_methods_for_survival_model excludes these
        # methods for such models; kept as a defense-in-depth guard.
        return []

    if gui_mode == 'survival' and method in (
        'SurvSHAP', 'SurvivalLIME', 'Partial Dependence Plot', 'ICE',
    ):
        sections = _survival_horizon_plot_groups(
            method, configs, supports_survival_function=supports_survival_function,
        )
        grouped = {pid for _t, pids in sections for pid in pids}
        ungrouped = [entry[3] for entry in configs if entry[3] not in grouped]
        if ungrouped:
            sections.append(('Other plots', ungrouped))
        return sections or [('Available plots', [entry[3] for entry in configs])]

    if gui_mode == 'classification' and method == 'SHAP':
        specs = list(_CLASSIFICATION_SHAP_PLOT_GROUP_SPECS)
        grouped = set()
        sections = []
        for title, plot_ids in specs:
            filtered = [pid for pid in plot_ids if pid in available]
            grouped.update(filtered)
            if filtered:
                sections.append((title, filtered))
        ungrouped = [entry[3] for entry in configs if entry[3] not in grouped]
        if ungrouped:
            sections.append(('Other plots', ungrouped))
        return sections or [('Available plots', [entry[3] for entry in configs])]

    if gui_mode == 'regression' and method == 'SHAP':
        specs = list(_REGRESSION_SHAP_PLOT_GROUP_SPECS)
        grouped = set()
        sections = []
        for title, plot_ids in specs:
            filtered = [pid for pid in plot_ids if pid in available]
            grouped.update(filtered)
            if filtered:
                sections.append((title, filtered))
        ungrouped = [entry[3] for entry in configs if entry[3] not in grouped]
        if ungrouped:
            sections.append(('Other plots', ungrouped))
        return sections or [('Available plots', [entry[3] for entry in configs])]

    specs = list(_INTERPRETABILITY_PLOT_GROUP_SPECS.get(method, []))
    grouped: set = set()
    sections: List[Tuple[str, List[str]]] = []

    for title, plot_ids in specs:
        filtered = [pid for pid in plot_ids if pid in available]
        grouped.update(filtered)
        if filtered:
            sections.append((title, filtered))

    ungrouped = [entry[3] for entry in configs if entry[3] not in grouped]
    if ungrouped:
        sections.append(('Other plots', ungrouped))

    if not sections:
        return [('Available plots', [entry[3] for entry in configs])]
    return sections


def create_survival_interpret_object(
    wrapped_model,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame],
    duration_train: pd.Series,
    event_train: pd.Series,
    duration_test: Optional[pd.Series],
    event_test: Optional[pd.Series],
    method: str,
    pipeline_model=None,
    X_pipeline_train: Optional[pd.DataFrame] = None,
    X_pipeline_test: Optional[pd.DataFrame] = None,
    X_display_train: Optional[pd.DataFrame] = None,
    X_display_test: Optional[pd.DataFrame] = None,
    eval_times: Optional[Sequence[float]] = None,
):
    """Build a survival-aware ``Interpret`` instance (risk-score target)."""
    from shared.interpretability.interpretability_session import Interpret

    risk_train = np.asarray(wrapped_model.predict(X_train)).ravel()
    y_test = None
    if X_test is not None:
        risk_test = np.asarray(wrapped_model.predict(X_test)).ravel()
        y_test = pd.Series(risk_test, index=X_test.index)

    interpret = Interpret(
        wrapped_model,
        X_train,
        X_test,
        pd.Series(risk_train, index=X_train.index),
        y_test,
        method=method,
    )
    interpret.is_survival = True
    interpret.gui_mode = 'survival'
    interpret.duration_train = np.asarray(duration_train, dtype=float).ravel()
    interpret.event_train = np.asarray(event_train, dtype=int).ravel()
    if duration_test is not None and event_test is not None:
        interpret.duration_test = np.asarray(duration_test, dtype=float).ravel()
        interpret.event_test = np.asarray(event_test, dtype=int).ravel()
    else:
        interpret.duration_test = None
        interpret.event_test = None
        interpret.explain_split = 'external'
    interpret.pipeline_model = pipeline_model
    interpret.X_pipeline_train = X_pipeline_train
    interpret.X_pipeline_test = X_pipeline_test
    # Pre-scale (post-impute) values for plot labels; explainers keep scaled X_*.
    interpret.X_display_train = X_display_train if X_display_train is not None else X_train
    interpret.X_display_test = X_display_test if X_display_test is not None else X_test
    interpret.expected_value = float(np.mean(risk_train))
    interpret.survival_model_name = (
        get_survival_model_name(pipeline_model)
        if pipeline_model is not None
        else getattr(wrapped_model, 'model_name', None)
    )
    if eval_times is not None:
        interpret.eval_times = resolve_interpret_eval_times(
            explicit_eval_times=eval_times,
            duration_train=interpret.duration_train,
            event_train=interpret.event_train,
            clip_to_followup=True,
        )
    else:
        interpret.eval_times = resolve_interpret_eval_times(
            duration_train=interpret.duration_train,
            event_train=interpret.event_train,
            clip_to_followup=True,
        )
    interpret.explanation_target = SURVIVAL_XAI_EXPLANATION_TARGET
    return interpret


def prepare_survival_interpretability_session(
    pkl_path: str,
    train_path: str,
    test_path: Optional[str] = None,
    method: str = 'SurvSHAP',
    *,
    duration_column: Optional[str] = None,
    event_column: Optional[str] = None,
    eval_times: Optional[Sequence[float]] = None,
    external_path: Optional[str] = None,
    allow_schema_auto_align: bool = False,
):
    """
    Load survival model/data and return an ``Interpret`` object ready for plotting.

    Returns (interpret_obj, feature_names).
    *test_path* may be omitted when explaining an External hold-out after
    train-on-all-data (no internal Test selected-features CSV).
    """
    from shared.interpretability.interpretability_session import ModelHandler

    tables = load_survival_interpretability_tables(
        train_path,
        test_path,
        duration_column=duration_column,
        event_column=event_column,
        external_path=external_path,
        allow_schema_auto_align=allow_schema_auto_align,
    )
    model_handler = ModelHandler(pkl_path)
    model = model_handler.load()
    assert_survival_model_supports_interpretability(model, pkl_path=pkl_path)

    (
        X_pipe_tr, X_pipe_te, X_shap_tr, X_shap_te, X_disp_tr, X_disp_te,
    ) = prepare_survival_interpretability_data(
        model,
        tables['X_train'],
        tables['X_test'],
        pkl_path=pkl_path,
    )

    X_pipe_ext = None
    X_shap_ext = None
    X_disp_ext = None
    X_ext = tables.get('X_external')
    if X_ext is not None:
        X_pipe_ext, _, X_shap_ext, _, X_disp_ext, _ = prepare_survival_interpretability_data(
            model,
            X_ext,
            X_ext.copy(),
            pkl_path=pkl_path,
        )

    smoke = X_pipe_te if X_pipe_te is not None else X_pipe_ext
    if smoke is None:
        smoke = X_pipe_tr
    run_prediction_smoke_test(model, smoke.iloc[:1], pkl_path)

    # Survival GUI does not offer risk-score SHAP / Kernel SHAP / LIME.
    interpret_method = 'lime'

    model_for_interpret = select_estimator_for_interpretability(model)
    feature_columns = list(X_shap_tr.columns)
    wrapped_model = SurvivalExplainableModel(model_for_interpret, reference_columns=feature_columns)

    interpret = create_survival_interpret_object(
        wrapped_model,
        X_shap_tr,
        X_shap_te,
        tables['duration_train'],
        tables['event_train'],
        tables['duration_test'],
        tables['event_test'],
        interpret_method,
        pipeline_model=model,
        X_pipeline_train=X_pipe_tr,
        X_pipeline_test=X_pipe_te,
        X_display_train=X_disp_tr,
        X_display_test=X_disp_te,
        eval_times=eval_times,
    )
    if X_shap_ext is not None:
        interpret.X_external = X_shap_ext
        interpret.X_pipeline_external = X_pipe_ext
        interpret.X_display_external = X_disp_ext if X_disp_ext is not None else X_shap_ext
        interpret.duration_external = np.asarray(tables['duration_external'], dtype=float).ravel()
        interpret.event_external = np.asarray(tables['event_external'], dtype=int).ravel()
        interpret.y_external = pd.Series(
            np.asarray(wrapped_model.predict(X_shap_ext)).ravel(),
            index=X_shap_ext.index,
        )
        if X_shap_te is None:
            interpret.explain_split = 'external'
    return interpret, feature_columns


def compute_survival_permutation_importance(
    model,
    X: pd.DataFrame,
    duration: np.ndarray,
    event: np.ndarray,
    *,
    n_repeats: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, List[str]]:
    """Permutation importance using Harrell C-index on predicted risk."""
    from sklearn.inspection import permutation_importance

    from survival_metrics import harrell_c_index

    duration = np.asarray(duration, dtype=float).ravel()
    event = np.asarray(event, dtype=int).ravel()

    def c_index_scorer(estimator, X_val, _y):
        risk = np.asarray(estimator.predict(X_val)).ravel()
        return harrell_c_index(duration, event, risk)

    result = permutation_importance(
        model,
        X,
        np.zeros(len(X)),
        scoring=c_index_scorer,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    feature_names = list(X.columns) if hasattr(X, 'columns') else [f'f{i}' for i in range(X.shape[1])]
    return result.importances_mean, feature_names


def predict_pipeline_risk(pipeline_model, X_pipeline: pd.DataFrame) -> np.ndarray:
    if pipeline_model is None:
        raise ValueError('Full fitted pipeline is required for pipeline-level risk scores.')
    return np.asarray(pipeline_model.predict(X_pipeline)).ravel()


def _horizon_label_days(time_days: float) -> str:
    try:
        from survival_metrics import _labels_for_times
        labels = _labels_for_times([time_days])
        return labels[0] if labels else f't={int(time_days)}d'
    except Exception:
        return f't={int(time_days)}d'


def horizon_label_days(time_days: float) -> str:
    """Public wrapper for :func:`_horizon_label_days` (e.g. '1y (365d)')."""
    return _horizon_label_days(time_days)


# ---------------------------------------------------------------------------
# Dynamic horizon plot IDs
# Format: ``{base}@{days}`` e.g. ``survival_lime_local@30``, ``survshap_summary@365``
# Legacy ``*_1y`` / ``*_3y`` IDs remain aliases for 365 / 1095 days.
# ---------------------------------------------------------------------------

HORIZON_PLOT_ID_SEP = '@'

MAX_INTERPRET_HORIZON_PLOT_BUTTONS = 5

HORIZON_PLOT_BASES: frozenset = frozenset({
    'survshap_summary',
    'survshap_global_bar',
    'survshap_waterfall',
    'survshap_local_bar',
    'survival_lime_local',
    'survival_lime_table',
    'pdp_survival',
    'ice_survival',
})

# Old fixed-year plot_ids mapped to (base, days)
LEGACY_HORIZON_PLOT_IDS: Dict[str, Tuple[str, float]] = {
    'survshap_summary_1y': ('survshap_summary', 365.0),
    'survshap_summary_3y': ('survshap_summary', 1095.0),
    'survshap_waterfall_1y': ('survshap_waterfall', 365.0),
    'survival_lime_local_1y': ('survival_lime_local', 365.0),
    'survival_lime_local_3y': ('survival_lime_local', 1095.0),
    'survival_lime_table_1y': ('survival_lime_table', 365.0),
    'pdp_survival_1y': ('pdp_survival', 365.0),
    'pdp_survival_3y': ('pdp_survival', 1095.0),
    'ice_survival_1y': ('ice_survival', 365.0),
    'ice_survival_3y': ('ice_survival', 1095.0),
}


def _format_horizon_days_token(days: float) -> str:
    d = float(days)
    if not np.isfinite(d) or d <= 0:
        raise ValueError(f'horizon days must be a positive finite number, got {days!r}')
    if abs(d - round(d)) < 1e-9:
        return str(int(round(d)))
    return f'{d:g}'


def encode_horizon_plot_id(base: str, days: float) -> str:
    """Build ``{base}@{days}`` plot id for a day-valued evaluation horizon."""
    base_s = str(base).strip()
    if not base_s:
        raise ValueError('horizon plot base must be non-empty')
    return f'{base_s}{HORIZON_PLOT_ID_SEP}{_format_horizon_days_token(days)}'


def parse_horizon_plot_id(plot_id: str) -> Tuple[Optional[str], Optional[float]]:
    """
    Parse a horizon plot id into ``(base, days)``.

    Accepts dynamic ``base@days`` ids and legacy ``*_1y`` / ``*_3y`` aliases.
    Returns ``(None, None)`` when *plot_id* is not a known horizon plot.
    """
    if not plot_id:
        return None, None
    pid = str(plot_id).strip()
    legacy = LEGACY_HORIZON_PLOT_IDS.get(pid)
    if legacy is not None:
        return legacy[0], float(legacy[1])

    if HORIZON_PLOT_ID_SEP not in pid:
        return None, None
    base, token = pid.rsplit(HORIZON_PLOT_ID_SEP, 1)
    base = base.strip()
    token = token.strip()
    if not base or not token:
        return None, None
    # Allow unknown bases that look like horizon plots (forward-compatible),
    # but require a parseable positive day token.
    try:
        days = float(token)
    except (TypeError, ValueError):
        return None, None
    if not np.isfinite(days) or days <= 0:
        return None, None
    return base, float(days)


def is_horizon_plot_id(plot_id: str) -> bool:
    """True when *plot_id* encodes (or aliases) a day horizon."""
    base, days = parse_horizon_plot_id(plot_id)
    return base is not None and days is not None


def nearest_horizon_time(
    available_times: Sequence[float],
    target_days: float,
    *,
    tol: float = 1.0,
) -> Optional[float]:
    """
    Match *target_days* to a key in *available_times*.

    Prefer an exact/near match within *tol* days; otherwise the closest value.
    """
    times = [float(t) for t in available_times if np.isfinite(t)]
    if not times:
        return None
    target = float(target_days)
    exact = [t for t in times if abs(t - target) <= float(tol)]
    if exact:
        return min(exact, key=lambda t: abs(t - target))
    return min(times, key=lambda t: abs(t - target))


_SURVSHAP_LINE_PALETTE = [
    '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
    '#1abc9c', '#e84393', '#636e72',
]


def _survshap_feature_color_map(feature_names: Sequence[str]) -> Dict[str, str]:
    """``{feature: color}`` fixed by feature identity (alphabetical), not by its
    importance rank for one instance, so the same feature always gets the same
    line color across different Time-dependent SHAP plots and is comparable."""
    return {
        name: _SURVSHAP_LINE_PALETTE[i % len(_SURVSHAP_LINE_PALETTE)]
        for i, name in enumerate(sorted(set(feature_names)))
    }


def _survshap_instance_title(inst_label: str, idx: int) -> str:
    """'Instance n. N, Sample ID: xxx' from the shared '{sample_id} (instance N)' label."""
    sample_id = (inst_label or '').split(' (instance', 1)[0].strip()
    if sample_id:
        return f'Instance n. {idx + 1}, Sample ID: {sample_id}'
    return f'Instance n. {idx + 1}'


def _format_survshap_feature_value(value: Any) -> str:
    """Compact display of one instance feature value for SurvSHAP(t) legend labels."""
    if value is None:
        return 'NA'
    try:
        if value != value:  # NaN
            return 'NA'
    except Exception:
        pass
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if np.isfinite(fv) and abs(fv - round(fv)) < 1e-9 and abs(fv) < 1e12:
            return str(int(round(fv)))
        return f'{fv:.4g}'
    text = str(value).strip()
    return text if text else 'NA'


def _X_display_for_explain_split(interpret, split=None):
    """
    Pre-scale feature matrix for plot labels (same rows/columns as model-scale explain X).

    Soft-fails to the model-scale explain matrix when display matrices are absent.
    """
    key = 'test'
    try:
        from shared.interpretability.interpretability_session import Interpret
        key = Interpret.normalize_explain_split(
            split if split is not None else getattr(interpret, 'explain_split', 'test'),
        )
    except Exception:
        text = str(split if split is not None else getattr(interpret, 'explain_split', 'test')).strip().lower()
        if text.startswith('train'):
            key = 'train'
        elif text.startswith('external'):
            key = 'external'

    if key == 'train':
        X = getattr(interpret, 'X_display_train', None)
    elif key == 'external':
        X = getattr(interpret, 'X_display_external', None)
    else:
        X = getattr(interpret, 'X_display_test', None)

    if X is not None:
        return X

    getter = getattr(interpret, '_X_for_explain_split', None)
    if callable(getter):
        try:
            return getter(split)
        except Exception:
            pass
    if key == 'train':
        return getattr(interpret, 'X_train', None)
    if key == 'external':
        return getattr(interpret, 'X_external', None)
    return _first_loaded_frame(
        getattr(interpret, 'X_test', None),
        getattr(interpret, 'X_train', None),
    )


def _survshap_line_legend_label(feature_name: str, instance_row) -> str:
    """Legend text ``feature = value`` for native Time-dependent SHAP(t) only."""
    name = str(feature_name)
    if instance_row is None:
        return name
    try:
        if hasattr(instance_row, 'index') and name in instance_row.index:
            raw = instance_row[name]
        elif hasattr(instance_row, 'get'):
            raw = instance_row.get(name)
            if raw is None and name not in getattr(instance_row, 'keys', lambda: ())():
                return name
        else:
            return name
        return f'{name} = {_format_survshap_feature_value(raw)}'
    except Exception:
        return name


def _survshap_on_demand_result(interpret, X_explain: pd.DataFrame, idx: int) -> Dict[str, Any]:
    """SurvSHAP(t) for one patient outside the Compute cache, with Compute's settings:
    the same seeded background (size and rows), time grid and kernel budget, so the
    curve does not depend on whether the patient was sampled."""
    from shared.app.random_seed import SEED

    duration_train = getattr(interpret, 'duration_train', None)
    event_train = getattr(interpret, 'event_train', None)
    mats = _survshap_native_matrices(interpret)
    time_keys = _survshap_sorted_time_keys(mats) if mats is not None else []
    if time_keys:
        eval_times = np.asarray([float(k.replace('t = ', '')) for k in time_keys], dtype=float)
    else:
        eval_times = densify_survshap_eval_times(
            getattr(interpret, 'eval_times', None),
            duration_train=duration_train, event_train=event_train,
        )
    opts = getattr(interpret, 'survshap_compute_options', None) or {}
    n_bg = getattr(interpret, 'survshap_n_train_samples_used', None) or opts.get('n_train_samples') or 100
    model_name = (
        getattr(interpret, 'survival_model_name', None)
        or getattr(getattr(interpret, 'model', None), 'model_name', None)
    )
    n_bg = resolve_survshap_n_train_samples(model_name, int(n_bg))
    key = (tuple(np.round(eval_times, 9)), n_bg, id(interpret.model), id(interpret.X_train))
    cached = getattr(interpret, '_survshap_on_demand_explainer', None)
    if cached is not None and cached[0] == key:
        explainer = cached[1]
    else:
        explainer = build_survival_shap_explainer(
            interpret.model, interpret.X_train, duration_train, event_train, eval_times,
            n_train_samples=n_bg, n_jobs=1, random_state=SEED,
        )
        interpret._survshap_on_demand_explainer = (key, explainer)

    shap_rows, _, _ = explainer._explain_single_isolated(
        X_explain.iloc[idx].values, X_explain.columns, X_explain.index[idx],
    )
    time_cols = sorted(
        [c for c in shap_rows if str(c).startswith('t = ')],
        key=lambda c: float(str(c).replace('t = ', '')),
    )
    # Same S(t) to event-risk sign flip as the cached rows.
    shap_matrix = -np.asarray([shap_rows[c] for c in time_cols], dtype=float).T
    return {
        'timestamps': np.asarray([float(str(c).replace('t = ', '')) for c in time_cols], dtype=float),
        'feature_names': [str(f) for f in explainer.features],
        'shap_values': shap_matrix,
        'function_type': 'sf',
        'from_cache': False,
    }


def _generate_survshap_native_plot(
    plot_id: str,
    interpret,
    fig,
    instance_index: int,
    instance_label: Optional[str],
    style_state=None,
    instance_split: Optional[str] = None,
) -> None:
    """Render SurvSHAP(t) for one instance: from the Compute cache when that
    patient was explained, otherwise computed on demand on the full split."""
    import matplotlib.pyplot as plt
    from shared.interpretability.interpretability_plot_style import (
        embed_figure_image_preserving_aspect,
        interpretability_display_figsize,
    )
    fig_w, fig_h = interpretability_display_figsize('survshap_native_lines', max_features=8)
    native_fig = plt.figure(figsize=(fig_w, fig_h))
    ax = native_fig.add_subplot(111)
    idx = int(instance_index)
    inst_label = instance_label or f'instance {idx + 1}'
    X_explain = _survshap_split_frame(interpret, instance_split)
    # Cached row of this patient when global Compute explained them.
    position = None
    if _survshap_native_matrices(interpret) is not None:
        position = survshap_sample_position(interpret, idx, instance_split)
    result = (
        _survshap_cached_patient_native_result(interpret, position)
        if position is not None else None
    )
    fallback_reason = None
    if result is None:
        duration_train = getattr(interpret, 'duration_train', None)
        event_train = getattr(interpret, 'event_train', None)
        if duration_train is None or event_train is None:
            fallback_reason = 'training duration/event data unavailable'
        elif X_explain is None:
            fallback_reason = 'no explain split selected-features data loaded'
        else:
            try:
                result = _survshap_on_demand_result(
                    interpret, X_explain, max(0, min(idx, len(X_explain) - 1)),
                )
            except Exception:
                # Older direct survshap path if the Compute-style explainer fails.
                try:
                    result = run_survshap_native_explainer(
                        interpret.model,
                        interpret.X_train,
                        X_explain,
                        duration_train,
                        event_train,
                        instance_index=idx,
                    )
                except Exception as exc2:
                    fallback_reason = str(exc2)

    if result is None:
        _generate_survshap_native_fallback(
            plot_id, interpret, ax, idx, inst_label, fallback_reason, style_state,
        )
        embed_figure_image_preserving_aspect(
            native_fig, fig, _survshap_instance_title(inst_label, idx),
        )
        return

    from scipy.integrate import trapezoid
    from shared.interpretability.interpretability_plot_style import interpret_font_sizes, interpret_style_kwargs

    fonts = interpret_font_sizes(interpret_style_kwargs(style_state).get('font_size'))

    timestamps = result['timestamps']
    feature_names = result['feature_names']
    shap_values = result['shap_values']
    importance = trapezoid(np.abs(shap_values), timestamps, axis=1)
    cache_note = 'from Compute cache' if result.get('from_cache') else 'computed on demand'

    top_n = min(8, len(feature_names))
    top_idx = np.argsort(importance)[::-1][:top_n]
    instance_row = None
    try:
        X_display = _survshap_display_frame(interpret) if position is not None else None
        if X_display is not None and len(X_display) > position:
            instance_row = X_display.iloc[position]
        else:
            X_display = _X_display_for_explain_split(interpret)
            if X_display is not None and len(X_display) > idx:
                instance_row = X_display.iloc[idx]
            elif X_explain is not None and len(X_explain) > idx:
                instance_row = X_explain.iloc[idx]
    except Exception:
        instance_row = None
    feature_colors = _survshap_feature_color_map(feature_names)
    for i in top_idx:
        ax.plot(
            timestamps, shap_values[i],
            label=_survshap_line_legend_label(feature_names[i], instance_row),
            color=feature_colors[feature_names[i]],
            linewidth=2,
        )
    ax.axhline(0.0, color='#636e72', linewidth=0.8)
    ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
    ax.set_ylabel(
        f"SurvSHAP(t) — impact on "
        f"{HORIZON_EVENT_PROB_LABEL if result['function_type'] in ('sf', '1-sf') else 'H(t)'}"
    )
    ax.set_title(
        f'{_survshap_instance_title(inst_label, idx)} ({cache_note})',
        fontsize=fonts['title'], fontweight='bold',
    )
    ax.legend(fontsize=fonts['tick'], loc='best')
    embed_figure_image_preserving_aspect(
        native_fig, fig, _survshap_instance_title(inst_label, idx),
    )


def _generate_survshap_native_fallback(
    plot_id: str, interpret, ax, idx: int, inst_label: str, reason: Optional[str],
    style_state=None,
) -> None:
    """Fallback: per-instance Kernel-SHAP-on-1−S(t) approximation at fixed horizons."""
    import shap
    from shared.interpretability.interpretability_plot_style import interpret_font_sizes, interpret_style_kwargs

    fonts = interpret_font_sizes(interpret_style_kwargs(style_state).get('font_size'))

    times = getattr(interpret, 'eval_times', None)
    if times is None or len(np.asarray(times).ravel()) == 0:
        times = default_survival_eval_times()
    else:
        times = np.asarray(times, dtype=float).ravel()
    X_train = interpret.X_train
    X_explain = None
    try:
        X_explain = interpret._X_for_explain_split()
    except Exception:
        X_explain = getattr(interpret, 'X_external', None)
        if X_explain is None:
            X_explain = getattr(interpret, 'X_test', None)
        if X_explain is None:
            X_explain = X_train
    if X_explain is None:
        ax.text(
            0.5, 0.5,
            'SurvSHAP error:\nNo selected-features data is loaded for the explain split.',
            ha='center', va='center', transform=ax.transAxes,
        )
        return
    feature_names = list(X_train.columns)
    bg = shap.sample(X_train, min(40, len(X_train)))
    row = X_explain.iloc[[idx]]

    signed = np.zeros((len(feature_names), len(times)), dtype=float)
    try:
        for j, t in enumerate(times):
            horizon = float(t)

            def predict_event(X, _h=horizon):
                return interpret.model.predict_event_at(X, _h)

            explainer = shap.KernelExplainer(predict_event, bg)
            explanation = explain_with_capped_kernel_shap(explainer, row)
            signed[:, j] = np.asarray(explanation.values, dtype=float).reshape(-1)
    except Exception as exc:
        ax.text(0.5, 0.5, f'SurvSHAP error:\n{exc}', ha='center', va='center', transform=ax.transAxes)
        return

    note = ''
    if reason:
        short = reason if len(reason) <= 120 else reason[:117] + '...'
        note = f' (approximation fallback — SurvSHAP(t) unavailable: {short})'
    else:
        note = ' (approximation fallback)'
    # Trapezoidal ∫|SHAP|dt (Eq. 9 in the SurvSHAP(t) paper) picks which
    # features are "top" for the line plot below.
    if len(times) > 1:
        from scipy.integrate import trapezoid
        importance = trapezoid(np.abs(signed), times, axis=1)
    else:
        importance = np.abs(signed).mean(axis=1)

    top_n = min(8, len(feature_names))
    top_idx = np.argsort(importance)[::-1][:top_n]
    instance_row = None
    try:
        X_display = _X_display_for_explain_split(interpret)
        if X_display is not None:
            instance_row = X_display.iloc[idx]
        else:
            instance_row = X_explain.iloc[idx]
    except Exception:
        instance_row = None
    feature_colors = _survshap_feature_color_map(feature_names)
    for i in top_idx:
        ax.plot(
            times, signed[i],
            label=_survshap_line_legend_label(feature_names[i], instance_row),
            color=feature_colors[feature_names[i]],
            linewidth=2, marker='o',
        )
    ax.axhline(0.0, color='#636e72', linewidth=0.8)
    ax.set_xlabel(SURVIVAL_EVAL_HORIZON_XLABEL)
    ax.set_ylabel(f'SHAP value — impact on {HORIZON_EVENT_PROB_LABEL}')
    ax.set_title(
        f'{_survshap_instance_title(inst_label, idx)}{note}',
        fontsize=fonts['title'], fontweight='bold',
    )
    ax.legend(fontsize=fonts['tick'], loc='best')


def generate_survshap_plot(
    plot_id: str,
    interpret,
    fig,
    style_state=None,
    instance_index: int = 0,
    instance_label: Optional[str] = None,
    instance_split: Optional[str] = None,
) -> None:
    """Render SurvSHAP plots from native SurvSHAP(t) matrices (reference-aligned).

    ``instance_index`` indexes the full ``instance_split`` frame (the patient
    selector); per-patient plots map it to the explained rows by index label.
    """
    if plot_id == 'survshap_native_lines':
        _generate_survshap_native_plot(
            plot_id, interpret, fig, instance_index, instance_label, style_state,
            instance_split=instance_split,
        )
        return

    mats = _survshap_native_matrices(interpret)
    by_horizon = getattr(interpret, 'survshap_by_horizon', None)
    if mats is None and not by_horizon:
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5,
            'SurvSHAP values not computed.\nRe-open the plot after the explainer finishes.',
            ha='center', va='center', transform=ax.transAxes,
        )
        return

    import matplotlib.pyplot as plt
    import shap

    import os
    import sys
    _code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _code_dir not in sys.path:
        sys.path.insert(0, _code_dir)
    from shared.interpretability.interpretability_plot_style import (
        FEATURE_NAME_FONT_SIZE,
        close_stale_matplotlib_figures,
        embed_figure_image_preserving_aspect,
        interpret_font_sizes,
        interpret_style_kwargs,
        shap_plot_title,
        shap_summary_plot_size,
        style_shap_figure,
    )

    style_kw = interpret_style_kwargs(style_state)
    fonts = interpret_font_sizes(style_kw.get('font_size'))

    close_stale_matplotlib_figures()

    def _render_survshap_summary(shv, horizon_label: str, plot_type: str = 'dot') -> None:
        """``plot_type='dot'`` is the signed beeswarm; ``'bar'`` is the global
        mean(|SHAP|) ranking (same values, collapsed across instances and sign)."""
        feature_names = _survshap_feature_names(interpret, by_horizon)
        X_plot = _reorder_columns_to_names(
            _survshap_features_for_summary(shv, interpret), feature_names,
        )
        shap.summary_plot(
            shv,
            X_plot,
            feature_names=feature_names,
            plot_type=plot_type,
            show=False,
            plot_size=shap_summary_plot_size(len(feature_names)),
        )
        shap_fig = plt.gcf()
        # "... at time-weighted average" reads oddly (it's not a single time point);
        # only the single-horizon case is phrased as "at {horizon}".
        if plot_type == 'bar':
            xlabel = (
                'Mean |SHAP value| (time-weighted impact on risk)'
                if horizon_label == SURVSHAP_TIME_WEIGHTED_MEAN_LABEL
                else f'Mean |SHAP value| (impact on {HORIZON_EVENT_PROB_LABEL} at {horizon_label})'
            )
            title_prefix = 'SurvSHAP Global Importance'
        else:
            xlabel = (
                'SHAP value (time-weighted impact on risk)'
                if horizon_label == SURVSHAP_TIME_WEIGHTED_MEAN_LABEL
                else f'SHAP value (impact on {HORIZON_EVENT_PROB_LABEL} at {horizon_label})'
            )
            title_prefix = 'SurvSHAP Summary'
        style_shap_figure(
            shap_fig,
            interpret,
            plot_kind='summary',
            display_feature_names=feature_names,
            xlabel_override=xlabel,
            **style_kw,
        )
        embed_figure_image_preserving_aspect(
            shap_fig,
            fig,
            _survshap_title(
                f'{title_prefix} — {horizon_label}',
                interpret,
                shap_plot_title_fn=shap_plot_title,
            ),
        )

    horizon_base, horizon_days = parse_horizon_plot_id(plot_id)
    # Cross-horizon Dependence: mean of per-horizon SurvSHAP(t) (probability scale).
    if (
        plot_id == 'survshap_dependence'
        or horizon_base == 'survshap_dependence'
    ):
        feature_names = _survshap_feature_names(interpret, by_horizon)
        shap_mat = _survshap_aggregated_risk_values(interpret, by_horizon)
        X_plot = _survshap_matrix_feature_frame(interpret, int(np.asarray(shap_mat).shape[0]))
        feature = getattr(interpret, '_survshap_dependence_feature', None)
        if not feature or str(feature) not in feature_names:
            feature = feature_names[0] if feature_names else None
        if feature is None:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5, 'No features available for SurvSHAP Dependence.',
                ha='center', va='center', transform=ax.transAxes,
            )
            return
        interaction = getattr(interpret, '_survshap_dependence_color', 'auto')
        ax = fig.add_subplot(111)
        try:
            from shared.interpretability.interpretability_session import draw_shap_dependence_contribution
        except ImportError:
            from interpretability import draw_shap_dependence_contribution  # type: ignore
        display_name = draw_shap_dependence_contribution(
            shap_mat,
            X_plot,
            feature,
            interaction_index=interaction,
            ax=ax,
            show=False,
        )
        _clear_survshap_dependence_density(ax)
        hide_density = bool((style_state or {}).get('hide_density_bar', False))
        _style_survshap_dependence_like_classic(
            ax, X_plot, display_name, show_density=not hide_density,
        )
        ax.set_title(
            _survshap_title(
                f'SurvSHAP Dependence — {display_name} ({SURVSHAP_TIME_WEIGHTED_MEAN_LABEL})',
                interpret,
                shap_plot_title_fn=shap_plot_title,
            ),
            fontsize=13, fontweight='bold',
        )
        return

    if plot_id in ('survshap_summary_integrated', 'survshap_global_bar_integrated'):
        plot_type = 'bar' if plot_id == 'survshap_global_bar_integrated' else 'dot'
        if mats is not None and _survshap_sorted_time_keys(mats):
            shv = _survshap_make_mean_horizon_explanation(interpret)
            _render_survshap_summary(shv, SURVSHAP_TIME_WEIGHTED_MEAN_LABEL, plot_type=plot_type)
        else:
            shap_mat = _survshap_aggregated_risk_values(interpret, by_horizon)
            _render_survshap_summary(shap_mat, SURVSHAP_TIME_WEIGHTED_MEAN_LABEL, plot_type=plot_type)
        return

    if horizon_base in (
        'survshap_summary', 'survshap_global_bar',
        'survshap_waterfall', 'survshap_local_bar',
    ) and horizon_days is not None:
        shv, matched, _matrix_key = _survshap_resolve_horizon_explanation(
            interpret, float(horizon_days), by_horizon,
        )
        if shv is None or matched is None:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                f'No SurvSHAP values near t={horizon_days:g} d.',
                ha='center', va='center', transform=ax.transAxes,
            )
            return
        label = _horizon_label_days(matched)
        if horizon_base in ('survshap_summary', 'survshap_global_bar'):
            _render_survshap_summary(
                shv, label, plot_type='bar' if horizon_base == 'survshap_global_bar' else 'dot',
            )
            return
        # survshap_waterfall / survshap_local_bar: selected instance, pre-scale values.
        position = survshap_sample_position(interpret, instance_index, instance_split)
        if position is None:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                _survshap_not_explained_message(
                    interpret, instance_label or f'Instance {int(instance_index) + 1}',
                ),
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            return
        row_exp = _survshap_explanation_for_waterfall(shv, interpret, position)
        if horizon_base == 'survshap_local_bar':
            shap.plots.bar(row_exp, show=False)
            plot_kind = 'bar'
            title_prefix = 'SurvSHAP Bar'
        else:
            shap.plots.waterfall(row_exp, show=False)
            plot_kind = 'waterfall'
            title_prefix = 'SurvSHAP Waterfall'
        shap_fig = plt.gcf()
        style_shap_figure(
            shap_fig,
            interpret,
            plot_kind=plot_kind,
            xlabel_override=f'SHAP value (impact on {HORIZON_EVENT_PROB_LABEL} at {label})',
            **style_kw,
        )
        embed_figure_image_preserving_aspect(
            shap_fig,
            fig,
            _survshap_title(
                f'{title_prefix} — {label}',
                interpret,
                shap_plot_title_fn=shap_plot_title,
            ),
        )
        return

    if plot_id == 'survshap_horizon_heatmap':
        if mats is not None:
            time_keys = _survshap_sorted_time_keys(mats)
            times = [float(str(k).replace('t = ', '')) for k in time_keys]
            feature_names = _survshap_feature_names(interpret, by_horizon)
            risk = survshap_matrices_to_risk_arrays(mats, function_type='sf')
            matrix = np.zeros((len(feature_names), len(times)), dtype=float)
            for j, key in enumerate(time_keys):
                vals = np.abs(np.asarray(risk[key], dtype=float))
                matrix[:, j] = vals.mean(axis=0)
        else:
            times = sorted(by_horizon.keys())
            feature_names = _survshap_feature_names(interpret, by_horizon)
            matrix = np.zeros((len(feature_names), len(times)), dtype=float)
            for j, t in enumerate(times):
                vals = np.abs(np.asarray(by_horizon[t].values, dtype=float))
                matrix[:, j] = vals.mean(axis=0)
        fig.clf()
        ax = fig.add_subplot(111)
        im = ax.imshow(matrix, aspect='auto', cmap='Purples')
        # All columns stay in the matrix; only thin out the tick labels shown.
        max_ticks = 8
        step = max(1, -(-len(times) // max_ticks))
        tick_pos = list(range(len(times)))[::step]
        if tick_pos[-1] != len(times) - 1:
            tick_pos.append(len(times) - 1)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(
            [f'{times[i]:.0f}' for i in tick_pos],
            rotation=30, ha='right', fontsize=fonts['tick'],
        )
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels(feature_names, fontsize=fonts['tick'])
        ax.set_title('Mean |SurvSHAP| Heatmap', fontsize=fonts['title'], fontweight='bold', pad=10)
        ax.set_xlabel(SURVIVAL_EVAL_HORIZON_XLABEL, fontsize=fonts['axis'])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.subplots_adjust(left=0.36, right=0.94, top=0.88, bottom=0.14)
        return

    if plot_id == 'survshap_horizon_lines':
        # Mean |SHAP|, not signed mean; else opposing patient effects cancel out.
        if mats is not None:
            time_keys = _survshap_sorted_time_keys(mats)
            times = [float(str(k).replace('t = ', '')) for k in time_keys]
            feature_names = _survshap_feature_names(interpret, by_horizon)
            risk = survshap_matrices_to_risk_arrays(mats, function_type='sf')
            absolute = np.zeros((len(feature_names), len(times)), dtype=float)
            for j, key in enumerate(time_keys):
                vals = np.asarray(risk[key], dtype=float)
                absolute[:, j] = np.abs(vals).mean(axis=0)
        else:
            times = sorted(by_horizon.keys())
            feature_names = _survshap_feature_names(interpret, by_horizon)
            absolute = np.zeros((len(feature_names), len(times)), dtype=float)
            for j, t in enumerate(times):
                vals = np.asarray(by_horizon[t].values, dtype=float)
                absolute[:, j] = np.abs(vals).mean(axis=0)

        top_n = min(8, len(feature_names))
        top_idx = np.argsort(absolute.mean(axis=1))[::-1][:top_n]
        feature_colors = _survshap_feature_color_map(feature_names)

        from shared.interpretability.interpretability_plot_style import interpretability_display_figsize
        fig_w, fig_h = interpretability_display_figsize(
            'survshap_horizon_lines', max_features=top_n, feature_names=feature_names,
        )
        lines_fig = plt.figure(figsize=(fig_w, fig_h))
        ax = lines_fig.add_subplot(111)
        x_labels = [f'{t:.0f}' for t in times]
        x = range(len(times))
        for idx in top_idx:
            ax.plot(
                x, absolute[idx], marker='o', linewidth=1.8,
                color=feature_colors[feature_names[idx]], label=feature_names[idx],
            )
        # All points stay on the line; only thin out the tick labels shown.
        max_ticks = 8
        step = max(1, -(-len(x) // max_ticks))
        tick_pos = list(x)[::step]
        if tick_pos[-1] != x[-1]:
            tick_pos.append(x[-1])
        ax.set_xticks(tick_pos)
        ax.set_xticklabels([x_labels[i] for i in tick_pos], fontsize=fonts['tick'])
        ax.tick_params(axis='y', labelsize=fonts['tick'])
        ax.set_xlabel(SURVIVAL_EVAL_HORIZON_XLABEL, fontsize=fonts['axis'])
        ax.set_ylabel(
            f'Mean |SurvSHAP| (impact on {HORIZON_EVENT_PROB_LABEL})', fontsize=fonts['axis'],
        )
        ax.set_title(f'Top {top_n} Features', fontsize=fonts['title'], fontweight='bold')
        ax.legend(fontsize=fonts['tick'], loc='best', ncol=2)
        ax.grid(alpha=0.25)
        lines_fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.14)
        embed_figure_image_preserving_aspect(
            lines_fig, fig, _survshap_title(
                'Mean |SHAP| vs Time', interpret, shap_plot_title_fn=shap_plot_title,
            ),
        )
        return

    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, f'Unknown SurvSHAP plot: {plot_id}', ha='center', va='center', transform=ax.transAxes)


def generate_survival_lime_plot(
    plot_id: str,
    interpret,
    fig,
    instance_index: int = 0,
    instance_label: Optional[str] = None,
) -> None:
    """Render SurvivalLIME plots (LIME on S(t|x) at a fixed horizon) for one instance."""
    ax = fig.add_subplot(111)
    X_explain = _survival_explain_frame(interpret)
    n_rows = len(X_explain) if X_explain is not None else 0
    idx = max(0, min(int(instance_index), max(n_rows - 1, 0)))
    inst_label = instance_label or f'instance {idx + 1}'

    if X_explain is None:
        ax.text(
            0.5, 0.5,
            'No selected-features data is loaded for SurvivalLIME.\n'
            'Load External (or Test) CSV and Prepare Explainer again.',
            ha='center', va='center', transform=ax.transAxes,
        )
        return

    if plot_id in ('survival_lime_native_bar', 'survival_lime_native_table'):
        _generate_survival_lime_native_plot(plot_id, interpret, ax, idx, inst_label)
        return

    horizon_base, horizon_days = parse_horizon_plot_id(plot_id)
    if horizon_base not in ('survival_lime_local', 'survival_lime_table') or horizon_days is None:
        ax.text(
            0.5, 0.5,
            f'Unknown SurvivalLIME plot: {plot_id}',
            ha='center', va='center', transform=ax.transAxes,
        )
        return

    t = float(horizon_days)
    try:
        explanation, used_t = run_survival_lime_explainer(
            interpret.model,
            interpret.X_train,
            X_explain,
            horizon_time=t,
            instance_index=idx,
        )
    except Exception as exc:
        ax.text(0.5, 0.5, f'SurvivalLIME error:\n{exc}', ha='center', va='center', transform=ax.transAxes)
        return

    label = _horizon_label_days(used_t)
    if horizon_base == 'survival_lime_table':
        ax.axis('off')
        ax.text(
            0.02, 0.98,
            f'SurvivalLIME at {label} ({inst_label})\n\n'
            + '\n'.join(f'{a}: {b:.4f}' for a, b in explanation.as_list()),
            va='top', ha='left', fontsize=10, family='monospace',
        )
        ax.set_title(f'SurvivalLIME table — {HORIZON_EVENT_PROB_LABEL} at {label}', fontsize=13, fontweight='bold')
        return

    exp_list = explanation.as_list()
    features, values = zip(*exp_list)
    y_pos = range(len(features))
    ax.barh(y_pos, values, color='#e84393', alpha=0.85, height=0.52)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.set_xlabel(f'Effect on {HORIZON_EVENT_PROB_LABEL} at {label}')
    ax.set_title(
        f'SurvivalLIME local explanation — {HORIZON_EVENT_PROB_LABEL} at {label} ({inst_label})',
        fontsize=13, fontweight='bold',
    )
    ax.axvline(0.0, color='#636e72', linewidth=0.8)


def _generate_survival_lime_native_plot(plot_id: str, interpret, ax, instance_index: int, inst_label: str) -> None:
    """Render the native (local weighted-Cox) SurvLIME coefficients for one test instance."""
    try:
        from shared.interpretability.interpretability_plot_style import FEATURE_NAME_FONT_SIZE
    except ImportError:
        FEATURE_NAME_FONT_SIZE = 10

    duration_train = getattr(interpret, 'duration_train', None)
    event_train = getattr(interpret, 'event_train', None)
    if duration_train is None or event_train is None:
        ax.text(
            0.5, 0.5,
            'Native SurvLIME requires training duration/event data.',
            ha='center', va='center', transform=ax.transAxes,
        )
        return

    try:
        X_explain = _survival_explain_frame(interpret)
        if X_explain is None:
            raise ValueError(
                'No selected-features data is loaded for SurvLIME. '
                'Load External (or Test) CSV and Prepare Explainer again.'
            )
        b, feature_names = run_survival_lime_native_explainer(
            interpret.model,
            interpret.X_train,
            X_explain,
            duration_train,
            event_train,
            instance_index=instance_index,
        )
    except Exception as exc:
        ax.text(0.5, 0.5, f'Native SurvLIME error:\n{exc}', ha='center', va='center', transform=ax.transAxes)
        return

    order = np.argsort(np.abs(b))[::-1]
    labels = [feature_names[i] for i in order]
    values = [float(b[i]) for i in order]

    if plot_id == 'survival_lime_native_table':
        ax.axis('off')
        rows = '\n'.join(f'{name}: b={val:.4f}  (exp(b)={np.exp(val):.3f})' for name, val in zip(labels, values))
        ax.text(
            0.02, 0.98,
            f'Native SurvLIME — local Cox surrogate ({inst_label})\n'
            f'H_cox(t|x) = H0(t) . exp(b^T x)\n'
            'Local surrogate weights, usually smaller than the model\'s effects;\n'
            'not hazard ratios of the model.\n\n'
            f'{rows}',
            va='top', ha='left', fontsize=10, family='monospace',
        )
        ax.set_title('SurvLIME (native) — local Cox surrogate coefficients', fontsize=13, fontweight='bold')
        return

    y_pos = range(len(labels))
    colors = ['#e74c3c' if v >= 0 else '#3498db' for v in values]
    ax.barh(y_pos, values, color=colors, alpha=0.85, height=0.52)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=FEATURE_NAME_FONT_SIZE)
    ax.set_xlabel('Local Cox surrogate coefficient b  [b>0 \u21d2 higher hazard / shorter survival]')
    ax.set_title(f'SurvLIME (native) — local Cox surrogate ({inst_label})', fontsize=13, fontweight='bold')
    ax.axvline(0.0, color='#636e72', linewidth=0.8)


def generate_survival_risk_plot(plot_id: str, interpret, fig) -> None:
    """Render survival-specific risk/outcome plots into *fig*."""
    ax = fig.add_subplot(111)
    duration_test = getattr(interpret, 'duration_test', None)
    event_test = getattr(interpret, 'event_test', None)

    if plot_id == 'risk_hist_train':
        risk = np.asarray(interpret.y_train).ravel()
        ax.hist(risk, bins=min(30, max(5, len(risk) // 5)), color='#28a745', alpha=0.75, edgecolor='white')
        ax.set_xlabel('Predicted risk score')
        ax.set_ylabel('Count')
        ax.set_title('Training Risk Score Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        return

    if plot_id == 'risk_hist_test':
        risk = np.asarray(interpret.y_test).ravel()
        ax.hist(risk, bins=min(30, max(5, len(risk) // 5)), color='#6c5ce7', alpha=0.75, edgecolor='white')
        ax.set_xlabel('Predicted risk score')
        ax.set_ylabel('Count')
        ax.set_title('Test Risk Score Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        return

    if plot_id == 'risk_comparison':
        train_risk = np.asarray(interpret.y_train).ravel()
        test_risk = np.asarray(interpret.y_test).ravel()
        ax.hist(train_risk, bins=25, alpha=0.55, label='Train', color='#28a745', density=True)
        ax.hist(test_risk, bins=25, alpha=0.55, label='Test', color='#6c5ce7', density=True)
        ax.set_xlabel('Predicted risk score')
        ax.set_ylabel('Density')
        ax.set_title('Train vs Test Risk Score Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        return

    if plot_id == 'risk_vs_duration':
        risk = np.asarray(interpret.y_test).ravel()
        duration = np.asarray(duration_test, dtype=float).ravel()
        colors = np.where(np.asarray(event_test, dtype=int).ravel() == 1, '#e74c3c', '#95a5a6')
        ax.scatter(duration, risk, c=colors, alpha=0.6, s=24, edgecolors='none')
        ax.set_xlabel(SURVIVAL_DURATION_XLABEL)
        ax.set_ylabel('Predicted risk score')
        ax.set_title('Risk Score vs Duration (red = event, gray = censored)', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        return

    if plot_id == 'km_by_risk':
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            ax.text(
                0.5, 0.5,
                'Kaplan–Meier plot requires lifelines.\nInstall: pip install lifelines',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.set_title('KM by Risk Group', fontsize=14, fontweight='bold')
            return

        if interpret.pipeline_model is not None and interpret.X_pipeline_test is not None:
            risk = predict_pipeline_risk(interpret.pipeline_model, interpret.X_pipeline_test)
        else:
            risk = np.asarray(interpret.y_test).ravel()
        duration = np.asarray(duration_test, dtype=float).ravel()
        event = np.asarray(event_test, dtype=int).ravel()
        train_risk = None
        if interpret.pipeline_model is not None and getattr(interpret, 'X_pipeline_train', None) is not None:
            try:
                train_risk = predict_pipeline_risk(
                    interpret.pipeline_model, interpret.X_pipeline_train,
                )
            except Exception:
                train_risk = None
        if train_risk is None and getattr(interpret, 'y_train', None) is not None:
            train_risk = np.asarray(interpret.y_train).ravel()
        if train_risk is not None and np.isfinite(np.asarray(train_risk, dtype=float)).any():
            finite_train = np.asarray(train_risk, dtype=float)
            finite_train = finite_train[np.isfinite(finite_train)]
            median_risk = float(np.median(finite_train))
            cut_label = f'train median {median_risk:.2g}'
        else:
            median_risk = float(np.median(risk))
            cut_label = f'{median_risk:.2g}'
        groups = {
            f'Low risk (<= {cut_label})': risk <= median_risk,
            f'High risk (> {cut_label})': risk > median_risk,
        }
        km_fitters = []
        for label, mask in groups.items():
            if int(np.sum(mask)) < 1:
                continue
            kmf = KaplanMeierFitter()
            kmf.fit(duration[mask], event_observed=event[mask], label=label)
            kmf.plot_survival_function(ax=ax, ci_show=False)
            km_fitters.append(kmf)
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Survival probability')
        ax.set_title('Kaplan–Meier by Predicted Risk Group (test)', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        if km_fitters:
            try:
                from lifelines.plotting import add_at_risk_counts
                add_at_risk_counts(*km_fitters, ax=ax, rows_to_show=['At risk'])
            except Exception:
                pass
        return

    if plot_id == 'c_index_summary':
        from survival_metrics import harrell_c_index

        train_risk = np.asarray(interpret.y_train).ravel()
        test_risk = np.asarray(interpret.y_test).ravel()
        c_train = harrell_c_index(
            getattr(interpret, 'duration_train', duration_test),
            getattr(interpret, 'event_train', event_test),
            train_risk,
        )
        c_test = harrell_c_index(duration_test, event_test, test_risk)
        labels = ['Train C-index', 'Test C-index']
        values = [c_train, c_test]
        bars = ax.bar(labels, values, color=['#28a745', '#6c5ce7'], alpha=0.85)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel('Harrell C-index')
        ax.set_title('Concordance Index on Predicted Risk', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f'{val:.3f}',
                    ha='center',
                    va='bottom',
                    fontsize=11,
                )
        return

    ax.text(0.5, 0.5, f'Unknown survival plot: {plot_id}', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('Survival Plot', fontsize=14, fontweight='bold')


def ensure_survival_estimator_sklearn_fitted(estimator, X_reference: pd.DataFrame) -> None:
    """
    Backfill sklearn fitted attributes on loaded ``SurvivalEstimator`` instances.

    Older .pkl files may lack ``n_features_in_`` even though ``_fitted`` is set.
    """
    if estimator is None or X_reference is None:
        return
    if getattr(estimator, '_fitted', None) is None and not hasattr(estimator, 'n_features_in_'):
        return
    if not hasattr(estimator, 'n_features_in_'):
        estimator.n_features_in_ = int(X_reference.shape[1])
    if not hasattr(estimator, 'feature_names_in_') and hasattr(X_reference, 'columns'):
        estimator.feature_names_in_ = np.asarray(X_reference.columns, dtype=object)


def _cox_coefficient_dataframe_for_interpret(interpret) -> pd.DataFrame:
    """Load Cox β / hazard-ratio table from the fitted pipeline on the interpret session."""
    try:
        from survival_metrics import extract_cox_ph_coefficient_dataframe
    except ImportError:
        from .survival_metrics import extract_cox_ph_coefficient_dataframe

    pipeline = getattr(interpret, 'pipeline_model', None)
    if pipeline is None:
        return pd.DataFrame()
    if get_survival_model_name(pipeline) != 'Cox Proportional Hazards':
        return pd.DataFrame()
    return extract_cox_ph_coefficient_dataframe(pipeline)


def generate_cox_coefficient_plot(plot_id: str, interpret, fig) -> None:
    """Forest plot, coefficient bars, and table for Cox PH (intrinsic interpretability)."""
    import os
    import sys
    _code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _code_dir not in sys.path:
        sys.path.insert(0, _code_dir)
    from shared.interpretability.interpretability_plot_style import FEATURE_NAME_FONT_SIZE

    coef_df = _cox_coefficient_dataframe_for_interpret(interpret)
    ax = fig.add_subplot(111)

    if coef_df.empty:
        ax.text(
            0.5, 0.5,
            'No Cox coefficient table available.\n'
            'Load a fitted Cox PH pipeline (.pkl) from survival search.',
            ha='center', va='center', transform=ax.transAxes, fontsize=11,
        )
        ax.set_title('Cox Coefficients', fontsize=14, fontweight='bold')
        return

    max_features = getattr(interpret, 'max_features', 20)
    plot_df = coef_df.copy()
    plot_df['abs_coef'] = plot_df['coef'].abs()
    plot_df = plot_df.sort_values('abs_coef', ascending=False).head(max_features)
    plot_df = plot_df.sort_values('coef', ascending=True)
    labels = list(plot_df['covariate'])

    if plot_id == 'cox_coef_table':
        ax.axis('off')
        lines = ['Covariate | β | HR', '-' * 42]
        for _, row in plot_df.sort_values('abs_coef', ascending=False).iterrows():
            name = str(row['covariate'])
            beta = row.get('coef', np.nan)
            hr = row.get('hazard_ratio', np.nan)
            beta_s = f'{beta:+.4f}' if pd.notna(beta) else '—'
            hr_s = f'{hr:.3f}' if pd.notna(hr) else '—'
            lines.append(f'{name:<24} {beta_s:>9} {hr_s:>8}')
        ax.text(
            0.02, 0.98, '\n'.join(lines),
            va='top', ha='left', fontsize=9, family='monospace', transform=ax.transAxes,
        )
        ax.set_title('Cox PH — Coefficient Summary', fontsize=14, fontweight='bold', pad=12)
        return

    y_pos = np.arange(len(plot_df))

    if plot_id == 'cox_hr_forest':
        for i, (_, row) in enumerate(plot_df.iterrows()):
            hr = float(row['hazard_ratio'])
            lo = float(row['hr_lower_95']) if pd.notna(row.get('hr_lower_95')) else hr
            hi = float(row['hr_upper_95']) if pd.notna(row.get('hr_upper_95')) else hr
            color = '#e74c3c' if hr >= 1.0 else '#3498db'
            ax.plot([lo, hi], [i, i], color='#636e72', linewidth=1.4, zorder=1)
            ax.plot(hr, i, 'o', color=color, markersize=7, zorder=2)
        ax.axvline(1.0, color='#636e72', linestyle='--', linewidth=0.9, zorder=0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=FEATURE_NAME_FONT_SIZE)
        ax.set_xlabel('Hazard ratio (exp(β)) with 95% CI')
        ax.set_title('Cox PH — Hazard Ratio Forest Plot', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        fig.subplots_adjust(left=0.38, right=0.96, top=0.92, bottom=0.12)
        return

    if plot_id == 'cox_coef_bar':
        coef = plot_df['coef'].astype(float).values
        colors = np.where(coef >= 0, '#e74c3c', '#3498db')
        ax.barh(y_pos, coef, color=colors, alpha=0.85, height=0.52)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=FEATURE_NAME_FONT_SIZE)
        ax.axvline(0.0, color='#636e72', linewidth=0.9)
        ax.set_xlabel('Coefficient (β) — log hazard scale')
        ax.set_title('Cox PH — Coefficient Bar Plot', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        fig.subplots_adjust(left=0.38, right=0.96, top=0.92, bottom=0.12)
        return

    ax.text(0.5, 0.5, f'Unknown Cox plot: {plot_id}', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('Cox Coefficients', fontsize=14, fontweight='bold')


def _aft_coefficient_dataframe_for_interpret(interpret) -> Tuple[pd.DataFrame, str]:
    """Load AFT time-scale coefficients / acceleration factors from the fitted pipeline."""
    try:
        from survival_metrics import LIFELINES_AFT_MODEL_NAMES, extract_aft_lambda_coefficient_dataframe
    except ImportError:
        from .survival_metrics import LIFELINES_AFT_MODEL_NAMES, extract_aft_lambda_coefficient_dataframe

    pipeline = getattr(interpret, 'pipeline_model', None)
    if pipeline is None:
        return pd.DataFrame(), ''
    model_name = get_survival_model_name(pipeline) or ''
    if model_name not in LIFELINES_AFT_MODEL_NAMES:
        return pd.DataFrame(), model_name
    return extract_aft_lambda_coefficient_dataframe(pipeline, model_name), model_name


def generate_aft_acceleration_plot(plot_id: str, interpret, fig) -> None:
    """Forest plot, coefficient bars, and table for lifelines AFT (acceleration factors)."""
    import os
    import sys
    _code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _code_dir not in sys.path:
        sys.path.insert(0, _code_dir)
    from shared.interpretability.interpretability_plot_style import FEATURE_NAME_FONT_SIZE

    coef_df, model_name = _aft_coefficient_dataframe_for_interpret(interpret)
    model_label = model_name or getattr(interpret, 'survival_model_name', None) or 'AFT'
    ax = fig.add_subplot(111)

    if coef_df.empty:
        ax.text(
            0.5, 0.5,
            f'No AFT coefficient table available for {model_label}.\n'
            'Load a fitted Weibull / Log-Normal / Log-Logistic AFT .pkl from survival search.',
            ha='center', va='center', transform=ax.transAxes, fontsize=11,
        )
        ax.set_title('AFT Acceleration Factors', fontsize=14, fontweight='bold')
        return

    max_features = getattr(interpret, 'max_features', 20)
    plot_df = coef_df.copy()
    plot_df['abs_coef'] = plot_df['coef'].abs()
    plot_df = plot_df.sort_values('abs_coef', ascending=False).head(max_features)
    plot_df = plot_df.sort_values('coef', ascending=True)
    labels = list(plot_df['covariate'])

    if plot_id == 'aft_coef_table':
        ax.axis('off')
        lines = ['Covariate | β | AF', '-' * 42]
        for _, row in plot_df.sort_values('abs_coef', ascending=False).iterrows():
            name = str(row['covariate'])
            beta = row.get('coef', np.nan)
            af = row.get('acceleration_factor', np.nan)
            beta_s = f'{beta:+.4f}' if pd.notna(beta) else '—'
            af_s = f'{af:.3f}' if pd.notna(af) else '—'
            lines.append(f'{name:<24} {beta_s:>9} {af_s:>8}')
        ax.text(
            0.02, 0.98, '\n'.join(lines),
            va='top', ha='left', fontsize=9, family='monospace', transform=ax.transAxes,
        )
        ax.set_title(f'{model_label} — Coefficient Summary (time-scale block)', fontsize=14, fontweight='bold', pad=12)
        return

    y_pos = np.arange(len(plot_df))

    if plot_id == 'aft_af_forest':
        for i, (_, row) in enumerate(plot_df.iterrows()):
            af = float(row['acceleration_factor'])
            lo = float(row['af_lower_95']) if pd.notna(row.get('af_lower_95')) else af
            hi = float(row['af_upper_95']) if pd.notna(row.get('af_upper_95')) else af
            # AF > 1: time is stretched (longer/protective); AF < 1: time is compressed (shorter survival)
            color = '#3498db' if af >= 1.0 else '#e74c3c'
            ax.plot([lo, hi], [i, i], color='#636e72', linewidth=1.4, zorder=1)
            ax.plot(af, i, 'o', color=color, markersize=7, zorder=2)
        ax.axvline(1.0, color='#636e72', linestyle='--', linewidth=0.9, zorder=0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=FEATURE_NAME_FONT_SIZE)
        ax.set_xlabel('Acceleration factor (exp(β)) with 95% CI  [AF>1 ⇒ longer survival]')
        ax.set_title(f'{model_label} — Acceleration Factor Forest Plot', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        fig.subplots_adjust(left=0.38, right=0.96, top=0.92, bottom=0.12)
        return

    if plot_id == 'aft_coef_bar':
        coef = plot_df['coef'].astype(float).values
        # β > 0 means AF = exp(β) > 1 (time stretched, longer/protective); β < 0 means shorter survival
        colors = np.where(coef >= 0, '#3498db', '#e74c3c')
        ax.barh(y_pos, coef, color=colors, alpha=0.85, height=0.52)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=FEATURE_NAME_FONT_SIZE)
        ax.axvline(0.0, color='#636e72', linewidth=0.9)
        ax.set_xlabel('Coefficient (β) — log-time scale  [β>0 ⇒ longer survival]')
        ax.set_title(f'{model_label} — Coefficient Bar Plot', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        fig.subplots_adjust(left=0.38, right=0.96, top=0.92, bottom=0.12)
        return

    ax.text(0.5, 0.5, f'Unknown AFT plot: {plot_id}', ha='center', va='center', transform=ax.transAxes)
    ax.set_title('AFT Acceleration Factors', fontsize=14, fontweight='bold')
