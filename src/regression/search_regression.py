# -*- coding: utf-8 -*-
"""
Regression hyperparameter search engine for QuadML.

Every combination of imputation, scaling, feature selection, and regressor is
built into a sklearn Pipeline, tuned with GridSearchCV or RandomizedSearchCV
(``neg_mean_squared_error``), and evaluated on train / test / optional external
splits. GUI entry: ``main_search``, which constructs ``SearchMethod`` (the search
runs during ``__init__``) and merges outputs into ``Final_Results.csv``.

``SearchMethod`` loads ``final_file.csv``, splits train/test, optionally remaps
external target codes via ``class_label_map.json``, optionally filters correlated
features on train, and parallelizes combinations with adaptive throttling.

Per combination it writes metrics JSON, combo_results, ``.pkl`` pipelines,
selected-feature CSVs, feature importance when available, and
``*_plot_cache.npz`` (``y_true``/``y_pred``). Diagnostic PNGs only when
``selected_plots`` opts in; heatmaps are rebuilt by Visualization. Run settings go
to ``regression_run_config.json``; failures to ``Failed_Combinations.csv``
(abort above 85%).

Pipeline order: optional outlier cleaning and correlation filter, imputation,
scaling, feature selection, dimensionality reduction, regressor.
"""
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')
try:
    import matplotlib
    matplotlib.use('Agg')
except Exception:
    pass

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, ShuffleSplit, KFold, LeaveOneOut
from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_METHOD_GRID, SEARCH_METHOD_RANDOM, normalize_search_method,
    CV_METHOD_SHUFFLE_SPLIT, CV_METHOD_K_FOLD, CV_METHOD_LEAVE_ONE_OUT, normalize_cv_method,
    SHUFFLE_SPLIT_TEST_SIZE,
    DEFAULT_RANDOM_SEARCH_N_ITER, resolve_random_search_n_iter,
    coerce_random_search_n_iter,
    DEFAULT_SEARCH_BUDGET_PROFILE, normalize_search_budget_profile,
    apply_search_budget_to_param_grid,
    pin_user_params_in_search_space,
)
from shared.results.bootstrap_ci import (
    DEFAULT_BOOTSTRAP_CI,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    compact_ci_columns_from_low_high,
    normalize_bootstrap_iterations,
    percentile_ci_from_replicates,
)
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    median_absolute_error,
    r2_score,
)
import json
import numpy as np
import pandas as pd
# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.pipeline.feature_selector import (
    FeatureSelector,
    FEATURE_COUNT_PARAM_KEY,
    FEATURE_SELECTION_METHOD_NONE,
    FEATURE_SELECTION_UI_STRIP_KEYS,
    merge_feature_selection_params,
    SELECTED_FEATURES_COLUMN,
    log_selected_features,
    raise_if_boruta_failed_in_cv,
    reraise_boruta_failure,
)
from shared.pipeline.imputation import imputation
from shared.results.run_config_report import SEARCH_CANDIDATES_COLUMN, search_candidates_evaluated
from shared.pipeline.scaling import make_scaling
from shared.app.random_seed import SEED
from regression.regressors import (
    Regressors,
    REGRESSION_IMPUTATION_RANDOM_DISTRIBUTIONS,
    SVR_MODEL_NAME,
    SVR_VARIANT_COLUMN,
    build_svr,
    svr_param_distributions,
    svr_param_grid,
    svr_variant_for_training_size,
    apply_search_budget_to_param_distributions,
    is_distributional_search_space,
    summarize_param_distributions,
)
try:
    from .regression_config import (
        FEATURE_PIPELINE_METHOD_NONE,
        REGRESSION_DIM_REDUCTION_METHODS,
        REGRESSION_FEATURE_SELECTION_METHODS,
        filter_regression_dim_reduction_algorithms,
        filter_regression_feature_selection_algorithms,
        format_feature_pipeline,
        split_legacy_mixed_feature_algorithms,
    )
except ImportError:
    from regression_config import (
        FEATURE_PIPELINE_METHOD_NONE,
        REGRESSION_DIM_REDUCTION_METHODS,
        REGRESSION_FEATURE_SELECTION_METHODS,
        filter_regression_dim_reduction_algorithms,
        filter_regression_feature_selection_algorithms,
        format_feature_pipeline,
        split_legacy_mixed_feature_algorithms,
    )
from shared.results.abbreviations import (
    pipeline_pkl_save_path,
    pipeline_row_from_search_combo,
    safe_pipeline_filename_stem,
    combine_imputation_method_strategy,
)
from shared.search.search_failures import (
    EXCEPTION_TYPE_COLUMN,
    FAILURE_REASON_COLUMN,
    STAGE_COLUMN,
    failure_fields_from_result,
    is_combo_failure_payload,
)
from shared.search.parallel_config import (
    joblib_parallel_kwargs,
    log_parallel_mode_once,
    run_combinations_with_adaptive_throttle,
    shutdown_parallel_workers,
    sklearn_search_backend,
    bootstrap_n_jobs,
    clamp_parallel_jobs_to_combinations,
)
from regression.regression_plots import RegressionPlots
from regression.regression_results_format import (
    format_best_parameters,
    normalize_regression_results_dataframe,
)
import logging
import time
from joblib import dump, Parallel, delayed
from loguru import logger
from typing import Any, Dict, List, Optional, Tuple
from classification.classification_split import (
    MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE,
    has_internal_test_split as split_has_internal_test,
    resolve_split_percentages,
    train_on_all_data_enabled,
)


# Heatmaps rebuild from Final_Results.csv in Visualization.
# 'Metrics Comparison' is a legacy selected_plots name (chart removed); skip at search time.
REGRESSION_CSV_REBUILDABLE_PLOT_TYPES = frozenset({
    'Heatmaps of Results',
    'Metrics Comparison',
})

REGRESSION_RUN_CONFIG_FILENAME = 'regression_run_config.json'


def resolve_regression_fs_dr_algorithms(
    feature_selection_algorithms,
    dimensionality_reduction_algorithms=None,
):
    """
    Build FS and DR lists for the combinatorial search.

    When ``dimensionality_reduction_algorithms`` is None (GUI), DR
    methods still present in the mixed FS list are moved to the DR list so
    search becomes sequential FS x DR instead of alternatives.
    """
    if dimensionality_reduction_algorithms is None:
        fs_list, dr_list = split_legacy_mixed_feature_algorithms(
            feature_selection_algorithms,
        )
    else:
        fs_raw = []
        for method, params in (feature_selection_algorithms or []):
            name = str(method)
            if (
                name in REGRESSION_DIM_REDUCTION_METHODS
                and name != FEATURE_PIPELINE_METHOD_NONE
            ):
                continue
            fs_raw.append((name, dict(params or {})))
        fs_list = filter_regression_feature_selection_algorithms(fs_raw)
        dr_list = filter_regression_dim_reduction_algorithms(
            dimensionality_reduction_algorithms,
        )

    if not fs_list:
        fs_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    if not dr_list:
        dr_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    return fs_list, dr_list


def build_regression_run_config(search: Any) -> Dict[str, Any]:
    """
    Build the run-level settings dict saved as ``regression_run_config.json``.

    Covers search/CV, splits, target, parallelism, bootstrap CI, plots, cleaning,
    correlation filter, and summarized method catalogs (with backend param grids).
    Written once per search beside ``Final_Results.csv`` so the run config can be
    read without every combo JSON.
    """
    from shared.results.environment_manifest import build_environment_manifest
    from shared.data.external_columns import read_external_alignment
    from shared.results.run_config_report import (
        attach_searched_spaces,
        resolve_cleaning_detail,
        input_feature_fields,
        search_budget_fields,
        summarize_feature_selection_methods,
        summarize_pipeline_catalogs,
    )
    from regression.regressors import format_distribution_for_display

    cleaning_detail = resolve_cleaning_detail(search)
    reg_obj = getattr(search, 'regressor_obj', None)
    backend_grids = getattr(reg_obj, 'param_grids', None) if reg_obj is not None else None
    fs_algorithms, dr_algorithms = resolve_regression_fs_dr_algorithms(
        search.feature_selection_algorithms,
        getattr(search, 'dimensionality_reduction_algorithms', None),
    )
    pipeline = summarize_pipeline_catalogs(
        imputation_methods=search.imputation_methods,
        scaling_methods=search.scaling_methods,
        feature_selection_algorithms=fs_algorithms,
        regressors_to_use=search.regressors_to_use,
        backend_regressor_param_grids=backend_grids,
    )
    attach_searched_spaces(search, pipeline, 'regressors', format_distribution_for_display)
    payload: Dict[str, Any] = {
        'schema_version': 3,
        'mode': 'regression',
        'environment': build_environment_manifest(),
        'external_column_alignment': read_external_alignment(search.output_folder),
        'data_cleaning': cleaning_detail,
        'cleaning_method': cleaning_detail.get('method', search.cleaning_method),
        'search_method': search.method,
        **search_budget_fields(search),
        **input_feature_fields(search),
        'output_folder': search.output_folder,
        'train_pct': search.train_pct,
        'test_pct': search.test_pct,
        'train_on_all_data': bool(getattr(search, 'train_on_all_data', False)),
        'target_column': search.target_column,
        'cv_splits': search.cv_splits,
        'cv_method': search.cv_method,
        'user_cv_method': getattr(search, 'user_cv_method', search.cv_method),
        'selected_plots': list(getattr(search, 'selected_plots', None) or []),
        'n_jobs_outer': getattr(search, 'n_jobs_outer', None),
        'n_jobs_inner': getattr(search, 'n_jobs_inner', None),
        'bootstrap_ci': bool(getattr(search, 'bootstrap_ci', DEFAULT_BOOTSTRAP_CI)),
        'bootstrap_iterations': int(
            getattr(search, 'bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS)
            or DEFAULT_BOOTSTRAP_ITERATIONS
        ),
        'imputation': pipeline['imputation'],
        'scaling': pipeline['scaling'],
        'feature_selection': pipeline['feature_selection'],
        'dimensionality_reduction': summarize_feature_selection_methods(dr_algorithms),
        'regressors': pipeline['regressors'],
    }
    if getattr(search, 'correlation_analysis', False):
        payload['correlation_analysis'] = {
            'status': 'Activated',
            'method': getattr(search, 'correlation_method', None),
            'threshold': getattr(search, 'correlation_threshold', None),
            'fitted_inside_cv': True,
        }
    else:
        payload['correlation_analysis'] = 'Not Activated'
    return payload


def write_regression_run_config(output_folder: str, payload: Dict[str, Any]) -> Optional[str]:
    """
    Persist run-level regression search config once (not per combo JSON).

    Writes ``regression_run_config.json`` beside ``Final_Results.csv`` so
    Results/Visualization can reconstruct the run configuration without reading
    every pipeline combo JSON. Uses ``to_json_serializable`` to handle nested
    dicts and complex objects. Logs an error if the file cannot be written.
    """
    if not output_folder:
        return None
    path = os.path.join(output_folder, REGRESSION_RUN_CONFIG_FILENAME)
    try:
        os.makedirs(output_folder, exist_ok=True)
        from shared.results.results_format import to_json_serializable
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(to_json_serializable(payload), handle, indent=2)
        return path
    except OSError as exc:
        logger.warning(f'Could not write regression run config: {exc}')
        return None


# Diagnostic plots (PNG + NPZ). Opt-in via selected_plots; empty list skips them.
REGRESSION_SEARCH_SAVED_PLOT_TYPES = frozenset({
    'Residuals vs Predicted',
    'Residual Distribution',
    'Q-Q Plot of Residuals',
    'Absolute Error Distribution',
})
REGRESSION_FAILED_COMBINATIONS_FILENAME = 'Failed_Combinations.csv'
REGRESSION_FAILED_COMBINATIONS_ABORT_THRESHOLD = 0.85

# Best-params dicts can hold estimator objects (e.g. AdaBoost base trees); keep them
# on disk (JSON) and out of Parallel gather payloads.
_REGRESSION_IPC_EXCLUDE_KEYS = frozenset({
    'Best parameters',
    'Best parameters Train',
    'Best parameters Test',
    'Best parameters External',
})


def slim_regression_result_for_ipc(result: Optional[Dict]) -> Optional[Dict]:
    """Drop heavy / non-scalar fields before pickling combination results back to parent.

    When Parallel workers return results to the parent process, they ship full
    metric JSONs (including curve/matrix arrays). This drops any heavy fields
    (e.g. ``y_true``/``y_pred`` arrays, ROC/PR curves) to reduce IPC size.
    Returns ``result`` unchanged when empty/None.
    """
    if result is None:
        return None
    if not result:
        return {}
    return {
        key: value
        for key, value in result.items()
        if key not in _REGRESSION_IPC_EXCLUDE_KEYS
    }


def build_slim_plot_ipc_payload(
    *,
    reg_key: str,
    reg_name: str,
    output_folder: str,
    plots_written: bool,
    external_csv_res: Optional[Dict] = None,
    external_res: Optional[Dict] = None,
) -> Dict:
    """Lightweight plot/meta payload for Parallel gather (no y_true/y_pred or feature frames)."""
    return {
        'reg_key': reg_key,
        'reg_name': reg_name,
        'output_folder': output_folder,
        'plots_written': bool(plots_written),
        'external_csv_res': slim_regression_result_for_ipc(external_csv_res),
        'external_res': slim_regression_result_for_ipc(external_res),
    }


def fitted_pipeline(estimator):
    """Return the fitted sklearn pipeline (unwrap Grid/Random search).

    When a model is fitted with GridSearchCV or RandomizedSearchCV, the best
    estimator is stored in ``best_estimator_``. This function returns that
    estimator, or the original estimator if it was not fit with a search.
    """
    return getattr(estimator, 'best_estimator_', estimator)


def regressor_feature_importance_scores(model) -> Optional[np.ndarray]:
    """
    Per-selected-feature importance vector for ranking, or None if unavailable.

    - Tree / ensemble models: ``feature_importances_``
    - Linear models (Linear / Ridge / Lasso / Elastic Net / linear SVR): mean |coef_|
    - KNN and non-linear SVR / MLP: neither usable attribute, so None
    """
    if model is None:
        return None
    if hasattr(model, 'feature_importances_'):
        scores = np.asarray(model.feature_importances_, dtype=float).ravel()
        return scores if scores.size else None
    coef = getattr(model, 'coef_', None)
    if coef is None:
        return None
    arr = np.asarray(coef, dtype=float)
    if arr.size == 0:
        return None
    # Single-target: (n_features,) or (1, n_features); multi-output: (n_targets, n_features)
    if arr.ndim == 1:
        return np.abs(arr)
    return np.mean(np.abs(arr), axis=0)


def write_regressor_feature_importance_txt(
    estimator,
    selected_features: list,
    output_folder: str,
    export_stem: str,
    *,
    model_step: str = 'regressor',
    top_k: int = 100,
) -> Optional[str]:
    """
    Write model feature-importance ranking once per pipeline combo.

    Importance comes from the fitted regressor on selected features (identical for
    train/test/external), so a single ``{export_stem}_important_features.txt`` is enough.
    Returns the path written, or None if the model has no usable importance scores.
    """
    pipe = fitted_pipeline(estimator)
    model = pipe.named_steps.get(model_step)
    importance_scores = regressor_feature_importance_scores(model)
    if importance_scores is None or not selected_features:
        return None
    from shared.interpretability.interpretability_pipeline import pipeline_dimensionality_reduction_is_active
    if pipeline_dimensionality_reduction_is_active(pipe):
        dr = pipe.named_steps['dimensionality_reduction']
        selected_features = list(dr.get_output_feature_names(pd.DataFrame(columns=selected_features)))
    k = min(int(top_k), len(selected_features), importance_scores.size)
    top_k_indices = importance_scores.argsort()[-k:][::-1]
    top_k_features = [
        selected_features[i] for i in top_k_indices if i < len(selected_features)
    ]
    os.makedirs(output_folder, exist_ok=True)
    path = os.path.join(output_folder, f"{export_stem}_important_features.txt")
    with open(path, 'w', encoding='utf-8') as handle:
        for feature in top_k_features:
            handle.write(f'{feature}\n')
    return path


def _mape_percent(y_true, y_pred) -> float:
    """
    Mean Absolute Percentage Error in percent (0 = perfect).

    sklearn's ``mean_absolute_percentage_error`` returns a *fraction* (not times 100) and
    can explode to astronomical values when any |y_true| is near 0 (divide-by-near-zero).
    QuadML reports MAPE as a percentage (same scale as sMAPE docs) and averages only
    over samples where |y_true| is above a data-adaptive floor.
    """
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    if y_t.size == 0:
        return float('nan')
    abs_y = np.abs(y_t)
    finite = np.isfinite(abs_y) & np.isfinite(y_p)
    if not np.any(finite):
        return float('nan')
    abs_y_f = abs_y[finite]
    scale = float(np.max(abs_y_f)) if abs_y_f.size else 0.0
    # Floor: at least 1e-8 absolute, or 1e-6 of the max |y| on this split.
    min_abs_y = max(1e-8, 1e-6 * scale) if scale > 0 else 1e-8
    mask = finite & (abs_y >= min_abs_y)
    if not np.any(mask):
        return float('nan')
    return float(np.mean(np.abs(y_t[mask] - y_p[mask]) / abs_y[mask]) * 100.0)


def compute_regression_metrics(y_true, y_pred, *, n_features: Optional[int] = None) -> Dict[str, float]:
    """Core + robust + log-scale regression metrics for one prediction vector.

    Computes MAE, MedAE, Max Error, MSE, RMSE, R², Explained Variance, MAPE,
    sMAPE, Pearson Correlation, Spearman Correlation, CCC, and Adjusted R².
    Robust to non-finite values and handles log-scale metrics (MSLE/RMSLE)
    correctly. Returns a dict with all metrics as floats.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    medae = median_absolute_error(y_true, y_pred)
    maxerr = max_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    explained_var = float(explained_variance_score(y_true, y_pred))
    mape = _mape_percent(y_t, y_p)

    # sMAPE (%) in [0, 200] when y, yhat are non-negative; robust near zero.
    smape_denom = np.abs(y_t) + np.abs(y_p)
    smape = float(
        np.mean(
            np.where(
                smape_denom > 0,
                (2.0 * np.abs(y_t - y_p) / (smape_denom + 1e-10)),
                0.0,
            ),
        ) * 100.0,
    )

    # MSLE/RMSLE require non-negative true and predicted values.
    msle = np.nan
    rmsle = np.nan
    if np.all(y_t >= 0) and np.all(y_p >= 0):
        try:
            msle = float(mean_squared_log_error(y_t, y_p))
            rmsle = float(np.sqrt(msle))
        except Exception:
            msle = np.nan
            rmsle = np.nan

    # Correlation metrics on predictions vs truth (association, not absolute error).
    pearson_corr = np.nan
    spearman_corr = np.nan
    try:
        pearson_corr = float(pd.Series(y_t).corr(pd.Series(y_p), method='pearson'))
    except Exception:
        pearson_corr = np.nan
    try:
        spearman_corr = float(pd.Series(y_t).corr(pd.Series(y_p), method='spearman'))
    except Exception:
        spearman_corr = np.nan

    # Mean residual bias: >0 over-prediction, <0 under-prediction.
    bias = float(np.mean(y_p - y_t))

    # Lin's Concordance Correlation Coefficient (CCC): agreement + correlation.
    ccc = np.nan
    try:
        mu_t = float(np.mean(y_t))
        mu_p = float(np.mean(y_p))
        var_t = float(np.var(y_t))
        var_p = float(np.var(y_p))
        cov_tp = float(np.mean((y_t - mu_t) * (y_p - mu_p)))
        ccc_denom = var_t + var_p + (mu_t - mu_p) ** 2
        if ccc_denom > 0:
            ccc = float((2.0 * cov_tp) / ccc_denom)
    except Exception:
        ccc = np.nan

    # Adjusted R² penalizes model complexity by feature count.
    n_samples = int(np.asarray(y_t).shape[0])
    p = int(n_features) if (n_features is not None and n_features >= 0) else 1
    if n_samples > p + 1 and np.isfinite(r2):
        adjusted_r2 = float(1.0 - (1.0 - r2) * ((n_samples - 1.0) / (n_samples - p - 1.0)))
    else:
        adjusted_r2 = np.nan

    return {
        'MAE': float(mae),
        'MedAE': float(medae),
        'Max Error': float(maxerr),
        'MSE': float(mse),
        'RMSE': rmse,
        'MSLE': float(msle) if np.isfinite(msle) else np.nan,
        'RMSLE': float(rmsle) if np.isfinite(rmsle) else np.nan,
        'R²': r2,
        'Adjusted R²': float(adjusted_r2) if np.isfinite(adjusted_r2) else np.nan,
        'Explained Variance': explained_var,
        'Pearson Corr': float(pearson_corr) if np.isfinite(pearson_corr) else np.nan,
        'Spearman Corr': float(spearman_corr) if np.isfinite(spearman_corr) else np.nan,
        'CCC': float(ccc) if np.isfinite(ccc) else np.nan,
        'Mean Residual (Bias)': float(bias),
        'MAPE': mape,
        'sMAPE': smape,
    }


def _regression_bootstrap_draw(y_t, y_p, idx, n_features):
    """One resample's metrics, or None on failure. Module-level for Parallel."""
    try:
        return compute_regression_metrics(y_t[idx], y_p[idx], n_features=n_features)
    except Exception:
        return None


def bootstrap_regression_metric_cis(
    y_true,
    y_pred,
    *,
    n_features: Optional[int] = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    random_state: int = 0,
    n_jobs: int = 1,
) -> Dict[str, float]:
    """Percentile CIs from eval-set resamples; predictions are not refit.

    Resample indices are always drawn sequentially from a single seeded RNG
    (reproducible regardless of ``n_jobs``); only the per-draw metric
    computation is parallelized across them.
    """
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_pred, dtype=float).ravel()
    n = int(y_t.shape[0])
    if n < 5 or y_p.shape[0] != n:
        return {}
    n_boot = normalize_bootstrap_iterations(
        n_bootstrap, default=DEFAULT_BOOTSTRAP_ITERATIONS,
    )
    rng = np.random.RandomState(int(random_state))
    idxs = [rng.randint(0, n, size=n) for _ in range(n_boot)]
    print(f"[BOOTSTRAP] {n_boot} resamples on {n_jobs or 1} worker(s)")
    if n_jobs and n_jobs != 1:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_regression_bootstrap_draw)(y_t, y_p, idx, n_features)
            for idx in idxs
        )
    else:
        results = [_regression_bootstrap_draw(y_t, y_p, idx, n_features) for idx in idxs]
    collected: Dict[str, list] = {}
    for metrics in results:
        if not metrics:
            continue
        for key, val in metrics.items():
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(fval):
                continue
            collected.setdefault(key, []).append(fval)
    point = _regression_bootstrap_draw(y_t, y_p, np.arange(n), n_features)
    return percentile_ci_from_replicates(collected, n_requested=n_boot, point=point)


def attach_regression_bootstrap_ci_columns(
    row: Dict[str, Any],
    y_true,
    y_pred,
    split: str,
    *,
    n_features: Optional[int] = None,
    bootstrap_ci: bool = False,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    random_state: int = 0,
    n_jobs: int = 1,
) -> Dict[str, Any]:
    """Add compact ``{Metric} 95% CI {Split}`` cells; no-op when CIs are off."""
    if not bootstrap_ci:
        return row
    ci = bootstrap_regression_metric_cis(
        y_true,
        y_pred,
        n_features=n_features,
        n_bootstrap=bootstrap_iterations,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    if not ci:
        return row
    row.update(compact_ci_columns_from_low_high(ci, split, use_pipe=False))
    return row


def build_regression_result_row(
    *,
    reg_name: str,
    cleaning_method,
    feature_selection: str,
    imputation_label: str,
    scaling_method: str,
    split: str,
    metrics: Optional[Dict[str, float]] = None,
    note: Optional[str] = None,
    dimensionality_reduction: str = FEATURE_PIPELINE_METHOD_NONE,
    feature_pipeline: Optional[str] = None,
) -> Dict[str, Any]:
    """Single Final_Results / JSON row for one split (no duplicate best-params dict).

    Builds a dict with the regressor name, cleaning method, feature selection,
    dimensionality reduction, imputation algorithm, scaling method, and metrics
    for the given split. The metrics are stored in the dict with the format
    ``<metric> <Split>`` (e.g. ``MAE Train``, ``R² Test``, ``MAPE External``).
    """
    row: Dict[str, Any] = {
        'Regressor': reg_name,
        'Cleaning Method': cleaning_method,
        'Feature Selection': feature_selection,
        'Dimensionality Reduction': dimensionality_reduction,
        'Feature Pipeline': feature_pipeline or format_feature_pipeline(
            feature_selection, {}, dimensionality_reduction, {},
        ),
        'Imputation Algorithm': imputation_label,
        'Scaling Method': scaling_method,
    }
    if metrics:
        for base, value in metrics.items():
            row[f'{base} {split}'] = value
    if note:
        row['Note'] = note
    return row


def impute_feature_frame(estimator, X, feature_columns=None) -> pd.DataFrame:
    """Run only the fitted imputer; return a DataFrame aligned to feature columns.

    Uses the fitted pipeline to extract the imputer step, then transforms the
    input DataFrame ``X`` to only include the selected feature columns. Returns
    a new DataFrame with the same index as ``X`` but only the selected features.
    """
    from shared.data.data_clean import apply_pre_imputation_steps

    pipe = fitted_pipeline(estimator)
    imputer = pipe.named_steps['imputation_method']
    X = apply_pre_imputation_steps(pipe, X)
    cols = list(feature_columns) if feature_columns is not None else list(X.columns)
    cols = [c for c in cols if c in X.columns]
    index = getattr(X, 'index', None)
    return pd.DataFrame(imputer.transform(X), columns=cols, index=index)


def model_input_feature_count(estimator, fallback: int) -> int:
    """Number of columns the fitted regressor receives (after feature selection and
    dimensionality reduction): p in adjusted R²."""
    regressor = fitted_pipeline(estimator).named_steps.get('regressor')
    n = getattr(regressor, 'n_features_in_', None)
    return int(n) if n is not None else int(fallback)


def build_selected_features_export(
    estimator,
    imputed_df: pd.DataFrame,
    y=None,
    *,
    sample_ids=None,
    prediction=None,
    true_label=None,
) -> Tuple[pd.DataFrame, list]:
    """
    Build the selected-features CSV frame from an imputed, pre-scale matrix.

    Column-wise scalers export only FS-selected columns. Normalizer exports all
    imputed input columns so interpretability can re-apply the row norm without
    NaN padding. Returns ``(export_df, selected_feature_names)``.
    """
    from shared.data.sample_id import attach_sample_id_column
    from shared.interpretability.interpretability_pipeline import export_columns_for_selected_features_csv

    pipe = fitted_pipeline(estimator)
    fs = pipe.named_steps['feature_selection']
    selected = fs.get_selected_features(imputed_df)
    export_cols = export_columns_for_selected_features_csv(
        imputed_df, selected, pipe.named_steps.get('scaling_method'),
    )
    export_df = pd.DataFrame(imputed_df[export_cols])
    if y is not None:
        export_df = pd.concat([export_df, pd.DataFrame(y)], axis=1)
    export_df = attach_sample_id_column(export_df, sample_ids)
    if prediction is not None:
        export_df['prediction'] = prediction
    if true_label is not None:
        # Positional: y_external may keep index gaps from dropped rows.
        true_values = np.asarray(true_label).ravel()
        if len(true_values) != len(export_df):
            raise ValueError(
                f'true_label length {len(true_values)} does not match export rows {len(export_df)}'
            )
        export_df['true_label'] = true_values
    return export_df, list(selected)


"""To measure the run time of search algorithm.

    Wraps a function and prints the runtime of the function.
    """
def measure_runtime(func):
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result_time = func(*args, **kwargs)
        runtime = round(time.perf_counter() - start_time, 3)
        print(f"Runtime for {func.__name__}: {runtime} seconds")
        return result_time
    return wrapper


def load_dataframe_from_output_dir(output_dir):
    """
    Loads the 'final_file.csv' DataFrame from the specified output directory.
    Returns the DataFrame if successful, else None.
    Logs errors and prints debug info.
    """
    input_path = os.path.join(output_dir, 'final_file.csv')
    if not os.path.exists(input_path):
        logging.error(f"File not found: {input_path}")
        print(f"[DEBUG] File not found: {input_path}")
        return None
    try:
        from shared.data.missing_values import read_csv_normalized, missing_value_report
        df = read_csv_normalized(input_path)
        miss = missing_value_report(df)
        if miss['total_missing']:
            logging.info(
                f"Loaded final_file with {miss['total_missing']} missing cells "
                f"(imputation runs in ML pipeline)"
            )
        logging.info(f"Successfully loaded data from: {input_path}")
        print(f"[DEBUG] Successfully loaded data from: {input_path}")
        return df
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        print(f"[DEBUG] Error loading data: {e}")
        return None


class SearchMethod:
    """Search method for regression tasks.

    Constructs the regression search pipeline and manages the search process.
    Loads prepared data, splits train/test, handles external data, and
    parallelizes combinations with adaptive throttling.
    """

    def __init__(self, output_folder, imputation_methods, scaling_methods, feature_selection_algorithms, regressors_to_use, search_method='RandomSearchCV', train_pct=80, test_pct=20, selected_plots=None, cleaning_method=None, cleaning_detail=None, cleaning_feature_level_method=None, cleaning_run_kwargs=None, target_column='class', cv_splits=5, cv_method='ShuffleSplit', external_path=None, correlation_analysis=False, correlation_method='pearson', correlation_threshold=0.99, search_budget_profile=None, random_search_n_iter=None, n_jobs_outer=None, n_jobs_inner=None, n_jobs_outer_ram_cap=None, cpu_budget=None, blas_threads=None, adaptive_throttle_enabled=True, ram_percent=None, cpu_percent=None, bootstrap_ci=False, bootstrap_iterations=DEFAULT_BOOTSTRAP_ITERATIONS, train_on_all_data=False, dimensionality_reduction_algorithms=None):
        # Log all received user configurations for transparency and debugging
        print("[CONFIG] Imputation methods received:", imputation_methods)
        print("[CONFIG] Scaling methods received:", scaling_methods)
        print("[CONFIG] Feature selection algorithms received:", feature_selection_algorithms)
        print("[CONFIG] Dimensionality reduction algorithms received:", dimensionality_reduction_algorithms)
        print("[CONFIG] Regressors to use received:", regressors_to_use)
        print("[CONFIG] Search method:", search_method)
        print("[CONFIG] Output folder:", output_folder)
        self.train_on_all_data = train_on_all_data_enabled(train_on_all_data)
        train_pct, test_pct = resolve_split_percentages(
            self.train_on_all_data, train_pct, test_pct,
        )
        print(f"[CONFIG] Splits: train={train_pct}%, test={test_pct}%")
        if self.train_on_all_data:
            print("[CONFIG] Train on all data: internal Test split skipped; External is the hold-out")
        print("[CONFIG] Selected plots:", selected_plots)
        print("[CONFIG] Cleaning method:", cleaning_method)
        print("[CONFIG] Target column:", target_column)
        print("[CONFIG] CV splits:", cv_splits)
        print("[CONFIG] CV method:", cv_method)
        print("[CONFIG] Correlation analysis:", correlation_analysis)
        if correlation_analysis:
            print("[CONFIG] Correlation method:", correlation_method)
            print("[CONFIG] Correlation threshold:", correlation_threshold)
        print(f"[CONFIG] Parallelism: up to {n_jobs_outer} combinations at once"
              + (f"; up to {n_jobs_inner} CV/search workers per combination" if n_jobs_inner else ""))
        self.bootstrap_ci = bool(bootstrap_ci)
        self.bootstrap_iterations = normalize_bootstrap_iterations(
            bootstrap_iterations, default=DEFAULT_BOOTSTRAP_ITERATIONS
        )
        print(
            "[CONFIG] Bootstrap CIs:",
            'on' if self.bootstrap_ci else 'off',
            f"(n={self.bootstrap_iterations})" if self.bootstrap_ci else '',
        )

        self.method = normalize_search_method(search_method)
        self.search_budget_profile = normalize_search_budget_profile(
            search_budget_profile or DEFAULT_SEARCH_BUDGET_PROFILE
        )
        print(f"[CONFIG] Search Budget: {self.search_budget_profile}")
        self.random_search_n_iter = (
            DEFAULT_RANDOM_SEARCH_N_ITER
            if random_search_n_iter is None
            else resolve_random_search_n_iter(random_search_n_iter, default=DEFAULT_RANDOM_SEARCH_N_ITER)
        )
        if self.method == SEARCH_METHOD_RANDOM:
            print(f"[CONFIG] Random Search iterations: {self.random_search_n_iter}")
        self.selected_plots = selected_plots or []  # Empty = skip search-time plot artifacts
        self.imputation_methods = imputation_methods
        self.scaling_methods = scaling_methods
        self.feature_selection_algorithms = feature_selection_algorithms
        self.dimensionality_reduction_algorithms = (
            None
            if dimensionality_reduction_algorithms is None
            else list(dimensionality_reduction_algorithms)
        )
        self.regressors_to_use = regressors_to_use
        self.output_folder = output_folder  # store output folder
        self.train_pct = train_pct
        self.test_pct = test_pct
        self.has_internal_test_split = split_has_internal_test(self.train_on_all_data)
        self.cleaning_method = cleaning_method
        self.cleaning_detail = cleaning_detail if isinstance(cleaning_detail, dict) else None
        # Feature/sample cleaning fits inside each CV fold via pipeline steps;
        # run_outlier_cleaning() only drops held-out high-missing rows and
        # writes cleaning_report.json. cleaning_method/cleaning_detail stay
        # display-only.
        self.cleaning_feature_level_method = cleaning_feature_level_method
        self.cleaning_run_kwargs = dict(cleaning_run_kwargs or {})
        self.cleaning_report = None
        self._categorical_missing_groups = None
        self.target_column = target_column
        self.cv_splits = cv_splits
        self.cv_method = normalize_cv_method(cv_method)
        self.correlation_analysis = correlation_analysis
        self.correlation_method = correlation_method
        self.correlation_threshold = correlation_threshold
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
        if self.adaptive_throttle_enabled:
            print(
                '[CONFIG] Adaptive parallelism enabled '
                '(smooth +/-1 outer steps vs configured CPU%/RAM%).'
            )
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        # Optional external data - only create folder if external data exists
        self.external_path = external_path
        self.external_folder = None
        self.X_external = None
        self.y_external = None
        self.sample_id_external = None
        
        if self.external_path is not None and os.path.exists(self.external_path):
            # Create external folder only if external data exists
            self.external_folder = os.path.join(self.output_folder, 'external_folder')
            os.makedirs(self.external_folder, exist_ok=True)
            
            try:
                df_ext = pd.read_csv(self.external_path)
                # Load external sample IDs from sidecar (external_folder/sample_id.csv) when available.
                from shared.data.sample_id import load_sample_id_series_for_prepared_data
                self.sample_id_external = load_sample_id_series_for_prepared_data(
                    self.external_folder,
                    df_ext,
                )
                # Separate label if present.
                # Priority 1: use the user-configured target_column (same name as in training data).
                # Priority 2: fall back to a list of common generic label column names.
                _target_col = None
                if self.target_column and self.target_column in df_ext.columns:
                    _target_col = self.target_column
                    print(f"[EXTERNAL] Found target column '{_target_col}' in external data (matched user-configured target).")
                else:
                    _generic_candidates = [c for c in df_ext.columns if c.lower() in ['class', 'target', 'label', 'y', 'outcome', 'dependent']]
                    if _generic_candidates:
                        _target_col = _generic_candidates[0]
                        print(f"[EXTERNAL] Target column '{self.target_column}' not found in external data; "
                              f"using generic candidate '{_target_col}'.")
                    else:
                        print(f"[EXTERNAL] WARNING: target column '{self.target_column}' not found in external data "
                              f"and no generic label columns detected. y_external will be None - metrics will NOT be computed.")

                if _target_col is not None:
                    self.y_external = df_ext[_target_col]
                    self.X_external = df_ext.drop(columns=[_target_col])
                    if self.sample_id_external is not None:
                        self.sample_id_external = self.sample_id_external.loc[self.X_external.index]
                    from shared.data.missing_values import drop_external_rows_without_target

                    self.X_external, self.y_external, self.sample_id_external, _ = (
                        drop_external_rows_without_target(
                            self.X_external, self.y_external, self.sample_id_external,
                        )
                    )
                else:
                    self.X_external = df_ext
                print(f"[EXTERNAL] Successfully loaded external data from: {self.external_path}")
            except Exception as e:
                print(f"[EXTERNAL] Failed loading external data: {e}")
                self.X_external = None
                self.external_folder = None
                self.sample_id_external = None
        self.test_results_csv_list = []
        self.train_results_csv_list = []
        self.external_results_csv_list = []
        self.prepared_data = load_dataframe_from_output_dir(output_folder)
        if self.prepared_data is None:
            raise ValueError(f"Failed to load data from {os.path.join(output_folder, 'final_file.csv')}")
        
        print(f"[CONFIG] Problem type: Regression")

        # External label/target compatibility (categorical targets encoded by DataIdentifier):
        # For "regression" runs where the protected target column is non-numeric, DataIdentifier
        # factorizes it into integer codes. Those codes may differ between training and external
        # datasets, so we remap external codes onto the training codes using the saved
        # class_label_map.json files.
        if (
            self.y_external is not None
            and self.external_path
        ):
            try:
                train_map_path = os.path.join(self.output_folder, 'class_label_map.json')
                ext_dir = os.path.dirname(os.path.abspath(self.external_path or ''))
                ext_map_path = os.path.join(ext_dir, 'class_label_map.json')

                if os.path.isfile(train_map_path) and os.path.isfile(ext_map_path):
                    with open(train_map_path, 'r', encoding='utf-8') as fh:
                        train_payload = json.load(fh)
                    with open(ext_map_path, 'r', encoding='utf-8') as fh:
                        ext_payload = json.load(fh)

                    # Payload layout:
                    # - usually single protected column: top-level keys 'encoding' + 'labels_by_code'
                    # - otherwise nested under 'columns'
                    def _extract_encoding_and_labels(payload: dict):
                        if 'encoding' in payload and 'labels_by_code' in payload:
                            return payload.get('encoding') or {}, payload.get('labels_by_code') or []
                        cols = payload.get('columns') or {}
                        target_col = payload.get('target_column') or self.target_column
                        if target_col in cols:
                            col_payload = cols[target_col] or {}
                            return col_payload.get('encoding') or {}, col_payload.get('labels_by_code') or []
                        return {}, []

                    train_encoding, _train_labels = _extract_encoding_and_labels(train_payload)
                    _ext_unused, ext_labels_by_code = _extract_encoding_and_labels(ext_payload)
                    if train_encoding and ext_labels_by_code and len(train_encoding) >= 2:
                        train_encoding_norm = {
                            str(k).strip(): int(v)
                            for k, v in train_encoding.items()
                            if k is not None and v is not None and str(k).strip() != ''
                        }

                        ext_code_to_train_code = {}
                        for ext_code, label_name in enumerate(ext_labels_by_code):
                            label_key = str(label_name).strip()
                            if label_key in train_encoding_norm:
                                ext_code_to_train_code[int(ext_code)] = train_encoding_norm[label_key]

                        y_ext_codes = pd.to_numeric(self.y_external, errors='coerce').astype('Int64')
                        mapped = y_ext_codes.map(ext_code_to_train_code)
                        valid = mapped.notna()
                        if valid.any():
                            if not bool(valid.all()):
                                self.X_external = self.X_external.loc[valid]
                                self.y_external = mapped.loc[valid].astype(int)
                                if getattr(self, 'sample_id_external', None) is not None:
                                    self.sample_id_external = self.sample_id_external.loc[valid]
                            else:
                                self.y_external = mapped.astype(int)
                            print('[EXTERNAL] Remapped external regression target codes to match training.')
            except Exception as exc:
                print(f"[EXTERNAL] Could not remap external regression target codes: {exc}")
        
        self.regressor_obj = Regressors()
        self.split_data()
        self.run_outlier_cleaning()

        # Correlation report (the filter itself is fitted inside CV)
        if self.correlation_analysis:
            self.run_correlation_analysis()

        try:
            self.search_algorithm()
        finally:
            # Remove the run's shared pipeline cache after the search.
            from shared.pipeline.pipeline_cache import (
                clear_pipeline_cache,
                log_shared_cache_stats,
                pipeline_cache_dir,
            )
            log_shared_cache_stats(pipeline_cache_dir(self.output_folder), 'REGRESSION')
            clear_pipeline_cache(pipeline_cache_dir(self.output_folder))
    
    def should_generate_plot(self, plot_type):
        """
        Whether SEARCH should write a plot artifact for ``plot_type``.

        CSV-rebuildable charts (heatmaps) are never written here.
        Empty ``selected_plots`` (GUI default) skips all search-time plots; pass an
        explicit list to opt in to residual / diagnostic PNGs and NPZ caches.
        """
        if plot_type in REGRESSION_CSV_REBUILDABLE_PLOT_TYPES:
            return False
        if not self.selected_plots:
            return False
        return plot_type in self.selected_plots

    def _any_search_saved_plots_requested(self) -> bool:
        """True when at least one opt-in diagnostic PNG type is selected.

        Returns True if the ``selected_plots`` list is not empty and contains
        at least one of the regression diagnostic plot types in
        ``REGRESSION_SEARCH_SAVED_PLOT_TYPES``.
        """
        if not self.selected_plots:
            return False
        return bool(set(self.selected_plots) & REGRESSION_SEARCH_SAVED_PLOT_TYPES)

    def _generate_combination_diagnostic_plots(
        self,
        *,
        reg_key: str,
        reg_name: str,
        output_folder: str,
        regression_plot_data_train: Optional[Dict],
        regression_plot_data_test: Optional[Dict],
        regression_plot_data_external: Optional[Dict],
    ) -> bool:
        """
        Always persist diagnostic NPZ; write PNGs only when selected_plots opts in.

        Visualization redraws from ``*_plot_cache.npz``, so empty ``selected_plots``
        still works. Returns True when at least one PNG was requested and written.
        """
        regression_plots = RegressionPlots()
        external_output_folder = None
        if regression_plot_data_external is not None and self.external_folder:
            external_output_folder = os.path.join(self.external_folder, str(reg_name))
            os.makedirs(external_output_folder, exist_ok=True)

        # Always write one NPZ per subset for live Visualization redraw.
        if regression_plot_data_train:
            regression_plots.save_diagnostic_plot_cache(
                output_folder,
                reg_key,
                'train',
                regression_plot_data_train['y_true'],
                regression_plot_data_train['y_pred'],
            )
        if regression_plot_data_test:
            regression_plots.save_diagnostic_plot_cache(
                output_folder,
                reg_key,
                'test',
                regression_plot_data_test['y_true'],
                regression_plot_data_test['y_pred'],
            )
        if regression_plot_data_external and external_output_folder:
            regression_plots.save_diagnostic_plot_cache(
                external_output_folder,
                reg_key,
                'external',
                regression_plot_data_external['y_true'],
                regression_plot_data_external['y_pred'],
            )

        if not self._any_search_saved_plots_requested():
            return False

        if self.should_generate_plot('Residuals vs Predicted'):
            if regression_plot_data_train:
                regression_plots.plot_residuals_vs_predicted(
                    regression_plot_data_train['y_true'],
                    regression_plot_data_train['y_pred'],
                    reg_key, output_folder, subset='train',
                )
            if regression_plot_data_test:
                regression_plots.plot_residuals_vs_predicted(
                    regression_plot_data_test['y_true'],
                    regression_plot_data_test['y_pred'],
                    reg_key, output_folder, subset='test',
                )
            if regression_plot_data_external and external_output_folder:
                regression_plots.plot_residuals_vs_predicted(
                    regression_plot_data_external['y_true'],
                    regression_plot_data_external['y_pred'],
                    reg_key, external_output_folder, subset='external',
                )

        if self.should_generate_plot('Residual Distribution'):
            if regression_plot_data_train:
                regression_plots.plot_residual_distribution(
                    regression_plot_data_train['y_true'],
                    regression_plot_data_train['y_pred'],
                    reg_key, output_folder, subset='train', plot_type='histogram',
                )
            if regression_plot_data_test:
                regression_plots.plot_residual_distribution(
                    regression_plot_data_test['y_true'],
                    regression_plot_data_test['y_pred'],
                    reg_key, output_folder, subset='test', plot_type='histogram',
                )
            if regression_plot_data_external and external_output_folder:
                regression_plots.plot_residual_distribution(
                    regression_plot_data_external['y_true'],
                    regression_plot_data_external['y_pred'],
                    reg_key, external_output_folder, subset='external', plot_type='histogram',
                )

        if self.should_generate_plot('Q-Q Plot of Residuals'):
            if regression_plot_data_train:
                regression_plots.plot_residual_distribution(
                    regression_plot_data_train['y_true'],
                    regression_plot_data_train['y_pred'],
                    reg_key, output_folder, subset='train', plot_type='qq',
                )
            if regression_plot_data_test:
                regression_plots.plot_residual_distribution(
                    regression_plot_data_test['y_true'],
                    regression_plot_data_test['y_pred'],
                    reg_key, output_folder, subset='test', plot_type='qq',
                )
            if regression_plot_data_external and external_output_folder:
                regression_plots.plot_residual_distribution(
                    regression_plot_data_external['y_true'],
                    regression_plot_data_external['y_pred'],
                    reg_key, external_output_folder, subset='external', plot_type='qq',
                )

        if self.should_generate_plot('Absolute Error Distribution'):
            if regression_plot_data_train:
                regression_plots.plot_prediction_error_distribution(
                    regression_plot_data_train['y_true'],
                    regression_plot_data_train['y_pred'],
                    reg_key, output_folder, subset='train',
                )
            if regression_plot_data_test:
                regression_plots.plot_prediction_error_distribution(
                    regression_plot_data_test['y_true'],
                    regression_plot_data_test['y_pred'],
                    reg_key, output_folder, subset='test',
                )
            if regression_plot_data_external and external_output_folder:
                regression_plots.plot_prediction_error_distribution(
                    regression_plot_data_external['y_true'],
                    regression_plot_data_external['y_pred'],
                    reg_key, external_output_folder, subset='external',
                )

        return True

    def get_cv_object(self):
        """Get the appropriate cross-validation object based on the selected method.

        Returns a ShuffleSplit, KFold, or LeaveOneOut object based on the
        ``cv_method`` setting. Logs a warning if an unknown CV method is selected.
        """
        if self.cv_method == CV_METHOD_SHUFFLE_SPLIT:
            return ShuffleSplit(n_splits=self.cv_splits, test_size=SHUFFLE_SPLIT_TEST_SIZE, random_state=SEED)
        elif self.cv_method == CV_METHOD_K_FOLD:
            return KFold(n_splits=self.cv_splits, shuffle=True, random_state=SEED)
        elif self.cv_method == CV_METHOD_LEAVE_ONE_OUT:
            print(f"[INFO] Using Leave One Out CV (ignoring n_splits={self.cv_splits})")
            return LeaveOneOut()
        else:
            print(f"[WARNING] Unknown CV method '{self.cv_method}', using Shuffle Split")
            return ShuffleSplit(n_splits=self.cv_splits, test_size=SHUFFLE_SPLIT_TEST_SIZE, random_state=SEED)

    """Splits data to train and test sets"""
    def split_data(self):
        from shared.data.missing_values import split_features_and_target

        X, y, report = split_features_and_target(
            self.prepared_data,
            self.target_column,
            task_type='regression',
        )
        if report.get('rows_dropped_invalid_target'):
            print(
                f"[SPLIT] Dropped {report['rows_dropped_invalid_target']} row(s) with invalid "
                f"target '{self.target_column}' (check final_file.csv for that column)."
            )

        if not self.has_internal_test_split:
            if self.X_external is None or self.y_external is None:
                raise ValueError(MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE)
            print(
                "[SPLIT] Train on all data: using 100% of the uploaded file as Train; "
                "no internal Test split. External is the hold-out."
            )
            X_train, y_train = X, y
            X_test, y_test = None, None
        else:
            test_frac = self.test_pct / 100
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_frac, random_state=SEED
            )

        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        self.sample_id_train = None
        self.sample_id_test = None
        from shared.data.sample_id import assign_sample_id_train_test_split
        assign_sample_id_train_test_split(
            self,
            self.output_folder,
            X,
            X_train,
            X_test if X_test is not None else X.iloc[0:0],
            prepared_data=self.prepared_data,
        )
        if not self.has_internal_test_split:
            self.sample_id_test = None

    def run_outlier_cleaning(self):
        """Prepare outlier cleaning for supervised search (Option A / B-L1).

        Feature/sample cleaning is fitted inside each CV fold via pipeline
        steps; this method must not mutate ``X_train``. It only drops
        held-out high-missing rows and writes ``cleaning_report.json``.
        """
        feature_method = self.cleaning_feature_level_method
        sample_method = self.cleaning_run_kwargs.get('sample_level_method')
        feature_method_active = bool(feature_method) and str(feature_method).strip().lower() not in (
            '', 'none', 'no', 'skip', 'n/a',
        )
        threshold_active = bool(
            self.cleaning_run_kwargs.get('row_missing_pct_enabled')
            or self.cleaning_run_kwargs.get('col_missing_pct_enabled')
        )
        if not feature_method_active and not sample_method and not threshold_active:
            return
        print(
            '[CLEANING] Outlier cleaning runs inside each CV fold; '
            'building cleaning report from full train (train matrix unchanged)...'
        )
        try:
            from shared.data.data_clean import (
                apply_held_out_row_missing_after_feature_transform,
                fit_outlier_cleaning_report_estimators,
                load_categorical_missing_groups,
                make_outlier_cleaning_estimators,
                save_cleaning_report,
                summarize_held_out_row_drops,
            )

            categorical_groups = load_categorical_missing_groups(
                getattr(self, 'output_folder', None),
            )
            self._categorical_missing_groups = categorical_groups

            X_test_before = self.X_test
            X_external_before = self.X_external
            n_test_before = len(X_test_before) if X_test_before is not None else 0
            n_external_before = len(X_external_before) if X_external_before is not None else 0

            feat, samp = make_outlier_cleaning_estimators(
                method=feature_method,
                categorical_groups=categorical_groups,
                **self.cleaning_run_kwargs,
            )
            # Feature-level then sample-level cleaning; X_train itself stays unchanged for CV.
            report = fit_outlier_cleaning_report_estimators(self.X_train, feat, samp)
            if samp is not None:
                # Held-out row % on original missingness; train drops in-pipeline.
                self.X_test, self.X_external = apply_held_out_row_missing_after_feature_transform(
                    feat, samp, self.X_test, self.X_external,
                )

            if self.X_test is not None and len(self.X_test) != n_test_before:
                drop_info = summarize_held_out_row_drops(
                    X_test_before, self.X_test, getattr(self, 'sample_id_test', None),
                )
                if self.y_test is not None:
                    self.y_test = self.y_test.loc[self.X_test.index]
                if getattr(self, 'sample_id_test', None) is not None:
                    self.sample_id_test = self.sample_id_test.loc[self.X_test.index]
                report['excessive_missing_rows_dropped_test'] = drop_info.get(
                    'count', n_test_before - len(self.X_test),
                )
                if drop_info.get('ids'):
                    report['excessive_missing_rows_dropped_test_ids'] = drop_info['ids']
                print(
                    f'[CLEANING] Test rows: {n_test_before} -> {len(self.X_test)} '
                    f'(Missing/Outlier Threshold row drop on original missingness).'
                    + (
                        f' IDs: {drop_info["ids"][:12]}'
                        + ('...' if len(drop_info.get('ids', [])) > 12 else '')
                        if drop_info.get('ids') else ''
                    )
                )
            if self.X_external is not None and len(self.X_external) != n_external_before:
                drop_info = summarize_held_out_row_drops(
                    X_external_before, self.X_external,
                    getattr(self, 'sample_id_external', None),
                )
                if self.y_external is not None:
                    self.y_external = self.y_external.loc[self.X_external.index]
                if getattr(self, 'sample_id_external', None) is not None:
                    self.sample_id_external = self.sample_id_external.loc[self.X_external.index]
                report['excessive_missing_rows_dropped_external'] = drop_info.get(
                    'count', n_external_before - len(self.X_external),
                )
                if drop_info.get('ids'):
                    report['excessive_missing_rows_dropped_external_ids'] = drop_info['ids']
                print(
                    f'[CLEANING] External rows: {n_external_before} -> {len(self.X_external)} '
                    f'(Missing/Outlier Threshold row drop on original missingness).'
                    + (
                        f' IDs: {drop_info["ids"][:12]}'
                        + ('...' if len(drop_info.get('ids', [])) > 12 else '')
                        if drop_info.get('ids') else ''
                    )
                )

            if report:
                report['fitted_inside_cv'] = True
            self.cleaning_report = report or None
            save_cleaning_report(getattr(self, 'output_folder', None), self.cleaning_report)
        except Exception as exc:
            raise RuntimeError(f'Outlier cleaning failed: {exc}') from exc

    def correlation_filter_settings(self):
        """Correlation filter step settings for get_pipeline (None when disabled)."""
        if not self.correlation_analysis:
            return None
        return {'method': self.correlation_method, 'threshold': self.correlation_threshold}

    def run_correlation_analysis(self):
        """Write the correlation report. The filter itself is a pipeline step fitted
        inside CV; the report comes from fitting it on the training partition."""
        settings = self.correlation_filter_settings()
        if settings is None:
            return

        print('[CORRELATION] Correlation filter fitted inside CV; writing the report from the training partition...')
        try:
            from shared.data.data_clean import write_correlation_filter_report

            write_correlation_filter_report(
                self.X_train,
                self.y_train,
                settings,
                os.path.join(self.output_folder, 'correlation_analysis'),
                method=self.cleaning_feature_level_method,
                categorical_groups=getattr(self, '_categorical_missing_groups', None),
                **dict(self.cleaning_run_kwargs or {}),
            )
        except Exception as e:
            print(f'[CORRELATION] Correlation report not written: {e}')

    """Runs on each combination of regressors, feature selection, scaling method and imputation method.

    Builds a pipeline with the given imputation strategy, method, scaling method,
    feature selection, regressor name, and regressor object. Then runs the
    pipeline with the given cross-validation object.
    """
    def run_single_combination(
        self,
        impute_strategy,
        impute_method,
        scaling_method,
        feature_selection,
        dimensionality_reduction,
        reg_name,
        reg,
    ):
        from shared.results.results_format import (
            RUN_TIME_COLUMN,
            combination_run_seconds,
            combination_timer_start,
        )
        total_start = combination_timer_start()

        # Find the params for each step from the user-provided configs
        impute_params = next((p for s, m, p in self.imputation_methods if s == impute_strategy and m == impute_method), {})
        scaling_params = next((p for m, p in self.scaling_methods if m == scaling_method), {})
        fs_source = getattr(self, '_resolved_fs_algorithms', None) or self.feature_selection_algorithms
        dr_source = getattr(self, '_resolved_dr_algorithms', None)
        if dr_source is None:
            if self.dimensionality_reduction_algorithms is not None:
                dr_source = self.dimensionality_reduction_algorithms
            else:
                _, dr_source = resolve_regression_fs_dr_algorithms(
                    self.feature_selection_algorithms,
                )
        fs_params = next((p for m, p in fs_source if m == feature_selection), {})
        dr_params = next((p for m, p in dr_source if m == dimensionality_reduction), {})
        reg_params = self.regressors_to_use.get(reg_name, {})
        merged_fs = merge_feature_selection_params(feature_selection, fs_params)
        n_features = merged_fs.get('n_features', 1)
        _fs_strip = {'n_features', *FEATURE_COUNT_PARAM_KEY.values(), *FEATURE_SELECTION_UI_STRIP_KEYS}
        fs_params = {k: v for k, v in merged_fs.items() if k not in _fs_strip}
        merged_dr = merge_feature_selection_params(dimensionality_reduction, dr_params)
        dr_n_features = merged_dr.get('n_features', 1)
        dr_params = {k: v for k, v in merged_dr.items() if k not in _fs_strip}
        # Strip 'regressor__' prefix for the base regressor
        bare_reg_params = {(k[len('regressor__'):] if k.startswith('regressor__') else k): v for k, v in reg_params.items()}
        svr_variant = None
        if reg_name == SVR_MODEL_NAME:
            svr_variant = svr_variant_for_training_size(len(self.X_train))
            reg = build_svr(svr_variant, random_state=SEED)
            print(f"[SVR] {svr_variant} variant ({len(self.X_train)} training rows)")
        # Set regressor params (if any user-provided params exist, though typically empty since no More Configs buttons)
        # Curated default-centered grids; Random Search uses n_iter = min(grid, 10).
        # All parameters are optimized by GridSearchCV/RandomizedSearchCV using param_grids.
        reg.set_params(**bare_reg_params)
        from shared.pipeline.pipeline_cache import (
            make_pipeline_memory,
            pipeline_cache_dir,
        )

        # One cache per run: each preprocessing step is fitted once per CV fold and
        # upstream configuration and shared by all combinations (cleared at search end).
        pipeline_memory = make_pipeline_memory(pipeline_cache_dir(self.output_folder))
        if pipeline_memory is not None:
            print(
                '[REGRESSION] Pipeline step cache enabled '
                '(impute/scale/FS fitted once per CV fold, shared by all combinations)'
            )

        pipeline = MainPipeline.get_pipeline(
            impute_strategy, impute_method, impute_params, scaling_method, scaling_params,
            feature_selection, fs_params, reg, n_features,
            dimensionality_reduction=dimensionality_reduction,
            dr_params=dr_params,
            dr_n_features=dr_n_features,
            memory=pipeline_memory,
            cleaning_feature_level_method=self.cleaning_feature_level_method,
            cleaning_run_kwargs=self.cleaning_run_kwargs,
            categorical_groups=getattr(self, '_categorical_missing_groups', None),
            correlation=self.correlation_filter_settings(),
        )
        print(f"Pipeline steps: {pipeline.steps}")

        cv = self.get_cv_object()
        print(f"[CV] Using {self.cv_method} for cross-validation")

        def _merge_step_params_into_search_space(space, step_params):
            """Merge imputation/scaling lists into a dict or list-of-dicts space."""
            if not step_params:
                return space
            if isinstance(space, list):
                return [{**dict(branch), **step_params} for branch in space]
            merged = dict(space)
            merged.update(step_params)
            return merged

        combined_param_grid = self._model_search_space(reg_name)

        # Add imputation parameters if the method is auto-optimized
        imputation_params = self._imputation_search_space(impute_method)
        if imputation_params is not None:
            combined_param_grid = _merge_step_params_into_search_space(
                combined_param_grid, imputation_params,
            )
            print(f"[DEBUG] Added imputation params for {impute_method}: {list(imputation_params.keys())}")

        from shared.pipeline.scaling import SCALING_OPTIMIZATION_GRIDS
        if scaling_method in SCALING_OPTIMIZATION_GRIDS:
            # Scaling search knobs are categorical-only; keep shared discrete lists.
            scaling_search_params = SCALING_OPTIMIZATION_GRIDS[scaling_method]
            combined_param_grid = _merge_step_params_into_search_space(
                combined_param_grid, scaling_search_params,
            )
            print(f"[DEBUG] Added scaling params for {scaling_method}: {list(scaling_search_params.keys())}")

        with sklearn_search_backend(self.n_jobs_inner) as n_jobs:
            if self.method == SEARCH_METHOD_GRID:
                search_algorithm = GridSearchCV(pipeline, param_grid=combined_param_grid, cv=cv, n_jobs=n_jobs, scoring='neg_mean_squared_error')
            elif self.method == SEARCH_METHOD_RANDOM:
                # Distributional spaces are unbounded; do not Cartesian-cap n_iter.
                if is_distributional_search_space(combined_param_grid):
                    n_iter = coerce_random_search_n_iter(
                        self.random_search_n_iter,
                        default=DEFAULT_RANDOM_SEARCH_N_ITER,
                    )
                    print(
                        f"[SEARCH] {reg_name} RandomizedSearchCV distributional "
                        f"n_iter={n_iter} budget={self.search_budget_profile}"
                    )
                else:
                    n_iter = resolve_random_search_n_iter(
                        self.random_search_n_iter,
                        combined_param_grid,
                        default=DEFAULT_RANDOM_SEARCH_N_ITER,
                    )
                search_algorithm = RandomizedSearchCV(
                    pipeline,
                    param_distributions=combined_param_grid,
                    n_iter=n_iter,
                    cv=cv,
                    n_jobs=n_jobs,
                    scoring='neg_mean_squared_error',
                    random_state=SEED,
                )
            else:
                raise ValueError("Unknown search algorithm")

            try:
                search_algorithm.fit(self.X_train, self.y_train)
            except ValueError as exc:
                reraise_boruta_failure(exc)
                raise
            raise_if_boruta_failed_in_cv(getattr(search_algorithm, 'best_score_', None), feature_selection)

        output_folder = os.path.join(self.output_folder, str(reg_name))
        os.makedirs(output_folder, exist_ok=True)

        combo_impute = combine_imputation_method_strategy(impute_method, impute_strategy)
        pipeline_row = pipeline_row_from_search_combo(
            'regression',
            reg_name,
            feature_selection,
            scaling_method,
            impute_method,
            impute_strategy,
            dimensionality_reduction=dimensionality_reduction,
        )
        export_stem = safe_pipeline_filename_stem(pipeline_row, 'regression')
        train_csv_res, regression_plot_data_train, _selected_features_train = self.evaluate_on_train(
            search_algorithm, feature_selection, output_folder, reg_name, scaling_method, combo_impute, export_stem,
            dimensionality_reduction=dimensionality_reduction,
        )

        test_csv_res = None
        regression_plot_data_test = None
        if self.has_internal_test_split:
            test_csv_res, regression_plot_data_test, _selected_features_test = self.evaluate_on_test(
                search_algorithm, feature_selection, output_folder, reg_name, scaling_method, combo_impute, export_stem,
                dimensionality_reduction=dimensionality_reduction,
            )

        best_params_text = format_best_parameters(getattr(search_algorithm, 'best_params_', None) or {})
        if best_params_text:
            train_csv_res['Best parameters'] = best_params_text
        train_csv_res[SEARCH_CANDIDATES_COLUMN] = search_candidates_evaluated(search_algorithm)
        if svr_variant:
            train_csv_res[SVR_VARIANT_COLUMN] = svr_variant

        # Optional external evaluation and selected features
        external_csv_res = None
        regression_plot_data_external = None
        
        if self.X_external is not None:
            try:
                # Create external folder structure similar to train/test
                external_output_folder = os.path.join(self.external_folder, str(reg_name))
                os.makedirs(external_output_folder, exist_ok=True)
                
                external_csv_res, regression_plot_data_external, _selected_features_external = self.evaluate_on_external(
                    search_algorithm, feature_selection, external_output_folder, reg_name, scaling_method, combo_impute, export_stem,
                    dimensionality_reduction=dimensionality_reduction,
                )
            except Exception as e:
                print(f"[EXTERNAL] External evaluation failed: {e}")

        self.save_result_to_json(
            reg_name, output_folder, feature_selection, scaling_method, impute_method, impute_strategy,
            train_csv_res, test_csv_res, external_csv_res,
            export_stem=export_stem,
            dimensionality_reduction=dimensionality_reduction,
        )
        # External metrics are stored once under external_results in *_results.json.
        # Final_Results_External.csv is still written at merge time for a dedicated table.

        pkl_path = os.path.join(self.output_folder, 'pkl_files')
        os.makedirs(pkl_path, exist_ok=True)
        self.best_estimator = search_algorithm.best_estimator_
        pkl_file_path = pipeline_pkl_save_path(pkl_path, pipeline_row, 'regression')
        from shared.pipeline.pipeline_serialization import save_pipeline_joblib
        save_pipeline_joblib(pkl_file_path, self.best_estimator)
        print(f"[PKL] Saved model to: {pkl_file_path}")

        total_seconds = combination_run_seconds(total_start)
        train_csv_res[RUN_TIME_COLUMN] = total_seconds
        print(
            f"[Timing] {reg_name}, {feature_selection}, {dimensionality_reduction}, "
            f"{scaling_method}, {impute_method}_{impute_strategy}: "
            f"{RUN_TIME_COLUMN}={total_seconds}"
        )

        # Durable per-combo metrics: survive crashes before Final_Results.csv.
        try:
            from shared.search.combo_results_store import (
                merge_combo_metric_dicts,
                write_combo_result,
            )
            _reg_common_keys = [
                'Regressor', 'Cleaning Method', 'Feature Selection',
                'Dimensionality Reduction', 'Feature Pipeline',
                'Imputation Algorithm', 'Scaling Method',
            ]
            combo_row = merge_combo_metric_dicts(
                train_csv_res,
                test_csv_res,
                external_csv_res,
                common_keys=_reg_common_keys,
            )
            write_combo_result(
                self.output_folder,
                export_stem,
                combo_row,
                mode='regression',
            )
        except Exception as exc:
            print(f"[COMBO RESULTS] Failed to persist combo metrics for {export_stem}: {exc}")

        reg_key = export_stem
        plots_written = False
        try:
            plots_written = self._generate_combination_diagnostic_plots(
                reg_key=reg_key,
                reg_name=reg_name,
                output_folder=output_folder,
                regression_plot_data_train=regression_plot_data_train,
                regression_plot_data_test=regression_plot_data_test,
                regression_plot_data_external=regression_plot_data_external,
            )
        except Exception as exc:
            print(f"[PLOTS] Failed to save diagnostic plots for {reg_key}: {exc}")
            import traceback
            traceback.print_exc()

        # Slim IPC payload: y_true/y_pred and selected-feature frames stay in worker
        # (CSV/PNG/NPZ on disk); do not pickle them back to the parent process.
        plot_payload = build_slim_plot_ipc_payload(
            reg_key=reg_key,
            reg_name=reg_name,
            output_folder=output_folder,
            plots_written=plots_written,
            external_csv_res=external_csv_res,
            external_res=external_csv_res,
        )

        return (
            train_csv_res,
            test_csv_res,
            plot_payload,
        )

    def _write_failed_combinations_report(self, failed_rows):
        """Persist failed combinations so users can identify exactly what failed."""
        if not failed_rows:
            return None
        report_path = os.path.join(self.output_folder, REGRESSION_FAILED_COMBINATIONS_FILENAME)
        try:
            cols = [
                'Regressor',
                'Cleaning Method',
                'Feature Selection',
                'Dimensionality Reduction',
                'Imputation Algorithm',
                'Scaling Method',
                EXCEPTION_TYPE_COLUMN,
                STAGE_COLUMN,
                FAILURE_REASON_COLUMN,
            ]
            df = pd.DataFrame([dict(row) for row in failed_rows])
            for col in cols:
                if col not in df.columns:
                    df[col] = ''
            df = df[cols]
            df.to_csv(report_path, index=False)
            print(
                f"[REGRESSION] WARNING: {len(df)} combination(s) failed. "
                f"Report saved: {report_path}"
            )
            return report_path
        except Exception as exc:
            print(f"[REGRESSION] Failed writing {REGRESSION_FAILED_COMBINATIONS_FILENAME}: {exc}")
            return None

    """ Main search function. this function consists of nested for loops to run on different combination of regressors, feature selection, scaling method and imputation method"""
    @measure_runtime
    def search_algorithm(self):
        # Use user-provided configurations instead of hardcoded lists
        fs_algorithms, dr_algorithms = resolve_regression_fs_dr_algorithms(
            self.feature_selection_algorithms,
            self.dimensionality_reduction_algorithms,
        )
        self._resolved_fs_algorithms = fs_algorithms
        self._resolved_dr_algorithms = dr_algorithms
        scaling_methods = self.scaling_methods  # list of (method, params)
        imputation_methods = self.imputation_methods  # list of (strategy, method, params)
        regressors_to_use = self.regressors_to_use  # dict: {name: params}

        combinations = []
        for impute_strategy, impute_method, impute_params in imputation_methods:
            for scaling_method, scaling_params in scaling_methods:
                for feature_selection, fs_params in fs_algorithms:
                    for dimensionality_reduction, dr_params in dr_algorithms:
                        for reg_name, reg_params in regressors_to_use.items():
                            reg = self.regressor_obj.regressors[reg_name]
                            combinations.append((
                                impute_strategy,
                                impute_method,
                                scaling_method,
                                feature_selection,
                                dimensionality_reduction,
                                reg_name,
                                reg,
                            ))
        print(
            f"[REGRESSION] Feature pipeline: {len(fs_algorithms)} selection × "
            f"{len(dr_algorithms)} reduction method(s)"
        )

        run_cfg_path = write_regression_run_config(
            self.output_folder,
            build_regression_run_config(self),
        )
        if run_cfg_path:
            print(f"[CONFIG] Wrote run config: {run_cfg_path}")

        from shared.search.search_progress import (
            init_search_progress,
            raise_if_search_cancelled,
            report_search_post_combo_stage,
            run_combination_with_progress,
        )

        balanced = clamp_parallel_jobs_to_combinations(
            self.n_jobs_outer,
            self.n_jobs_inner,
            len(combinations),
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
        results = run_combinations_with_adaptive_throttle(
            self,
            'regression',
            combinations,
            self.run_single_combination,
            user_max_outer=self.n_jobs_outer,
            adaptive_throttle_enabled=getattr(self, 'adaptive_throttle_enabled', True),
            ram_percent=getattr(self, 'ram_percent', None),
            cpu_percent=getattr(self, 'cpu_percent', None),
            output_folder=self.output_folder,
        )
        raise_if_search_cancelled(self.output_folder)
        report_search_post_combo_stage(
            self.output_folder,
            'Gathering combination results',
            detail='Collecting combination metrics…',
            force_percent=90,
        )

        want_search_plots = self._any_search_saved_plots_requested()
        if want_search_plots:
            enabled = sorted(set(self.selected_plots) & REGRESSION_SEARCH_SAVED_PLOT_TYPES)
            print(
                f"[PLOTS] Search-time diagnostic PNGs enabled (written in workers): "
                f"{enabled}"
            )
        else:
            print(
                "[PLOTS] Skipping search-time diagnostic PNGs "
                "(y_true/y_pred still written to *_plot_cache.npz; "
                "Visualization redraws residuals/Q-Q/etc. live from NPZ; "
                "heatmaps/metrics charts rebuild from Final_Results.csv)"
            )

        # Gather lightweight IPC results only; no second parent-side plot pass.
        failed_rows = []
        for combo, res in zip(combinations, results):
            impute_strategy, impute_method, scaling_method, feature_selection, dimensionality_reduction, reg_name, _reg = combo
            combo_impute = combine_imputation_method_strategy(impute_method, impute_strategy)
            if res is None or is_combo_failure_payload(res):
                fail_fields = failure_fields_from_result(
                    res,
                    imputation_algorithm=combo_impute,
                    feature_selection=feature_selection,
                    scaling_method=scaling_method,
                )
                failed_rows.append({
                    'Regressor': reg_name,
                    'Cleaning Method': self.cleaning_method,
                    'Feature Selection': feature_selection,
                    'Dimensionality Reduction': dimensionality_reduction,
                    'Imputation Algorithm': combo_impute,
                    'Scaling Method': scaling_method,
                    **fail_fields,
                })
                continue
            if not isinstance(res, tuple) or len(res) != 3:
                failed_rows.append({
                    'Regressor': reg_name,
                    'Cleaning Method': self.cleaning_method,
                    'Feature Selection': feature_selection,
                    'Dimensionality Reduction': dimensionality_reduction,
                    'Imputation Algorithm': combo_impute,
                    'Scaling Method': scaling_method,
                    EXCEPTION_TYPE_COLUMN: type(res).__name__,
                    STAGE_COLUMN: 'result gathering',
                    FAILURE_REASON_COLUMN: f'Malformed worker payload: {type(res).__name__}.',
                })
                continue
            train_csv_res, test_csv_res, plot_data = res
            missing_test = test_csv_res is None and self.has_internal_test_split
            missing_external = (
                self.train_on_all_data
                and (plot_data or {}).get('external_csv_res') is None
            )
            if train_csv_res is None or missing_test or missing_external:
                failed_rows.append({
                    'Regressor': reg_name,
                    'Cleaning Method': self.cleaning_method,
                    'Feature Selection': feature_selection,
                    'Dimensionality Reduction': dimensionality_reduction,
                    'Imputation Algorithm': combo_impute,
                    'Scaling Method': scaling_method,
                    EXCEPTION_TYPE_COLUMN: '',
                    STAGE_COLUMN: 'train/test evaluation',
                    FAILURE_REASON_COLUMN: (
                        'Missing External metrics payload (train-on-all-data mode).'
                        if missing_external else
                        'Missing train/test metrics payload (see logs).'
                    ),
                })
                continue
            self.train_results_csv_list.append(train_csv_res)
            if test_csv_res is not None:
                self.test_results_csv_list.append(test_csv_res)

            if plot_data.get('external_csv_res') is not None:
                self.external_results_csv_list.append(plot_data['external_csv_res'])

            if want_search_plots and not plot_data.get('plots_written', False):
                print(
                    f"[PLOTS] Warning: worker did not confirm diagnostic plots for "
                    f"{plot_data.get('reg_key')} (no parent re-plot; arrays not returned via IPC)"
                )
        failed_report = self._write_failed_combinations_report(failed_rows)
        if failed_rows:
            preview = '; '.join(
                f"{r.get('Regressor', '?')} / {r.get('Feature Selection', '?')} / "
                f"{r.get('Dimensionality Reduction', '?')} / "
                f"{r.get('Scaling Method', '?')} / {r.get('Imputation Algorithm', '?')}"
                for r in failed_rows[:5]
            )
            more = '' if len(failed_rows) <= 5 else f" (+{len(failed_rows) - 5} more)"
            print(f"[REGRESSION] Failed combinations: {preview}{more}")
            if failed_report:
                print(f"[REGRESSION] See failed combinations report: {failed_report}")
        total_combinations = len(combinations)
        failed_ratio = (len(failed_rows) / total_combinations) if total_combinations else 0.0
        if failed_ratio > REGRESSION_FAILED_COMBINATIONS_ABORT_THRESHOLD:
            pct = round(failed_ratio * 100.0, 1)
            tail = f" See {failed_report} for failed combinations." if failed_report else ""
            raise RuntimeError(
                f"Aborting regression search: {len(failed_rows)}/{total_combinations} "
                f"combinations failed ({pct}%), exceeding the "
                f"{int(REGRESSION_FAILED_COMBINATIONS_ABORT_THRESHOLD * 100)}% limit."
                + tail
            )

    def _evaluate_internal_split(
        self,
        search_algorithm,
        feature_selection,
        output_folder,
        reg_name,
        scaling_method,
        imputation_method,
        export_stem,
        *,
        split: str,
        X,
        y,
        sample_ids,
        write_importance: bool = False,
        dimensionality_reduction: str = FEATURE_PIPELINE_METHOD_NONE,
    ):
        """Shared Train/Test evaluation: metrics, selected-features CSV, optional importance."""
        split_label = (
            f'{reg_name} {feature_selection} {dimensionality_reduction} '
            f'{scaling_method} {imputation_method}'
        )
        y_pred = search_algorithm.predict(X)
        imputed_df = impute_feature_frame(search_algorithm, X)
        export_df, selected_features = build_selected_features_export(
            search_algorithm,
            imputed_df,
            y,
            sample_ids=sample_ids,
        )
        n_features = model_input_feature_count(
            search_algorithm, len(selected_features) if selected_features else X.shape[1],
        )
        metrics = compute_regression_metrics(
            y,
            y_pred,
            n_features=n_features,
        )
        result_row = build_regression_result_row(
            reg_name=reg_name,
            cleaning_method=self.cleaning_method,
            feature_selection=feature_selection,
            dimensionality_reduction=dimensionality_reduction,
            imputation_label=imputation_method,
            scaling_method=scaling_method,
            split=split,
            metrics=metrics,
        )
        if split == 'Train':
            log_selected_features(feature_selection, selected_features, imputed_df.shape[1])
            result_row[SELECTED_FEATURES_COLUMN] = len(selected_features or [])
            # neg_mean_squared_error: higher (closer to 0) is better, same
            # direction GridSearchCV/RandomizedSearchCV used to pick best_params_.
            result_row['CV Score'] = float(getattr(search_algorithm, 'best_score_', float('nan')))
            from shared.results.results_format import CLASSIFICATION_REGRESSION_CV_SD_COLUMN, cv_score_sd_from_search
            result_row[CLASSIFICATION_REGRESSION_CV_SD_COLUMN] = cv_score_sd_from_search(search_algorithm)
        # Same backend guard as classification/survival (frozen worker processes).
        with sklearn_search_backend(getattr(self, 'n_jobs_inner', None)):
            attach_regression_bootstrap_ci_columns(
                result_row,
                y,
                y_pred,
                split,
                n_features=n_features,
                bootstrap_ci=getattr(self, 'bootstrap_ci', False),
                bootstrap_iterations=getattr(
                    self, 'bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS,
                ),
                random_state=0 if str(split).strip().title() == 'Train' else 1,
                n_jobs=bootstrap_n_jobs(
                    getattr(self, 'n_jobs_inner', None), getattr(self, 'n_jobs_outer', None),
                ),
            )
        export_df.to_csv(
            os.path.join(output_folder, f"{export_stem} selected features {split.lower()}.csv"),
            index=False,
        )

        if write_importance:
            try:
                written = write_regressor_feature_importance_txt(
                    search_algorithm,
                    selected_features,
                    output_folder,
                    export_stem,
                )
                if written:
                    print(f"[FEATURES] Wrote feature importance ranking: {written}")
                else:
                    print(
                        f"[FEATURES] No importance file for {split_label}: model has neither "
                        f"feature_importances_ nor coef_ (e.g. KNN / RBF SVR / MLP)."
                    )
            except AttributeError as exc:
                print(f"Error accessing feature importances for {split_label}: {exc}")

        return result_row, {'y_true': y, 'y_pred': y_pred}, export_df

    def evaluate_on_train(self, search_algorithm, feature_selection, output_folder, reg_name, scaling_method, imputation_method, export_stem='', dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE):
        """Evaluate the fitted pipeline on the training split.

        Calls ``_evaluate_internal_split`` with the appropriate split label,
        X/y data, and sample IDs.
        """
        return self._evaluate_internal_split(
            search_algorithm, feature_selection, output_folder, reg_name,
            scaling_method, imputation_method, export_stem,
            split='Train',
            X=self.X_train,
            y=self.y_train,
            sample_ids=getattr(self, 'sample_id_train', None),
            write_importance=True,
            dimensionality_reduction=dimensionality_reduction,
        )

    def evaluate_on_test(self, search_algorithm, feature_selection, output_folder, reg_name, scaling_method, imputation_method, export_stem='', dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE):
        """Evaluate the fitted pipeline on the held-out test split.

        Calls ``_evaluate_internal_split`` with the appropriate split label,
        X/y data, and sample IDs.
        """
        return self._evaluate_internal_split(
            search_algorithm, feature_selection, output_folder, reg_name,
            scaling_method, imputation_method, export_stem,
            split='Test',
            X=self.X_test,
            y=self.y_test,
            sample_ids=getattr(self, 'sample_id_test', None),
            write_importance=False,
            dimensionality_reduction=dimensionality_reduction,
        )

    def evaluate_on_external(self, search_algorithm, feature_selection, output_folder, reg_name, scaling_method, imputation_method, export_stem='', dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE):
        """Apply the trained pipeline to external data and calculate metrics when labels exist."""
        if self.X_external is None or self.external_folder is None:
            print(f"[EXTERNAL] Skipping external evaluation - no external data or folder")
            return None, None, None

        reg = f'{reg_name} {feature_selection} {dimensionality_reduction} {scaling_method} {imputation_method}'
        # Align external features to training feature columns before passing to the pipeline.
        # Extra columns in the external data are dropped; missing columns are padded with NaN
        # (the imputation step inside the pipeline will fill them).
        train_feature_cols = list(self.X_train.columns)
        X_ext_for_predict = self.X_external.reindex(columns=train_feature_cols)
        _missing_cols = [c for c in train_feature_cols if c not in self.X_external.columns]
        _extra_cols = [c for c in self.X_external.columns if c not in train_feature_cols]
        if _missing_cols:
            print(f"[EXTERNAL] {len(_missing_cols)} training feature(s) missing from external data - padded with NaN: {_missing_cols}")
        if _extra_cols:
            print(f"[EXTERNAL] {len(_extra_cols)} extra column(s) in external data not in training set - dropped: {_extra_cols}")

        y_pred_external = search_algorithm.predict(X_ext_for_predict)

        # Pre-scale selected-features export (impute-only matrix), matching train/test
        # and Classification's evaluate_on_external. Applying impute+scale here would make
        # interpretability (which re-applies the full impute, scale and select transform,
        # assuming pre-scale input like train/test) silently double-scale external data.
        imputed_df_ext = impute_feature_frame(search_algorithm, X_ext_for_predict, train_feature_cols)
        selected_values_ext, selected_cols = build_selected_features_export(
            search_algorithm,
            imputed_df_ext,
            sample_ids=getattr(self, 'sample_id_external', None),
            prediction=y_pred_external,
            true_label=self.y_external if self.y_external is not None else None,
        )
        selected_values_ext.to_csv(
            os.path.join(output_folder, f"{export_stem} selected features external.csv"),
            index=False,
        )

        if self.y_external is not None:
            n_features_external = model_input_feature_count(
                search_algorithm, len(selected_cols) if selected_cols else len(train_feature_cols),
            )
            metrics = compute_regression_metrics(
                self.y_external,
                y_pred_external,
                n_features=n_features_external,
            )
            external_csv_res = build_regression_result_row(
                reg_name=reg_name,
                cleaning_method=self.cleaning_method,
                feature_selection=feature_selection,
                dimensionality_reduction=dimensionality_reduction,
                imputation_label=imputation_method,
                scaling_method=scaling_method,
                split='External',
                metrics=metrics,
            )
            with sklearn_search_backend(getattr(self, 'n_jobs_inner', None)):
                attach_regression_bootstrap_ci_columns(
                    external_csv_res,
                    self.y_external,
                    y_pred_external,
                    'External',
                    n_features=n_features_external,
                    bootstrap_ci=getattr(self, 'bootstrap_ci', False),
                    bootstrap_iterations=getattr(
                        self, 'bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS,
                    ),
                    random_state=2,
                    n_jobs=bootstrap_n_jobs(
                        getattr(self, 'n_jobs_inner', None), getattr(self, 'n_jobs_outer', None),
                    ),
                )
            regression_plot_data_external = {
                'y_true': self.y_external,
                'y_pred': y_pred_external,
            }
        else:
            external_csv_res = build_regression_result_row(
                reg_name=reg_name,
                cleaning_method=self.cleaning_method,
                feature_selection=feature_selection,
                dimensionality_reduction=dimensionality_reduction,
                imputation_label=imputation_method,
                scaling_method=scaling_method,
                split='External',
                note='No true labels available for external data - only predictions generated',
            )
            regression_plot_data_external = None

        print(f"[EXTERNAL] External evaluation completed for {reg}")
        return external_csv_res, regression_plot_data_external, selected_values_ext

    def _model_search_space(self, reg_name):
        """Regressor search space actually searched: Grid Search discrete lists or Random
        Search distributions, after the search budget (SVR variant by training size)."""
        svr_variant = (
            svr_variant_for_training_size(len(self.X_train)) if reg_name == SVR_MODEL_NAME else None
        )
        if self.method == SEARCH_METHOD_RANDOM:
            raw_space = (
                svr_param_distributions(svr_variant) if svr_variant
                else self.regressor_obj.param_distributions.get(reg_name)
            )
            if raw_space is None:
                raw_space = self.regressor_obj.param_grids[reg_name]
            space = apply_search_budget_to_param_distributions(raw_space, self.search_budget_profile)
        else:
            space = apply_search_budget_to_param_grid(
                svr_param_grid(svr_variant) if svr_variant else self.regressor_obj.param_grids[reg_name].copy(),
                self.search_budget_profile,
            )
        # User More Configs pins stay fixed; the rest of the grid is searched.
        return pin_user_params_in_search_space(
            space, (self.regressors_to_use or {}).get(reg_name),
        )

    def _imputation_search_space(self, impute_method):
        """Imputation hyperparameters searched for this method (None if not tuned)."""
        from shared.pipeline.imputation import IMPUTATION_OPTIMIZATION_GRIDS

        if impute_method not in IMPUTATION_OPTIMIZATION_GRIDS:
            return None
        if self.method == SEARCH_METHOD_RANDOM and impute_method in REGRESSION_IMPUTATION_RANDOM_DISTRIBUTIONS:
            return apply_search_budget_to_param_distributions(
                REGRESSION_IMPUTATION_RANDOM_DISTRIBUTIONS[impute_method], self.search_budget_profile,
            )
        return IMPUTATION_OPTIMIZATION_GRIDS[impute_method]

    def save_result_to_json(
        self,
        reg_name,
        output_folder,
        feature_selection,
        scaling_method,
        impute_method,
        impute_strategy,
        train_result,
        test_result,
        external_result=None,
        *,
        export_stem: str = '',
        dimensionality_reduction: str = FEATURE_PIPELINE_METHOD_NONE,
    ):
        """Save train/test/(optional external) metrics once per combo JSON."""
        if not export_stem:
            pipeline_row = pipeline_row_from_search_combo(
                'regression',
                reg_name,
                feature_selection,
                scaling_method,
                impute_method,
                impute_strategy,
                dimensionality_reduction=dimensionality_reduction,
            )
            export_stem = safe_pipeline_filename_stem(pipeline_row, 'regression')
        filename = os.path.join(output_folder, f"{export_stem}_results.json")

        # Combo identity only; full catalogs live in regression_run_config.json.
        specific_config = {
            'regressor': reg_name,
            'feature_selection': feature_selection,
            'dimensionality_reduction': dimensionality_reduction,
            'scaling_method': scaling_method,
            'imputation_method': impute_method,
            'imputation_strategy': impute_strategy,
            'cleaning_method': self.cleaning_method,
            'search_method': self.method,
            'output_folder': self.output_folder,
            'train_pct': self.train_pct,
            'test_pct': self.test_pct,
            'train_on_all_data': bool(getattr(self, 'train_on_all_data', False)),
        }
        combined_results = {
            'configuration': {
                'specific_combination': specific_config,
                'run_config_file': REGRESSION_RUN_CONFIG_FILENAME,
            },
            'training_results': dict(train_result or {}),
        }
        if test_result is not None:
            combined_results['testing_results'] = dict(test_result)
        if external_result is not None:
            combined_results['external_results'] = dict(external_result)

        with open(filename, "w") as json_file:
            from shared.results.results_format import to_json_serializable
            json.dump(to_json_serializable(combined_results), json_file, indent=4)

        print(f"[JSON] Saved results for {reg_name} + {feature_selection} + {dimensionality_reduction} + {scaling_method} + {impute_method}_{impute_strategy}")

    """Save the final results in a .csv file and plot outputs in different heatmap plots"""
    def merge_and_save_to_csv(self):
        common_keys = [
            'Regressor', 'Cleaning Method', 'Feature Selection',
            'Dimensionality Reduction', 'Feature Pipeline',
            'Imputation Algorithm', 'Scaling Method',
        ]
        required_train_metrics = [
            'MAE Train', 'MedAE Train', 'Max Error Train',
            'RMSE Train', 'MSLE Train', 'RMSLE Train',
            'R² Train', 'Adjusted R² Train', 'Explained Variance Train',
            'Pearson Corr Train', 'Spearman Corr Train',
            'CCC Train', 'Mean Residual (Bias) Train',
            'MAPE Train', 'sMAPE Train',
        ]
        required_test_metrics = [
            'MAE Test', 'MedAE Test', 'Max Error Test',
            'RMSE Test', 'MSLE Test', 'RMSLE Test',
            'R² Test', 'Adjusted R² Test', 'Explained Variance Test',
            'Pearson Corr Test', 'Spearman Corr Test',
            'CCC Test', 'Mean Residual (Bias) Test',
            'MAPE Test', 'sMAPE Test',
        ]
        all_required_metrics = list(required_train_metrics)
        if self.has_internal_test_split:
            all_required_metrics.extend(required_test_metrics)

        from shared.search.combo_results_store import dataframe_from_combo_results, write_final_results_csv

        combined_df = dataframe_from_combo_results(self.output_folder)
        if combined_df is not None and not combined_df.empty:
            print(
                f"[CSV SAVE] Rebuilding Final_Results.csv from "
                f"{len(combined_df)} durable combo_results JSON file(s)"
            )
            if set(common_keys).issubset(combined_df.columns):
                combined_df = combined_df.drop_duplicates(subset=list(common_keys))
        else:
            train_df = pd.DataFrame(self.train_results_csv_list)

            # Verify that regression metrics are present in train data
            missing_train = [m for m in required_train_metrics if m not in train_df.columns]
            if missing_train:
                print(f"[WARNING] Missing train metrics in train results: {missing_train}")
            else:
                print(f"[VERIFY] All required train metrics present: {required_train_metrics}")

            if self.has_internal_test_split:
                test_df = pd.DataFrame(self.test_results_csv_list)
                missing_test = [m for m in required_test_metrics if m not in test_df.columns]
                if missing_test:
                    print(f"[WARNING] Missing test metrics in test results: {missing_test}")
                else:
                    print(f"[VERIFY] All required test metrics present: {required_test_metrics}")

                missing_keys_train = [k for k in common_keys if k not in train_df.columns]
                missing_keys_test = [k for k in common_keys if k not in test_df.columns]
                if missing_keys_train:
                    print(f"[ERROR] Missing common keys in train_df: {missing_keys_train}")
                if missing_keys_test:
                    print(f"[ERROR] Missing common keys in test_df: {missing_keys_test}")

                combined_df = pd.merge(
                    train_df, test_df, on=common_keys, suffixes=('_train', '_test'), how='outer',
                )
            else:
                combined_df = train_df
                missing_keys_train = [k for k in common_keys if k not in train_df.columns]
                if missing_keys_train:
                    print(f"[ERROR] Missing common keys in train_df: {missing_keys_train}")
                print("[CSV SAVE] No internal Test split — merging Train with External only")

            # Verify all required metrics are present after merge
            missing_after_merge = [m for m in all_required_metrics if m not in combined_df.columns]
            if missing_after_merge:
                print(f"[WARNING] Missing metrics after merge: {missing_after_merge}")
                print(f"[DEBUG] Available columns after merge: {list(combined_df.columns)}")
            else:
                print(f"[VERIFY] All required metrics present after merge: {all_required_metrics}")

            # Verify common keys are still present
            missing_common = [k for k in common_keys if k not in combined_df.columns]
            if missing_common:
                print(f"[ERROR] Common keys missing after merge: {missing_common}")

            # Add external results if available
            if self.external_results_csv_list:
                external_df = pd.DataFrame(self.external_results_csv_list)
                # Verify external metrics
                required_external_metrics = [
                    'MAE External', 'MedAE External', 'Max Error External',
                    'RMSE External', 'MSLE External', 'RMSLE External',
                    'R² External', 'Adjusted R² External', 'Explained Variance External',
                    'Pearson Corr External', 'Spearman Corr External',
                    'CCC External', 'Mean Residual (Bias) External',
                    'MAPE External', 'sMAPE External',
                ]
                present_external = [m for m in required_external_metrics if m in external_df.columns]
                absent_external = [m for m in required_external_metrics if m not in external_df.columns]
                if present_external:
                    print(f"[VERIFY] External metrics present: {present_external}")
                if absent_external:
                    print(f"[WARNING] External metrics missing from external results: {absent_external}")

                combined_df = pd.merge(
                    combined_df, external_df, on=common_keys, suffixes=('', '_external'), how='left',
                )

            """Remove duplicate rows based on common keys"""
            initial_rows = len(combined_df)
            combined_df.drop_duplicates(subset=common_keys, inplace=True)
            final_rows = len(combined_df)
            if initial_rows != final_rows:
                print(f"[INFO] Removed {initial_rows - final_rows} duplicate rows")

        # Ensure column order: common keys first, then train metrics, then test metrics, then external metrics
        column_order = common_keys.copy()
        column_order.extend([col for col in combined_df.columns if 'Train' in col and col not in column_order])
        column_order.extend([col for col in combined_df.columns if 'Test' in col and col not in column_order])
        column_order.extend([col for col in combined_df.columns if 'External' in col and col not in column_order])
        # Add any remaining columns
        column_order.extend([col for col in combined_df.columns if col not in column_order])

        combined_df = combined_df[column_order]
        combined_df = normalize_regression_results_dataframe(combined_df)

        from shared.search.search_progress import report_search_post_combo_stage
        report_search_post_combo_stage(
            self.output_folder,
            'Writing Final_Results.csv',
            detail='Saving Final_Results.csv…',
            force_percent=92,
        )
        filepath = write_final_results_csv(combined_df, self.output_folder)
        
        # Print detailed confirmation
        print(f"[CSV SAVE] Successfully saved Final_Results.csv to: {filepath}")
        print(f"[CSV SAVE] Total rows: {len(combined_df)}, Total columns: {len(combined_df.columns)}")
        print(f"[CSV SAVE] Columns saved: {list(combined_df.columns)}")
        
        # Final verification - check all required metrics
        verification_passed = True
        missing_metrics = []
        for metric in all_required_metrics:
            if metric not in combined_df.columns:
                missing_metrics.append(metric)
                verification_passed = False
        
        if verification_passed:
            print(f"[CSV SAVE] All required regression metrics verified in Final_Results.csv")
            print(f"[CSV SAVE] Metrics available for visualization: {all_required_metrics}")
        else:
            print(f"[CSV SAVE ERROR] Missing required metrics: {missing_metrics}")
            print(f"[CSV SAVE WARNING] Some regression metric columns may be missing in Final_Results.csv")
            print(f"[CSV SAVE] Available columns: {list(combined_df.columns)}")
        if self.train_on_all_data and 'MAE External' not in combined_df.columns and 'R² External' not in combined_df.columns:
            print("[WARNING] 'MAE External' / 'R² External' not found in merged DataFrame!")
        
        # Additional check: verify data types
        for metric in all_required_metrics:
            if metric in combined_df.columns:
                non_null_count = combined_df[metric].notna().sum()
                print(f"[CSV SAVE] {metric}: {non_null_count}/{len(combined_df)} non-null values")

        """Plots the results in different heatmap plots (conditional based on user selection)"""
        # Heatmaps are CSV-rebuildable in Visualization; never written at search time.
        print(
            "[PLOTS] Heatmaps skipped at search time "
            "(Visualization rebuilds them from Final_Results.csv)"
        )

        # Save external results CSV if external data was evaluated
        if self.external_results_csv_list:
            self.save_external_results_csv()

    """Save external results in a separate CSV file in the external folder"""
    def save_external_results_csv(self):
        """Save external evaluation results in a dedicated CSV file"""
        try:
            external_df = pd.DataFrame(self.external_results_csv_list)
            
            # Create external folder if it doesn't exist
            external_folder = os.path.join(self.output_folder, 'external_folder')
            os.makedirs(external_folder, exist_ok=True)
            
            # Save external results CSV
            external_filename = "Final_Results_External.csv"
            external_filepath = os.path.join(external_folder, external_filename)
            external_df.to_csv(external_filepath, index=False)
            
            print(f"[EXTERNAL] External results saved to: {external_filepath}")
            print(f"[EXTERNAL] External results shape: {external_df.shape}")
            
        except Exception as e:
            print(f"[EXTERNAL] Error saving external results CSV: {e}")


_SELECTOR_PARAM_STRIP_KEYS = frozenset({
    'n_features',
    *FEATURE_COUNT_PARAM_KEY.values(),
    *FEATURE_SELECTION_UI_STRIP_KEYS,
})


def _strip_selector_step_params(params) -> dict:
    """Drop GUI / count keys so FeatureSelector kwargs stay sklearn-safe."""
    return {
        key: value
        for key, value in dict(params or {}).items()
        if key not in _SELECTOR_PARAM_STRIP_KEYS
    }


""" A pipeline to have different regressors and feature selection and imputation and scaling algorithms.

    Builds a pipeline with the given imputation strategy, method, scaling method,
    feature selection, dimensionality reduction, regressor name, and regressor object.
    """
class MainPipeline:
    @staticmethod
    def _resolve_fs_dr_steps(
        feature_selection,
        fs_params,
        n_features,
        dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE,
        dr_params=None,
        dr_n_features=None,
    ):
        """
        Resolve FS/DR method names for the sequential pipeline.

        Transitional routing: until search wires a separate DR list, callers may
        still pass PCA/ICA/Kernel PCA as ``feature_selection``. Those are moved
        to the DR step when DR is still None.
        """
        fs_method = str(feature_selection or FEATURE_PIPELINE_METHOD_NONE)
        fs_params = dict(fs_params or {})
        dr_method = str(
            dimensionality_reduction
            if dimensionality_reduction is not None
            else FEATURE_PIPELINE_METHOD_NONE
        )
        dr_params = dict(dr_params or {})
        fs_n = n_features
        dr_n = dr_n_features if dr_n_features is not None else n_features

        if (
            fs_method in REGRESSION_DIM_REDUCTION_METHODS
            and fs_method != FEATURE_PIPELINE_METHOD_NONE
        ):
            if dr_method in (FEATURE_PIPELINE_METHOD_NONE, '', 'none'):
                dr_method = fs_method
                dr_params = dict(fs_params)
                dr_n = fs_n
                fs_method = FEATURE_PIPELINE_METHOD_NONE
                fs_params = {}
                fs_n = 'max'
            else:
                raise ValueError(
                    f'Cannot use {fs_method!r} as Feature Selection when '
                    f'Dimensionality Reduction is already {dr_method!r}.'
                )

        if fs_method not in REGRESSION_FEATURE_SELECTION_METHODS:
            raise ValueError(
                f'Feature selection method {fs_method!r} is not allowed for Regression. '
                f'Use one of: {list(REGRESSION_FEATURE_SELECTION_METHODS)}'
            )
        if dr_method not in REGRESSION_DIM_REDUCTION_METHODS:
            raise ValueError(
                f'Dimensionality reduction method {dr_method!r} is not allowed for Regression. '
                f'Use one of: {list(REGRESSION_DIM_REDUCTION_METHODS)}'
            )
        return fs_method, fs_params, fs_n, dr_method, dr_params, dr_n

    @staticmethod
    def get_pipeline(
        impute_strategy,
        impute_method,
        impute_params,
        scaling_method,
        scaling_params,
        feature_selection,
        fs_params,
        regressor,
        n_features,
        dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE,
        dr_params=None,
        dr_n_features=None,
        memory=None,
        cleaning_feature_level_method=None,
        cleaning_run_kwargs=None,
        categorical_groups=None,
        correlation=None,
    ):
        # Defensive: Ensure all params are dicts and log if any are missing
        impute_params = impute_params or {}
        scaling_params = scaling_params or {}
        fs_params = fs_params or {}
        cleaning_run_kwargs = dict(cleaning_run_kwargs or {})
        if not impute_params:
            print(f"[WARNING] No imputation params provided for {impute_strategy}, {impute_method}")
        from shared.pipeline.scaling import SCALING_OPTIMIZATION_GRIDS
        if not scaling_params and scaling_method not in SCALING_OPTIMIZATION_GRIDS:
            print(f"[WARNING] No scaling params provided for {scaling_method}")
        (
            fs_method,
            fs_params_resolved,
            fs_n,
            dr_method,
            dr_params_resolved,
            dr_n,
        ) = MainPipeline._resolve_fs_dr_steps(
            feature_selection,
            fs_params,
            n_features,
            dimensionality_reduction=dimensionality_reduction,
            dr_params=dr_params,
            dr_n_features=dr_n_features,
        )
        if not fs_params_resolved and fs_method != FEATURE_SELECTION_METHOD_NONE:
            print(f"[WARNING] No feature selection params provided for {fs_method}")
        if not dr_params_resolved and dr_method != FEATURE_SELECTION_METHOD_NONE:
            print(f"[WARNING] No dimensionality reduction params provided for {dr_method}")
        # Remove 'strategy' and 'method' if present to avoid duplicate keyword arguments
        impute_params = {k: v for k, v in impute_params.items() if k not in ['strategy', 'method']}
        fs_kwargs = _strip_selector_step_params(fs_params_resolved)
        dr_kwargs = _strip_selector_step_params(dr_params_resolved)

        from shared.data.data_clean import build_pre_imputation_steps

        cleaning_steps, needs_outlier_sampler = build_pre_imputation_steps(
            method=cleaning_feature_level_method,
            categorical_groups=categorical_groups,
            correlation=correlation,
            **cleaning_run_kwargs,
        )
        steps = list(cleaning_steps) + [
            ('imputation_method', imputation(strategy=impute_strategy, method=impute_method, **impute_params)),
            ('scaling_method', make_scaling(method=scaling_method, **scaling_params)),
            (
                'feature_selection',
                FeatureSelector(
                    method=fs_method,
                    n_features=fs_n,
                    task_type='regression',
                    **fs_kwargs,
                ),
            ),
            (
                'dimensionality_reduction',
                FeatureSelector(
                    method=dr_method,
                    n_features=dr_n,
                    task_type='regression',
                    **dr_kwargs,
                ),
            ),
            ("regressor", regressor),
        ]
        if needs_outlier_sampler:
            try:
                from imblearn.pipeline import Pipeline as ImbPipeline
            except ImportError as exc:
                raise ImportError(
                    "Outlier row sampling requires imbalanced-learn. "
                    "Install it with: pip install imbalanced-learn",
                ) from exc
            return ImbPipeline(steps=steps, memory=memory)
        return Pipeline(steps=steps, memory=memory)

def main_search(output_folder, imputation_methods, scaling_methods, feature_selection_algorithms, regressors_to_use, search_method='RandomSearchCV', train_pct=80, test_pct=20, selected_plots=None, cleaning_method=None, cleaning_detail=None, cleaning_feature_level_method=None, cleaning_run_kwargs=None, target_column='class', cv_splits=5, cv_method='ShuffleSplit', external_test_path=None, correlation_analysis=False, correlation_method='pearson', correlation_threshold=0.99, search_budget_profile=None, random_search_n_iter=None, n_jobs_outer=None, n_jobs_inner=None, n_jobs_outer_ram_cap=None, cpu_budget=None, blas_threads=None, adaptive_throttle_enabled=True, ram_percent=None, cpu_percent=None, bootstrap_ci=False, bootstrap_iterations=DEFAULT_BOOTSTRAP_ITERATIONS, train_on_all_data=False, dimensionality_reduction_algorithms=None):
    logging.basicConfig(level=logging.INFO)
    search = SearchMethod(
        output_folder=output_folder,
        imputation_methods=imputation_methods,
        scaling_methods=scaling_methods,
        feature_selection_algorithms=feature_selection_algorithms,
        dimensionality_reduction_algorithms=dimensionality_reduction_algorithms,
        regressors_to_use=regressors_to_use,
        search_method=search_method,
        train_pct=train_pct,
        test_pct=test_pct,
        selected_plots=selected_plots,
        cleaning_method=cleaning_method,
        cleaning_detail=cleaning_detail,
        cleaning_feature_level_method=cleaning_feature_level_method,
        cleaning_run_kwargs=cleaning_run_kwargs,
        target_column=target_column,
        cv_splits=cv_splits,
        cv_method=cv_method,
        external_path=external_test_path,
        correlation_analysis=correlation_analysis,
        correlation_method=correlation_method,
        correlation_threshold=correlation_threshold,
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
        bootstrap_ci=bootstrap_ci,
        bootstrap_iterations=bootstrap_iterations,
        train_on_all_data=train_on_all_data,
    )
    search.merge_and_save_to_csv()

    # Heatmaps are CSV-rebuildable in Visualization; do not
    # reload Final_Results.csv or rebuild pipeline dicts at search end.
    from shared.search.search_progress import report_search_post_combo_stage
    report_search_post_combo_stage(
        output_folder,
        'Shutting down search workers',
        detail='Releasing parallel workers so the procedure can finish…',
        force_percent=94,
    )
    shutdown_parallel_workers(kill=True)

