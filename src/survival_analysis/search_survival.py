# -*- coding: utf-8 -*-
"""
Combinatorial survival search; mirrors regression.search_regression.

Pipeline: imputation x scaling x feature selection x survival model
Primary metric: concordance index (C-index) on held-out data.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')
try:
    import matplotlib
    matplotlib.use('Agg')
except Exception:
    pass

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from loguru import logger
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    ShuffleSplit,
    KFold,
    LeaveOneOut,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SURVIVAL_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_CODE_DIR, _SURVIVAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from classification.classification_split import (  # noqa: E402
    MISSING_EXTERNAL_SURVIVAL_OUTCOMES_FOR_TRAIN_ON_ALL_MESSAGE,
    has_internal_test_split as split_has_internal_test,
    resolve_split_percentages,
    train_on_all_data_enabled,
)
from shared.pipeline.feature_selector import (  # noqa: E402
    FeatureSelector,
    FEATURE_COUNT_PARAM_KEY,
    FEATURE_SELECTION_METHOD_NONE,
    FEATURE_SELECTION_UI_STRIP_KEYS,
    SURVIVAL_DIM_REDUCTION_METHODS,
    merge_feature_selection_params,
    SELECTED_FEATURES_COLUMN,
    log_selected_features,
    raise_if_boruta_failed_in_cv,
    reraise_boruta_failure,
)
from shared.search.parallel_config import (  # noqa: E402
    clamp_parallel_jobs_to_combinations,
    joblib_parallel_kwargs,
    log_parallel_mode_once,
    run_combinations_with_adaptive_throttle,
    shutdown_parallel_workers,
    sklearn_search_backend,
    bootstrap_n_jobs,
)
from shared.pipeline.imputation import imputation  # noqa: E402
from shared.results.run_config_report import SEARCH_CANDIDATES_COLUMN, search_candidates_evaluated
from shared.pipeline.scaling import make_scaling  # noqa: E402
from survival_validation import (  # noqa: E402
    SurvivalColumnRoles,
    build_survival_frame,
    can_stratify_on_events,
    EventStratifiedCV,
    log_cv_fold_event_warnings,
    log_survival_split_warnings,
    resolve_roles_duration_unit,
    split_event_summary_result_columns,
    stratified_train_test_indices,
    survival_split_event_summary,
    train_test_frac_from_pcts,
)
from survival_config import (  # noqa: E402
    CSV_REBUILDABLE_PLOT_TYPES,
    CV_HARRELL_C_INDEX_COLUMN,
    CV_UNDEFINED_FOLDS_COLUMN,
    DEFAULT_EVENT_POSITIVE,
    DEFAULT_EVAL_TIMES,
    LIFELINES_AFT_MODEL_NAMES,
    MIN_EVENTS_PER_SPLIT_WARNING,
    SKSURV_GRADIENT_BOOSTING_MODEL_NAMES,
    SKSURV_ML_MODEL_NAMES,
    SKSURV_TREE_MODEL_NAMES,
    SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
    SURVIVAL_RANDOM_STATE,
    SKSURV_SVM_MODEL_NAMES,
    constrain_ssvm_param_grid,
    descriptive_pipeline_step_labels,
    format_stratified_kfold_recommendation,
    sanitize_ssvm_best_params,
    should_recommend_stratified_kfold,
    survival_cohort_size_bucket,
    format_applicable_metrics,
)
from survival_artifacts import cleanup_legacy_combo_results_json  # noqa: E402
from survival_model_export import (  # noqa: E402
    build_selected_features_table,
    export_pipeline_outputs_for_interpretability,
    selected_features_and_input_count,
    export_selected_features_csv,
    model_output_dir,
    pipeline_storage_id,
    save_aft_coefficients_json,
    save_cox_coefficients_json,
    save_weibull_aft_coefficients_json,
)
from survival_estimator import (  # noqa: E402
    SurvivalMainPipeline,
    build_survival_estimator,
    build_survival_y_frame,
    concordance_index_score,
)
from survival_metrics import (  # noqa: E402
    build_kaplan_meier_combo_metrics,
    build_nelson_aalen_combo_metrics,
    compute_sksurv_tree_fit_metrics,
    cv_defined_fold_mask,
    cv_scores_over_defined_folds,
    make_cv_refit_over_defined_folds,
    log_sksurv_evaluation_summary,
    prepare_aft_diagnostics,
    prepare_cox_ph_diagnostics,
    evaluate_external_cohort,
    evaluate_pipeline_splits,
    harrell_c_index,
    log_survival_cohort_eval_context,
    log_survival_cv_best_score,
    metrics_to_result_columns,
)
from survival_results_format import (  # noqa: E402
    format_best_parameters,
    format_final_results_dataframe,
    apply_primary_c_index_aliases,
    enrich_survival_results_dataframe,
)
from survival_plots import SurvivalPlots  # noqa: E402
from shared.results.abbreviations import combine_imputation_method_strategy  # noqa: E402
from shared.search.search_failures import (  # noqa: E402
    EXCEPTION_TYPE_COLUMN,
    FAILURE_REASON_COLUMN,
    STAGE_COLUMN,
    failure_fields_from_result,
    is_combo_failure_payload,
)


def _annotate_applicable_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add catalog-driven Applicable Metrics column (after Survival Model)."""
    if df.empty or 'Survival Model' not in df.columns:
        return df
    out = df.copy()
    out['Applicable Metrics'] = out['Survival Model'].astype(str).map(format_applicable_metrics)
    cols = [c for c in out.columns if c != 'Applicable Metrics']
    if 'Survival Model' in cols:
        idx = cols.index('Survival Model') + 1
        cols.insert(idx, 'Applicable Metrics')
        out = out[cols]
    return out


def measure_runtime(func):
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        print(f"Runtime for {func.__name__}: {round(time.perf_counter() - start_time, 3)} seconds")
        return result
    return wrapper


def load_dataframe_from_output_dir(output_dir: str) -> Optional[pd.DataFrame]:
    input_path = os.path.join(output_dir, 'final_file.csv')
    if not os.path.exists(input_path):
        logging.error(f"File not found: {input_path}")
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
        return df
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        return None


from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_METHOD_GRID, SEARCH_METHOD_RANDOM, normalize_search_method,
    CV_METHOD_SHUFFLE_SPLIT, CV_METHOD_K_FOLD, CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_STRATIFIED_SHUFFLE_SPLIT, SHUFFLE_SPLIT_TEST_SIZE,
    CV_METHOD_LEAVE_ONE_OUT, normalize_cv_method,
    DEFAULT_SEARCH_BUDGET_PROFILE, normalize_search_budget_profile,
    DEFAULT_RANDOM_SEARCH_N_ITER, resolve_random_search_n_iter,
    coerce_random_search_n_iter,
    pin_user_params_in_search_space,
)
from shared.results.bootstrap_ci import DEFAULT_BOOTSTRAP_ITERATIONS, MIN_BOOTSTRAP_ITERATIONS
from survival_models import (  # noqa: E402
    SURVIVAL_IMPUTATION_RANDOM_DISTRIBUTIONS,
    SurvivalModels,
    apply_search_budget_to_param_distributions,
    is_distributional_search_space,
    summarize_param_distributions,
)


SURVIVAL_RUN_CONFIG_FILENAME = 'survival_run_config.json'
SURVIVAL_FAILED_COMBINATIONS_FILENAME = 'Failed_Combinations.csv'
SURVIVAL_FAILED_COMBINATIONS_ABORT_THRESHOLD = 0.85
_SURVIVAL_COMBO_COMMON_KEYS = [
    'Survival Model', 'Cleaning Method', 'Feature Selection', 'Dimensionality Reduction',
    'Imputation Algorithm', 'Scaling Method',
]


def resolve_survival_fs_dr_algorithms(
    feature_selection_algorithms,
    dimensionality_reduction_algorithms=None,
):
    """
    Build FS and DR lists for the combinatorial search.

    DR methods found in the FS list move to the DR list when no explicit DR
    list is given (otherwise they are dropped from FS). Empty sides default
    to ``[('None', {})]``.
    """
    fs_list = []
    moved_dr = []
    for method, params in (feature_selection_algorithms or []):
        name = str(method)
        if name in SURVIVAL_DIM_REDUCTION_METHODS and name != FEATURE_SELECTION_METHOD_NONE:
            moved_dr.append((name, dict(params or {})))
            continue
        fs_list.append((name, dict(params or {})))
    if dimensionality_reduction_algorithms is None:
        dr_list = moved_dr
    else:
        dr_list = [
            (str(method), dict(params or {}))
            for method, params in dimensionality_reduction_algorithms
            if str(method) in SURVIVAL_DIM_REDUCTION_METHODS
        ]
    if not fs_list:
        fs_list = [(FEATURE_SELECTION_METHOD_NONE, {})]
    if not dr_list:
        dr_list = [(FEATURE_SELECTION_METHOD_NONE, {})]
    return fs_list, dr_list


def _survival_enrich_kwargs_from_run_config(output_folder: str) -> Dict[str, Any]:
    """Read eval-horizon notes from ``survival_run_config.json`` when present."""
    path = os.path.join(output_folder or '', SURVIVAL_RUN_CONFIG_FILENAME)
    if not path or not os.path.isfile(path):
        return {}
    try:
        import json
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    kwargs: Dict[str, Any] = {}
    eval_times = payload.get('eval_times')
    if eval_times:
        kwargs['eval_times'] = eval_times
    notes = payload.get('eval_horizon_notes')
    if notes:
        kwargs['eval_horizon_notes'] = notes
    cv_notes = payload.get('cv_policy_notes')
    if cv_notes:
        kwargs['cv_policy_notes'] = cv_notes
    return kwargs


def write_survival_final_results_from_combo_store(
    output_folder: str,
    *,
    eval_times: Optional[Sequence[float]] = None,
    eval_horizon_notes: Optional[Sequence[str]] = None,
    cv_policy_notes: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """
    Write ``Final_Results.csv`` from durable ``combo_results/*.json``.

    Used on normal completion and on Stop Procedure so finished survival
    combinations are not lost when the search child is killed.
    """
    from shared.search.combo_results_store import (
        dataframe_from_combo_results,
        write_final_results_csv,
    )

    if not output_folder:
        return None
    combined = dataframe_from_combo_results(output_folder)
    if combined is None or combined.empty:
        return None
    if set(_SURVIVAL_COMBO_COMMON_KEYS).issubset(combined.columns):
        combined = combined.drop_duplicates(subset=list(_SURVIVAL_COMBO_COMMON_KEYS), keep='first')
    if eval_times is None and eval_horizon_notes is None and cv_policy_notes is None:
        cfg = _survival_enrich_kwargs_from_run_config(output_folder)
        eval_times = cfg.get('eval_times')
        eval_horizon_notes = cfg.get('eval_horizon_notes')
        cv_policy_notes = cfg.get('cv_policy_notes')
    combined = _annotate_applicable_metrics(combined)
    combined = enrich_survival_results_dataframe(
        combined,
        eval_times=eval_times,
        eval_horizon_notes=eval_horizon_notes,
        cv_policy_notes=cv_policy_notes,
    )
    combined = format_final_results_dataframe(combined)
    filepath = write_final_results_csv(combined, output_folder)
    print(f'[SURVIVAL] Saved {len(combined)} rows to {filepath}')
    return filepath


def survival_duration_unit_record(search: Any) -> Dict[str, Any]:
    """Requested and resolved follow-up unit and its conversion to days."""
    from survival_validation import _DAYS_PER_UNIT

    roles = getattr(search, 'roles', None)
    resolved = getattr(roles, 'duration_unit', None)
    return {
        'requested': getattr(search, 'duration_unit_requested', None),
        'resolved': resolved,
        'source': getattr(search, 'duration_unit_source', None),
        'days_per_unit': _DAYS_PER_UNIT.get(resolved, 1.0) if resolved else None,
    }


def build_survival_run_config(search: Any) -> Dict[str, Any]:
    """Full search-run settings written once beside Final_Results.csv."""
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
    from survival_models import format_distribution_for_display

    cleaning_detail = resolve_cleaning_detail(search)
    registry = getattr(search, 'survival_registry', None)
    backend_grids = getattr(registry, 'param_grids', None) if registry is not None else None
    pipeline = summarize_pipeline_catalogs(
        imputation_methods=search.imputation_methods,
        scaling_methods=search.scaling_methods,
        feature_selection_algorithms=search.feature_selection_algorithms,
        survival_models_to_use=search.survival_models_to_use,
        backend_survival_param_grids=backend_grids,
    )
    attach_searched_spaces(search, pipeline, 'survival_models', format_distribution_for_display)
    payload: Dict[str, Any] = {
        'schema_version': 3,
        'mode': 'survival',
        'environment': build_environment_manifest(),
        'external_column_alignment': read_external_alignment(search.output_folder),
        'data_cleaning': cleaning_detail,
        'cleaning_method': cleaning_detail.get('method', getattr(search, 'cleaning_method', None)),
        'search_method': search.method,
        **search_budget_fields(search),
        **input_feature_fields(search),
        'output_folder': search.output_folder,
        'train_pct': search.train_pct,
        'test_pct': search.test_pct,
        'train_on_all_data': bool(getattr(search, 'train_on_all_data', False)),
        'duration_column': getattr(search, 'duration_column', None),
        'event_column': getattr(search, 'event_column', None),
        'event_positive': getattr(search, 'event_positive', None),
        'cv_splits': search.cv_splits,
        'cv_method': search.cv_method,
        'user_cv_method': getattr(search, 'user_cv_method', search.cv_method),
        'duration_unit': survival_duration_unit_record(search),
        'eval_times': list(getattr(search, 'eval_times', None) or []),
        'eval_horizon_mode': getattr(search, '_eval_horizon_mode', None),
        'eval_horizon_notes': list(getattr(search, '_eval_horizon_notes', None) or []),
        'bootstrap_ci': getattr(search, 'bootstrap_ci', None),
        'bootstrap_iterations': getattr(search, 'bootstrap_iterations', None),
        'selected_plots': list(getattr(search, 'selected_plots', None) or []),
        'n_jobs_outer': getattr(search, 'n_jobs_outer', None),
        'n_jobs_inner': getattr(search, 'n_jobs_inner', None),
        'imputation': pipeline['imputation'],
        'scaling': pipeline['scaling'],
        'feature_selection': pipeline['feature_selection'],
        'dimensionality_reduction': summarize_feature_selection_methods(
            getattr(search, 'dimensionality_reduction_algorithms', None)
            or [(FEATURE_SELECTION_METHOD_NONE, {})],
        ),
        'survival_models': pipeline['survival_models'],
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


def write_survival_run_config(output_folder: str, payload: Dict[str, Any]) -> Optional[str]:
    """Persist run-level survival search config once."""
    if not output_folder:
        return None
    path = os.path.join(output_folder, SURVIVAL_RUN_CONFIG_FILENAME)
    try:
        import json
        os.makedirs(output_folder, exist_ok=True)
        from shared.results.results_format import to_json_serializable
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(to_json_serializable(payload), handle, indent=2)
        return path
    except OSError as exc:
        logger.warning(f'Could not write survival run config: {exc}')
        return None


class SearchMethodSurvival:
    """Combinatorial search for survival analysis pipelines."""

    def __init__(
        self,
        output_folder: str,
        imputation_methods: Sequence,
        scaling_methods: Sequence,
        feature_selection_algorithms: Sequence,
        survival_models_to_use: Dict[str, Dict],
        search_method: str = SEARCH_METHOD_RANDOM,
        search_budget_profile: str = DEFAULT_SEARCH_BUDGET_PROFILE,
        random_search_n_iter=None,
        train_pct: int = 80,
        test_pct: int = 20,
        selected_plots: Optional[List[str]] = None,
        cleaning_method: Optional[str] = None,
        cleaning_detail: Optional[Dict[str, Any]] = None,
        cleaning_feature_level_method: Optional[str] = None,
        cleaning_run_kwargs: Optional[Dict[str, Any]] = None,
        duration_column: str = '',
        event_column: str = '',
        event_positive: int = DEFAULT_EVENT_POSITIVE,
        duration_unit: Optional[str] = None,
        cv_splits: int = 5,
        cv_method: str = CV_METHOD_SHUFFLE_SPLIT,
        external_path: Optional[str] = None,
        correlation_analysis: bool = False,
        correlation_method: str = 'pearson',
        correlation_threshold: float = 0.99,
        eval_times: Optional[Sequence[float]] = None,
        eval_horizon_mode: Optional[str] = None,
        eval_times_custom: str = '',
        eval_times_resolved: bool = False,
        eval_horizon_notes: Optional[Sequence[str]] = None,
        bootstrap_ci: bool = False,
        bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
        n_jobs_outer=None,
        n_jobs_inner=None,
        n_jobs_outer_ram_cap=None,
        cpu_budget=None,
        blas_threads=None,
        skip_prepared_validation: bool = False,
        prepared_data: Optional[pd.DataFrame] = None,
        external_data: Optional[pd.DataFrame] = None,
        adaptive_throttle_enabled: bool = True,
        ram_percent: Optional[float] = None,
        cpu_percent: Optional[float] = None,
        train_on_all_data: bool = False,
        dimensionality_reduction_algorithms: Optional[Sequence] = None,
    ):
        self.method = normalize_search_method(search_method)
        self.search_budget_profile = normalize_search_budget_profile(search_budget_profile)
        self.random_search_n_iter = (
            DEFAULT_RANDOM_SEARCH_N_ITER
            if random_search_n_iter is None
            else resolve_random_search_n_iter(
                random_search_n_iter, default=DEFAULT_RANDOM_SEARCH_N_ITER,
            )
        )
        self._cv_policy_notes: List[str] = []
        self._cv_fold_warnings_done = False
        self._eval_horizon_mode = eval_horizon_mode
        self._eval_times_custom = eval_times_custom or ''
        self._eval_times_resolved = bool(eval_times_resolved)
        self._eval_times_user = (
            list(eval_times) if eval_times is not None else None
        )
        self._eval_horizon_notes: List[str] = list(eval_horizon_notes or [])
        self.eval_times = list(
            eval_times if eval_times is not None else DEFAULT_EVAL_TIMES
        )
        self.bootstrap_ci = bool(bootstrap_ci)
        try:
            self.bootstrap_iterations = max(MIN_BOOTSTRAP_ITERATIONS, int(bootstrap_iterations))
        except (TypeError, ValueError):
            self.bootstrap_iterations = DEFAULT_BOOTSTRAP_ITERATIONS
        self.selected_plots = selected_plots or []
        self.imputation_methods = list(imputation_methods)
        self.scaling_methods = list(scaling_methods)
        (
            self.feature_selection_algorithms,
            self.dimensionality_reduction_algorithms,
        ) = resolve_survival_fs_dr_algorithms(
            feature_selection_algorithms,
            dimensionality_reduction_algorithms,
        )
        self.survival_models_to_use = survival_models_to_use
        self.output_folder = output_folder
        self.skip_prepared_validation = bool(skip_prepared_validation)
        if self.skip_prepared_validation:
            print(
                '[SURVIVAL] Skipping duplicate prepared-data validation '
                '(already checked in the GUI before search).',
            )
        self.train_on_all_data = train_on_all_data_enabled(train_on_all_data)
        self.train_pct, self.test_pct = resolve_split_percentages(
            self.train_on_all_data, train_pct, test_pct,
        )
        self.has_internal_test_split = split_has_internal_test(self.train_on_all_data)
        if self.train_on_all_data:
            print(
                '[CONFIG] Train on all data: internal Test split skipped; '
                'External is the hold-out',
            )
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
        self.duration_column = duration_column
        self.event_column = event_column
        self.event_positive = event_positive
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
        print(f"[CONFIG] Parallelism: up to {n_jobs_outer} combinations at once"
              + (f"; up to {n_jobs_inner} CV/search workers per combination" if n_jobs_inner else ""))

        if self.adaptive_throttle_enabled:
            print(
                '[CONFIG] Adaptive parallelism enabled '
                '(CPU idle raises outer to capacity with inner >= 2; RAM red shrinks outer).'
            )
        self.roles = SurvivalColumnRoles(
            duration_column=duration_column,
            event_column=event_column,
            event_positive=event_positive,
            duration_unit=duration_unit,
        )
        self.survival_registry = SurvivalModels()
        self.train_results_csv_list: List[dict] = []
        self.test_results_csv_list: List[dict] = []
        self.results_train_list: List[dict] = []
        self.results_test_list: List[dict] = []
        self.external_results_csv_list: List[dict] = []
        self.results_external_list: List[dict] = []
        self.km_results_list: List[dict] = []
        self.na_results_list: List[dict] = []

        self.external_path = external_path
        self._provided_external_data = (
            external_data.copy() if isinstance(external_data, pd.DataFrame) else None
        )
        self.external_folder = None
        self.X_external = None
        self.duration_external = None
        self.event_external = None
        self.y_external = None
        self.sample_id_external = None

        if isinstance(prepared_data, pd.DataFrame):
            self.prepared_data = prepared_data.copy()
            print(
                f'[SURVIVAL] Using in-memory prepared dataset '
                f'({len(self.prepared_data)} rows; skipped final_file.csv reload).',
            )
        else:
            self.prepared_data = load_dataframe_from_output_dir(output_folder)
            if self.prepared_data is None:
                raise ValueError(
                    f"Failed to load data from {os.path.join(output_folder, 'final_file.csv')}"
                )

        self.duration_unit_requested = self.roles.duration_unit or 'auto'
        self.duration_unit_source = 'user'
        if self.roles.duration_unit in (None, 'auto'):
            from survival_validation import DURATION_UNIT_DAYS, duration_unit_from_column_name

            prepared_duration = pd.to_numeric(
                self.prepared_data.get(self.roles.duration_column), errors='coerce',
            )
            self.roles = resolve_roles_duration_unit(self.roles, prepared_duration)
            if duration_unit_from_column_name(self.roles.duration_column):
                self.duration_unit_source = 'column name'
            elif self.roles.duration_unit != DURATION_UNIT_DAYS:
                self.duration_unit_source = 'magnitude'
            else:
                self.duration_unit_source = 'default (days)'
            print(
                f'[SURVIVAL] Duration unit auto-detected as {self.roles.duration_unit} '
                f'({self.duration_unit_source}) from the prepared dataset, before the '
                'train/test split; applied to both training and external data.',
            )

        from survival_metrics import log_survival_metrics_environment
        log_survival_metrics_environment()

        self._load_external()
        self.split_data()
        n_train_before_cleaning = len(self.X_train)
        self._n_external_before_cleaning = (
            len(self.X_external) if getattr(self, 'X_external', None) is not None else None
        )
        self.run_outlier_cleaning()
        self._write_cohort_outputs()
        if self._eval_times_resolved:
            # GUI resolved them on the train split before cleaning.
            if self._eval_times_user is not None:
                self.eval_times = list(self._eval_times_user)
            if len(self.X_train) != n_train_before_cleaning:
                self._reclip_eval_times_to_train_followup()
            print('[SURVIVAL] Using pre-resolved evaluation horizons.')
        else:
            from survival_metrics import resolve_eval_times_for_mode_with_notes

            resolved, horizon_notes = resolve_eval_times_for_mode_with_notes(
                self.duration_train.values,
                event_train=self.event_train.values,
                mode=self._eval_horizon_mode,
                eval_times=self._eval_times_user,
                custom_text=self._eval_times_custom,
            )
            self.eval_times = list(resolved)
            self._eval_horizon_notes = list(horizon_notes or [])
        self._drop_eval_times_before_first_event()
        print(
            f'[SURVIVAL] Evaluation horizons (days): '
            f'{[round(t, 1) for t in self.eval_times]} '
            f'(mode={self._eval_horizon_mode or "clinical_1y5y"})',
        )
        for note in self._eval_horizon_notes:
            print(f'[SURVIVAL][HORIZONS] {note}')
        if not self.eval_times:
            print(
                '[SURVIVAL][HORIZONS] WARNING: no evaluation horizons remain after '
                'clipping to train follow-up - td-AUC / IBS / calibration-by-horizon '
                'will be empty.',
            )
        try:
            log_survival_cohort_eval_context(
                self.duration_train,
                self.event_train,
                self.duration_test,
                self.event_test,
                self.eval_times,
                search_method=self.method,
                cv_method=self.cv_method,
                cv_splits=self.cv_splits,
            )
        except Exception:
            pass
        if self.correlation_analysis:
            self.run_correlation_analysis()
        self.search_algorithm()

    def should_generate_plot(self, plot_type: str) -> bool:
        """
        Whether SEARCH should write a plot PNG.

        Metric charts rebuildable from Final_Results.csv are never written here.
        Curve / diagnostic PNGs are opt-in via ``selected_plots`` (GUI default ``[]``
        skips them). NPZ caches for Visualization are still written separately.
        """
        if plot_type in CSV_REBUILDABLE_PLOT_TYPES:
            return False
        if not self.selected_plots:
            return False
        return plot_type in self.selected_plots

    def _generate_survival_plots(self, plot_job: Dict[str, Any]) -> None:
        """Persist Visualization NPZ caches; write PNGs only when opted into ``selected_plots``.

        C-index / calibration metric bars are never written here (CSV-rebuildable).
        """
        if not plot_job:
            return
        model_dir = plot_job['model_dir']
        label = plot_job.get('label', '')
        model_name = plot_job.get('model_name', '')
        eval_times = plot_job.get('eval_times')
        bundle = plot_job.get('bundle') or {}

        plots = SurvivalPlots()
        os.makedirs(model_dir, exist_ok=True)
        file_tag = plot_job.get('storage_id')

        saved = []

        def _record(path: Optional[str]) -> None:
            if path:
                saved.append(path)
                print(f'[SURVIVAL] Plot saved: {path}')

        if file_tag and eval_times is not None and len(eval_times) > 0:
            if bundle.get('survival_probs_train') is not None:
                plots.persist_event_risk_cache(
                    model_dir, file_tag,
                    bundle.get('duration_train'), bundle.get('event_train'),
                    bundle['survival_probs_train'], eval_times, subset='train',
                )
                plots.persist_calibration_cache(
                    model_dir, file_tag,
                    bundle.get('duration_train'), bundle.get('event_train'),
                    bundle.get('duration_train'), bundle.get('event_train'),
                    bundle['survival_probs_train'], eval_times, subset='train',
                )
            if bundle.get('survival_probs_test') is not None:
                plots.persist_event_risk_cache(
                    model_dir, file_tag,
                    bundle.get('duration_test'), bundle.get('event_test'),
                    bundle['survival_probs_test'], eval_times, subset='test',
                )
                plots.persist_calibration_cache(
                    model_dir, file_tag,
                    bundle.get('duration_train'), bundle.get('event_train'),
                    bundle.get('duration_test'), bundle.get('event_test'),
                    bundle['survival_probs_test'], eval_times, subset='test',
                )
            plots.persist_decision_curve_cache(
                model_dir, file_tag,
                bundle.get('decision_curve_train'), subset='train',
            )
            plots.persist_decision_curve_cache(
                model_dir, file_tag,
                bundle.get('decision_curve_test'), subset='test',
            )

        train_thr = SurvivalPlots.median_risk_threshold(bundle.get('risk_train'))
        if file_tag:
            if bundle.get('risk_train') is not None:
                plots.persist_risk_km_cache(
                    model_dir, file_tag,
                    bundle.get('duration_train'), bundle.get('event_train'),
                    bundle['risk_train'],
                    subset='train', risk_threshold=train_thr,
                )
            if bundle.get('risk_test') is not None:
                plots.persist_risk_km_cache(
                    model_dir, file_tag,
                    bundle.get('duration_test'), bundle.get('event_test'),
                    bundle['risk_test'],
                    subset='test', risk_threshold=train_thr,
                )

        if model_name in LIFELINES_AFT_MODEL_NAMES:
            fitted = plot_job.get('fitted_pipeline')
            aft = plot_job.get('aft_fitter')
            aft_train_df = plot_job.get('aft_train_df')
            if fitted is not None or aft is not None:
                # Always write AFT NPZ so Visualization can show QQ / P-P / timeline.
                plots.persist_aft_diagnostic_caches(
                    aft,
                    aft_train_df,
                    model_name,
                    model_dir,
                    file_tag=file_tag,
                    subset='train',
                    fitted_pipeline=fitted,
                    X=self.X_train,
                    y=self.y_train,
                )
                for path in plots.generate_aft_diagnostic_plots(
                    fitted,
                    self.X_train,
                    self.y_train,
                    model_name,
                    model_dir,
                    file_tag=file_tag,
                    should_generate=self.should_generate_plot,
                    aft=aft,
                    train_df=aft_train_df,
                    subset='train',
                ):
                    _record(path)
                if self.X_test is not None and self.y_test is not None:
                    from survival_metrics import build_survival_training_frame
                    aft_test_df = build_survival_training_frame(
                        fitted, self.X_test, self.y_test,
                    )
                    plots.persist_aft_diagnostic_caches(
                        aft,
                        aft_test_df,
                        model_name,
                        model_dir,
                        file_tag=file_tag,
                        subset='test',
                        fitted_pipeline=fitted,
                        X=self.X_test,
                        y=self.y_test,
                    )
                    for path in plots.generate_aft_diagnostic_plots(
                        fitted,
                        self.X_test,
                        self.y_test,
                        model_name,
                        model_dir,
                        file_tag=file_tag,
                        should_generate=self.should_generate_plot,
                        aft=aft,
                        train_df=aft_test_df,
                        subset='test',
                    ):
                        _record(path)

        if eval_times is None or len(eval_times) == 0:
            if not saved and model_name:
                print(
                    f'[SURVIVAL] No plot PNGs for {model_name} in {model_dir} '
                    '(Visualization uses NPZ caches; opt into selected_plots to save PNGs).',
                )
            return

        # Right censoring timeline is written once per search (shared cohort plot).
        if self.should_generate_plot('Risk Group Kaplan-Meier'):
            if bundle.get('risk_train') is not None:
                _record(plots.plot_risk_stratified_km(
                    bundle['duration_train'],
                    bundle['event_train'],
                    bundle['risk_train'],
                    label,
                    model_dir,
                    subset='train',
                    file_tag=file_tag,
                    risk_threshold=train_thr,
                ))
            if bundle.get('risk_test') is not None:
                _record(plots.plot_risk_stratified_km(
                    bundle['duration_test'],
                    bundle['event_test'],
                    bundle['risk_test'],
                    label,
                    model_dir,
                    subset='test',
                    file_tag=file_tag,
                    risk_threshold=train_thr,
                ))
        if self.should_generate_plot('Calibration Plot'):
            if bundle.get('survival_probs_train') is not None:
                _record(plots.plot_calibration_at_times(
                    bundle['duration_train'],
                    bundle['event_train'],
                    bundle['duration_train'],
                    bundle['event_train'],
                    bundle['survival_probs_train'],
                    eval_times,
                    label,
                    model_dir,
                    file_tag=file_tag,
                    subset='train',
                ))
            if bundle.get('survival_probs_test') is not None:
                _record(plots.plot_calibration_at_times(
                    bundle['duration_train'],
                    bundle['event_train'],
                    bundle['duration_test'],
                    bundle['event_test'],
                    bundle['survival_probs_test'],
                    eval_times,
                    label,
                    model_dir,
                    file_tag=file_tag,
                ))
        if not saved and model_name:
            print(
                f'[SURVIVAL] No plot PNGs for {model_name} in {model_dir} '
                '(NPZ caches written for Visualization; select plots to also save PNGs).',
            )

    def _generate_external_survival_plots(
        self,
        plot_job: Dict[str, Any],
        external_model_dir: str,
        external_bundle: Dict[str, Any],
    ) -> None:
        """Persist external NPZ caches; write PNGs only when opted into ``selected_plots``."""
        if not external_bundle or not external_model_dir:
            return

        model_name = plot_job.get('model_name', '')
        label = plot_job.get('label', '')
        eval_times = external_bundle.get('eval_times')
        if eval_times is None:
            eval_times = plot_job.get('eval_times')
        file_tag = plot_job.get('storage_id')

        plots = SurvivalPlots()
        os.makedirs(external_model_dir, exist_ok=True)
        saved: List[str] = []

        def _record(path: Optional[str]) -> None:
            if path:
                saved.append(path)
                print(f'[EXTERNAL] Plot saved: {path}')

        if model_name in LIFELINES_AFT_MODEL_NAMES:
            fitted = plot_job.get('fitted_pipeline')
            aft = plot_job.get('aft_fitter')
            if (
                (fitted is not None or aft is not None)
                and self.X_external is not None
                and self.y_external is not None
            ):
                from survival_metrics import build_survival_training_frame
                # Same column alignment as evaluate_on_external.
                X_ext = self.X_external.reindex(columns=list(self.X_train.columns))
                aft_ext_df = build_survival_training_frame(
                    fitted, X_ext, self.y_external,
                )
                plots.persist_aft_diagnostic_caches(
                    aft,
                    aft_ext_df,
                    model_name,
                    external_model_dir,
                    file_tag=file_tag,
                    subset='external',
                    fitted_pipeline=fitted,
                    X=X_ext,
                    y=self.y_external,
                )
                for path in plots.generate_aft_diagnostic_plots(
                    fitted,
                    X_ext,
                    self.y_external,
                    model_name,
                    external_model_dir,
                    file_tag=file_tag,
                    should_generate=self.should_generate_plot,
                    aft=aft,
                    train_df=aft_ext_df,
                    subset='external',
                ):
                    _record(path)

        if eval_times is None or len(eval_times) == 0:
            if not saved and model_name:
                print(
                    f'[EXTERNAL] No plot PNGs for {model_name} in {external_model_dir} '
                    '(Visualization uses NPZ caches; opt into selected_plots to save PNGs).',
                )
            return

        if file_tag and external_bundle.get('survival_probs_external') is not None:
            plots.persist_event_risk_cache(
                external_model_dir, file_tag,
                external_bundle.get('duration_external'),
                external_bundle.get('event_external'),
                external_bundle['survival_probs_external'],
                eval_times,
                subset='external',
            )
            plots.persist_decision_curve_cache(
                external_model_dir, file_tag,
                external_bundle.get('decision_curve_external'),
                subset='external',
            )
            plots.persist_calibration_cache(
                external_model_dir, file_tag,
                external_bundle.get('duration_train'),
                external_bundle.get('event_train'),
                external_bundle.get('duration_external'),
                external_bundle.get('event_external'),
                external_bundle['survival_probs_external'],
                eval_times,
                subset='external',
            )

        train_thr = SurvivalPlots.median_risk_threshold(
            (plot_job.get('bundle') or {}).get('risk_train'),
        )
        if file_tag and external_bundle.get('risk_external') is not None:
            plots.persist_risk_km_cache(
                external_model_dir, file_tag,
                external_bundle.get('duration_external'),
                external_bundle.get('event_external'),
                external_bundle['risk_external'],
                subset='external', risk_threshold=train_thr,
            )

        # Right censoring timeline is written once under external_folder/ (shared).
        if self.should_generate_plot('Risk Group Kaplan-Meier'):
            if external_bundle.get('risk_external') is not None:
                _record(plots.plot_risk_stratified_km(
                    external_bundle['duration_external'],
                    external_bundle['event_external'],
                    external_bundle['risk_external'],
                    label,
                    external_model_dir,
                    subset='external',
                    file_tag=file_tag,
                    risk_threshold=train_thr,
                ))
        if self.should_generate_plot('Calibration Plot'):
            if external_bundle.get('survival_probs_external') is not None:
                _record(plots.plot_calibration_at_times(
                    external_bundle['duration_train'],
                    external_bundle['event_train'],
                    external_bundle['duration_external'],
                    external_bundle['event_external'],
                    external_bundle['survival_probs_external'],
                    eval_times,
                    label,
                    external_model_dir,
                    file_tag=file_tag,
                    subset='external',
                ))
        if not saved and model_name:
            print(
                f'[EXTERNAL] No plot PNGs for {model_name} in {external_model_dir} '
                '(NPZ caches written for Visualization; select plots to also save PNGs).',
            )

    def _load_external(self):
        df_ext = None
        if self._provided_external_data is not None:
            df_ext = self._provided_external_data
            print(
                f'[EXTERNAL] Using in-memory external dataset '
                f'({len(df_ext)} rows; skipped external CSV reload).',
            )
        elif self.external_path and os.path.exists(self.external_path):
            try:
                df_ext = pd.read_csv(self.external_path)
            except Exception as e:
                print(f"[EXTERNAL] Failed loading external survival data: {e}")
                self.X_external = None
                self.y_external = None
                return
        else:
            return

        self.external_folder = os.path.join(self.output_folder, 'external_folder')
        os.makedirs(self.external_folder, exist_ok=True)
        try:
            if self.duration_column in df_ext.columns and self.event_column in df_ext.columns:
                X_ext, dur_ext, evt_ext, _ = build_survival_frame(
                    df_ext,
                    self.roles,
                    validate=not self.skip_prepared_validation,
                )
                self.X_external = X_ext
                self.duration_external = dur_ext
                self.event_external = evt_ext
                self.y_external = build_survival_y_frame(dur_ext, evt_ext)
            else:
                self.X_external = df_ext.drop(
                    columns=[c for c in (self.duration_column, self.event_column) if c in df_ext.columns],
                    errors='ignore',
                )
                self.y_external = None
            from shared.data.sample_id import (
                SAMPLE_ID_EXPORT_COLUMN,
                extract_sample_id_series_from_dataframe,
            )
            sample_ids = extract_sample_id_series_from_dataframe(df_ext)
            if sample_ids is not None and self.X_external is not None:
                try:
                    self.sample_id_external = sample_ids.loc[self.X_external.index]
                except Exception:
                    self.sample_id_external = sample_ids.iloc[: len(self.X_external)]
                self.sample_id_external.name = SAMPLE_ID_EXPORT_COLUMN
            print(
                f'[EXTERNAL] Loaded survival external data: '
                f'{len(self.X_external) if self.X_external is not None else 0} rows',
            )
        except Exception as e:
            print(f"[EXTERNAL] Failed loading external survival data: {e}")
            self.X_external = None
            self.y_external = None

    def _write_shared_censoring_timeline_train(self) -> None:
        """One training-cohort censoring cache (+ optional PNG) for the whole search."""
        if self.duration_train is None or self.event_train is None:
            return
        try:
            labels = None
            if hasattr(self.duration_train, 'index'):
                labels = [str(i) for i in self.duration_train.index.tolist()]
            path = SurvivalPlots().write_shared_censoring_timeline(
                self.output_folder,
                self.duration_train,
                self.event_train,
                subset='train',
                subject_labels=labels,
                save_png=self.should_generate_plot('Right Censoring Timeline'),
            )
            if path:
                print(f'[SURVIVAL] Shared censoring timeline (train): {path}')
        except Exception as exc:
            print(f'[SURVIVAL] Shared censoring timeline (train) failed: {exc}')

    def _write_shared_censoring_timeline_test(self) -> None:
        """One test-cohort censoring cache (+ optional PNG) for the whole search."""
        if self.duration_test is None or self.event_test is None:
            return
        try:
            labels = None
            if hasattr(self.duration_test, 'index'):
                labels = [str(i) for i in self.duration_test.index.tolist()]
            path = SurvivalPlots().write_shared_censoring_timeline(
                self.output_folder,
                self.duration_test,
                self.event_test,
                subset='test',
                subject_labels=labels,
                save_png=self.should_generate_plot('Right Censoring Timeline'),
            )
            if path:
                print(f'[SURVIVAL] Shared censoring timeline (test): {path}')
        except Exception as exc:
            print(f'[SURVIVAL] Shared censoring timeline (test) failed: {exc}')

    def _write_shared_censoring_timeline_external(self) -> None:
        """One external-cohort censoring cache (+ optional PNG) for the whole search."""
        if (
            not self.external_folder
            or self.duration_external is None
            or self.event_external is None
        ):
            return
        try:
            labels = None
            if hasattr(self.duration_external, 'index'):
                labels = [str(i) for i in self.duration_external.index.tolist()]
            path = SurvivalPlots().write_shared_censoring_timeline(
                self.external_folder,
                self.duration_external,
                self.event_external,
                subset='external',
                subject_labels=labels,
                save_png=self.should_generate_plot('Right Censoring Timeline'),
            )
            if path:
                print(f'[EXTERNAL] Shared censoring timeline: {path}')
        except Exception as exc:
            print(f'[EXTERNAL] Shared censoring timeline failed: {exc}')

    def get_cv_object(self):
        n_train = int(getattr(self, 'X_train', pd.DataFrame()).shape[0])
        if n_train < 2:
            raise ValueError(
                'Survival search requires at least 2 training rows after Data Splitting.'
            )
        event_train = np.asarray(getattr(self, 'event_train', []), dtype=int).ravel()

        def _kfold_n_splits() -> int:
            n_splits = max(2, min(int(self.cv_splits), n_train))
            if n_splits != int(self.cv_splits):
                print(
                    f'[SURVIVAL] Adjusted folds from {self.cv_splits} to {n_splits} '
                    f'(n_train={n_train}).'
                )
            return n_splits

        if self.cv_method == CV_METHOD_STRATIFIED_K_FOLD:
            n_splits = _kfold_n_splits()
            # Stratify whenever events and censored rows both exist: with fewer
            # events than folds StratifiedKFold still spreads them, unlike KFold.
            classes, counts = (
                np.unique(event_train, return_counts=True)
                if event_train.size == n_train else (np.array([]), np.array([]))
            )
            use_stratify = classes.size == 2 and int(counts.max()) >= n_splits
            if use_stratify:
                base_cv = StratifiedKFold(
                    n_splits=n_splits, shuffle=True, random_state=SURVIVAL_RANDOM_STATE,
                )
                print('[SURVIVAL] CV: Stratified K Fold (event-stratified).')
                if int(counts.min()) < n_splits:
                    print(
                        f'[SURVIVAL] CV: only {int(counts.min())} '
                        f'{"events" if int(classes[np.argmin(counts)]) == 1 else "censored rows"} '
                        f'for {n_splits} folds; {n_splits - int(counts.min())} fold(s) get none '
                        'and are left out of the CV score where it is undefined.',
                    )
                cv = EventStratifiedCV(event_train, base_cv)
            else:
                base_cv = KFold(n_splits=n_splits, shuffle=True, random_state=SURVIVAL_RANDOM_STATE)
                print(
                    '[SURVIVAL] CV: Stratified K Fold requested but the training data has '
                    'only one event status - using plain K-Fold.',
                )
                cv = base_cv
        elif self.cv_method == CV_METHOD_K_FOLD:
            n_splits = _kfold_n_splits()
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=SURVIVAL_RANDOM_STATE)
            print('[SURVIVAL] CV: K-Fold (not event-stratified).')
        elif self.cv_method == CV_METHOD_LEAVE_ONE_OUT:
            print(
                f'[SURVIVAL] CV: Leave One Out '
                f'(ignoring n_splits={self.cv_splits}).',
            )
            cv = LeaveOneOut()
        elif self.cv_method in (CV_METHOD_SHUFFLE_SPLIT, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT):
            use_stratify = (
                event_train.size == n_train
                and can_stratify_on_events(event_train, n_splits=2)
            )
            if use_stratify:
                base_cv = StratifiedShuffleSplit(
                    n_splits=self.cv_splits,
                    test_size=SHUFFLE_SPLIT_TEST_SIZE,
                    random_state=SURVIVAL_RANDOM_STATE,
                )
                print('[SURVIVAL] CV: Shuffle Split (event-stratified).')
                cv = EventStratifiedCV(event_train, base_cv)
            else:
                cv = ShuffleSplit(
                    n_splits=self.cv_splits, test_size=SHUFFLE_SPLIT_TEST_SIZE, random_state=SURVIVAL_RANDOM_STATE,
                )
                print(
                    '[SURVIVAL] CV: Shuffle Split without event stratification '
                    '(insufficient events per class).',
                )
        else:
            print(
                f"[SURVIVAL] Unknown CV method '{self.cv_method}', "
                'using Shuffle Split.',
            )
            cv = ShuffleSplit(
                n_splits=self.cv_splits, test_size=SHUFFLE_SPLIT_TEST_SIZE, random_state=SURVIVAL_RANDOM_STATE,
            )

        if (
            event_train.size == n_train
            and self.cv_method != CV_METHOD_LEAVE_ONE_OUT
            and not getattr(self, '_cv_fold_warnings_done', False)
        ):
            fold_notes = log_cv_fold_event_warnings(
                cv,
                event_train,
                min_events=MIN_EVENTS_PER_SPLIT_WARNING,
            )
            for note in fold_notes:
                if note not in self._cv_policy_notes:
                    self._cv_policy_notes.append(note)
            self._cv_fold_warnings_done = True
        return cv

    def _split_summary_result_columns(self):
        summary = getattr(self, 'split_event_summary', None)
        if not summary:
            return {}, {}
        return split_event_summary_result_columns(summary)

    def split_data(self):
        X, duration, event, _ = build_survival_frame(
            self.prepared_data,
            self.roles,
            validate=not self.skip_prepared_validation,
        )
        n_rows = len(X)
        if n_rows < 2:
            raise ValueError(
                'Prepared survival dataset must contain at least 2 valid rows '
                'after column/NaN validation.'
            )

        if not self.has_internal_test_split:
            if not self._has_external_survival_outcomes():
                raise ValueError(MISSING_EXTERNAL_SURVIVAL_OUTCOMES_FOR_TRAIN_ON_ALL_MESSAGE)
            print(
                '[SURVIVAL] Train on all data: using 100% of the uploaded file as Train; '
                'no internal Test split. External is the hold-out.',
            )
            train_idx = np.arange(n_rows)
            test_idx = np.array([], dtype=int)
            self.X_train = X.copy()
            self.X_test = None
            self.duration_train = duration.copy()
            self.event_train = event.copy()
            self.duration_test = None
            self.event_test = None
            self.split_event_summary = survival_split_event_summary(
                self.event_train, None,
            )
            summary = self.split_event_summary
            print(
                f'[SURVIVAL] Split summary - train: {summary["n_train"]} subjects, '
                f'{summary["events_train"]} events ({summary["censoring_pct_train"]}% censored); '
                'no internal Test split.',
            )
            split_notes = log_survival_split_warnings(
                summary,
                min_events=MIN_EVENTS_PER_SPLIT_WARNING,
                context='train split',
            )
            self._cv_policy_notes = list(split_notes or [])
            if should_recommend_stratified_kfold(
                summary.get('events_train'),
                summary.get('n_train'),
                cv_method=self.cv_method,
                cv_splits=self.cv_splits,
            ):
                rec = format_stratified_kfold_recommendation(
                    summary.get('events_train'),
                    summary.get('n_train'),
                )
                if rec not in self._cv_policy_notes:
                    self._cv_policy_notes.append(rec)
                    print(f'[SURVIVAL] WARNING: {rec}')
            self.y_train = build_survival_y_frame(self.duration_train, self.event_train)
            self.y_test = None
            self.sample_id_train = None
            self.sample_id_test = None
            from shared.data.sample_id import assign_sample_id_survival_split
            assign_sample_id_survival_split(self, X, train_idx, test_idx)
            self.sample_id_test = None
            return

        # Normalize split percentages defensively (UI keeps 100 total, but API callers may not).
        test_frac = train_test_frac_from_pcts(self.train_pct, self.test_pct)
        train_idx, test_idx, used_stratify = stratified_train_test_indices(
            len(X),
            event.values,
            test_frac,
            random_state=SURVIVAL_RANDOM_STATE,
        )
        if not used_stratify:
            print(
                '[SURVIVAL] Train/test split: random shuffle '
                '(event stratification unavailable - single class or too few samples).',
            )
        else:
            print('[SURVIVAL] Train/test split: event-stratified.')

        if len(train_idx) < 1 or len(test_idx) < 1:
            raise ValueError(
                'Data Splitting produced an empty train/test partition. '
                'Adjust train/test percentages or provide more rows.'
            )

        self.X_train = X.iloc[train_idx].copy()
        self.X_test = X.iloc[test_idx].copy()
        self.duration_train = duration.iloc[train_idx]
        self.event_train = event.iloc[train_idx]
        self.duration_test = duration.iloc[test_idx]
        self.event_test = event.iloc[test_idx]
        self.split_event_summary = survival_split_event_summary(
            self.event_train, self.event_test,
        )
        summary = self.split_event_summary
        print(
            f'[SURVIVAL] Split summary - train: {summary["n_train"]} subjects, '
            f'{summary["events_train"]} events ({summary["censoring_pct_train"]}% censored); '
            f'test: {summary["n_test"]} subjects, '
            f'{summary["events_test"]} events ({summary["censoring_pct_test"]}% censored).',
        )
        split_notes = log_survival_split_warnings(
            summary,
            min_events=MIN_EVENTS_PER_SPLIT_WARNING,
            context='train/test split',
        )
        self._cv_policy_notes = list(split_notes or [])
        if should_recommend_stratified_kfold(
            summary.get('events_train'),
            summary.get('n_train'),
            cv_method=self.cv_method,
            cv_splits=self.cv_splits,
        ):
            rec = format_stratified_kfold_recommendation(
                summary.get('events_train'),
                summary.get('n_train'),
            )
            if rec not in self._cv_policy_notes:
                self._cv_policy_notes.append(rec)
                print(f'[SURVIVAL] WARNING: {rec}')
        self.y_train = build_survival_y_frame(self.duration_train, self.event_train)
        self.y_test = build_survival_y_frame(self.duration_test, self.event_test)
        self.sample_id_train = None
        self.sample_id_test = None
        from shared.data.sample_id import assign_sample_id_survival_split
        assign_sample_id_survival_split(self, X, train_idx, test_idx)

    def _reclip_eval_times_to_train_followup(self) -> None:
        """Drop horizons at or beyond the (cleaned) training follow-up."""
        if not self.eval_times:
            return
        from survival_metrics import resolve_eval_times_with_notes

        clipped, notes = resolve_eval_times_with_notes(self.duration_train.values, self.eval_times)
        self.eval_times = list(clipped)
        self._eval_horizon_notes = list(getattr(self, '_eval_horizon_notes', None) or []) + [
            f'Re-clipped to the training follow-up after cleaning: {note}' for note in (notes or [])
        ]

    def _drop_eval_times_before_first_event(self) -> None:
        """Drop horizons before the first event in train or test (nothing to evaluate);
        if none remain, switch to auto horizons from the training event times."""
        if not self.eval_times:
            return
        from survival_metrics import drop_horizons_before_first_event, suggest_eval_times_from_followup

        cohorts = [
            (self.duration_train, self.event_train),
            (getattr(self, 'duration_test', None), getattr(self, 'event_test', None)),
        ]
        kept, notes = drop_horizons_before_first_event(self.eval_times, cohorts)
        if notes and kept.size == 0:
            auto = suggest_eval_times_from_followup(self.duration_train.values, self.event_train.values)
            kept, _ = drop_horizons_before_first_event(auto, cohorts)
            kept = kept if kept.size else auto
            notes.append(
                f'No requested horizon is after the first event; switched to auto horizons '
                f'from event-time percentiles: {[round(float(t), 1) for t in kept]}.',
            )
        self.eval_times = [float(t) for t in kept]
        self._eval_horizon_notes = list(getattr(self, '_eval_horizon_notes', None) or []) + notes

    def _write_cohort_outputs(self) -> None:
        """Split summary, outcome cache and censoring timelines for the cohort
        actually evaluated (after run_outlier_cleaning, which can drop rows)."""
        before = getattr(self, 'split_event_summary', None) or {}
        self.split_event_summary = survival_split_event_summary(
            self.event_train, self.event_test,
        )
        summary = self.split_event_summary
        n_ext = len(self.X_external) if getattr(self, 'X_external', None) is not None else None
        n_ext_before = getattr(self, '_n_external_before_cleaning', None)
        if (
            summary.get('n_train') != before.get('n_train')
            or summary.get('n_test') != before.get('n_test')
            or n_ext != n_ext_before
        ):
            print(
                f'[SURVIVAL] Split summary after cleaning - train: {summary["n_train"]} subjects, '
                f'{summary["events_train"]} events ({summary["censoring_pct_train"]}% censored); '
                f'test: {summary["n_test"]} subjects, {summary["events_test"]} events'
                + (f'; external: {n_ext_before} -> {n_ext} subjects.' if n_ext is not None else '.'),
            )
        try:
            SurvivalPlots.persist_outcome_cache(
                self.output_folder,
                self.duration_train,
                self.event_train,
                self.duration_test,
                self.event_test,
                duration_external=getattr(self, 'duration_external', None),
                event_external=getattr(self, 'event_external', None),
            )
        except Exception:
            pass
        self._write_shared_censoring_timeline_train()
        if self.duration_test is not None:
            self._write_shared_censoring_timeline_test()
        if getattr(self, 'duration_external', None) is not None:
            self._write_shared_censoring_timeline_external()

    def run_outlier_cleaning(self):
        """Prepare outlier cleaning for supervised search.

        Feature/sample cleaning is fitted inside each CV fold via pipeline
        steps; this method must not mutate ``X_train``. It only drops
        held-out high-missing rows (and realigns duration/event/y/sample_id)
        and writes ``cleaning_report.json``.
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
            report = fit_outlier_cleaning_report_estimators(
                self.X_train, feat, samp, groups=self.event_train, group_label='event status',
            )
            if samp is not None:
                # Held-out row % on original missingness; train drops in-pipeline.
                self.X_test, self.X_external = apply_held_out_row_missing_after_feature_transform(
                    feat, samp, self.X_test, self.X_external,
                )

            if self.X_test is not None and len(self.X_test) != n_test_before:
                drop_info = summarize_held_out_row_drops(
                    X_test_before, self.X_test, getattr(self, 'sample_id_test', None),
                )
                self.duration_test = self.duration_test.loc[self.X_test.index]
                self.event_test = self.event_test.loc[self.X_test.index]
                self.y_test = build_survival_y_frame(self.duration_test, self.event_test)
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
                if getattr(self, 'duration_external', None) is not None:
                    self.duration_external = self.duration_external.loc[self.X_external.index]
                if getattr(self, 'event_external', None) is not None:
                    self.event_external = self.event_external.loc[self.X_external.index]
                if (
                    getattr(self, 'duration_external', None) is not None
                    and getattr(self, 'event_external', None) is not None
                ):
                    self.y_external = build_survival_y_frame(
                        self.duration_external, self.event_external,
                    )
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

    def _model_search_space(self, model_name):
        """Survival model search space actually searched: Grid Search adaptive lists (by
        cohort size and budget) or Random Search distributions after the budget."""
        n_train_subjects = int(getattr(self, 'X_train', pd.DataFrame()).shape[0])
        if self.method == SEARCH_METHOD_RANDOM:
            raw_space = self.survival_registry.param_distributions.get(model_name)
            if raw_space is None:
                raw_space = self.survival_registry.get_param_grid(
                    model_name, n_subjects=n_train_subjects, search_budget_profile=self.search_budget_profile,
                )
            space = apply_search_budget_to_param_distributions(raw_space, self.search_budget_profile)
        else:
            raw_grid = self.survival_registry.get_param_grid(
                model_name, n_subjects=n_train_subjects, search_budget_profile=self.search_budget_profile,
            )
            space = [dict(g) for g in raw_grid] if isinstance(raw_grid, list) else dict(raw_grid or {})
        if model_name in SKSURV_SVM_MODEL_NAMES:
            space = constrain_ssvm_param_grid(space)
        # User More Configs pins stay fixed; the rest of the grid is searched.
        return pin_user_params_in_search_space(
            space, (self.survival_models_to_use or {}).get(model_name),
        )

    def _imputation_search_space(self, impute_method):
        """Imputation hyperparameters searched for this method (None if not tuned)."""
        from shared.pipeline.imputation import IMPUTATION_OPTIMIZATION_GRIDS

        if impute_method not in IMPUTATION_OPTIMIZATION_GRIDS:
            return None
        if self.method == SEARCH_METHOD_RANDOM and impute_method in SURVIVAL_IMPUTATION_RANDOM_DISTRIBUTIONS:
            return apply_search_budget_to_param_distributions(
                SURVIVAL_IMPUTATION_RANDOM_DISTRIBUTIONS[impute_method], self.search_budget_profile,
            )
        return IMPUTATION_OPTIMIZATION_GRIDS[impute_method]

    def evaluate_on_external(
        self,
        search,
        feature_selection: str,
        output_folder: str,
        model_name: str,
        scaling_method: str,
        imputation_method: str,
        storage_id: str,
        dimensionality_reduction: str = FEATURE_SELECTION_METHOD_NONE,
    ):
        """Apply a fitted survival pipeline to external hold-out data."""
        if self.X_external is None or self.external_folder is None:
            print('[EXTERNAL] Skipping external evaluation - no external data or folder')
            return None, None, None

        if self.y_external is None:
            print('[EXTERNAL] Skipping external evaluation - duration/event missing in external file')
            return None, None, None

        train_feature_cols = list(self.X_train.columns)
        X_ext = self.X_external.reindex(columns=train_feature_cols)
        missing_cols = [c for c in train_feature_cols if c not in self.X_external.columns]
        extra_cols = [c for c in self.X_external.columns if c not in train_feature_cols]
        if missing_cols:
            print(
                f'[EXTERNAL] {len(missing_cols)} training feature(s) missing from external data '
                f'- padded with NaN: {missing_cols}',
            )
        if extra_cols:
            print(
                f'[EXTERNAL] {len(extra_cols)} extra column(s) in external data not in training set '
                f'- dropped: {extra_cols}',
            )

        with sklearn_search_backend(getattr(self, 'n_jobs_inner', None)):
            metrics_external, external_plot_bundle = evaluate_external_cohort(
                search,
                self.X_train,
                self.y_train,
                X_ext,
                self.y_external,
                eval_times=self.eval_times,
                model_name=model_name,
                bootstrap_ci=self.bootstrap_ci,
                bootstrap_iterations=self.bootstrap_iterations,
                n_jobs=bootstrap_n_jobs(getattr(self, 'n_jobs_inner', None), getattr(self, 'n_jobs_outer', None)),
            )

        e_ext = np.asarray(self.event_external, dtype=int).ravel()
        n_ext = int(e_ext.size)
        events_ext = int(e_ext.sum()) if n_ext else 0
        censor_pct_ext = (
            round(100.0 * (1.0 - events_ext / max(n_ext, 1)), 1) if n_ext else float('nan')
        )

        external_csv = {
            'Survival Model': model_name,
            'Cleaning Method': self.cleaning_method,
            'Feature Selection': feature_selection,
            'Dimensionality Reduction': dimensionality_reduction,
            'Imputation Algorithm': imputation_method,
            'Scaling Method': scaling_method,
            'N subjects | External': n_ext,
            'Observed events | External': events_ext,
            'Censoring % | External': censor_pct_ext,
            **metrics_to_result_columns(metrics_external, 'External'),
        }
        external_csv = apply_primary_c_index_aliases(external_csv)

        external_full = {
            **external_csv,
            'Best parameters External': (
                sanitize_ssvm_best_params(getattr(search, 'best_params_', None) or {})
                if model_name in SKSURV_SVM_MODEL_NAMES
                else (getattr(search, 'best_params_', None) or {})
            ),
        }

        ext_table = build_selected_features_table(
            search.best_estimator_,
            X_ext,
            self.duration_external,
            self.event_external,
            duration_column=self.roles.duration_column,
            event_column=self.roles.event_column,
        )
        from shared.data.sample_id import attach_sample_id_column

        ext_table = attach_sample_id_column(ext_table, self.sample_id_external)
        ext_csv_name = f'{storage_id} selected features external.csv'
        export_selected_features_csv(ext_table, output_folder, ext_csv_name)

        print(
            f'[EXTERNAL] External evaluation completed for {model_name} | '
            f'{feature_selection} | {dimensionality_reduction} | {scaling_method} | {imputation_method} | '
            f'Harrell={metrics_external.get("Harrell C-index", float("nan"))} '
            f'Uno={metrics_external.get("Uno C-index", float("nan"))} '
            f'IBS={metrics_external.get("Integrated Brier Score", float("nan"))} '
            f'MeanCal={metrics_external.get("Mean Calibration", float("nan"))}',
        )
        return external_csv, external_full, external_plot_bundle

    def _has_external_survival_outcomes(self) -> bool:
        d = getattr(self, 'duration_external', None)
        e = getattr(self, 'event_external', None)
        if d is None or e is None:
            return False
        d_arr = np.asarray(d).ravel()
        e_arr = np.asarray(e).ravel()
        return d_arr.size > 0 and e_arr.size == d_arr.size

    def run_kaplan_meier_combo(self, impute_strategy, impute_method, scaling_method, feature_selection):
        """Descriptive KM on train/test/external plus PDF cohort-comparison tests (log-rank family)."""
        from shared.results.results_format import RUN_TIME_COLUMN, combination_run_seconds, combination_timer_start
        # Descriptive KM ignores imputation / scaling / FS (args kept for combo API only).
        _ = (impute_strategy, impute_method, scaling_method, feature_selection)
        total_start = combination_timer_start()
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            print('[KM] lifelines not installed; skipping Kaplan-Meier.')
            return None

        kmf = KaplanMeierFitter()
        out_dir = os.path.join(self.output_folder, 'Kaplan-Meier')
        os.makedirs(out_dir, exist_ok=True)
        step_labels = descriptive_pipeline_step_labels()
        plot_tag = 'descriptive'

        kmf.fit(self.duration_train, event_observed=self.event_train)
        median_train = kmf.median_survival_time_
        has_test = self.duration_test is not None and self.event_test is not None
        median_test = None
        if has_test:
            kmf.fit(self.duration_test, event_observed=self.event_test)
            median_test = kmf.median_survival_time_
        has_external = self._has_external_survival_outcomes()
        median_external = None
        if has_external:
            kmf.fit(self.duration_external, event_observed=self.event_external)
            median_external = kmf.median_survival_time_

        comparison_duration = self.duration_test if has_test else (
            self.duration_external if has_external else None
        )
        comparison_event = self.event_test if has_test else (
            self.event_external if has_external else None
        )
        cohort_label = 'Train vs Test' if has_test else (
            'Train vs External' if has_external else 'Train vs Test'
        )
        km_metrics = build_kaplan_meier_combo_metrics(
            self.duration_train,
            self.event_train,
            comparison_duration if comparison_duration is not None else self.duration_train.iloc[0:0],
            comparison_event if comparison_event is not None else self.event_train.iloc[0:0],
            median_train=median_train,
            median_test=median_test,
            cohort_comparison_label=cohort_label,
            median_external=median_external,
            duration_external=self.duration_external if has_external else None,
            event_external=self.event_external if has_external else None,
        )
        if not has_test:
            km_metrics.pop('Median survival | Test', None)

        plots = SurvivalPlots()
        # Descriptive KM always saves PNGs under Kaplan-Meier/ (not gated by selected_plots).
        plots.plot_kaplan_meier(
            self.duration_train, self.event_train,
            plot_tag, out_dir, subset='train',
        )
        if has_test:
            plots.plot_kaplan_meier(
                self.duration_test, self.event_test,
                plot_tag, out_dir, subset='test',
            )
            plots.plot_kaplan_meier_train_test_comparison(
                self.duration_train, self.event_train,
                self.duration_test, self.event_test,
                plot_tag, out_dir,
            )
        if has_external:
            plots.plot_kaplan_meier(
                self.duration_external, self.event_external,
                plot_tag, out_dir, subset='external',
            )

        split_train_cols, split_test_cols = self._split_summary_result_columns()
        row = {
            'Survival Model': 'Kaplan-Meier',
            'Cleaning Method': self.cleaning_method,
            **step_labels,
            RUN_TIME_COLUMN: combination_run_seconds(total_start),
            **split_train_cols,
            **split_test_cols,
            **km_metrics,
        }
        try:
            from shared.search.combo_results_store import write_combo_result
            write_combo_result(
                self.output_folder, 'Kaplan-Meier', row, mode='survival',
            )
        except Exception as exc:
            print(f'[COMBO RESULTS] Failed to persist Kaplan-Meier metrics: {exc}')
        return row

    def run_nelson_aalen_combo(self, impute_strategy, impute_method, scaling_method, feature_selection):
        """Descriptive Nelson-Aalen cumulative hazard on train/test/external (no covariates)."""
        from shared.results.results_format import RUN_TIME_COLUMN, combination_run_seconds, combination_timer_start
        # Descriptive NA ignores imputation / scaling / FS (args kept for combo API only).
        _ = (impute_strategy, impute_method, scaling_method, feature_selection)
        total_start = combination_timer_start()
        try:
            from lifelines import NelsonAalenFitter
        except ImportError:
            print('[NA] lifelines not installed; skipping Nelson-Aalen.')
            return None

        naf = NelsonAalenFitter()
        out_dir = os.path.join(self.output_folder, 'Nelson-Aalen')
        os.makedirs(out_dir, exist_ok=True)
        step_labels = descriptive_pipeline_step_labels()
        plot_tag = 'descriptive'

        naf.fit(self.duration_train, event_observed=self.event_train)
        cum_hazard_train = float(naf.cumulative_hazard_.iloc[-1, 0]) if len(naf.cumulative_hazard_) else np.nan
        has_test = self.duration_test is not None and self.event_test is not None
        cum_hazard_test = np.nan
        if has_test:
            naf.fit(self.duration_test, event_observed=self.event_test)
            cum_hazard_test = float(naf.cumulative_hazard_.iloc[-1, 0]) if len(naf.cumulative_hazard_) else np.nan
        has_external = self._has_external_survival_outcomes()
        cum_hazard_external = None
        if has_external:
            naf.fit(self.duration_external, event_observed=self.event_external)
            if len(naf.cumulative_hazard_):
                cum_hazard_external = float(naf.cumulative_hazard_.iloc[-1, 0])

        comparison_duration = self.duration_test if has_test else (
            self.duration_external if has_external else None
        )
        comparison_event = self.event_test if has_test else (
            self.event_external if has_external else None
        )
        cohort_label = 'Train vs Test' if has_test else (
            'Train vs External' if has_external else 'Train vs Test'
        )
        na_metrics = build_nelson_aalen_combo_metrics(
            self.duration_train,
            self.event_train,
            comparison_duration if comparison_duration is not None else self.duration_train.iloc[0:0],
            comparison_event if comparison_event is not None else self.event_train.iloc[0:0],
            cumulative_hazard_train=cum_hazard_train,
            cumulative_hazard_test=cum_hazard_test if has_test else None,
            cohort_comparison_label=cohort_label,
            cumulative_hazard_external=cum_hazard_external,
            duration_external=self.duration_external if has_external else None,
            event_external=self.event_external if has_external else None,
        )
        if not has_test:
            na_metrics.pop('Cumulative hazard | Test', None)

        plots = SurvivalPlots()
        # Descriptive NA always saves PNGs under Nelson-Aalen/ (not gated by selected_plots).
        plots.plot_nelson_aalen(
            self.duration_train, self.event_train,
            plot_tag, out_dir, subset='train',
        )
        if has_test:
            plots.plot_nelson_aalen(
                self.duration_test, self.event_test,
                plot_tag, out_dir, subset='test',
            )
            plots.plot_nelson_aalen_train_test_comparison(
                self.duration_train, self.event_train,
                self.duration_test, self.event_test,
                plot_tag, out_dir,
            )
        if has_external:
            plots.plot_nelson_aalen(
                self.duration_external, self.event_external,
                plot_tag, out_dir, subset='external',
            )

        split_train_cols, split_test_cols = self._split_summary_result_columns()
        row = {
            'Survival Model': 'Nelson-Aalen',
            'Cleaning Method': self.cleaning_method,
            **step_labels,
            RUN_TIME_COLUMN: combination_run_seconds(total_start),
            **split_train_cols,
            **split_test_cols,
            **na_metrics,
        }
        try:
            from shared.search.combo_results_store import write_combo_result
            write_combo_result(
                self.output_folder, 'Nelson-Aalen', row, mode='survival',
            )
        except Exception as exc:
            print(f'[COMBO RESULTS] Failed to persist Nelson-Aalen metrics: {exc}')
        return row

    def run_single_combination(
        self,
        impute_strategy,
        impute_method,
        scaling_method,
        feature_selection,
        dimensionality_reduction,
        model_name,
    ):
        from shared.results.results_format import RUN_TIME_COLUMN, combination_run_seconds, combination_timer_start
        total_start = combination_timer_start()
        if model_name == 'Kaplan-Meier':
            return self.run_kaplan_meier_combo(
                impute_strategy, impute_method, scaling_method, feature_selection,
            )
        if model_name == 'Nelson-Aalen':
            return self.run_nelson_aalen_combo(
                impute_strategy, impute_method, scaling_method, feature_selection,
            )
        if model_name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY:
            return None

        impute_params = next(
            (p for s, m, p in self.imputation_methods if s == impute_strategy and m == impute_method),
            {},
        )
        scaling_params = next((p for m, p in self.scaling_methods if m == scaling_method), {})
        fs_params = next((p for m, p in self.feature_selection_algorithms if m == feature_selection), {})
        model_user_params = self.survival_models_to_use.get(model_name, {})
        merged_fs = merge_feature_selection_params(feature_selection, fs_params)
        n_features = merged_fs.get('n_features', 1)
        _fs_strip = {'n_features', *FEATURE_COUNT_PARAM_KEY.values(), *FEATURE_SELECTION_UI_STRIP_KEYS}
        fs_params = {k: v for k, v in merged_fs.items() if k not in _fs_strip}
        if fs_params:
            print(
                f'[SURVIVAL] Feature selection {feature_selection}: '
                f'n_features={n_features}, extra={fs_params}',
            )
        else:
            print(
                f'[SURVIVAL] Feature selection {feature_selection}: n_features={n_features}',
            )
        dr_params = next(
            (p for m, p in self.dimensionality_reduction_algorithms if m == dimensionality_reduction),
            {},
        )
        merged_dr = merge_feature_selection_params(dimensionality_reduction, dr_params)
        dr_n_features = merged_dr.get('n_features', 'max')
        dr_params = {k: v for k, v in merged_dr.items() if k not in _fs_strip}
        if dimensionality_reduction != FEATURE_SELECTION_METHOD_NONE:
            print(
                f'[SURVIVAL] Dimensionality reduction {dimensionality_reduction}: '
                f'n_components={dr_n_features}' + (f', extra={dr_params}' if dr_params else ''),
            )

        def _strip_estimator_param_key(key: str) -> str:
            for prefix in ('survival_model__', 'survival__'):
                if key.startswith(prefix):
                    return key[len(prefix):]
            if '__' in key:
                return key.split('__', 1)[1]
            return key

        bare_params = {_strip_estimator_param_key(k): v for k, v in model_user_params.items()}
        estimator = build_survival_estimator(
            model_name,
            search_budget_profile=self.search_budget_profile,
        )
        estimator.set_params(**bare_params)

        from shared.pipeline.pipeline_cache import (
            make_pipeline_memory,
            pipeline_cache_dir,
        )

        # One cache per run: each preprocessing step is fitted once per CV fold and
        # upstream configuration and shared by all combinations (cleared at search end).
        pipeline_memory = make_pipeline_memory(pipeline_cache_dir(self.output_folder))
        if pipeline_memory is not None:
            print(
                f'[SURVIVAL] Pipeline step cache enabled '
                f'(impute/scale/FS fitted once per CV fold, shared by all combinations)'
            )

        return self._run_single_ml_combination(
            impute_strategy=impute_strategy,
            impute_method=impute_method,
            scaling_method=scaling_method,
            feature_selection=feature_selection,
            dimensionality_reduction=dimensionality_reduction,
            model_name=model_name,
            impute_params=impute_params,
            scaling_params=scaling_params,
            fs_params=fs_params,
            n_features=n_features,
            dr_params=dr_params,
            dr_n_features=dr_n_features,
            estimator=estimator,
            pipeline_memory=pipeline_memory,
            total_start=total_start,
        )

    def _run_single_ml_combination(
        self,
        *,
        impute_strategy,
        impute_method,
        scaling_method,
        feature_selection,
        dimensionality_reduction,
        model_name,
        impute_params,
        scaling_params,
        fs_params,
        n_features,
        dr_params,
        dr_n_features,
        estimator,
        pipeline_memory,
        total_start,
    ):
        from shared.results.results_format import RUN_TIME_COLUMN, combination_run_seconds

        pipeline = SurvivalMainPipeline.get_pipeline(
            impute_strategy, impute_method, impute_params,
            scaling_method, scaling_params,
            feature_selection, fs_params, estimator, n_features,
            duration_column=self.roles.duration_column,
            event_column=self.roles.event_column,
            memory=pipeline_memory,
            dimensionality_reduction=dimensionality_reduction,
            dr_params=dr_params,
            dr_n_features=dr_n_features,
            cleaning_feature_level_method=self.cleaning_feature_level_method,
            cleaning_run_kwargs=self.cleaning_run_kwargs,
            categorical_groups=getattr(self, '_categorical_missing_groups', None),
            correlation=self.correlation_filter_settings(),
        )

        n_train_subjects = int(getattr(self, 'X_train', pd.DataFrame()).shape[0])
        cohort_bucket = survival_cohort_size_bucket(n_train_subjects)

        def _merge_step_params_into_search_space(space, step_params):
            """Merge imputation/scaling lists into a dict or list-of-dicts space."""
            if not step_params:
                return space
            if isinstance(space, list):
                return [{**dict(branch), **step_params} for branch in space]
            merged = dict(space)
            merged.update(step_params)
            return merged

        from shared.pipeline.imputation import IMPUTATION_OPTIMIZATION_GRIDS
        from shared.pipeline.scaling import SCALING_OPTIMIZATION_GRIDS

        param_grid = self._model_search_space(model_name)

        imputation_params = self._imputation_search_space(impute_method)
        if imputation_params is not None:
            param_grid = _merge_step_params_into_search_space(
                param_grid, imputation_params,
            )

        if scaling_method in SCALING_OPTIMIZATION_GRIDS:
            param_grid = _merge_step_params_into_search_space(
                param_grid, SCALING_OPTIMIZATION_GRIDS[scaling_method],
            )

        if model_name in SKSURV_SVM_MODEL_NAMES:
            param_grid = constrain_ssvm_param_grid(param_grid)

        print(
            f'[SURVIVAL] {model_name} search profile: '
            f'{cohort_bucket} cohort (n_train={n_train_subjects}), '
            f'budget={self.search_budget_profile}'
        )
        if model_name in SKSURV_ML_MODEL_NAMES or model_name == 'DeepSurv':
            space_msg = self.survival_registry.describe_search_space(
                model_name,
                n_subjects=n_train_subjects,
                search_budget_profile=self.search_budget_profile,
            )
            if space_msg and self.method == SEARCH_METHOD_GRID:
                print(f'[SURVIVAL] {space_msg}')
            if self.method == SEARCH_METHOD_RANDOM:
                dist_summary = summarize_param_distributions(
                    self.survival_registry.param_distributions.get(model_name),
                )
                if dist_summary:
                    print(
                        f'[SURVIVAL] {model_name} Random Search distributions: '
                        f'{dist_summary}'
                    )
            grid_warn = self.survival_registry.gridsearch_combo_warning(
                model_name,
                param_grid if self.method == SEARCH_METHOD_GRID else (
                    self.survival_registry.get_param_grid(
                        model_name,
                        n_subjects=n_train_subjects,
                        search_budget_profile=self.search_budget_profile,
                    )
                ),
                n_subjects=n_train_subjects,
            )
            if grid_warn and self.method == SEARCH_METHOD_GRID:
                print(f'[SURVIVAL] Warning: {grid_warn}')

        cv = self.get_cv_object()
        cv_defined = cv_defined_fold_mask(
            cv, self.X_train, self.y_train, self.duration_train, self.event_train,
        )
        n_cv_undefined = int((~cv_defined).sum())
        if n_cv_undefined:
            print(
                f'[SURVIVAL] Warning: Harrell C-index undefined (no events or no comparable '
                f'pairs) in {n_cv_undefined} of {cv_defined.size} CV folds; those folds are '
                f'left out of the CV score.'
            )
        cv_refit = make_cv_refit_over_defined_folds(cv_defined)
        with sklearn_search_backend(self.n_jobs_inner) as n_jobs:
            if self.method == SEARCH_METHOD_GRID:
                search = GridSearchCV(
                    pipeline,
                    param_grid=param_grid,
                    cv=cv,
                    n_jobs=n_jobs,
                    scoring=concordance_index_score,
                    refit=cv_refit,
                    error_score=np.nan,
                )
            elif self.method == SEARCH_METHOD_RANDOM:
                if is_distributional_search_space(param_grid):
                    n_iter = coerce_random_search_n_iter(
                        self.random_search_n_iter,
                        default=DEFAULT_RANDOM_SEARCH_N_ITER,
                    )
                    print(
                        f'[SURVIVAL] {model_name} RandomizedSearchCV distributional '
                        f'n_iter={n_iter} budget={self.search_budget_profile}'
                    )
                else:
                    n_iter = resolve_random_search_n_iter(
                        self.random_search_n_iter,
                        param_grid,
                        default=DEFAULT_RANDOM_SEARCH_N_ITER,
                    )
                    if model_name in SKSURV_ML_MODEL_NAMES or model_name == 'DeepSurv':
                        print(
                            f'[SURVIVAL] {model_name} RandomSearchCV n_iter={n_iter} '
                            f'(discrete fallback; budget={self.search_budget_profile})'
                        )
                search = RandomizedSearchCV(
                    pipeline,
                    param_distributions=param_grid,
                    cv=cv,
                    n_jobs=n_jobs,
                    scoring=concordance_index_score,
                    refit=cv_refit,
                    n_iter=n_iter,
                    random_state=SURVIVAL_RANDOM_STATE,
                    error_score=np.nan,
                )
            else:
                raise ValueError(f'Unknown search algorithm: {self.method}')

            try:
                search.fit(self.X_train, self.y_train)
            except ValueError as exc:
                reraise_boruta_failure(exc)
                msg = str(exc).lower()
                if 'all the' in msg and 'fits failed' in msg:
                    print(
                        f'[SURVIVAL] Skipping combination - all CV fits failed for '
                        f'{model_name} | {feature_selection} | {dimensionality_reduction} | {scaling_method} | '
                        f'{combine_imputation_method_strategy(impute_method, impute_strategy)}. '
                        f'Often caused by feature-selector failures (e.g. Boruta confirmed '
                        f'no feature, or Cox-LASSO/Coxnet on wide p>n data) or Cox/AFT '
                        f'non-convergence (collinear features, too few events in a fold, or '
                        f'unstable hyperparameters).'
                    )
                    return None
                raise

        from survival_pipeline_transforms import extract_fs_notes_from_fitted_pipeline
        from survival_config import FS_NOTES_COLUMN
        from shared.search.search_progress import report_combination_detail

        fs_notes_text = extract_fs_notes_from_fitted_pipeline(
            getattr(search, 'best_estimator_', None),
        )
        if fs_notes_text:
            print(f'[SURVIVAL] {FS_NOTES_COLUMN}: {fs_notes_text}')
            report_combination_detail(self.output_folder, fs_notes_text)

        cv_means, cv_sds = cv_scores_over_defined_folds(search.cv_results_, cv_defined)
        cv_best_score = float(cv_means[search.best_index_])
        cv_best_sd = float(cv_sds[search.best_index_])
        raise_if_boruta_failed_in_cv(cv_best_score, feature_selection)
        if not np.isfinite(cv_best_score):
            # Refit fell back to candidate 0; report as failed, not as a tuned model.
            raise ValueError(
                'No hyperparameter candidate has a defined CV C-index: every candidate '
                'failed to fit, or had no comparable pairs, on at least one fold.'
            )
        log_survival_cv_best_score(model_name, self.method, cv_best_score)

        if model_name in SKSURV_ML_MODEL_NAMES or model_name == 'DeepSurv':
            if getattr(search, 'best_params_', None):
                print(f'[SURVIVAL] {model_name} best params: {search.best_params_}')

        combo_impute = combine_imputation_method_strategy(impute_method, impute_strategy)
        model_dir = model_output_dir(self.output_folder, model_name)
        storage_id = pipeline_storage_id(
            model_name, feature_selection, scaling_method, combo_impute,
            dimensionality_reduction=dimensionality_reduction,
        )
        os.makedirs(model_dir, exist_ok=True)

        with sklearn_search_backend(getattr(self, 'n_jobs_inner', None)):
            bundle = evaluate_pipeline_splits(
                search, self.X_train, self.y_train, self.X_test, self.y_test,
                model_name=model_name,
                eval_times=self.eval_times,
                bootstrap_ci=self.bootstrap_ci,
                bootstrap_iterations=self.bootstrap_iterations,
                n_jobs=bootstrap_n_jobs(getattr(self, 'n_jobs_inner', None), getattr(self, 'n_jobs_outer', None)),
            )
        metrics_train = bundle['metrics_train']
        metrics_test = bundle.get('metrics_test') or {}
        rsf_oob: Dict[str, float] = {}
        if model_name in SKSURV_ML_MODEL_NAMES:
            rsf_oob = compute_sksurv_tree_fit_metrics(search, model_name)
            log_sksurv_evaluation_summary(
                model_name,
                {**metrics_train, **rsf_oob},
                metrics_test,
                survival_probs_ok=bundle.get('survival_probs_test') is not None,
            )
        if self.has_internal_test_split and not np.isfinite(metrics_test.get('Uno C-index', float('nan'))):
            print(
                f'[SURVIVAL] Uno C-index is empty for {model_name} '
                f'({feature_selection} / {dimensionality_reduction} / {scaling_method} / {combo_impute}). '
                'See messages above (scikit-survival import, follow-up range, or horizon units).',
            )
        if self.has_internal_test_split and bundle.get('survival_probs_test') is None:
            print(
                f'[SURVIVAL] Warning: survival curves unavailable for {model_name} '
                f'({feature_selection} / {dimensionality_reduction} / {scaling_method} / {combo_impute}). '
                'Integrated Brier score will be empty.',
            )

        split_train_cols, split_test_cols = self._split_summary_result_columns()
        train_csv = {
            'Survival Model': model_name,
            'Cleaning Method': self.cleaning_method,
            'Feature Selection': feature_selection,
            'Dimensionality Reduction': dimensionality_reduction,
            'Imputation Algorithm': combo_impute,
            'Scaling Method': scaling_method,
            **split_train_cols,
            **metrics_to_result_columns(metrics_train, 'Train'),
        }
        test_csv = None
        if self.has_internal_test_split:
            test_csv = {
                'Survival Model': model_name,
                'Cleaning Method': self.cleaning_method,
                'Feature Selection': feature_selection,
                'Dimensionality Reduction': dimensionality_reduction,
                'Imputation Algorithm': combo_impute,
                'Scaling Method': scaling_method,
                **split_test_cols,
                **metrics_to_result_columns(metrics_test, 'Test'),
            }
        if rsf_oob:
            train_csv.update(rsf_oob)
        best_pipeline = getattr(search, 'best_estimator_', None)
        if best_pipeline is not None and 'feature_selection' in getattr(best_pipeline, 'named_steps', {}):
            selected, n_input = selected_features_and_input_count(best_pipeline, self.X_train)
            log_selected_features(feature_selection, selected, n_input)
            train_csv[SELECTED_FEATURES_COLUMN] = len(selected)
        if fs_notes_text:
            train_csv[FS_NOTES_COLUMN] = fs_notes_text
            if test_csv is not None:
                test_csv[FS_NOTES_COLUMN] = fs_notes_text
        train_csv = apply_primary_c_index_aliases(train_csv)
        if test_csv is not None:
            test_csv = apply_primary_c_index_aliases(test_csv)

        cox_diag = None
        aft_diag = None
        if model_name == 'Cox Proportional Hazards':
            # One extract + one train-frame build for metrics and coefficients JSON.
            cox_diag = prepare_cox_ph_diagnostics(
                search.best_estimator_, self.X_train, self.y_train,
            )
            if cox_diag.get('fit_metrics'):
                # Fit diagnostics are training-data only; avoid duplicate _x/_y after merge
                train_csv.update(cox_diag['fit_metrics'])
        elif model_name in LIFELINES_AFT_MODEL_NAMES:
            # Always prepare train frame so AFT Visualization NPZ caches can be written.
            need_train_frame = True
            # One extract (+ train frame for diagnostic caches/PNGs) for metrics/JSON/plots.
            aft_diag = prepare_aft_diagnostics(
                search.best_estimator_,
                self.X_train,
                self.y_train,
                model_name,
                need_train_frame=need_train_frame,
            )
            if aft_diag.get('fit_metrics'):
                train_csv.update(aft_diag['fit_metrics'])
        elif model_name == 'Random Survival Forest (RSF)':
            if rsf_oob:
                train_csv.update(rsf_oob)

        best_params = dict(getattr(search, 'best_params_', None) or {})
        if model_name in SKSURV_SVM_MODEL_NAMES:
            best_params = sanitize_ssvm_best_params(best_params)
        best_params_text = format_best_parameters(best_params)
        if best_params_text:
            train_csv['Best parameters'] = best_params_text
        train_csv[SEARCH_CANDIDATES_COLUMN] = search_candidates_evaluated(search)
        train_csv[CV_HARRELL_C_INDEX_COLUMN] = cv_best_score
        from shared.results.results_format import SURVIVAL_CV_SD_COLUMN
        train_csv[SURVIVAL_CV_SD_COLUMN] = cv_best_sd
        train_csv[CV_UNDEFINED_FOLDS_COLUMN] = n_cv_undefined

        train_full = {**train_csv, 'Best parameters Train': best_params}
        test_full = None
        if test_csv is not None:
            test_full = {**test_csv, 'Best parameters Test': best_params}

        model_export = export_pipeline_outputs_for_interpretability(
            self.output_folder,
            model_name,
            feature_selection,
            scaling_method,
            combo_impute,
            search.best_estimator_,
            self.X_train,
            self.X_test,
            self.duration_train,
            self.event_train,
            self.duration_test,
            self.event_test,
            duration_column=self.roles.duration_column,
            event_column=self.roles.event_column,
            model_dir=model_dir,
            sample_id_train=getattr(self, 'sample_id_train', None),
            sample_id_test=getattr(self, 'sample_id_test', None),
            dimensionality_reduction=dimensionality_reduction,
        )
        print(f"[SURVIVAL] Pipeline .pkl: {model_export.get('pkl_path', '')}")

        if model_name == 'Cox Proportional Hazards':
            coef_path = save_cox_coefficients_json(
                model_dir,
                storage_id,
                search.best_estimator_,
                feature_selection,
                scaling_method,
                combo_impute,
                cph=(cox_diag or {}).get('fitter'),
            )
            if coef_path:
                model_export['cox_coefficients_json'] = coef_path
                print(f'[SURVIVAL] Cox coefficients: {coef_path}')
        elif model_name in LIFELINES_AFT_MODEL_NAMES:
            coef_path = save_aft_coefficients_json(
                model_dir,
                model_name,
                storage_id,
                search.best_estimator_,
                feature_selection,
                scaling_method,
                combo_impute,
                aft=(aft_diag or {}).get('fitter'),
                fit_metrics=(aft_diag or {}).get('fit_metrics'),
            )
            if coef_path:
                model_export['aft_coefficients_json'] = coef_path
                print(f'[SURVIVAL] {model_name} coefficients: {coef_path}')

        label_parts = [model_name, feature_selection]
        if dimensionality_reduction != FEATURE_SELECTION_METHOD_NONE:
            label_parts.append(dimensionality_reduction)
        label = ' '.join([*label_parts, scaling_method, combo_impute])[:70]
        # Build plot inputs locally only; never return fitted pipelines through loky
        # (shipping models back to the parent is a major end-of-search hang).
        plot_job = {
            'model_dir': model_dir,
            'storage_id': storage_id,
            'model_name': model_name,
            'label': label,
            'fitted_pipeline': search.best_estimator_,
            'aft_fitter': (aft_diag or {}).get('fitter'),
            'aft_train_df': (aft_diag or {}).get('train_df'),
            'metrics_train': metrics_train,
            'metrics_test': metrics_test,
            'eval_times': bundle.get('eval_times'),
            'bundle': {
                'duration_train': bundle.get('duration_train'),
                'duration_test': bundle.get('duration_test'),
                'event_train': bundle.get('event_train'),
                'event_test': bundle.get('event_test'),
                'subject_labels_test': (
                    [str(i) for i in self.duration_test.index.tolist()]
                    if self.duration_test is not None and hasattr(self.duration_test, 'index')
                    else []
                ),
                'risk_train': bundle.get('risk_train'),
                'risk_test': bundle.get('risk_test'),
                'survival_probs_train': bundle.get('survival_probs_train'),
                'survival_probs_test': bundle.get('survival_probs_test'),
                'decision_curve_train': bundle.get('decision_curve_train'),
                'decision_curve_test': bundle.get('decision_curve_test'),
            },
        }
        try:
            self._generate_survival_plots(plot_job)
        except Exception as exc:
            print(f'[SURVIVAL] Plot generation failed: {exc}')

        external_csv_res = None
        external_res = None
        if self.X_external is not None and self.y_external is not None:
            try:
                external_output_folder = os.path.join(self.external_folder, str(model_name))
                os.makedirs(external_output_folder, exist_ok=True)
                external_csv_res, external_res, external_plot_bundle = self.evaluate_on_external(
                    search,
                    feature_selection,
                    external_output_folder,
                    model_name,
                    scaling_method,
                    combo_impute,
                    storage_id,
                    dimensionality_reduction=dimensionality_reduction,
                )
                if external_plot_bundle:
                    try:
                        self._generate_external_survival_plots(
                            plot_job, external_output_folder, external_plot_bundle,
                        )
                    except Exception as exc:
                        print(f'[EXTERNAL] Plot generation failed: {exc}')
            except Exception as exc:
                print(f'[EXTERNAL] External evaluation failed: {exc}')

        total_seconds = combination_run_seconds(total_start)
        train_csv[RUN_TIME_COLUMN] = total_seconds
        print(
            f"[Timing] {model_name}, {feature_selection}, {dimensionality_reduction}, {scaling_method}, "
            f"{combo_impute}: {RUN_TIME_COLUMN}={total_seconds}"
        )

        # Durable per-combo metrics: survive crashes before Final_Results.csv.
        try:
            from shared.search.combo_results_store import (
                merge_combo_metric_dicts,
                write_combo_result,
            )
            _surv_common_keys = list(_SURVIVAL_COMBO_COMMON_KEYS)
            combo_row = merge_combo_metric_dicts(
                train_csv,
                test_csv,
                external_csv_res,
                common_keys=_surv_common_keys,
                shared_keep_from_first=(FS_NOTES_COLUMN,),
            )
            write_combo_result(
                self.output_folder,
                storage_id,
                combo_row,
                mode='survival',
            )
        except Exception as exc:
            print(f"[COMBO RESULTS] Failed to persist combo metrics for {storage_id}: {exc}")

        # Slim return: CSV/metric rows only (plots already on disk / .pkl exported).
        return train_csv, test_csv, train_full, test_full, {
            'external_csv_res': external_csv_res,
            'external_res': external_res,
        }

    def _run_combinations_with_adaptive_throttle(
        self,
        combinations: List[Tuple[Any, ...]],
        *,
        user_max_outer: int,
    ) -> List[Any]:
        """Run combinations in waves; delegates to shared adaptive Parallel helper."""
        return run_combinations_with_adaptive_throttle(
            self,
            'survival',
            combinations,
            self.run_single_combination,
            user_max_outer=user_max_outer,
            adaptive_throttle_enabled=getattr(self, 'adaptive_throttle_enabled', True),
            ram_percent=getattr(self, 'ram_percent', None),
            cpu_percent=getattr(self, 'cpu_percent', None),
            output_folder=self.output_folder,
        )

    def _write_failed_combinations_report(self, failed_rows):
        """Persist failed combinations so users can identify exactly what failed."""
        if not failed_rows:
            return None
        report_path = os.path.join(self.output_folder, SURVIVAL_FAILED_COMBINATIONS_FILENAME)
        try:
            cols = [
                'Survival Model',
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
                f"[SURVIVAL] WARNING: {len(df)} combination(s) failed. "
                f"Report saved: {report_path}"
            )
            return report_path
        except Exception as exc:
            print(f"[SURVIVAL] Failed writing {SURVIVAL_FAILED_COMBINATIONS_FILENAME}: {exc}")
            return None

    @measure_runtime
    def search_algorithm(self):
        cleanup_legacy_combo_results_json(self.output_folder)
        combinations = []
        descriptive_scheduled = set()
        # Descriptive models run once; pipeline step args are ignored in the result row.
        first_impute = self.imputation_methods[0] if self.imputation_methods else None
        first_scaling = self.scaling_methods[0] if self.scaling_methods else None
        first_fs = self.feature_selection_algorithms[0] if self.feature_selection_algorithms else None

        for impute_strategy, impute_method, _ in self.imputation_methods:
            for scaling_method, _ in self.scaling_methods:
                for feature_selection, _ in self.feature_selection_algorithms:
                    for dimensionality_reduction, _ in self.dimensionality_reduction_algorithms:
                        for model_name in self.survival_models_to_use:
                            if model_name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY:
                                if model_name in descriptive_scheduled:
                                    continue
                                descriptive_scheduled.add(model_name)
                                if first_impute and first_scaling and first_fs:
                                    combinations.append((
                                        first_impute[0], first_impute[1],
                                        first_scaling[0],
                                        first_fs[0],
                                        FEATURE_SELECTION_METHOD_NONE,
                                        model_name,
                                    ))
                            else:
                                combinations.append((
                                    impute_strategy, impute_method, scaling_method,
                                    feature_selection, dimensionality_reduction, model_name,
                                ))

        # Gradient-boosting models (e.g. SGBM) are the most expensive per-fit
        # by a wide margin (sequential boosting, no internal n_jobs): run
        # them last so they start once the least other combo work is
        # competing for outer slots/cores. Stable sort: relative order among
        # non-GBM combos, and among GBM combos themselves, is unchanged.
        combinations.sort(key=lambda combo: combo[-1] in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES)

        if not combinations:
            print(
                '[SURVIVAL] No pipeline combinations to run. '
                'Select at least one imputation, scaling, feature selection, and survival model.'
            )
            return

        run_cfg_path = write_survival_run_config(
            self.output_folder,
            build_survival_run_config(self),
        )
        if run_cfg_path:
            print(f"[CONFIG] Wrote run config: {run_cfg_path}")

        from shared.search.search_progress import (
            SearchCancelledError,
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
        from shared.pipeline.pipeline_cache import clear_pipeline_cache, pipeline_cache_dir

        import threading as _threading

        _save_stop_event = _threading.Event()

        def _export_on_cancel_loop(output_folder, stop_event, interval=0.5):
            from shared.search.search_progress import is_search_cancelled

            while not stop_event.wait(timeout=interval):
                if not is_search_cancelled(output_folder):
                    continue
                try:
                    path = write_survival_final_results_from_combo_store(
                        output_folder,
                        eval_times=self.eval_times,
                        eval_horizon_notes=getattr(self, '_eval_horizon_notes', None),
                        cv_policy_notes=getattr(self, '_cv_policy_notes', None),
                    )
                    if path:
                        print(
                            '[SURVIVAL] Stop detected – wrote Final_Results.csv '
                            'from completed combo_results JSON.'
                        )
                except Exception as _exc:
                    print(f'[SURVIVAL] Cancel-time Final_Results.csv save failed: {_exc}')
                break

        _save_thread = _threading.Thread(
            target=_export_on_cancel_loop,
            args=(self.output_folder, _save_stop_event),
            daemon=True,
            name='SurvivalCancelExport',
        )
        _save_thread.start()

        try:
            results = self._run_combinations_with_adaptive_throttle(
                combinations,
                user_max_outer=self.n_jobs_outer,
            )
            raise_if_search_cancelled(self.output_folder)
            report_search_post_combo_stage(
                self.output_folder,
                'Gathering combination results',
                detail='Collecting metrics from finished combinations…',
                force_percent=90,
            )
            shutdown_parallel_workers()

            n_ok = 0
            failed_rows = []
            for combo, res in zip(combinations, results):
                (
                    impute_strategy, impute_method, scaling_method,
                    feature_selection, dimensionality_reduction, model_name,
                ) = combo
                combo_impute = combine_imputation_method_strategy(impute_method, impute_strategy)
                if res is None or is_combo_failure_payload(res):
                    fail_fields = failure_fields_from_result(
                        res,
                        imputation_algorithm=combo_impute,
                        feature_selection=feature_selection,
                        scaling_method=scaling_method,
                    )
                    failed_rows.append({
                        'Survival Model': model_name,
                        'Cleaning Method': self.cleaning_method,
                        'Feature Selection': feature_selection,
                        'Dimensionality Reduction': dimensionality_reduction,
                        'Imputation Algorithm': combo_impute,
                        'Scaling Method': scaling_method,
                        **fail_fields,
                    })
                    continue
                if isinstance(res, tuple) and len(res) == 5:
                    train_csv, test_csv, train_full, test_full, plot_job = res
                    missing_test = test_csv is None and self.has_internal_test_split
                    missing_external = (
                        self.train_on_all_data
                        and (not isinstance(plot_job, dict) or plot_job.get('external_csv_res') is None)
                    )
                    if train_csv is None or missing_test or missing_external:
                        failed_rows.append({
                            'Survival Model': model_name,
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
                    n_ok += 1
                    self.train_results_csv_list.append(train_csv)
                    if test_csv is not None:
                        self.test_results_csv_list.append(test_csv)
                    self.results_train_list.append(train_full)
                    if test_full is not None:
                        self.results_test_list.append(test_full)
                    if isinstance(plot_job, dict):
                        if plot_job.get('external_csv_res') is not None:
                            self.external_results_csv_list.append(plot_job['external_csv_res'])
                        if plot_job.get('external_res') is not None:
                            self.results_external_list.append(plot_job['external_res'])
                elif isinstance(res, tuple) and len(res) == 4:
                    train_csv, test_csv, train_full, test_full = res
                    missing_test = test_csv is None and self.has_internal_test_split
                    missing_external = (
                        self.train_on_all_data
                        and getattr(self, 'y_external', None) is None
                    )
                    if train_csv is None or missing_test or missing_external:
                        failed_rows.append({
                            'Survival Model': model_name,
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
                    n_ok += 1
                    self.train_results_csv_list.append(train_csv)
                    if test_csv is not None:
                        self.test_results_csv_list.append(test_csv)
                    self.results_train_list.append(train_full)
                    if test_full is not None:
                        self.results_test_list.append(test_full)
                elif isinstance(res, dict):
                    model_label = res.get('Survival Model', '')
                    if model_label == 'Kaplan-Meier':
                        n_ok += 1
                        self.km_results_list.append(res)
                    elif model_label == 'Nelson-Aalen':
                        n_ok += 1
                        self.na_results_list.append(res)
                    else:
                        failed_rows.append({
                            'Survival Model': model_name,
                            'Cleaning Method': self.cleaning_method,
                            'Feature Selection': feature_selection,
                            'Dimensionality Reduction': dimensionality_reduction,
                            'Imputation Algorithm': combo_impute,
                            'Scaling Method': scaling_method,
                            EXCEPTION_TYPE_COLUMN: '',
                            STAGE_COLUMN: 'result gathering',
                            FAILURE_REASON_COLUMN: 'Unexpected dictionary payload from worker.',
                        })
                else:
                    failed_rows.append({
                        'Survival Model': model_name,
                        'Cleaning Method': self.cleaning_method,
                        'Feature Selection': feature_selection,
                        'Dimensionality Reduction': dimensionality_reduction,
                        'Imputation Algorithm': combo_impute,
                        'Scaling Method': scaling_method,
                        EXCEPTION_TYPE_COLUMN: type(res).__name__,
                        STAGE_COLUMN: 'result gathering',
                        FAILURE_REASON_COLUMN: f'Malformed worker payload: {type(res).__name__}.',
                    })

            failed_report = self._write_failed_combinations_report(failed_rows)
            if failed_rows:
                preview = '; '.join(
                    f"{r.get('Survival Model', '?')} / {r.get('Feature Selection', '?')} / "
                    f"{r.get('Dimensionality Reduction', '?')} / "
                    f"{r.get('Scaling Method', '?')} / {r.get('Imputation Algorithm', '?')}"
                    for r in failed_rows[:5]
                )
                more = '' if len(failed_rows) <= 5 else f" (+{len(failed_rows) - 5} more)"
                print(f"[SURVIVAL] Failed combinations: {preview}{more}")
                if failed_report:
                    print(f"[SURVIVAL] See failed combinations report: {failed_report}")
            total_combinations = len(combinations)
            failed_ratio = (len(failed_rows) / total_combinations) if total_combinations else 0.0
            if failed_ratio > SURVIVAL_FAILED_COMBINATIONS_ABORT_THRESHOLD:
                pct = round(failed_ratio * 100.0, 1)
                tail = (
                    f' See {failed_report} for failed combinations.'
                    if failed_report else ''
                )
                raise RuntimeError(
                    f'Aborting survival search: {len(failed_rows)}/{total_combinations} '
                    f'combinations failed ({pct}%), exceeding the '
                    f'{int(SURVIVAL_FAILED_COMBINATIONS_ABORT_THRESHOLD * 100)}% limit.'
                    + tail
                )

            if n_ok == 0 and combinations:
                tail = (
                    f' See {failed_report} for failed combinations.'
                    if failed_report else ''
                )
                raise RuntimeError(
                    'All survival combinations failed — no results were written. '
                    'Check the Progress / console log for the underlying error '
                    '(DeepSurv export failures often mention pickle / EarlyStopping).'
                    + tail
                )
        except SearchCancelledError:
            shutdown_parallel_workers(kill=True)
            print('[SURVIVAL] Search cancelled by user – saving partial results…')
            try:
                self.merge_and_save_to_csv()
                print('[SURVIVAL] Partial Final_Results.csv written successfully.')
            except Exception as _exc:
                print(f'[SURVIVAL] Could not write partial results: {_exc}')
            raise
        finally:
            _save_stop_event.set()
            # Remove the run's shared pipeline cache after the search.
            from shared.pipeline.pipeline_cache import log_shared_cache_stats
            log_shared_cache_stats(pipeline_cache_dir(self.output_folder), 'SURVIVAL')
            clear_pipeline_cache(pipeline_cache_dir(self.output_folder))

    def save_external_results_csv(self):
        """Save external evaluation results in a dedicated CSV file."""
        try:
            external_df = pd.DataFrame(self.external_results_csv_list)
            external_df = enrich_survival_results_dataframe(
                external_df,
                eval_times=self.eval_times,
                eval_horizon_notes=getattr(self, '_eval_horizon_notes', None),
                cv_policy_notes=getattr(self, '_cv_policy_notes', None),
            )
            external_df = format_final_results_dataframe(external_df)
            external_folder = os.path.join(self.output_folder, 'external_folder')
            os.makedirs(external_folder, exist_ok=True)
            external_filepath = os.path.join(external_folder, 'Final_Results_External.csv')
            from shared.search.combo_results_store import write_results_dataframe_csv
            write_results_dataframe_csv(external_df, external_filepath)
            print(f'[EXTERNAL] External results saved to: {external_filepath}')
            print(f'[EXTERNAL] External results shape: {external_df.shape}')
        except Exception as exc:
            print(f'[EXTERNAL] Error saving external results CSV: {exc}')

    def merge_and_save_to_csv(self):
        from shared.search.combo_results_store import (
            dataframe_from_combo_results,
            write_final_results_csv,
        )

        common_keys = list(_SURVIVAL_COMBO_COMMON_KEYS)
        disk = dataframe_from_combo_results(self.output_folder)
        if disk is not None and not disk.empty:
            print(
                f'[SURVIVAL] Rebuilding Final_Results.csv from '
                f'{len(disk)} durable combo_results JSON file(s)'
            )
            write_survival_final_results_from_combo_store(
                self.output_folder,
                eval_times=self.eval_times,
                eval_horizon_notes=getattr(self, '_eval_horizon_notes', None),
                cv_policy_notes=getattr(self, '_cv_policy_notes', None),
            )
            if self.external_results_csv_list:
                self.save_external_results_csv()
            return

        if not self.train_results_csv_list and not self.km_results_list and not self.na_results_list:
            print('[SURVIVAL] No results to save.')
            return

        if self.train_results_csv_list:
            train_df = pd.DataFrame(self.train_results_csv_list)
            if self.has_internal_test_split and self.test_results_csv_list:
                test_df = pd.DataFrame(self.test_results_csv_list)
                combined = pd.merge(train_df, test_df, on=common_keys, how='outer')
            else:
                combined = train_df
                print('[SURVIVAL] No internal Test split — merging Train with External only')
        else:
            combined = pd.DataFrame()

        if self.external_results_csv_list:
            external_df = pd.DataFrame(self.external_results_csv_list)
            combined = pd.merge(
                combined,
                external_df,
                on=common_keys,
                suffixes=('', '_external'),
                how='left',
            )

        for descriptive_rows in (self.km_results_list, self.na_results_list):
            if descriptive_rows:
                desc_df = pd.DataFrame(descriptive_rows)
                combined = pd.concat([combined, desc_df], ignore_index=True, sort=False)

        if combined is None or combined.empty:
            print('[SURVIVAL] No results to save.')
            return

        combined = _annotate_applicable_metrics(combined)
        combined = enrich_survival_results_dataframe(
            combined,
            eval_times=self.eval_times,
            eval_horizon_notes=getattr(self, '_eval_horizon_notes', None),
            cv_policy_notes=getattr(self, '_cv_policy_notes', None),
        )
        combined = format_final_results_dataframe(combined)

        filepath = write_final_results_csv(combined, self.output_folder)
        print(f"[SURVIVAL] Saved {len(combined)} rows to {filepath}")
        if self.train_on_all_data and 'Harrell C-index | External' not in combined.columns and 'C-index | External' not in combined.columns:
            print("[WARNING] External C-index not found in merged DataFrame!")

        if self.external_results_csv_list:
            self.save_external_results_csv()


def main_search(
    output_folder,
    imputation_methods,
    scaling_methods,
    feature_selection_algorithms,
    survival_models_to_use,
    search_method=SEARCH_METHOD_RANDOM,
    search_budget_profile=DEFAULT_SEARCH_BUDGET_PROFILE,
    random_search_n_iter=None,
    train_pct=80,
    test_pct=20,
    selected_plots=None,
    cleaning_method=None,
    cleaning_detail=None,
    cleaning_feature_level_method=None,
    cleaning_run_kwargs=None,
    duration_column='',
    event_column='',
    event_positive=DEFAULT_EVENT_POSITIVE,
    duration_unit=None,
    cv_splits=5,
    cv_method=CV_METHOD_SHUFFLE_SPLIT,
    external_test_path=None,
    correlation_analysis=False,
    correlation_method='pearson',
    correlation_threshold=0.99,
    eval_times=None,
    eval_horizon_mode=None,
    eval_times_custom='',
    eval_times_resolved=False,
    eval_horizon_notes=None,
    bootstrap_ci=False,
    bootstrap_iterations=DEFAULT_BOOTSTRAP_ITERATIONS,
    n_jobs_outer=None,
    n_jobs_inner=None,
    n_jobs_outer_ram_cap=None,
    cpu_budget=None,
    blas_threads=None,
    skip_prepared_validation=False,
    prepared_data=None,
    external_data=None,
    adaptive_throttle_enabled=True,
    ram_percent=None,
    cpu_percent=None,
    train_on_all_data=False,
    dimensionality_reduction_algorithms=None,
):
    logging.basicConfig(level=logging.INFO)
    search = SearchMethodSurvival(
        output_folder=output_folder,
        imputation_methods=imputation_methods,
        scaling_methods=scaling_methods,
        feature_selection_algorithms=feature_selection_algorithms,
        survival_models_to_use=survival_models_to_use,
        search_method=search_method,
        search_budget_profile=search_budget_profile,
        random_search_n_iter=random_search_n_iter,
        train_pct=train_pct,
        test_pct=test_pct,
        selected_plots=selected_plots,
        cleaning_method=cleaning_method,
        cleaning_detail=cleaning_detail,
        cleaning_feature_level_method=cleaning_feature_level_method,
        cleaning_run_kwargs=cleaning_run_kwargs,
        duration_column=duration_column,
        event_column=event_column,
        event_positive=event_positive,
        duration_unit=duration_unit,
        cv_splits=cv_splits,
        cv_method=cv_method,
        external_path=external_test_path,
        correlation_analysis=correlation_analysis,
        correlation_method=correlation_method,
        correlation_threshold=correlation_threshold,
        eval_times=eval_times,
        eval_horizon_mode=eval_horizon_mode,
        eval_times_custom=eval_times_custom,
        eval_times_resolved=eval_times_resolved,
        eval_horizon_notes=eval_horizon_notes,
        bootstrap_ci=bootstrap_ci,
        bootstrap_iterations=bootstrap_iterations,
        n_jobs_outer=n_jobs_outer,
        n_jobs_inner=n_jobs_inner,
        n_jobs_outer_ram_cap=n_jobs_outer_ram_cap,
        cpu_budget=cpu_budget,
        blas_threads=blas_threads,
        skip_prepared_validation=skip_prepared_validation,
        prepared_data=prepared_data,
        external_data=external_data,
        adaptive_throttle_enabled=adaptive_throttle_enabled,
        ram_percent=ram_percent,
        cpu_percent=cpu_percent,
        train_on_all_data=train_on_all_data,
        dimensionality_reduction_algorithms=dimensionality_reduction_algorithms,
    )
    from shared.search.search_progress import report_search_post_combo_stage
    report_search_post_combo_stage(
        output_folder,
        'Writing Final_Results.csv',
        detail='Merging combination metrics into Final_Results.csv…',
        force_percent=92,
    )
    search.merge_and_save_to_csv()
    report_search_post_combo_stage(
        output_folder,
        'Shutting down search workers',
        detail='Releasing parallel workers so the procedure can finish…',
        force_percent=94,
    )
    shutdown_parallel_workers(kill=True)
    # Metric comparison bars (C-index / Mean Cal / Slope / ICI) are drawn live in
    # Visualization from Final_Results.csv; do not write those PNGs at search time.
