# -*- coding: utf-8 -*-
"""
Import bridge so shared modules and main_window can use survival_analysis/.

Direct imports fail unless src/survival_analysis/ is on sys.path, and the root
differs under PyInstaller (sys._MEIPASS). This module finds the root, prepends
the folder and re-exports its APIs; survival_explanations is optional
(SURVIVAL_EXPLANATIONS_AVAILABLE). Lazy: load_survival_gui_class() returns
SurvivalGUI, load_survival_main_search() returns search_survival.main_search
(cached in sys.modules).
"""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if getattr(sys, 'frozen', False):
    _CODE_DIR = getattr(sys, '_MEIPASS', _CODE_DIR)
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
if _SURVIVAL_DIR not in sys.path:
    sys.path.insert(0, _SURVIVAL_DIR)

from survival_models import SurvivalModels  # noqa: E402
from survival_validation import (  # noqa: E402
    DURATION_UNIT_DAYS,
    DURATION_UNIT_MONTHS,
    DURATION_UNIT_WEEKS,
    DURATION_UNIT_YEARS,
    SurvivalColumnRoles,
    build_survival_frame,
    duration_unit_from_column_name,
    event_column_coding_description,
    infer_duration_unit,
    infer_event_positive_for_column,
    normalize_duration_to_days,
    resolve_event_positive,
    resolve_roles_duration_unit,
    suggest_event_column,
    suggest_time_column,
    validate_survival_dataframe,
)
from survival_config import (  # noqa: E402
    DEFAULT_EVAL_TIMES,
    DEFAULT_EVAL_TIME_LABELS,
    DEFAULT_SURVIVAL_CONFIG,
)
from survival_metrics import (  # noqa: E402
    evaluate_fitted_search,
    evaluate_pipeline_splits,
    harrell_c_index,
)
from survival_artifacts import scan_pipeline_catalog  # noqa: E402
from survival_model_export import (  # noqa: E402
    export_pipeline_outputs_for_interpretability,
    load_aft_coefficients_entry,
    model_dir_has_survival_exports,
)
from survival_results_format import (  # noqa: E402
    format_survival_csv_details_text,
    is_descriptive_survival_result_row,
    looks_like_survival_results,
    normalize_survival_result_row,
    normalize_survival_results_dataframe,
    survival_export_metric_sections,
    survival_metrics_layout_for_row,
    survival_metrics_card_rows,
    survival_results_context_lines,
)
from survival_interpretability_pipeline import (  # noqa: E402
    align_survival_pipeline_input,
    load_survival_pipeline_input_feature_names,
    prepare_survival_interpretability_data,
    run_survival_pipeline_predict,
    transform_survival_to_model_and_display_input,
    transform_survival_to_model_input,
)
from survival_interpretability import (  # noqa: E402
    DataFrameModelWrapper,
    DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE,
    KAPLAN_MEIER_INTERPRETABILITY_MESSAGE,
    KaplanMeierInterpretabilityError,
    compute_survival_permutation_importance,
    create_survival_interpret_object,
    detect_survival_model_name_from_pkl,
    ensure_survival_estimator_sklearn_fitted,
    generate_aft_acceleration_plot,
    generate_cox_coefficient_plot,
    generate_survival_lime_plot,
    generate_survival_risk_plot,
    generate_survshap_plot,
    get_interpretability_methods,
    get_plot_configs,
    get_interpretability_plot_groups,
    interpretability_plot_label,
    gui_has_kaplan_meier_only_selection,
    interpretability_methods_for_survival_model,
    survival_model_supports_survshap,
    survshap_missing_survival_function_message,
    explain_with_capped_kernel_shap,
    is_heavy_survshap_kernel_model,
    KERNEL_SHAP_NSAMPLES,
    HEAVY_SURVSHAP_MAX_BACKGROUND,
    HEAVY_SURVSHAP_MAX_EVAL,
    HEAVY_SURVSHAP_NSAMPLES,
    SURVIVAL_KERNEL_SHAP_MAX_BACKGROUND,
    SURVIVAL_KERNEL_SHAP_MAX_EVAL,
    run_survshap_native_explainer,
    SurvivalSHAPExplainer,
    SurvSHAPCancelled,
    build_survival_shap_explainer,
    select_survshap_explain_rows,
    select_survshap_time_keys,
    shutdown_survshap_loky_workers,
    survshap_cache_fingerprint,
    save_survshap_cache,
    load_survshap_cache,
    save_survshap_npz,
    load_survshap_npz,
    survshap_user_archive_filename,
    survshap_archive_name_matches,
    survshap_archive_identity,
    survshap_archive_rows_match,
    combo_stem_from_pkl_path,
    ensure_survshap_npz_path,
    resolve_survshap_n_jobs,
    resolve_survshap_n_train_samples,
    format_survshap_duration,
    survshap_matrices_to_risk_arrays,
    resolve_survshap_cache_paths,
    try_load_survshap_session_cache,
    persist_survshap_session_cache,
    apply_survshap_cache_to_interpret,
    survshap_matrices_to_by_horizon,
    resolve_survshap_results_root,
    SURVSHAP_DEFAULT_N_PATIENTS,
    SURVSHAP_DEFAULT_N_TRAIN_SAMPLES,
    SURVSHAP_DEFAULT_N_JOBS,
    survshap_coalition_budget,
    survshap_method_description,
    run_survival_lime_native_explainer,
    SurvivalExplainableModel,
    SurvivalHorizonEstimator,
    predict_survival_probability_at_time,
    predict_event_probability_at_time,
    HORIZON_EVENT_PROB_LABEL,
    HORIZON_EVENT_PROB_SECTION,
    predict_survival_curve_matrix,
    predict_cumulative_hazard_matrix,
    horizon_label_days,
    resolve_interpret_eval_times,
    eval_times_from_results_row,
    encode_horizon_plot_id,
    parse_horizon_plot_id,
    is_horizon_plot_id,
    nearest_horizon_time,
    select_interpret_plot_horizons,
    build_horizon_plot_entries,
    MAX_INTERPRET_HORIZON_PLOT_BUTTONS,
    is_descriptive_survival_model_name,
    is_kaplan_meier_interpretability_blocked,
    is_kaplan_meier_survival_model,
    is_survival_interpretability_mode,
    load_survival_interpretability_tables,
    prepare_survival_interpretability_session,
    run_prediction_smoke_test,
    select_estimator_for_interpretability,
)
try:
    from survival_explanations import (  # noqa: E402
        get_survival_interpretability_method_explanations,
        get_survival_results_metric_explanations,
        get_survival_visualization_plot_explanations,
    )
    SURVIVAL_EXPLANATIONS_AVAILABLE = True
except ImportError:
    SURVIVAL_EXPLANATIONS_AVAILABLE = False

    def get_survival_results_metric_explanations() -> str:
        return ''

    def get_survival_visualization_plot_explanations() -> str:
        return ''

    def get_survival_interpretability_method_explanations() -> str:
        return ''

def load_survival_gui_class():
    """Load SurvivalGUI class from survival_analysis/survival_gui.py."""
    import importlib.util
    gui_path = os.path.join(_SURVIVAL_DIR, 'survival_gui.py')
    spec = importlib.util.spec_from_file_location('SurvivalGUI_module', gui_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SurvivalGUI


def load_survival_main_search():
    """Load main_search from survival_analysis/search_survival.py."""
    import importlib.util
    search_path = os.path.join(_SURVIVAL_DIR, 'search_survival.py')
    module_name = 'search_survival'
    if module_name in sys.modules:
        return sys.modules[module_name].main_search
    spec = importlib.util.spec_from_file_location(module_name, search_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod.main_search


__all__ = [
    'SurvivalModels',
    'SurvivalColumnRoles',
    'build_survival_frame',
    'duration_unit_from_column_name',
    'event_column_coding_description',
    'infer_duration_unit',
    'normalize_duration_to_days',
    'DURATION_UNIT_DAYS',
    'DURATION_UNIT_MONTHS',
    'DURATION_UNIT_WEEKS',
    'DURATION_UNIT_YEARS',
    'infer_event_positive_for_column',
    'resolve_event_positive',
    'resolve_roles_duration_unit',
    'suggest_event_column',
    'suggest_time_column',
    'validate_survival_dataframe',
    'DEFAULT_SURVIVAL_CONFIG',
    'DEFAULT_EVAL_TIMES',
    'DEFAULT_EVAL_TIME_LABELS',
    'evaluate_fitted_search',
    'evaluate_pipeline_splits',
    'harrell_c_index',
    'scan_pipeline_catalog',
    'model_dir_has_survival_exports',
    'load_aft_coefficients_entry',
    'survival_metrics_layout_for_row',
    'survival_metrics_card_rows',
    'is_descriptive_survival_result_row',
    'survival_results_context_lines',
    'survival_export_metric_sections',
    'looks_like_survival_results',
    'normalize_survival_result_row',
    'normalize_survival_results_dataframe',
    'export_pipeline_outputs_for_interpretability',
    'run_prediction_smoke_test',
    'select_estimator_for_interpretability',
    'DataFrameModelWrapper',
    'DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE',
    'KAPLAN_MEIER_INTERPRETABILITY_MESSAGE',
    'KaplanMeierInterpretabilityError',
    'detect_survival_model_name_from_pkl',
    'interpretability_methods_for_survival_model',
    'survival_model_supports_survshap',
    'survshap_missing_survival_function_message',
    'is_descriptive_survival_model_name',
    'is_kaplan_meier_interpretability_blocked',
    'is_kaplan_meier_survival_model',
    'gui_has_kaplan_meier_only_selection',
    'load_survival_interpretability_tables',
    'prepare_survival_interpretability_session',
    'create_survival_interpret_object',
    'get_interpretability_methods',
    'get_plot_configs',
    'get_interpretability_plot_groups',
    'interpretability_plot_label',
    'generate_survival_risk_plot',
    'generate_survshap_plot',
    'ensure_survival_estimator_sklearn_fitted',
    'generate_aft_acceleration_plot',
    'generate_cox_coefficient_plot',
    'generate_survival_lime_plot',
    'explain_with_capped_kernel_shap',
    'is_heavy_survshap_kernel_model',
    'KERNEL_SHAP_NSAMPLES',
    'HEAVY_SURVSHAP_MAX_BACKGROUND',
    'HEAVY_SURVSHAP_MAX_EVAL',
    'HEAVY_SURVSHAP_NSAMPLES',
    'SURVIVAL_KERNEL_SHAP_MAX_BACKGROUND',
    'SURVIVAL_KERNEL_SHAP_MAX_EVAL',
    'run_survshap_native_explainer',
    'SurvivalSHAPExplainer',
    'SurvSHAPCancelled',
    'build_survival_shap_explainer',
    'select_survshap_explain_rows',
    'select_survshap_time_keys',
    'shutdown_survshap_loky_workers',
    'survshap_cache_fingerprint',
    'save_survshap_cache',
    'load_survshap_cache',
    'save_survshap_npz',
    'load_survshap_npz',
    'survshap_user_archive_filename',
    'survshap_archive_name_matches',
    'survshap_archive_identity',
    'survshap_archive_rows_match',
    'combo_stem_from_pkl_path',
    'ensure_survshap_npz_path',
    'resolve_survshap_n_jobs',
    'resolve_survshap_n_train_samples',
    'format_survshap_duration',
    'survshap_matrices_to_risk_arrays',
    'resolve_survshap_cache_paths',
    'try_load_survshap_session_cache',
    'persist_survshap_session_cache',
    'apply_survshap_cache_to_interpret',
    'survshap_matrices_to_by_horizon',
    'resolve_survshap_results_root',
    'SURVSHAP_DEFAULT_N_PATIENTS',
    'SURVSHAP_DEFAULT_N_TRAIN_SAMPLES',
    'SURVSHAP_DEFAULT_N_JOBS',
    'survshap_coalition_budget',
    'survshap_method_description',
    'run_survival_lime_native_explainer',
    'SurvivalExplainableModel',
    'SurvivalHorizonEstimator',
    'predict_survival_probability_at_time',
    'predict_event_probability_at_time',
    'HORIZON_EVENT_PROB_LABEL',
    'HORIZON_EVENT_PROB_SECTION',
    'predict_survival_curve_matrix',
    'predict_cumulative_hazard_matrix',
    'horizon_label_days',
    'resolve_interpret_eval_times',
    'eval_times_from_results_row',
    'encode_horizon_plot_id',
    'parse_horizon_plot_id',
    'is_horizon_plot_id',
    'nearest_horizon_time',
    'select_interpret_plot_horizons',
    'build_horizon_plot_entries',
    'MAX_INTERPRET_HORIZON_PLOT_BUTTONS',
    'compute_survival_permutation_importance',
    'load_survival_pipeline_input_feature_names',
    'align_survival_pipeline_input',
    'prepare_survival_interpretability_data',
    'transform_survival_to_model_and_display_input',
    'transform_survival_to_model_input',
    'run_survival_pipeline_predict',
    'load_survival_gui_class',
    'load_survival_main_search',
    'get_survival_results_metric_explanations',
    'get_survival_visualization_plot_explanations',
    'get_survival_interpretability_method_explanations',
    'SURVIVAL_EXPLANATIONS_AVAILABLE',
]
