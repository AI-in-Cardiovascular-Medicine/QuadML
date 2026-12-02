# -*- coding: utf-8 -*-
"""
Classification hyperparameter search engine for QuadML.

Every combination of imputation, scaling, feature selection, and classifier is
built into a sklearn (or imblearn) Pipeline, tuned with GridSearchCV or
RandomizedSearchCV, and evaluated on train / test / optional external splits.
GUI entry: ``run_classification_search``, which constructs ``SearchMethod``
(the search runs during ``__init__``) and merges outputs into ``Final_Results.csv``.

``SearchMethod`` loads ``final_file.csv``, resolves binary vs multiclass (via
``classification_imbalance``), remaps external multiclass label codes, configures
imbalance handling (CV method, F1 scoring, class weights / SMOTE), optionally
filters correlated features, and parallelizes combinations with adaptive
outer-job throttling.

Per combination it writes metrics JSON, plot-cache NPZ arrays (ROC, PR,
confusion matrix, calibration, decision curve, separation, gains/lift), optional
PNGs, selected-feature exports, and feature-importance text. Large curve/matrix
fields stay out of ``Final_Results.csv`` so Visualization can redraw live via
``classification_visualization`` and ``classification_plots``. Run-level files:
``classification_run_config.json``, ``class_balance_report.json``,
``Failed_Combinations.csv``.

``MainPipeline.get_pipeline`` order: [outlier feature transform], [outlier row
sampler], [correlation filter], imputation, scaling, feature selection,
dimensionality reduction, [SMOTE], classifier. Outlier cleaning is fitted inside
each CV fold, not on all of X_train before search.

Related: ``Classifiers`` / ``ClassifiersGUI`` (model registry and selection UI).
"""
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit, KFold, LeaveOneOut
from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_METHOD_GRID, SEARCH_METHOD_RANDOM, normalize_search_method,
    CV_METHOD_SHUFFLE_SPLIT, CV_METHOD_K_FOLD, CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_LEAVE_ONE_OUT, CV_METHOD_STRATIFIED_SHUFFLE_SPLIT, normalize_cv_method,
    DEFAULT_RANDOM_SEARCH_N_ITER, resolve_random_search_n_iter,
    coerce_random_search_n_iter,
    DEFAULT_SEARCH_BUDGET_PROFILE, normalize_search_budget_profile,
    apply_search_budget_to_param_grid,
    pin_user_params_in_search_space,
)
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, roc_auc_score, accuracy_score
import json
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
try:
    from .classification_config import (
        CLASSIFICATION_DIM_REDUCTION_METHODS,
        CLASSIFICATION_FEATURE_SELECTION_METHODS,
        FEATURE_PIPELINE_METHOD_NONE,
        filter_classification_dim_reduction_algorithms,
        filter_classification_feature_selection_algorithms,
        format_feature_pipeline,
        split_legacy_mixed_feature_algorithms,
    )
except ImportError:
    from classification_config import (
        CLASSIFICATION_DIM_REDUCTION_METHODS,
        CLASSIFICATION_FEATURE_SELECTION_METHODS,
        FEATURE_PIPELINE_METHOD_NONE,
        filter_classification_dim_reduction_algorithms,
        filter_classification_feature_selection_algorithms,
        format_feature_pipeline,
        split_legacy_mixed_feature_algorithms,
    )
from shared.pipeline.imputation import imputation, Imputer
from shared.results.run_config_report import SEARCH_CANDIDATES_COLUMN, search_candidates_evaluated
from shared.pipeline.scaling import make_scaling, Scaler
from shared.app.random_seed import SEED
from .classifiers import (
    Classifiers,
    CLASSIFICATION_IMPUTATION_RANDOM_DISTRIBUTIONS,
    SVC_MODEL_NAME,
    SVC_VARIANT_COLUMN,
    SVC_VARIANT_NYSTROEM,
    NystroemSVC,
    svc_variant_for_training_size,
    apply_search_budget_to_param_distributions,
    format_distribution_for_display,
    is_distributional_search_space,
    summarize_param_distributions,
)
from .classification_split import (
    MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE,
    has_internal_test_split as split_has_internal_test,
    resolve_split_percentages,
    train_on_all_data_enabled,
)
from .classification_imbalance import (
    BALANCE_STRATEGY_NONE,
    BALANCE_STRATEGY_SMOTE,
    IMBALANCE_MODE_AUTO,
    analyze_class_balance,
    class_distribution_payload,
    count_target_classes,
    extend_classifier_param_grid,
    get_search_scoring,
    normalize_balance_strategy,
    normalize_imbalance_mode,
    resolve_classification_problem_type,
    check_cv_scores_finite,
    resolve_effective_cv_method,
    should_apply_imbalance_handling,
    stratified_cv_settings,
    SHUFFLE_SPLIT_TEST_SIZE,
    write_imbalance_run_config,
    balanced_xgboost_classifier,
    stratified_split_problem,
    xgboost_uses_balanced_weights,
)
from .classification_threshold import (
    DECISION_THRESHOLD_MANUAL,
    DECISION_THRESHOLD_MODE_DEFAULT,
    DECISION_THRESHOLD_PREVALENCE,
    DECISION_THRESHOLD_YOUDEN,
    DEFAULT_MANUAL_DECISION_THRESHOLD,
    binary_labels_from_proba,
    decision_threshold_source_description,
    normalize_decision_threshold_mode,
    oof_effective_prior_threshold,
    oof_youden_threshold,
    parse_manual_decision_threshold,
    pipeline_probabilities_rebalanced,
    resolve_train_decision_threshold,
    roc_curve_index_for_threshold,
    roc_curve_with_operating_point,
    decision_threshold_mode_label,
    npv_from_confusion_counts,
    specificity_from_confusion_counts,
)
from shared.data.data_reading import DataLoader, run_data_reading
from shared.data.data_clean import DataCleaner, cleaning_main
from shared.data.data_identifier import DataIdentifier, run_data_identifier
from shared.plots.plotting import Plotting
from shared.results.bootstrap_ci import (
    DEFAULT_BOOTSTRAP_CI,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    compact_ci_columns_from_low_high,
    normalize_bootstrap_iterations,
    percentile_ci_from_replicates,
)
from shared.results.abbreviations import (
    combine_imputation_method_strategy,
    pipeline_pkl_save_path,
    pipeline_row_from_search_combo,
    safe_pipeline_filename_stem,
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
import logging
import csv
import time
import traceback
import shap
from tqdm import tqdm
import joblib
from joblib import dump, Parallel, delayed
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, log_loss,
    matthews_corrcoef, cohen_kappa_score, average_precision_score,
    balanced_accuracy_score, brier_score_loss,
)
from sklearn.preprocessing import label_binarize
from typing import Any, Dict, List, Union, Optional, Tuple
from datetime import datetime


# Plot names checked via SearchMethod.should_generate_plot.
# Heatmaps / combined overlays are rebuilt live in Visualization from Final_Results.csv.
CLASSIFICATION_CSV_REBUILDABLE_PLOT_TYPES = frozenset({
    'Heatmaps of Results',
    'Combined ROC Curves',
    'Combined Precision-Recall Curves',
})

# Optional search PNGs; curve/CM arrays are always written to plot-cache NPZ.
# Visualization rebuilds from that NPZ (or legacy Final_Results.csv curve columns).
# PNGs generated only when explicitly listed in selected_plots.
CLASSIFICATION_OPTIONAL_SEARCH_PLOT_TYPES = frozenset({
    'Confusion Matrices',
    'ROC Curves',
    'Precision-Recall Curves',
})

# Need y_true + probability scores (not in slim Final_Results.csv).
# Always generated for binary runs when selected_plots is empty (GUI default).
CLASSIFICATION_REQUIRED_SEARCH_PLOT_TYPES = frozenset({
    'Cumulative Gains & Lift Charts',
    'Class Probability Distributions (Separation Plot)',
})

# Large curve/matrix fields kept in plot-cache NPZ, omitted from Final_Results.csv / combo JSON.
_RESULTS_CURVE_ARRAY_KEY_MARKERS = (
    'Thresholds ',
    'Precision Values',
    'Recall Values',
    'TPR ',
    'FPR ',
    'Confusion_matrix',
    'FPR OVR',
    'TPR OVR',
    'Precision OVR',
    'Recall OVR',
    'Calibration Prob',
    'Precision_Recall',  # legacy Thresholds Precision_Recall typo
)

CLASSIFICATION_SEARCH_SAVED_PLOT_TYPES = (
    CLASSIFICATION_OPTIONAL_SEARCH_PLOT_TYPES | CLASSIFICATION_REQUIRED_SEARCH_PLOT_TYPES
)
# SVC Platt scaling (probability=True) makes each fit about 6 times slower. The search
# skips it for binary targets (roc_auc already scores decision_function, so
# results are identical) and for large multiclass sets (macro OvR AUC on
# decision scores); the selected model is refit with probabilities.
SVC_NO_PROBA_SEARCH_MULTICLASS_MIN_ROWS = 10000


def svc_search_without_probability(clf_name, problem_type, n_train_rows, search_scoring) -> bool:
    if clf_name != 'Support Vector Classifier' or search_scoring not in ('roc_auc', 'roc_auc_ovr'):
        return False
    if (problem_type or '').lower() != 'multiclass':
        return True
    return n_train_rows > SVC_NO_PROBA_SEARCH_MULTICLASS_MIN_ROWS


def ovr_macro_auc_decision_scorer(estimator, X, y):
    """Macro one-vs-rest ROC-AUC on decision_function scores (roc_auc_ovr without predict_proba)."""
    scores = estimator.decision_function(X)
    y_bin = label_binarize(y, classes=estimator.classes_)
    return float(np.mean([roc_auc_score(y_bin[:, k], scores[:, k]) for k in range(scores.shape[1])]))


def _nanmean_or_nan(values) -> float:
    """Mean over the defined (non-NaN) values; NaN when none is defined."""
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else float('nan')


def classes_missing_from_split(y, class_names, display_names=None):
    """Display names of the classes with no subject in ``y``."""
    names = list(display_names or class_names)
    y_arr = np.asarray(y).ravel()
    return [str(names[k]) for k, c in enumerate(class_names) if not np.any(y_arr == c)]


def missing_classes_by_split(search) -> Dict[str, List[str]]:
    """{split: missing class names} for the test and external sets (only splits missing one)."""
    out = {}
    names = getattr(search, 'class_display_names', None)
    for split in ('test', 'external'):
        y = getattr(search, f'y_{split}', None)
        if y is None or len(y) == 0:
            continue
        missing = classes_missing_from_split(y, search.class_names, names)
        if missing:
            out[split] = missing
    return out


def missing_classes_note(split, missing, class_names, display_names, problem_type) -> str:
    """One log line explaining how metrics are computed on a split missing classes."""
    label = 'External' if split == 'external' else split.title()
    if (problem_type or '').lower() == 'binary':
        positive = str(list(display_names or class_names)[1])
        undefined = 'Recall and F1-score' if missing == [positive] else 'Specificity'
        return (
            f'{label} set has no subjects of class {missing[0]!r}: ROC-AUC {label}, '
            f'{undefined} {label} are undefined and left empty.'
        )
    return (
        f'{label} set has no subjects of class(es) {missing} (of {len(class_names)}): '
        f'ROC-AUC, Recall and F1-score {label} are averaged over the classes present; '
        f'Precision {label} also counts a missing class the model predicts (precision 0).'
    )


def guarded_roc_auc(y_true, y_proba, class_names, problem_type):
    """ROC-AUC that never raises on a split missing a class: NaN for a binary split with
    one class; for multiclass, the macro one-vs-rest mean over the classes present."""
    y = np.asarray(y_true).ravel()
    present = [k for k, c in enumerate(class_names) if np.any(y == c)]
    if len(present) < 2:
        return float('nan')
    proba = np.asarray(y_proba, dtype=float)
    if (problem_type or '').lower() == 'binary':
        scores = proba[:, 1] if proba.ndim == 2 else proba
        return float(roc_auc_score(y == class_names[1], scores))
    if len(present) == len(class_names):
        return float(roc_auc_score(y, proba, labels=list(class_names), multi_class='ovr', average='macro'))
    return float(np.mean([roc_auc_score(y == class_names[k], proba[:, k]) for k in present]))


CLASSIFICATION_FAILED_COMBINATIONS_FILENAME = 'Failed_Combinations.csv'
CLASSIFICATION_FAILED_COMBINATIONS_ABORT_THRESHOLD = 0.85


def is_results_curve_array_key(key: str) -> bool:
    """True for large curve/matrix fields stored in plot-cache NPZ, not CSV/JSON."""
    if not key:
        return False
    return any(marker in key for marker in _RESULTS_CURVE_ARRAY_KEY_MARKERS)


CLASSIFICATION_RUN_CONFIG_FILENAME = 'classification_run_config.json'


def resolve_classification_fs_dr_algorithms(
    feature_selection_algorithms,
    dimensionality_reduction_algorithms=None,
):
    """
    Build FS and DR lists for the combinatorial search.

    When ``dimensionality_reduction_algorithms`` is None, DR methods still
    present in the mixed FS list are moved to the DR list so search becomes
    sequential FS x DR instead of alternatives.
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
                name in CLASSIFICATION_DIM_REDUCTION_METHODS
                and name != FEATURE_PIPELINE_METHOD_NONE
            ):
                continue
            fs_raw.append((name, dict(params or {})))
        fs_list = filter_classification_feature_selection_algorithms(fs_raw)
        dr_list = filter_classification_dim_reduction_algorithms(
            dimensionality_reduction_algorithms,
        )

    if not fs_list:
        fs_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    if not dr_list:
        dr_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    return fs_list, dr_list


def classification_result_fs_dr_fields(
    feature_selection,
    dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE,
):
    """CSV / JSON identity fields for sequential FS then DR."""
    dr = str(dimensionality_reduction or FEATURE_PIPELINE_METHOD_NONE)
    return {
        'Feature Selection': feature_selection,
        'Dimensionality Reduction': dr,
        'Feature Pipeline': format_feature_pipeline(feature_selection, {}, dr, {}),
    }


def build_classification_run_config(search: Any) -> Dict[str, Any]:
    """
    Assemble the run-level classification search settings dict.

    Covers cleaning, search/CV, split, target, problem type / imbalance policy,
    bootstrap CI, plots, parallel jobs, and summarized method catalogs (with
    backend param grids). Saved once per search by ``write_classification_run_config`` as ``classification_run_config.json``
    beside ``Final_Results.csv``, not in every combination JSON.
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

    cleaning_detail = resolve_cleaning_detail(search)

    clf_obj = getattr(search, 'classifier_obj', None)
    backend_grids = getattr(clf_obj, 'param_grids', None) if clf_obj is not None else None
    fs_algorithms, dr_algorithms = resolve_classification_fs_dr_algorithms(
        search.feature_selection_algorithms,
        getattr(search, 'dimensionality_reduction_algorithms', None),
    )
    pipeline = summarize_pipeline_catalogs(
        imputation_methods=search.imputation_methods,
        scaling_methods=search.scaling_methods,
        feature_selection_algorithms=fs_algorithms,
        classifiers_to_use=search.classifiers_to_use,
        backend_classifier_param_grids=backend_grids,
    )
    attach_searched_spaces(search, pipeline, 'classifiers', format_distribution_for_display)

    payload: Dict[str, Any] = {
        'schema_version': 3,
        'mode': 'classification',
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
        'problem_type': search.problem_type,
        'problem_type_resolution': getattr(search, 'problem_type_resolution', None),
        'imbalance_mode': getattr(search, 'imbalance_mode', None),
        'balance_strategy': getattr(search, 'balance_strategy', None),
        'decision_threshold_mode': getattr(
            search, 'decision_threshold_mode', DECISION_THRESHOLD_MODE_DEFAULT
        ),
        'decision_threshold_manual': getattr(
            search, 'decision_threshold_manual', DEFAULT_MANUAL_DECISION_THRESHOLD
        ),
        'decision_threshold_source': decision_threshold_source_description(
            getattr(search, 'decision_threshold_mode', DECISION_THRESHOLD_MODE_DEFAULT)
        ),
        'bootstrap_ci': bool(getattr(search, 'bootstrap_ci', DEFAULT_BOOTSTRAP_CI)),
        'bootstrap_iterations': int(
            getattr(search, 'bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS)
            or DEFAULT_BOOTSTRAP_ITERATIONS
        ),
        'imbalance_handling_active': getattr(search, 'imbalance_handling_active', None),
        'search_scoring': getattr(search, 'search_scoring', None),
        'selected_plots': list(search.selected_plots or []),
        'n_jobs_outer': search.n_jobs_outer,
        'n_jobs_inner': search.n_jobs_inner,
        'imputation': pipeline['imputation'],
        'scaling': pipeline['scaling'],
        'feature_selection': pipeline['feature_selection'],
        'dimensionality_reduction': summarize_feature_selection_methods(dr_algorithms),
        'classifiers': pipeline['classifiers'],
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
    missing = missing_classes_by_split(search)
    if missing:
        payload['classes_missing_by_split'] = missing
    return payload


def write_classification_run_config(output_folder: str, payload: Dict[str, Any]) -> Optional[str]:
    """
    Write ``classification_run_config.json`` into ``output_folder`` (created if needed).

    Values go through ``to_json_serializable``. Returns the path, or ``None`` if
    the folder is empty/missing or the write fails. Called once per run.
    """
    if not output_folder:
        return None
    path = os.path.join(output_folder, CLASSIFICATION_RUN_CONFIG_FILENAME)
    try:
        os.makedirs(output_folder, exist_ok=True)
        from shared.results.results_format import to_json_serializable
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(to_json_serializable(payload), handle, indent=2, ensure_ascii=False)
        return path
    except OSError as exc:
        logger.warning(f'Could not write classification run config: {exc}')
        return None


"""To measure the run time of search algorithm"""
def measure_runtime(func):
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result_time = func(*args, **kwargs)
        runtime = round(time.perf_counter() - start_time, 3)
        print(f"Runtime for {func.__name__}: {runtime} seconds")
        return result_time
    return wrapper


def resolve_estimator_classes(estimator) -> np.ndarray:
    """
    Return class labels whose order matches ``predict_proba`` columns.

    Checks ``classes_`` on the estimator, then ``best_estimator_``, then the
    ``classifier`` pipeline step, so argmax indices map to the right labels.
    Raises ``AttributeError`` if none is found.
    """
    classes = getattr(estimator, 'classes_', None)
    if classes is not None:
        return np.asarray(classes)
    best = getattr(estimator, 'best_estimator_', None)
    if best is not None:
        classes = getattr(best, 'classes_', None)
        if classes is not None:
            return np.asarray(classes)
        steps = getattr(best, 'named_steps', None) or {}
        clf = steps.get('classifier')
        if clf is not None and getattr(clf, 'classes_', None) is not None:
            return np.asarray(clf.classes_)
    raise AttributeError(
        'Fitted estimator has no classes_ for mapping predict_proba columns to labels.'
    )


def labels_from_predict_proba(y_proba, classes) -> np.ndarray:
    """
    Hard labels from a probability matrix via argmax.

    Matches sklearn's default ``predict`` for probabilistic classifiers
    (binary threshold 0.5 / multiclass majority probability).
    """
    y_proba = np.asarray(y_proba)
    classes = np.asarray(classes)
    if y_proba.ndim != 2:
        raise ValueError(f'predict_proba must be 2-D, got shape {y_proba.shape}')
    if classes.shape[0] != y_proba.shape[1]:
        raise ValueError(
            f'classes length ({classes.shape[0]}) must match proba columns ({y_proba.shape[1]})'
        )
    return classes[np.argmax(y_proba, axis=1)]


def predict_labels_and_proba(estimator, X) -> Tuple[np.ndarray, np.ndarray]:
    """
    Score ``X`` with one ``predict_proba`` call and derive hard labels.

    Avoids a separate ``predict`` pass: labels come from argmax over
    probabilities via ``labels_from_predict_proba`` and
    ``resolve_estimator_classes``. Returns ``(y_pred, y_proba)``.
    """
    y_proba = estimator.predict_proba(X)
    y_pred = labels_from_predict_proba(y_proba, resolve_estimator_classes(estimator))
    return y_pred, np.asarray(y_proba)


def fitted_pipeline(estimator):
    """Return the fitted sklearn/imblearn pipeline (unwrap Grid/Random search)."""
    return getattr(estimator, 'best_estimator_', estimator)


def selected_feature_names(fs_step, feature_columns) -> list:
    """
    Selected feature names from a fitted FeatureSelector (no transform).

    ``get_selected_features`` only needs column labels + the fitted support mask.
    """
    columns = list(feature_columns)
    return fs_step.get_selected_features(pd.DataFrame(columns=columns))


def impute_feature_frame(estimator, X, feature_columns=None) -> pd.DataFrame:
    """Run the fitted pre-imputation steps and imputer; return a DataFrame aligned to ``feature_columns``."""
    from shared.data.data_clean import apply_pre_imputation_steps

    pipe = fitted_pipeline(estimator)
    imputer = pipe.named_steps['imputation_method']
    X = apply_pre_imputation_steps(pipe, X)
    cols = list(feature_columns) if feature_columns is not None else list(X.columns)
    cols = [c for c in cols if c in X.columns]
    index = getattr(X, 'index', None)
    imputed = imputer.transform(X)
    return pd.DataFrame(imputed, columns=cols, index=index)


def predict_labels_and_proba_from_imputed(
    estimator,
    imputed_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Continue the pipeline after imputation:
    scale, feature_selection, dimensionality_reduction, classifier.

    Skips the sampler step (fit-only for SMOTE). Avoids a second impute transform.
    """
    pipe = fitted_pipeline(estimator)
    steps = pipe.named_steps
    Xt = imputed_df
    scaler = steps.get('scaling_method')
    if scaler is not None:
        Xt = scaler.transform(Xt)
    fs = steps.get('feature_selection')
    if fs is not None:
        Xt = fs.transform(Xt)
    dr = steps.get('dimensionality_reduction')
    if dr is not None:
        Xt = dr.transform(Xt)
    clf = steps['classifier']
    y_proba = np.asarray(clf.predict_proba(Xt))
    y_pred = labels_from_predict_proba(y_proba, resolve_estimator_classes(estimator))
    return y_pred, y_proba


def build_selected_features_export(
    estimator,
    imputed_df: pd.DataFrame,
    y=None,
    *,
    sample_ids=None,
    prediction=None,
    prediction_probability=None,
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
    selected = selected_feature_names(fs, imputed_df.columns)
    export_cols = export_columns_for_selected_features_csv(
        imputed_df, selected, pipe.named_steps.get('scaling_method'),
    )
    export_df = pd.DataFrame(imputed_df[export_cols])
    if y is not None:
        export_df = pd.concat([export_df, pd.DataFrame(y)], axis=1)
    export_df = attach_sample_id_column(export_df, sample_ids)
    if prediction is not None:
        export_df['prediction'] = prediction
    if prediction_probability is not None:
        export_df['prediction_probability'] = prediction_probability
    return export_df, selected


def classifier_feature_importance_scores(model) -> Optional[np.ndarray]:
    """
    Per-selected-feature importance vector for ranking, or None if unavailable.

    - Tree / ensemble models: ``feature_importances_``
    - Linear models (Logistic / Lasso / Elastic Net / linear SVC): mean |coef_|
    - KNN and non-linear SVC: neither attribute, so None (no ranking file)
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
    # Binary: (1, n_features); multiclass: (n_classes, n_features)
    if arr.ndim == 1:
        return np.abs(arr)
    return np.mean(np.abs(arr), axis=0)


def write_classifier_feature_importance_txt(
    estimator,
    selected_features: list,
    output_folder: str,
    export_stem: str,
    *,
    model_step: str = 'classifier',
    top_k: int = 100,
) -> Optional[str]:
    """
    Write model feature-importance ranking once per pipeline combo.

    Importance comes from the fitted classifier on selected features (identical for
    train/test/external), so a single ``{export_stem}_important_features.txt`` is enough.
    Returns the path written, or None if the model has no usable importance scores.
    """
    pipe = fitted_pipeline(estimator)
    model = pipe.named_steps.get(model_step)
    importance_scores = classifier_feature_importance_scores(model)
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


# Curve / matrix fields already written to plot-cache NPZ (and optionally PNG) in the worker.
# Stripping them from Parallel return values avoids large pickle traffic.
_PARALLEL_HEAVY_RESULT_KEY_MARKERS: Tuple[str, ...] = (
    'TPR ',
    'FPR ',
    'Thresholds ',
    'Precision Values',
    'Recall Values',
    'F1-score Values',
    'Confusion_matrix',
    'FPR OVR',
    'TPR OVR',
    'AUC OVR',
    'Precision OVR',
    'Recall OVR',
    'AP OVR',
    'Precision per class',
    'Recall per class',
    'Decision Curve',
)


def is_parallel_heavy_result_key(key: str) -> bool:
    """True for large array fields that should not be shipped through joblib IPC."""
    if not key:
        return False
    return any(marker in key for marker in _PARALLEL_HEAVY_RESULT_KEY_MARKERS)


def slim_classification_result_for_ipc(result: Optional[Dict]) -> Optional[Dict]:
    """
    Strip large curve/matrix fields from a metrics dict before joblib IPC.

    Those arrays are already in the plot-cache NPZ, and shipping them back from
    workers is slow and memory-heavy. Keeps light keys (via
    ``is_parallel_heavy_result_key``); returns empty/None ``result`` unchanged.
    """
    if not result:
        return result
    return {
        key: value
        for key, value in result.items()
        if not is_parallel_heavy_result_key(key)
    }


def build_slim_plot_ipc_payload(
    *,
    clf_key: str,
    clf_name: str,
    output_folder: str,
    problem_type: str,
    plots_written: bool,
    external_csv_res: Optional[Dict] = None,
    external_res: Optional[Dict] = None,
) -> Dict:
    """Lightweight plot/meta payload for Parallel gather (no ROC/PR/CM/gains arrays)."""
    return {
        'clf_key': clf_key,
        'clf_name': clf_name,
        'output_folder': output_folder,
        'problem_type': problem_type,
        'plots_written': bool(plots_written),
        'external_csv_res': slim_classification_result_for_ipc(external_csv_res),
        'external_res': slim_classification_result_for_ipc(external_res),
    }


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
                f"in {len(miss['columns_with_missing'])} columns (imputation runs in ML pipeline)"
            )
        logging.info(f"Successfully loaded data from: {input_path}")
        print(f"[DEBUG] Successfully loaded data from: {input_path}")
        return df
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        print(f"[DEBUG] Error loading data: {e}")
        return None


class SearchMethod:

    def __init__(self, output_folder, imputation_methods, scaling_methods, feature_selection_algorithms, classifiers_to_use, search_method='RandomSearchCV', train_pct=80, test_pct=20, selected_plots=None, cleaning_method=None, cleaning_detail=None, cleaning_feature_level_method=None, cleaning_run_kwargs=None, target_column='class', cv_splits=5, cv_method='ShuffleSplit', external_path=None, correlation_analysis=False, correlation_method='pearson', correlation_threshold=0.99, problem_type=None, imbalance_mode=IMBALANCE_MODE_AUTO, balance_strategy=BALANCE_STRATEGY_NONE, search_budget_profile=None, random_search_n_iter=None, n_jobs_outer=None, n_jobs_inner=None, n_jobs_outer_ram_cap=None, cpu_budget=None, blas_threads=None, adaptive_throttle_enabled=True, ram_percent=None, cpu_percent=None, decision_threshold_mode=None, decision_threshold_manual=None, bootstrap_ci=False, bootstrap_iterations=DEFAULT_BOOTSTRAP_ITERATIONS, train_on_all_data=False, dimensionality_reduction_algorithms=None):
        # Log all received user configurations for transparency and debugging
        print("[CONFIG] Imputation methods received:", imputation_methods)
        print("[CONFIG] Scaling methods received:", scaling_methods)
        print("[CONFIG] Feature selection algorithms received:", feature_selection_algorithms)
        print("[CONFIG] Dimensionality reduction algorithms received:", dimensionality_reduction_algorithms)
        print("[CONFIG] Classifiers to use received:", classifiers_to_use)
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
        print("[CONFIG] Class imbalance handling:", imbalance_mode)
        print("[CONFIG] Class balance strategy:", balance_strategy)
        self.decision_threshold_mode = normalize_decision_threshold_mode(
            decision_threshold_mode
        )
        parsed_manual = parse_manual_decision_threshold(decision_threshold_manual)
        self.decision_threshold_manual = (
            DEFAULT_MANUAL_DECISION_THRESHOLD if parsed_manual is None else parsed_manual
        )
        self._combo_decision_threshold = None
        self._combo_decision_threshold_rule = None
        print(
            "[CONFIG] Decision threshold mode:",
            self.decision_threshold_mode,
            f"(manual={self.decision_threshold_manual:g})"
            if self.decision_threshold_mode == DECISION_THRESHOLD_MANUAL
            else '',
        )
        self.bootstrap_ci = bool(bootstrap_ci)
        self.bootstrap_iterations = normalize_bootstrap_iterations(
            bootstrap_iterations, default=DEFAULT_BOOTSTRAP_ITERATIONS
        )
        print(
            "[CONFIG] Bootstrap CIs:",
            'on' if self.bootstrap_ci else 'off',
            f"(n={self.bootstrap_iterations})" if self.bootstrap_ci else '',
        )
        print(f"[CONFIG] Parallelism: up to {n_jobs_outer} combinations at once"
              + (f"; up to {n_jobs_inner} CV/search workers per combination" if n_jobs_inner else ""))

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
        self.dimensionality_reduction_algorithms = dimensionality_reduction_algorithms
        self.classifiers_to_use = classifiers_to_use
        self.output_folder = output_folder  # store output folder
        self.train_pct = train_pct
        self.test_pct = test_pct
        self.has_internal_test_split = split_has_internal_test(self.train_on_all_data)
        self.cleaning_method = cleaning_method
        self.cleaning_detail = cleaning_detail if isinstance(cleaning_detail, dict) else None
        # Raw (non-combined) Feature-Level method name + run kwargs (sample
        # level method, thresholds, Missing/Outlier Threshold pct settings).
        # Feature/sample cleaning is fitted inside each CV fold via pipeline
        # steps; run_outlier_cleaning() only drops held-out high-missing rows
        # and writes cleaning_report.json. Display-only:
        # cleaning_method / cleaning_detail.
        self.cleaning_feature_level_method = cleaning_feature_level_method
        self.cleaning_run_kwargs = dict(cleaning_run_kwargs or {})
        self.cleaning_report = None
        self._categorical_missing_groups = None
        self.target_column = target_column
        self.cv_splits = cv_splits
        self.user_cv_method = normalize_cv_method(cv_method)
        self.cv_method = self.user_cv_method
        self.imbalance_mode = normalize_imbalance_mode(imbalance_mode)
        self.balance_strategy = normalize_balance_strategy(balance_strategy)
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
        self.imbalance_handling_active = False
        self.search_scoring = None
        self.class_balance_report = {}
        self.class_distribution_splits = {}
        self.correlation_analysis = correlation_analysis
        self.correlation_method = correlation_method
        self.correlation_threshold = correlation_threshold
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.results_dict = {}           
        self.test_results_dict = {}      
        self.train_test_dict = {}       
        self.test_test_dict = {}        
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
        self.results_train_list = []
        self.results_test_list = []
        self.results_external_list = []
        self.test_results_csv_list = []
        self.train_results_csv_list = []
        self.external_results_csv_list = []
        self.run_times = [] 
        self.roc_train_all = {}                        
        self.roc_test_all = {}                        
        self.precision_recall_train_all = {}                
        self.precision_recall_test_all = {}                
        self.prepared_data = load_dataframe_from_output_dir(output_folder)
        if self.prepared_data is None:
            raise ValueError(f"Failed to load data from {os.path.join(output_folder, 'final_file.csv')}")
        
        # Detect / validate problem type against real class count (never trust a
        # forced binary/multiclass that disagrees with nunique).
        n_classes = count_target_classes(self.prepared_data[self.target_column])
        resolution = resolve_classification_problem_type(problem_type, n_classes)
        self.problem_type = resolution['problem_type']
        self.problem_type_resolution = resolution
        self.n_classes = int(resolution['n_classes'])
        print(f"[CONFIG] {resolution['message']}")
        if resolution.get('overridden'):
            print(
                f"[CONFIG] Overrode requested problem_type="
                f"{resolution.get('requested')!r} -> {self.problem_type!r}"
            )


        # External multi-class compatibility: ensure external label *codes* match training codes.
        #
        # DataIdentifier encodes multi-class protected labels via factorization. The integer codes
        # can differ across datasets (training vs external). When a training class_label_map.json
        # exists, remapping is required: soft-failing would leave external evaluation silently wrong.
        if (
            self.problem_type == 'multiclass'
            and self.y_external is not None
            and self.external_path
            and os.path.isfile(os.path.join(self.output_folder, 'class_label_map.json'))
        ):
            from .classification_visualization import (
                ExternalLabelRemapError,
                remap_external_multiclass_labels,
            )
            train_map_path = os.path.join(self.output_folder, 'class_label_map.json')
            ext_dir = os.path.dirname(os.path.abspath(self.external_path))
            ext_map_path = os.path.join(ext_dir, 'class_label_map.json')
            try:
                mapped, valid, stats = remap_external_multiclass_labels(
                    self.y_external,
                    train_map_path,
                    ext_map_path,
                    target_column=self.target_column,
                )
            except ExternalLabelRemapError as exc:
                raise ExternalLabelRemapError(
                    f'External multiclass evaluation aborted: {exc}'
                ) from exc
            if not bool(valid.all()):
                self.X_external = self.X_external.loc[valid]
                self.y_external = mapped
                if getattr(self, 'sample_id_external', None) is not None:
                    self.sample_id_external = self.sample_id_external.loc[valid]
                print(
                    f"[EXTERNAL] Remapped external multiclass labels; "
                    f"dropped {stats['n_dropped']}/{stats['n_total']} "
                    f"row(s) with unknown codes."
                )
            else:
                self.y_external = mapped
                print('[EXTERNAL] Remapped external multiclass label codes to match training.')
        
        self._target_code_map = self._encode_target_to_contiguous_codes()
        # Belt-and-suspenders: keep external labels within training classes even when
        # encode took the early 0..k-1 path or a prior remap left leftovers.
        self._drop_external_unseen_labels(
            set(self.prepared_data[self.target_column].dropna().unique().tolist())
        )
        self.class_names = sorted(self.prepared_data[self.target_column].dropna().unique().tolist())

        print(f"[CONFIG] Number of classes: {self.n_classes}")
        print(f"[CONFIG] Class names: {self.class_names}")
        self._init_class_label_metadata()
        
        self.classifier_obj = Classifiers()
        self.split_data()
        for split, missing in missing_classes_by_split(self).items():
            print('[CLASSES] ' + missing_classes_note(
                split, missing, self.class_names, getattr(self, 'class_display_names', None), self.problem_type,
            ))
        self.run_outlier_cleaning()
        self._setup_imbalance_handling()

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
            log_shared_cache_stats(pipeline_cache_dir(self.output_folder), 'CLASSIFICATION')
            clear_pipeline_cache(pipeline_cache_dir(self.output_folder))
    
    def should_generate_plot(self, plot_type):
        """
        Whether SEARCH should write a plot artifact for ``plot_type``.

        - CSV-rebuildable charts (heatmaps, combined ROC/PR) are never written here.
        - Empty ``selected_plots`` (GUI default): write only binary plots needing
          y_true/scores (gains & lift, separation). CM / ROC / PR arrays still go
          to the plot-cache NPZ.
        - Otherwise: only the listed types.
        """
        if plot_type in CLASSIFICATION_CSV_REBUILDABLE_PLOT_TYPES:
            return False
        if not self.selected_plots:
            if plot_type not in CLASSIFICATION_REQUIRED_SEARCH_PLOT_TYPES:
                return False
            # Gains / separation need positive-class scores (binary only).
            return getattr(self, 'problem_type', None) == 'binary'
        return plot_type in self.selected_plots

    def _any_search_saved_plots_requested(self) -> bool:
        """
        True when this run should generate any per-pipeline search plot.

        Empty ``selected_plots``: True only for binary tasks (gains/separation).
        Otherwise: True if any name is in ``CLASSIFICATION_SEARCH_SAVED_PLOT_TYPES``.
        Lets the plot pass be skipped entirely.
        """
        if not self.selected_plots:
            return getattr(self, 'problem_type', None) == 'binary'
        return any(
            name in CLASSIFICATION_SEARCH_SAVED_PLOT_TYPES
            for name in self.selected_plots
        )

    def _normalize_plot_payload(self, plot_data):
        """Convert pickled lists back to arrays so matplotlib can plot reliably."""
        if not plot_data:
            return plot_data
        payload = dict(plot_data)
        for key in ('cm_train', 'cm_test', 'cm_external'):
            if payload.get(key) is not None:
                payload[key] = np.asarray(payload[key])
        for key in ('roc_train_data', 'roc_test_data', 'roc_external_data'):
            data = payload.get(key)
            if data:
                fpr, tpr, auc_val = data
                payload[key] = (
                    np.asarray(fpr) if fpr is not None else None,
                    np.asarray(tpr) if tpr is not None else None,
                    auc_val,
                )
        for key in ('pr_train_data', 'pr_test_data', 'pr_external_data'):
            data = payload.get(key)
            if data:
                precision, recall = data
                payload[key] = (
                    np.asarray(precision) if precision is not None else None,
                    np.asarray(recall) if recall is not None else None,
                )
        for key in ('gains_train_data', 'gains_test_data', 'gains_external_data'):
            data = payload.get(key)
            if data:
                y_true, y_scores = data
                payload[key] = (np.asarray(y_true), np.asarray(y_scores))
        return payload

    def _combination_plots_exist(self, plot_data):
        """True if this pipeline already has at least one per-combination PNG on disk."""
        folder = plot_data.get('output_folder')
        clf_key = plot_data.get('clf_key', '')
        if not folder or not os.path.isdir(folder):
            return False
        markers = (
            '_confusion_matrix_train.png',
            '_roc_curve_train.png',
            '_precision_recall_train.png',
            '_cumulative_gains_lift_train.png',
            '_separation_plot_train.png',
        )
        for name in os.listdir(folder):
            if not name.lower().endswith('.png'):
                continue
            if clf_key and clf_key in name:
                if any(name.endswith(marker) for marker in markers):
                    return True
            safe = Plotting._classification_safe_plot_key(clf_key)
            if safe and safe[:48] in name:
                if any(name.endswith(marker) for marker in markers):
                    return True
        return False

    def _generate_combination_plots(self, plot_data, plotting):
        """Persist curve/CM arrays to plot-cache NPZ; optionally write PNGs."""
        clf_key = plot_data['clf_key']
        if self._any_search_saved_plots_requested():
            print(f"[PLOTS] Generating per-combination plots for: {clf_key}")
        else:
            print(f"[PLOTS] Persisting curve cache (no PNGs) for: {clf_key}")

        # Buffer NPZ field updates in memory; flush once per cache path.
        plotting.begin_classification_plot_cache_batch()
        try:
            self._persist_combination_curve_cache(plot_data, plotting)
            if self._any_search_saved_plots_requested():
                self._generate_combination_plots_body(plot_data, plotting)
        finally:
            plotting.flush_classification_plot_cache_batch()

    def _persist_combination_curve_cache(self, plot_data, plotting):
        """
        Always write ROC/PR/CM/(OvR) arrays into plot-cache NPZ.

        Final_Results.csv stays slim for ranking; Visualization rebuilds curves from NPZ.
        """
        clf_key = plot_data['clf_key']
        output_folder = plot_data['output_folder']
        problem_type = plot_data.get('problem_type')

        def _save_binary_roc(roc_data, subset, folder):
            if not roc_data or roc_data[0] is None or roc_data[1] is None:
                return
            auc_val = roc_data[2] if len(roc_data) > 2 else None
            arrays = {
                'fpr': np.asarray(roc_data[0], dtype=float),
                'tpr': np.asarray(roc_data[1], dtype=float),
            }
            if auc_val is not None:
                arrays['auc'] = np.array([float(auc_val)])
            plotting._save_classification_plot_arrays(
                folder, 'roc_curve', clf_key, subset, **arrays,
            )

        def _save_pr(pr_data, subset, folder):
            if not pr_data or pr_data[0] is None or pr_data[1] is None:
                return
            plotting._save_classification_plot_arrays(
                folder, 'precision_recall', clf_key, subset,
                precision=np.asarray(pr_data[0], dtype=float),
                recall=np.asarray(pr_data[1], dtype=float),
            )

        def _save_cm(cm, subset, folder):
            if cm is None:
                return
            plotting._save_classification_plot_arrays(
                folder, 'confusion_matrix', clf_key, subset,
                cm=np.asarray(cm, dtype=float),
            )

        def _save_ovr(ovr_tuple, macro_auc, subset, folder):
            if not ovr_tuple or not ovr_tuple[0]:
                return
            fpr_ovr, tpr_ovr, auc_ovr = ovr_tuple
            safe_fpr = [
                np.asarray(x, dtype=float) if x is not None else np.array([])
                for x in fpr_ovr
            ]
            safe_tpr = [
                np.asarray(x, dtype=float) if x is not None else np.array([])
                for x in tpr_ovr
            ]
            safe_auc = np.asarray(
                [float(a) if a is not None else np.nan for a in (auc_ovr or [])],
                dtype=float,
            )
            plotting._save_classification_plot_arrays(
                folder, 'roc_curve_ovr', clf_key, subset,
                fpr_ovr=np.array(safe_fpr, dtype=object),
                tpr_ovr=np.array(safe_tpr, dtype=object),
                auc_ovr=safe_auc,
                macro_auc=np.array([
                    float(macro_auc) if macro_auc is not None else np.nan
                ]),
                class_names=np.array(list(plot_data.get('class_names') or []), dtype=object),
            )

        def _save_pr_ovr(pr_ovr_tuple, macro_ap, subset, folder):
            if not pr_ovr_tuple or not pr_ovr_tuple[0]:
                return
            precision_ovr, recall_ovr, ap_ovr = pr_ovr_tuple
            safe_p = [
                np.asarray(x, dtype=float) if x is not None else np.array([])
                for x in precision_ovr
            ]
            safe_r = [
                np.asarray(x, dtype=float) if x is not None else np.array([])
                for x in recall_ovr
            ]
            safe_ap = np.asarray(
                [float(a) if a is not None else np.nan for a in (ap_ovr or [])],
                dtype=float,
            )
            plotting._save_classification_plot_arrays(
                folder, 'precision_recall_ovr', clf_key, subset,
                precision_ovr=np.array(safe_p, dtype=object),
                recall_ovr=np.array(safe_r, dtype=object),
                ap_ovr=safe_ap,
                macro_ap=np.array([
                    float(macro_ap) if macro_ap is not None else np.nan
                ]),
                class_names=np.array(list(plot_data.get('class_names') or []), dtype=object),
            )

        def _save_separation_ovr(pair, subset, folder):
            """Raw (y_true, per-class probability matrix) for the multiclass
            Class Probability Distribution plot. The user picks one class in
            the GUI, and it's binarized (that class vs the rest) at redraw
            time using the same renderer the binary separation plot uses."""
            if not pair or pair[0] is None or pair[1] is None:
                return
            y_true, y_proba_full = pair
            plotting._save_classification_plot_arrays(
                folder, 'separation_plot_ovr', clf_key, subset,
                y_true=np.asarray(y_true, dtype=float).flatten(),
                y_proba_ovr=np.asarray(y_proba_full, dtype=float),
                class_names=np.array(list(plot_data.get('class_names') or []), dtype=object),
            )

        def _save_calibration(calibration_payload, subset, folder):
            if not calibration_payload:
                return
            mean_pred = calibration_payload.get('mean_pred')
            frac_true = calibration_payload.get('frac_true')
            if not mean_pred or not frac_true:
                return
            arrays = {
                'mean_pred': np.asarray(mean_pred, dtype=float).flatten(),
                'frac_true': np.asarray(frac_true, dtype=float).flatten(),
            }
            ci_lower = calibration_payload.get('ci_lower')
            ci_upper = calibration_payload.get('ci_upper')
            if ci_lower and ci_upper:
                arrays['ci_lower'] = np.asarray(ci_lower, dtype=float).flatten()
                arrays['ci_upper'] = np.asarray(ci_upper, dtype=float).flatten()
            lowess_x = calibration_payload.get('lowess_x')
            lowess_y = calibration_payload.get('lowess_y')
            if lowess_x and lowess_y:
                arrays['lowess_x'] = np.asarray(lowess_x, dtype=float).flatten()
                arrays['lowess_y'] = np.asarray(lowess_y, dtype=float).flatten()
            conf = calibration_payload.get('conf')
            obs = calibration_payload.get('obs')
            if conf and obs:
                # Raw per-sample pairs; lets the GUI bootstrap a CI band
                # around the LOWESS curve later without refitting the model.
                arrays['conf'] = np.asarray(conf, dtype=float).flatten()
                arrays['obs'] = np.asarray(obs, dtype=float).flatten()
            plotting._save_classification_plot_arrays(
                folder, 'calibration_curve', clf_key, subset, **arrays,
            )

        def _save_decision_curve(payload, subset, folder):
            if not payload or not isinstance(payload, dict):
                return
            threshold = payload.get('threshold') or []
            nb_model = payload.get('nb_model') or []
            nb_all = payload.get('nb_all') or []
            nb_none = payload.get('nb_none') or []
            if not threshold or len(threshold) != len(nb_model):
                return
            nia = payload.get('nb_intervention_avoided') or []
            if len(nia) != len(threshold):
                nia = [0.0] * len(threshold)
            plotting._save_classification_plot_arrays(
                folder, 'decision_curve', clf_key, subset,
                threshold=np.asarray(threshold, dtype=float).flatten(),
                nb_model=np.asarray(nb_model, dtype=float).flatten(),
                nb_all=np.asarray(nb_all, dtype=float).flatten(),
                nb_none=np.asarray(nb_none, dtype=float).flatten(),
                nb_intervention_avoided=np.asarray(nia, dtype=float).flatten(),
                prevalence=np.array([
                    float(payload.get('prevalence') if payload.get('prevalence') is not None else np.nan)
                ]),
            )

        def _save_class_distribution(payload, subset, folder):
            if not payload:
                return
            labels = payload.get('labels') or []
            counts = payload.get('counts') or []
            proportions = payload.get('proportions') or []
            if not labels or not counts or len(labels) != len(counts):
                return
            plotting._save_classification_plot_arrays(
                folder, 'class_distribution', clf_key, subset,
                labels=np.asarray(labels, dtype=object),
                counts=np.asarray(counts, dtype=float).flatten(),
                proportions=np.asarray(proportions, dtype=float).flatten(),
                n_samples=np.array([
                    float(payload.get('n_samples') or sum(counts)),
                ]),
            )

        # Train / test
        _save_cm(plot_data.get('cm_train'), 'train', output_folder)
        _save_cm(plot_data.get('cm_test'), 'test', output_folder)
        if problem_type == 'multiclass':
            roc_train = plot_data.get('roc_train_data') or (None, None, None)
            roc_test = plot_data.get('roc_test_data') or (None, None, None)
            _save_ovr(plot_data.get('roc_train_ovr'), roc_train[2] if roc_train else None, 'train', output_folder)
            _save_ovr(plot_data.get('roc_test_ovr'), roc_test[2] if roc_test else None, 'test', output_folder)
            train_res_ap = None
            test_res_ap = None
            pr_tr = plot_data.get('pr_train_ovr')
            pr_te = plot_data.get('pr_test_ovr')
            if pr_tr and pr_tr[2]:
                ap_vals = [a for a in pr_tr[2] if a is not None and np.isfinite(a)]
                train_res_ap = float(np.mean(ap_vals)) if ap_vals else None
            if pr_te and pr_te[2]:
                ap_vals = [a for a in pr_te[2] if a is not None and np.isfinite(a)]
                test_res_ap = float(np.mean(ap_vals)) if ap_vals else None
            _save_pr_ovr(pr_tr, train_res_ap, 'train', output_folder)
            _save_pr_ovr(pr_te, test_res_ap, 'test', output_folder)
            _save_separation_ovr(plot_data.get('separation_ovr_train'), 'train', output_folder)
            _save_separation_ovr(plot_data.get('separation_ovr_test'), 'test', output_folder)
        else:
            _save_binary_roc(plot_data.get('roc_train_data'), 'train', output_folder)
            _save_binary_roc(plot_data.get('roc_test_data'), 'test', output_folder)
            _save_pr(plot_data.get('pr_train_data'), 'train', output_folder)
            _save_pr(plot_data.get('pr_test_data'), 'test', output_folder)
        _save_calibration(plot_data.get('calibration_train_data'), 'train', output_folder)
        _save_calibration(plot_data.get('calibration_test_data'), 'test', output_folder)
        _save_decision_curve(plot_data.get('decision_curve_train_data'), 'train', output_folder)
        _save_decision_curve(plot_data.get('decision_curve_test_data'), 'test', output_folder)
        _save_class_distribution(plot_data.get('class_distribution_train'), 'train', output_folder)
        _save_class_distribution(plot_data.get('class_distribution_test'), 'test', output_folder)

        # External (optional)
        if plot_data.get('cm_external') is not None or plot_data.get('roc_external_data') is not None:
            external_folder = os.path.join(self.external_folder, plot_data['clf_name'])
            os.makedirs(external_folder, exist_ok=True)
            _save_cm(plot_data.get('cm_external'), 'external', external_folder)
            if problem_type == 'multiclass':
                roc_ext = plot_data.get('roc_external_data') or (None, None, None)
                _save_ovr(
                    plot_data.get('roc_external_ovr'),
                    roc_ext[2] if roc_ext else None,
                    'external',
                    external_folder,
                )
                pr_ext = plot_data.get('pr_external_ovr')
                ext_ap = None
                if pr_ext and pr_ext[2]:
                    ap_vals = [a for a in pr_ext[2] if a is not None and np.isfinite(a)]
                    ext_ap = float(np.mean(ap_vals)) if ap_vals else None
                _save_pr_ovr(pr_ext, ext_ap, 'external', external_folder)
                _save_separation_ovr(plot_data.get('separation_ovr_external'), 'external', external_folder)
            else:
                _save_binary_roc(plot_data.get('roc_external_data'), 'external', external_folder)
                _save_pr(plot_data.get('pr_external_data'), 'external', external_folder)
            _save_calibration(
                plot_data.get('calibration_external_data'),
                'external',
                external_folder,
            )
            _save_decision_curve(
                plot_data.get('decision_curve_external_data'),
                'external',
                external_folder,
            )
            _save_class_distribution(
                plot_data.get('class_distribution_external'),
                'external',
                external_folder,
            )

    def _generate_combination_plots_body(self, plot_data, plotting):
        """
        Generate per-combination plots from an evaluated ``plot_data`` dict.

        Writes PNGs only where ``should_generate_plot`` allows, but always buffers
        curve/matrix arrays into the plot-cache NPZ for Visualization. Covers
        binary and multiclass (OvR) ROC/PR and optional external-split plots.
        """
        clf_key = plot_data['clf_key']
        clf_name = plot_data['clf_name']
        output_folder = plot_data['output_folder']

        train_cm_path = None
        train_roc_path = None
        train_pr_path = None
        test_cm_path = None
        test_roc_path = None
        test_pr_path = None

        if self.should_generate_plot('Confusion Matrices'):
            cm_class_names = list(self.class_display_names)
            train_cm_path = plotting.plot_confusion_matrix(
                plot_data['cm_train'], clf_key, output_folder,
                subset='train', class_names=cm_class_names,
            )
            test_cm_path = plotting.plot_confusion_matrix(
                plot_data['cm_test'], clf_key, output_folder,
                subset='test', class_names=cm_class_names,
            )

        if self.should_generate_plot('ROC Curves'):
            if plot_data.get('problem_type') == 'multiclass':
                train_ovr = plot_data.get('roc_train_ovr')
                if train_ovr and train_ovr[0]:
                    train_roc_path = plotting.plot_multiclass_roc_ovr(
                        train_ovr[0], train_ovr[1], train_ovr[2],
                        plot_data['roc_train_data'][2], plot_data.get('class_names', []),
                        clf_key, output_folder, subset='train',
                    )
                test_ovr = plot_data.get('roc_test_ovr')
                if test_ovr and test_ovr[0]:
                    test_roc_path = plotting.plot_multiclass_roc_ovr(
                        test_ovr[0], test_ovr[1], test_ovr[2],
                        plot_data['roc_test_data'][2], plot_data.get('class_names', []),
                        clf_key, output_folder, subset='test',
                    )
            else:
                train_roc_path = plotting.plot_roc_curve(
                    plot_data['roc_train_data'][0], plot_data['roc_train_data'][1],
                    clf_key, output_folder, plot_data['optimal_thresh_index_train'], subset='train',
                    threshold_marker_label=plot_data.get('roc_marker_label_train'),
                )
                test_roc_path = plotting.plot_roc_curve(
                    plot_data['roc_test_data'][0], plot_data['roc_test_data'][1],
                    clf_key, output_folder, plot_data['optimal_thresh_index_test'], subset='test',
                )

        if self.should_generate_plot('Precision-Recall Curves'):
            if plot_data.get('problem_type') == 'multiclass':
                train_pr_ovr = plot_data.get('pr_train_ovr')
                if train_pr_ovr and train_pr_ovr[0]:
                    ap_vals = [a for a in (train_pr_ovr[2] or []) if a is not None and np.isfinite(a)]
                    macro_ap = float(np.mean(ap_vals)) if ap_vals else None
                    train_pr_path = plotting.plot_multiclass_pr_ovr(
                        train_pr_ovr[0], train_pr_ovr[1], train_pr_ovr[2],
                        macro_ap, plot_data.get('class_names', []),
                        clf_key, output_folder, subset='train',
                    )
                test_pr_ovr = plot_data.get('pr_test_ovr')
                if test_pr_ovr and test_pr_ovr[0]:
                    ap_vals = [a for a in (test_pr_ovr[2] or []) if a is not None and np.isfinite(a)]
                    macro_ap = float(np.mean(ap_vals)) if ap_vals else None
                    test_pr_path = plotting.plot_multiclass_pr_ovr(
                        test_pr_ovr[0], test_pr_ovr[1], test_pr_ovr[2],
                        macro_ap, plot_data.get('class_names', []),
                        clf_key, output_folder, subset='test',
                    )
            else:
                train_pr_path = plotting.plot_precision_recall(
                    plot_data['pr_train_data'][0], plot_data['pr_train_data'][1],
                    clf_key, output_folder, subset='train',
                )
                test_pr_path = plotting.plot_precision_recall(
                    plot_data['pr_test_data'][0], plot_data['pr_test_data'][1],
                    clf_key, output_folder, subset='test',
                )

        if self.should_generate_plot('Cumulative Gains & Lift Charts'):
            gains_train = plot_data.get('gains_train_data')
            gains_test = plot_data.get('gains_test_data')
            if gains_train is not None:
                plotting.plot_cumulative_gains_lift(
                    gains_train[0], gains_train[1], clf_key, output_folder, subset='train',
                )
            if gains_test is not None:
                plotting.plot_cumulative_gains_lift(
                    gains_test[0], gains_test[1], clf_key, output_folder, subset='test',
                )

        if self.should_generate_plot('Class Probability Distributions (Separation Plot)'):
            sep_train = plot_data.get('gains_train_data')
            sep_test = plot_data.get('gains_test_data')
            if sep_train is not None:
                plotting.plot_separation_distribution(
                    sep_train[0], sep_train[1], clf_key, output_folder, subset='train',
                )
            if sep_test is not None:
                plotting.plot_separation_distribution(
                    sep_test[0], sep_test[1], clf_key, output_folder, subset='test',
                )

        if train_cm_path:
            print(f"Train confusion matrix saved: {train_cm_path}")
        if train_roc_path:
            print(f"Train ROC curve saved: {train_roc_path}")
        if train_pr_path:
            print(f"Train PR curve saved: {train_pr_path}")
        if test_cm_path:
            print(f"Test confusion matrix saved: {test_cm_path}")
        if test_roc_path:
            print(f"Test ROC curve saved: {test_roc_path}")
        if test_pr_path:
            print(f"Test PR curve saved: {test_pr_path}")

        external_cm_path = None
        external_roc_path = None
        external_pr_path = None

        if plot_data['cm_external'] is not None and self.should_generate_plot('Confusion Matrices'):
            external_output_folder = os.path.join(self.external_folder, clf_name)
            external_cm_path = plotting.plot_confusion_matrix(
                plot_data['cm_external'], clf_key, external_output_folder,
                subset='external',
                class_names=list(self.class_display_names),
            )

        if plot_data['roc_external_data'] is not None and self.should_generate_plot('ROC Curves'):
            external_output_folder = os.path.join(self.external_folder, clf_name)
            if plot_data.get('problem_type') == 'multiclass':
                ext_ovr = plot_data.get('roc_external_ovr')
                if ext_ovr and ext_ovr[0]:
                    external_roc_path = plotting.plot_multiclass_roc_ovr(
                        ext_ovr[0], ext_ovr[1], ext_ovr[2],
                        plot_data['roc_external_data'][2], plot_data.get('class_names', []),
                        clf_key, external_output_folder, subset='external',
                    )
            else:
                external_roc_path = plotting.plot_roc_curve(
                    plot_data['roc_external_data'][0], plot_data['roc_external_data'][1],
                    clf_key, external_output_folder, plot_data['optimal_thresh_index_external'],
                    subset='external',
                )

        if self.should_generate_plot('Precision-Recall Curves'):
            external_output_folder = os.path.join(self.external_folder, clf_name)
            if plot_data.get('problem_type') == 'multiclass':
                ext_pr_ovr = plot_data.get('pr_external_ovr')
                if ext_pr_ovr and ext_pr_ovr[0]:
                    ap_vals = [a for a in (ext_pr_ovr[2] or []) if a is not None and np.isfinite(a)]
                    macro_ap = float(np.mean(ap_vals)) if ap_vals else None
                    external_pr_path = plotting.plot_multiclass_pr_ovr(
                        ext_pr_ovr[0], ext_pr_ovr[1], ext_pr_ovr[2],
                        macro_ap, plot_data.get('class_names', []),
                        clf_key, external_output_folder, subset='external',
                    )
            elif plot_data['pr_external_data'] is not None:
                external_pr_path = plotting.plot_precision_recall(
                    plot_data['pr_external_data'][0], plot_data['pr_external_data'][1],
                    clf_key, external_output_folder, subset='external',
                )

        if plot_data['gains_external_data'] is not None and self.should_generate_plot('Cumulative Gains & Lift Charts'):
            external_output_folder = os.path.join(self.external_folder, clf_name)
            plotting.plot_cumulative_gains_lift(
                plot_data['gains_external_data'][0],
                plot_data['gains_external_data'][1],
                clf_key,
                external_output_folder,
                subset='external',
            )

        if plot_data['gains_external_data'] is not None and self.should_generate_plot('Class Probability Distributions (Separation Plot)'):
            external_output_folder = os.path.join(self.external_folder, clf_name)
            plotting.plot_separation_distribution(
                plot_data['gains_external_data'][0],
                plot_data['gains_external_data'][1],
                clf_key,
                external_output_folder,
                subset='external',
            )

        if external_cm_path:
            print(f"External confusion matrix saved: {external_cm_path}")
        if external_roc_path:
            print(f"External ROC curve saved: {external_roc_path}")
        if external_pr_path:
            print(f"External PR curve saved: {external_pr_path}")
    
    def get_cv_object(self):
        """Get the appropriate cross-validation object based on the selected method"""
        if self.cv_method == CV_METHOD_SHUFFLE_SPLIT:
            return ShuffleSplit(n_splits=self.cv_splits, test_size=SHUFFLE_SPLIT_TEST_SIZE, random_state=SEED)
        elif self.cv_method == CV_METHOD_K_FOLD:
            return KFold(n_splits=self.cv_splits, shuffle=True, random_state=SEED)
        elif self.cv_method == CV_METHOD_STRATIFIED_K_FOLD:
            return StratifiedKFold(n_splits=self.cv_splits, shuffle=True, random_state=SEED)
        elif self.cv_method == CV_METHOD_STRATIFIED_SHUFFLE_SPLIT:
            return StratifiedShuffleSplit(
                n_splits=self.cv_splits,
                test_size=getattr(self, 'cv_test_size', None) or SHUFFLE_SPLIT_TEST_SIZE,
                random_state=SEED,
            )
        elif self.cv_method == CV_METHOD_LEAVE_ONE_OUT:
            print(f"[INFO] Using Leave One Out CV (ignoring n_splits={self.cv_splits})")
            return LeaveOneOut()
        else:
            print(f"[WARNING] Unknown CV method '{self.cv_method}', using Shuffle Split")
            return ShuffleSplit(n_splits=self.cv_splits, test_size=SHUFFLE_SPLIT_TEST_SIZE, random_state=SEED)


    """Splits data to train and test sets"""
    def split_data(self):
        from shared.data.missing_values import split_features_and_target

        task_type = 'classification'
        if getattr(self, 'problem_type', None) == 'regression':
            task_type = 'regression'

        X, y, report = split_features_and_target(
            self.prepared_data,
            self.target_column,
            task_type=task_type,
        )
        if report.get('rows_dropped_invalid_target'):
            print(
                f"[SPLIT] Dropped {report['rows_dropped_invalid_target']} row(s) with invalid "
                f"target '{self.target_column}'."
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
            stratify = y if task_type == 'classification' and y.nunique() > 1 else None
            if stratify is not None:
                problem = stratified_split_problem(y, self.test_pct)
                if problem:
                    raise ValueError(f'Data splitting: {problem}')
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_frac, random_state=SEED, stratify=stratify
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

    def _class_distribution_for_split(self, y):
        """
        Build a plot-ready class-count payload for one data split.

        Uses this run's ``class_names`` and ``class_display_names`` so all splits
        share class order and labels (missing classes get zero). Stored under
        ``class_distribution_splits`` for the imbalance report and plot cache.
        """
        return class_distribution_payload(
            y,
            class_codes=list(self.class_names or []),
            display_labels=list(getattr(self, 'class_display_names', None) or self.class_names or []),
        )

    def _setup_stratified_cv(self):
        """Stratified folds (ROC-AUC needs every class in each validation fold),
        capped by the smallest training class; stops if a class has < 2 samples."""
        # Legacy configs (K-Fold, Shuffle Split, Leave One Out) map to stratified methods.
        self.cv_method = resolve_effective_cv_method(self.user_cv_method)
        settings = stratified_cv_settings(self.y_train, self.cv_splits, self.cv_method)
        self.cv_settings = settings
        self.cv_test_size = settings['test_size']
        if settings['n_splits'] != self.cv_splits:
            print(
                f"[WARNING] CV folds reduced from {self.cv_splits} to {settings['n_splits']}: "
                f"the smallest class has only {settings['min_class_count']} training samples."
            )
            self.cv_splits = settings['n_splits']
        if self.cv_test_size and self.cv_test_size > SHUFFLE_SPLIT_TEST_SIZE:
            print(
                f"[WARNING] Shuffle Split validation fraction raised to {self.cv_test_size:.2f} "
                f"so the smallest class ({settings['min_class_count']} training samples) "
                "appears in every validation split."
            )

    def _setup_imbalance_handling(self):
        """Configure CV, scoring, and param-grid extensions for imbalanced targets."""
        self.class_balance_report = analyze_class_balance(self.y_train)
        self.class_distribution_splits = {
            'train': self._class_distribution_for_split(self.y_train),
        }
        if self.has_internal_test_split and self.y_test is not None:
            self.class_distribution_splits['test'] = self._class_distribution_for_split(
                self.y_test,
            )
        if self.y_external is not None:
            self.class_distribution_splits['external'] = self._class_distribution_for_split(
                self.y_external,
            )
        self.imbalance_handling_active = should_apply_imbalance_handling(
            self.imbalance_mode,
            self.class_balance_report,
        )

        # ROC-AUC is threshold-independent; used for CV candidate selection
        # regardless of imbalance handling (balanced and imbalanced alike).
        self.search_scoring = get_search_scoring(self.problem_type)

        self._setup_stratified_cv()
        if self.imbalance_handling_active:
            print(f"[IMBALANCE] Handling active (mode={self.imbalance_mode})")
        else:
            print(
                f"[IMBALANCE] Handling inactive (mode={self.imbalance_mode}, "
                f"is_imbalanced={self.class_balance_report.get('is_imbalanced')})"
            )
        print(f"[IMBALANCE] Search scoring: {self.search_scoring}")

        config_path = write_imbalance_run_config(
            self.output_folder,
            {
                'target_column': self.target_column,
                'problem_type': self.problem_type,
                'imbalance_mode': self.imbalance_mode,
                'imbalance_handling_active': self.imbalance_handling_active,
                'user_cv_method': self.user_cv_method,
                'effective_cv_method': self.cv_method,
                'cv_settings': getattr(self, 'cv_settings', None),
                'search_scoring': self.search_scoring,
                'balance_strategy': self.balance_strategy,
                'class_balance': self.class_balance_report,
                'class_distribution_splits': self.class_distribution_splits,
            },
        )
        if config_path:
            print(f"[IMBALANCE] Saved class balance report: {config_path}")

    def run_outlier_cleaning(self):
        """Prepare outlier cleaning for supervised search (Option A / B-L1).

        Train cleaning is fitted inside each CV fold (see ``get_pipeline``), so
        this must **not** mutate ``X_train``. It only applies the fixed
        Missing/Outlier Threshold **row** drop to test/external, and fits the
        cleaning estimators on ``X_train`` to write ``cleaning_report.json``
        (a record of what the in-fold / refit cleaning will do) without
        applying them back to train.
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
                self.X_train, feat, samp, groups=self.y_train, group_label='class',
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
        return {
            'method': self.correlation_method,
            'threshold': self.correlation_threshold,
            'categorical_outcome': True,
        }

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

    """Runs on each combination of classifiers, feature selection, scaling method and imputation method"""
    def run_single_combination(self, impute_strategy, impute_method, scaling_method, feature_selection, dimensionality_reduction, clf_name, clf):
        from shared.results.results_format import (
            RUN_TIME_COLUMN,
            combination_run_seconds,
            combination_timer_start,
        )
        total_start = combination_timer_start()
        self._combo_decision_threshold = None
        self._combo_decision_threshold_rule = None
        self._combo_decision_threshold_source = None

        # Find the params for each step from the user-provided configs
        impute_params = next((p for s, m, p in self.imputation_methods if s == impute_strategy and m == impute_method), {})
        scaling_params = next((p for m, p in self.scaling_methods if m == scaling_method), {})
        fs_algorithms, dr_algorithms = resolve_classification_fs_dr_algorithms(
            self.feature_selection_algorithms,
            getattr(self, 'dimensionality_reduction_algorithms', None),
        )
        fs_params = next((p for m, p in fs_algorithms if m == feature_selection), {})
        dr_params = next((p for m, p in dr_algorithms if m == dimensionality_reduction), {})
        clf_params = self.classifiers_to_use.get(clf_name, {})
        merged_fs = merge_feature_selection_params(feature_selection, fs_params)
        merged_dr = merge_feature_selection_params(dimensionality_reduction, dr_params)
        n_features = merged_fs.get('n_features', 1)
        dr_n_features = merged_dr.get('n_features', n_features)
        _fs_strip = {'n_features', *FEATURE_COUNT_PARAM_KEY.values(), *FEATURE_SELECTION_UI_STRIP_KEYS}
        fs_params = {k: v for k, v in merged_fs.items() if k not in _fs_strip}
        dr_params = {k: v for k, v in merged_dr.items() if k not in _fs_strip}
        # Strip 'classifier__' prefix for the base classifier
        bare_clf_params = {(k[len('classifier__'):] if k.startswith('classifier__') else k): v for k, v in clf_params.items()}
        self._combo_svc_variant = None
        if clf_name == SVC_MODEL_NAME:
            self._combo_svc_variant = svc_variant_for_training_size(len(self.y_train))
            print(f"[SVC] {self._combo_svc_variant} variant ({len(self.y_train)} training rows)")
            if self._combo_svc_variant == SVC_VARIANT_NYSTROEM:
                clf = NystroemSVC(random_state=SEED)
                accepted = clf.get_params()
                bare_clf_params = {k: v for k, v in bare_clf_params.items() if k in accepted}
        clf.set_params(**bare_clf_params)
        from shared.pipeline.pipeline_cache import (
            make_pipeline_memory,
            pipeline_cache_dir,
        )

        # One cache per run: each preprocessing step is fitted once per CV fold and
        # upstream configuration and shared by all combinations (cleared at search end).
        pipeline_memory = make_pipeline_memory(pipeline_cache_dir(self.output_folder))
        if pipeline_memory is not None:
            print(
                '[CLASSIFICATION] Pipeline step cache enabled '
                '(impute/scale/FS fitted once per CV fold, shared by all combinations)'
            )

        if xgboost_uses_balanced_weights(
            clf_name,
            problem_type=self.problem_type,
            imbalance_handling_active=self.imbalance_handling_active,
            balance_strategy=self.balance_strategy,
        ):
            clf = balanced_xgboost_classifier(clf)
            print('[IMBALANCE] XGBoost multiclass fit uses balanced sample weights (computed per fit).')

        pipeline = MainPipeline.get_pipeline(
            impute_strategy,
            impute_method,
            impute_params,
            scaling_method,
            scaling_params,
            feature_selection,
            fs_params,
            clf,
            n_features,
            balance_strategy=self.balance_strategy,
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

        combined_param_grid = self._model_search_space(clf_name)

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

        search_kwargs = {'cv': cv}
        if self.search_scoring:
            search_kwargs['scoring'] = self.search_scoring

        svc_no_proba = (
            svc_search_without_probability(
                clf_name, self.problem_type, len(self.y_train), self.search_scoring,
            )
            and 'classifier__probability' in pipeline.get_params()
        )
        if svc_no_proba:
            pipeline.set_params(classifier__probability=False)
            if self.search_scoring == 'roc_auc_ovr':
                search_kwargs['scoring'] = ovr_macro_auc_decision_scorer
            print(f"[SEARCH] {clf_name}: searching without Platt probabilities; best model refit with them")

        with sklearn_search_backend(self.n_jobs_inner) as n_jobs:
            search_kwargs['n_jobs'] = n_jobs
            if self.method == SEARCH_METHOD_GRID:
                search_algorithm = GridSearchCV(pipeline, param_grid=combined_param_grid, **search_kwargs)
            elif self.method == SEARCH_METHOD_RANDOM:
                # Distributional spaces are unbounded; do not Cartesian-cap n_iter.
                if is_distributional_search_space(combined_param_grid):
                    n_iter = coerce_random_search_n_iter(
                        self.random_search_n_iter,
                        default=DEFAULT_RANDOM_SEARCH_N_ITER,
                    )
                    print(
                        f"[SEARCH] {clf_name} RandomizedSearchCV distributional "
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
                    random_state=SEED,
                    **search_kwargs,
                )
            else:
                raise ValueError("Unknown search algorithm")

            fit_params = {}
            try:
                search_algorithm.fit(self.X_train, self.y_train, **fit_params)
            except ValueError as exc:
                reraise_boruta_failure(exc)
                raise
            raise_if_boruta_failed_in_cv(getattr(search_algorithm, 'best_score_', None), feature_selection)
            check_cv_scores_finite(search_algorithm, self.search_scoring)
            if svc_no_proba:
                search_algorithm.best_estimator_.set_params(classifier__probability=True)
                search_algorithm.best_estimator_.fit(self.X_train, self.y_train, **fit_params)
            self._resolve_oof_decision_threshold(search_algorithm, cv, n_jobs, fit_params)

        output_folder = os.path.join(self.output_folder, str(clf_name))
        os.makedirs(output_folder, exist_ok=True)

        combo_impute = combine_imputation_method_strategy(impute_method, impute_strategy)
        pipeline_row = pipeline_row_from_search_combo(
            'classification',
            clf_name,
            feature_selection,
            scaling_method,
            impute_method,
            impute_strategy,
            cleaning_method=self.cleaning_method,
            dimensionality_reduction=dimensionality_reduction,
        )
        export_stem = safe_pipeline_filename_stem(pipeline_row, 'classification')
        train_csv_res, train_res, roc_train_data, pr_train_data, cm_train, _selected_features_train, gains_train_data, optimal_thresh_index_train, proba_full_train, calibration_extra_train = self.evaluate_on_train(search_algorithm, feature_selection, output_folder, clf_name, scaling_method, combo_impute, export_stem, dimensionality_reduction=dimensionality_reduction)

        test_csv_res = None
        test_res = None
        roc_test_data = None
        pr_test_data = None
        cm_test = None
        gains_test_data = None
        optimal_thresh_index_test = None
        proba_full_test = None
        calibration_extra_test = None
        if self.has_internal_test_split:
            test_csv_res, test_res, roc_test_data, pr_test_data, cm_test, _selected_features_test, gains_test_data, optimal_thresh_index_test, proba_full_test, calibration_extra_test = self.evaluate_on_test(search_algorithm, feature_selection, output_folder, clf_name, scaling_method, combo_impute, export_stem, dimensionality_reduction=dimensionality_reduction)

        # Optional external evaluation and selected features
        external_csv_res = None
        external_res = None
        roc_external_data = None
        pr_external_data = None
        cm_external = None
        gains_external_data = None
        optimal_thresh_index_external = None
        proba_full_external = None
        calibration_extra_external = None

        if self.X_external is not None:
            try:
                # Create external folder structure similar to train/test
                external_output_folder = os.path.join(self.external_folder, str(clf_name))
                os.makedirs(external_output_folder, exist_ok=True)

                external_csv_res, external_res, roc_external_data, pr_external_data, cm_external, _selected_features_external, gains_external_data, optimal_thresh_index_external, proba_full_external, calibration_extra_external = self.evaluate_on_external(search_algorithm, feature_selection, external_output_folder, clf_name, scaling_method, combo_impute, export_stem, dimensionality_reduction=dimensionality_reduction)
            except Exception as e:
                self._reraise_external_evaluation_failure(e)

        self.save_result_to_json(clf_name, output_folder, feature_selection, scaling_method, impute_method, impute_strategy, train_res, test_res, external_res, dimensionality_reduction=dimensionality_reduction)
        # External metrics are stored once under external_results in *_results.json.

        pkl_path = os.path.join(self.output_folder, 'pkl_files')
        os.makedirs(pkl_path, exist_ok=True)
        self.best_estimator = search_algorithm.best_estimator_
        pkl_file_path = pipeline_pkl_save_path(pkl_path, pipeline_row, 'classification')
        from shared.pipeline.pipeline_serialization import save_pipeline_joblib
        save_pipeline_joblib(pkl_file_path, self.best_estimator)
        print(f"[PKL] Saved model to: {pkl_file_path}")

        # Persist metrics as soon as train/test/(external) evaluation finishes,
        # before plot-cache / PNG work, so a crash during plotting still keeps the row.
        total_seconds = combination_run_seconds(total_start)
        train_csv_res[RUN_TIME_COLUMN] = total_seconds
        print(
            f"[Timing] {clf_name}, {feature_selection}, {dimensionality_reduction}, {scaling_method}, "
            f"{impute_method}_{impute_strategy}: {RUN_TIME_COLUMN}={total_seconds}"
        )
        try:
            from shared.search.combo_results_store import (
                merge_combo_metric_dicts,
                write_combo_result,
            )
            _clf_common_keys = [
                'Classifier', 'Cleaning Method', 'Feature Selection',
                'Dimensionality Reduction', 'Feature Pipeline',
                'Imputation Algorithm', 'Scaling Method',
            ]
            combo_row = merge_combo_metric_dicts(
                train_csv_res,
                test_csv_res,
                external_csv_res,
                common_keys=_clf_common_keys,
                shared_keep_from_first=(
                    'Problem Type', 'Class Names', 'Class Labels',
                    'Decision Threshold', 'Decision Threshold Rule',
                    'Decision Threshold Source',
                ),
            )
            write_combo_result(
                self.output_folder,
                export_stem,
                combo_row,
                mode='classification',
            )
        except Exception as exc:
            print(f"[COMBO RESULTS] Failed to persist combo metrics for {export_stem}: {exc}")

        clf_key = export_stem

        # Always persist curve/CM/OvR arrays to plot-cache NPZ. Visualization
        # rebuilds ROC/PR/CM from that NPZ; Final_Results.csv does not store them.
        # PNG writing remains gated by selected_plots / binary defaults.
        plots_written = False
        plot_data = {
            'clf_key': clf_key,
            'clf_name': clf_name,
            'output_folder': output_folder,
            'problem_type': self.problem_type,
            'class_names': list(self.class_display_names),
            'roc_train_data': roc_train_data,
            'pr_train_data': pr_train_data,
            'calibration_train_data': {
                'mean_pred': train_res.get('Calibration Prob Mean Train'),
                'frac_true': train_res.get('Calibration Prob True Train'),
                **(calibration_extra_train or {}),
            },
            'decision_curve_train_data': train_res.get('Decision Curve Train'),
            'class_distribution_train': (
                (getattr(self, 'class_distribution_splits', {}) or {}).get('train')
                or self._class_distribution_for_split(self.y_train)
            ),
            'cm_train': cm_train,
            'gains_train_data': gains_train_data,
            'roc_test_data': roc_test_data,
            'pr_test_data': pr_test_data,
            'calibration_test_data': {
                'mean_pred': test_res.get('Calibration Prob Mean Test'),
                'frac_true': test_res.get('Calibration Prob True Test'),
                **(calibration_extra_test or {}),
            } if test_res else None,
            'decision_curve_test_data': (
                test_res.get('Decision Curve Test') if test_res else None
            ),
            'class_distribution_test': (
                (getattr(self, 'class_distribution_splits', {}) or {}).get('test')
                or (
                    self._class_distribution_for_split(self.y_test)
                    if self.has_internal_test_split and self.y_test is not None
                    else None
                )
            ),
            'cm_test': cm_test,
            'gains_test_data': gains_test_data,
            'optimal_thresh_index_train': optimal_thresh_index_train,
            'optimal_thresh_index_test': optimal_thresh_index_test,
            'roc_marker_label_train': self._roc_train_marker_label(),
            'roc_train_ovr': (
                train_res.get('FPR OVR Train'),
                train_res.get('TPR OVR Train'),
                train_res.get('AUC OVR Train'),
            ) if self.problem_type == 'multiclass' else None,
            'roc_test_ovr': (
                test_res.get('FPR OVR Test'),
                test_res.get('TPR OVR Test'),
                test_res.get('AUC OVR Test'),
            ) if self.problem_type == 'multiclass' and test_res else None,
            'pr_train_ovr': (
                train_res.get('Precision OVR Train'),
                train_res.get('Recall OVR Train'),
                train_res.get('AP OVR Train'),
            ) if self.problem_type == 'multiclass' else None,
            'pr_test_ovr': (
                test_res.get('Precision OVR Test'),
                test_res.get('Recall OVR Test'),
                test_res.get('AP OVR Test'),
            ) if self.problem_type == 'multiclass' and test_res else None,
            'separation_ovr_train': (
                self.y_train, proba_full_train,
            ) if self.problem_type == 'multiclass' and proba_full_train is not None else None,
            'separation_ovr_test': (
                self.y_test, proba_full_test,
            ) if self.problem_type == 'multiclass' and test_res and proba_full_test is not None else None,
            'external_csv_res': external_csv_res,
            'external_res': external_res,
            'roc_external_data': roc_external_data,
            'pr_external_data': pr_external_data,
            'calibration_external_data': {
                'mean_pred': external_res.get('Calibration Prob Mean External'),
                'frac_true': external_res.get('Calibration Prob True External'),
                **(calibration_extra_external or {}),
            } if external_res else None,
            'decision_curve_external_data': (
                external_res.get('Decision Curve External') if external_res else None
            ),
            'class_distribution_external': (
                (getattr(self, 'class_distribution_splits', {}) or {}).get('external')
                or (
                    self._class_distribution_for_split(self.y_external)
                    if self.y_external is not None else None
                )
            ),
            'cm_external': cm_external,
            'gains_external_data': gains_external_data,
            'optimal_thresh_index_external': optimal_thresh_index_external,
            'roc_external_ovr': (
                external_res.get('FPR OVR External'),
                external_res.get('TPR OVR External'),
                external_res.get('AUC OVR External'),
            ) if self.problem_type == 'multiclass' and external_res else None,
            'pr_external_ovr': (
                external_res.get('Precision OVR External'),
                external_res.get('Recall OVR External'),
                external_res.get('AP OVR External'),
            ) if self.problem_type == 'multiclass' and external_res else None,
            'separation_ovr_external': (
                self.y_external, proba_full_external,
            ) if self.problem_type == 'multiclass' and external_res and proba_full_external is not None else None,
        }
        try:
            plotting = Plotting()
            plotting.target_column = self.target_column
            self._generate_combination_plots(plot_data, plotting)
            plots_written = self._combination_plots_exist(plot_data)
        except Exception as exc:
            print(f"[PLOTS] Failed to save plot cache/plots for {clf_key}: {exc}")
            traceback.print_exc()

        # Slim IPC payload: curve/CM arrays stay in worker (JSON/PNG); do not pickle them back.
        plot_payload = build_slim_plot_ipc_payload(
            clf_key=clf_key,
            clf_name=clf_name,
            output_folder=output_folder,
            problem_type=self.problem_type,
            plots_written=plots_written,
            external_csv_res=external_csv_res,
            external_res=external_res,
        )

        return (
            train_csv_res,
            test_csv_res,
            slim_classification_result_for_ipc(train_res),
            slim_classification_result_for_ipc(test_res),
            plot_payload,
        )

    def _write_failed_combinations_report(self, failed_rows):
        """Persist failed combinations so users can identify exactly what failed."""
        if not failed_rows:
            return None
        report_path = os.path.join(self.output_folder, CLASSIFICATION_FAILED_COMBINATIONS_FILENAME)
        try:
            cols = [
                'Classifier',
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
                f"[CLASSIFICATION] WARNING: {len(df)} combination(s) failed. "
                f"Report saved: {report_path}"
            )
            return report_path
        except Exception as exc:
            print(f"[CLASSIFICATION] Failed writing {CLASSIFICATION_FAILED_COMBINATIONS_FILENAME}: {exc}")
            return None

    """ Main search function. this function consists of nested for loops to run on different combination of classfiers, feature selection, scaling method and imputation method"""
    @measure_runtime
    def search_algorithm(self):
        # Use user-provided configurations instead of hardcoded lists
        fs_algorithms, dr_algorithms = resolve_classification_fs_dr_algorithms(
            self.feature_selection_algorithms,
            getattr(self, 'dimensionality_reduction_algorithms', None),
        )
        scaling_methods = self.scaling_methods  # list of (method, params)
        imputation_methods = self.imputation_methods  # list of (strategy, method, params)
        classifiers_to_use = self.classifiers_to_use  # dict: {name: params}

        combinations = []
        for impute_strategy, impute_method, impute_params in imputation_methods:
            for scaling_method, scaling_params in scaling_methods:
                for feature_selection, fs_params in fs_algorithms:
                    for dimensionality_reduction, dr_params in dr_algorithms:
                        for clf_name, clf_params in classifiers_to_use.items():
                            clf = self.classifier_obj.classifiers[clf_name]
                            combinations.append((
                                impute_strategy,
                                impute_method,
                                scaling_method,
                                feature_selection,
                                dimensionality_reduction,
                                clf_name,
                                clf,
                            ))

        # One run-level config file; combo JSON keeps only specific_combination.
        run_cfg_path = write_classification_run_config(
            self.output_folder,
            build_classification_run_config(self),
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
            'classification',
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
        shutdown_parallel_workers()

        want_search_plots = self._any_search_saved_plots_requested()
        if want_search_plots:
            if self.selected_plots:
                enabled = sorted(set(self.selected_plots) & CLASSIFICATION_SEARCH_SAVED_PLOT_TYPES)
            else:
                enabled = sorted(CLASSIFICATION_REQUIRED_SEARCH_PLOT_TYPES)
            print(
                f"[PLOTS] Search-time per-pipeline PNGs enabled (written in workers): "
                f"{enabled}"
            )
        else:
            print(
                "[PLOTS] Skipping search-time plot PNGs "
                "(curve/CM/OvR arrays are still written to *_plot_cache.npz; "
                "Visualization rebuilds CM/ROC/PR from NPZ and heatmaps from Final_Results.csv)"
            )

        # Gather lightweight IPC results only; no second parent-side plot pass.
        failed_rows = []
        for combo, res in zip(combinations, results):
            impute_strategy, impute_method, scaling_method, feature_selection, dimensionality_reduction, clf_name, _clf = combo
            combo_impute = combine_imputation_method_strategy(impute_method, impute_strategy)
            if res is None or is_combo_failure_payload(res):
                fail_fields = failure_fields_from_result(
                    res,
                    imputation_algorithm=combo_impute,
                    feature_selection=feature_selection,
                    scaling_method=scaling_method,
                )
                failed_rows.append({
                    'Classifier': clf_name,
                    'Cleaning Method': self.cleaning_method,
                    'Feature Selection': feature_selection,
                    'Dimensionality Reduction': dimensionality_reduction,
                    'Imputation Algorithm': combo_impute,
                    'Scaling Method': scaling_method,
                    **fail_fields,
                })
                continue
            if not isinstance(res, tuple) or len(res) != 5:
                failed_rows.append({
                    'Classifier': clf_name,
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
            train_csv_res, test_csv_res, train_res, test_res, plot_data = res
            missing_test = test_csv_res is None and self.has_internal_test_split
            missing_external = (
                self.train_on_all_data
                and (plot_data or {}).get('external_csv_res') is None
            )
            if train_csv_res is None or missing_test or missing_external:
                failed_rows.append({
                    'Classifier': clf_name,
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
            self.results_train_list.append(train_res)
            if test_res is not None:
                self.results_test_list.append(test_res)

            if plot_data.get('external_csv_res') is not None:
                self.external_results_csv_list.append(plot_data['external_csv_res'])
            if plot_data.get('external_res') is not None:
                self.results_external_list.append(plot_data['external_res'])

            if want_search_plots and not plot_data.get('plots_written', False):
                print(
                    f"[PLOTS] Warning: worker did not confirm plot PNG files for "
                    f"{plot_data.get('clf_key')} (no parent re-plot; arrays not returned via IPC)"
                )
        failed_report = self._write_failed_combinations_report(failed_rows)
        if failed_rows:
            preview = '; '.join(
                f"{r.get('Classifier', '?')} / {r.get('Feature Selection', '?')} / "
                f"{r.get('Scaling Method', '?')} / {r.get('Imputation Algorithm', '?')}"
                for r in failed_rows[:5]
            )
            more = '' if len(failed_rows) <= 5 else f" (+{len(failed_rows) - 5} more)"
            print(f"[CLASSIFICATION] Failed combinations: {preview}{more}")
            if failed_report:
                print(f"[CLASSIFICATION] See failed combinations report: {failed_report}")
        total_combinations = len(combinations)
        failed_ratio = (len(failed_rows) / total_combinations) if total_combinations else 0.0
        if failed_ratio > CLASSIFICATION_FAILED_COMBINATIONS_ABORT_THRESHOLD:
            pct = round(failed_ratio * 100.0, 1)
            tail = f" See {failed_report} for failed combinations." if failed_report else ""
            raise RuntimeError(
                f"Aborting classification search: {len(failed_rows)}/{total_combinations} "
                f"combinations failed ({pct}%), exceeding the "
                f"{int(CLASSIFICATION_FAILED_COMBINATIONS_ABORT_THRESHOLD * 100)}% limit."
                + tail
            )

    # ==================== MULTI-CLASS HELPER METHODS ====================

    @staticmethod
    def _reraise_external_evaluation_failure(exc: BaseException) -> None:
        """Log and re-raise so the combo lands in Failed_Combinations."""
        print(f"[EXTERNAL] External evaluation failed: {exc}")
        raise RuntimeError(f"External evaluation failed: {exc}") from exc

    def _drop_external_unseen_labels(self, train_codes):
        """Drop (or disable) external rows whose label is not a training class.

        Unseen codes are never scored. If every labeled external row is unseen,
        ``y_external`` is cleared so metrics are skipped instead of crashing
        binary ``precision_score``; ``X_external`` is kept for prediction-only.
        """
        if self.y_external is None:
            return
        codes = pd.to_numeric(self.y_external, errors='coerce')
        train_set = set(train_codes)
        valid = codes.notna() & codes.isin(list(train_set))
        n_total = int(len(valid))
        n_drop = int((~valid).sum())
        if n_drop == 0:
            return
        print(
            f"[EXTERNAL] Dropped {n_drop}/{n_total} row(s) "
            f"with target labels not seen in training."
        )
        if not bool(valid.any()):
            # All labels unseen: do not empty X; disable metric scoring.
            print(
                "[EXTERNAL] No external rows remain with training labels; "
                "external metrics disabled (predictions still available)."
            )
            self.y_external = None
            return
        self.X_external = self.X_external.loc[valid]
        if getattr(self, 'sample_id_external', None) is not None:
            self.sample_id_external = self.sample_id_external.loc[valid]
        self.y_external = codes.loc[valid].astype(int)

    def _encode_target_to_contiguous_codes(self):
        """Map target labels to 0..k-1 (sorted order) when they aren't already.

        Some estimators (e.g. XGBoost) require contiguous 0-based labels. Returns
        ``{original_label: code}`` when a remap was applied, else ``None``.
        Always filters external labels to the training class set.
        """
        y = self.prepared_data[self.target_column]
        labels = sorted(y.dropna().unique().tolist())
        try:
            if [float(v) for v in labels] == list(range(len(labels))):
                self._drop_external_unseen_labels(set(range(len(labels))))
                return None
        except (TypeError, ValueError):
            pass
        code_map = {label: code for code, label in enumerate(labels)}
        self.prepared_data[self.target_column] = y.map(code_map)

        if self.y_external is not None:
            mapped = self.y_external.map(code_map)
            valid = mapped.notna()
            n_drop = int((~valid).sum())
            if n_drop:
                print(
                    f"[EXTERNAL] Dropped {n_drop}/{len(valid)} row(s) "
                    f"with target labels not seen in training."
                )
            if not bool(valid.any()):
                print(
                    "[EXTERNAL] No external rows remain with training labels; "
                    "external metrics disabled (predictions still available)."
                )
                self.y_external = None
            else:
                if n_drop:
                    self.X_external = self.X_external.loc[valid]
                    if getattr(self, 'sample_id_external', None) is not None:
                        self.sample_id_external = self.sample_id_external.loc[valid]
                self.y_external = mapped.loc[valid].astype(int)

        print(
            "[CONFIG] Target labels remapped to 0-based codes: "
            f"{ {self._format_target_label(k): v for k, v in code_map.items()} }"
        )
        return code_map

    @staticmethod
    def _format_target_label(label):
        if isinstance(label, float) and label.is_integer():
            return str(int(label))
        return str(label)

    def _compose_target_code_encoding(self, encoding):
        """Express the class label encoding in the remapped 0-based codes."""
        code_map = getattr(self, '_target_code_map', None)
        if not code_map:
            return encoding
        if not encoding:
            return {self._format_target_label(k): v for k, v in code_map.items()}
        return {
            name: code_map[old_code]
            for name, old_code in encoding.items()
            if old_code in code_map
        }

    def _init_class_label_metadata(self):
        """Load human-readable class labels saved during data identification."""
        try:
            from .classification_visualization import (
                display_labels_for_class_codes,
                load_class_label_map,
            )
            meta = load_class_label_map(self.output_folder, self.target_column)
        except ImportError:
            meta = None
        self.class_label_encoding = self._compose_target_code_encoding((meta or {}).get('encoding'))
        labels_by_code = (meta or {}).get('labels_by_code')
        if getattr(self, '_target_code_map', None):
            labels_by_code = None
        self.class_display_names = display_labels_for_class_codes(
            self.class_names,
            labels_by_code=labels_by_code,
            encoding_map=self.class_label_encoding,
        )
        if self.class_label_encoding:
            print(f"[CONFIG] Class label map: {self.class_label_encoding}")
            print(f"[CONFIG] Class display labels: {self.class_display_names}")

    def _class_label_result_fields(self):
        """Encoded class codes plus human-readable labels for Final_Results.csv."""
        fields = {'Class Names': self.class_names}
        fields['Class Labels'] = list(self.class_display_names)
        if self.class_label_encoding:
            fields['Class Label Map'] = dict(self.class_label_encoding)
        return fields
    
    def _calculate_multiclass_roc_ovr(self, y_true, y_proba_full):
        """
        One-vs-rest ROC curves for multi-class classification.

        Args:
            y_proba_full: Probability matrix (n_samples, n_classes)

        Returns:
            tuple: (fpr_ovr, tpr_ovr, auc_ovr), each a per-class list
        """
        # Convert y to binary format for one-vs-rest
        y_bin = label_binarize(y_true, classes=self.class_names)
        
        # Store one-vs-rest FPR/TPR arrays for each class
        fpr_ovr = []  # List of FPR arrays, one per class
        tpr_ovr = []  # List of TPR arrays, one per class
        auc_ovr = []  # List of AUC values, one per class
        
        for i in range(self.n_classes):
            if i < y_proba_full.shape[1] and i < y_bin.shape[1]:
                fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_proba_full[:, i])
                auc_i = auc(fpr_i, tpr_i)
                fpr_ovr.append(fpr_i.tolist())
                tpr_ovr.append(tpr_i.tolist())
                auc_ovr.append(auc_i)
            else:
                # Handle case where class index is out of bounds
                fpr_ovr.append(None)
                tpr_ovr.append(None)
                auc_ovr.append(None)
        
        return fpr_ovr, tpr_ovr, auc_ovr

    def _multiclass_roc_auc_ovo_micro(self, y_true, y_proba_full):
        """
        Multiclass ROC-AUC scalars beyond macro OvR (stored in ``ROC-AUC {split}``).

        Returns:
            tuple: (auc_ovo, auc_micro), each float or None when undefined.
        """
        labels = list(self.class_names)
        auc_ovo = auc_micro = None
        if len(np.unique(np.asarray(y_true))) < 2:
            # One class present: no discrimination to measure.
            return None, None
        try:
            auc_ovo = float(roc_auc_score(
                y_true, y_proba_full, labels=labels,
                multi_class='ovo', average='macro',
            ))
        except ValueError:
            pass
        try:
            auc_micro = float(roc_auc_score(
                y_true, y_proba_full, labels=labels,
                multi_class='ovr', average='micro',
            ))
        except ValueError:
            pass
        return auc_ovo, auc_micro

    def _brier_score_for_split(self, y_true, y_proba_full):
        """
        Brier score for the current split.

        Binary: standard positive-class Brier score.
        Multiclass: macro mean of one-vs-rest Brier scores over ``class_names``.
        """
        try:
            y_proba = np.asarray(y_proba_full, dtype=float)
            labels = list(self.class_names)
            if y_proba.ndim != 2 or y_proba.shape[0] == 0 or not labels:
                return None
            if self.problem_type == 'binary' and len(labels) >= 2 and y_proba.shape[1] >= 2:
                pos = labels[1]
                y_bin = (np.asarray(y_true) == pos).astype(int)
                return float(brier_score_loss(y_bin, y_proba[:, 1]))

            scores = []
            y_arr = np.asarray(y_true)
            for idx, cls in enumerate(labels):
                if idx >= y_proba.shape[1]:
                    break
                y_bin = (y_arr == cls).astype(int)
                scores.append(float(brier_score_loss(y_bin, y_proba[:, idx])))
            if not scores:
                return None
            return float(np.mean(scores))
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _calibration_n_bins_for_n_samples(n_samples) -> int:
        """5 bins when the labeled dataset has fewer than 1000 rows, else 10."""
        try:
            n = int(n_samples)
        except (TypeError, ValueError):
            n = 0
        return 5 if n < 1000 else 10

    def _calibration_n_bins(self) -> int:
        """Same bin count for train / test / external, from train+test size."""
        def _n(y) -> int:
            if y is None:
                return 0
            try:
                return int(np.asarray(y).ravel().size)
            except (TypeError, ValueError):
                return 0

        return self._calibration_n_bins_for_n_samples(
            _n(getattr(self, 'y_train', None)) + _n(getattr(self, 'y_test', None)),
        )

    @staticmethod
    def _quantile_bin_ids(scores, n_bins: int) -> np.ndarray:
        """Equal-mass bin ids (0..k-1). Ties may collapse k below n_bins."""
        scores = np.asarray(scores, dtype=float).ravel()
        ids = np.full(scores.shape, -1, dtype=int)
        finite = np.isfinite(scores)
        if not np.any(finite):
            return ids
        p = np.clip(scores[finite], 0.0, 1.0)
        try:
            n_bins = max(1, int(n_bins))
        except (TypeError, ValueError):
            n_bins = 5
        n_unique = int(np.unique(np.round(p, 8)).size)
        n_q = int(max(1, min(n_bins, n_unique, int(p.size))))
        if n_q == 1:
            ids[finite] = 0
            return ids
        try:
            groups = np.asarray(
                pd.qcut(p, q=n_q, labels=False, duplicates='drop'),
                dtype=float,
            )
        except (ValueError, TypeError):
            ranks = np.argsort(np.argsort(p, kind='mergesort'))
            ids[finite] = np.minimum(n_q - 1, (ranks * n_q) // max(1, int(p.size)))
            return ids
        valid = np.isfinite(groups)
        assigned = np.full(p.shape, -1, dtype=int)
        assigned[valid] = groups[valid].astype(int)
        ids[finite] = assigned
        return ids

    def _calibration_scores_and_outcomes(self, y_true, y_proba_full):
        """
        Scores and outcomes for the reliability diagram (and matching ECE).

        Binary: P(positive) vs observed positive rate.
        Multiclass: top-label confidence vs accuracy.
        """
        y_proba = np.asarray(y_proba_full, dtype=float)
        if y_proba.ndim != 2 or y_proba.shape[0] == 0:
            return None, None
        if self.problem_type == 'binary' and y_proba.shape[1] >= 2 and len(self.class_names) >= 2:
            pos = self.class_names[1]
            conf = np.asarray(y_proba[:, 1], dtype=float).ravel()
            obs = (np.asarray(y_true) == pos).astype(float)
            return conf, obs
        labels = np.asarray(self.class_names)
        if labels.shape[0] != y_proba.shape[1]:
            return None, None
        conf = np.max(y_proba, axis=1)
        pred_idx = np.argmax(y_proba, axis=1)
        pred_labels = labels[pred_idx]
        obs = (pred_labels == np.asarray(y_true)).astype(float)
        return conf, obs

    @staticmethod
    def _wilson_score_interval(p_hat: float, n: float, z: float = 1.96):
        """Wilson score interval for a binomial proportion (per-bin reliability CI).

        Closed-form, not bootstrap; appropriate here since each bin's observed
        rate is a simple proportion estimate over that bin's samples (same
        approach as the ``calzone`` calibration package's error bars).
        """
        if not np.isfinite(n) or n <= 0:
            return (float('nan'), float('nan'))
        p_hat = float(np.clip(p_hat, 0.0, 1.0))
        denom = 1.0 + (z ** 2) / n
        centre = (p_hat + (z ** 2) / (2.0 * n)) / denom
        margin = (z / denom) * np.sqrt(p_hat * (1.0 - p_hat) / n + (z ** 2) / (4.0 * n ** 2))
        return (max(0.0, centre - margin), min(1.0, centre + margin))

    def _binned_calibration_stats(self, conf, obs, n_bins):
        """Quantile-bin stats: [(mean_pred, observed_rate, count, ci_lower, ci_upper), ...]."""
        conf = np.asarray(conf, dtype=float).ravel()
        obs = np.asarray(obs, dtype=float).ravel()
        if conf.size == 0 or conf.size != obs.size:
            return []
        bin_ids = self._quantile_bin_ids(conf, n_bins)
        stats = []
        for group in sorted(set(int(g) for g in bin_ids.tolist() if int(g) >= 0)):
            mask = bin_ids == group
            if not np.any(mask):
                continue
            count = int(np.sum(mask))
            observed_rate = float(np.mean(obs[mask]))
            ci_lower, ci_upper = self._wilson_score_interval(observed_rate, float(count))
            stats.append((
                float(np.mean(conf[mask])),
                observed_rate,
                count,
                ci_lower,
                ci_upper,
            ))
        return stats

    def _ece_for_split(self, y_true, y_proba_full, n_bins=None):
        """
        Expected Calibration Error using the same quantile bins as the curve.

        Binary: P(positive) vs observed positive rate.
        Multiclass: top-label confidence vs accuracy.
        """
        try:
            conf, obs = self._calibration_scores_and_outcomes(y_true, y_proba_full)
            if conf is None:
                return None
            if n_bins is None:
                n_bins = self._calibration_n_bins()
            stats = self._binned_calibration_stats(conf, obs, n_bins)
            if not stats:
                return None
            n = float(conf.shape[0])
            if n <= 0:
                return None
            ece = sum(
                abs(mean_p - frac) * (count / n) for mean_p, frac, count, _lo, _hi in stats
            )
            return float(ece)
        except (ValueError, TypeError):
            return None

    def _calibration_curve_points_for_split(self, y_true, y_proba_full, n_bins=None):
        """
        Reliability points (mean predicted probability vs observed frequency),
        with a Wilson-score 95% CI per bin.

        Quantile (equal-mass) bins. Binary: positive-class probability.
        Multiclass: top-label confidence and per-bin accuracy.
        """
        try:
            conf, obs = self._calibration_scores_and_outcomes(y_true, y_proba_full)
            if conf is None:
                return None, None, None, None
            if n_bins is None:
                n_bins = self._calibration_n_bins()
            stats = self._binned_calibration_stats(conf, obs, n_bins)
            if not stats:
                return None, None, None, None
            mean_pred = [row[0] for row in stats]
            frac_pos = [row[1] for row in stats]
            ci_lower = [row[3] for row in stats]
            ci_upper = [row[4] for row in stats]
            return mean_pred, frac_pos, ci_lower, ci_upper
        except (ValueError, TypeError):
            return None, None, None, None

    def _calibration_lowess_curve(self, y_true, y_proba_full, frac: float = 0.7):
        """
        LOWESS calibration curve on raw per-sample confidence/outcome pairs,
        as in ``calzone``'s ``lowess_regression_analysis``; needs no bin choice.

        ``frac`` defaults above calzone's 0.5: probabilities from a well-separating
        classifier cluster near 0/1 and
        binary outcomes are noisy, so a small span gives a wiggly curve; a wider
        window trades a little bias for much less variance.
        """
        try:
            conf, obs = self._calibration_scores_and_outcomes(y_true, y_proba_full)
            if conf is None:
                return None, None
            finite = np.isfinite(conf) & np.isfinite(obs)
            conf = conf[finite]
            obs = obs[finite]
            if conf.size < 4:
                return None, None
            from statsmodels.nonparametric.smoothers_lowess import lowess
            # Also floor the window at about 30 points (or all of them, if fewer)
            # so small splits don't fall back to a tiny, noisy neighborhood.
            span = float(min(1.0, max(float(frac), 30.0 / float(conf.size))))
            fit = np.asarray(
                lowess(obs, conf, frac=span, it=0, return_sorted=True), dtype=float,
            )
            if fit.ndim != 2 or fit.shape[0] < 2:
                return None, None
            return fit[:, 0].tolist(), fit[:, 1].tolist()
        except Exception:
            return None, None

    @staticmethod
    def _decision_curve_thresholds(step=0.01) -> np.ndarray:
        """Threshold grid 0.00 ... 0.99 (pt=1 is undefined for pt/(1-pt))."""
        try:
            step = float(step)
        except (TypeError, ValueError):
            step = 0.01
        if not np.isfinite(step) or step <= 0.0 or step >= 1.0:
            step = 0.01
        return np.round(np.arange(0.0, 1.0, step), 10)

    @staticmethod
    def _net_benefit_at_thresholds(scores, outcomes, thresholds):
        """
        Vickers net benefit and net interventions avoided vs threshold.

        ``scores`` are predicted P(positive); ``outcomes`` are 0/1 for the
        positive class. Treat-all / treat-none use the split prevalence.
        At pt=0 the weight is 0, so interventions avoided is 0.
        """
        scores = np.asarray(scores, dtype=float).ravel()
        outcomes = np.asarray(outcomes, dtype=float).ravel()
        if scores.size == 0 or scores.size != outcomes.size:
            return None
        finite = np.isfinite(scores) & np.isfinite(outcomes)
        if not np.any(finite):
            return None
        scores = np.clip(scores[finite], 0.0, 1.0)
        outcomes = (outcomes[finite] > 0.5).astype(float)
        n = float(scores.size)
        if n <= 0:
            return None
        thresholds = np.asarray(thresholds, dtype=float).ravel()
        thresholds = thresholds[
            np.isfinite(thresholds) & (thresholds >= 0.0) & (thresholds < 1.0)
        ]
        if thresholds.size == 0:
            return None
        prevalence = float(np.mean(outcomes))
        treat = scores[:, None] >= thresholds[None, :]
        is_pos = outcomes[:, None] > 0.5
        tp = np.sum(is_pos & treat, axis=0, dtype=float)
        fp = np.sum((~is_pos) & treat, axis=0, dtype=float)
        weight = np.divide(
            thresholds, 1.0 - thresholds,
            out=np.zeros_like(thresholds, dtype=float),
            where=thresholds < 1.0,
        )
        nb_model = (tp / n) - (fp / n) * weight
        nb_all = prevalence - (1.0 - prevalence) * weight
        nb_none = np.zeros_like(thresholds, dtype=float)
        nia = np.zeros_like(thresholds, dtype=float)
        nonzero = weight > 0.0
        nia[nonzero] = (nb_model[nonzero] - nb_all[nonzero]) / weight[nonzero]
        return {
            'threshold': [float(v) for v in thresholds.tolist()],
            'nb_model': [float(v) for v in nb_model.tolist()],
            'nb_all': [float(v) for v in nb_all.tolist()],
            'nb_none': [float(v) for v in nb_none.tolist()],
            'nb_intervention_avoided': [float(v) for v in nia.tolist()],
            'prevalence': prevalence,
        }

    def _decision_curve_points_for_split(self, y_true, y_proba_full, thresholds=None):
        """
        Binary decision-curve series for one split (train / test / external).

        Uses P(positive) vs the positive-class outcome. Returns None for
        multiclass or when probabilities are missing.
        """
        try:
            if getattr(self, 'problem_type', None) != 'binary':
                return None
            conf, obs = self._calibration_scores_and_outcomes(y_true, y_proba_full)
            if conf is None or obs is None:
                return None
            if thresholds is None:
                thresholds = self._decision_curve_thresholds()
            return self._net_benefit_at_thresholds(conf, obs, thresholds)
        except (ValueError, TypeError):
            return None

    def _calculate_multiclass_pr_ovr(self, y_true, y_proba_full):
        """
        One-vs-rest Precision-Recall curves + average precision for multi-class.

        Returns:
            tuple: (precision_ovr, recall_ovr, ap_ovr), lists aligned with ``class_names``.
        """
        y_bin = label_binarize(y_true, classes=self.class_names)
        # label_binarize returns shape (n, 1) for binary; force 2-D for indexing.
        if y_bin.ndim == 1:
            y_bin = y_bin.reshape(-1, 1)

        precision_ovr = []
        recall_ovr = []
        ap_ovr = []

        for i in range(self.n_classes):
            if i < y_proba_full.shape[1] and i < y_bin.shape[1]:
                # Skip classes absent from this split (AP undefined).
                if int(np.sum(y_bin[:, i])) == 0:
                    precision_ovr.append(None)
                    recall_ovr.append(None)
                    ap_ovr.append(None)
                    continue
                prec_i, rec_i, _ = precision_recall_curve(y_bin[:, i], y_proba_full[:, i])
                ap_i = average_precision_score(y_bin[:, i], y_proba_full[:, i])
                precision_ovr.append(prec_i.tolist())
                recall_ovr.append(rec_i.tolist())
                ap_ovr.append(float(ap_i))
            else:
                precision_ovr.append(None)
                recall_ovr.append(None)
                ap_ovr.append(None)

        return precision_ovr, recall_ovr, ap_ovr

    def _binary_positive_label(self):
        """Positive-class label aligned with ``predict_proba`` column 1 / sorted ``class_names``."""
        if len(getattr(self, 'class_names', []) or []) >= 2:
            return self.class_names[1]
        return 1

    def _binary_proba_classes(self, estimator=None):
        """Class order matching ``predict_proba`` columns; fall back to ``class_names``."""
        if estimator is not None:
            try:
                return resolve_estimator_classes(estimator)
            except AttributeError:
                pass
        return np.asarray(getattr(self, 'class_names', []) or [0, 1])

    def _decision_threshold_result_fields(self) -> dict:
        if self.problem_type != 'binary':
            return {}
        return {
            'Decision Threshold': getattr(self, '_combo_decision_threshold', None),
            'Decision Threshold Rule': getattr(self, '_combo_decision_threshold_rule', None),
            'Decision Threshold Source': getattr(self, '_combo_decision_threshold_source', None),
        }

    def _model_search_space(self, clf_name):
        """Classifier search space actually searched: Grid Search discrete lists or Random
        Search distributions, after the search budget (and imbalance dimensions)."""
        if self.method == SEARCH_METHOD_RANDOM:
            raw_space = self.classifier_obj.param_distributions.get(clf_name)
            if raw_space is None:
                # Safety fallback for unexpected model names.
                raw_space = self.classifier_obj.param_grids[clf_name]
            space = apply_search_budget_to_param_distributions(raw_space, self.search_budget_profile)
        else:
            space = apply_search_budget_to_param_grid(
                self.classifier_obj.param_grids[clf_name].copy(), self.search_budget_profile,
            )
        # Copy so the imbalance dimensions never touch the registry's spaces.
        space = [dict(b) for b in space] if isinstance(space, list) else dict(space)
        if self.imbalance_handling_active:
            extend_classifier_param_grid(clf_name, space, self.y_train, problem_type=self.problem_type)
        # User More Configs pins stay fixed; the rest of the grid is searched.
        return pin_user_params_in_search_space(
            space, (self.classifiers_to_use or {}).get(clf_name),
        )

    def _imputation_search_space(self, impute_method):
        """Imputation hyperparameters searched for this method (None if not tuned)."""
        from shared.pipeline.imputation import IMPUTATION_OPTIMIZATION_GRIDS

        if impute_method not in IMPUTATION_OPTIMIZATION_GRIDS:
            return None
        if self.method == SEARCH_METHOD_RANDOM and impute_method in CLASSIFICATION_IMPUTATION_RANDOM_DISTRIBUTIONS:
            return apply_search_budget_to_param_distributions(
                CLASSIFICATION_IMPUTATION_RANDOM_DISTRIBUTIONS[impute_method], self.search_budget_profile,
            )
        return IMPUTATION_OPTIMIZATION_GRIDS[impute_method]

    def _roc_train_marker_label(self):
        """Train ROC marker names the frozen cut and its rule, not 'Optimal'."""
        p_t = getattr(self, '_combo_decision_threshold', None)
        if p_t is None:
            return None
        rule = getattr(self, '_combo_decision_threshold_rule', None)
        rule_txt = f' ({decision_threshold_mode_label(rule)})' if rule else ''
        return f'Decision threshold p_t = {float(p_t):.2f}{rule_txt}'

    def _roc_marker_index_for_frozen_pt(self, thresholds, tpr, fpr):
        """ROC curve index for the frozen Train ``p_t``, else this curve's Youden point."""
        p_t = getattr(self, '_combo_decision_threshold', None)
        if p_t is not None and thresholds is not None and len(thresholds):
            return roc_curve_index_for_threshold(thresholds, p_t)
        return int(np.argmax(np.asarray(tpr, dtype=float) - np.asarray(fpr, dtype=float)))

    def _resolve_oof_decision_threshold(self, search_algorithm, cv, n_jobs=None, fit_params=None):
        """OOF Train cut for Youden, or Prevalence when this pipeline rebalanced scores."""
        if self.problem_type != 'binary':
            return
        mode = normalize_decision_threshold_mode(getattr(self, 'decision_threshold_mode', None))
        # Gate on the fitted pipeline (SMOTE / weights), not imbalance_handling_active.
        rebalanced = pipeline_probabilities_rebalanced(search_algorithm)
        if mode == DECISION_THRESHOLD_YOUDEN:
            classes = self._binary_proba_classes(search_algorithm)
            p_t, source = oof_youden_threshold(
                search_algorithm.best_estimator_,
                self.X_train,
                self.y_train,
                cv=cv,
                classes=classes,
                n_jobs=n_jobs,
                fit_params=fit_params,
                random_state=SEED,
            )
        elif mode == DECISION_THRESHOLD_PREVALENCE and rebalanced:
            # Raw Train prevalence mismatches SMOTE / class_weight / scale_pos_weight
            # scores; use mean OOF P(pos) as the effective prior.
            classes = self._binary_proba_classes(search_algorithm)
            p_t, source = oof_effective_prior_threshold(
                search_algorithm.best_estimator_,
                self.X_train,
                self.y_train,
                cv=cv,
                classes=classes,
                n_jobs=n_jobs,
                fit_params=fit_params,
                random_state=SEED,
            )
            print(
                "[WARNING] Prevalence (Train) with rebalanced scores: "
                "using effective prior (mean OOF P(pos)) instead of raw "
                "label prevalence."
            )
        else:
            return
        self._combo_decision_threshold = p_t
        self._combo_decision_threshold_rule = mode
        self._combo_decision_threshold_source = source
        if source.startswith('fallback'):
            print(f"[WARNING] Decision threshold: {source}")
        print(f"[CONFIG] Decision threshold p_t={p_t:g} (rule={mode}; {source})")

    def _scalar_metrics_for_split(self, y_true, y_pred, y_proba):
        """Unsuffixed finite scalars for one eval set (point estimates and bootstrap)."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        y_proba = np.asarray(y_proba)
        labels = list(getattr(self, 'class_names', []) or [])
        out: Dict[str, float] = {}

        def _put(name, fn):
            try:
                val = fn()
                if val is None:
                    return
                fval = float(val)
            except (TypeError, ValueError, ZeroDivisionError):
                return
            if np.isfinite(fval):
                out[name] = fval

        _put('Accuracy', lambda: accuracy_score(y_true, y_pred))
        _put('Balanced Accuracy', lambda: balanced_accuracy_score(y_true, y_pred))
        if labels:
            _put('Log Loss', lambda: log_loss(y_true, y_proba, labels=labels))
        else:
            _put('Log Loss', lambda: log_loss(y_true, y_proba))
        _put('Brier Score', lambda: self._brier_score_for_split(y_true, y_proba))
        _put('ECE', lambda: self._ece_for_split(
            y_true, y_proba, n_bins=self._calibration_n_bins(),
        ))
        _put('MCC', lambda: matthews_corrcoef(y_true, y_pred))
        _put("Cohen's Kappa", lambda: cohen_kappa_score(y_true, y_pred))

        if self.problem_type == 'binary':
            if y_proba.ndim == 2 and y_proba.shape[1] >= 2:
                _put('ROC-AUC', lambda: guarded_roc_auc(y_true, y_proba, self.class_names, 'binary'))
            prec, rec, f1 = self._binary_hard_label_prf(y_true, y_pred)
            _put('Precision', lambda: prec)
            _put('Recall', lambda: rec)
            _put('F1-score', lambda: f1)
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            if cm.size == 4:
                tn, fp, fn, _tp = cm.ravel()
                _put('Specificity', lambda: specificity_from_confusion_counts(tn, fp))
                _put('NPV', lambda: npv_from_confusion_counts(tn, fn))
        else:
            if y_proba.ndim == 2 and y_proba.shape[1] >= 2:
                _put(
                    'ROC-AUC',
                    lambda: guarded_roc_auc(y_true, y_proba, self.class_names, 'multiclass'),
                )
                auc_ovo, auc_micro = self._multiclass_roc_auc_ovo_micro(y_true, y_proba)
                _put('ROC-AUC OvO', lambda: auc_ovo)
                _put('ROC-AUC Micro', lambda: auc_micro)
                _put(
                    'Average Precision',
                    lambda: self._multiclass_macro_average_precision(y_true, y_proba),
                )
            precision_per_class, recall_per_class, f1_per_class = (
                self._calculate_multiclass_metrics(y_true, y_pred)
            )
            _put('Precision', lambda: _nanmean_or_nan(precision_per_class))
            _put('Recall', lambda: _nanmean_or_nan(recall_per_class))
            _put('F1-score', lambda: _nanmean_or_nan(f1_per_class))
        return out

    def _multiclass_macro_average_precision(self, y_true, y_proba):
        """Macro mean of one-vs-rest average precision (no PR-curve arrays)."""
        labels = list(self.class_names)
        y_bin = label_binarize(y_true, classes=labels)
        if y_bin.ndim == 1:
            y_bin = y_bin.reshape(-1, 1)
        y_proba = np.asarray(y_proba)
        n_classes = int(getattr(self, 'n_classes', len(labels)) or len(labels))
        aps = []
        for i in range(n_classes):
            if i >= y_proba.shape[1] or i >= y_bin.shape[1]:
                continue
            if int(np.sum(y_bin[:, i])) == 0:
                continue
            aps.append(float(average_precision_score(y_bin[:, i], y_proba[:, i])))
        if len(aps) < 2:
            return None  # fewer than 2 classes present
        return float(np.mean(aps))

    def _bootstrap_classification_metric_cis(
        self,
        y_true,
        y_pred,
        y_proba,
        *,
        random_state: int = 0,
    ):
        """Percentile CIs from eval-set resamples; reuse stored labels (frozen p_t).

        Indices come sequentially from one seeded RNG (reproducible under any
        parallelism); only per-draw metrics run in parallel, on a lightweight
        proxy instead of ``self`` so tasks stay cheap to pickle.
        """
        if not getattr(self, 'bootstrap_ci', False):
            return {}
        n_boot = normalize_bootstrap_iterations(
            getattr(self, 'bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS),
            default=DEFAULT_BOOTSTRAP_ITERATIONS,
        )
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        y_proba = np.asarray(y_proba)
        n = int(y_true.shape[0])
        if n < 5 or y_pred.shape[0] != n or y_proba.shape[0] != n:
            return {}
        rng = np.random.RandomState(int(random_state))
        idxs = [rng.randint(0, n, size=n) for _ in range(n_boot)]

        with sklearn_search_backend(getattr(self, 'n_jobs_inner', None)):
            n_jobs = bootstrap_n_jobs(getattr(self, 'n_jobs_inner', None), getattr(self, 'n_jobs_outer', None))
            print(f"[BOOTSTRAP] {n_boot} resamples on {n_jobs} worker(s)")
            if n_jobs != 1:
                proxy = _ClassificationBootstrapProxy(
                    list(getattr(self, 'class_names', []) or []),
                    self.problem_type,
                    getattr(self, 'n_classes', None),
                    self._calibration_n_bins(),
                )
                results = Parallel(n_jobs=n_jobs)(
                    delayed(_classification_bootstrap_draw)(proxy, y_true, y_pred, y_proba, idx)
                    for idx in idxs
                )
            else:
                results = [
                    _classification_bootstrap_draw(self, y_true, y_pred, y_proba, idx)
                    for idx in idxs
                ]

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
        point = _classification_bootstrap_draw(self, y_true, y_pred, y_proba, np.arange(n))
        return percentile_ci_from_replicates(collected, n_requested=n_boot, point=point)

    def _attach_bootstrap_ci_columns(
        self,
        result_dict,
        y_true,
        y_pred,
        y_proba,
        split: str,
        *,
        random_state: int = 0,
    ):
        """Add compact ``{Metric} 95% CI {Split}`` cells; no-op when CIs are off."""
        ci = self._bootstrap_classification_metric_cis(
            y_true, y_pred, y_proba, random_state=random_state,
        )
        if not ci:
            return result_dict
        result_dict.update(
            compact_ci_columns_from_low_high(ci, split, use_pipe=False)
        )
        return result_dict

    def _apply_binary_hard_labels(
        self,
        y_pred,
        y_proba,
        *,
        y_true=None,
        freeze_from_train: bool = False,
        estimator=None,
    ):
        """Replace argmax labels with the Train-locked probability cut (binary only)."""
        if self.problem_type != 'binary':
            return y_pred
        y_proba = np.asarray(y_proba)
        if y_proba.ndim != 2 or y_proba.shape[1] < 2:
            return y_pred
        classes = self._binary_proba_classes(estimator)
        pos = classes[1] if len(classes) >= 2 else self._binary_positive_label()
        preset = getattr(self, '_combo_decision_threshold_source', None) is not None
        if (freeze_from_train or preset) and getattr(self, '_combo_decision_threshold', None) is not None:
            p_t = self._combo_decision_threshold
        else:
            rebalanced = pipeline_probabilities_rebalanced(
                estimator if estimator is not None else getattr(self, 'best_estimator', None),
            )
            p_t, rule = resolve_train_decision_threshold(
                getattr(self, 'decision_threshold_mode', None),
                y_true=y_true,
                y_score=y_proba[:, 1],
                pos_label=pos,
                manual_value=getattr(self, 'decision_threshold_manual', None),
                probabilities_rebalanced=rebalanced,
            )
            self._combo_decision_threshold = p_t
            self._combo_decision_threshold_rule = rule
            self._combo_decision_threshold_source = (
                'in-sample Train' if rule == DECISION_THRESHOLD_YOUDEN
                else decision_threshold_source_description(
                    rule, probabilities_rebalanced=rebalanced,
                )
            )
            if (
                rule == DECISION_THRESHOLD_PREVALENCE
                and rebalanced
                and not freeze_from_train
            ):
                print(
                    "[WARNING] Prevalence (Train) with rebalanced scores: "
                    "using effective prior (mean Train P(pos)) instead of "
                    "raw label prevalence."
                )
            if not freeze_from_train:
                print(
                    f"[CONFIG] Decision threshold p_t={p_t:g} "
                    f"(rule={rule})"
                )
        return binary_labels_from_proba(y_proba, classes, p_t)

    def _binary_hard_label_prf(self, y_true, y_pred):
        """
        Hard-label Precision / Recall / F1 for binary tasks.

        Same semantic family as multiclass ``Precision`` / ``Recall`` / ``F1-score``
        scalars (single operating point from ``predict`` / argmax), not PR-curve averages.
        """
        pos = self._binary_positive_label()
        # No predicted positives: precision undefined, left empty.
        precision = float(precision_score(
            y_true, y_pred, average='binary', pos_label=pos, zero_division=np.nan,
        ))
        if not np.any(np.asarray(y_true) == pos):
            # No positive subjects: recall (and F1) undefined; precision too if none predicted.
            if not np.any(np.asarray(y_pred) == pos):
                precision = float('nan')
            return precision, float('nan'), float('nan')
        return (
            precision,
            float(recall_score(
                y_true, y_pred, average='binary', pos_label=pos, zero_division=0,
            )),
            float(f1_score(
                y_true, y_pred, average='binary', pos_label=pos, zero_division=0,
            )),
        )

    @staticmethod
    def _pr_curve_f1_values(precision_curve, recall_curve):
        """Per-threshold F1 along a PR curve (plot-cache arrays only)."""
        p = np.asarray(precision_curve, dtype=float)
        r = np.asarray(recall_curve, dtype=float)
        denom = p + r
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(denom > 0, 2.0 * p * r / denom, 0.0)

    def _calculate_multiclass_metrics(self, y_true, y_pred):
        """
        Calculate per-class metrics for multi-class classification.

        Always returns vectors aligned with ``self.class_names`` (full label set).
        Recall and F1 are NaN for a class with no subject in ``y_true``; precision is
        NaN only for a class neither present nor predicted (predicting an absent class
        gives precision 0). Macro means (nanmean) skip the NaN entries.
        """
        labels = list(self.class_names)
        not_true = ~np.isin(labels, np.asarray(y_true))
        not_seen = not_true & ~np.isin(labels, np.asarray(y_pred))

        def _per_class(score_fn, undefined):
            values = score_fn(y_true, y_pred, labels=labels, average=None, zero_division=0).astype(float)
            values[undefined] = np.nan
            return values.tolist()

        return (
            _per_class(precision_score, not_seen),
            _per_class(recall_score, not_true),
            _per_class(f1_score, not_true),
        )
    
    def _get_multiclass_result_dict(
        self,
        precision_per_class,
        recall_per_class,
        f1_per_class,
        fpr_ovr,
        tpr_ovr,
        auc_ovr,
        suffix="",
        precision_ovr=None,
        recall_ovr=None,
        ap_ovr=None,
        auc_ovo=None,
        auc_micro=None,
    ):
        """
        Dict of multi-class metrics for result storage.

        Args:
            precision_per_class / recall_per_class / f1_per_class: Per-class lists
            fpr_ovr / tpr_ovr / auc_ovr: Per-class OvR ROC arrays and AUCs
            suffix: Metric name suffix ("Train", "Test", "External")
            precision_ovr / recall_ovr / ap_ovr: Optional OvR PR curve arrays + AP
        """
        ap_vals = [a for a in (ap_ovr or []) if a is not None and np.isfinite(a)]
        # AP exists only for present classes; one class gives AP 1.0 for any scores.
        macro_ap = float(np.mean(ap_vals)) if len(ap_vals) >= 2 else None
        return {
            "Precision " + suffix: _nanmean_or_nan(precision_per_class),
            "Recall " + suffix: _nanmean_or_nan(recall_per_class),
            "F1-score Values " + suffix: f1_per_class,
            "F1-score " + suffix: _nanmean_or_nan(f1_per_class),
            "Precision per class " + suffix: precision_per_class,
            "Recall per class " + suffix: recall_per_class,
            "FPR OVR " + suffix: fpr_ovr,
            "TPR OVR " + suffix: tpr_ovr,
            "AUC OVR " + suffix: auc_ovr,
            "Precision OVR " + suffix: precision_ovr,
            "Recall OVR " + suffix: recall_ovr,
            "AP OVR " + suffix: ap_ovr,
            "Average Precision " + suffix: macro_ap,
            "ROC-AUC OvO " + suffix: auc_ovo,
            "ROC-AUC Micro " + suffix: auc_micro,
            "TPR " + suffix: None,
            "FPR " + suffix: None,
            "Thresholds FPR_TPR " + suffix: None,
            "Thresholds Precision Recall " + suffix: None,
            "True Positive " + suffix: None,
            "True Negative " + suffix: None,
            "False Positive " + suffix: None,
            "False Negative " + suffix: None,
        }

    def _csv_export_exclude_keys(self, suffix: str) -> list:
        """Keys omitted from Final_Results.csv (curve arrays live in plot-cache NPZ)."""
        keys = [
            f'Thresholds Precision Recall {suffix}',
            # Legacy typo key (underscore); still exclude if present
            f'Thresholds Precision_Recall {suffix}',
            f'Thresholds FPR_TPR {suffix}',
            f'TPR {suffix}',
            f'FPR {suffix}',
            f'Precision Values {suffix}',
            f'Recall Values {suffix}',
            f'Confusion_matrix {suffix}',
            f'FPR OVR {suffix}',
            f'TPR OVR {suffix}',
            f'Precision OVR {suffix}',
            f'Recall OVR {suffix}',
            f'Calibration Prob Mean {suffix}',
            f'Calibration Prob True {suffix}',
            f'Decision Curve {suffix}',
        ]
        if self.problem_type == 'binary':
            # Binary F1-score Values is the PR-curve F1 array; scalars use hard-label F1.
            keys.append(f'F1-score Values {suffix}')
        return keys

    @staticmethod
    def _drop_shared_result_columns(frame: pd.DataFrame, *, keep_in: pd.DataFrame) -> pd.DataFrame:
        """Avoid Problem Type / Class Names / Class Labels becoming *_train/*_test on merge."""
        shared = ('Problem Type', 'Class Names', 'Class Labels',
                  'Decision Threshold', 'Decision Threshold Rule',
                  'Decision Threshold Source')
        drop = [c for c in shared if c in frame.columns and c in keep_in.columns]
        return frame.drop(columns=drop) if drop else frame

    """Search algorithm, after training in search function, runs on train part of data to see what is the output """
    def evaluate_on_train(self, search_algorithm, feature_selection, output_folder, clf_name, scaling_method, imputation_method, export_stem='', dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE):
        from shared.results.results_format import cv_score_sd_from_search

        clf = f'{clf_name} {feature_selection} {dimensionality_reduction} {scaling_method} {imputation_method}'
        
        # One impute for selected-feature CSV + continue scale/FS/clf for metrics
        imputed_df_train = impute_feature_frame(
            search_algorithm, self.X_train, self.X_train.columns,
        )
        selected_features_by_values_train, selected_features_train = build_selected_features_export(
            search_algorithm,
            imputed_df_train,
            self.y_train,
            sample_ids=getattr(self, 'sample_id_train', None),
        )
        selected_features_by_values_train.to_csv(
            os.path.join(output_folder, f"{export_stem} selected features train.csv"),
            index=False,
        )
        log_selected_features(feature_selection, selected_features_train, imputed_df_train.shape[1])

        y_pred_train, y_proba_full_train = predict_labels_and_proba_from_imputed(
            search_algorithm, imputed_df_train,
        )
        y_pred_train = self._apply_binary_hard_labels(
            y_pred_train,
            y_proba_full_train,
            y_true=self.y_train,
            freeze_from_train=False,
            estimator=search_algorithm,
        )
        cm_train = confusion_matrix(self.y_train, y_pred_train, labels=self.class_names)
        train_accuracy = accuracy_score(self.y_train, y_pred_train)
        train_balanced_accuracy = balanced_accuracy_score(self.y_train, y_pred_train)
        train_log_loss = log_loss(self.y_train, y_proba_full_train, labels=self.class_names)
        train_brier = self._brier_score_for_split(self.y_train, y_proba_full_train)
        n_cal_bins = self._calibration_n_bins()
        train_ece = self._ece_for_split(self.y_train, y_proba_full_train, n_bins=n_cal_bins)
        (
            train_calibration_prob, train_calibration_true,
            train_calibration_ci_lower, train_calibration_ci_upper,
        ) = self._calibration_curve_points_for_split(
            self.y_train, y_proba_full_train, n_bins=n_cal_bins,
        )
        train_calibration_lowess_x, train_calibration_lowess_y = self._calibration_lowess_curve(
            self.y_train, y_proba_full_train,
        )
        train_calibration_conf, train_calibration_obs = self._calibration_scores_and_outcomes(
            self.y_train, y_proba_full_train,
        )
        train_dca = self._decision_curve_points_for_split(
            self.y_train, y_proba_full_train,
        )
        train_mcc = matthews_corrcoef(self.y_train, y_pred_train)
        train_kappa = cohen_kappa_score(self.y_train, y_pred_train)
        best_params_train = search_algorithm.best_params_
        
        # Binary vs Multi-class handling
        if self.problem_type == 'binary':
            # Binary classification - use positive class probability
            pos_label = self._binary_positive_label()
            y_pred_proba_train = y_proba_full_train[:, 1]
            fpr_train, tpr_train, thresholds_fpr_tpr_train = roc_curve_with_operating_point(
                self.y_train, y_pred_proba_train, pos_label=pos_label,
                p_t=getattr(self, '_combo_decision_threshold', None),
            )
            auc_roc_train = guarded_roc_auc(self.y_train, y_proba_full_train, self.class_names, 'binary')
            precision_train, recall_train, thresholds_pr_train = precision_recall_curve(
                self.y_train, y_pred_proba_train, pos_label=pos_label,
            )
            f1_curve_train = self._pr_curve_f1_values(precision_train, recall_train)
            precision_hard_train, recall_hard_train, f1_hard_train = self._binary_hard_label_prf(
                self.y_train, y_pred_train,
            )
            
            # Binary confusion matrix values (same cut as Precision / Recall / Accuracy)
            TN, FP, FN, TP = cm_train.ravel()
            specificity_train = specificity_from_confusion_counts(TN, FP)
            npv_train = npv_from_confusion_counts(TN, FN)

            # ROC marker at the frozen Train p_t (same cut as hard-label metrics).
            optimal_thresh_index_train = self._roc_marker_index_for_frozen_pt(
                thresholds_fpr_tpr_train, tpr_train, fpr_train,
            )
        else:
            # Multi-class classification
            y_pred_proba_train = None  # Not used for multi-class ROC (single array)
            fpr_train = None  # Single array not applicable for multi-class
            tpr_train = None  # Single array not applicable for multi-class
            thresholds_fpr_tpr_train = None
            
            # Multi-class ROC-AUC (one-vs-rest macro average)
            auc_roc_train = guarded_roc_auc(self.y_train, y_proba_full_train, self.class_names, 'multiclass')
            auc_ovo_train, auc_micro_train = self._multiclass_roc_auc_ovo_micro(
                self.y_train, y_proba_full_train,
            )
            
            # Calculate one-vs-rest ROC curves for each class (for visualization)
            fpr_train_ovr, tpr_train_ovr, auc_train_ovr = self._calculate_multiclass_roc_ovr(
                self.y_train, y_proba_full_train
            )
            precision_train_ovr, recall_train_ovr, ap_train_ovr = self._calculate_multiclass_pr_ovr(
                self.y_train, y_proba_full_train
            )
            
            # Hard-label per-class metrics (macro averages stored as Precision/Recall/F1)
            precision_train = None
            recall_train = None
            thresholds_pr_train = None
            
            # Binary-specific metrics set to None for multi-class
            TN, FP, FN, TP = None, None, None, None
            optimal_thresh_index_train = None
            specificity_train = None
            npv_train = None
            
            # Per-class metrics for multi-class
            precision_per_class, recall_per_class, f1_per_class = self._calculate_multiclass_metrics(
                self.y_train, y_pred_train
            )
        
        # run_time = self.run_times[-1]         
        imputation_strategy = imputation_method
        scaling_method = scaling_method

        try:
            written = write_classifier_feature_importance_txt(
                search_algorithm,
                selected_features_train,
                output_folder,
                export_stem,
            )
            if written:
                print(f"[FEATURES] Wrote feature importance ranking: {written}")
            else:
                print(
                    f"[FEATURES] No importance file for {clf}: model has neither "
                    f"feature_importances_ nor coef_ (e.g. KNN / RBF SVM)."
                )
        except AttributeError as e:
            print(f"Error accessing feature importances for {clf}: {e}")

        # Build train_result dictionary conditionally based on problem type
        train_result = {
            "Classifier": clf_name,
            "Cleaning Method": self.cleaning_method,
            **classification_result_fs_dr_fields(feature_selection, dimensionality_reduction), 
            "Imputation Algorithm": imputation_strategy,            
            "Scaling Method": scaling_method,                
            "Accuracy Train": train_accuracy,
            "Balanced Accuracy Train": train_balanced_accuracy,
            "Log Loss Train": train_log_loss,
            "Brier Score Train": train_brier,
            "ECE Train": train_ece,
            "Calibration Prob Mean Train": train_calibration_prob,
            "Calibration Prob True Train": train_calibration_true,
            "Decision Curve Train": train_dca,
            "MCC Train": train_mcc,
            "Cohen's Kappa Train": train_kappa,
            "Best parameters Train": best_params_train,
            SEARCH_CANDIDATES_COLUMN: search_candidates_evaluated(search_algorithm),
            **({SVC_VARIANT_COLUMN: self._combo_svc_variant}
               if getattr(self, '_combo_svc_variant', None) else {}),
            "CV Score": float(getattr(search_algorithm, 'best_score_', float('nan'))),
            "CV Score SD": cv_score_sd_from_search(search_algorithm),
            SELECTED_FEATURES_COLUMN: len(selected_features_train),
            "ROC-AUC Train": auc_roc_train,  # Scalar, not array
            "Confusion_matrix Train": cm_train.tolist(),
            "Problem Type": self.problem_type,
        }
        train_result.update(self._class_label_result_fields())
        train_result.update(self._decision_threshold_result_fields())
        
        # Add binary-specific or multi-class specific fields
        if self.problem_type == 'binary':
            train_result.update({
                # Curve arrays for Visualization (not hard-label metrics).
                "Precision Values Train": precision_train.tolist() if precision_train is not None else None,
                "Recall Values Train": recall_train.tolist() if recall_train is not None else None,
                "F1-score Values Train": f1_curve_train.tolist() if f1_curve_train is not None else None,
                # Hard-label scalars (same definition family as multiclass macros).
                "Precision Train": precision_hard_train,
                "Recall Train": recall_hard_train,
                "F1-score Train": f1_hard_train,
                "TPR Train": tpr_train.tolist() if tpr_train is not None else None,  # True Positive Rate values
                "FPR Train": fpr_train.tolist() if fpr_train is not None else None,  # False Positive Rate values
                "Thresholds FPR_TPR Train": thresholds_fpr_tpr_train.tolist() if thresholds_fpr_tpr_train is not None else None,     
                "Thresholds Precision Recall Train": thresholds_pr_train.tolist() if thresholds_pr_train is not None else None,
                "True Positive Train": TP,
                "True Negative Train": TN,
                "False Positive Train": FP,
                "False Negative Train": FN,
                "Specificity Train": specificity_train,
                "NPV Train": npv_train,
            })
        else:
            # Multi-class specific fields - use helper method
            train_result.update(
                self._get_multiclass_result_dict(
                    precision_per_class, recall_per_class, f1_per_class,
                    fpr_train_ovr, tpr_train_ovr, auc_train_ovr,
                    suffix="Train",
                    precision_ovr=precision_train_ovr,
                    recall_ovr=recall_train_ovr,
                    ap_ovr=ap_train_ovr,
                    auc_ovo=auc_ovo_train,
                    auc_micro=auc_micro_train,
                )
            )

        self._attach_bootstrap_ci_columns(
            train_result,
            self.y_train,
            y_pred_train,
            y_proba_full_train,
            'Train',
            random_state=0,
        )

        train_results_dict = {
            k: v for k, v in train_result.items()
            if k not in self._csv_export_exclude_keys('Train')
        }
        
        # Preserve TPR/FPR structure for plotting (even if None for multi-class)
        roc_train_data = (fpr_train, tpr_train, auc_roc_train)
        pr_train_data = (precision_train, recall_train)
        
        gains_train_data = (self.y_train, y_pred_proba_train) if self.problem_type == 'binary' else None
        calibration_extra_train = {
            'ci_lower': train_calibration_ci_lower,
            'ci_upper': train_calibration_ci_upper,
            'lowess_x': train_calibration_lowess_x,
            'lowess_y': train_calibration_lowess_y,
            # Raw per-sample (confidence, outcome) pairs, kept so the GUI can
            # bootstrap a CI band around the LOWESS curve on demand, without
            # needing to reload the model or re-run the search.
            'conf': train_calibration_conf.tolist() if train_calibration_conf is not None else None,
            'obs': train_calibration_obs.tolist() if train_calibration_obs is not None else None,
        }
        return (
            train_results_dict,
            train_result,
            roc_train_data,
            pr_train_data,
            cm_train,
            selected_features_by_values_train,
            gains_train_data,
            optimal_thresh_index_train,
            y_proba_full_train,
            calibration_extra_train,
        )



    """Result of search algorithms on test set"""
    def evaluate_on_test(self, search_algorithm, feature_selection, output_folder, clf_name, scaling_method, imputation_method, export_stem='', dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE):
        clf = f'{clf_name} {feature_selection} {dimensionality_reduction} {scaling_method} {imputation_method}'
        
        # One impute for selected-feature CSV + continue scale/FS/clf for metrics
        imputed_df_test = impute_feature_frame(
            search_algorithm, self.X_test, self.X_test.columns,
        )
        selected_features_by_values_test, selected_features_test = build_selected_features_export(
            search_algorithm,
            imputed_df_test,
            self.y_test,
            sample_ids=getattr(self, 'sample_id_test', None),
        )
        selected_features_by_values_test.to_csv(
            os.path.join(output_folder, f"{export_stem} selected features test.csv"),
            index=False,
        )

        y_pred_test, y_proba_full_test = predict_labels_and_proba_from_imputed(
            search_algorithm, imputed_df_test,
        )
        y_pred_test = self._apply_binary_hard_labels(
            y_pred_test,
            y_proba_full_test,
            freeze_from_train=True,
            estimator=search_algorithm,
        )
        cm_test = confusion_matrix(self.y_test, y_pred_test, labels=self.class_names)
        best_params_test = search_algorithm.best_params_
        test_accuracy = accuracy_score(self.y_test, y_pred_test)
        test_balanced_accuracy = balanced_accuracy_score(self.y_test, y_pred_test)
        test_log_loss = log_loss(self.y_test, y_proba_full_test, labels=self.class_names)
        test_brier = self._brier_score_for_split(self.y_test, y_proba_full_test)
        n_cal_bins = self._calibration_n_bins()
        test_ece = self._ece_for_split(self.y_test, y_proba_full_test, n_bins=n_cal_bins)
        (
            test_calibration_prob, test_calibration_true,
            test_calibration_ci_lower, test_calibration_ci_upper,
        ) = self._calibration_curve_points_for_split(
            self.y_test, y_proba_full_test, n_bins=n_cal_bins,
        )
        test_calibration_lowess_x, test_calibration_lowess_y = self._calibration_lowess_curve(
            self.y_test, y_proba_full_test,
        )
        test_calibration_conf, test_calibration_obs = self._calibration_scores_and_outcomes(
            self.y_test, y_proba_full_test,
        )
        test_dca = self._decision_curve_points_for_split(
            self.y_test, y_proba_full_test,
        )
        test_mcc = matthews_corrcoef(self.y_test, y_pred_test)
        test_kappa = cohen_kappa_score(self.y_test, y_pred_test)
        
        # Binary vs Multi-class handling
        if self.problem_type == 'binary':
            # Binary classification - use positive class probability
            pos_label = self._binary_positive_label()
            y_pred_proba_test = y_proba_full_test[:, 1]
            fpr_test, tpr_test, thresholds_fpr_tpr_test = roc_curve_with_operating_point(
                self.y_test, y_pred_proba_test, pos_label=pos_label,
                p_t=getattr(self, '_combo_decision_threshold', None),
            )
            auc_roc_test = guarded_roc_auc(self.y_test, y_proba_full_test, self.class_names, 'binary')
            precision_test, recall_test, thresholds_pr_test = precision_recall_curve(
                self.y_test, y_pred_proba_test, pos_label=pos_label,
            )
            f1_curve_test = self._pr_curve_f1_values(precision_test, recall_test)
            precision_hard_test, recall_hard_test, f1_hard_test = self._binary_hard_label_prf(
                self.y_test, y_pred_test,
            )
            
            # Binary confusion matrix values (same cut as Precision / Recall / Accuracy)
            TN, FP, FN, TP = cm_test.ravel()
            specificity_test = specificity_from_confusion_counts(TN, FP)
            npv_test = npv_from_confusion_counts(TN, FN)

            # Mark frozen Train p_t on this split's ROC (not this split's own Youden).
            optimal_thresh_index_test = self._roc_marker_index_for_frozen_pt(
                thresholds_fpr_tpr_test, tpr_test, fpr_test,
            )
        else:
            # Multi-class classification
            y_pred_proba_test = None  # Not used for multi-class ROC (single array)
            fpr_test = None  # Single array not applicable for multi-class
            tpr_test = None  # Single array not applicable for multi-class
            thresholds_fpr_tpr_test = None
            
            # Multi-class ROC-AUC (one-vs-rest macro average)
            auc_roc_test = guarded_roc_auc(self.y_test, y_proba_full_test, self.class_names, 'multiclass')
            auc_ovo_test, auc_micro_test = self._multiclass_roc_auc_ovo_micro(
                self.y_test, y_proba_full_test,
            )
            
            # Calculate one-vs-rest ROC curves for each class (for visualization)
            fpr_test_ovr, tpr_test_ovr, auc_test_ovr = self._calculate_multiclass_roc_ovr(
                self.y_test, y_proba_full_test
            )
            precision_test_ovr, recall_test_ovr, ap_test_ovr = self._calculate_multiclass_pr_ovr(
                self.y_test, y_proba_full_test
            )
            
            # Hard-label per-class metrics (macro averages stored as Precision/Recall/F1)
            precision_test = None
            recall_test = None
            thresholds_pr_test = None
            f1_curve_test = None
            
            # Binary-specific metrics set to None for multi-class
            TN, FP, FN, TP = None, None, None, None
            optimal_thresh_index_test = None
            specificity_test = None
            npv_test = None
            precision_hard_test = recall_hard_test = f1_hard_test = None
            
            # Per-class metrics for multi-class
            precision_per_class, recall_per_class, f1_per_class = self._calculate_multiclass_metrics(
                self.y_test, y_pred_test
            )
        
        # run_time_test = self.run_times[-1]                  
        imputation_strategy = imputation_method
        scaling_method = scaling_method

        # Feature-importance ranking is written once in evaluate_on_train.

        # Build test_result dictionary conditionally based on problem type
        test_result = {
            "Classifier": clf_name,
            "Cleaning Method": self.cleaning_method,
            **classification_result_fs_dr_fields(feature_selection, dimensionality_reduction),
            "Imputation Algorithm": imputation_strategy,             
            "Scaling Method": scaling_method,                 
            "Accuracy Test": test_accuracy,
            "Balanced Accuracy Test": test_balanced_accuracy,
            "Log Loss Test": test_log_loss,
            "Brier Score Test": test_brier,
            "ECE Test": test_ece,
            "Calibration Prob Mean Test": test_calibration_prob,
            "Calibration Prob True Test": test_calibration_true,
            "Decision Curve Test": test_dca,
            "MCC Test": test_mcc,
            "Cohen's Kappa Test": test_kappa,
            "Best parameters Test": best_params_test,
            "ROC-AUC Test": auc_roc_test,
            "Confusion_matrix Test": cm_test.tolist(),
            "Problem Type": self.problem_type,
        }
        test_result.update(self._class_label_result_fields())
        test_result.update(self._decision_threshold_result_fields())
        
        # Add binary-specific or multi-class specific fields
        if self.problem_type == 'binary':
            test_result.update({
                "Precision Values Test": precision_test.tolist() if precision_test is not None else None,
                "Recall Values Test": recall_test.tolist() if recall_test is not None else None,
                "F1-score Values Test": f1_curve_test.tolist() if f1_curve_test is not None else None,
                "Precision Test": precision_hard_test,
                "Recall Test": recall_hard_test,
                "F1-score Test": f1_hard_test,
                "TPR Test": tpr_test.tolist() if tpr_test is not None else None,  # True Positive Rate values
                "FPR Test": fpr_test.tolist() if fpr_test is not None else None,  # False Positive Rate values
                "Thresholds FPR_TPR Test": thresholds_fpr_tpr_test.tolist() if thresholds_fpr_tpr_test is not None else None,
                "Thresholds Precision Recall Test": thresholds_pr_test.tolist() if thresholds_pr_test is not None else None,
                "True Positive Test": TP,
                "True Negative Test": TN,
                "False Positive Test": FP,
                "False Negative Test": FN,
                "Specificity Test": specificity_test,
                "NPV Test": npv_test,
            })
        else:
            # Multi-class specific fields - use helper method
            test_result.update(
                self._get_multiclass_result_dict(
                    precision_per_class, recall_per_class, f1_per_class,
                    fpr_test_ovr, tpr_test_ovr, auc_test_ovr,
                    suffix="Test",
                    precision_ovr=precision_test_ovr,
                    recall_ovr=recall_test_ovr,
                    ap_ovr=ap_test_ovr,
                    auc_ovo=auc_ovo_test,
                    auc_micro=auc_micro_test,
                )
            )

        self._attach_bootstrap_ci_columns(
            test_result,
            self.y_test,
            y_pred_test,
            y_proba_full_test,
            'Test',
            random_state=1,
        )

        test_results_dict = {
            k: v for k, v in test_result.items()
            if k not in self._csv_export_exclude_keys('Test')
        }

        # Preserve TPR/FPR structure for plotting (even if None for multi-class)
        roc_test_data = (fpr_test, tpr_test, auc_roc_test)
        pr_test_data = (precision_test, recall_test)

        gains_test_data = (self.y_test, y_pred_proba_test) if self.problem_type == 'binary' else None
        calibration_extra_test = {
            'ci_lower': test_calibration_ci_lower,
            'ci_upper': test_calibration_ci_upper,
            'lowess_x': test_calibration_lowess_x,
            'lowess_y': test_calibration_lowess_y,
            'conf': test_calibration_conf.tolist() if test_calibration_conf is not None else None,
            'obs': test_calibration_obs.tolist() if test_calibration_obs is not None else None,
        }
        return (
            test_results_dict,
            test_result,
            roc_test_data,
            pr_test_data,
            cm_test,
            selected_features_by_values_test,
            gains_test_data,
            optimal_thresh_index_test,
            y_proba_full_test,
            calibration_extra_test,
        )

    def evaluate_on_external(self, search_algorithm, feature_selection, output_folder, clf_name, scaling_method, imputation_method, export_stem='', dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE):
        """Apply the trained pipeline to external data and calculate comprehensive metrics like train/test evaluations."""
        clf = f'{clf_name} {feature_selection} {dimensionality_reduction} {scaling_method} {imputation_method}'
        if self.X_external is None or self.external_folder is None:
            print(f"[EXTERNAL] Skipping external evaluation - no external data or folder")
            return None, None, None, None, None, None, None, None, None, None
        
        # Align external features to training feature columns before passing to the pipeline.
        # Extra columns in the external data are dropped; missing columns are padded with NaN
        # (the imputation step inside the pipeline will fill them).
        train_feature_cols = list(self.X_train.columns)
        X_ext_for_predict = self.X_external.reindex(columns=train_feature_cols)
        _missing_cols = [c for c in train_feature_cols if c not in self.X_external.columns]
        _extra_cols   = [c for c in self.X_external.columns if c not in train_feature_cols]
        if _missing_cols:
            print(f"[EXTERNAL] {len(_missing_cols)} training feature(s) missing from external data - padded with NaN: {_missing_cols}")
        if _extra_cols:
            print(f"[EXTERNAL] {len(_extra_cols)} extra column(s) in external data not in training set - dropped: {_extra_cols}")

        # One impute for selected-feature CSV + continue scale/FS/clf for metrics
        imputed_df_ext = impute_feature_frame(
            search_algorithm, X_ext_for_predict, train_feature_cols,
        )
        y_pred_external, y_proba_full_external = predict_labels_and_proba_from_imputed(
            search_algorithm, imputed_df_ext,
        )
        y_pred_external = self._apply_binary_hard_labels(
            y_pred_external,
            y_proba_full_external,
            freeze_from_train=True,
            estimator=search_algorithm,
        )
        
        # Determine probability score for saving (works for both binary and multi-class)
        if self.problem_type == 'binary':
            y_score_external = y_proba_full_external[:, 1]  # Positive class probability
        else:
            y_score_external = np.max(y_proba_full_external, axis=1)  # Max probability for multi-class
        
        # Calculate metrics only if we have true labels
        if self.y_external is not None:
            cm_external = confusion_matrix(self.y_external, y_pred_external, labels=self.class_names)
            external_accuracy = accuracy_score(self.y_external, y_pred_external)
            external_balanced_accuracy = balanced_accuracy_score(self.y_external, y_pred_external)
            external_log_loss = log_loss(self.y_external, y_proba_full_external, labels=self.class_names)
            external_brier = self._brier_score_for_split(self.y_external, y_proba_full_external)
            n_cal_bins = self._calibration_n_bins()
            external_ece = self._ece_for_split(
                self.y_external, y_proba_full_external, n_bins=n_cal_bins,
            )
            (
                external_calibration_prob, external_calibration_true,
                external_calibration_ci_lower, external_calibration_ci_upper,
            ) = (
                self._calibration_curve_points_for_split(
                    self.y_external, y_proba_full_external, n_bins=n_cal_bins,
                )
            )
            external_calibration_lowess_x, external_calibration_lowess_y = (
                self._calibration_lowess_curve(self.y_external, y_proba_full_external)
            )
            external_calibration_conf, external_calibration_obs = (
                self._calibration_scores_and_outcomes(self.y_external, y_proba_full_external)
            )
            external_dca = self._decision_curve_points_for_split(
                self.y_external, y_proba_full_external,
            )
            external_mcc = matthews_corrcoef(self.y_external, y_pred_external)
            external_kappa = cohen_kappa_score(self.y_external, y_pred_external)
            
            # Binary vs Multi-class handling
            if self.problem_type == 'binary':
                # Binary classification - use positive class probability
                pos_label = self._binary_positive_label()
                y_pred_proba_external = y_proba_full_external[:, 1]
                fpr_external, tpr_external, thresholds_fpr_tpr_external = roc_curve_with_operating_point(
                    self.y_external, y_pred_proba_external, pos_label=pos_label,
                    p_t=getattr(self, '_combo_decision_threshold', None),
                )
                auc_roc_external = guarded_roc_auc(self.y_external, y_proba_full_external, self.class_names, 'binary')
                
                precision_external, recall_external, thresholds_pr_external = precision_recall_curve(
                    self.y_external, y_pred_proba_external, pos_label=pos_label,
                )
                f1_curve_external = self._pr_curve_f1_values(precision_external, recall_external)
                precision_hard_external, recall_hard_external, f1_hard_external = self._binary_hard_label_prf(
                    self.y_external, y_pred_external,
                )
                
                # Binary confusion matrix values (same cut as Precision / Recall / Accuracy)
                TN, FP, FN, TP = cm_external.ravel()
                specificity_external = specificity_from_confusion_counts(TN, FP)
                npv_external = npv_from_confusion_counts(TN, FN)

                # Mark frozen Train p_t on this split's ROC (not this split's own Youden).
                optimal_thresh_index_external = self._roc_marker_index_for_frozen_pt(
                    thresholds_fpr_tpr_external, tpr_external, fpr_external,
                )

                # For saving probability score (use positive class probability for binary)
                y_score_external = y_pred_proba_external
            else:
                # Multi-class classification
                y_pred_proba_external = None  # Not used for multi-class ROC (single array)
                fpr_external = None  # Single array not applicable for multi-class
                tpr_external = None  # Single array not applicable for multi-class
                thresholds_fpr_tpr_external = None
                
                # Multi-class ROC-AUC (one-vs-rest macro average)
                auc_roc_external = guarded_roc_auc(self.y_external, y_proba_full_external, self.class_names, 'multiclass')
                auc_ovo_external, auc_micro_external = self._multiclass_roc_auc_ovo_micro(
                    self.y_external, y_proba_full_external,
                )
                
                # Calculate one-vs-rest ROC curves for each class (for visualization)
                fpr_external_ovr, tpr_external_ovr, auc_external_ovr = self._calculate_multiclass_roc_ovr(
                    self.y_external, y_proba_full_external
                )
                precision_external_ovr, recall_external_ovr, ap_external_ovr = (
                    self._calculate_multiclass_pr_ovr(self.y_external, y_proba_full_external)
                )
                
                # Hard-label per-class metrics (macro averages stored as Precision/Recall/F1)
                precision_external = None
                recall_external = None
                thresholds_pr_external = None
                f1_curve_external = None
                
                # Binary-specific metrics set to None for multi-class
                TN, FP, FN, TP = None, None, None, None
                optimal_thresh_index_external = None
                specificity_external = None
                npv_external = None
                precision_hard_external = recall_hard_external = f1_hard_external = None
                
                # Per-class metrics for multi-class
                precision_per_class, recall_per_class, f1_per_class = self._calculate_multiclass_metrics(
                    self.y_external, y_pred_external
                )
            
            external_result = {
                "Classifier": clf_name,
                "Cleaning Method": self.cleaning_method,
                **classification_result_fs_dr_fields(feature_selection, dimensionality_reduction),
                "Imputation Algorithm": imputation_method,
                "Scaling Method": scaling_method,
                "Accuracy External": external_accuracy,
                "Balanced Accuracy External": external_balanced_accuracy,
                "Log Loss External": external_log_loss,
                "Brier Score External": external_brier,
                "ECE External": external_ece,
                "Calibration Prob Mean External": external_calibration_prob,
                "Calibration Prob True External": external_calibration_true,
                "Decision Curve External": external_dca,
                "MCC External": external_mcc,
                "Cohen's Kappa External": external_kappa,
                "Best parameters External": search_algorithm.best_params_,
                "ROC-AUC External": auc_roc_external,
                "Confusion_matrix External": cm_external.tolist(),
            }
            external_result.update(self._class_label_result_fields())
            external_result.update(self._decision_threshold_result_fields())
            
            # Add binary-specific fields
            if self.problem_type == 'binary':
                external_result.update({
                    "Precision Values External": precision_external.tolist(),
                    "Recall Values External": recall_external.tolist(),
                    "F1-score Values External": f1_curve_external.tolist(),
                    "Precision External": precision_hard_external,
                    "Recall External": recall_hard_external,
                    "F1-score External": f1_hard_external,
                    "TPR External": tpr_external.tolist() if tpr_external is not None else None,  # True Positive Rate values
                    "FPR External": fpr_external.tolist() if fpr_external is not None else None,  # False Positive Rate values
                    "Thresholds FPR_TPR External": thresholds_fpr_tpr_external.tolist(),
                    "Thresholds Precision Recall External": thresholds_pr_external.tolist(),
                    "True Positive External": TP,
                    "True Negative External": TN,
                    "False Positive External": FP,
                    "False Negative External": FN,
                    "Specificity External": specificity_external,
                    "NPV External": npv_external,
                })
            else:
                # Multi-class specific fields - use helper method
                external_result.update(
                    self._get_multiclass_result_dict(
                        precision_per_class, recall_per_class, f1_per_class,
                        fpr_external_ovr, tpr_external_ovr, auc_external_ovr,
                        suffix="External",
                        precision_ovr=precision_external_ovr,
                        recall_ovr=recall_external_ovr,
                        ap_ovr=ap_external_ovr,
                        auc_ovo=auc_ovo_external,
                        auc_micro=auc_micro_external,
                    )
                )

            self._attach_bootstrap_ci_columns(
                external_result,
                self.y_external,
                y_pred_external,
                y_proba_full_external,
                'External',
                random_state=2,
            )
            
            # Create simplified results dictionary for CSV export
            external_results_dict = {
                k: v for k, v in external_result.items()
                if k not in self._csv_export_exclude_keys('External')
            }
            
            # Prepare data for plotting - preserve TPR/FPR structure (even if None for multi-class)
            roc_external_data = (fpr_external, tpr_external, auc_roc_external)
            pr_external_data = (precision_external, recall_external)
            
        else:
            # If no true labels, create minimal results
            external_result = {
                "Classifier": clf_name,
                "Cleaning Method": self.cleaning_method,
                **classification_result_fs_dr_fields(feature_selection, dimensionality_reduction),
                "Imputation Algorithm": imputation_method,
                "Scaling Method": scaling_method,
                "Note": "No true labels available for external data - only predictions generated"
            }
            external_results_dict = external_result.copy()
            roc_external_data = None
            pr_external_data = None
            cm_external = None
            optimal_thresh_index_external = None
            y_pred_proba_external = (
                y_proba_full_external[:, 1] if self.problem_type == 'binary' else None
            )
        
        # Save selected features from the same imputed matrix (no second impute/scale).
        selected_values_ext, selected_cols = build_selected_features_export(
            search_algorithm,
            imputed_df_ext,
            sample_ids=getattr(self, 'sample_id_external', None),
            prediction=y_pred_external,
            prediction_probability=y_score_external,
        )
        if self.y_external is not None:
            # Positional: y_external may keep index gaps from dropped rows.
            true_values = np.asarray(self.y_external).ravel()
            if len(true_values) != len(selected_values_ext):
                raise ValueError(
                    f'true_label length {len(true_values)} does not match '
                    f'external export rows {len(selected_values_ext)}'
                )
            selected_values_ext['true_label'] = true_values

        # Save with same naming scheme as test
        filename = f"{export_stem} selected features external.csv"
        path = os.path.join(output_folder, filename)
        selected_values_ext.to_csv(path, index=False)
        
        # Feature-importance ranking is written once in evaluate_on_train.
        
        print(f"[EXTERNAL] External evaluation completed for {clf}")
        gains_external_data = (self.y_external, y_pred_proba_external) if self.problem_type == 'binary' else None
        proba_full_external = y_proba_full_external if self.y_external is not None else None
        calibration_extra_external = {
            'ci_lower': external_calibration_ci_lower,
            'ci_upper': external_calibration_ci_upper,
            'lowess_x': external_calibration_lowess_x,
            'lowess_y': external_calibration_lowess_y,
            'conf': external_calibration_conf.tolist() if external_calibration_conf is not None else None,
            'obs': external_calibration_obs.tolist() if external_calibration_obs is not None else None,
        } if self.y_external is not None else None
        return (
            external_results_dict,
            external_result,
            roc_external_data,
            pr_external_data,
            cm_external,
            selected_values_ext,
            gains_external_data,
            optimal_thresh_index_external,
            proba_full_external,
            calibration_extra_external,
        )


    def save_result_to_json(self, clf_name, output_folder, feature_selection, scaling_method, impute_method, impute_strategy, train_result, test_result, external_result=None, dimensionality_reduction=FEATURE_PIPELINE_METHOD_NONE):
        pipeline_row = pipeline_row_from_search_combo(
            'classification',
            clf_name,
            feature_selection,
            scaling_method,
            impute_method,
            impute_strategy,
            cleaning_method=self.cleaning_method,
            dimensionality_reduction=dimensionality_reduction,
        )
        export_stem = safe_pipeline_filename_stem(pipeline_row, 'classification')
        filename = os.path.join(output_folder, f"{export_stem}_results.json")
        
        # Combo identity only; full catalogs live in classification_run_config.json.
        specific_config = {
            'classifier': clf_name,
            'feature_selection': feature_selection,
            'dimensionality_reduction': dimensionality_reduction,
            'feature_pipeline': format_feature_pipeline(
                feature_selection, {}, dimensionality_reduction, {},
            ),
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
        config_summary = {
            'specific_combination': specific_config,
            'run_config_file': CLASSIFICATION_RUN_CONFIG_FILENAME,
        }
        
        keys_to_exclude_train = ["True Positive Train", "True Negative Train", "False Positive Train", "False Negative Train", "Best parameters Train"]
        train_test_dict = {
            key: value for key, value in train_result.items()
            if key not in keys_to_exclude_train and not is_results_curve_array_key(key)
        }
        keys_to_exclude_test = ["True Positive Test", "True Negative Test", "False Positive Test", "False Negative Test", "Best parameters Test"]
        test_test_dict = None
        if test_result:
            test_test_dict = {
                key: value for key, value in test_result.items()
                if key not in keys_to_exclude_test and not is_results_curve_array_key(key)
            }
        
        # Prepare external results if available
        external_test_dict = None
        if external_result is not None:
            keys_to_exclude_external = ["True Positive External", "True Negative External", "False Positive External", "False Negative External", "Best parameters External"]
            external_test_dict = {
                key: value for key, value in external_result.items()
                if key not in keys_to_exclude_external and not is_results_curve_array_key(key)
            }
        
        combined_results = {
            'configuration': config_summary,
            'training_results': train_test_dict,
            'testing_results': test_test_dict,
            'train_on_all_data': bool(getattr(self, 'train_on_all_data', False)),
        }
        
        # Add external results if available
        if external_test_dict is not None:
            combined_results['external_results'] = external_test_dict
        
        with open(filename, "w") as json_file:
            from shared.results.results_format import to_json_serializable
            json.dump(to_json_serializable(combined_results), json_file, indent=4)
        
        print(f"[JSON] Saved results for {clf_name} + {feature_selection} + {scaling_method} + {impute_method}_{impute_strategy}")

    """Save the final results in a .csv file and plot outputs in different heatmap plots"""
    def merge_and_save_to_csv(self):
        common_keys = [
            'Classifier', 'Cleaning Method', 'Feature Selection',
            'Dimensionality Reduction', 'Feature Pipeline',
            'Imputation Algorithm', 'Scaling Method',
        ]
        from shared.search.combo_results_store import dataframe_from_combo_results, write_final_results_csv

        disk_df = dataframe_from_combo_results(self.output_folder)
        memory_df = None
        if self.train_results_csv_list:
            train_df = pd.DataFrame(self.train_results_csv_list)
            if not train_df.empty:
                if 'Accuracy Train' not in train_df.columns:
                    print("[WARNING] 'Accuracy Train' column not found in train results!")
                memory_df = train_df
                if self.test_results_csv_list:
                    test_df = pd.DataFrame(self.test_results_csv_list)
                    if not test_df.empty:
                        if 'Accuracy Test' not in test_df.columns:
                            print("[WARNING] 'Accuracy Test' column not found in test results!")
                        test_df = self._drop_shared_result_columns(test_df, keep_in=memory_df)
                        memory_df = pd.merge(
                            memory_df, test_df, on=common_keys, suffixes=('_train', '_test'),
                        )
                if self.external_results_csv_list:
                    external_df = pd.DataFrame(self.external_results_csv_list)
                    external_df = self._drop_shared_result_columns(external_df, keep_in=memory_df)
                    memory_df = pd.merge(
                        memory_df, external_df, on=common_keys,
                        suffixes=('', '_external'), how='left',
                    )
                memory_df = memory_df.drop_duplicates(subset=common_keys)

        if disk_df is not None and not disk_df.empty and memory_df is not None and not memory_df.empty:
            # Union: keep combos that finished in memory even if JSON write failed.
            print(
                f"[CSV SAVE] Merging {len(disk_df)} combo_results JSON row(s) with "
                f"{len(memory_df)} in-memory row(s)"
            )
            combined_df = pd.concat([disk_df, memory_df], ignore_index=True, sort=False)
            combined_df = combined_df.drop_duplicates(subset=list(common_keys), keep='last')
        elif disk_df is not None and not disk_df.empty:
            print(
                f"[CSV SAVE] Rebuilding Final_Results.csv from "
                f"{len(disk_df)} durable combo_results JSON file(s)"
            )
            combined_df = disk_df.drop_duplicates(subset=list(common_keys))
        elif memory_df is not None and not memory_df.empty:
            combined_df = memory_df
        else:
            print("[CSV SAVE WARNING] No combination results available to write Final_Results.csv")
            return

        if 'Accuracy Train' not in combined_df.columns:
            print("[WARNING] 'Accuracy Train' column not found in merged DataFrame!")
        if self.has_internal_test_split and 'Accuracy Test' not in combined_df.columns:
            print("[WARNING] 'Accuracy Test' column not found in merged DataFrame!")
        if self.train_on_all_data and 'Accuracy External' not in combined_df.columns:
            print("[WARNING] 'Accuracy External' column not found in merged DataFrame!")

        try:
            from shared.results.results_format import add_best_parameters_column, drop_run_time_breakdown_columns, coalesce_run_time_column
            combined_df = add_best_parameters_column(combined_df)
            combined_df = drop_run_time_breakdown_columns(combined_df)
            combined_df = coalesce_run_time_column(combined_df)
        except ImportError:
            pass

        try:
            from .classification_imbalance import imbalance_run_metadata_columns
            meta = imbalance_run_metadata_columns(
                imbalance_mode=self.imbalance_mode,
                imbalance_handling_active=self.imbalance_handling_active,
                search_scoring=self.search_scoring,
                effective_cv_method=self.cv_method,
                balance_strategy=self.balance_strategy,
                class_balance_report=self.class_balance_report,
            )
            for col, val in meta.items():
                combined_df[col] = val
        except ImportError:
            pass

        # Final safety net: drop any curve/threshold array columns that slipped through
        heavy_cols = [
            col for col in combined_df.columns
            if is_results_curve_array_key(str(col))
        ]
        if heavy_cols:
            print(f"[CSV SAVE] Dropping curve-array columns from Final_Results.csv: {heavy_cols}")
            combined_df = combined_df.drop(columns=heavy_cols)

        from shared.search.search_progress import report_search_post_combo_stage
        report_search_post_combo_stage(
            self.output_folder,
            'Writing Final_Results.csv',
            detail='Merging combination metrics into Final_Results.csv…',
            force_percent=92,
        )
        filepath = write_final_results_csv(combined_df, self.output_folder)
        from shared.search.combo_results_store import combo_results_count
        print(
            f"[CSV SAVE] Final_Results rows={len(combined_df)}; "
            f"combo_results JSON files={combo_results_count(self.output_folder)}; "
            f"in-memory combos={len(self.train_results_csv_list)}"
        )

        # Print confirmation that accuracy columns are saved
        if self.has_internal_test_split:
            if (
                'Accuracy Train' in combined_df.columns
                and 'Accuracy Test' in combined_df.columns
            ):
                print(
                    "[CSV SAVE] Successfully saved Final_Results.csv with "
                    "Accuracy Train and Accuracy Test columns"
                )
            else:
                print(
                    "[CSV SAVE WARNING] Some accuracy columns may be missing "
                    "in Final_Results.csv"
                )
        elif (
            'Accuracy Train' in combined_df.columns
            and 'Accuracy External' in combined_df.columns
        ):
            print(
                "[CSV SAVE] Successfully saved Final_Results.csv with "
                "Accuracy Train and Accuracy External columns "
                "(no internal Test split)"
            )
        else:
            print(
                "[CSV SAVE WARNING] Some accuracy columns may be missing "
                "in Final_Results.csv"
            )
        print(
            "[CSV SAVE] Curve arrays (ROC/PR/CM/thresholds) are stored in plot-cache NPZ, "
            "not Final_Results.csv"
        )

        """Plots the results in different heatmap plots (conditional based on user selection)"""
        if self.should_generate_plot('Heatmaps of Results'):
            report_search_post_combo_stage(
                self.output_folder,
                'Writing summary heatmaps',
                detail='Final_Results.csv is ready; generating metric heatmaps…',
                force_percent=93,
            )
            if self.has_internal_test_split:
                metrics_to_plot = [
                    'Accuracy Test', 'Recall Test', 'Specificity Test',
                    'NPV Test', 'ROC-AUC Test',
                ]
            else:
                metrics_to_plot = [
                    'Accuracy External', 'Recall External', 'Specificity External',
                    'NPV External', 'ROC-AUC External',
                ]
            if self.has_internal_test_split and self.external_results_csv_list:
                metrics_to_plot.extend([
                    'Accuracy External', 'Recall External', 'Specificity External',
                    'NPV External', 'ROC-AUC External',
                ])
            
            for metric in metrics_to_plot:
                try:
                    # Check if metric exists in the dataframe
                    if metric in combined_df.columns:
                        heatmap_path = Plotting.heatmap_of_results_each_metric(combined_df, metric, self.output_folder)
                        if heatmap_path:
                            print(f"Heatmap for {metric} saved: {heatmap_path}")
                        else:
                            print(f"Warning: Failed to create heatmap for {metric}")
                    else:
                        print(f"Metric {metric} not found in results - skipping heatmap")
                except Exception as e:
                    print(f"Error creating heatmap for {metric}: {e}")
        else:
            print(
                "[PLOTS] Heatmaps skipped at search time "
                "(Visualization rebuilds them from Final_Results.csv)"
            )

        # Save external results CSV if external data was evaluated
        if self.external_results_csv_list:
            self.save_external_results_csv()
            
            # Generate external heatmaps if external data was evaluated
            self.generate_external_heatmaps()

        report_search_post_combo_stage(
            self.output_folder,
            'Shutting down search workers',
            detail='Releasing parallel workers so the procedure can finish…',
            force_percent=94,
        )
        shutdown_parallel_workers(kill=True)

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

    """Generate external heatmaps in the external folder"""
    def generate_external_heatmaps(self):
        """Generate heatmaps for external evaluation results"""
        try:
            external_df = pd.DataFrame(self.external_results_csv_list)
            external_folder = os.path.join(self.output_folder, 'external_folder')
            
            if self.should_generate_plot('Heatmaps of Results'):
                # External metrics to plot
                external_metrics = ['Accuracy External', 'Recall External', 'Specificity External', 'NPV External', 'ROC-AUC External']
                
                for metric in external_metrics:
                    try:
                        # Check if metric exists in the dataframe
                        if metric in external_df.columns:
                            heatmap_path = Plotting.heatmap_of_results_each_metric(external_df, metric, external_folder)
                            if heatmap_path:
                                print(f"[EXTERNAL] External heatmap for {metric} saved: {heatmap_path}")
                            else:
                                print(f"[EXTERNAL] Warning: Failed to create external heatmap for {metric}")
                        else:
                            print(f"[EXTERNAL] Metric {metric} not found in external results - skipping heatmap")
                    except Exception as e:
                        print(f"[EXTERNAL] Error creating external heatmap for {metric}: {e}")
            else:
                print("[EXTERNAL] External heatmaps skipped based on user selection")
                
        except Exception as e:
            print(f"[EXTERNAL] Error generating external heatmaps: {e}")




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


class _ClassificationBootstrapProxy(SearchMethod):
    """Lightweight picklable stand-in for parallel bootstrap metric draws.

    Reuses ``SearchMethod._scalar_metrics_for_split`` unchanged but carries only
    the state it reads (``class_names``, ``problem_type``, ``n_classes``, a
    precomputed calibration bin count), not fitted models or frames, so each
    task stays cheap to pickle under a process-based backend.
    """

    def __init__(self, class_names, problem_type, n_classes, n_bins):
        self.class_names = class_names
        self.problem_type = problem_type
        self.n_classes = n_classes
        self._cached_n_bins = n_bins

    def _calibration_n_bins(self) -> int:
        return self._cached_n_bins


def _classification_bootstrap_draw(proxy, y_true, y_pred, y_proba, idx):
    """One resample's metrics, or None on failure. Module-level for Parallel."""
    try:
        return proxy._scalar_metrics_for_split(y_true[idx], y_pred[idx], y_proba[idx])
    except Exception:
        return None


""" A pipeline to have different classifiers and feature selection and imputatation and scaling algorithms"""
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

        Transitional routing: callers may still pass PCA/ICA/Kernel PCA/LDA as
        ``feature_selection``. Those are moved to the DR step when DR is None.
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
            fs_method in CLASSIFICATION_DIM_REDUCTION_METHODS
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

        if fs_method not in CLASSIFICATION_FEATURE_SELECTION_METHODS:
            raise ValueError(
                f'Feature selection method {fs_method!r} is not allowed for Classification. '
                f'Use one of: {list(CLASSIFICATION_FEATURE_SELECTION_METHODS)}'
            )
        if dr_method not in CLASSIFICATION_DIM_REDUCTION_METHODS:
            raise ValueError(
                f'Dimensionality reduction method {dr_method!r} is not allowed for Classification. '
                f'Use one of: {list(CLASSIFICATION_DIM_REDUCTION_METHODS)}'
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
        classifier,
        n_features,
        *,
        balance_strategy=BALANCE_STRATEGY_NONE,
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
                    task_type='classification',
                    **fs_kwargs,
                ),
            ),
            (
                'dimensionality_reduction',
                FeatureSelector(
                    method=dr_method,
                    n_features=dr_n,
                    task_type='classification',
                    **dr_kwargs,
                ),
            ),
        ]

        strategy = normalize_balance_strategy(balance_strategy)
        use_smote = strategy == BALANCE_STRATEGY_SMOTE
        if use_smote or needs_outlier_sampler:
            try:
                from imblearn.pipeline import Pipeline as ImbPipeline
            except ImportError as exc:
                raise ImportError(
                    "Outlier row sampling / SMOTE requires imbalanced-learn. "
                    "Install it with: pip install imbalanced-learn",
                ) from exc
            if use_smote:
                from imblearn.over_sampling import SMOTE
                steps.append(('sampler', SMOTE(random_state=SEED)))
            steps.append(("classifier", classifier))
            return ImbPipeline(steps=steps, memory=memory)

        steps.append(("classifier", classifier))
        pipeline = Pipeline(steps=steps, memory=memory)
        return pipeline

def run_classification_search(output_folder, imputation_methods, scaling_methods, feature_selection_algorithms, classifiers_to_use, search_method='RandomSearchCV', train_pct=80, test_pct=20, selected_plots=None, cleaning_method=None, cleaning_detail=None, cleaning_feature_level_method=None, cleaning_run_kwargs=None, target_column='class', cv_splits=5, cv_method='ShuffleSplit', external_test_path=None, correlation_analysis=False, correlation_method='pearson', correlation_threshold=0.99, problem_type=None, imbalance_mode=IMBALANCE_MODE_AUTO, balance_strategy=BALANCE_STRATEGY_NONE, search_budget_profile=None, random_search_n_iter=None, n_jobs_outer=None, n_jobs_inner=None, n_jobs_outer_ram_cap=None, cpu_budget=None, blas_threads=None, adaptive_throttle_enabled=True, ram_percent=None, cpu_percent=None, decision_threshold_mode=None, decision_threshold_manual=None, bootstrap_ci=False, bootstrap_iterations=DEFAULT_BOOTSTRAP_ITERATIONS, train_on_all_data=False, dimensionality_reduction_algorithms=None):
    logging.basicConfig(level=logging.INFO)
    search = SearchMethod(
        output_folder=output_folder,
        imputation_methods=imputation_methods,
        scaling_methods=scaling_methods,
        feature_selection_algorithms=feature_selection_algorithms,
        classifiers_to_use=classifiers_to_use,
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
        problem_type=problem_type,
        imbalance_mode=imbalance_mode,
        balance_strategy=balance_strategy,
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
        decision_threshold_mode=decision_threshold_mode,
        decision_threshold_manual=decision_threshold_manual,
        bootstrap_ci=bootstrap_ci,
        bootstrap_iterations=bootstrap_iterations,
        train_on_all_data=train_on_all_data,
        dimensionality_reduction_algorithms=dimensionality_reduction_algorithms,
    )
    search.merge_and_save_to_csv()


