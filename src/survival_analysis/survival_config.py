# -*- coding: utf-8 -*-
"""
Shared constants for the Survival Analysis pipeline.

Model catalog aligns with the Master Survival Analysis Matrix (traditional,
parametric, and ML time-to-event models).
"""
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union

from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_METHOD_RANDOM,
    normalize_search_method,
    CV_METHOD_SHUFFLE_SPLIT,
    CV_METHOD_K_FOLD,
    CV_METHOD_STRATIFIED_K_FOLD,
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_BALANCED,
    SEARCH_BUDGET_THOROUGH,
    DEFAULT_SEARCH_BUDGET_PROFILE,
    normalize_search_budget_profile,
    recommended_cv_splits_for_search_budget,
)
from shared.results.bootstrap_ci import DEFAULT_BOOTSTRAP_ITERATIONS
from shared.app.random_seed import SEED

# Event column convention: 1 = event observed, 0 = right-censored
DEFAULT_EVENT_POSITIVE = 1

# Shared seed for train/test split, CV shuffle, RandomizedSearchCV draws, and
# stochastic estimators (RSF / EST / SSVM). Keeps Random Search reproducible.
# Kept as its own name (rather than importing SEED directly at every call
# site) since it was already the established import across this pipeline;
# derives from the single project-wide SEED in shared.app.random_seed.
SURVIVAL_RANDOM_STATE: int = SEED

# Warn when train/test or CV folds have fewer observed events than this threshold.
MIN_EVENTS_PER_SPLIT_WARNING = 5

# Recommend Stratified K Fold when train events are scarce (does not auto-change CV).
CV_STRATIFIED_RECOMMEND_MAX_EVENTS: int = 30
CV_STRATIFIED_RECOMMEND_MAX_EVENT_RATE: float = 0.15
CV_POLICY_NOTES_COLUMN = 'CV policy notes'
FS_NOTES_COLUMN = 'FS notes'

CV_STRATIFIED_RECOMMEND_NOTE = (
    'Recommendation: use Stratified K Fold so event vs censor balance is more stable '
    'across CV folds when events are scarce. You can keep Shuffle Split / K-Fold if preferred.'
)

# File Selection naming hints (Survival auto-detect + coding inference only).
# Classification / Regression label detection does NOT use these lists.
# Feature selection during search uses File Selection roles (or renamed
# duration/event from build_survival_y_frame), not these hints.

# Columns where value 1 typically means the event was observed.
EVENT_POSITIVE_NAME_HINTS: Tuple[str, ...] = (
    'event', 'status', 'death', 'died', 'dead', 'deceased', 'mortality',
    'failure', 'fail', 'failed', 'delta', 'observed', 'outcome',
    'recur', 'recurrence', 'relapse', 'progress', 'progressed', 'progression',
    'vital', 'vital_status', 'event_occurred', 'reached_event', 'event_status',
    'os_status', 'pfs_status', 'dfs_status', 'rfs_status', 'efs_status',
    'endpoint', 'end_point', 'died_flag', 'death_flag', 'event_flag',
)

# Columns where value 1 typically means censored (invert coding: event_positive=0).
CENSOR_NAME_HINTS: Tuple[str, ...] = (
    'censor', 'censored', 'censorship', 'censoring', 'iscensored', 'is_censored',
    'censor_flag', 'censored_flag',
)

# Duration / follow-up / time-to-event column name hints.
TIME_NAME_HINTS: Tuple[str, ...] = (
    'time', 'duration', 'survival', 'survtime', 'surv_time', 'survival_time',
    'overall_survival', 'followup', 'follow_up', 'follow-up', 'futime',
    'os', 'pfs', 'dfs', 'rfs', 'efs', 'ttf', 'tte', 'tt',
    'days', 'months', 'years', 'weeks', 'week',
    'timeto', 'time_to', 'time_to_event', 't_event', 'time_event',
    'tstart', 'tstop', 'start_time', 'stop_time', 'obs_time', 'observ_time',
    'os_time', 'pfs_time', 'dfs_time', 'rfs_time', 'efs_time',
    'survival_days', 'survival_months', 'survival_years',
)

# Section headers on the Survival Models step (GUI)
SURVIVAL_GUI_SECTION_ORDER: Tuple[str, ...] = (
    'Non-Parametric',
    'Semi-Parametric',
    'Parametric',
    'ML-Based',
    'DL-Based',
)

# Display order in GUI / results (matches reference matrix)
SURVIVAL_MODEL_DISPLAY_ORDER: Tuple[str, ...] = (
    'Kaplan-Meier',
    'Nelson-Aalen',
    'Cox Proportional Hazards',
    'Weibull AFT',
    'Log-Normal AFT',
    'Log-Logistic AFT',
    'Random Survival Forest (RSF)',
    'Extra Survival Trees',
    'Survival Gradient Boosting Machine (SGBM)',
    'Survival Support Vector Machine (SSVM)',
    'DeepSurv',
)

# Metadata per model (type, libraries, outputs, interpretability); single source of truth
SURVIVAL_MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    'Kaplan-Meier': {
        'model_type': 'Non-Parametric',
        'libraries': ('lifelines',),
        'core_outputs': (
            'KM survival curve (step function)',
            'Number-at-risk table',
            'Life table',
        ),
        'measurable_metrics': (
            'Median survival (train / test)',
            'Log-rank test p-value (cohort comparison)',
            'Wilcoxon test p-value (cohort comparison)',
            'Tarone-Ware test p-value (cohort comparison)',
        ),
        'interpretability': (
            'None — no input features; cohort baseline only.',
        ),
        'descriptive_only': True,
        'searchable': False,
    },
    'Nelson-Aalen': {
        'model_type': 'Non-Parametric',
        'libraries': ('lifelines',),
        'core_outputs': (
            'Cumulative hazard plot',
            'Hazard table',
        ),
        'measurable_metrics': (
            'Cumulative hazard at last event time (train / test)',
            'Log-rank test statistic (cohort comparison)',
            'Log-rank test p-value (cohort comparison)',
        ),
        'interpretability': (
            'None — no input features or covariates to perturb.',
        ),
        'descriptive_only': True,
        'searchable': False,
    },
    'Cox Proportional Hazards': {
        'model_type': 'Semi-Parametric',
        # Fit backend: lifelines CoxPHFitter. Uno / td-AUC / IBS use scikit-survival when installed.
        'libraries': ('lifelines',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
            'Partial likelihood ratio test (vs null)',
            'AIC (partial)',
            'BIC (partial)',
            'Schoenfeld proportional hazards test (global p-value)',
        ),
        'core_outputs': (
            'Forest plot (hazard ratios & 95% CIs)',
            'Log-log plot (proportional hazards check)',
            'Cox summary table (coefficients, p-values, Wald)',
        ),
        'interpretability': (
            'Intrinsic: hazard ratios exp(β)',
            'Global: PDP, permutation importance (C-index drop)',
            'Local: ICE, Kernel SHAP, LIME',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'Weibull AFT': {
        'model_type': 'Parametric',
        'libraries': ('lifelines',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
            'AIC (parametric)',
            'BIC (parametric)',
        ),
        'core_outputs': (
            'Weibull_Coefficients.json (λ_, ρ_, exp(coef) acceleration factors per pipeline)',
            'AFT QQ / probability / accelerated-timeline plots (train / test / external)',
        ),
        'interpretability': (
            'Intrinsic: acceleration factors exp(β)',
            'Global: PDP, permutation importance',
            'Local: ICE, Kernel SHAP, LIME',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'Log-Normal AFT': {
        'model_type': 'Parametric',
        'libraries': ('lifelines',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
            'AIC (parametric)',
            'BIC (parametric)',
        ),
        'core_outputs': (
            'Log-Normal_Coefficients.json (μ_, σ_, exp(coef) acceleration factors per pipeline)',
            'AFT QQ / probability / accelerated-timeline plots (train / test / external)',
        ),
        'interpretability': (
            'Intrinsic: acceleration factors exp(β)',
            'Global: PDP, permutation importance',
            'Local: ICE, Kernel SHAP, LIME',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'Log-Logistic AFT': {
        'model_type': 'Parametric',
        'libraries': ('lifelines',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
            'AIC (parametric)',
            'BIC (parametric)',
        ),
        'core_outputs': (
            'Log-Logistic_Coefficients.json (α_, β_, exp(coef) acceleration factors per pipeline)',
            'AFT QQ / probability / accelerated-timeline plots (train / test / external)',
        ),
        'interpretability': (
            'Intrinsic: acceleration factors exp(β)',
            'Global: PDP, permutation importance',
            'Local: ICE, Kernel SHAP, LIME',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'Random Survival Forest (RSF)': {
        'model_type': 'ML-Based',
        'libraries': ('scikit-survival',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
        ),
        'core_outputs': (
            'Final_Results.csv metrics (Harrell / Uno C-index, td-AUC, IBS)',
            'Random Survival Forest (RSF)/pkl_files/ fitted pipeline per combo',
            'Selected-features CSV (train/test) for interpretability',
            'Predicted survival curves at 1y–5y horizons (when scikit-survival metrics run)',
            'Optional plots: calibration (train/test), risk-stratified KM (train/test; train-median cut)',
        ),
        'interpretability': (
            'Global: permutation importance, PDP, PFI (C-index)',
            'Local: ICE, Kernel SHAP, LIME on risk score',
            'Risk-score diagnostics in Visualization (histograms, risk vs duration, KM by risk group)',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'Extra Survival Trees': {
        'model_type': 'ML-Based',
        'libraries': ('scikit-survival',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
        ),
        'core_outputs': (
            'Final_Results.csv metrics (Harrell / Uno C-index, td-AUC, IBS)',
            'Extra Survival Trees/pkl_files/ fitted pipeline per combo',
            'Selected-features CSV (train/test)',
            'Optional plots: calibration (train/test), risk-stratified KM (train/test; train-median cut)',
        ),
        'interpretability': (
            'Global: PFI, PDP',
            'Local: ICE, SurvSHAP, Kernel SHAP, SurvivalLIME',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'Survival Gradient Boosting Machine (SGBM)': {
        'model_type': 'ML-Based',
        'libraries': ('scikit-survival',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
        ),
        'core_outputs': (
            'Final_Results.csv metrics (Harrell / Uno C-index, td-AUC, IBS)',
            'Survival Gradient Boosting Machine (SGBM)/pkl_files/ fitted pipeline per combo',
            'Selected-features CSV (train/test)',
            'Predicted survival curves at 1y–5y horizons (when scikit-survival metrics run)',
            'Optional plots: calibration (train/test), risk-stratified KM (train/test; train-median cut)',
        ),
        'interpretability': (
            'Global: permutation importance, PDP, PFI (C-index)',
            'Local: ICE, SurvSHAP, Kernel SHAP, SurvivalLIME on risk scores',
            'Risk-score diagnostics in Visualization (histograms, risk vs duration, KM by risk group)',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'Survival Support Vector Machine (SSVM)': {
        'model_type': 'ML-Based',
        'libraries': ('scikit-survival',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
        ),
        'core_outputs': (
            'Final_Results.csv metrics (Harrell / Uno C-index, td-AUC)',
            'Survival Support Vector Machine (SSVM)/pkl_files/ fitted pipeline per combo',
            'Selected-features CSV (train/test)',
            'Risk scores for ranking and interpretability (no individual S(t) curves)',
            'Optional plots: risk-stratified KM (train/test; train-median cut)',
        ),
        'interpretability': (
            'Global: permutation importance, PDP, PFI (C-index)',
            'Local: ICE, SurvSHAP, Kernel SHAP, SurvivalLIME on risk scores',
            'Risk-score diagnostics in Visualization (histograms, risk vs duration, KM by risk group)',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
    'DeepSurv': {
        'model_type': 'DL-Based',
        'libraries': ('pycox',),
        'measurable_metrics': (
            'Harrell C-index',
            'Uno C-index',
            'Time-dependent AUC (1y–5y)',
            'Integrated Brier Score',
            'Mean Calibration',
            'Calibration Slope',
            'Integrated Calibration Index',
        ),
        'core_outputs': (
            'Predicted individual risk / survival curves',
            'Train (+ validation) loss monitored during fit with early stopping',
        ),
        'interpretability': (
            'Global: PFI, PDP',
            'Local: SurvSHAP, Kernel SHAP, SurvivalLIME',
        ),
        'descriptive_only': False,
        'searchable': True,
    },
}

# Models that need feature matrix X (fitted inside search_survival)
SURVIVAL_MODELS_REQUIRING_FEATURES: FrozenSet[str] = frozenset(
    name for name, meta in SURVIVAL_MODEL_CATALOG.items()
    if meta.get('searchable', False)
)

# Descriptive / baseline: no hyperparameter grid in the full combinatorial loop
SURVIVAL_MODELS_DESCRIPTIVE_ONLY: FrozenSet[str] = frozenset(
    name for name, meta in SURVIVAL_MODEL_CATALOG.items()
    if meta.get('descriptive_only', False)
)

# KM / Nelson-Aalen do not use imputation, scaling, or feature selection.
# Result rows must not inherit the first search combo's method names.
DESCRIPTIVE_UNUSED_PIPELINE_STEP: str = 'N/A (not used)'


def descriptive_pipeline_step_labels() -> Dict[str, str]:
    """Column values for descriptive survival rows in Final_Results.csv."""
    return {
        'Feature Selection': DESCRIPTIVE_UNUSED_PIPELINE_STEP,
        'Dimensionality Reduction': DESCRIPTIVE_UNUSED_PIPELINE_STEP,
        'Imputation Algorithm': DESCRIPTIVE_UNUSED_PIPELINE_STEP,
        'Scaling Method': DESCRIPTIVE_UNUSED_PIPELINE_STEP,
    }


# lifelines accelerated failure time models (parametric)
LIFELINES_AFT_MODEL_NAMES: FrozenSet[str] = frozenset({
    'Weibull AFT',
    'Log-Normal AFT',
    'Log-Logistic AFT',
})

    # Plot labels for search_survival ``should_generate_plot`` (parametric AFT diagnostics)
AFT_DIAGNOSTIC_PLOT_TYPES: Tuple[str, ...] = (
    'AFT QQ Plot',
    'AFT Probability Plot',
    'AFT Accelerated Timeline',
)

# scikit-survival tree models (RSF, Extra Survival Trees)
SKSURV_TREE_MODEL_NAMES: FrozenSet[str] = frozenset({
    'Random Survival Forest (RSF)',
    'Extra Survival Trees',
})

# Forest estimators that pickle a full survival curve at every tree node.
# Saved .pkl files can be hundreds of MB to several GB; warn in the GUI.
LARGE_PKL_SURVIVAL_MODEL_NAMES: FrozenSet[str] = SKSURV_TREE_MODEL_NAMES
LARGE_PKL_SURVIVAL_MODEL_ORDER: Tuple[str, ...] = (
    'Random Survival Forest (RSF)',
    'Extra Survival Trees',
)

LARGE_PKL_SURVIVAL_TOOLTIP_NOTE = (
    'Can write very large .pkl files (hundreds of MB to several GB) because each '
    'tree node stores a full survival curve.'
)


def selected_large_pkl_survival_models(selected_names) -> Tuple[str, ...]:
    """Return selected RSF / Extra Survival Trees names in display order."""
    selected = set(selected_names or ())
    return tuple(
        name for name in LARGE_PKL_SURVIVAL_MODEL_ORDER if name in selected
    )


def _join_survival_model_names(names: Tuple[str, ...]) -> str:
    if not names:
        return ''
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f'{names[0]} and {names[1]}'
    return ', '.join(names[:-1]) + f', and {names[-1]}'


def large_pkl_survival_warning_banner_text(selected_large_names) -> str:
    """Red alarm shown on the Survival Models page when RSF/EST are checked."""
    listed = _join_survival_model_names(tuple(selected_large_names or ()))
    if not listed:
        return ''
    return (
        f'Warning: {listed} can save very large model files '
        '(hundreds of MB to several GB).'
    )

# scikit-survival gradient boosting survival model
SGBM_MODEL_NAME: str = 'Survival Gradient Boosting Machine (SGBM)'
SKSURV_GRADIENT_BOOSTING_MODEL_NAMES: FrozenSet[str] = frozenset({
    SGBM_MODEL_NAME,
})

# scikit-survival linear fast survival SVM (risk scores only; no S(t) curves)
SSVM_MODEL_NAME: str = 'Survival Support Vector Machine (SSVM)'
SKSURV_SVM_MODEL_NAMES: FrozenSet[str] = frozenset({
    SSVM_MODEL_NAME,
})

# All scikit-survival ML estimators sharing risk-score prediction paths
SKSURV_ML_MODEL_NAMES: FrozenSet[str] = (
    SKSURV_TREE_MODEL_NAMES
    | SKSURV_GRADIENT_BOOSTING_MODEL_NAMES
    | SKSURV_SVM_MODEL_NAMES
)

# Metric / ranking charts rebuilt live in Visualization from Final_Results.csv.
# search_survival must not write PNGs for these (avoids duplicate search-time work).
CSV_REBUILDABLE_PLOT_TYPES: FrozenSet[str] = frozenset({
    'Calibration Metrics Bar',
})

# Subject-level or model-geometry plots that cannot be rebuilt from Final_Results.csv alone.
# SEARCH writes NPZ caches for Visualization; PNGs are opt-in via selected_plots (empty = skip).
SEARCH_SAVED_PLOT_TYPES: Tuple[str, ...] = (
    'Right Censoring Timeline',
    'Risk Group Kaplan-Meier',
    'Calibration Plot',
    *AFT_DIAGNOSTIC_PLOT_TYPES,
    'Kaplan-Meier Curve',
    'Nelson-Aalen Curve',
)

# Shared evaluation plot catalog for Cox / AFT / RSF / DeepSurv (UI / model metadata).
# Includes CSV-rebuildable names for Visualization buttons plus search-saved curve plots.
ML_EVALUATION_PLOT_TYPES: Tuple[str, ...] = (
    'Right Censoring Timeline',
    'Risk Group Kaplan-Meier',
    'Calibration Plot',
    'Calibration Metrics Bar',
)

# --- Cox / AFT hyperparameter search (medium baseline = what search uses at medium n) ---
# Small/large cohorts + Search Budget override these in adaptive_survival_model_grid.
COX_AFT_PENALIZER: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
COX_AFT_L1_RATIO: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
# Small n: bias toward stronger regularization (less overfit); ridge / elastic / lasso.
COX_AFT_SMALL_PENALIZER: Tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0)
COX_AFT_SMALL_L1_RATIO: Tuple[float, ...] = (0.0, 0.5, 1.0)
# Large + Thorough (medium/large): weak to strong penalty including 100.0.
COX_AFT_LARGE_PENALIZER: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
COX_AFT_MODEL_NAMES: FrozenSet[str] = frozenset({
    'Cox Proportional Hazards',
    'Weibull AFT',
    'Log-Normal AFT',
    'Log-Logistic AFT',
})

# --- RSF / Extra Survival Trees hyperparameter search (SurvivalModels + search_survival) ---
# Keys use sklearn prefix ``survival_model__`` in SurvivalModels.initialize_param_grids.
# Values below are the **Balanced medium** baseline (lean: no unlimited depth /
# max_features=None). adaptive_survival_model_grid adjusts by cohort + Search Budget.
# Never search max_depth=None: sksurv stores a unique-times curve at every node,
# so unlimited depth produces multi-GB .pkl files.
# Depths must bind on typical cohorts: 2^d should stay at or below about n_subjects. 15-25 is effectively
# unlimited on a few thousand rows; 6-10 actually caps nodes and pickle size.
# Fallback when max_depth is omitted (never pass None through to sksurv).
SURVIVAL_TREE_DEFAULT_MAX_DEPTH: int = 8
SURVIVAL_TREE_FAST_MAX_DEPTH: Tuple[int, ...] = (6, 8)
SURVIVAL_TREE_SMALL_MAX_DEPTH: Tuple[int, ...] = (6, 8)
SURVIVAL_TREE_LARGE_MAX_DEPTH: Tuple[int, ...] = (8, 10)
SURVIVAL_TREE_THOROUGH_MAX_DEPTH: Tuple[int, ...] = (6, 8, 10)

RSF_N_ESTIMATORS: Tuple[int, ...] = (100, 200)
RSF_MIN_SAMPLES_SPLIT: Tuple[int, ...] = (6, 10)  # sksurv default is 6
RSF_MIN_SAMPLES_LEAF: Tuple[int, ...] = (2, 3, 4)  # sksurv default is 3
RSF_MAX_FEATURES: Tuple[Any, ...] = ('sqrt', 'log2')
RSF_MAX_DEPTH: Tuple[Any, ...] = (6, 8, 10)

EXTRA_SURVIVAL_TREES_N_ESTIMATORS: Tuple[int, ...] = (100, 200)
EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT: Tuple[int, ...] = (6, 10)
EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF: Tuple[int, ...] = (2, 3, 4)
EXTRA_SURVIVAL_TREES_MAX_FEATURES: Tuple[Any, ...] = ('sqrt', 'log2')
EXTRA_SURVIVAL_TREES_MAX_DEPTH: Tuple[Any, ...] = (6, 8, 10)

# --- Survival Gradient Boosting (SGBM) hyperparameter search ---
SGBM_N_ESTIMATORS: Tuple[int, ...] = (100, 200)
SGBM_LEARNING_RATES: Tuple[float, ...] = (0.01, 0.05, 0.1)
SGBM_MAX_DEPTH: Tuple[int, ...] = (2, 3)
SGBM_MIN_SAMPLES_SPLIT: Tuple[int, ...] = (2, 5, 10)  # sksurv default is 2
SGBM_MIN_SAMPLES_LEAF: Tuple[int, ...] = (1, 2, 4)  # sksurv default is 1
SGBM_MAX_FEATURES: Tuple[Any, ...] = ('sqrt', 'log2') 
SGBM_SUBSAMPLE: Tuple[float, ...] = (0.8, 1.0)
# Fixed estimator default (not a search dimension); see SurvivalEstimator.
SGBM_LOSS_DEFAULT: str = 'coxph'
SGBM_LOSS: Tuple[str, ...] = (SGBM_LOSS_DEFAULT,)  # legacy alias; not used in param grids

# --- Survival Support Vector Machine (SSVM) hyperparameter search ---
# sksurv FastSurvivalSVM: fit_intercept=True is only valid when rank_ratio < 1.0.
# Search grids are constrained via constrain_ssvm_param_grid (no invalid products).
SSVM_ALPHA: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
SSVM_RANK_RATIO: Tuple[float, ...] = (0.5, 1.0)
SSVM_MAX_ITER: Tuple[int, ...] = (20, 50, 100)
SSVM_FIT_INTERCEPT: Tuple[bool, ...] = (False, True)
# Fixed estimator default (not a search dimension); see SurvivalEstimator.
SSVM_OPTIMIZER_DEFAULT: str = 'avltree'
SSVM_OPTIMIZER: Tuple[str, ...] = (SSVM_OPTIMIZER_DEFAULT,)  # legacy alias; not used in param grids

SSVM_RANK_RATIO_KEY = 'survival_model__rank_ratio'
SSVM_FIT_INTERCEPT_KEY = 'survival_model__fit_intercept'


def constrain_ssvm_param_grid(
    param_grid: Union[Dict[str, Any], List[Dict[str, Any]], None],
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Remove invalid FastSurvivalSVM combos: fit_intercept=True with rank_ratio >= 1.

    Returns a single dict when no split is needed, otherwise a list of dicts suitable
    for GridSearchCV / RandomizedSearchCV ``param_grid`` / ``param_distributions``.
    Scipy distributions in shared keys are preserved (not coerced to lists).
    """
    if not param_grid:
        return {}
    if isinstance(param_grid, list):
        out: List[Dict[str, Any]] = []
        for g in param_grid:
            constrained = constrain_ssvm_param_grid(g)
            if isinstance(constrained, list):
                out.extend(constrained)
            elif constrained:
                out.append(constrained)
        return out

    def _is_scipy_distribution(value: Any) -> bool:
        return hasattr(value, 'rvs') and hasattr(value, 'dist') and hasattr(value, 'args')

    def _copy_param_value(value: Any) -> Any:
        if _is_scipy_distribution(value):
            return value
        if isinstance(value, list):
            return list(value)
        if isinstance(value, tuple):
            return list(value)
        return list(value)

    grid = {k: _copy_param_value(v) for k, v in param_grid.items()}
    if SSVM_RANK_RATIO_KEY not in grid or SSVM_FIT_INTERCEPT_KEY not in grid:
        return grid

    rank_raw = grid[SSVM_RANK_RATIO_KEY]
    fit_raw = grid[SSVM_FIT_INTERCEPT_KEY]
    if _is_scipy_distribution(rank_raw) or _is_scipy_distribution(fit_raw):
        # Cannot split continuous rank/intercept; callers should use list-of-dicts.
        return grid
    if not isinstance(rank_raw, list) or not isinstance(fit_raw, list):
        return grid

    rank_ratios = [float(r) for r in rank_raw]
    fit_vals = [bool(f) for f in fit_raw]
    has_pure_rank = any(r >= 1.0 for r in rank_ratios)
    has_intercept_true = any(fit_vals)
    if not (has_pure_rank and has_intercept_true):
        return grid

    shared = {
        k: _copy_param_value(v) for k, v in grid.items()
        if k not in (SSVM_RANK_RATIO_KEY, SSVM_FIT_INTERCEPT_KEY)
    }
    lt1 = [r for r in rank_raw if float(r) < 1.0]
    ge1 = [r for r in rank_raw if float(r) >= 1.0]
    grids: List[Dict[str, Any]] = []
    if lt1:
        grids.append({
            **shared,
            SSVM_RANK_RATIO_KEY: lt1,
            SSVM_FIT_INTERCEPT_KEY: list(dict.fromkeys(fit_vals)),
        })
    if ge1:
        grids.append({
            **shared,
            SSVM_RANK_RATIO_KEY: ge1,
            SSVM_FIT_INTERCEPT_KEY: [False],
        })
    if not grids:
        return grid
    return grids[0] if len(grids) == 1 else grids


def sanitize_ssvm_best_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Force effective fit_intercept=False when rank_ratio >= 1 (export / logging)."""
    if not params:
        return {}
    out = dict(params)
    rank = out.get(SSVM_RANK_RATIO_KEY, out.get('rank_ratio'))
    if rank is None:
        return out
    try:
        rank_f = float(rank)
    except (TypeError, ValueError):
        return out
    if rank_f < 1.0:
        return out
    if SSVM_FIT_INTERCEPT_KEY in out:
        out[SSVM_FIT_INTERCEPT_KEY] = False
    if 'fit_intercept' in out:
        out['fit_intercept'] = False
    return out

# --- DeepSurv (pycox CoxPH + MLP) hyperparameter search ---
# Balanced medium baseline; Fast/Thorough override in adaptive_survival_model_grid.
DEEPSURV_MODEL_NAME: str = 'DeepSurv'
DEEPSURV_LEARNING_RATES: Tuple[float, ...] = (0.001, 0.01)
DEEPSURV_EPOCHS: Tuple[int, ...] = (50, 100)
DEEPSURV_BATCH_SIZES: Tuple[int, ...] = (64, 128)
DEEPSURV_HIDDEN_DIMS: Tuple[int, ...] = (32, 64)

# Early stopping inside DeepSurv fit (not a searched hyperparameter).
# Skipped when the fit cohort is too small / too few events.
DEEPSURV_VAL_FRACTION: float = 0.2
DEEPSURV_EARLY_STOPPING_PATIENCE: int = 10
DEEPSURV_EARLY_STOPPING_MIN_DELTA: float = 0.0
DEEPSURV_MIN_SAMPLES_FOR_VAL: int = 20
DEEPSURV_MIN_EVENTS_FOR_VAL: int = 8
DEEPSURV_FAST_EPOCHS: Tuple[int, ...] = (30,)
DEEPSURV_THOROUGH_LARGE_EPOCHS: Tuple[int, ...] = (100, 200)

DEEPSURV_EARLY_STOPPING_PATIENCE_BY_BUDGET: Dict[str, int] = {
    SEARCH_BUDGET_FAST: 5,
    SEARCH_BUDGET_BALANCED: 10,
    SEARCH_BUDGET_THOROUGH: 15,
}

# RandomizedSearchCV draws per pipeline (tree / neural grids are large; prefer RandomSearch)
# Medium = Balanced Search Budget baseline (leaner for practical runtimes).
DEFAULT_RANDOM_SEARCH_N_ITER: int = 14
SKSURV_TREE_RANDOM_SEARCH_N_ITER: int = 20
SGBM_RANDOM_SEARCH_N_ITER: int = 16
SSVM_RANDOM_SEARCH_N_ITER: int = 12
DEEPSURV_RANDOM_SEARCH_N_ITER: int = 10
# Warn when GridSearch would exceed this many survival-model combinations (before imputation grid)
# Medium-cohort Grid Search warning thresholds (adaptive_* uses these for medium).
SKSURV_TREE_GRIDSEARCH_WARN_COMBOS: int = 160
SGBM_GRIDSEARCH_WARN_COMBOS: int = 96
SSVM_GRIDSEARCH_WARN_COMBOS: int = 48
DEEPSURV_GRIDSEARCH_WARN_COMBOS: int = 54

# Training-only columns in Final_Results.csv (RSF out-of-bag concordance)
RSF_FIT_RESULT_COLUMNS: Tuple[str, ...] = (
    'RSF OOB C-index',
)

# Primary metric for comparing pipelines (concordance index)
DEFAULT_PRIMARY_METRIC = 'c_index'

# ``C-index | Train/Test/External`` aliases this column in Final_Results.csv.
PRIMARY_C_INDEX_METRIC_NAME = 'Harrell C-index'
PRIMARY_C_INDEX_POLICY = (
    'C-index | Train/Test/External copies Harrell C-index on each split '
    '(higher = better ranking). Uno C-index is reported separately for IPCW comparison.'
)

# Cross-validated Harrell: mean over CV folds where Harrell C is defined
# (hyperparameter selection). Distinct from post-refit Train/Test Harrell in Results.
CV_HARRELL_C_INDEX_COLUMN = 'Harrell C-index | CV'
# CV folds left out of the CV score because Harrell C is undefined there.
CV_UNDEFINED_FOLDS_COLUMN = 'Harrell C-index | CV undefined folds'
CV_HARRELL_C_INDEX_NOTE = (
    'Harrell C-index | CV is the cross-validated score used for hyperparameter '
    'selection; use Harrell C-index | Test (or External) to compare final models.'
)

# Results produced before Harrell orientation fix (lifelines negation) are not comparable.
METRICS_ORIENTATION_FIX_NOTE = (
    'Survival Final_Results.csv from runs before the Harrell C-index orientation fix '
    'are not comparable to new runs. Re-run the pipeline after updating; best parameters '
    'may change because CV scoring now uses the same Harrell definition as export.'
)

# Time horizons for td-AUC and integrated Brier score (days)
DEFAULT_EVAL_TIMES: List[float] = [365.0, 730.0, 1095.0, 1460.0, 1825.0]

# Matplotlib x-axis labels (follow-up duration and evaluation horizons are in days)
SURVIVAL_FOLLOWUP_TIME_XLABEL = 'Time (days)'
SURVIVAL_DURATION_XLABEL = 'Duration (days)'
SURVIVAL_EVAL_HORIZON_XLABEL = 'Evaluation horizon (days)'
SURVIVAL_AFT_QUANTILE_XLABEL = 'Fitted AFT time quantiles (days)'
DEFAULT_EVAL_TIME_LABELS: List[str] = ['1y', '2y', '3y', '4y', '5y']

# Short-term clinical horizons (e.g. peri-procedural / 30-day endpoints)
SHORT_TERM_EVAL_TIMES: List[float] = [30.0, 90.0, 180.0, 365.0]
SHORT_TERM_EVAL_TIME_LABELS: List[str] = ['30d', '90d', '180d', '1y']

# File Selection: evaluation horizon mode (GUI + search kwargs)
EVAL_HORIZON_MODE_CLINICAL = 'clinical_1y5y'
EVAL_HORIZON_MODE_SHORT = 'short_term'
EVAL_HORIZON_MODE_AUTO = 'auto'
EVAL_HORIZON_MODE_CUSTOM = 'custom'
DEFAULT_EVAL_HORIZON_MODE = EVAL_HORIZON_MODE_AUTO

# Recommend Auto when Clinical 1y-5y would lose horizons beyond observed follow-up.
EVAL_HORIZON_AUTO_RECOMMEND_MAX_FU_DAYS: float = 1825.0  # 5y clinical last horizon

EVAL_HORIZON_MODE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ('Auto from follow-up', EVAL_HORIZON_MODE_AUTO),
    ('Long-term (1 to 5 years)', EVAL_HORIZON_MODE_CLINICAL),
    ('Short-term (30 / 90 / 180 / 365 d)', EVAL_HORIZON_MODE_SHORT),
    ('Custom (days, comma-separated)', EVAL_HORIZON_MODE_CUSTOM),
)

EVAL_HORIZON_NOTES_COLUMN = 'Eval horizon notes'

EVAL_HORIZON_AUTO_RECOMMEND_NOTE = (
    'Recommendation: switch Eval. Horizons to Auto from follow-up '
    '(or Short-term / Custom) so td-AUC, IBS, and calibration match your follow-up. '
    'Harrell C-index can still look fine when long clinical horizons are dropped.'
)


def parse_custom_eval_times_days(text: str) -> List[float]:
    """Parse comma/space-separated day values; raises ValueError if empty/invalid."""
    raw = (text or '').replace(';', ',').replace('|', ',')
    parts = [p.strip() for p in raw.replace('\n', ',').split(',') if p.strip()]
    if not parts:
        raise ValueError('Enter at least one evaluation time in days (e.g. 30, 90, 180).')
    times: List[float] = []
    for part in parts:
        try:
            val = float(part)
        except ValueError as exc:
            raise ValueError(f'Invalid evaluation time "{part}" (use numbers in days).') from exc
        if not (val > 0) or val != val:  # NaN check
            raise ValueError(f'Evaluation time must be a positive number of days (got {part}).')
        times.append(float(val))
    uniq = sorted({round(t, 6) for t in times})
    return [float(t) for t in uniq]


def eval_times_candidates_for_mode(
    mode: str,
    *,
    custom_text: str = '',
) -> Optional[List[float]]:
    """
    Candidate horizons before train-follow-up clipping.

    Returns ``None`` for Auto (resolved from train duration at search start).
    """
    mode = (mode or DEFAULT_EVAL_HORIZON_MODE).strip().lower()
    if mode == EVAL_HORIZON_MODE_SHORT:
        return list(SHORT_TERM_EVAL_TIMES)
    if mode == EVAL_HORIZON_MODE_AUTO:
        return None
    if mode == EVAL_HORIZON_MODE_CUSTOM:
        return parse_custom_eval_times_days(custom_text)
    return list(DEFAULT_EVAL_TIMES)


def should_recommend_auto_eval_horizons(
    max_followup_days: Optional[float],
    mode: Optional[str] = None,
) -> bool:
    """
    True when Clinical (or similar fixed) horizons are likely clipped by follow-up.

    Does not change the default mode; callers use this for GUI hints / notes.
    """
    mode_key = (mode or DEFAULT_EVAL_HORIZON_MODE).strip().lower()
    if mode_key not in (EVAL_HORIZON_MODE_CLINICAL, 'clinical', 'clinical_1y5y'):
        return False
    if max_followup_days is None:
        return False
    try:
        fu = float(max_followup_days)
    except (TypeError, ValueError):
        return False
    if not (fu > 0) or fu != fu:
        return False
    return fu < float(EVAL_HORIZON_AUTO_RECOMMEND_MAX_FU_DAYS)


def format_auto_horizon_recommendation(
    max_followup_days: Optional[float] = None,
) -> str:
    """User-facing Auto recommendation (optional FU detail)."""
    note = EVAL_HORIZON_AUTO_RECOMMEND_NOTE
    if max_followup_days is None:
        return note
    try:
        fu = float(max_followup_days)
    except (TypeError, ValueError):
        return note
    if fu > 0 and fu == fu:
        return (
            f'{note} '
            f'(observed max follow-up ≈ {fu:.0f} d; clinical grid goes to '
            f'{int(EVAL_HORIZON_AUTO_RECOMMEND_MAX_FU_DAYS)} d).'
        )
    return note


def should_recommend_stratified_kfold(
    n_events: Optional[int],
    n_subjects: Optional[int] = None,
    *,
    cv_method: Optional[str] = None,
    cv_splits: Optional[int] = None,
) -> bool:
    """
    True when Stratified K Fold is advised for more stable CV selection.

    Does not change the user's CV method; callers use this for GUI / log hints.
    """
    try:
        from shared.gui.hyperparameter_tuning_gui import normalize_cv_method
        method = normalize_cv_method(cv_method) if cv_method else CV_METHOD_SHUFFLE_SPLIT
    except Exception:
        method = str(cv_method or CV_METHOD_SHUFFLE_SPLIT)
    if method == CV_METHOD_STRATIFIED_K_FOLD:
        return False
    if method not in (CV_METHOD_SHUFFLE_SPLIT, CV_METHOD_K_FOLD):
        return False
    try:
        events = int(n_events) if n_events is not None else None
    except (TypeError, ValueError):
        return False
    if events is None or events < 0:
        return False

    scarce = events <= int(CV_STRATIFIED_RECOMMEND_MAX_EVENTS)
    if n_subjects is not None:
        try:
            n = int(n_subjects)
            if n > 0:
                rate = float(events) / float(n)
                if rate <= float(CV_STRATIFIED_RECOMMEND_MAX_EVENT_RATE):
                    scarce = True
        except (TypeError, ValueError):
            pass
    if cv_splits is not None:
        try:
            folds = max(2, int(cv_splits))
            if events < folds * int(MIN_EVENTS_PER_SPLIT_WARNING):
                scarce = True
        except (TypeError, ValueError):
            pass
    return bool(scarce)


def format_stratified_kfold_recommendation(
    n_events: Optional[int] = None,
    n_subjects: Optional[int] = None,
) -> str:
    """User-facing Stratified K Fold recommendation (optional event counts)."""
    note = CV_STRATIFIED_RECOMMEND_NOTE
    if n_events is None:
        return note
    try:
        events = int(n_events)
    except (TypeError, ValueError):
        return note
    if n_subjects is not None:
        try:
            n = int(n_subjects)
            if n > 0:
                rate = 100.0 * float(events) / float(n)
                return (
                    f'{note} '
                    f'(≈ {events} events / {n} subjects, {rate:.1f}% event rate).'
                )
        except (TypeError, ValueError):
            pass
    return f'{note} (≈ {events} observed events in the cohort used for this check).'


def label_for_eval_time_days(t: float) -> str:
    """Human label for one horizon in days (matches clinical / short-term presets when close)."""
    t = float(t)
    for days, label in zip(DEFAULT_EVAL_TIMES, DEFAULT_EVAL_TIME_LABELS):
        if abs(t - float(days)) < 1.0:
            return label
    for days, label in zip(SHORT_TERM_EVAL_TIMES, SHORT_TERM_EVAL_TIME_LABELS):
        if abs(t - float(days)) < 1.0:
            return label
    if abs(t - round(t / 365.0) * 365.0) < 1.0 and t >= 365.0:
        years = int(round(t / 365.0))
        return f'{years}y'
    if abs(t - int(t)) < 1e-6:
        return f'{int(t)}d'
    return f'{t:.0f}d'


def labels_for_eval_times(eval_times: Optional[List[float]]) -> List[str]:
    if not eval_times:
        return []
    return [label_for_eval_time_days(t) for t in eval_times]


# Default CV strategy label for survival (implementation in search_survival)
DEFAULT_CV_METHOD = CV_METHOD_STRATIFIED_K_FOLD

DEFAULT_SURVIVAL_CONFIG: Dict[str, Any] = {
    'duration_column': '',
    'event_column': '',
    'event_positive': DEFAULT_EVENT_POSITIVE,
    'train_pct': 80,
    'test_pct': 20,
    'search_method': SEARCH_METHOD_RANDOM,
    'search_budget_profile': DEFAULT_SEARCH_BUDGET_PROFILE,
    'cv_method': DEFAULT_CV_METHOD,
    'cv_splits': 5,
    'correlation_analysis': False,
    'correlation_method': 'pearson',
    'correlation_threshold': 0.99,
    'primary_metric': DEFAULT_PRIMARY_METRIC,
    'eval_horizon_mode': DEFAULT_EVAL_HORIZON_MODE,
    'eval_times_custom': '',
    # Bootstrap CIs for reported metrics (test/external; optional train)
    'bootstrap_ci': False,
    'bootstrap_iterations': DEFAULT_BOOTSTRAP_ITERATIONS,
}

# Optional dependencies (install before survival search)
OPTIONAL_DEPENDENCIES: Dict[str, str] = {
    'lifelines': 'pip install lifelines',
    'scikit-survival': 'pip install scikit-survival',
    'pycox': 'pip install pycox torch torchtuples',
}

def deepsurv_early_stopping_patience(search_budget_profile: Optional[str] = None) -> int:
    """Patience epochs for DeepSurv EarlyStopping by Search Budget profile."""
    profile = normalize_search_budget_profile(search_budget_profile)
    return int(
        DEEPSURV_EARLY_STOPPING_PATIENCE_BY_BUDGET.get(
            profile, DEEPSURV_EARLY_STOPPING_PATIENCE,
        )
    )


def deepsurv_fit_settings(search_budget_profile: Optional[str] = None) -> Dict[str, Any]:
    """
    Non-searched DeepSurv fit controls (validation holdout + early stopping).

    Wired onto SurvivalEstimator before Grid/Random Search clones it.
    """
    return {
        'enable_early_stopping': True,
        'val_fraction': float(DEEPSURV_VAL_FRACTION),
        'early_stopping_patience': deepsurv_early_stopping_patience(search_budget_profile),
        'early_stopping_min_delta': float(DEEPSURV_EARLY_STOPPING_MIN_DELTA),
    }


def should_use_deepsurv_validation_split(
    n_samples: int,
    n_events: int,
    *,
    val_fraction: Optional[float] = None,
) -> bool:
    """True when the fit cohort is large enough for a DeepSurv val holdout."""
    frac = float(DEEPSURV_VAL_FRACTION if val_fraction is None else val_fraction)
    if frac <= 0.0 or frac >= 0.5:
        return False
    try:
        n = int(n_samples)
        events = int(n_events)
    except (TypeError, ValueError):
        return False
    if n < int(DEEPSURV_MIN_SAMPLES_FOR_VAL):
        return False
    if events < int(DEEPSURV_MIN_EVENTS_FOR_VAL):
        return False
    # Need at least one event in both train and val under a balanced split.
    if events < 2:
        return False
    return True


# Cohort-size-aware search tightening for practical runtime/stability.
COHORT_SIZE_SMALL_MAX: int = 300
COHORT_SIZE_MEDIUM_MAX: int = 1500


def survival_cohort_size_bucket(n_subjects: Optional[int]) -> str:
    """Return ``small`` / ``medium`` / ``large`` for adaptive search settings."""
    if n_subjects is None:
        return 'medium'
    n = int(max(0, n_subjects))
    if n <= COHORT_SIZE_SMALL_MAX:
        return 'small'
    if n <= COHORT_SIZE_MEDIUM_MAX:
        return 'medium'
    return 'large'


def adaptive_survival_model_grid(
    model_name: str,
    base_grid: Dict[str, Any],
    n_subjects: Optional[int] = None,
    search_budget_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Cohort- and Search-Budget-aware survival-model search grid.

    Medium + Balanced uses lean survival_config baselines (no unlimited tree depth /
    max_features=None). Fast further shrinks expensive ML spaces; Thorough restores
    richer corners. Does not change which pipeline methods the user selected.
    """
    grid = {k: list(v) for k, v in (base_grid or {}).items()}
    bucket = survival_cohort_size_bucket(n_subjects)
    profile = normalize_search_budget_profile(search_budget_profile)

    # Cox + AFT: small n gives stronger regularization / fewer combos; large + Thorough
    # explore weak to strong penalty including 100.0.
    if model_name in COX_AFT_MODEL_NAMES:
        if bucket == 'small':
            grid['survival_model__penalizer'] = list(COX_AFT_SMALL_PENALIZER)
            grid['survival_model__l1_ratio'] = list(COX_AFT_SMALL_L1_RATIO)
        elif bucket == 'medium':
            grid['survival_model__penalizer'] = list(COX_AFT_PENALIZER)
            grid['survival_model__l1_ratio'] = list(COX_AFT_L1_RATIO)
        else:
            grid['survival_model__penalizer'] = list(COX_AFT_LARGE_PENALIZER)
            grid['survival_model__l1_ratio'] = list(COX_AFT_L1_RATIO)

        if profile == SEARCH_BUDGET_FAST and bucket == 'medium':
            # Match Fast n_iter treatment: lean small-bucket draws for speed/stability.
            grid['survival_model__penalizer'] = list(COX_AFT_SMALL_PENALIZER)
            grid['survival_model__l1_ratio'] = list(COX_AFT_SMALL_L1_RATIO)
        elif profile == SEARCH_BUDGET_THOROUGH and bucket != 'small':
            # Thorough medium/large: keep expanded penalizer including 100.0.
            grid['survival_model__penalizer'] = list(COX_AFT_LARGE_PENALIZER)
            grid['survival_model__l1_ratio'] = list(COX_AFT_L1_RATIO)
        return grid

    # Tree ensembles: keep depth/leaves conservative on small cohorts.
    if model_name == 'Random Survival Forest (RSF)':
        if bucket == 'small':
            grid.update({
                'survival_model__n_estimators': [100, 200],
                'survival_model__min_samples_split': list(RSF_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(RSF_MIN_SAMPLES_LEAF),
                'survival_model__max_features': ['sqrt', 'log2'],
                'survival_model__max_depth': list(SURVIVAL_TREE_SMALL_MAX_DEPTH),
            })
        elif bucket == 'medium':
            grid.update({
                'survival_model__n_estimators': list(RSF_N_ESTIMATORS),
                'survival_model__min_samples_split': list(RSF_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(RSF_MIN_SAMPLES_LEAF),
                'survival_model__max_features': list(RSF_MAX_FEATURES),
                'survival_model__max_depth': list(RSF_MAX_DEPTH),
            })
        else:
            # Balanced large: slightly deeper than small, still binding (no 15-30).
            grid.update({
                'survival_model__n_estimators': list(RSF_N_ESTIMATORS),
                'survival_model__min_samples_split': list(RSF_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(RSF_MIN_SAMPLES_LEAF),
                'survival_model__max_features': ['sqrt', 'log2'],
                'survival_model__max_depth': list(SURVIVAL_TREE_LARGE_MAX_DEPTH),
            })
        return _apply_ml_search_budget_grid(model_name, grid, bucket, profile)

    if model_name == 'Extra Survival Trees':
        if bucket == 'small':
            grid.update({
                'survival_model__n_estimators': [100, 200],
                'survival_model__min_samples_split': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF),
                'survival_model__max_features': ['sqrt', 'log2'],
                'survival_model__max_depth': list(SURVIVAL_TREE_SMALL_MAX_DEPTH),
            })
        elif bucket == 'medium':
            grid.update({
                'survival_model__n_estimators': list(EXTRA_SURVIVAL_TREES_N_ESTIMATORS),
                'survival_model__min_samples_split': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF),
                'survival_model__max_features': list(EXTRA_SURVIVAL_TREES_MAX_FEATURES),
                'survival_model__max_depth': list(EXTRA_SURVIVAL_TREES_MAX_DEPTH),
            })
        else:
            grid.update({
                'survival_model__n_estimators': [100, 200],
                'survival_model__min_samples_split': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_LEAF),
                'survival_model__max_features': ['sqrt', 'log2'],
                'survival_model__max_depth': list(SURVIVAL_TREE_LARGE_MAX_DEPTH),
            })
        return _apply_ml_search_budget_grid(model_name, grid, bucket, profile)

    if model_name in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES:
        if bucket == 'small':
            grid.update({
                'survival_model__n_estimators': [50, 100],
                'survival_model__learning_rate': [0.05, 0.1],
                'survival_model__max_depth': [2, 3],
                'survival_model__min_samples_split': list(SGBM_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(SGBM_MIN_SAMPLES_LEAF),
                'survival_model__max_features': ['sqrt', 'log2'],
                'survival_model__subsample': [0.8, 1.0],
            })
        elif bucket == 'medium':
            grid.update({
                'survival_model__n_estimators': list(SGBM_N_ESTIMATORS),
                'survival_model__learning_rate': list(SGBM_LEARNING_RATES),
                'survival_model__max_depth': list(SGBM_MAX_DEPTH),
                'survival_model__min_samples_split': list(SGBM_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(SGBM_MIN_SAMPLES_LEAF),
                'survival_model__max_features': list(SGBM_MAX_FEATURES),
                'survival_model__subsample': list(SGBM_SUBSAMPLE),
            })
        else:
            grid.update({
                'survival_model__n_estimators': [100, 200],
                'survival_model__learning_rate': [0.01, 0.05, 0.1],
                'survival_model__max_depth': [3, 5],
                'survival_model__min_samples_split': list(SGBM_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': list(SGBM_MIN_SAMPLES_LEAF),
                'survival_model__max_features': list(SGBM_MAX_FEATURES),
                'survival_model__subsample': [0.8, 1.0],
            })
        return _apply_ml_search_budget_grid(model_name, grid, bucket, profile)

    if model_name in SKSURV_SVM_MODEL_NAMES:
        if bucket == 'small':
            grid.update({
                'survival_model__alpha': [0.1, 1.0, 10.0],
                'survival_model__rank_ratio': [0.5, 1.0],
                'survival_model__max_iter': [20, 50],
                'survival_model__fit_intercept': [False, True],
            })
        elif bucket == 'medium':
            grid.update({
                'survival_model__alpha': list(SSVM_ALPHA),
                'survival_model__rank_ratio': list(SSVM_RANK_RATIO),
                'survival_model__max_iter': list(SSVM_MAX_ITER),
                'survival_model__fit_intercept': list(SSVM_FIT_INTERCEPT),
            })
        else:
            grid.update({
                'survival_model__alpha': [0.01, 0.1, 1.0, 10.0],
                'survival_model__rank_ratio': [0.5, 1.0],
                'survival_model__max_iter': [50, 100],
                'survival_model__fit_intercept': [False, True],
            })
        grid = _apply_ml_search_budget_grid(model_name, grid, bucket, profile)
        return constrain_ssvm_param_grid(grid)

    if model_name == DEEPSURV_MODEL_NAME:
        if bucket == 'small':
            grid.update({
                'survival_model__learning_rate': [0.001, 0.01],
                'survival_model__epochs': [50, 100],
                'survival_model__batch_size': [32, 64],
                'survival_model__hidden_dim': [32, 64],
            })
        elif bucket == 'medium':
            grid.update({
                'survival_model__learning_rate': list(DEEPSURV_LEARNING_RATES),
                'survival_model__epochs': list(DEEPSURV_EPOCHS),
                'survival_model__batch_size': list(DEEPSURV_BATCH_SIZES),
                'survival_model__hidden_dim': list(DEEPSURV_HIDDEN_DIMS),
            })
        else:
            grid.update({
                'survival_model__learning_rate': [0.0005, 0.001, 0.01],
                'survival_model__epochs': [100, 200],
                'survival_model__batch_size': [128, 256],
                'survival_model__hidden_dim': [64, 128],
            })
        return _apply_ml_search_budget_grid(model_name, grid, bucket, profile)

    return grid


def _apply_ml_search_budget_grid(
    model_name: str,
    grid: Dict[str, Any],
    bucket: str,
    profile: str,
) -> Dict[str, Any]:
    """Fast shrinks / Thorough expands expensive ML hyperparameter corners."""
    out = {k: list(v) for k, v in (grid or {}).items()}
    if profile == SEARCH_BUDGET_BALANCED:
        return out

    if model_name == 'Random Survival Forest (RSF)':
        if profile == SEARCH_BUDGET_FAST:
            out.update({
                'survival_model__n_estimators': [100, 200],
                'survival_model__min_samples_split': list(RSF_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': [3, 4],
                'survival_model__max_features': ['sqrt'],
                'survival_model__max_depth': list(SURVIVAL_TREE_FAST_MAX_DEPTH),
            })
        elif profile == SEARCH_BUDGET_THOROUGH:
            if bucket == 'small':
                out.update({
                    'survival_model__n_estimators': [100, 200, 300],
                    'survival_model__min_samples_split': [2, 6, 10],
                    'survival_model__min_samples_leaf': [1, 2, 3, 4],
                    'survival_model__max_features': ['sqrt', 'log2'],
                    'survival_model__max_depth': list(SURVIVAL_TREE_SMALL_MAX_DEPTH),
                })
            elif bucket == 'medium':
                out.update({
                    'survival_model__n_estimators': [100, 200, 300],
                    'survival_model__min_samples_split': [2, 6, 10],
                    'survival_model__min_samples_leaf': [1, 2, 3, 4],
                    'survival_model__max_features': ['sqrt', 'log2', None],
                    'survival_model__max_depth': list(SURVIVAL_TREE_THOROUGH_MAX_DEPTH),
                })
            else:
                out.update({
                    'survival_model__n_estimators': [150, 300, 500],
                    'survival_model__min_samples_split': [2, 6, 10],
                    'survival_model__min_samples_leaf': [1, 2, 3, 4, 8],
                    'survival_model__max_features': ['sqrt', 'log2', None],
                    'survival_model__max_depth': list(SURVIVAL_TREE_THOROUGH_MAX_DEPTH),
                })
        return out

    if model_name == 'Extra Survival Trees':
        if profile == SEARCH_BUDGET_FAST:
            out.update({
                'survival_model__n_estimators': [100, 200],
                'survival_model__min_samples_split': list(EXTRA_SURVIVAL_TREES_MIN_SAMPLES_SPLIT),
                'survival_model__min_samples_leaf': [3, 4],
                'survival_model__max_features': ['sqrt'],
                'survival_model__max_depth': list(SURVIVAL_TREE_FAST_MAX_DEPTH),
            })
        elif profile == SEARCH_BUDGET_THOROUGH:
            if bucket == 'small':
                out.update({
                    'survival_model__n_estimators': [100, 200, 300],
                    'survival_model__min_samples_split': [2, 6, 10],
                    'survival_model__min_samples_leaf': [1, 2, 3, 4],
                    'survival_model__max_features': ['sqrt', 'log2'],
                    'survival_model__max_depth': list(SURVIVAL_TREE_SMALL_MAX_DEPTH),
                })
            elif bucket == 'medium':
                out.update({
                    'survival_model__n_estimators': [100, 200, 300],
                    'survival_model__min_samples_split': [2, 6, 10],
                    'survival_model__min_samples_leaf': [1, 2, 3, 4],
                    'survival_model__max_features': ['sqrt', 'log2', None],
                    'survival_model__max_depth': list(SURVIVAL_TREE_THOROUGH_MAX_DEPTH),
                })
            else:
                out.update({
                    'survival_model__n_estimators': [150, 300, 500],
                    'survival_model__min_samples_split': [2, 6, 10],
                    'survival_model__min_samples_leaf': [1, 2, 3, 4, 8],
                    'survival_model__max_features': ['sqrt', 'log2', None],
                    'survival_model__max_depth': list(SURVIVAL_TREE_THOROUGH_MAX_DEPTH),
                })
        return out

    if model_name in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES:
        if profile == SEARCH_BUDGET_FAST:
            out.update({
                'survival_model__n_estimators': [50, 100],
                'survival_model__learning_rate': [0.05, 0.1],
                'survival_model__max_depth': [2, 3],
                'survival_model__min_samples_split': [2, 10],
                'survival_model__min_samples_leaf': [1, 2],
                'survival_model__max_features': ['sqrt'],
                'survival_model__subsample': [0.8, 1.0],
            })
        elif profile == SEARCH_BUDGET_THOROUGH:
            if bucket == 'small':
                out.update({
                    'survival_model__n_estimators': [50, 100, 200],
                    'survival_model__learning_rate': [0.01, 0.05, 0.1],
                    'survival_model__max_depth': [2, 3],
                    'survival_model__min_samples_split': list(SGBM_MIN_SAMPLES_SPLIT),
                    'survival_model__min_samples_leaf': list(SGBM_MIN_SAMPLES_LEAF),
                    'survival_model__max_features': ['sqrt', 'log2'],
                    'survival_model__subsample': [0.8, 1.0],
                })
            elif bucket == 'medium':
                out.update({
                    'survival_model__n_estimators': [100, 200, 300],
                    'survival_model__learning_rate': [0.01, 0.05, 0.1],
                    'survival_model__max_depth': [2, 3, 5],
                    'survival_model__min_samples_split': [2, 5, 10],
                    'survival_model__min_samples_leaf': [1, 2, 4],
                    'survival_model__max_features': ['sqrt', 'log2', None],
                    'survival_model__subsample': [0.8, 1.0],
                })
            else:
                out.update({
                    'survival_model__n_estimators': [100, 200, 300],
                    'survival_model__learning_rate': [0.01, 0.05, 0.1],
                    'survival_model__max_depth': [3, 5, 7],
                    'survival_model__min_samples_split': [2, 5, 10],
                    'survival_model__min_samples_leaf': [1, 2, 4],
                    'survival_model__max_features': ['sqrt', 'log2', None],
                    'survival_model__subsample': [0.8, 1.0],
                })
        return out

    if model_name in SKSURV_SVM_MODEL_NAMES:
        if profile == SEARCH_BUDGET_FAST:
            out.update({
                'survival_model__alpha': [0.1, 1.0, 10.0],
                'survival_model__rank_ratio': [0.5, 1.0],
                'survival_model__max_iter': [20, 50],
                'survival_model__fit_intercept': [False, True],
            })
        elif profile == SEARCH_BUDGET_THOROUGH and bucket != 'small':
            out.update({
                'survival_model__alpha': [0.01, 0.1, 1.0, 10.0],
                'survival_model__rank_ratio': [0.5, 1.0],
                'survival_model__max_iter': [20, 50, 100],
                'survival_model__fit_intercept': [False, True],
            })
        return out

    if model_name == DEEPSURV_MODEL_NAME:
        if profile == SEARCH_BUDGET_FAST:
            out.update({
                'survival_model__learning_rate': [0.001, 0.01],
                'survival_model__epochs': list(DEEPSURV_FAST_EPOCHS),
                'survival_model__batch_size': [64],
                'survival_model__hidden_dim': [32, 64],
            })
        elif profile == SEARCH_BUDGET_THOROUGH:
            if bucket == 'small':
                out.update({
                    'survival_model__learning_rate': [0.001, 0.01],
                    'survival_model__epochs': [50, 100],
                    'survival_model__batch_size': [32, 64],
                    'survival_model__hidden_dim': [32, 64, 128],
                })
            elif bucket == 'medium':
                out.update({
                    'survival_model__learning_rate': [0.001, 0.01, 0.05],
                    'survival_model__epochs': list(DEEPSURV_THOROUGH_LARGE_EPOCHS),
                    'survival_model__batch_size': [64, 128, 256],
                    'survival_model__hidden_dim': [32, 64, 128],
                })
            else:
                out.update({
                    'survival_model__learning_rate': [0.0005, 0.001, 0.01],
                    'survival_model__epochs': list(DEEPSURV_THOROUGH_LARGE_EPOCHS),
                    'survival_model__batch_size': [128, 256],
                    'survival_model__hidden_dim': [64, 128, 256],
                })
        return out

    return out


def adaptive_survival_gridsearch_warn_combos(
    model_name: str,
    n_subjects: Optional[int] = None,
) -> int:
    """Grid-search warning threshold by cohort size (medium uses named constants)."""
    bucket = survival_cohort_size_bucket(n_subjects)
    if model_name in SKSURV_TREE_MODEL_NAMES:
        return {
            'small': 72,
            'medium': SKSURV_TREE_GRIDSEARCH_WARN_COMBOS,
            'large': 320,
        }[bucket]
    if model_name in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES:
        return {
            'small': 54,
            'medium': SGBM_GRIDSEARCH_WARN_COMBOS,
            'large': 288,
        }[bucket]
    if model_name in SKSURV_SVM_MODEL_NAMES:
        return {
            'small': 24,
            'medium': SSVM_GRIDSEARCH_WARN_COMBOS,
            'large': 72,
        }[bucket]
    if model_name == DEEPSURV_MODEL_NAME:
        return {
            'small': 24,
            'medium': DEEPSURV_GRIDSEARCH_WARN_COMBOS,
            'large': 96,
        }[bucket]
    return 120


def _balanced_survival_random_search_n_iter(model_name: str, bucket: str) -> int:
    """Balanced-profile draw counts by model family and cohort bucket."""
    if model_name in SKSURV_TREE_MODEL_NAMES:
        return {'small': 10, 'medium': SKSURV_TREE_RANDOM_SEARCH_N_ITER, 'large': 26}[bucket]
    if model_name in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES:
        return {'small': 8, 'medium': SGBM_RANDOM_SEARCH_N_ITER, 'large': 22}[bucket]
    if model_name in SKSURV_SVM_MODEL_NAMES:
        return {'small': 8, 'medium': SSVM_RANDOM_SEARCH_N_ITER, 'large': 18}[bucket]
    if model_name == DEEPSURV_MODEL_NAME:
        return {'small': 6, 'medium': DEEPSURV_RANDOM_SEARCH_N_ITER, 'large': 14}[bucket]
    return {'small': 8, 'medium': DEFAULT_RANDOM_SEARCH_N_ITER, 'large': 18}[bucket]


def _effective_cohort_bucket_for_search_budget(bucket: str, profile: str) -> str:
    """
    Map cohort bucket under Fast only (Balanced uses the true bucket).

    Fast: fewer draws (medium to small, large to medium).
    Thorough does not promote buckets; it scales Balanced draws instead.
    """
    if profile == SEARCH_BUDGET_FAST:
        return {'small': 'small', 'medium': 'small', 'large': 'medium'}[bucket]
    return bucket


def adaptive_survival_random_search_n_iter(
    model_name: str,
    search_method: str,
    n_subjects: Optional[int] = None,
    search_budget_profile: Optional[str] = None,
) -> int:
    """
    Random-search draw count adapted to model type, cohort size, and search budget.

    ``search_budget_profile`` is Fast / Balanced / Thorough (default Balanced).
    Does not alter which pipeline methods the user selected.
    """
    if normalize_search_method(search_method) != SEARCH_METHOD_RANDOM:
        return DEFAULT_RANDOM_SEARCH_N_ITER
    profile = normalize_search_budget_profile(search_budget_profile)
    bucket = survival_cohort_size_bucket(n_subjects)
    eff_bucket = _effective_cohort_bucket_for_search_budget(bucket, profile)
    n_iter = _balanced_survival_random_search_n_iter(model_name, eff_bucket)
    if profile == SEARCH_BUDGET_THOROUGH:
        # About 25% more draws than Balanced for the same cohort (no large-bucket promotion).
        n_iter = max(n_iter + 1, int(round(n_iter * 1.25)))
    elif profile == SEARCH_BUDGET_FAST and bucket == 'small':
        n_iter = max(4, int(round(n_iter * 0.75)))
    return int(n_iter)


def get_model_catalog_entry(model_name: str) -> Dict[str, Any]:
    """Return catalog metadata for *model_name* or a minimal default."""
    return SURVIVAL_MODEL_CATALOG.get(model_name, {
        'model_type': 'Unknown',
        'libraries': (),
        'core_outputs': (),
        'measurable_metrics': (),
        'interpretability': (),
        'descriptive_only': False,
        'searchable': True,
    })


def format_applicable_metrics(model_name: str) -> str:
    """
    Pipe-separated, human-readable PDF/matrix metric names for *model_name*.

    Shown in Final_Results.csv ``Applicable Metrics`` (not identical to CSV
    headers); other columns may be empty when a metric does not apply. `` | ``
    is used because spreadsheet apps (common in LibreOffice on Linux) may treat
    comma and semicolon as separators and split the cell.
    """
    entry = get_model_catalog_entry(model_name)
    metrics = entry.get('measurable_metrics') or ()
    return ' | '.join(str(m) for m in metrics)
