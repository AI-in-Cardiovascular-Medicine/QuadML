# -*- coding: utf-8 -*-
"""
Central abbreviation tables and helpers for QuadML pipeline labels.

Display (Results, plots, GUI output) uses abbreviations only, in pipeline order Cleaning, Imputation,
Scaling, FS, DR, Model (Survival shows DR only when active); keep-all steps are
shown, not omitted:
    ``IQR | SimpImp(med) | StdSc | SKB | LR``
    ``No cleaning | SimpImp(med) | No scaling | No selection | No DR | AggClust``

GUI configuration labels: ``Interquartile Range (IQR)``

Filesystem identifiers (plots, CSV stems, PKL names):
    ``IQR_SimpImp_med_StdSc_SKB_LR``
    ``None_SimpImp_med_None_None_None_AggClust``
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Abbreviation tables (full name -> short code)
# ---------------------------------------------------------------------------

ABBREV_CLASSIFIERS: Dict[str, str] = {
    'Logistic Regression': 'LR',
    'Lasso Regression': 'LASSO LR',
    'Decision Tree': 'DT',
    'K-Nearest Neighbors': 'KNN',
    'Support Vector Classifier': 'SVC',
    'Random Forest': 'RF',
    'AdaBoost': 'AdaB',
    'Extra Trees': 'ExTr',
    'Bagging': 'Bag',
    'Gradient Boosting': 'GB',
    'XGBoost': 'XGB',
    'Naive Bayes': 'NB',
    'Multi-Layer Perceptron': 'MLP',
    'Stacking': 'Stk',
}

ABBREV_REGRESSORS: Dict[str, str] = {
    'Linear Regression': 'LinReg',
    'Ridge Regression': 'Ridge',
    'Lasso Regression': 'Lasso',
    'Elastic Net': 'ENet',
    'Decision Tree': 'DT',
    'K-Nearest Neighbors': 'KNN',
    'Support Vector Regressor': 'SVR',
    'Random Forest': 'RF',
    'AdaBoost': 'AdaB',
    'Extra Trees': 'ExTr',
    'Bagging': 'Bag',
    'Gradient Boosting': 'GB',
    'XGBoost': 'XGB',
    'Multi-Layer Perceptron': 'MLP',
    'Stacking': 'Stk',
}

ABBREV_SURVIVAL_MODELS: Dict[str, str] = {
    'Kaplan-Meier': 'KM',
    'Nelson-Aalen': 'NeA',
    'Cox Proportional Hazards': 'CoxPH',
    'Weibull AFT': 'WbAFT',
    'Log-Normal AFT': 'LNAFT',
    'Log-Logistic AFT': 'LLAFT',
    'Random Survival Forest (RSF)': 'RSF',
    'Extra Survival Trees': 'EST',
    'Survival Gradient Boosting Machine (SGBM)': 'SGBM',
    'Survival Support Vector Machine (SSVM)': 'SSVM',
    'DeepSurv': 'DeepSurv',
}

ABBREV_CLUSTERING_MODELS: Dict[str, str] = {
    'K-Means': 'K-Means',
    'Agglomerative Clustering': 'AggClust',
    'Genie': 'Genie',
    'DBSCAN': 'DBSCAN',
    'OPTICS': 'OPTICS',
    'HDBSCAN': 'HDBSCAN',
    'Gaussian Mixture Model': 'GMM',
    'Spectral Clustering': 'SpClust',
    'Birch': 'Birch',
}

ABBREV_IMPUTATION: Dict[str, str] = {
    'Simple Imputation': 'SimpImp',
    'K-Nearest Neighbors Imputation': 'KNNImp',
    'Matrix Completion': 'MatComp',
    'Iterative Imputation': 'IterImp',
    'MissForest Imputation': 'MissF',
}

ABBREV_IMPUTATION_STRATEGY: Dict[str, str] = {
    'mean': 'mean',
    'median': 'med',
    'most_frequent': 'mode',
    'constant': 'const',
}

ABBREV_SCALING: Dict[str, str] = {
    'None': 'None',
    'Standard Scaler': 'StdSc',
    'Min-Max Scaler': 'MinMax',
    'Robust Scaler': 'RobSc',
    'Max Absolute Scaler': 'MaxAbs',
    'Power Transformer': 'PowTr',
    'Quantile Transformer': 'QntTr',
    'Normalizer': 'Norm',
}

ABBREV_FEATURE_SELECTION: Dict[str, str] = {
    'None': 'None',
    'Select K Best': 'SKB',
    'Recursive Feature Elimination': 'RFE',
    'Select Percentile': 'SelPct',
    'Select from Model': 'SelMod',
    'Boruta': 'Boruta',
    'Principal Component Analysis': 'PCA',
    'Independent Component Analysis': 'ICA',
    'Kernel Principal Component Analysis': 'KPCA',
    'Linear Discriminant Analysis': 'LDA',
    'Mutual Information': 'MI',
    'Lasso': 'LassoFS',
    'Cox-LASSO': 'CoxLASSO',
    'Variance Threshold': 'VarThr',
    'Correlation Thresholding': 'CorrThr',
    'Feature Agglomeration': 'FeatAgg',
    'Laplacian Score': 'LapScore',
    'Sequential Forward Selection': 'SFS',
    'Sequential Backward Selection': 'SBS',
    'Tree Based Feature Selection': 'TreeFS',
}

# Sequential DR step (PCA / ICA / KernelPCA / None; LDA is Classification-only).
ABBREV_DIMENSIONALITY_REDUCTION: Dict[str, str] = {
    'None': 'None',
    'Principal Component Analysis': 'PCA',
    'Independent Component Analysis': 'ICA',
    'Kernel Principal Component Analysis': 'KPCA',
    'Linear Discriminant Analysis': 'LDA',
}

ABBREV_OUTLIER: Dict[str, str] = {
    'None': 'None',
    'Interquartile Range': 'IQR',
    'Z-Score': 'Z-Sc',
    'Modified Z-Score': 'ModZ',
    'Isolation Forest': 'IsoF',
    'Local Outlier Factor': 'LOF',
    'DBSCAN': 'DBSCAN',
    'One-Class SVM': 'OCSVM',
}

ABBREV_CLASSIFICATION_METRICS: Dict[str, str] = {
    'Accuracy': 'Acc',
    'Balanced Accuracy': 'BalAcc',
    'Sensitivity': 'Sens',
    'Specificity': 'Spec',
    'NPV': 'NPV',
    'Negative Predictive Value': 'NPV',
    'Negative Predictive Value (NPV)': 'NPV',
    'ROC-AUC': 'AUC',
    'ROC-AUC OvO': 'AUC-OvO',
    'ROC-AUC Micro': 'AUC-μ',
    'Precision': 'Prec',
    'Precision (PPV)': 'Prec',
    'Recall': 'Rec',
    'Recall (Sensitivity)': 'Rec',
    'F1-score': 'F1',
    'Log Loss': 'LogLoss',
    'Brier Score': 'Brier',
    'ECE': 'ECE',
    'MCC': 'MCC',
    "Cohen's Kappa": 'Kappa',
}

ABBREV_REGRESSION_METRICS: Dict[str, str] = {
    'MAE': 'MAE',
    'MedAE': 'MedAE',
    'Max Error': 'MaxErr',
    'MSE': 'MSE',
    'RMSE': 'RMSE',
    'MSLE': 'MSLE',
    'RMSLE': 'RMSLE',
    'R2': 'R²',
    'R²': 'R²',
    'Adjusted R²': 'AdjR²',
    'Explained Variance': 'ExpVar',
    'Pearson Corr': 'Pearson',
    'Spearman Corr': 'Spearman',
    'CCC': 'CCC',
    'Mean Residual (Bias)': 'Bias',
    'MAPE': 'MAPE',
    'sMAPE': 'sMAPE',
}

ABBREV_SURVIVAL_METRICS: Dict[str, str] = {
    'Harrell C-index': 'C-index',
    'Uno C-index': 'Uno C',
    'Integrated Brier Score': 'IBS',
    'Mean Calibration': 'MeanCal',
    'Calibration Slope': 'CalSlope',
    'Integrated Calibration Index': 'ICI',
    'RSF OOB C-index': 'RSF OOB',
}

ABBREV_CLUSTERING_METRICS: Dict[str, str] = {
    'Silhouette Score': 'Sil',
    'Calinski-Harabasz Index': 'CH',
    'Davies-Bouldin Index': 'DB',
    'Dunn Index': 'Dunn',
    'Inertia (WCSS)': 'Inertia',
    'BIC': 'BIC',
    'AIC': 'AIC',
    'Log-Likelihood': 'LL',
    'Cluster Size Balance': 'SizeBal',
    'Cluster Size Imbalance': 'SizeImb',
    'Core Points': 'CorePts',
    'Border Points': 'BordPts',
    'Noise Points': 'NoisePts',
    'Core Fraction': 'CoreFrac',
    'Border Fraction': 'BordFrac',
}

ABBREV_SPLITS: Dict[str, str] = {
    'TRAIN': 'Trn',
    'TEST': 'Tst',
    'EXTERNAL': 'Ext',
    'Train': 'Trn',
    'Test': 'Tst',
    'External': 'Ext',
}

PLOT_AXIS_METRIC_OVERRIDES: Dict[str, str] = {
    'Harrell C-index': 'C-idx',
    'R²': 'R²',
}

PIPELINE_STAGE_SEPARATOR = ' | '
LABELED_NAME_SEPARATOR = ' · '  # legacy; labeled display uses ``Full (ABBR)``

PIPELINE_MODE_MODEL_COLUMNS: Dict[str, str] = {
    'classification': 'Classifier',
    'regression': 'Regressor',
    'survival': 'Survival Model',
    'clustering': 'Clustering Model',
}

PIPELINE_CONFIG_COLUMNS: Tuple[str, ...] = (
    'Cleaning Method',
    'Feature Selection',
    'Imputation Algorithm',
    'Scaling Method',
)

# Results / plot / filename stage order (matches search pipeline implementation).
PIPELINE_LABEL_STAGE_COLUMNS: Tuple[str, ...] = (
    'Cleaning Method',
    'Imputation Algorithm',
    'Scaling Method',
    'Feature Selection',
)

# DR comes after Feature Selection in every task's stage list (survival only when active).
PIPELINE_CLUSTERING_DR_COLUMN = 'Dimensionality Reduction'

_SCALING_ALIASES: Dict[str, str] = {
    'StandardScaler': 'Standard Scaler',
    'MinMaxScaler': 'Min-Max Scaler',
    'RobustScaler': 'Robust Scaler',
    'MaxAbsScaler': 'Max Absolute Scaler',
    'PowerTransformer': 'Power Transformer',
    'QuantileTransformer': 'Quantile Transformer',
    'Normalizer': 'Normalizer',
}

_IMPUTATION_DROPDOWN_ALIASES: Dict[str, str] = {
    'Matrix Completion': 'Matrix Completion',
    'Iterative Imputation': 'Iterative Imputation',
    'MissForest Imputation': 'MissForest Imputation',
}

_CATEGORY_TABLES: Dict[str, Mapping[str, str]] = {
    'classifier': ABBREV_CLASSIFIERS,
    'regressor': ABBREV_REGRESSORS,
    'survival_model': ABBREV_SURVIVAL_MODELS,
    'clustering_model': ABBREV_CLUSTERING_MODELS,
    'imputation': ABBREV_IMPUTATION,
    'imputation_strategy': ABBREV_IMPUTATION_STRATEGY,
    'scaling': ABBREV_SCALING,
    'feature_selection': ABBREV_FEATURE_SELECTION,
    'dimensionality_reduction': ABBREV_DIMENSIONALITY_REDUCTION,
    'cleaning': ABBREV_OUTLIER,
    'outlier': ABBREV_OUTLIER,
}

_METRIC_PIPE_PATTERN = re.compile(
    r'^\s*(?P<base>.+?)\s*(?:\|\s*(?P<pipe_split>Train|Test|External))?\s*$',
    re.IGNORECASE,
)
_METRIC_SPLIT_PATTERN = re.compile(
    r'^(?P<base>.+?)\s+(?P<split>Train|Test|External)\s*$',
    re.IGNORECASE,
)

_STRATEGY_READABLE: Dict[str, str] = {
    'mean': 'mean',
    'median': 'median',
    'most_frequent': 'mode',
    'constant': 'constant',
}

_SIMPLE_IMPUTATION_PREFIX = 'Simple Imputation_'
_LEGACY_SIMPLE_PREFIX = 'simple_'

MAX_FILENAME_STEM_LEN = 200


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_canonical_name(name: Optional[str]) -> str:
    """Map CSV/GUI alias strings to the canonical full name used in search code."""
    if name is None:
        return ''
    raw = str(name).strip()
    if not raw:
        return ''

    if raw in _SCALING_ALIASES:
        return _SCALING_ALIASES[raw]

    if raw in _IMPUTATION_DROPDOWN_ALIASES:
        return _IMPUTATION_DROPDOWN_ALIASES[raw]

    if raw.startswith(_LEGACY_SIMPLE_PREFIX):
        strategy = raw[len(_LEGACY_SIMPLE_PREFIX):]
        return f'{_SIMPLE_IMPUTATION_PREFIX}{strategy}'

    for sklearn_prefix, canonical in (
        ('PowerTransformer_', 'Power Transformer'),
        ('QuantileTransformer_', 'Quantile Transformer'),
        ('Normalizer_', 'Normalizer'),
    ):
        if raw.startswith(sklearn_prefix):
            return canonical

    return raw


def _lookup_in_tables(name: str, category: Optional[str] = None) -> Optional[str]:
    if category:
        table = _CATEGORY_TABLES.get(category)
        if table and name in table:
            return table[name]
        return None

    for table in _CATEGORY_TABLES.values():
        if name in table:
            return table[name]
    return None


# ---------------------------------------------------------------------------
# Core abbreviate helpers
# ---------------------------------------------------------------------------

def abbreviate_imputation_label(name: Optional[str]) -> str:
    """Abbreviate imputation method, including simple-imputation strategy suffixes."""
    normalized = normalize_canonical_name(name)
    if not normalized:
        return 'N/A'

    if normalized.startswith(_SIMPLE_IMPUTATION_PREFIX):
        base, strategy = normalized.split('_', 1)
        base_abbrev = ABBREV_IMPUTATION.get(base, base)
        strategy_abbrev = ABBREV_IMPUTATION_STRATEGY.get(strategy, strategy)
        return f'{base_abbrev}_{strategy_abbrev}'

    for method_name, abbrev in ABBREV_IMPUTATION.items():
        if normalized == method_name:
            return abbrev
        prefix = f'{method_name}_'
        if normalized.startswith(prefix):
            suffix = normalized[len(method_name) + 1:]
            suffix_norm = normalize_canonical_name(suffix)
            if (
                suffix == method_name
                or suffix_norm == method_name
                or suffix in ABBREV_IMPUTATION
                or suffix_norm in ABBREV_IMPUTATION
            ):
                return abbrev
            if suffix in ABBREV_IMPUTATION_STRATEGY:
                return f'{abbrev}_{ABBREV_IMPUTATION_STRATEGY[suffix]}'
            return f'{abbrev}_{suffix}'

    return normalized


def abbreviate(
    name: Optional[str],
    *,
    category: Optional[str] = None,
) -> str:
    """Return the short code for a single canonical component name."""
    normalized = normalize_canonical_name(name)
    if not normalized:
        return 'N/A'

    if (
        category == 'imputation'
        or normalized.startswith(_SIMPLE_IMPUTATION_PREFIX)
        or normalized.startswith(_LEGACY_SIMPLE_PREFIX)
        or normalized in ABBREV_IMPUTATION
    ):
        return abbreviate_imputation_label(normalized)

    found = _lookup_in_tables(normalized, category)
    if found:
        return found

    return normalized


def abbreviate_split(split: Optional[str]) -> str:
    """Abbreviate Train/Test/External split labels."""
    token = (split or '').strip()
    if not token:
        return ''
    return ABBREV_SPLITS.get(token, ABBREV_SPLITS.get(token.upper(), token))


def _abbreviate_metric_base(base: str) -> str:
    for table in (
        ABBREV_SURVIVAL_METRICS,
        ABBREV_CLASSIFICATION_METRICS,
        ABBREV_REGRESSION_METRICS,
        ABBREV_CLUSTERING_METRICS,
    ):
        if base in table:
            return table[base]
    return PLOT_AXIS_METRIC_OVERRIDES.get(base, base)


def abbreviate_metric_column(column_name: Optional[str]) -> str:
    """Abbreviate a metric column header such as ``Accuracy Train`` or ``Harrell C-index | Test``."""
    raw = (column_name or '').strip()
    if not raw:
        return ''

    if '|' in raw:
        pipe_match = _METRIC_PIPE_PATTERN.match(raw)
        if pipe_match and pipe_match.group('pipe_split'):
            base = _abbreviate_metric_base(pipe_match.group('base').strip())
            split = pipe_match.group('pipe_split')
            return f'{base} | {abbreviate_split(split)}'

    split_match = _METRIC_SPLIT_PATTERN.match(raw)
    if split_match:
        base = _abbreviate_metric_base(split_match.group('base').strip())
        split = split_match.group('split')
        return f'{base} {abbreviate_split(split)}'

    return _abbreviate_metric_base(raw)


_COLUMN_CATEGORY: Dict[str, str] = {
    'Feature Selection': 'feature_selection',
    'Dimensionality Reduction': 'dimensionality_reduction',
    'Scaling Method': 'scaling',
    'Scaling': 'scaling',
    'Classifier': 'classifier',
    'Regressor': 'regressor',
    'Survival Model': 'survival_model',
    'Clustering Model': 'clustering_model',
    'Imputation Algorithm': 'imputation',
    'Imputation': 'imputation',
    'Cleaning Method': 'cleaning',
    'cleaning_method': 'cleaning',
}


def _is_imputation_value(value: Optional[str]) -> bool:
    raw = _pipeline_cell_text(value)
    if not raw:
        return False
    normalized = normalize_canonical_name(raw)
    return (
        normalized.startswith(_SIMPLE_IMPUTATION_PREFIX)
        or raw.startswith(_LEGACY_SIMPLE_PREFIX)
        or normalized in ABBREV_IMPUTATION
        or any(normalized.startswith(f'{method}_') for method in ABBREV_IMPUTATION)
    )


def format_imputation_display_abbrev(name: Optional[str]) -> str:
    """Results/plot imputation token, e.g. ``SimpImp(med)`` or ``KNNImp``."""
    normalized = normalize_canonical_name(name)
    if not normalized:
        return 'N/A'

    if normalized.startswith(_SIMPLE_IMPUTATION_PREFIX):
        strategy = normalized.split('_', 1)[1]
        short = ABBREV_IMPUTATION_STRATEGY.get(strategy, strategy)
        return f'SimpImp({short})'

    for method_name, abbrev in ABBREV_IMPUTATION.items():
        if normalized == method_name:
            return abbrev
        prefix = f'{method_name}_'
        if normalized.startswith(prefix):
            suffix = normalized[len(method_name) + 1:]
            suffix_norm = normalize_canonical_name(suffix)
            if (
                suffix == method_name
                or suffix_norm == method_name
                or suffix in ABBREV_IMPUTATION
                or suffix_norm in ABBREV_IMPUTATION
            ):
                return abbrev
            if suffix in ABBREV_IMPUTATION_STRATEGY or suffix in _STRATEGY_READABLE:
                short = ABBREV_IMPUTATION_STRATEGY.get(
                    suffix, _STRATEGY_READABLE.get(suffix, suffix),
                )
                return f'{abbrev}({short})'
            return abbrev

    return normalized


def abbreviate_pipeline_component(
    value: Optional[str],
    column: Optional[str] = None,
    mode: Optional[str] = None,
) -> str:
    """Compact pipeline token for filenames (underscore-separated stems)."""
    _ = mode  # reserved for mode-specific overrides
    category = _COLUMN_CATEGORY.get(column or '', None)
    if category == 'imputation' or (category is None and _is_imputation_value(value)):
        return abbreviate_imputation_label(value)
    return abbreviate(value, category=category)


def format_pipeline_component_display(
    value: Optional[str],
    column: Optional[str] = None,
    mode: Optional[str] = None,
) -> str:
    """Abbreviation-only label for one pipeline stage (Results / plots)."""
    _ = mode
    if column in (
        'Cleaning Method', 'Scaling Method', 'Feature Selection', 'Dimensionality Reduction',
    ):
        # A missing/NaN cell for these stages is a real skip / keep-all
        # choice (pandas reads the literal method name ``None`` as NA), not
        # missing data, so restore it the same way pipeline labels do.
        raw = _pipeline_stage_text({column: value}, column)
    else:
        raw = _pipeline_cell_text(value)
    if not raw or raw in ('N/A', 'Unknown'):
        return raw or 'N/A'

    # Keep-all / skip methods: distinguish from omitted/unused stages.
    if column == 'Cleaning Method' and raw.lower() == 'none':
        return 'No cleaning'
    if column == 'Scaling Method' and raw.lower() == 'none':
        return 'No scaling'
    if column == 'Feature Selection' and raw.lower() == 'none':
        return 'No selection'
    if column == 'Dimensionality Reduction' and raw.lower() == 'none':
        return 'No DR'

    category = _COLUMN_CATEGORY.get(column or '', None)
    if category == 'imputation' or (category is None and _is_imputation_value(raw)):
        return format_imputation_display_abbrev(raw)
    return abbreviate(raw, category=category)


_GUI_LABEL_SUFFIX = re.compile(r'^(.+?)\s*\(([^)]+)\)\s*$')

_IMPUTATION_FILTER_ALIASES: Dict[str, str] = {
    'knn_imputer': 'K-Nearest Neighbors Imputation',
    'matrix completion': 'Matrix Completion',
    'iterative': 'Iterative Imputation',
    'missforest': 'MissForest Imputation',
}


def canonical_imputation_filter_value(name: Optional[str]) -> str:
    """Normalize imputation filter tokens from Results dropdowns and CSV."""
    token = (name or '').strip()
    if not token:
        return ''
    if token.startswith('simple_'):
        strategy = token.split('_', 1)[1]
        return f'{_SIMPLE_IMPUTATION_PREFIX}{strategy}'
    if token in _IMPUTATION_FILTER_ALIASES:
        return _IMPUTATION_FILTER_ALIASES[token]
    return normalize_canonical_name(token) or token


def _format_gui_single_label(full: str, category: Optional[str] = None) -> str:
    """Format one canonical method name as ``Full Name (ABBR)``."""
    text = (full or '').strip()
    if not text or text in ('N/A', 'Unknown'):
        return text

    existing = _GUI_LABEL_SUFFIX.match(text)
    if existing:
        head = existing.group(1).strip()
        suffix = existing.group(2).strip()
        if suffix == abbreviate(text, category=category):
            return text
        if _lookup_in_tables(head, category) or _lookup_in_tables(head):
            return text

    if category == 'imputation_strategy':
        readable = _STRATEGY_READABLE.get(text, text)
        abbr = abbreviate(text, category='imputation_strategy')
        if not abbr or abbr == readable:
            return readable
        return f'{readable} ({abbr})'

    abbr = abbreviate(text, category=category)
    if not abbr or abbr == text:
        return text
    return f'{text} ({abbr})'


def format_gui_method_label(name: Optional[str], category: Optional[str] = None) -> str:
    """
    GUI configuration label: ``Interquartile Range (IQR)``.

    Internal pipeline logic should still use the canonical full name from
    :func:`canonical_method_from_gui_label`.
    """
    if category == 'imputation':
        canonical = canonical_imputation_filter_value(name)
        if canonical.startswith(_SIMPLE_IMPUTATION_PREFIX):
            strategy = canonical.split('_', 1)[1]
            method_text = _format_gui_single_label('Simple Imputation', 'imputation')
            strategy_text = _format_gui_single_label(strategy, 'imputation_strategy')
            return f'{method_text}, {strategy_text}'
        full = normalize_canonical_name(canonical) or canonical
        return _format_gui_single_label(full, 'imputation')

    full = normalize_canonical_name(name)
    if not full:
        return str(name or '').strip()
    return _format_gui_single_label(full, category)


def canonical_method_from_gui_label(
    display: Optional[str],
    category: Optional[str] = None,
) -> str:
    """Map GUI display text back to the canonical method name used in pipelines."""
    text = (display or '').strip()
    if not text:
        return ''

    if category == 'imputation':
        return canonical_imputation_filter_value(text)

    match = _GUI_LABEL_SUFFIX.match(text)
    if match:
        head = normalize_canonical_name(match.group(1).strip()) or match.group(1).strip()
        suffix = match.group(2).strip()
        # Display / combo label for keep-all FS: ``No selection``.
        if (
            category == 'feature_selection'
            and head.lower() == 'fs'
            and suffix.lower() == 'none'
        ):
            return 'None'
        # Display label for skip-scaling: ``No scaling``.
        if (
            category == 'scaling'
            and head.lower() == 'scale'
            and suffix.lower() == 'none'
        ):
            return 'None'
        if _lookup_in_tables(head, category) or _lookup_in_tables(head):
            return head
        resolved = full_name_from_abbrev(suffix, category)
        if resolved:
            return resolved
        return head

    return normalize_canonical_name(text) or text


def gui_combo_canonical_value(combo) -> str:
    """Read the canonical method name stored on a QComboBox item."""
    if combo is None:
        return ''
    data = combo.currentData()
    if data is not None and str(data).strip():
        return str(data).strip()
    return canonical_method_from_gui_label(combo.currentText())


def populate_gui_method_combo(
    combo,
    items: Sequence[str],
    category: Optional[str],
    *,
    preferred: Optional[str] = None,
    canonicalize: Optional[Any] = None,
) -> None:
    """
    Fill a QComboBox with ``Full Name (ABBR)`` labels and canonical userData.

    ``canonicalize`` may be a callable applied to each item before formatting.
    """
    if combo is None:
        return

    cleaned: List[str] = []
    seen = set()
    for item in items:
        raw = str(item).strip()
        if not raw or raw.lower() == 'nan':
            continue
        canonical = canonicalize(raw) if canonicalize else (
            canonical_method_from_gui_label(raw, category) or normalize_canonical_name(raw) or raw
        )
        if canonical in seen:
            continue
        seen.add(canonical)
        cleaned.append(canonical)

    if not cleaned:
        return

    preferred_canonical = None
    if preferred:
        preferred_canonical = (
            canonicalize(preferred) if canonicalize else (
                canonical_method_from_gui_label(preferred, category)
                or normalize_canonical_name(preferred)
                or preferred
            )
        )

    current_data = combo.currentData()
    current_canonical = (
        str(current_data).strip()
        if current_data is not None and str(current_data).strip()
        else canonical_method_from_gui_label(combo.currentText(), category)
    )

    combo.blockSignals(True)
    combo.clear()
    for canonical in cleaned:
        if category == 'imputation':
            label = format_gui_method_label(canonical, 'imputation')
        else:
            label = format_gui_method_label(canonical, category)
        combo.addItem(label, canonical)

    pick = preferred_canonical or current_canonical
    if pick in cleaned:
        combo.setCurrentIndex(cleaned.index(pick))
    else:
        combo.setCurrentIndex(0)
    combo.blockSignals(False)


def model_gui_category_for_mode(mode: Optional[str]) -> str:
    """GUI abbreviation category for the active ML task model combo."""
    mode_key = normalize_results_mode(mode)
    return {
        'classification': 'classifier',
        'regression': 'regressor',
        'survival': 'survival_model',
        'clustering': 'clustering_model',
    }.get(mode_key, 'classifier')


def format_labeled_name(
    name: Optional[str],
    *,
    category: Optional[str] = None,
    column: Optional[str] = None,
    mode: Optional[str] = None,
) -> str:
    """Abbreviation-only display for a single pipeline component."""
    if column:
        return format_pipeline_component_display(name, column=column, mode=mode)
    raw = (name or '').strip()
    if not raw or raw in ('N/A', 'Unknown'):
        return raw or 'N/A'
    if category == 'imputation' or (category is None and _is_imputation_value(raw)):
        return format_imputation_display_abbrev(raw)
    if category:
        return abbreviate(raw, category=category)
    return abbreviate(raw)


def format_pipeline_component_labeled(
    value: Optional[str],
    column: Optional[str] = None,
    mode: Optional[str] = None,
) -> str:
    """Abbreviation-only display for one pipeline stage."""
    return format_pipeline_component_display(value, column=column, mode=mode)


_MISSING_PIPELINE_CELL_TOKENS = frozenset({'nan', '<na>', 'nat'})


def _is_missing_pipeline_cell(value: Any) -> bool:
    """True for pandas NA, float NaN, and the strings ``nan`` / ``<NA>`` / ``NaT``.

    The method name ``None`` is *not* missing: search writes that literal, and
    ``pandas.read_csv`` is what turns it into NA.
    """
    if value is None:
        return True
    try:
        if value != value:  # NaN
            return True
    except Exception:
        pass
    text = str(value).strip()
    if not text:
        return True
    return text.lower() in _MISSING_PIPELINE_CELL_TOKENS


def _pipeline_cell_text(value: Any) -> str:
    """Plain text for a CSV pipeline cell; pandas NA / NaN become ``''``."""
    if _is_missing_pipeline_cell(value):
        return ''
    return str(value).strip()


def restore_feature_selection_method_name(value: Any) -> str:
    """Map pandas-NA Feature Selection cells back to the canonical method ``None``."""
    text = _pipeline_cell_text(value)
    return text if text else 'None'


def restore_dimensionality_reduction_method_name(value: Any) -> str:
    """Map pandas-NA Dimensionality Reduction cells back to canonical ``None``."""
    text = _pipeline_cell_text(value)
    return text if text else 'None'


def restore_cleaning_method_name(value: Any) -> str:
    """Map pandas-NA Cleaning Method cells back to the canonical method ``None``."""
    text = _pipeline_cell_text(value)
    return text if text else 'None'


def restore_scaling_method_name(value: Any) -> str:
    """Map pandas-NA Scaling Method cells back to the canonical method ``None``."""
    text = _pipeline_cell_text(value)
    return text if text else 'None'


def _pipeline_stage_text(data: Mapping[str, Any], column: str) -> str:
    """Stage string for labels / filename stems.

    Feature Selection / Dimensionality Reduction cells that pandas read as NA
    are restored to ``None``. Cleaning Method does the same for NA / explicit
    ``None``, but an empty cleaning cell stays ``N/A`` (omitted) so rows that
    never set cleaning do not gain ``No cleaning``.
    """
    if column == 'Cleaning Method' and column in data:
        raw = data.get(column)
        text = _pipeline_cell_text(raw)
        if text:
            return text
        # pandas NA / NaN read from CSV ``None``, not an unset empty string.
        if raw is not None and not isinstance(raw, str):
            return 'None'
        return 'N/A'
    if column == 'Scaling Method' and column in data:
        raw = data.get(column)
        if _is_missing_pipeline_cell(raw):
            return 'None'
        text = _pipeline_cell_text(raw)
        return text or 'None'
    if column in ('Feature Selection', 'Dimensionality Reduction') and column in data:
        raw = data.get(column)
        if _is_missing_pipeline_cell(raw):
            return 'None'
        text = _pipeline_cell_text(raw)
        return text or 'None'
    # The stage list includes DR; a missing cell means no DR.
    if column == 'Dimensionality Reduction':
        return 'None'
    return _pipeline_cell_text(data.get(column)) or 'N/A'


def is_unused_pipeline_stage_value(value: Any, column: Optional[str] = None) -> bool:
    """True for empty, N/A, and descriptive ``N/A (not used)`` placeholders.

    Cleaning / Scaling / Feature Selection / Dimensionality Reduction ``None``
    are real skip / keep-all choices and must stay visible in pipeline names.
    """
    text = _pipeline_cell_text(value)
    if not text:
        return True
    lowered = text.lower()
    if lowered in ('n/a', 'unknown'):
        return True
    if lowered == 'none':
        return column not in (
            'Cleaning Method',
            'Scaling Method',
            'Feature Selection',
            'Dimensionality Reduction',
        )
    if lowered.startswith('n/a'):
        return True
    if 'not used' in lowered:
        return True
    return False


def _pipeline_stage_value_present(value: Any, column: Optional[str] = None) -> bool:
    return not is_unused_pipeline_stage_value(value, column=column)


def _pipeline_label_stage_columns(mode: str, *, include_model: bool = True) -> List[str]:
    """
    Ordered CSV columns for pipeline labels / filename stems.

    Order: Cleaning, Imputation, Scaling, Feature Selection,
    [Dimensionality Reduction], Model. Survival includes DR only when active
    (see ``_skip_inactive_survival_dr``) so pre-DR survival stems stay valid.
    """
    columns = list(PIPELINE_LABEL_STAGE_COLUMNS)
    mode_key = normalize_results_mode(mode)
    if mode_key in ('clustering', 'regression', 'classification', 'survival'):
        columns.append(PIPELINE_CLUSTERING_DR_COLUMN)
    if include_model:
        model_col = PIPELINE_MODE_MODEL_COLUMNS.get(mode_key)
        if model_col:
            columns.append(model_col)
    return columns


def _skip_inactive_survival_dr(mode: str, column: str, value: Any) -> bool:
    """Survival omits DR from labels/stems unless a DR method was used."""
    if column != PIPELINE_CLUSTERING_DR_COLUMN:
        return False
    if normalize_results_mode(mode) != 'survival':
        return False
    text = _pipeline_cell_text(value).lower()
    return not text or text == 'none' or is_unused_pipeline_stage_value(value, column=column)


def format_pipeline_row_labeled(
    data: Mapping[str, Any],
    mode: str,
    *,
    include_model: bool = True,
    separator: str = PIPELINE_STAGE_SEPARATOR,
) -> str:
    """Full pipeline label: ``IQR | SimpImp(med) | StdSc | SKB | LR``."""
    parts: List[str] = []
    model_columns = set(PIPELINE_MODE_MODEL_COLUMNS.values())
    for column in _pipeline_label_stage_columns(mode, include_model=include_model):
        value = _pipeline_stage_text(data, column)
        if column not in model_columns and not _pipeline_stage_value_present(value, column=column):
            continue
        if _skip_inactive_survival_dr(mode, column, value):
            continue
        parts.append(format_pipeline_component_display(value, column, mode))
    return separator.join(parts)


def abbreviate_pipeline_row(
    data: Mapping[str, Any],
    mode: str,
    *,
    include_model: bool = True,
    separator: str = PIPELINE_STAGE_SEPARATOR,
) -> str:
    """Compact pipeline code string for filenames and plot cache keys."""
    parts: List[str] = []
    for column in _pipeline_label_stage_columns(mode, include_model=include_model):
        value = _pipeline_stage_text(data, column)
        if column == 'Cleaning Method' and not _pipeline_stage_value_present(value, column=column):
            continue
        if _skip_inactive_survival_dr(mode, column, value):
            continue
        parts.append(abbreviate_pipeline_component(value, column, mode))
    return separator.join(parts)


PIPELINE_CONFIG_PARAM_COLUMNS: Dict[str, str] = {
    'Classifier': 'Classifier',
    'Regressor': 'Regressor',
    'Survival Model': 'Survival Model',
    'Clustering Model': 'Clustering Model',
    'Feature Selection': 'Feature Selection',
    'Dimensionality Reduction': 'Dimensionality Reduction',
    'Imputation Algorithm': 'Imputation Algorithm',
    'Imputation': 'Imputation Algorithm',
    'Scaling Method': 'Scaling Method',
    'Scaling': 'Scaling Method',
    'Cleaning Method': 'Cleaning Method',
    'cleaning_method': 'Cleaning Method',
    'imputation_method': 'Imputation Algorithm',
    'feature_selection': 'Feature Selection',
    'dimensionality_reduction': 'Dimensionality Reduction',
    'scaling_method': 'Scaling Method',
    'classifier': 'Classifier',
    'regressor': 'Regressor',
    'survival_model': 'Survival Model',
    'clustering_model': 'Clustering Model',
}

_JSON_MODEL_KEYS: Dict[str, Tuple[str, str]] = {
    'classification': ('classifier', 'Classifier'),
    'regression': ('regressor', 'Regressor'),
    'survival': ('survival_model', 'Survival Model'),
    'clustering': ('clustering_model', 'Clustering Model'),
}

_METRIC_PAREN_PATTERN = re.compile(
    r'^(.+?)\s*\((train|test|external)\)\s*$',
    re.IGNORECASE,
)


def normalize_results_mode(current_mode: Optional[str]) -> str:
    """Map GUI ``current_mode`` to a pipeline abbreviation mode key."""
    mode = (current_mode or 'classification').strip().lower()
    if mode in PIPELINE_MODE_MODEL_COLUMNS:
        return mode
    return 'classification'


def _nonempty_pipeline_stage_text(value: Any) -> str:
    """Return a usable stage string, or '' for missing / N/A / NaN cells.

    ``None`` is a valid Feature Selection method and must not be wiped here.
    """
    text = _pipeline_cell_text(value)
    if not text or text.lower() in ('n/a', 'unknown'):
        return ''
    return text


def prepare_pipeline_row_data(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize CSV/JSON row keys for pipeline label helpers."""
    row = dict(data)
    if not row.get('Cleaning Method') and row.get('cleaning_method'):
        row['Cleaning Method'] = row['cleaning_method']
    if not row.get('Imputation Algorithm') and row.get('Imputation'):
        row['Imputation Algorithm'] = row['Imputation']
    if not row.get('Scaling Method') and row.get('Scaling'):
        row['Scaling Method'] = row['Scaling']
    if 'Scaling Method' in row or 'scaling_method' in row or 'Scaling' in row:
        scale_raw = row.get('Scaling Method')
        if _is_missing_pipeline_cell(scale_raw):
            alias = (
                _nonempty_pipeline_stage_text(row.get('scaling_method'))
                or _nonempty_pipeline_stage_text(row.get('Scaling'))
            )
            row['Scaling Method'] = alias or 'None'
        else:
            row['Scaling Method'] = _pipeline_cell_text(scale_raw)
    # Fill standard columns from aliases (survival_model or Model map to
    # Survival Model) without copying across task types.
    for src, dest in PIPELINE_CONFIG_PARAM_COLUMNS.items():
        if src == dest:
            continue
        if not _nonempty_pipeline_stage_text(row.get(dest)):
            alias = _nonempty_pipeline_stage_text(row.get(src))
            if alias:
                row[dest] = alias
    if not _nonempty_pipeline_stage_text(row.get('Survival Model')):
        generic = _nonempty_pipeline_stage_text(row.get('Model'))
        if generic:
            row['Survival Model'] = generic
    if 'Cleaning Method' in row or 'cleaning_method' in row:
        clean_raw = row.get('Cleaning Method')
        text = _pipeline_cell_text(clean_raw)
        if text:
            row['Cleaning Method'] = text
        else:
            alias = _nonempty_pipeline_stage_text(row.get('cleaning_method'))
            if alias:
                row['Cleaning Method'] = alias
            elif clean_raw is not None and not isinstance(clean_raw, str):
                # pandas NA from CSV ``None``
                row['Cleaning Method'] = 'None'
            else:
                # Unset empty cleaning: omit from pipeline names.
                row.pop('Cleaning Method', None)
    if 'Feature Selection' in row or 'feature_selection' in row:
        fs_raw = row.get('Feature Selection')
        if _is_missing_pipeline_cell(fs_raw):
            alias = _nonempty_pipeline_stage_text(row.get('feature_selection'))
            row['Feature Selection'] = alias or 'None'
        else:
            row['Feature Selection'] = _pipeline_cell_text(fs_raw)
    if 'Dimensionality Reduction' in row or 'dimensionality_reduction' in row:
        dr_raw = row.get('Dimensionality Reduction')
        if _is_missing_pipeline_cell(dr_raw):
            alias = _nonempty_pipeline_stage_text(row.get('dimensionality_reduction'))
            row['Dimensionality Reduction'] = alias or 'None'
        else:
            row['Dimensionality Reduction'] = _pipeline_cell_text(dr_raw)
    return row


def combine_imputation_method_strategy(
    method: Optional[str],
    strategy: Optional[str],
) -> str:
    """Build the combined imputation token used in CSV rows and exports."""
    method_text = (method or '').strip()
    strategy_text = (strategy or '').strip()
    if not method_text:
        return 'N/A'
    if not strategy_text or strategy_text == method_text or method_text.endswith(f'_{strategy_text}'):
        return method_text
    return f'{method_text}_{strategy_text}'


def specific_config_to_pipeline_data(
    specific_config: Mapping[str, Any],
    mode: str,
) -> Dict[str, Any]:
    """Convert JSON ``specific_combination`` fields to a CSV-like pipeline row."""
    mode_key = normalize_results_mode(mode)
    json_key, column = _JSON_MODEL_KEYS[mode_key]
    model_value = (
        specific_config.get(json_key)
        or specific_config.get('classifier')
        or specific_config.get('regressor')
        or specific_config.get('survival_model')
        or specific_config.get('clustering_model')
        or 'N/A'
    )
    return prepare_pipeline_row_data({
        column: model_value,
        'Cleaning Method': specific_config.get('cleaning_method', ''),
        'Feature Selection': specific_config.get('feature_selection', 'N/A'),
        'Dimensionality Reduction': specific_config.get(
            'dimensionality_reduction',
            specific_config.get('Dimensionality Reduction', ''),
        ),
        'Scaling Method': specific_config.get('scaling_method', 'N/A'),
        'Imputation Algorithm': combine_imputation_method_strategy(
            specific_config.get('imputation_method', ''),
            specific_config.get('imputation_strategy', ''),
        ),
    })


def format_results_pipeline_header(
    data: Mapping[str, Any],
    mode: str,
) -> str:
    """Abbreviation-only single-line pipeline header for Results cards."""
    row = prepare_pipeline_row_data(data)
    if normalize_results_mode(mode) == 'survival':
        model = str(row.get('Survival Model', '') or '').strip()
        if model in ('Kaplan-Meier', 'Nelson-Aalen'):
            return model
    return format_pipeline_row_labeled(row, normalize_results_mode(mode))


def format_json_pipeline_header(
    specific_config: Mapping[str, Any],
    mode: str,
    *,
    include_cleaning: bool = True,
) -> str:
    """Abbreviation-only pipeline header from JSON ``specific_combination``."""
    _ = include_cleaning  # cleaning is included via specific_config_to_pipeline_data
    return format_results_pipeline_header(
        specific_config_to_pipeline_data(specific_config, mode),
        mode,
    )


def format_configuration_param_display(
    param_name: str,
    value: Any,
    mode: str,
) -> str:
    """Abbreviation-only configuration value for View Details / export."""
    if value is None:
        return 'N/A'
    text = str(value).strip()
    if not text or text in ('N/A', 'Unknown', 'nan'):
        return 'N/A'

    mode_key = normalize_results_mode(mode)
    if param_name in ('Cleaning Method', 'cleaning_method'):
        return format_pipeline_component_display(text, 'Cleaning Method', mode_key)

    column = PIPELINE_CONFIG_PARAM_COLUMNS.get(param_name)
    if column:
        return format_pipeline_component_display(text, column, mode_key)

    if param_name == 'Imputation Strategy':
        readable = _STRATEGY_READABLE.get(text, text)
        return readable

    return text


def abbreviate_results_metric_label(label: str) -> str:
    """Abbreviate metric labels on Results cards and in View Details."""
    raw = (label or '').strip()
    if not raw:
        return raw

    paren_match = _METRIC_PAREN_PATTERN.match(raw)
    if paren_match:
        base = _abbreviate_metric_base(paren_match.group(1).strip())
        split_token = abbreviate_split(paren_match.group(2))
        return f'{base} {split_token}'

    return abbreviate_metric_column(raw)


def format_results_metric_label_full(label: str) -> str:
    """Full metric label for Pipeline Combination Results cards (no abbreviation)."""
    raw = (label or '').strip()
    if not raw:
        return raw

    paren_match = _METRIC_PAREN_PATTERN.match(raw)
    if paren_match:
        base = paren_match.group(1).strip()
        split = paren_match.group(2).strip().title()
        return f'{base} {split}'

    if '|' in raw:
        pipe_match = _METRIC_PIPE_PATTERN.match(raw)
        if pipe_match and pipe_match.group('pipe_split'):
            base = pipe_match.group('base').strip()
            split = pipe_match.group('pipe_split').strip()
            return f'{base} {split}'

    split_match = _METRIC_SPLIT_PATTERN.match(raw)
    if split_match:
        base = split_match.group('base').strip()
        split = split_match.group('split').strip()
        return f'{base} {split}'

    return raw


def safe_pipeline_filename_stem(
    data: Mapping[str, Any],
    mode: str,
    *,
    include_model: bool = True,
) -> str:
    """Filesystem-safe abbreviated stem (underscore-separated, length-limited)."""
    raw = abbreviate_pipeline_row(
        data,
        mode,
        include_model=include_model,
        separator='_',
    )
    safe = re.sub(r'[^\w\-]+', '_', raw)
    safe = re.sub(r'_+', '_', safe).strip('_')
    if len(safe) > MAX_FILENAME_STEM_LEN:
        safe = safe[:MAX_FILENAME_STEM_LEN]
    return safe or 'pipeline'


def pipeline_filename_stem_candidates(data: Mapping[str, Any], mode: str) -> List[str]:
    """Exact file stems a pipeline's saved files can have: the current stem, then the
    stem of results saved before the cleaning method was part of it."""
    stems = [safe_pipeline_filename_stem(prepare_pipeline_row_data(data), mode)]
    legacy_row = {k: v for k, v in data.items() if k not in ('Cleaning Method', 'cleaning_method')}
    legacy = safe_pipeline_filename_stem(prepare_pipeline_row_data(legacy_row), mode)
    if legacy not in stems:
        stems.append(legacy)
    return stems


def format_imputation_stem_token(token: Optional[str]) -> str:
    """Display token for imputation segment of an export stem (e.g. ``SimpImp_med``)."""
    raw = (token or '').strip()
    if not raw or raw in ('N/A', 'Unknown'):
        return 'N/A'
    if '(' in raw:
        return raw
    if '_' not in raw:
        return raw

    base, strategy = raw.split('_', 1)
    strategy_by_abbrev = {v: k for k, v in ABBREV_IMPUTATION_STRATEGY.items()}
    if strategy in ABBREV_IMPUTATION_STRATEGY.values():
        short = strategy
    else:
        strategy_key = strategy_by_abbrev.get(strategy, strategy)
        short = ABBREV_IMPUTATION_STRATEGY.get(
            strategy_key, _STRATEGY_READABLE.get(strategy_key, strategy_key),
        )
    if base == 'SimpImp':
        return f'SimpImp({short})'
    return f'{base}({short})'


def _model_abbrev_token_set() -> set:
    tokens = set()
    for table in (
        ABBREV_CLASSIFIERS,
        ABBREV_REGRESSORS,
        ABBREV_SURVIVAL_MODELS,
        ABBREV_CLUSTERING_MODELS,
    ):
        tokens.update(table.values())
    return tokens


def format_export_stem_display(stem: Optional[str], mode: str = 'classification') -> str:
    """Convert underscore export stem to pipe display (implementation stage order)."""
    mode_key = normalize_results_mode(mode)
    raw = (stem or '').strip()
    if not raw or raw in ('N/A', 'Unknown'):
        return 'N/A'
    if PIPELINE_STAGE_SEPARATOR in raw:
        return raw

    tokens = [token for token in raw.split('_') if token]
    if len(tokens) < 4:
        return PIPELINE_STAGE_SEPARATOR.join(tokens) if tokens else 'N/A'

    model_abbrevs = _model_abbrev_token_set()
    cleaning_abbrevs = set(ABBREV_OUTLIER.values())
    dr_abbrevs = set(ABBREV_DIMENSIONALITY_REDUCTION.values())
    fs_abbrevs = set(ABBREV_FEATURE_SELECTION.values())
    scaling_abbrevs = set(ABBREV_SCALING.values())

    # New stems end with the model:
    # [Cleaning?] Impute... Scale FS Model
    # Clustering / Regression / Classification / Survival (active DR only): [Cleaning?] Impute... Scale FS DR Model
    # Require the last stages to look like Scale / FS / DR so legacy
    # Classification stems without a DR token (SimpImp_med_StdSc_SKB_LR)
    # keep the four-stage display.
    if tokens[-1] in model_abbrevs and tokens[0] not in model_abbrevs:
        model_token = tokens[-1]
        if mode_key in ('clustering', 'regression', 'classification', 'survival'):
            min_with_dr = 6 if tokens[0] in cleaning_abbrevs else 5
            if (
                len(tokens) >= min_with_dr
                and not (mode_key == 'survival' and tokens[-2] == 'None')
                and tokens[-2] in dr_abbrevs
                and tokens[-3] in fs_abbrevs
                and tokens[-4] in scaling_abbrevs
            ):
                dr_token = tokens[-2]
                feature_token = tokens[-3]
                scaling_token = tokens[-4]
                head = tokens[:-4]
                if head and head[0] in cleaning_abbrevs and len(head) > 1:
                    cleaning_token = head[0]
                    imputation_token = '_'.join(head[1:])
                    return PIPELINE_STAGE_SEPARATOR.join([
                        cleaning_token if cleaning_token != 'None' else 'No cleaning',
                        format_imputation_stem_token(imputation_token),
                        scaling_token if scaling_token != 'None' else 'No scaling',
                        feature_token if feature_token != 'None' else 'No selection',
                        dr_token if dr_token != 'None' else 'No DR',
                        model_token,
                    ])
                imputation_token = '_'.join(head)
                return PIPELINE_STAGE_SEPARATOR.join([
                    format_imputation_stem_token(imputation_token),
                    scaling_token if scaling_token != 'None' else 'No scaling',
                    feature_token if feature_token != 'None' else 'No selection',
                    dr_token if dr_token != 'None' else 'No DR',
                    model_token,
                ])
        feature_token = tokens[-2]
        scaling_token = tokens[-3]
        head = tokens[:-3]
        if head and head[0] in cleaning_abbrevs and len(head) > 1:
            cleaning_token = head[0]
            imputation_token = '_'.join(head[1:])
            return PIPELINE_STAGE_SEPARATOR.join([
                cleaning_token if cleaning_token != 'None' else 'No cleaning',
                format_imputation_stem_token(imputation_token),
                scaling_token if scaling_token != 'None' else 'No scaling',
                feature_token if feature_token != 'None' else 'No selection',
                model_token,
            ])
        imputation_token = '_'.join(head)
        return PIPELINE_STAGE_SEPARATOR.join([
            format_imputation_stem_token(imputation_token),
            scaling_token if scaling_token != 'None' else 'No scaling',
            feature_token if feature_token != 'None' else 'No selection',
            model_token,
        ])

    # Legacy stems start with the model: Model FS Impute... Scale
    model_token = tokens[0]
    feature_token = tokens[1]
    scaling_token = tokens[-1]
    imputation_token = '_'.join(tokens[2:-1])
    return PIPELINE_STAGE_SEPARATOR.join([
        model_token,
        feature_token if feature_token != 'None' else 'No selection',
        format_imputation_stem_token(imputation_token),
        scaling_token if scaling_token != 'None' else 'No scaling',
    ])


def pipeline_display_id_from_row(data: Mapping[str, Any], mode: str) -> str:
    """Abbreviated pipeline label for Results tables (``IQR | SimpImp(med) | StdSc | SKB | LR``)."""
    return format_results_pipeline_header(data, mode)


def pipeline_row_from_search_combo(
    mode: str,
    model: str,
    feature_selection: str,
    scaling_method: str,
    imputation_method: str,
    imputation_strategy: str = '',
    cleaning_method: Optional[str] = None,
    dimensionality_reduction: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a CSV-like pipeline row from search-loop components."""
    mode_key = normalize_results_mode(mode)
    _, column = _JSON_MODEL_KEYS[mode_key]
    imputation = combine_imputation_method_strategy(
        imputation_method,
        imputation_strategy,
    )
    row: Dict[str, Any] = {
        column: model,
        'Feature Selection': feature_selection,
        'Scaling Method': scaling_method,
        'Imputation Algorithm': imputation,
    }
    if mode_key in ('clustering', 'regression', 'classification', 'survival'):
        row['Dimensionality Reduction'] = (
            dimensionality_reduction
            if dimensionality_reduction is not None
            else 'None'
        )
    if cleaning_method is not None and str(cleaning_method).strip() != '':
        row['Cleaning Method'] = cleaning_method
    return prepare_pipeline_row_data(row)


def _legacy_sanitize_filename_part(value: Optional[str]) -> str:
    return str(value or '').strip().replace(' ', '_').replace('(', '').replace(')', '')


def legacy_search_export_filename_stem(
    mode: str,
    model: str,
    feature_selection: str,
    scaling_method: str,
    imputation_method: str,
    imputation_strategy: str = '',
) -> str:
    """Legacy Classification/Regression export stem (sanitized full names)."""
    parts = [
        _legacy_sanitize_filename_part(model),
        _legacy_sanitize_filename_part(feature_selection),
        _legacy_sanitize_filename_part(scaling_method),
        _legacy_sanitize_filename_part(imputation_method),
    ]
    if imputation_strategy:
        parts.append(_legacy_sanitize_filename_part(imputation_strategy))
    raw = '_'.join(p for p in parts if p)
    safe = re.sub(r'[^\w\-]+', '_', raw)
    safe = re.sub(r'_+', '_', safe).strip('_')
    if len(safe) > MAX_FILENAME_STEM_LEN:
        safe = safe[:MAX_FILENAME_STEM_LEN]
    return safe or 'pipeline'


def legacy_flat_export_basename_from_row(
    data: Mapping[str, Any],
    mode: str,
) -> str:
    """Legacy Survival/Clustering export stem (sanitized full-name parts)."""
    row = prepare_pipeline_row_data(data)
    mode_key = normalize_results_mode(mode)
    _, column = _JSON_MODEL_KEYS[mode_key]
    fs = row.get('Feature Selection')
    if 'Feature Selection' in row and _is_missing_pipeline_cell(fs):
        fs_text = 'None'
    else:
        fs_text = _pipeline_cell_text(fs)
    parts = [
        _pipeline_cell_text(row.get(column)),
        fs_text,
    ]
    if mode_key == 'clustering':
        dr = row.get('Dimensionality Reduction')
        if 'Dimensionality Reduction' in row and _is_missing_pipeline_cell(dr):
            dr_text = 'None'
        else:
            dr_text = _pipeline_cell_text(dr) or 'None'
        parts.append(dr_text)
    parts.extend((
        _pipeline_cell_text(row.get('Scaling Method')),
        _pipeline_cell_text(row.get('Imputation Algorithm')),
    ))
    raw = '_'.join(parts)
    safe = re.sub(r'[^\w\-]+', '_', raw)
    safe = re.sub(r'_+', '_', safe).strip('_')
    if len(safe) > MAX_FILENAME_STEM_LEN:
        safe = safe[:MAX_FILENAME_STEM_LEN]
    return safe or 'pipeline'


def pipeline_pkl_candidate_stems(
    data: Mapping[str, Any],
    mode: str,
    *,
    imputation_method: str = '',
    imputation_strategy: str = '',
) -> List[str]:
    """Abbreviated stem first, then legacy stem(s) for backward-compatible lookup."""
    row = prepare_pipeline_row_data(data)
    mode_key = normalize_results_mode(mode)
    stems: List[str] = []

    abbrev = safe_pipeline_filename_stem(row, mode_key)
    if abbrev:
        stems.append(abbrev)

    if imputation_method or imputation_strategy:
        _, column = _JSON_MODEL_KEYS[mode_key]
        fs = row.get('Feature Selection')
        if 'Feature Selection' in row and _is_missing_pipeline_cell(fs):
            fs_text = 'None'
        else:
            fs_text = _pipeline_cell_text(fs)
        legacy = legacy_search_export_filename_stem(
            mode_key,
            _pipeline_cell_text(row.get(column)),
            fs_text,
            _pipeline_cell_text(row.get('Scaling Method')),
            imputation_method,
            imputation_strategy,
        )
    else:
        legacy = legacy_flat_export_basename_from_row(row, mode_key)

    if legacy and legacy not in stems:
        stems.append(legacy)
    return stems


def resolve_existing_pkl_path(
    pkl_dir: str,
    data: Mapping[str, Any],
    mode: str,
    *,
    imputation_method: str = '',
    imputation_strategy: str = '',
) -> Optional[str]:
    """Return the first existing ``.pkl`` path (abbreviated or legacy name)."""
    for stem in pipeline_pkl_candidate_stems(
        data,
        mode,
        imputation_method=imputation_method,
        imputation_strategy=imputation_strategy,
    ):
        path = os.path.join(pkl_dir, f'{stem}.pkl')
        if os.path.isfile(path):
            return path
    return None


def pipeline_pkl_save_path(
    pkl_dir: str,
    data: Mapping[str, Any],
    mode: str,
) -> str:
    """Target ``.pkl`` path using the abbreviated filename stem."""
    stem = safe_pipeline_filename_stem(prepare_pipeline_row_data(data), mode)
    return os.path.join(pkl_dir, f'{stem}.pkl')


def full_name_from_abbrev(abbrev: str, category: Optional[str] = None) -> Optional[str]:
    """Best-effort reverse lookup (abbrev -> full name). Returns None if ambiguous."""
    token = (abbrev or '').strip()
    if not token:
        return None

    tables: Sequence[Mapping[str, str]]
    if category and category in _CATEGORY_TABLES:
        tables = (_CATEGORY_TABLES[category],)
    else:
        tables = tuple(_CATEGORY_TABLES.values())

    matches: List[str] = []
    for table in tables:
        for full, short in table.items():
            if short == token:
                matches.append(full)

    if len(matches) == 1:
        return matches[0]
    return None


def validate_abbreviation_table() -> List[str]:
    """Return validation errors (empty list means all abbreviations are unique enough)."""
    errors: List[str] = []
    abbrev_to_names: Dict[str, List[str]] = {}

    for category, table in _CATEGORY_TABLES.items():
        seen_full: Dict[str, str] = {}
        for full, short in table.items():
            if full in seen_full:
                errors.append(
                    f'Duplicate full name "{full}" in {category}: '
                    f'{seen_full[full]} and {short}',
                )
            seen_full[full] = short
            abbrev_to_names.setdefault(short, []).append(f'{category}:{full}')

    for short, names in sorted(abbrev_to_names.items()):
        unique_full = {entry.split(':', 1)[1] for entry in names}
        if len(unique_full) > 1:
            errors.append(
                f'Ambiguous abbrev "{short}" maps to multiple full names: '
                f'{", ".join(sorted(unique_full))}',
            )

    return errors
