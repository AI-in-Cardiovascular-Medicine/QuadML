# -*- coding: utf-8 -*-
"""
Single source of truth for Classification Feature Selection vs Dimensionality
Reduction allowlists used by search, results, and the GUI.

FS and DR are sequential steps, not alternatives: selection keeps or drops
original columns, reduction compresses what remains. LDA is classification-only
supervised DR; Kernel PCA is also offered (as in Clustering and Regression).
Clustering-only selectors (Correlation Thresholding, Feature Agglomeration,
Laplacian Score) stay hidden. Every FS x DR pair is legal; empty lists default
to ``None`` (skip that step).
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Optional, Tuple

FEATURE_PIPELINE_METHOD_NONE = 'None'

# Step 1, Feature Selection: rank / drop *original* features (supervised or
# unsupervised). PCA / ICA / Kernel PCA / LDA live in the DR list, not here.
CLASSIFICATION_FEATURE_SELECTION_METHODS: Tuple[str, ...] = (
    FEATURE_PIPELINE_METHOD_NONE,
    'Select K Best',
    'Recursive Feature Elimination',
    'Select Percentile',
    'Select from Model',
    'Boruta',
    'Mutual Information',
    'Lasso',
    'Variance Threshold',
    'Sequential Forward Selection',
    'Sequential Backward Selection',
    'Tree Based Feature Selection',
)

# Step 2, Dimensionality Reduction: compress remaining features.
CLASSIFICATION_DIM_REDUCTION_METHODS: Tuple[str, ...] = (
    FEATURE_PIPELINE_METHOD_NONE,
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
    'Linear Discriminant Analysis',
)

# Union of sequential steps (legacy mixed FS list / filename stems).
CLASSIFICATION_FEATURE_PIPELINE_METHODS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        (*CLASSIFICATION_FEATURE_SELECTION_METHODS, *CLASSIFICATION_DIM_REDUCTION_METHODS)
    )
)

# Hidden from Classification FS (DR methods or clustering-only selectors).
CLASSIFICATION_EXCLUDED_FEATURE_SELECTION_METHODS: FrozenSet[str] = frozenset({
    'Linear Discriminant Analysis',
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
    'Correlation Thresholding',
    'Feature Agglomeration',
    'Laplacian Score',
})

# Classification-only DR (hidden from Regression / Clustering / Survival DR).
CLASSIFICATION_ONLY_DIM_REDUCTION_METHODS: FrozenSet[str] = frozenset({
    'Linear Discriminant Analysis',
})


def _normalize_pipeline_method_name(method: Any) -> str:
    text = str(method or '').strip()
    if not text or text.lower() in {'none', 'nan', 'null', 'n/a'}:
        return FEATURE_PIPELINE_METHOD_NONE
    return text


def is_classification_feature_selection_method(method: Any) -> bool:
    return _normalize_pipeline_method_name(method) in CLASSIFICATION_FEATURE_SELECTION_METHODS


def is_classification_dim_reduction_method(method: Any) -> bool:
    return _normalize_pipeline_method_name(method) in CLASSIFICATION_DIM_REDUCTION_METHODS


def is_valid_fs_dr_pair(fs_method: Any, dr_method: Any) -> bool:
    """True when both names are on the Classification FS / DR allowlists."""
    return (
        is_classification_feature_selection_method(fs_method)
        and is_classification_dim_reduction_method(dr_method)
    )


def coerce_dr_for_feature_selection(fs_method: Any, dr_method: Any) -> str:
    """Normalize DR; Classification has no FS method that forces DR=None."""
    _ = fs_method
    return _normalize_pipeline_method_name(dr_method)


def filter_classification_feature_selection_algorithms(
    algorithms,
) -> List[Tuple[str, Any]]:
    """Keep only Classification Feature Selection methods (not dimensionality reduction)."""
    allowed = set(CLASSIFICATION_FEATURE_SELECTION_METHODS)
    return [
        (str(method), dict(params or {}))
        for method, params in (algorithms or [])
        if str(method) in allowed
    ]


def filter_classification_dim_reduction_algorithms(
    algorithms,
) -> List[Tuple[str, Any]]:
    """Keep only Classification Dimensionality Reduction methods (includes ``None``)."""
    allowed = set(CLASSIFICATION_DIM_REDUCTION_METHODS)
    return [
        (str(method), dict(params or {}))
        for method, params in (algorithms or [])
        if str(method) in allowed
    ]


def filter_classification_fs_dr_pairs(
    feature_selection_algorithms,
    dim_reduction_algorithms,
) -> List[Tuple[Tuple[str, Any], Tuple[str, Any]]]:
    """
    Cartesian FS x DR pairs (every Classification pair is legal).

    Each element is ``((fs_method, fs_params), (dr_method, dr_params))``.
    Empty inputs default to ``None`` for that step.
    """
    fs_list = filter_classification_feature_selection_algorithms(feature_selection_algorithms)
    dr_list = filter_classification_dim_reduction_algorithms(dim_reduction_algorithms)
    if not fs_list:
        fs_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    if not dr_list:
        dr_list = [(FEATURE_PIPELINE_METHOD_NONE, {})]
    pairs: List[Tuple[Tuple[str, Any], Tuple[str, Any]]] = []
    for fs_method, fs_params in fs_list:
        for dr_method, dr_params in dr_list:
            if not is_valid_fs_dr_pair(fs_method, dr_method):
                continue
            pairs.append(
                ((fs_method, dict(fs_params or {})), (dr_method, dict(dr_params or {})))
            )
    return pairs


def split_legacy_mixed_feature_algorithms(
    algorithms,
) -> Tuple[List[Tuple[str, dict]], List[Tuple[str, dict]]]:
    """
    Split a pre-split mixed FS list (PCA/ICA/Kernel PCA/LDA stored as FS).

    Selection methods stay on FS. Non-None DR methods move to the DR list.
    Does not default empty sides to ``None`` (search does that).
    """
    fs_raw: List[Tuple[str, dict]] = []
    dr_raw: List[Tuple[str, dict]] = []
    for method, params in (algorithms or []):
        name = str(method)
        payload = dict(params or {})
        if (
            name in CLASSIFICATION_DIM_REDUCTION_METHODS
            and name != FEATURE_PIPELINE_METHOD_NONE
        ):
            dr_raw.append((name, payload))
            continue
        fs_raw.append((name, payload))
    return (
        filter_classification_feature_selection_algorithms(fs_raw),
        filter_classification_dim_reduction_algorithms(dr_raw),
    )


def format_classification_method_label(
    method: Any,
    params: Optional[Dict[str, Any]] = None,
) -> str:
    """Human label for one FS/DR step, e.g. ``Select K Best(8)``."""
    name = _normalize_pipeline_method_name(method)
    if name == FEATURE_PIPELINE_METHOD_NONE:
        return FEATURE_PIPELINE_METHOD_NONE
    params = dict(params or {})
    if name == 'Principal Component Analysis':
        mode = str(params.get('pca_n_components_mode', '') or '').strip().lower()
        raw = params.get('n_components', params.get('n_features'))
        if raw is None or raw == '':
            return name
        if mode in {'variance', 'explained_variance', 'variance_retained'}:
            try:
                return f'{name}({float(raw):g} var)'
            except (TypeError, ValueError):
                return f'{name}({raw} var)'
        return f'{name}({raw})'
    if name == 'Kernel Principal Component Analysis':
        raw = params.get('n_components', params.get('n_features'))
        kernel = str(params.get('kernel', 'rbf') or 'rbf').strip() or 'rbf'
        if raw is None or raw == '' or str(raw).strip().lower() == 'max':
            return f'{name}({kernel})'
        return f'{name}({raw},{kernel})'
    if name == 'Select Percentile':
        raw = params.get('percentile')
        if raw is None or raw == '':
            return name
        return f'{name}({raw})'
    for key in (
        'n_components',
        'k',
        'n_features_to_select',
        'max_features',
        'n_features',
    ):
        if key not in params:
            continue
        raw = params.get(key)
        if raw is None or raw == '' or str(raw).strip().lower() == 'max':
            continue
        return f'{name}({raw})'
    return name


def format_feature_pipeline(
    fs_method: Any,
    fs_params: Optional[Dict[str, Any]] = None,
    dr_method: Any = FEATURE_PIPELINE_METHOD_NONE,
    dr_params: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Pipeline order string for the Classification UI / results, e.g.
    ``Raw → Select K Best(8) → Principal Component Analysis(5)``.
    """
    fs_label = format_classification_method_label(fs_method, fs_params)
    dr_label = format_classification_method_label(
        coerce_dr_for_feature_selection(fs_method, dr_method),
        dr_params,
    )
    return f'Raw → {fs_label} → {dr_label}'
