# -*- coding: utf-8 -*-
"""
Survival-only interpretability pipeline alignment.

Keeps ``imputation.py`` unchanged for classification/regression. Handles:
  - selected-features CSV uploads (subset of training-time columns)
  - ``*_pipeline_input_features.json`` sidecars next to survival .pkl files
  - legacy .pkl files where scaling was fit on ``feature_0``, ... (positional rename)
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _is_generic_sklearn_column_name(name: str) -> bool:
    token = str(name).strip()
    return bool(
        re.fullmatch(r'f\d+', token)
        or re.fullmatch(r'feature_\d+', token)
    )


def _names_are_generic(names: Sequence[str]) -> bool:
    names_list = list(names)
    if not names_list:
        return False
    sample = names_list[: min(8, len(names_list))]
    return all(_is_generic_sklearn_column_name(n) for n in sample)


def _fitted_step_column_names(step, fallback: Sequence[str]) -> List[str]:
    """Column names a fitted pipeline step expects at ``transform`` time."""
    fallback_list = list(fallback)
    for attr in ('feature_columns_',):
        cols = getattr(step, attr, None)
        if cols and len(cols) == len(fallback_list):
            return list(cols)

    inner = getattr(step, '_inner', None)
    if inner is not None:
        for attr in ('feature_columns_',):
            cols = getattr(inner, attr, None)
            if cols and len(cols) == len(fallback_list):
                return list(cols)
        sklearn_obj = getattr(inner, 'scaler', inner)
        src = getattr(sklearn_obj, 'feature_names_in_', None)
        if src is not None and len(src) == len(fallback_list):
            return list(src)

    imputer = getattr(step, 'imputer', None)
    if imputer is not None:
        src = getattr(imputer, 'feature_names_in_', None)
        if src is not None and len(src) == len(fallback_list):
            return list(src)

    return fallback_list


def load_survival_pipeline_input_feature_names(
    model,
    pkl_path: Optional[str] = None,
) -> Optional[List[str]]:
    """Feature names the survival model needs at its first pipeline step (columns the
    fitted pre-imputation steps drop are left out)."""
    from shared.interpretability.interpretability_pipeline import without_outlier_dropped_columns

    return without_outlier_dropped_columns(
        model, _load_survival_pipeline_input_feature_names(model, pkl_path),
    )


def _load_survival_pipeline_input_feature_names(
    model,
    pkl_path: Optional[str] = None,
) -> Optional[List[str]]:
    """
    Human-readable feature names at the survival pipeline imputation step.

    Resolution order: JSON sidecar, then survival step metadata (non-generic only).
    """
    names = None
    if pkl_path:
        base = os.path.splitext(pkl_path)[0]
        for candidate in (
            base + '_pipeline_input_features.json',
            os.path.join(os.path.dirname(pkl_path), 'pipeline_input_features.json'),
            os.path.join(os.path.dirname(os.path.dirname(pkl_path)), 'pipeline_input_features.json'),
        ):
            if not os.path.isfile(candidate):
                continue
            try:
                with open(candidate, encoding='utf-8') as fh:
                    payload = json.load(fh)
                if isinstance(payload, list):
                    names = list(payload)
                elif isinstance(payload, dict) and 'feature_names' in payload:
                    names = list(payload['feature_names'])
                if names and not _names_are_generic(names):
                    logger.info('[SURVIVAL] Pipeline input features from %s', candidate)
                    return names
                names = None
            except Exception as exc:
                logger.warning('[SURVIVAL] Could not read %s: %s', candidate, exc)

    if hasattr(model, 'named_steps'):
        from shared.data.data_clean import pre_imputation_input_columns

        outlier_cols = pre_imputation_input_columns(model)
        if outlier_cols is not None and not _names_are_generic(list(outlier_cols)):
            return list(outlier_cols)
        impute_step = model.named_steps.get('imputation_method')
        if impute_step is not None:
            for attr in ('feature_columns_', '_feature_columns_'):
                cols = getattr(impute_step, attr, None)
                if cols and not _names_are_generic(cols):
                    return list(cols)

        scale_step = model.named_steps.get('scaling_method')
        if scale_step is not None:
            cols = getattr(scale_step, 'feature_columns_', None)
            if cols and not _names_are_generic(cols):
                return list(cols)

    return names


def align_survival_pipeline_input(
    X: pd.DataFrame,
    expected_features: Optional[Sequence[str]],
    *,
    scale_step=None,
) -> pd.DataFrame:
    """Pad/reorder uploaded features to the training-time pipeline schema.

    Raises when padding would feed a row-wise Normalizer.
    """
    if not expected_features:
        return X.copy()
    expected = list(expected_features)
    if list(X.columns) == expected:
        return X.copy()
    from shared.interpretability.interpretability_pipeline import raise_if_normalizer_would_pad

    raise_if_normalizer_would_pad(X, expected, scale_step)
    out = X.copy()
    for feature in expected:
        if feature not in out.columns:
            out[feature] = np.nan
    return out.reindex(columns=expected)


def rename_columns_positional(
    X: pd.DataFrame,
    target_names: Sequence[str],
) -> pd.DataFrame:
    """Rename columns by position (values unchanged)."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    names = list(target_names)[: arr.shape[1]]
    if len(names) != arr.shape[1]:
        raise ValueError(
            f'Column count mismatch: got {arr.shape[1]} columns, '
            f'but {len(names)} target names were provided.',
        )
    return pd.DataFrame(arr, columns=names, index=X.index if hasattr(X, 'index') else None)


def _align_for_fitted_step(X_df: pd.DataFrame, step) -> pd.DataFrame:
    """Rename *X_df* columns to match what the fitted step recorded at train time."""
    fitted_cols = _fitted_step_column_names(step, list(X_df.columns))
    if list(X_df.columns) == fitted_cols:
        return X_df
    if _names_are_generic(fitted_cols) and not _names_are_generic(list(X_df.columns)):
        logger.debug(
            '[SURVIVAL] Renaming %d columns to fitted step schema (e.g. feature_0 → positional)',
            len(fitted_cols),
        )
    return rename_columns_positional(X_df, fitted_cols)


def _dataframe_from_step_output(out, columns: Sequence[str], index) -> pd.DataFrame:
    if isinstance(out, pd.DataFrame):
        return out
    arr = np.asarray(out, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return rename_columns_positional(
        pd.DataFrame(arr, index=index),
        columns,
    )


def _human_selected_feature_names(
    fs_step,
    human_full_columns: Sequence[str],
) -> List[str]:
    """Map boolean FS mask to human-readable names (same order as training export)."""
    inner = getattr(fs_step, '_inner', None)
    selector = getattr(inner, 'selector', None) if inner is not None else None
    human = list(human_full_columns)

    if selector is not None and hasattr(selector, 'get_support'):
        mask = np.asarray(selector.get_support(), dtype=bool)
        return [
            human[i]
            for i in range(min(len(human), len(mask)))
            if mask[i]
        ]

    stored = getattr(fs_step, 'selected_columns_', None) or []
    if stored and not _names_are_generic(stored):
        return list(stored)

    return list(stored) if stored else human


def _survival_imputation_transform(
    impute_step,
    X_df: pd.DataFrame,
    input_columns: List[str],
) -> pd.DataFrame:
    """
    Impute while preserving human-readable column names.

    Uses ``SurvivalImputationStep.transform`` when available; otherwise calls the
    inner sklearn imputer with positional column alignment.
    """
    if hasattr(impute_step, 'feature_columns_') and hasattr(impute_step, '_inner'):
        X_ordered = X_df.reindex(columns=input_columns)
        out = impute_step.transform(X_ordered)
        if isinstance(out, pd.DataFrame):
            return out
        return rename_columns_positional(
            pd.DataFrame(np.asarray(out), index=X_ordered.index),
            input_columns,
        )

    from shared.data.missing_values import fill_remaining_nan, prepare_matrix_for_imputation

    X_ordered = X_df.reindex(columns=input_columns)
    fitted_cols = _fitted_step_column_names(impute_step, input_columns)
    if list(X_ordered.columns) != fitted_cols:
        X_ordered = rename_columns_positional(X_ordered, fitted_cols)

    X_prep = prepare_matrix_for_imputation(X_ordered, columns=fitted_cols)
    imputer = getattr(impute_step, 'imputer', impute_step)
    method = getattr(impute_step, 'method', None)

    if method in ('softimpute', 'nuclear', 'Matrix Completion'):
        # The fitted step imputes from its training structure; older models kept a
        # SoftImpute object (completes the given matrix).
        if hasattr(imputer, 'fit_transform'):
            transformed = imputer.fit_transform(X_prep.values)
        else:
            transformed = impute_step.transform(X_prep)
    elif hasattr(imputer, 'transform'):
        transformed = imputer.transform(X_prep)
    else:
        transformed = np.asarray(impute_step.transform(X_ordered))

    arr = fill_remaining_nan(np.asarray(transformed, dtype=float))
    return rename_columns_positional(
        pd.DataFrame(arr, index=X_ordered.index),
        input_columns,
    )


def _survival_scaling_transform(scale_step, X_df: pd.DataFrame) -> pd.DataFrame:
    """Scale with column names matching the fitted scaler (legacy-safe)."""
    X_in = _align_for_fitted_step(X_df, scale_step)
    fitted_cols = list(X_in.columns)
    out = scale_step.transform(X_in)
    return _dataframe_from_step_output(out, fitted_cols, X_in.index)


def _survival_feature_selection_transform(
    fs_step,
    X_df: pd.DataFrame,
    human_full_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    X_in = _align_for_fitted_step(X_df, fs_step)
    out = fs_step.transform(X_in)
    arr = np.asarray(out.values if isinstance(out, pd.DataFrame) else out, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    if human_full_columns:
        col_names = _human_selected_feature_names(fs_step, human_full_columns)
    elif isinstance(out, pd.DataFrame):
        col_names = list(out.columns)
    elif getattr(fs_step, 'selected_columns_', None):
        col_names = list(fs_step.selected_columns_)
    else:
        col_names = [f'f{i}' for i in range(arr.shape[1])]

    col_names = col_names[: arr.shape[1]]
    if len(col_names) != arr.shape[1]:
        col_names = [f'f{i}' for i in range(arr.shape[1])]

    return pd.DataFrame(arr, columns=col_names, index=X_in.index)


def transform_survival_to_model_and_display_input(
    pipeline,
    X: pd.DataFrame,
    *,
    pkl_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply imputation, scaling, FS and optional DR for survival interpretability.

    Returns ``(X_model, X_display)``: *X_model* is fully transformed (explainer
    and predict path); *X_display* is post-FS but **pre-scale** for readable
    values. After an active DR step both are in component space. Without a
    scaling step, or if display alignment fails, ``X_display`` equals
    ``X_model`` (soft-fail; plots stay usable).
    """
    if not hasattr(pipeline, 'named_steps'):
        raise ValueError('Expected a fitted survival sklearn Pipeline')

    human_columns = load_survival_pipeline_input_feature_names(pipeline, pkl_path=pkl_path)
    impute_step = pipeline.named_steps.get('imputation_method')
    scale_step = pipeline.named_steps.get('scaling_method')
    fs_step = pipeline.named_steps.get('feature_selection')
    # Raises if NaN-padding unselected columns would feed a row-wise Normalizer.
    X_in = align_survival_pipeline_input(X, human_columns, scale_step=scale_step)
    if human_columns:
        X_in = rename_columns_positional(X_in, human_columns)
    from shared.data.data_clean import apply_pre_imputation_steps, has_pre_imputation_steps

    if has_pre_imputation_steps(pipeline):
        X_in = apply_pre_imputation_steps(pipeline, X_in)
        human_columns = list(X_in.columns)

    impute_cols = human_columns or list(X_in.columns)

    if impute_step is not None:
        X_in = _survival_imputation_transform(impute_step, X_in, impute_cols)

    X_pre_scale = X_in

    if scale_step is not None:
        X_in = _survival_scaling_transform(scale_step, X_in)

    dr_step = pipeline.named_steps.get('dimensionality_reduction')
    if dr_step is not None and str(getattr(dr_step, 'method', 'None') or 'None') == 'None':
        dr_step = None

    if fs_step is not None:
        X_model = _survival_feature_selection_transform(
            fs_step,
            X_in,
            human_full_columns=human_columns,
        )
        if dr_step is not None:
            # Components have no pre-scale meaning: display in model space.
            X_model = _survival_feature_selection_transform(dr_step, X_model)
            return X_model, X_model
        X_display = X_model
        if scale_step is not None:
            try:
                X_display = _survival_feature_selection_transform(
                    fs_step,
                    X_pre_scale,
                    human_full_columns=human_columns,
                )
                if list(X_display.columns) != list(X_model.columns):
                    X_display = X_display.reindex(columns=list(X_model.columns))
            except Exception as exc:
                logger.warning(
                    '[SURVIVAL] Could not build pre-scale display matrix (%s); '
                    'using model-scale values for plot labels.',
                    exc,
                )
                X_display = X_model
        return X_model, X_display

    if scale_step is None:
        return X_in, X_in
    return X_in, X_pre_scale


def transform_survival_to_model_input(
    pipeline,
    X: pd.DataFrame,
    *,
    pkl_path: Optional[str] = None,
) -> pd.DataFrame:
    """Imputation, then scaling, then feature selection for survival interpretability."""
    X_model, _X_display = transform_survival_to_model_and_display_input(
        pipeline, X, pkl_path=pkl_path,
    )
    return X_model


def prepare_survival_interpretability_data(
    model,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    pkl_path: Optional[str] = None,
) -> Tuple[
    pd.DataFrame,
    Optional[pd.DataFrame],
    pd.DataFrame,
    Optional[pd.DataFrame],
    pd.DataFrame,
    Optional[pd.DataFrame],
]:
    """
    Returns ``(X_pipeline_train, X_pipeline_test, X_shap_train, X_shap_test,
    X_display_train, X_display_test)``.

    *X_pipeline_*: full schema for ``pipeline.predict`` (missing cols NaN).
    *X_shap_*: post-FS matrix for explainers (model / scaled space).
    *X_display_*: *X_shap_* columns with post-impute, **pre-scale** values for
    plot labels. If *X_test* is None (train on all data), test outputs are None.
    """
    expected = load_survival_pipeline_input_feature_names(model, pkl_path=pkl_path)
    scale_step = (
        model.named_steps.get('scaling_method')
        if hasattr(model, 'named_steps') else None
    )

    X_pipe_train = align_survival_pipeline_input(
        X_train, expected, scale_step=scale_step,
    )
    X_pipe_test = (
        align_survival_pipeline_input(X_test, expected, scale_step=scale_step)
        if X_test is not None else None
    )
    if expected:
        X_pipe_train = rename_columns_positional(X_pipe_train, expected)
        if X_pipe_test is not None:
            X_pipe_test = rename_columns_positional(X_pipe_test, expected)
        n_present = len(set(X_train.columns) & set(expected))
        if list(X_train.columns) != expected:
            logger.info(
                '[SURVIVAL] Aligned interpretability input to %d features (%d from CSV, %d padded)',
                len(expected),
                n_present,
                max(0, len(expected) - n_present),
            )
    else:
        logger.warning(
            '[SURVIVAL] Could not resolve full pipeline input feature names. '
            'Add <basename>_pipeline_input_features.json next to the .pkl or re-run survival search.',
        )

    X_shap_train, X_disp_train = transform_survival_to_model_and_display_input(
        model, X_pipe_train, pkl_path=pkl_path,
    )
    X_shap_test = None
    X_disp_test = None
    if X_pipe_test is not None:
        X_shap_test, X_disp_test = transform_survival_to_model_and_display_input(
            model, X_pipe_test, pkl_path=pkl_path,
        )

    return X_pipe_train, X_pipe_test, X_shap_train, X_shap_test, X_disp_train, X_disp_test


def run_survival_pipeline_predict(
    model,
    X: pd.DataFrame,
    pkl_path: Optional[str] = None,
):
    """
    ``pipeline.predict`` for survival smoke tests / risk scoring.

    Legacy pipelines fit on ``feature_0``, ... are aligned positionally before predict.
    """
    human_columns = load_survival_pipeline_input_feature_names(model, pkl_path=pkl_path)
    scale_step = (
        model.named_steps.get('scaling_method')
        if hasattr(model, 'named_steps') else None
    )
    X_in = align_survival_pipeline_input(X, human_columns, scale_step=scale_step)
    if human_columns:
        X_in = rename_columns_positional(X_in, human_columns)

    if not isinstance(X_in, pd.DataFrame):
        raise TypeError('Survival pipeline predict expects a pandas DataFrame input.')
    return model.predict(X_in)
