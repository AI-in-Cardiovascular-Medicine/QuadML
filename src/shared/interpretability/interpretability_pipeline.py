# -*- coding: utf-8 -*-
"""
Align uploaded train/test CSVs with a fitted sklearn pipeline for interpretability.

Selected-features CSVs often omit columns the imputer expects.
load_pipeline_input_feature_names reads the fit-time schema
(pipeline_input_features.json, or imputer feature names, ignoring generic f0,
f1); missing columns are NaN-padded with a warning and reordered. A row-wise
Normalizer must not see padded columns (it would change every row's norm), so
raise_if_normalizer_would_pad blocks that, and Normalizer exports write the full
pre-scale matrix.

transform_to_model_input returns a DataFrame with the final estimator's column
names (for SHAP/LIME).
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Outcome column aliases (used to *detect* labels / survival roles).
# For classification/regression feature matrices, only the resolved target is
# dropped from X; other alias-named columns may be real predictors.
OUTCOME_COLUMN_NAMES = frozenset({
    'duration', 'time', 'event', 'censor', 'status', 'os', 'os_time', 'os_event',
    'survival_time', 'survival_event', 'tte', 'delta',
    'class', 'target', 'label', 'true_label', 'y', 'outcome', 'dependent',
})

EXPORT_METADATA_COLUMN_NAMES = frozenset({
    'true_label', 'prediction', 'prediction_probability',
})


def _normalize_col(name: str) -> str:
    return str(name).strip().lower()


def find_outcome_columns(columns: Sequence[str]) -> List[str]:
    """Return outcome-alias columns in file order (case-insensitive)."""
    found = []
    seen = set()
    for col in columns:
        key = _normalize_col(col)
        if key in OUTCOME_COLUMN_NAMES and key not in seen:
            found.append(col)
            seen.add(key)
    return found


def _fallback_target_column(columns: Sequence[str]) -> Optional[str]:
    """Outcome when the preferred name is not in this file, from the QuadML export
    layout: ``true_label`` in external exports, otherwise the last
    non-metadata column (``sample_id`` + features + target). Column names are not
    used, so a predictor named ``class`` / ``y`` / ... cannot become the target.
    """
    match = match_column_name(columns, 'true_label')
    if match is not None:
        return match
    return infer_selected_features_target_column(columns)


def _columns_to_exclude_from_features(
    columns: Sequence[str],
    *,
    target_col: Optional[str],
    target_given: bool,
    detected_outcome_cols: Sequence[str],
) -> List[str]:
    """Columns removed from X (callers add sample_id and export metadata).

    A given target: only that column, so alias-named predictors such as
    ``time`` stay features. Without one, a survival export (``duration`` + ``event``)
    drops both; otherwise only the resolved target.
    """
    if not target_given:
        norms = {_normalize_col(c): c for c in columns}
        if 'duration' in norms and 'event' in norms:
            return [norms['duration'], norms['event']]
    if target_col:
        return [target_col]
    return list(detected_outcome_cols)


def match_column_name(columns: Sequence[str], wanted: Optional[str]) -> Optional[str]:
    """Return the column in *columns* that matches *wanted* (case-insensitive)."""
    text = str(wanted or '').strip()
    if not text:
        return None
    wanted_n = _normalize_col(text)
    for col in columns:
        if _normalize_col(col) == wanted_n:
            return str(col)
    return None


_RUN_CONFIG_FILENAMES = (
    'regression_run_config.json',
    'classification_run_config.json',
    'survival_run_config.json',
)


def _iter_run_config_dirs(start_paths: Optional[Sequence[str]]) -> List[str]:
    """Unique directories to search for ``*_run_config.json`` (CSV dir + parents)."""
    seen = set()
    dirs: List[str] = []
    for raw in start_paths or ():
        path = str(raw or '').strip()
        if not path:
            continue
        cur = path if os.path.isdir(path) else os.path.dirname(path)
        for _ in range(4):
            if not cur or cur in seen:
                break
            seen.add(cur)
            dirs.append(cur)
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    return dirs


def load_outcome_names_from_run_config(
    start_paths: Optional[Sequence[str]] = None,
    *,
    mode: Optional[str] = None,
) -> List[str]:
    """
    Read target / duration / event names from search ``*_run_config.json``.

    Looks beside Final_Results (and a few parent folders of the selected-features
    CSV) so custom label names like ``disease_percent`` are known to the GUI.
    """
    mode_n = (mode or '').strip().lower()
    found: List[str] = []
    for folder in _iter_run_config_dirs(start_paths):
        for filename in _RUN_CONFIG_FILENAMES:
            path = os.path.join(folder, filename)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    payload = json.load(fh)
            except (OSError, json.JSONDecodeError, TypeError):
                continue
            if not isinstance(payload, dict):
                continue
            cfg_mode = str(payload.get('mode') or '').strip().lower()
            if mode_n and cfg_mode and cfg_mode != mode_n:
                continue
            if mode_n == 'survival' or cfg_mode == 'survival':
                for key in ('duration_column', 'event_column', 'time_column'):
                    value = payload.get(key)
                    if value:
                        found.append(str(value).strip())
            else:
                value = payload.get('target_column') or payload.get('label_column')
                if value:
                    found.append(str(value).strip())
            if found:
                return list(dict.fromkeys(n for n in found if n))
    return list(dict.fromkeys(n for n in found if n))


def infer_selected_features_target_column(columns: Sequence[str]) -> Optional[str]:
    """
    Infer the appended target column in a selected-features export.

    Export layout is ``sample_id`` + selected features + target (y name preserved),
    optionally followed by prediction metadata columns.
    """
    from shared.data.sample_id import is_export_sample_id_column

    non_meta: List[str] = []
    for col in columns:
        name = str(col).strip()
        if not name or is_export_sample_id_column(name):
            continue
        if _normalize_col(name) in EXPORT_METADATA_COLUMN_NAMES:
            continue
        non_meta.append(name)
    return non_meta[-1] if non_meta else None


def filter_feature_picker_names(
    names: Optional[Sequence[Any]],
    *,
    extra_exclude: Optional[Sequence[str]] = None,
    drop_outcome_aliases: bool = True,
) -> List[str]:
    """Drop ``sample_id`` and outcome columns from PDP / ICE feature pickers.

    Known outcome aliases (``target``, ``time``, ``event``, ...) are removed only
    with *drop_outcome_aliases* (survival); classification / regression keep such
    names as predictors. Pass the File Selection label / run-config target
    via *extra_exclude* so the actual outcome (any name) is hidden.
    """
    from shared.data.sample_id import filter_model_feature_names

    filtered = filter_model_feature_names(names)
    deny_norm = (
        {_normalize_col(c) for c in find_outcome_columns(filtered)}
        if drop_outcome_aliases else set()
    )
    for name in extra_exclude or ():
        text = str(name or '').strip()
        if text:
            deny_norm.add(_normalize_col(text))
    return [n for n in filtered if _normalize_col(n) not in deny_norm]


def split_features_and_outcomes(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    preferred_target: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, Optional[str]]:
    """
    Split train/test into feature matrices and a single target series.

    For classification/regression (survival has its own loader). With a given
    target only that column, sample_id and export metadata are removed, so
    predictors named ``time`` / ``status`` / ``y`` stay. Target:
    *preferred_target* (File Selection / run config), else ``true_label``, else
    the last non-metadata column.
    """
    preferred_match = match_column_name(train.columns, preferred_target)
    outcome_cols = find_outcome_columns(train.columns)
    if preferred_match and preferred_match not in outcome_cols:
        outcome_cols = [preferred_match] + list(outcome_cols)

    target_col = preferred_match or _fallback_target_column(train.columns)
    if target_col is None and len(train.columns):
        target_col = train.columns[-1]
        outcome_cols = [target_col]

    if target_col and target_col not in outcome_cols:
        outcome_cols = list(outcome_cols) + [target_col]

    from shared.data.sample_id import feature_columns_excluding_metadata

    export_meta = [
        c for c in train.columns if _normalize_col(c) in EXPORT_METADATA_COLUMN_NAMES
    ]
    drop_from_x = _columns_to_exclude_from_features(
        train.columns,
        target_col=target_col,
        target_given=preferred_match is not None,
        detected_outcome_cols=outcome_cols,
    )
    feature_cols = feature_columns_excluding_metadata(
        train,
        outcome_columns=list(drop_from_x) + export_meta,
    )
    X_train = train[feature_cols].copy()
    X_test = test[[c for c in feature_cols if c in test.columns]].copy()
    y_train = train[target_col]
    y_test = test[target_col]

    X_train.columns = X_train.columns.str.strip()
    X_test.columns = X_test.columns.str.strip()

    return X_train, y_train, X_test, y_test, target_col


def _is_generic_sklearn_column_name(name: str) -> bool:
    """True for sklearn default names like f0, f1, ... (not real feature IDs)."""
    return bool(re.fullmatch(r'f\d+', str(name).strip()))


def _names_are_generic(names: Sequence[str]) -> bool:
    if not names:
        return False
    sample = list(names)[: min(8, len(names))]
    return all(_is_generic_sklearn_column_name(n) for n in sample)


def without_outlier_dropped_columns(model, names: Optional[List[str]]) -> Optional[List[str]]:
    """Drop the columns the fitted pre-imputation steps remove (column missing threshold,
    correlation filter): they never reach the model, so they need no padding (and must
    not trip the Normalizer padding check)."""
    from shared.data.data_clean import pre_imputation_dropped_columns

    dropped = set(pre_imputation_dropped_columns(model))
    if not names or not dropped:
        return names
    return [n for n in names if n not in dropped]


def load_pipeline_input_feature_names(
    model,
    pkl_path: Optional[str] = None,
    fallback_columns: Optional[Sequence[str]] = None,
) -> Optional[List[str]]:
    """Ordered feature names the model needs at the first pipeline step."""
    return without_outlier_dropped_columns(
        model, _load_pipeline_input_feature_names(model, pkl_path, fallback_columns),
    )


def _load_pipeline_input_feature_names(
    model,
    pkl_path: Optional[str] = None,
    fallback_columns: Optional[Sequence[str]] = None,
) -> Optional[List[str]]:
    names = None
    if pkl_path:
        base = os.path.splitext(pkl_path)[0]
        for candidate in (
            base + '_pipeline_input_features.json',
            os.path.join(os.path.dirname(pkl_path), 'pipeline_input_features.json'),
            os.path.join(os.path.dirname(os.path.dirname(pkl_path)), 'pipeline_input_features.json'),
        ):
            if os.path.isfile(candidate):
                try:
                    with open(candidate, encoding='utf-8') as fh:
                        payload = json.load(fh)
                    if isinstance(payload, list):
                        names = list(payload)
                    elif isinstance(payload, dict) and 'feature_names' in payload:
                        names = list(payload['feature_names'])
                    if names and not _names_are_generic(names):
                        logger.info('Loaded pipeline input features from %s', candidate)
                        break
                    names = None
                except Exception as exc:
                    logger.warning('Could not read %s: %s', candidate, exc)

    fit_time_cols = None
    from shared.data.data_clean import pre_imputation_input_columns

    outlier_cols = pre_imputation_input_columns(model)
    if outlier_cols is not None and not _names_are_generic(list(outlier_cols)):
        return list(outlier_cols)
    if hasattr(model, 'named_steps') and 'imputation_method' in model.named_steps:
        imputation_step = model.named_steps['imputation_method']
        fit_time_cols = getattr(imputation_step, '_feature_columns_', None)
        if fit_time_cols and not _names_are_generic(fit_time_cols):
            return list(fit_time_cols)

    if names:
        return names

    if hasattr(model, 'named_steps') and 'imputation_method' in model.named_steps:
        imputation_step = model.named_steps['imputation_method']
        imputer = getattr(imputation_step, 'imputer', imputation_step)
        for source in (
            getattr(imputer, 'feature_names_in_', None),
            getattr(imputation_step, 'feature_names_in_', None),
        ):
            if source is not None:
                col_list = list(source)
                if not _names_are_generic(col_list):
                    return col_list

    # Do not use uploaded CSV column names as the full pipeline schema (often selected-features only).
    return None


def scaling_step_is_row_normalizer(scale_step) -> bool:
    """True when the pipeline scaling step is sklearn row-wise ``Normalizer``."""
    if scale_step is None:
        return False
    method = getattr(scale_step, 'method', None)
    if method is None:
        inner = getattr(scale_step, '_inner', None) or getattr(scale_step, 'scaler', None)
        method = getattr(inner, 'method', None)
    if str(method or '').strip() == 'Normalizer':
        return True
    scaler = getattr(scale_step, 'scaler', None)
    if scaler is None:
        inner = getattr(scale_step, '_inner', None)
        scaler = getattr(inner, 'scaler', None) if inner is not None else scale_step
    try:
        from sklearn.preprocessing import Normalizer
        return isinstance(scaler, Normalizer)
    except Exception:
        return False


def missing_pipeline_input_columns(
    X: pd.DataFrame,
    expected_features: Optional[Sequence[str]],
) -> List[str]:
    """Expected pipeline-input names absent from *X* (would be NaN-padded)."""
    if X is None or not expected_features:
        return []
    present = set(X.columns)
    return [name for name in expected_features if name not in present]


def raise_if_normalizer_would_pad(
    X: pd.DataFrame,
    expected_features: Optional[Sequence[str]],
    scale_step,
) -> None:
    """
    Refuse to rebuild model input by padding then row-normalizing.

    Unselected columns filled after NaN-padding change every sample's L1/L2/max
    norm, so SHAP/LIME/permutation would explain a different X_model than the
    estimator saw. Re-export with a Normalizer combo (full pre-scale matrix) or
    load a CSV that still has all pipeline-input columns.
    """
    missing = missing_pipeline_input_columns(X, expected_features)
    if not missing or not scaling_step_is_row_normalizer(scale_step):
        return
    shown = missing[:12]
    more = len(missing) - len(shown)
    suffix = f' (+{more} more)' if more > 0 else ''
    raise ValueError(
        'Cannot rebuild interpretability inputs for a Normalizer pipeline: '
        f'{len(missing)} pipeline-input column(s) are missing and would be '
        f'NaN-padded before row-wise normalisation ({shown}{suffix}). '
        'That changes every feature value in X_model. Re-run search with this '
        'Normalizer combo (exports include all pre-scale features) or load a '
        'CSV that still has the full training feature set.'
    )


def export_columns_for_selected_features_csv(
    imputed_df: pd.DataFrame,
    selected_features: Sequence[str],
    scale_step,
) -> List[str]:
    """
    Pre-scale columns to write into the selected-features CSV.

    Column-wise scalers: selected features only (padding unselected cols later
    does not change their scaled values). Normalizer: all imputed columns so
    Prepare Explainer can re-apply the row norm without padding.
    """
    if scaling_step_is_row_normalizer(scale_step):
        return list(imputed_df.columns)
    return [c for c in selected_features if c in imputed_df.columns]


def reconstruct_full_feature_matrix(
    X: pd.DataFrame,
    expected_features: Sequence[str],
) -> pd.DataFrame:
    """Pad/reorder *X* so it matches the columns used when the pipeline was fit."""
    expected = list(expected_features)
    out = X.copy()
    missing = [feature for feature in expected if feature not in out.columns]
    if missing:
        shown = missing[:20]
        more = len(missing) - len(shown)
        suffix = f' … (+{more} more)' if more > 0 else ''
        logger.warning(
            'align_pipeline_input: NaN-padding %d missing pipeline input '
            'column(s): %s%s',
            len(missing),
            shown,
            suffix,
        )
        for feature in missing:
            out[feature] = np.nan
    return out.reindex(columns=expected)


def align_pipeline_input(
    X: pd.DataFrame,
    expected_features: Optional[Sequence[str]],
    *,
    scale_step=None,
) -> pd.DataFrame:
    """
    Align column count and names to training-time pipeline input.

    Padding runs when there are fewer columns; reorder/rename also runs when counts
    match but names differ (e.g. f0,f1 vs center_V). Logs a warning when any
    expected column is NaN-padded. Raises when padding would feed a
    row-wise Normalizer.
    """
    if not expected_features:
        return X
    expected = list(expected_features)
    if list(X.columns) == expected:
        return X
    raise_if_normalizer_would_pad(X, expected, scale_step)
    return reconstruct_full_feature_matrix(X, expected)


def _transform_imputation_step(impute_step, X_df: pd.DataFrame, input_columns: List[str]) -> np.ndarray:
    """
    Impute using the fitted inner sklearn imputer on a numeric matrix.

    Avoids passing DataFrames with wrong headers (f0, f1, ...) into sklearn >= 1.2 checks.
    """
    from shared.data.missing_values import prepare_matrix_for_imputation, fill_remaining_nan

    X_ordered = X_df.reindex(columns=input_columns)
    X_prep = prepare_matrix_for_imputation(X_ordered, columns=input_columns)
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
        transformed = imputer.transform(X_prep.values)
    else:
        out = impute_step.transform(X_ordered)
        return np.asarray(out)

    return fill_remaining_nan(transformed)


def _transform_scaling_step(scale_step, X_arr: np.ndarray, column_names: List[str]) -> np.ndarray:
    """Scale a numeric matrix; use the fitted scaler directly when possible."""
    scaler = getattr(scale_step, 'scaler', scale_step)
    if hasattr(scaler, 'transform'):
        return scaler.transform(X_arr)
    out = scale_step.transform(pd.DataFrame(X_arr, columns=column_names))
    return np.asarray(out)


def _step_transform_array(
    step,
    X_df: pd.DataFrame,
    *,
    imputation_input_columns: Optional[List[str]] = None,
    step_kind: Optional[str] = None,
) -> np.ndarray:
    """Transform with a pipeline step; keep column order via *imputation_input_columns*."""
    if step_kind == 'imputation' and imputation_input_columns:
        return _transform_imputation_step(step, X_df, imputation_input_columns)

    try:
        out = step.transform(X_df)
    except ValueError as exc:
        if 'feature names' not in str(exc).lower():
            raise
        out = step.transform(X_df.values)
    if hasattr(out, 'values'):
        return out.values
    return np.asarray(out)


def _impute_pipeline_frame(
    pipeline,
    X: pd.DataFrame,
    *,
    pkl_path: Optional[str] = None,
    imputed_input: bool = False,
) -> Tuple[pd.DataFrame, List[str], Optional[Any], Optional[Any], Optional[Any]]:
    """Align input, impute, and return pre-scale frame plus pipeline step refs.

    ``imputed_input``: *X* is an exported (already masked and imputed) table; its
    values are kept, so outlier masking is not applied a second time.
    """
    if not hasattr(pipeline, 'named_steps'):
        raise ValueError('Expected a fitted sklearn Pipeline')

    from shared.data.data_clean import apply_pre_imputation_steps, has_pre_imputation_steps

    input_columns = load_pipeline_input_feature_names(pipeline, pkl_path=pkl_path)
    impute_step = pipeline.named_steps.get('imputation_method')
    scale_step = pipeline.named_steps.get('scaling_method')
    fs_step = pipeline.named_steps.get('feature_selection')
    # Check the caller's frame for the Normalizer case before NaN-padding columns.
    if input_columns:
        raise_if_normalizer_would_pad(X, input_columns, scale_step)
        X_in = align_pipeline_input(X, input_columns, scale_step=scale_step)
    else:
        X_in = X.copy()
    if has_pre_imputation_steps(pipeline):
        X_in = apply_pre_imputation_steps(pipeline, X_in)
        input_columns = list(X_in.columns)

    imputation_cols = input_columns or list(X_in.columns)

    if impute_step is not None:
        imputed = _step_transform_array(
            impute_step, X_in,
            imputation_input_columns=imputation_cols,
            step_kind='imputation',
        )
        post_impute_cols = imputation_cols if len(imputation_cols) == imputed.shape[1] else [
            f'f{i}' for i in range(imputed.shape[1])
        ]
        X_in = pd.DataFrame(imputed, columns=post_impute_cols[: imputed.shape[1]], index=X_in.index)

    if imputed_input:
        X_in = _keep_supplied_values(X_in, X)

    return X_in, imputation_cols, impute_step, scale_step, fs_step


def _keep_supplied_values(X_in: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Non-missing values of *X* replace the replayed ones in the same columns."""
    if len(X) != len(X_in):
        return X_in
    out = X_in.copy()
    for col in out.columns:
        if col not in X.columns or not isinstance(X[col], pd.Series):
            continue
        supplied = pd.to_numeric(X[col], errors='coerce').to_numpy(dtype=float)
        out[col] = np.where(np.isnan(supplied), out[col].to_numpy(dtype=float), supplied)
    return out


def _feature_selection_dataframe(fs_step, X_in: pd.DataFrame) -> pd.DataFrame:
    """Apply feature selection and return a named DataFrame."""
    selected_names = None
    try:
        if hasattr(fs_step, 'get_output_feature_names'):
            selected_names = list(fs_step.get_output_feature_names(X_in))
        elif hasattr(fs_step, 'get_selected_features'):
            selected_names = list(fs_step.get_selected_features(X_in))
    except Exception as exc:
        logger.warning('Could not resolve selected feature names: %s', exc)

    fs_out = _step_transform_array(fs_step, X_in)
    n_sel = fs_out.shape[1]

    if selected_names and len(selected_names) == n_sel:
        col_names = selected_names
    else:
        selector = getattr(fs_step, 'selector', None)
        if selector is not None and hasattr(selector, 'get_support'):
            try:
                mask = selector.get_support()
                if mask is not None and int(np.sum(mask)) == n_sel:
                    col_names = list(X_in.columns[mask])
                else:
                    col_names = [f'f{i}' for i in range(n_sel)]
            except Exception:
                col_names = [f'f{i}' for i in range(n_sel)]
        else:
            col_names = [f'f{i}' for i in range(n_sel)]

    return pd.DataFrame(fs_out, columns=col_names, index=X_in.index)


def _pipeline_step_is_active(step) -> bool:
    """False when the step is missing or is FeatureSelector method ``None``."""
    if step is None:
        return False
    method = str(getattr(step, 'method', 'None') or 'None').strip()
    return method.lower() not in ('', 'none', 'nan', 'n/a')


def pipeline_dimensionality_reduction_is_active(pipeline) -> bool:
    """True when a Classification/Regression pipeline has an active DR step."""
    pipe = (
        resolve_classification_pipeline(pipeline)
        or resolve_regression_pipeline(pipeline)
    )
    if pipe is None and hasattr(pipeline, 'named_steps'):
        pipe = pipeline
    if pipe is None or not hasattr(pipe, 'named_steps'):
        return False
    if 'survival_model' in pipe.named_steps:
        return False
    return _pipeline_step_is_active(pipe.named_steps.get('dimensionality_reduction'))


def resolve_pdp_ice_feature_against_matrix(
    requested,
    available_names,
    *,
    exclude: Optional[Sequence[str]] = None,
) -> str:
    """Pick a feature name that exists on the PDP/ICE matrix.

    After DR the matrix uses component names (PC1 / KPC1 / LD1). A stale
    original name such as ``age`` is replaced by the first available column.
    """
    deny = {str(x).strip() for x in (exclude or ()) if str(x).strip()}
    names = [
        str(c).strip()
        for c in (available_names or [])
        if str(c).strip() and str(c).strip() not in deny
    ]
    req = str(requested or '').strip()
    if req and req in names:
        return req
    return names[0] if names else ''


def classification_regression_pdp_ice_picker_names(
    *,
    pipeline=None,
    interpret=None,
    csv_names: Optional[Sequence[Any]] = None,
    X_sample: Optional[pd.DataFrame] = None,
    pkl_path: Optional[str] = None,
) -> List[str]:
    """ICE/PDP dropdown names for Classification and Regression.

    With an active DR step these are the model-space (component) columns,
    otherwise the original CSV names (pre-scale selected features). Survival
    must not call this helper.
    """
    csv = [str(n).strip() for n in (csv_names or []) if str(n).strip()]
    pipe = pipeline
    if pipe is None and interpret is not None:
        pipe = getattr(interpret, 'pipeline_model', None)
    if not pipeline_dimensionality_reduction_is_active(pipe):
        return csv

    if interpret is not None:
        for attr in ('X_test', 'X_external', 'X_train'):
            X = getattr(interpret, attr, None)
            if X is not None and hasattr(X, 'columns') and len(list(X.columns)) > 0:
                return [str(c) for c in X.columns]

    if X_sample is not None and getattr(X_sample, 'shape', (0, 0))[0] > 0:
        try:
            resolved = (
                resolve_classification_pipeline(pipe)
                or resolve_regression_pipeline(pipe)
                or pipe
            )
            expected = load_pipeline_input_feature_names(resolved, pkl_path=pkl_path)
            scale_step = (
                resolved.named_steps.get('scaling_method')
                if hasattr(resolved, 'named_steps') else None
            )
            X_in = (
                align_pipeline_input(X_sample, expected, scale_step=scale_step)
                if expected else X_sample
            )
            X_model = transform_to_model_input(resolved, X_in, pkl_path=pkl_path)
            if hasattr(X_model, 'columns') and len(list(X_model.columns)) > 0:
                return [str(c) for c in X_model.columns]
        except Exception as exc:
            logger.warning(
                'Could not derive DR component names for ICE/PDP picker (%s); '
                'using session or plot-time columns.',
                exc,
            )
    return csv


def _apply_dimensionality_reduction(dr_step, X_in: pd.DataFrame) -> pd.DataFrame:
    """Apply sequential DR after feature selection when the step is active."""
    if not _pipeline_step_is_active(dr_step):
        return X_in
    return _feature_selection_dataframe(dr_step, X_in)


def transform_to_model_input(
    pipeline,
    X: pd.DataFrame,
    *,
    pkl_path: Optional[str] = None,
    imputed_input: bool = False,
) -> pd.DataFrame:
    """
    Apply imputation, scaling, feature selection and optional DR and return a
    DataFrame with the same column names the final estimator step expects.
    """
    X_in, _imputation_cols, _impute_step, scale_step, fs_step = _impute_pipeline_frame(
        pipeline, X, pkl_path=pkl_path, imputed_input=imputed_input,
    )

    if scale_step is not None:
        scaled = _transform_scaling_step(scale_step, X_in.values, list(X_in.columns))
        X_in = pd.DataFrame(scaled, columns=X_in.columns, index=X_in.index)

    if fs_step is not None:
        X_in = _feature_selection_dataframe(fs_step, X_in)
    dr_step = pipeline.named_steps.get('dimensionality_reduction')
    return _apply_dimensionality_reduction(dr_step, X_in)


def transform_regression_to_model_and_display_input(
    pipeline,
    X: pd.DataFrame,
    *,
    pkl_path: Optional[str] = None,
    imputed_input: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Regression interpretability: model-space and display-space feature matrices.

    Returns ``(X_model, X_display)``:
      *X_model*: post-impute / post-scale / post-FS / post-DR (explainer path).
      *X_display*: post-impute / **pre-scale** / post-FS when DR is skipped;
      after an active DR step both matrices are in component space.
    """
    pipeline = resolve_regression_pipeline(pipeline) or pipeline
    if not is_regression_pipeline(pipeline):
        raise ValueError('Expected a fitted regression sklearn Pipeline')

    X_in, _imputation_cols, _impute_step, scale_step, fs_step = _impute_pipeline_frame(
        pipeline, X, pkl_path=pkl_path, imputed_input=imputed_input,
    )

    X_pre_scale = X_in

    if scale_step is not None:
        scaled = _transform_scaling_step(scale_step, X_in.values, list(X_in.columns))
        X_in = pd.DataFrame(scaled, columns=X_in.columns, index=X_in.index)

    if fs_step is None:
        X_model = X_in
        X_display = X_in if scale_step is None else X_pre_scale
    else:
        X_model = _feature_selection_dataframe(fs_step, X_in)
        X_display = X_model
        if scale_step is not None:
            try:
                X_display = _feature_selection_dataframe(fs_step, X_pre_scale)
                if list(X_display.columns) != list(X_model.columns):
                    X_display = X_display.reindex(columns=list(X_model.columns))
            except Exception as exc:
                logger.warning(
                    '[REGRESSION] Could not build pre-scale display matrix (%s); '
                    'using model-scale values for plot labels.',
                    exc,
                )
                X_display = X_model

    dr_step = pipeline.named_steps.get('dimensionality_reduction')
    if _pipeline_step_is_active(dr_step):
        X_model = _apply_dimensionality_reduction(dr_step, X_model)
        X_display = X_model
    return X_model, X_display


def transform_classification_to_model_and_display_input(
    pipeline,
    X: pd.DataFrame,
    *,
    pkl_path: Optional[str] = None,
    imputed_input: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Classification interpretability: model-space and display-space feature matrices.

    Returns ``(X_model, X_display)``:
      *X_model*: post-impute / post-scale / post-FS / post-DR (explainer path).
      *X_display*: post-impute / **pre-scale** / post-FS when DR is skipped;
      after an active DR step both matrices are in component space.
    """
    pipeline = resolve_classification_pipeline(pipeline) or pipeline
    if not is_classification_pipeline(pipeline):
        raise ValueError('Expected a fitted classification sklearn Pipeline')

    X_in, _imputation_cols, _impute_step, scale_step, fs_step = _impute_pipeline_frame(
        pipeline, X, pkl_path=pkl_path, imputed_input=imputed_input,
    )

    X_pre_scale = X_in

    if scale_step is not None:
        scaled = _transform_scaling_step(scale_step, X_in.values, list(X_in.columns))
        X_in = pd.DataFrame(scaled, columns=X_in.columns, index=X_in.index)

    if fs_step is None:
        X_model = X_in
        X_display = X_in if scale_step is None else X_pre_scale
    else:
        X_model = _feature_selection_dataframe(fs_step, X_in)
        X_display = X_model
        if scale_step is not None:
            try:
                X_display = _feature_selection_dataframe(fs_step, X_pre_scale)
                if list(X_display.columns) != list(X_model.columns):
                    X_display = X_display.reindex(columns=list(X_model.columns))
            except Exception as exc:
                logger.warning(
                    '[CLASSIFICATION] Could not build pre-scale display matrix (%s); '
                    'using model-scale values for plot labels.',
                    exc,
                )
                X_display = X_model

    dr_step = pipeline.named_steps.get('dimensionality_reduction')
    if _pipeline_step_is_active(dr_step):
        X_model = _apply_dimensionality_reduction(dr_step, X_model)
        X_display = X_model
    return X_model, X_display


def transform_to_survival_model_input(pipeline, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Backward-compatible alias for :func:`transform_to_model_input`."""
    return transform_to_model_input(pipeline, X, **kwargs)


def prepare_interpretability_data(
    model,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    pkl_path: Optional[str] = None,
    imputed_input: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Returns (X_pipeline_train, X_pipeline_test, X_shap_train, X_shap_test).

    *X_pipeline_*: full input for ``pipeline.predict`` (all imputation features).
    *X_shap_*: post-feature-selection matrix with human-readable selected names.
    *X_test* may be None (train-on-all-data); then the test outputs are None.
    """
    expected = load_pipeline_input_feature_names(model, pkl_path=pkl_path)
    scale_step = (
        model.named_steps.get('scaling_method')
        if hasattr(model, 'named_steps') else None
    )

    X_pipe_train = align_pipeline_input(X_train, expected, scale_step=scale_step)
    X_pipe_test = (
        align_pipeline_input(X_test, expected, scale_step=scale_step)
        if X_test is not None else None
    )
    if expected and list(X_train.columns) != expected:
        n_pad = max(0, len(expected) - len(set(X_train.columns) & set(expected)))
        logger.info(
            'Aligned pipeline input to %d training features (%d missing columns padded as NaN)',
            len(expected),
            n_pad,
        )
    if hasattr(model, 'named_steps') and (
        'survival_model' in model.named_steps or 'feature_selection' in model.named_steps
    ):
        X_shap_train = transform_to_model_input(model, X_pipe_train, pkl_path=pkl_path, imputed_input=imputed_input)
        X_shap_test = (
            transform_to_model_input(model, X_pipe_test, pkl_path=pkl_path, imputed_input=imputed_input)
            if X_pipe_test is not None else None
        )
    else:
        X_shap_train = X_pipe_train
        X_shap_test = X_pipe_test

    return X_pipe_train, X_pipe_test, X_shap_train, X_shap_test


def is_regression_pipeline(model) -> bool:
    """True for fitted sklearn pipelines with a regression final step."""
    return (
        hasattr(model, 'named_steps')
        and 'regressor' in model.named_steps
        and 'survival_model' not in model.named_steps
        and 'classifier' not in model.named_steps
    )


def is_classification_pipeline(model) -> bool:
    """True for fitted sklearn pipelines with a classification final step."""
    return (
        hasattr(model, 'named_steps')
        and 'classifier' in model.named_steps
        and 'survival_model' not in model.named_steps
    )


def resolve_regression_pipeline(model):
    """Return the fitted regression Pipeline (unwraps GridSearchCV best_estimator_)."""
    if model is None:
        return None
    candidates = [model]
    best = getattr(model, 'best_estimator_', None)
    if best is not None:
        candidates.append(best)
    for cand in candidates:
        if is_regression_pipeline(cand):
            return cand
    return None


def resolve_classification_pipeline(model):
    """Return the fitted classification Pipeline (unwraps GridSearchCV best_estimator_)."""
    if model is None:
        return None
    candidates = [model]
    best = getattr(model, 'best_estimator_', None)
    if best is not None:
        candidates.append(best)
    for cand in candidates:
        if is_classification_pipeline(cand):
            return cand
    return None


def _sync_display_matrix_index(X_model: pd.DataFrame, X_display: pd.DataFrame) -> pd.DataFrame:
    """Keep display values but align row index with the model/explain matrix."""
    if X_display is None or X_model is None:
        return X_display
    if len(X_display) != len(X_model):
        return X_display
    out = X_display.copy()
    out.index = X_model.index
    return out


def prepare_classification_interpretability_data(
    model,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    pkl_path: Optional[str] = None,
    imputed_input: bool = False,
) -> Tuple[
    pd.DataFrame,
    Optional[pd.DataFrame],
    pd.DataFrame,
    Optional[pd.DataFrame],
    pd.DataFrame,
    Optional[pd.DataFrame],
]:
    """
    Classification interpretability matrices.

    Returns ``(X_pipeline_train, X_pipeline_test, X_shap_train, X_shap_test,
    X_display_train, X_display_test)``: *X_pipeline_* for ``pipeline.predict``
    (missing cols NaN), *X_shap_* post-FS explainer space, *X_display_*
    post-impute **pre-scale** post-FS for plot labels.
    """
    pipeline = resolve_classification_pipeline(model)
    if pipeline is None:
        raise ValueError('Expected a fitted classification pipeline with a classifier step')

    expected = load_pipeline_input_feature_names(pipeline, pkl_path=pkl_path)
    scale_step = pipeline.named_steps.get('scaling_method')

    X_pipe_train = align_pipeline_input(X_train, expected, scale_step=scale_step)
    X_pipe_test = (
        align_pipeline_input(X_test, expected, scale_step=scale_step)
        if X_test is not None else None
    )
    if expected and list(X_train.columns) != expected:
        n_pad = max(0, len(expected) - len(set(X_train.columns) & set(expected)))
        logger.info(
            'Aligned classification interpretability input to %d features '
            '(%d missing columns padded as NaN)',
            len(expected),
            n_pad,
        )

    X_shap_train, X_disp_train = transform_classification_to_model_and_display_input(
        pipeline, X_pipe_train, pkl_path=pkl_path, imputed_input=imputed_input,
    )
    X_disp_train = _sync_display_matrix_index(X_shap_train, X_disp_train)
    X_shap_test = None
    X_disp_test = None
    if X_pipe_test is not None:
        X_shap_test, X_disp_test = transform_classification_to_model_and_display_input(
            pipeline, X_pipe_test, pkl_path=pkl_path, imputed_input=imputed_input,
        )
        X_disp_test = _sync_display_matrix_index(X_shap_test, X_disp_test)

    return X_pipe_train, X_pipe_test, X_shap_train, X_shap_test, X_disp_train, X_disp_test


def prepare_regression_interpretability_data(
    model,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    pkl_path: Optional[str] = None,
    imputed_input: bool = False,
) -> Tuple[
    pd.DataFrame,
    Optional[pd.DataFrame],
    pd.DataFrame,
    Optional[pd.DataFrame],
    pd.DataFrame,
    Optional[pd.DataFrame],
]:
    """
    Regression interpretability matrices.

    Returns ``(X_pipeline_train, X_pipeline_test, X_shap_train, X_shap_test,
    X_display_train, X_display_test)``: *X_pipeline_* for ``pipeline.predict``
    (missing cols NaN), *X_shap_* post-FS/DR explainer space, *X_display_*
    post-impute **pre-scale** post-FS, or component space after an active DR.
    """
    pipeline = resolve_regression_pipeline(model)
    if pipeline is None:
        raise ValueError('Expected a fitted regression pipeline with a regressor step')

    expected = load_pipeline_input_feature_names(pipeline, pkl_path=pkl_path)
    scale_step = pipeline.named_steps.get('scaling_method')

    X_pipe_train = align_pipeline_input(X_train, expected, scale_step=scale_step)
    X_pipe_test = (
        align_pipeline_input(X_test, expected, scale_step=scale_step)
        if X_test is not None else None
    )
    if expected and list(X_train.columns) != expected:
        n_pad = max(0, len(expected) - len(set(X_train.columns) & set(expected)))
        logger.info(
            'Aligned regression interpretability input to %d features '
            '(%d missing columns padded as NaN)',
            len(expected),
            n_pad,
        )

    X_shap_train, X_disp_train = transform_regression_to_model_and_display_input(
        pipeline, X_pipe_train, pkl_path=pkl_path, imputed_input=imputed_input,
    )
    X_disp_train = _sync_display_matrix_index(X_shap_train, X_disp_train)
    X_shap_test = None
    X_disp_test = None
    if X_pipe_test is not None:
        X_shap_test, X_disp_test = transform_regression_to_model_and_display_input(
            pipeline, X_pipe_test, pkl_path=pkl_path, imputed_input=imputed_input,
        )
        X_disp_test = _sync_display_matrix_index(X_shap_test, X_disp_test)

    return X_pipe_train, X_pipe_test, X_shap_train, X_shap_test, X_disp_train, X_disp_test


def classification_display_values_to_model_frame(
    display_df: pd.DataFrame,
    scale_step,
    pipeline_input_columns: Optional[List[str]],
) -> pd.DataFrame:
    """
    Map pre-scale selected-feature values to model (scaled) space, column-wise.

    Each column is scaled independently (valid for sklearn column-wise scalers).
    Row-wise Normalizer is rejected, because other columns would be zero-filled
    and change the sample norm.
    """
    if scale_step is None or display_df is None:
        return display_df
    if scaling_step_is_row_normalizer(scale_step):
        raise ValueError(
            'Cannot map display values to model space column-wise for Normalizer; '
            'use the full pre-scale feature matrix and transform_to_model_input.'
        )
    cols = list(pipeline_input_columns or display_df.columns)
    if not cols:
        return display_df
    out = display_df.copy()
    for name in out.columns:
        if name not in cols:
            continue
        idx = cols.index(name)
        vals = np.asarray(out[name], dtype=float)
        n = len(vals)
        full = np.zeros((n, len(cols)), dtype=float)
        full[:, idx] = vals
        scaled_col = np.asarray(scale_step.transform(full), dtype=float)[:, idx]
        out[name] = scaled_col
    return out


regression_display_values_to_model_frame = classification_display_values_to_model_frame


def is_survival_pipeline(model) -> bool:
    return hasattr(model, 'named_steps') and 'survival_model' in model.named_steps
