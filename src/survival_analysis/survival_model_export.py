# -*- coding: utf-8 -*-
"""
Export fitted survival pipelines for Interpretability and reproducibility.

Saves:
  - joblib .pkl of the full fitted Pipeline (optional cleaning, imputation, scaling, FS, DR, survival model)
  - CSV tables of selected features + time/event columns (train and test) under each model folder

``pkl_files/`` also stores ``<basename>_pipeline_input_features.json`` for interpretability alignment.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from shared.data.data_clean import apply_pre_imputation_steps

from shared.results.abbreviations import (
    legacy_flat_export_basename_from_row,
    pipeline_row_from_search_combo,
    resolve_existing_pkl_path,
    safe_pipeline_filename_stem,
)

logger = logging.getLogger(__name__)

PKL_SUBDIR = 'pkl_files'
MAX_BASENAME_LEN = 180
WEIBULL_COEFFICIENTS_JSON = 'Weibull_Coefficients.json'
COX_COEFFICIENTS_JSON = 'Cox_Coefficients.json'

_AFT_COEFFICIENTS_JSON = {
    'Weibull AFT': WEIBULL_COEFFICIENTS_JSON,
    'Log-Normal AFT': 'Log-Normal_Coefficients.json',
    'Log-Logistic AFT': 'Log-Logistic_Coefficients.json',
}


def aft_coefficients_json_filename(model_name: str) -> str:
    return _AFT_COEFFICIENTS_JSON.get(model_name, f'{model_name.replace(" ", "_")}_Coefficients.json')


def cox_coefficients_json_path(model_dir: str) -> str:
    return os.path.join(model_dir, COX_COEFFICIENTS_JSON)


def weibull_coefficients_json_path(model_dir: str) -> str:
    """``<output>/Weibull AFT/Weibull_Coefficients.json`` (all pipeline combos keyed by storage_id)."""
    return os.path.join(model_dir, WEIBULL_COEFFICIENTS_JSON)


def aft_coefficients_json_path(model_dir: str, model_name: str) -> str:
    return os.path.join(model_dir, aft_coefficients_json_filename(model_name))


def list_aft_coefficients_json_filenames() -> List[str]:
    """All ``*_Coefficients.json`` basenames written for parametric AFT models."""
    return list(_AFT_COEFFICIENTS_JSON.values())


def model_dir_has_survival_exports(model_dir: str) -> bool:
    """True if a flat model folder contains AFT coefficient JSON, PKL, or feature CSV exports."""
    if not model_dir or not os.path.isdir(model_dir):
        return False
    for fn in list_aft_coefficients_json_filenames():
        if os.path.isfile(os.path.join(model_dir, fn)):
            return True
    if os.path.isfile(os.path.join(model_dir, COX_COEFFICIENTS_JSON)):
        return True
    try:
        names = os.listdir(model_dir)
    except OSError:
        return False
    if any('selected features' in f.lower() and f.lower().endswith('.csv') for f in names):
        return True
    pkl_dir = os.path.join(model_dir, PKL_SUBDIR)
    if os.path.isdir(pkl_dir) and any(f.endswith('.pkl') for f in os.listdir(pkl_dir)):
        return True
    return False


def load_aft_coefficients_entry(
    output_folder: str,
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> Optional[Dict[str, Any]]:
    """Load one pipeline block from ``<Model>_Coefficients.json`` (or None)."""
    storage_id = pipeline_storage_id(
        model_name, feature_selection, scaling_method, imputation,
        dimensionality_reduction=dimensionality_reduction,
    )
    path = aft_coefficients_json_path(model_output_dir(output_folder, model_name), model_name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            doc = json.load(f)
        pipelines = doc.get('pipelines') if isinstance(doc, dict) else None
        if not isinstance(pipelines, dict):
            return None
        entry = pipelines.get(storage_id)
        return entry if isinstance(entry, dict) else None
    except Exception as exc:
        logger.warning('[SURVIVAL] Could not read coefficients %s: %s', path, exc)
        return None


@contextmanager
def _exclusive_file_lock(path: str):
    """Cross-process lock on ``<path>.lock`` (parallel outer workers share one JSON)."""
    lock_file = None
    try:
        lock_file = open(f'{path}.lock', 'a+b')
        if os.name == 'nt':
            import msvcrt
            import time

            for _ in range(250):
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.02)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    except Exception as exc:
        logger.warning('[SURVIVAL] Could not lock %s: %s', path, exc)
    try:
        yield
    finally:
        if lock_file is not None:
            try:
                if os.name == 'nt':
                    import msvcrt

                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            lock_file.close()


def _update_pipelines_json(path: str, model_name: str, storage_id: str, payload: Dict[str, Any]) -> None:
    """Locked read-modify-write of one pipeline entry; atomic replace, unreadable file kept aside."""
    with _exclusive_file_lock(path):
        doc: Dict[str, Any] = {'model': model_name, 'pipelines': {}}
        if os.path.isfile(path):
            try:
                with open(path, encoding='utf-8') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict) and isinstance(loaded.get('pipelines'), dict):
                    doc = loaded
            except Exception as exc:
                backup = f'{path}.unreadable'
                logger.warning('[SURVIVAL] Could not read %s (%s); kept as %s.', path, exc, backup)
                try:
                    os.replace(path, backup)
                except OSError:
                    pass
        doc['pipelines'][storage_id] = payload
        doc['updated'] = datetime.now().isoformat()
        tmp_path = f'{path}.{os.getpid()}.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(doc, f, indent=2, default=str)
        os.replace(tmp_path, path)


def save_aft_coefficients_json(
    model_dir: str,
    model_name: str,
    storage_id: str,
    fitted_pipeline,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    *,
    aft=None,
    fit_metrics=None,
) -> Optional[str]:
    """Append or update one pipeline entry in ``<Model>_Coefficients.json`` under the model folder."""
    try:
        from survival_metrics import (
            build_aft_coefficients_payload,
            extract_aft_fitter,
        )
    except ImportError:
        from .survival_metrics import (  # type: ignore
            build_aft_coefficients_payload,
            extract_aft_fitter,
        )

    if aft is None:
        aft = extract_aft_fitter(fitted_pipeline, model_name)
    if aft is None:
        logger.warning('[SURVIVAL] %s coefficients not saved: no fitted AFT model.', model_name)
        return None

    os.makedirs(model_dir, exist_ok=True)
    path = aft_coefficients_json_path(model_dir, model_name)

    payload = build_aft_coefficients_payload(
        aft,
        model_name,
        feature_selection=feature_selection,
        scaling_method=scaling_method,
        imputation=imputation,
        storage_id=storage_id,
        fit_metrics=fit_metrics,
    )
    _update_pipelines_json(path, model_name, storage_id, payload)

    logger.info('[SURVIVAL] Saved %s coefficients: %s', model_name, path)
    return path


def save_cox_coefficients_json(
    model_dir: str,
    storage_id: str,
    fitted_pipeline,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    *,
    cph=None,
) -> Optional[str]:
    """Append or update one pipeline entry in ``Cox_Coefficients.json`` under the Cox model folder."""
    try:
        from survival_metrics import build_cox_coefficients_payload, extract_cox_ph_fitter
    except ImportError:
        from .survival_metrics import (  # type: ignore
            build_cox_coefficients_payload,
            extract_cox_ph_fitter,
        )

    if cph is None:
        cph = extract_cox_ph_fitter(fitted_pipeline)
    if cph is None:
        logger.warning('[SURVIVAL] Cox coefficients not saved: no fitted CoxPHFitter.')
        return None

    os.makedirs(model_dir, exist_ok=True)
    path = cox_coefficients_json_path(model_dir)
    model_name = 'Cox Proportional Hazards'

    payload = build_cox_coefficients_payload(
        cph,
        feature_selection=feature_selection,
        scaling_method=scaling_method,
        imputation=imputation,
        storage_id=storage_id,
    )
    _update_pipelines_json(path, model_name, storage_id, payload)

    logger.info('[SURVIVAL] Saved Cox coefficients: %s', path)
    return path


def save_weibull_aft_coefficients_json(
    model_dir: str,
    storage_id: str,
    fitted_pipeline,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
) -> Optional[str]:
    """Backward-compatible wrapper for Weibull coefficient JSON."""
    return save_aft_coefficients_json(
        model_dir,
        'Weibull AFT',
        storage_id,
        fitted_pipeline,
        feature_selection,
        scaling_method,
        imputation,
    )


def build_safe_export_basename(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> str:
    """Filesystem-safe abbreviated stem shared by .pkl and selected-features CSV files."""
    row = pipeline_row_from_search_combo(
        'survival',
        model_name,
        feature_selection,
        scaling_method,
        imputation,
        '',
        dimensionality_reduction=dimensionality_reduction,
    )
    return safe_pipeline_filename_stem(row, 'survival')


def legacy_build_safe_export_basename(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> str:
    """Pre-abbreviation export stem (sanitized full names)."""
    row = pipeline_row_from_search_combo(
        'survival',
        model_name,
        feature_selection,
        scaling_method,
        imputation,
        '',
        dimensionality_reduction=dimensionality_reduction,
    )
    return legacy_flat_export_basename_from_row(row, 'survival')


def resolve_export_basename(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    *,
    output_folder: Optional[str] = None,
    dimensionality_reduction: str = 'None',
) -> str:
    """Prefer abbreviated stem; fall back to legacy when loading existing artifacts."""
    row = pipeline_row_from_search_combo(
        'survival',
        model_name,
        feature_selection,
        scaling_method,
        imputation,
        '',
        dimensionality_reduction=dimensionality_reduction,
    )
    if output_folder:
        pkl_dir = os.path.join(output_folder, PKL_SUBDIR)
        existing = resolve_existing_pkl_path(pkl_dir, row, 'survival')
        if existing:
            return os.path.splitext(os.path.basename(existing))[0]
    return safe_pipeline_filename_stem(row, 'survival')


def model_output_dir(output_folder: str, model_name: str) -> str:
    """Flat folder for one survival model (all combos share this directory)."""
    return os.path.join(output_folder, str(model_name))


def pipeline_storage_id(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> str:
    """Unique stem for files belonging to one pipeline combination."""
    return build_safe_export_basename(
        model_name, feature_selection, scaling_method, imputation,
        dimensionality_reduction=dimensionality_reduction,
    )


def make_combo_subdirectory_name(
    feature_selection: str,
    scaling_method: str,
    imputation: str,
) -> str:
    """Legacy combo subfolder slug (older runs only)."""
    raw = '__'.join(
        str(p).strip() for p in (feature_selection, scaling_method, imputation)
    )
    safe = re.sub(r'[^\w\-]+', '_', raw)
    return safe[:160] or 'pipeline'


def pipeline_combo_dir(
    output_folder: str,
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
) -> str:
    """Legacy path: ``<output>/<model>/<combo_slug>/`` (pre-flat layout)."""
    return os.path.join(
        output_folder,
        str(model_name),
        make_combo_subdirectory_name(feature_selection, scaling_method, imputation),
    )


def make_pipeline_artifact_id(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
) -> str:
    """Legacy id (includes model name) for older ``artifacts/<id>/`` layouts."""
    raw = '__'.join(
        str(p).strip() for p in (model_name, feature_selection, scaling_method, imputation)
    )
    safe = re.sub(r'[^\w\-]+', '_', raw)
    return safe[:160] or 'pipeline'


def _impute_to_dataframe(impute_step, X: pd.DataFrame) -> pd.DataFrame:
    """Run imputation once and return a DataFrame with ``X``'s columns/index."""
    imputed = impute_step.transform(X)
    if isinstance(imputed, pd.DataFrame):
        return imputed
    return pd.DataFrame(imputed, columns=X.columns, index=X.index)


def get_selected_feature_names(
    fitted_pipeline,
    X: pd.DataFrame,
    *,
    imputed_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    """
    Feature names retained by the fitted feature-selection step (pre-scaling model input).

    Pass ``imputed_df`` when the caller already imputed ``X`` to avoid a second
    ``impute_step.transform`` pass.
    """
    fs_step = fitted_pipeline.named_steps['feature_selection']
    if imputed_df is None:
        impute_step = fitted_pipeline.named_steps['imputation_method']
        imputed_df = _impute_to_dataframe(impute_step, apply_pre_imputation_steps(fitted_pipeline, X))
    return list(fs_step.get_selected_features(imputed_df))


def selected_features_and_input_count(fitted_pipeline, X: pd.DataFrame) -> Tuple[List[str], int]:
    """(selected feature names, number of features entering selection) on ``X``."""
    impute_step = fitted_pipeline.named_steps['imputation_method']
    imputed_df = _impute_to_dataframe(impute_step, apply_pre_imputation_steps(fitted_pipeline, X))
    return get_selected_feature_names(fitted_pipeline, X, imputed_df=imputed_df), imputed_df.shape[1]


def build_selected_features_table(
    fitted_pipeline,
    X: pd.DataFrame,
    duration: Union[pd.Series, np.ndarray],
    event: Union[pd.Series, np.ndarray],
    *,
    duration_column: str = 'duration',
    event_column: str = 'event',
) -> pd.DataFrame:
    """Imputed selected features plus survival outcome columns (for Interpretability CSV load).
    Export all imputed columns so SurvSHAP/SHAP can
    re-apply the row norm without NaN-padding unselected features.
    """
    from shared.interpretability.interpretability_pipeline import export_columns_for_selected_features_csv

    impute_step = fitted_pipeline.named_steps['imputation_method']
    imputed_df = _impute_to_dataframe(impute_step, apply_pre_imputation_steps(fitted_pipeline, X))
    feature_names = get_selected_feature_names(
        fitted_pipeline, X, imputed_df=imputed_df,
    )
    cols = export_columns_for_selected_features_csv(
        imputed_df,
        feature_names,
        fitted_pipeline.named_steps.get('scaling_method'),
    )
    if not cols:
        cols = list(imputed_df.columns)

    table = imputed_df[cols].copy()
    table[duration_column] = np.asarray(duration, dtype=float).ravel()
    table[event_column] = np.asarray(event, dtype=int).ravel()
    return table


def save_fitted_pipeline_pkl(
    output_folder: str,
    basename: str,
    fitted_pipeline,
) -> str:
    """Persist ``search.best_estimator_`` under ``<output>/pkl_files/``."""
    pkl_dir = os.path.join(output_folder, PKL_SUBDIR)
    os.makedirs(pkl_dir, exist_ok=True)
    filename = basename if basename.endswith('.pkl') else f'{basename}.pkl'
    if len(filename) > 200:
        filename = filename[:196] + '.pkl'
    path = os.path.join(pkl_dir, filename)
    # Ensure custom step classes resolve when the .pkl is loaded later
    import survival_estimator  # noqa: F401
    import shared.pipeline.feature_selector as FeatureSelector  # noqa: F401
    import survival_pipeline_transforms  # noqa: F401  (pickle aliases + FS step)
    import shared.pipeline.imputation as Imputation  # noqa: F401  (SurvivalImputationStep)
    import shared.pipeline.scaling  # noqa: F401  (SurvivalScalingStep)

    # Prefer stdlib pickle first: when dill is imported (common under pytest / some
    # envs), joblib may walk unpicklable DeepSurv fit-time objects. Fall back to
    # joblib for non-DeepSurv pipelines if plain pickle fails. Sidecar records
    # library versions for load-time checks.
    from shared.pipeline.pipeline_serialization import save_pipeline_pickle_or_joblib

    save_pipeline_pickle_or_joblib(path, fitted_pipeline)
    logger.info('[SURVIVAL] Saved fitted pipeline: %s', path)
    return path


def export_selected_features_csv(
    table: pd.DataFrame,
    output_folder: str,
    file_label: str,
) -> str:
    """Write one selected-features table; ``file_label`` is the full filename."""
    os.makedirs(output_folder, exist_ok=True)
    path = os.path.join(output_folder, file_label)
    table.to_csv(path, index=False)
    return path


def export_pipeline_outputs_for_interpretability(
    output_folder: str,
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    fitted_pipeline,
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame],
    duration_train,
    event_train,
    duration_test,
    event_test,
    *,
    duration_column: str = 'duration',
    event_column: str = 'event',
    also_save_under_model_dir: Optional[str] = None,
    model_dir: Optional[str] = None,
    sample_id_train=None,
    sample_id_test=None,
    dimensionality_reduction: str = 'None',
) -> dict:
    """
    Save .pkl under ``<output>/pkl_files/`` and CSVs under ``<output>/<model>/``.

    Returns metadata dict (paths and feature names) for JSON/manifest.
    """
    basename = build_safe_export_basename(
        model_name, feature_selection, scaling_method, imputation,
        dimensionality_reduction=dimensionality_reduction,
    )
    csv_dir = model_dir or also_save_under_model_dir or model_output_dir(output_folder, model_name)
    os.makedirs(csv_dir, exist_ok=True)
    pkl_path = save_fitted_pipeline_pkl(output_folder, basename, fitted_pipeline)
    pipeline_input_names = list(X_train.columns)
    pkl_dir = os.path.join(output_folder, PKL_SUBDIR)
    pipeline_features_json = os.path.join(pkl_dir, f'{basename}_pipeline_input_features.json')
    try:
        with open(pipeline_features_json, 'w', encoding='utf-8') as fh:
            json.dump({'feature_names': pipeline_input_names}, fh, indent=2)
        logger.info('[SURVIVAL] Saved pipeline input features: %s', pipeline_features_json)
    except OSError as exc:
        logger.warning('[SURVIVAL] Could not write %s: %s', pipeline_features_json, exc)

    train_table = build_selected_features_table(
        fitted_pipeline, X_train, duration_train, event_train,
        duration_column=duration_column, event_column=event_column,
    )
    test_table = None
    if X_test is not None and duration_test is not None and event_test is not None:
        test_table = build_selected_features_table(
            fitted_pipeline, X_test, duration_test, event_test,
            duration_column=duration_column, event_column=event_column,
        )
    # Reuse columns from the already-built train table (no third impute on X_train).
    outcome_cols = {duration_column, event_column}
    feature_names = [c for c in train_table.columns if c not in outcome_cols]

    from shared.data.sample_id import attach_sample_id_column

    train_table = attach_sample_id_column(train_table, sample_id_train)
    if test_table is not None:
        test_table = attach_sample_id_column(test_table, sample_id_test)

    prefix = f'{basename} selected features'
    train_csv_name = f'{prefix} train.csv'
    test_csv_name = f'{prefix} test.csv'

    train_csv_path = export_selected_features_csv(train_table, csv_dir, train_csv_name)
    test_csv_path = None
    if test_table is not None:
        test_csv_path = export_selected_features_csv(test_table, csv_dir, test_csv_name)

    meta_path = os.path.join(csv_dir, f'{prefix} meta.json')
    meta_payload = {
        'duration_column': duration_column,
        'event_column': event_column,
        'selected_features_train_csv': os.path.basename(train_csv_path),
        'export_basename': basename,
    }
    if test_csv_path:
        meta_payload['selected_features_test_csv'] = os.path.basename(test_csv_path)
    try:
        with open(meta_path, 'w', encoding='utf-8') as fh:
            json.dump(meta_payload, fh, indent=2)
        logger.info('[SURVIVAL] Saved interpretability outcome meta: %s', meta_path)
    except OSError as exc:
        logger.warning('[SURVIVAL] Could not write %s: %s', meta_path, exc)
        meta_path = None

    return {
        'export_basename': basename,
        'pkl_path': pkl_path,
        'duration_column': duration_column,
        'event_column': event_column,
        'pipeline_input_feature_names': list(X_train.columns),
        'selected_features_train_csv': train_csv_path,
        'selected_features_test_csv': test_csv_path,
        'selected_features_meta_json': meta_path,
        'selected_feature_names': feature_names,
        'n_selected_features': len(feature_names),
    }
