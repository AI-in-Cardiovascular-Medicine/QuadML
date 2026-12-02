# -*- coding: utf-8 -*-
"""
Lightweight helpers for locating survival model output folders.

Pipeline metrics live in ``Final_Results.csv``. Per-combo exports are
``.pkl`` (under ``pkl_files/``), selected-features CSVs, and model-specific
files such as ``Weibull_Coefficients.json``, ``Log-Normal_Coefficients.json``,
``Log-Logistic_Coefficients.json``. ML models (e.g. ``Random Survival Forest (RSF)``)
store ``pkl_files/`` and selected-features CSVs only, not ``*_results.json`` sidecars.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from survival_config import SURVIVAL_MODEL_DISPLAY_ORDER
from survival_model_export import (
    PKL_SUBDIR,
    make_combo_subdirectory_name,
    make_pipeline_artifact_id,
    model_output_dir,
    pipeline_combo_dir,
    pipeline_storage_id,
    resolve_existing_pkl_path,
)
from shared.results.abbreviations import pipeline_row_from_search_combo

logger = logging.getLogger(__name__)

LEGACY_ARTIFACTS_DIRNAME = 'artifacts'
LEGACY_RESULTS_JSON_SUFFIX = '_results.json'


def cleanup_legacy_combo_results_json(output_folder: str) -> None:
    """Remove obsolete per-combo ``*_results.json`` files from prior runs."""
    if not output_folder or not os.path.isdir(output_folder):
        return
    removed = 0
    for model_name in SURVIVAL_MODEL_DISPLAY_ORDER:
        model_dir = os.path.join(output_folder, model_name)
        if not os.path.isdir(model_dir):
            continue
        for fname in os.listdir(model_dir):
            if fname.endswith(LEGACY_RESULTS_JSON_SUFFIX):
                try:
                    os.remove(os.path.join(model_dir, fname))
                    removed += 1
                except OSError as exc:
                    logger.debug('Could not remove %s: %s', fname, exc)
    if removed:
        print(f'[SURVIVAL] Removed {removed} legacy *_results.json file(s).')


def _pipeline_row_to_catalog_entry(
    row: pd.Series,
    output_folder: str,
) -> Dict[str, Any]:
    model_name = str(row.get('Survival Model', '') or '')
    fs = str(row.get('Feature Selection', '') or '')
    scaling = str(row.get('Scaling Method', '') or '')
    impute = str(row.get('Imputation Algorithm', '') or '')
    dr = row.get('Dimensionality Reduction')
    dr = 'None' if dr is None or pd.isna(dr) or not str(dr).strip() else str(dr).strip()
    model_dir = model_output_dir(output_folder, model_name)
    return {
        'model': model_name,
        'feature_selection': fs,
        'dimensionality_reduction': dr,
        'scaling_method': scaling,
        'imputation': impute,
        'artifact_dir': model_dir,
        'model_dir': model_dir,
        'metrics_row': row.to_dict(),
    }


def scan_pipeline_catalog(output_folder: str) -> List[Dict[str, Any]]:
    """List pipeline entries from ``Final_Results.csv``."""
    csv_path = os.path.join(output_folder, 'Final_Results.csv')
    if not os.path.isfile(csv_path):
        return []
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        logger.warning('Could not read Final_Results.csv: %s', exc)
        return []
    if df.empty or 'Survival Model' not in df.columns:
        return []

    pipelines: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        if pd.isna(row.get('Survival Model')):
            continue
        pipelines.append(_pipeline_row_to_catalog_entry(row, output_folder))
    return pipelines


def _combo_has_exports(
    output_folder: str,
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
) -> bool:
    """True if this pipeline combo left artifacts on disk (pkl or selected-features CSV)."""
    row = pipeline_row_from_search_combo(
        'survival',
        model_name,
        feature_selection,
        scaling_method,
        imputation,
        '',
    )
    pkl_dir = os.path.join(output_folder, PKL_SUBDIR)
    if resolve_existing_pkl_path(pkl_dir, row, 'survival'):
        return True
    model_dir = model_output_dir(output_folder, model_name)
    abbrev_stem = pipeline_storage_id(
        model_name, feature_selection, scaling_method, imputation,
    )
    abbrev_train_csv = os.path.join(model_dir, f'{abbrev_stem} selected features train.csv')
    if os.path.isfile(abbrev_train_csv):
        return True
    legacy_prefix = f'{model_name} {feature_selection} {scaling_method} {imputation}'
    legacy_train_csv = os.path.join(model_dir, f'{legacy_prefix} selected features train.csv')
    return os.path.isfile(legacy_train_csv)


def resolve_pipeline_artifact_dir(
    output_folder: str,
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
) -> str:
    """Return the flat model output folder when the combo exists in ``Final_Results.csv`` or on disk."""
    model_dir = model_output_dir(output_folder, model_name)
    candidates = [
        model_dir,
        pipeline_combo_dir(
            output_folder, model_name, feature_selection, scaling_method, imputation,
        ),
        os.path.join(model_dir, make_combo_subdirectory_name(
            feature_selection, scaling_method, imputation,
        )),
        os.path.join(
            output_folder, LEGACY_ARTIFACTS_DIRNAME,
            make_pipeline_artifact_id(
                model_name, feature_selection, scaling_method, imputation,
            ),
        ),
    ]
    if _combo_has_exports(output_folder, model_name, feature_selection, scaling_method, imputation):
        return model_dir
    for path in candidates:
        if os.path.isdir(path):
            return model_dir if path == model_dir else path
    return model_dir


def resolve_pipeline_storage_id(
    output_folder: str,
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> str:
    return pipeline_storage_id(
        model_name, feature_selection, scaling_method, imputation,
        dimensionality_reduction=dimensionality_reduction,
    )


resolve_pipeline_combo_dir = resolve_pipeline_artifact_dir
