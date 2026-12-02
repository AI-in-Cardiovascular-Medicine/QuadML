# -*- coding: utf-8 -*-
"""
Filesystem paths for clustering search exports, matching the other tasks: one
folder per algorithm under output_folder plus a shared Final_Results.csv.

Each imputation x scaling x FS x DR x model combo gets a short storage_id from
shared.results.abbreviations.safe_pipeline_filename_stem (DR is its own stage, so names
stay unique). The CSVs (assignments, transformed features, cluster profiles)
and plots in ``<Model>/`` share that id. model_dir_has_clustering_exports()
serves resume/skip checks.
"""
from __future__ import annotations

import os
import re

from shared.results.abbreviations import (
    legacy_flat_export_basename_from_row,
    pipeline_row_from_search_combo,
    safe_pipeline_filename_stem,
)

MAX_BASENAME_LEN = 180


def build_safe_export_basename(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> str:
    """Filesystem-safe abbreviated stem shared by CSV and plot files."""
    row = pipeline_row_from_search_combo(
        'clustering',
        model_name,
        str(feature_selection or 'None'),
        scaling_method,
        imputation,
        '',
        dimensionality_reduction=str(dimensionality_reduction or 'None'),
    )
    return safe_pipeline_filename_stem(row, 'clustering')


def legacy_build_safe_export_basename(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> str:
    """Pre-abbreviation export stem (sanitized full names)."""
    row = pipeline_row_from_search_combo(
        'clustering',
        model_name,
        str(feature_selection or 'None'),
        scaling_method,
        imputation,
        '',
        dimensionality_reduction=str(dimensionality_reduction or 'None'),
    )
    return legacy_flat_export_basename_from_row(row, 'clustering')


def model_output_dir(output_folder: str, model_name: str) -> str:
    """Flat folder for one clustering model (all combos share this directory)."""
    return os.path.join(output_folder, str(model_name))


def pipeline_storage_id(
    model_name: str,
    feature_selection: str,
    scaling_method: str,
    imputation: str,
    dimensionality_reduction: str = 'None',
) -> str:
    """Unique stem for one imputation x scaling x FS x DR x model combination."""
    return build_safe_export_basename(
        model_name,
        feature_selection,
        scaling_method,
        imputation,
        dimensionality_reduction=dimensionality_reduction,
    )


# Identifier columns of the assignments CSV (not clustering features):
# sample ID and 0-based row in final_file.csv, kept correct when cleaning drops rows.
ASSIGNMENT_ID_COLUMNS = ('sample_id', 'final_file_row')


def assignments_csv_path(model_dir: str, storage_id: str) -> str:
    return os.path.join(model_dir, f'{storage_id}_assignments.csv')


def profiles_csv_path(model_dir: str, storage_id: str) -> str:
    return os.path.join(model_dir, f'{storage_id}_cluster_profiles.csv')


def transformed_features_csv_path(model_dir: str, storage_id: str) -> str:
    """Preprocessed feature matrix used for PCA/t-SNE/UMAP plots (impute, scale, FS, DR)."""
    return os.path.join(model_dir, f'{storage_id}_features_transformed.csv')


def model_dir_has_clustering_exports(model_dir: str) -> bool:
    """True if a model folder contains clustering CSV or plot exports."""
    if not model_dir or not os.path.isdir(model_dir):
        return False
    try:
        names = os.listdir(model_dir)
    except OSError:
        return False
    for fn in names:
        lower = fn.lower()
        if lower.endswith('.csv') and ('assignments' in lower or 'cluster_profiles' in lower):
            return True
        if lower.endswith('.png'):
            return True
    return False
