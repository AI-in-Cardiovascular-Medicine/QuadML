# -*- coding: utf-8 -*-
"""
Map a Final_Results.csv row to its interpretability files and session cache keys.

Files: pkl_files/<stem>.pkl and selected-features train/test CSVs in the model
folder, plus ``<stem> selected features external.csv`` under
``external_folder/<ModelName>/``. Disk stems omit the cleaning prefix that CSV
rows include, so the full stem and old Abbreviations names are also tried.

A session needs the .pkl, the train CSV and a test or external CSV (no test CSV
when trained on all data). The cache key covers files, method and mode, not plot type.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from shared.results.abbreviations import (
    full_name_from_abbrev,
    pipeline_pkl_candidate_stems,
    prepare_pipeline_row_data,
    resolve_existing_pkl_path,
    safe_pipeline_filename_stem,
)

PKL_SUBDIR = 'pkl_files'
EXTERNAL_SUBDIR = 'external_folder'
TRAIN_FEATURES_SUFFIX = ' selected features train.csv'
TEST_FEATURES_SUFFIX = ' selected features test.csv'
EXTERNAL_FEATURES_SUFFIX = ' selected features external.csv'
_FEATURES_SUFFIX_BY_SPLIT = {
    'train': TRAIN_FEATURES_SUFFIX,
    'test': TEST_FEATURES_SUFFIX,
    'external': EXTERNAL_FEATURES_SUFFIX,
}

# ---------------------------------------------------------------------------
# Supported modes and prepare/cache settings
# ---------------------------------------------------------------------------
INTERPRETABILITY_V1_GUI_MODES = frozenset({'classification', 'regression', 'survival'})

# Methods that run Interpret.explainer() during Prepare (reuse across plot types).
EXPLAINER_PREPARE_METHODS = frozenset({
    'SHAP',
    'Kernel SHAP',
    'LIME',
    'SurvSHAP',
})

# Methods that only need a loaded Interpret session (no explainer precompute).
SESSION_ON_DEMAND_METHODS = frozenset({
    'Permutation Importance',
    'Partial Dependence Plot',
    'ICE',
    'Risk Score Analysis',
    'SurvivalLIME',
    'Cox Coefficients',
    'AFT Acceleration Factors',
})

# Keys stored in InterpretabilityGUI._interpret_session_cache values.
INTERPRET_SESSION_ENTRY_KEYS = (
    'interpret',
    'feature_names',
    'method',
    'max_features',
    'prepared_at',
    'gui_mode',
)


@dataclass(frozen=True)
class InterpretabilityArtifacts:
    """Resolved on-disk paths for one pipeline interpretability session."""

    pipeline_stem: str
    results_root: str
    classifier_dir: str
    pkl_path: Optional[str] = None
    train_csv_path: Optional[str] = None
    test_csv_path: Optional[str] = None
    external_csv_path: Optional[str] = None
    missing: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_complete(self) -> bool:
        return not self.missing

    def missing_message(self) -> str:
        if self.is_complete:
            return ''
        return 'Missing: ' + ', '.join(self.missing)


def results_root_from_parent_gui(parent) -> Optional[str]:
    """Results directory containing Final_Results.csv (same rules as Visualization)."""
    path = getattr(parent, 'results_file_path', None)
    if path and os.path.isfile(path):
        return os.path.dirname(os.path.abspath(path))
    out = getattr(parent, 'output_dir', None) or ''
    if out and os.path.isdir(out):
        return os.path.abspath(out)
    return None


def pipeline_stem_from_row(data: Mapping[str, Any], *, mode: str = 'classification') -> str:
    return safe_pipeline_filename_stem(prepare_pipeline_row_data(data), mode)


def _legacy_spaced_prefix(row: Mapping[str, Any], mode: str = 'classification') -> str:
    """Legacy export prefix with spaces between full pipeline stage names."""
    mode = (mode or 'classification').strip().lower()
    if mode == 'regression':
        model_field = 'Regressor'
    elif mode == 'survival':
        model_field = 'Survival Model'
    else:
        model_field = 'Classifier'
    parts = (
        str(row.get(model_field, '') or '').strip(),
        str(row.get('Feature Selection', '') or '').strip(),
        str(row.get('Scaling Method', '') or '').strip(),
        str(row.get('Imputation Algorithm', '') or '').strip(),
    )
    return ' '.join(p for p in parts if p)


def _row_without_cleaning(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy of a pipeline row with cleaning fields removed."""
    cleaned = dict(prepare_pipeline_row_data(row))
    cleaned.pop('Cleaning Method', None)
    cleaned.pop('cleaning_method', None)
    return cleaned


def search_export_stem(row: Mapping[str, Any], mode: str) -> str:
    """
    Filename stem used when search saves .pkl / feature CSVs.

    Search builds ``pipeline_row_from_search_combo`` without ``Cleaning Method``, so
    on-disk stems omit the cleaning prefix even though ``Final_Results.csv`` rows
    include it.
    """
    return safe_pipeline_filename_stem(_row_without_cleaning(row), mode)


def _artifact_stem_candidates(row: Mapping[str, Any], mode: str) -> Tuple[str, ...]:
    """Stems to try when locating pkl / selected-features CSV exports."""
    prepared = prepare_pipeline_row_data(dict(row))
    stems: List[str] = []

    def _add(stem: str) -> None:
        token = (stem or '').strip()
        if token and token not in stems:
            stems.append(token)

    _add(search_export_stem(prepared, mode))
    _add(safe_pipeline_filename_stem(prepared, mode))
    for legacy in pipeline_pkl_candidate_stems(prepared, mode):
        _add(legacy)
    return tuple(stems)


def _model_dir_candidates(results_root: str, row: Mapping[str, Any], mode: str) -> Tuple[str, ...]:
    """Possible per-model output folders under ``results_root``."""
    mode = (mode or 'classification').strip().lower()
    if mode == 'regression':
        model_field, category = 'Regressor', 'regressor'
    elif mode == 'survival':
        model_field, category = 'Survival Model', 'survival'
    else:
        model_field, category = 'Classifier', 'classifier'
    model_name = str(row.get(model_field, '') or '').strip()
    dirs: List[str] = []
    if model_name:
        dirs.append(os.path.join(results_root, model_name))
        full_name = full_name_from_abbrev(model_name, category=category)
        if full_name:
            alt = os.path.join(results_root, full_name)
            if alt not in dirs:
                dirs.append(alt)
    return tuple(dirs)


def _external_csv_dir_candidates(
    results_root: str,
    row: Mapping[str, Any],
    mode: str,
) -> Tuple[str, ...]:
    """Folders where search writes ``<stem> selected features external.csv``."""
    ext_root = os.path.join(results_root, EXTERNAL_SUBDIR)
    dirs: List[str] = []
    for model_dir in _model_dir_candidates(results_root, row, mode):
        candidate = os.path.join(ext_root, os.path.basename(model_dir))
        if candidate not in dirs:
            dirs.append(candidate)
    if ext_root not in dirs:
        dirs.append(ext_root)
    for model_dir in _model_dir_candidates(results_root, row, mode):
        if model_dir not in dirs:
            dirs.append(model_dir)
    return tuple(dirs)


def _resolve_pkl_path(pkl_dir: str, row: Mapping[str, Any], mode: str) -> Optional[str]:
    for stem in _artifact_stem_candidates(row, mode):
        path = os.path.join(pkl_dir, f'{stem}.pkl')
        if os.path.isfile(path):
            return path
    return resolve_existing_pkl_path(pkl_dir, row, mode)


def _resolve_selected_features_csv(
    classifier_dirs: Sequence[str],
    row: Mapping[str, Any],
    *,
    mode: str,
    split: str,
) -> Optional[str]:
    suffix = _FEATURES_SUFFIX_BY_SPLIT.get((split or 'test').strip().lower(), TEST_FEATURES_SUFFIX)
    stems = _artifact_stem_candidates(row, mode)

    for classifier_dir in classifier_dirs:
        for stem in stems:
            candidate = os.path.join(classifier_dir, f'{stem}{suffix}')
            if os.path.isfile(candidate):
                return candidate
        legacy_prefix = _legacy_spaced_prefix(row, mode)
        if legacy_prefix:
            candidate = os.path.join(classifier_dir, f'{legacy_prefix}{suffix}')
            if os.path.isfile(candidate):
                return candidate
        if os.path.isdir(classifier_dir):
            for name in os.listdir(classifier_dir):
                if not name.endswith(suffix):
                    continue
                for stem in stems:
                    if name.startswith(stem):
                        return os.path.join(classifier_dir, name)
    return None


def resolve_mode_interpretability_artifacts(
    results_root: str,
    pipeline_row: Mapping[str, Any],
    mode: str = 'classification',
) -> InterpretabilityArtifacts:
    """
    Map one Final_Results.csv row to .pkl + train/test selected-features CSV paths.

    Uses the Abbreviations PKL stem resolution (abbreviated and legacy stems).
    """
    mode = (mode or 'classification').strip().lower()
    if mode not in ('classification', 'regression', 'survival'):
        mode = 'classification'
    row = prepare_pipeline_row_data(dict(pipeline_row))
    stem = pipeline_stem_from_row(row, mode=mode)
    model_dirs = _model_dir_candidates(results_root, row, mode)
    classifier_dir = model_dirs[0] if model_dirs else results_root
    pkl_dir = os.path.join(results_root, PKL_SUBDIR)

    pkl_path = _resolve_pkl_path(pkl_dir, row, mode)
    train_csv = _resolve_selected_features_csv(
        model_dirs, row, mode=mode, split='train',
    )
    test_csv = _resolve_selected_features_csv(
        model_dirs, row, mode=mode, split='test',
    )
    external_csv = _resolve_selected_features_csv(
        _external_csv_dir_candidates(results_root, row, mode),
        row,
        mode=mode,
        split='external',
    )

    missing: List[str] = []
    if not pkl_path:
        missing.append('model (.pkl)')
    if not train_csv:
        missing.append('training features CSV')
    if not test_csv and not external_csv:
        missing.append('testing or external features CSV')

    return InterpretabilityArtifacts(
        pipeline_stem=stem,
        results_root=os.path.abspath(results_root),
        classifier_dir=classifier_dir,
        pkl_path=pkl_path,
        train_csv_path=train_csv,
        test_csv_path=test_csv,
        external_csv_path=external_csv,
        missing=tuple(missing),
    )


def resolve_classification_interpretability_artifacts(
    results_root: str,
    pipeline_row: Mapping[str, Any],
) -> InterpretabilityArtifacts:
    """Classification shortcut for ``resolve_mode_interpretability_artifacts``."""
    return resolve_mode_interpretability_artifacts(
        results_root, pipeline_row, mode='classification',
    )


def classification_search_export_stem(row: Mapping[str, Any]) -> str:
    """Classification shortcut for ``search_export_stem``."""
    return search_export_stem(row, 'classification')


def resolve_survival_interpretability_artifacts(
    results_root: str,
    pipeline_row: Mapping[str, Any],
) -> InterpretabilityArtifacts:
    """Resolve survival .pkl + selected-features CSV paths (with duration/event)."""
    return resolve_mode_interpretability_artifacts(
        results_root, pipeline_row, mode='survival',
    )


def resolve_interpretability_artifacts_for_stem(
    results_root: str,
    pipeline_stem: str,
    pipeline_results: Sequence[Mapping[str, Any]],
    mode: str = 'classification',
) -> Optional[InterpretabilityArtifacts]:
    """Resolve artifacts by matching ``pipeline_stem`` against loaded CSV rows."""
    stem = (pipeline_stem or '').strip()
    if not stem or not results_root:
        return None
    mode = (mode or 'classification').strip().lower()
    if mode not in ('classification', 'regression', 'survival'):
        mode = 'classification'
    for entry in pipeline_results:
        data = entry.get('data') if isinstance(entry, dict) else None
        if not data:
            continue
        if pipeline_stem_from_row(data, mode=mode) != stem:
            continue
        return resolve_mode_interpretability_artifacts(results_root, data, mode=mode)
    return None


def method_requires_explainer_prepare(method: str) -> bool:
    return (method or '').strip() in EXPLAINER_PREPARE_METHODS


def method_uses_session_on_demand(method: str) -> bool:
    return (method or '').strip() in SESSION_ON_DEMAND_METHODS


def build_interpret_session_entry(
    interpret_obj,
    *,
    feature_names: Optional[Sequence[str]] = None,
    method: Optional[str] = None,
    max_features: Optional[int] = None,
    gui_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Cache entry stored for a prepared interpretability session."""
    entry: Dict[str, Any] = {
        'interpret': interpret_obj,
        'feature_names': list(feature_names or []),
        'prepared_at': time.time(),
    }
    if method is not None:
        entry['method'] = method
    if max_features is not None:
        entry['max_features'] = int(max_features)
    if gui_mode is not None:
        entry['gui_mode'] = gui_mode
    return entry


def is_valid_interpret_session_entry(entry: Optional[Mapping[str, Any]]) -> bool:
    if not entry:
        return False
    return entry.get('interpret') is not None


def normalize_interpret_path(path: str) -> str:
    """Normalize a file path for stable session-cache keys."""
    cleaned = (path or '').strip()
    if not cleaned:
        return ''
    return os.path.normcase(os.path.abspath(cleaned))


def build_interpret_session_cache_key(
    pkl_file: str,
    train_file: str,
    test_file: str,
    method: str,
    gui_mode: str = 'classification',
    external_file: str = '',
) -> Tuple[str, ...]:
    """
    Identity for a reusable interpretability session.

    Plot type and max_features are intentionally left out of the key.
    External path is included so a different hold-out cohort is a new session.
    """
    return (
        normalize_interpret_path(pkl_file),
        normalize_interpret_path(train_file),
        normalize_interpret_path(test_file),
        (method or '').strip(),
        (gui_mode or 'classification').strip(),
        normalize_interpret_path(external_file),
    )


def interpret_plot_config_panel(method: str):
    """
    Return the plot-configuration panel id for a method, or ``None`` when the
    Plot Configuration box should be hidden (no user-adjustable options).
    """
    name = (method or '').strip()
    if name in ('SHAP', 'Kernel SHAP', 'SurvSHAP'):
        return 'shap'
    if name == 'LIME':
        return 'lime'
    if name == 'SurvivalLIME':
        return 'survival_lime'
    if name == 'Permutation Importance':
        return 'permutation'
    if name in ('Partial Dependence Plot', 'ICE'):
        return 'pdp_ice'
    return None
