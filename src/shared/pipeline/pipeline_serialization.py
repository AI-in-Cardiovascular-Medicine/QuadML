# -*- coding: utf-8 -*-
"""Save/load fitted pipelines with a version sidecar next to each .pkl.

Pickle/joblib can execute code on load and break across library versions.
Each saved pipeline gets a ``*.pkl.meta.json`` with key package versions;
loaders compare those versions and surface mismatches. Callers should also
show :data:`PICKLE_TRUST_WARNING` before loading user-selected files.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PICKLE_TRUST_WARNING = (
    'Only load QuadML .pkl files from trusted sources. '
    'Pickle/joblib can execute arbitrary code when a model file is loaded.'
)

# Packages whose version mismatches most often break pipeline unpickling.
_TRACKED_PACKAGES: Sequence[str] = (
    'scikit-learn',
    'numpy',
    'scipy',
    'pandas',
    'joblib',
    'imbalanced-learn',
    'scikit-survival',
    'lifelines',
    'torch',
    'pycox',
)

META_SUFFIX = '.meta.json'
META_SCHEMA_VERSION = 1


def pipeline_meta_path(pkl_path: str) -> str:
    """Sidecar path for ``model.pkl``: ``model.pkl.meta.json``."""
    return f'{pkl_path}{META_SUFFIX}'


# Import names differing from the distribution name (for the __version__ fallback).
_MODULE_FOR_DISTRIBUTION = {
    'scikit-learn': 'sklearn',
    'imbalanced-learn': 'imblearn',
    'scikit-survival': 'sksurv',
    'umap-learn': 'umap',
    'python-docx': 'docx',
    'scikit-image': 'skimage',
}


def _package_version(name: str) -> Optional[str]:
    """Distribution version; falls back to the module's ``__version__`` when the
    metadata is missing (frozen builds)."""
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        pass
    try:
        import importlib
        module = importlib.import_module(_MODULE_FOR_DISTRIBUTION.get(name, name.replace('-', '_')))
        ver = getattr(module, '__version__', None)
        return str(ver) if ver else None
    except Exception:
        return None


def collect_tracked_package_versions() -> Dict[str, str]:
    """Installed versions for packages that affect pipeline pickle reload."""
    out: Dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        ver = _package_version(name)
        if ver:
            out[name] = ver
    return out


def build_pipeline_meta(*, format_name: str = 'joblib') -> Dict[str, Any]:
    """JSON-safe metadata written beside a saved pipeline .pkl."""
    try:
        from shared.results.environment_manifest import QUADML_VERSION
        quadml_version = QUADML_VERSION
    except Exception:
        quadml_version = 'unknown'
    return {
        'schema_version': META_SCHEMA_VERSION,
        'format': format_name,
        'quadml_version': quadml_version,
        'packages': collect_tracked_package_versions(),
        'trust_warning': PICKLE_TRUST_WARNING,
    }


def write_pipeline_meta(pkl_path: str, *, format_name: str = 'joblib') -> Optional[str]:
    """Write ``*.pkl.meta.json`` next to ``pkl_path``. Returns meta path or None."""
    if not pkl_path:
        return None
    meta_path = pipeline_meta_path(pkl_path)
    try:
        with open(meta_path, 'w', encoding='utf-8') as handle:
            json.dump(build_pipeline_meta(format_name=format_name), handle, indent=2)
        return meta_path
    except OSError as exc:
        logger.warning('Could not write pipeline meta for %s: %s', pkl_path, exc)
        return None


def read_pipeline_meta(pkl_path: str) -> Optional[Dict[str, Any]]:
    """Load sidecar metadata when present."""
    meta_path = pipeline_meta_path(pkl_path)
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, encoding='utf-8') as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def compare_pipeline_versions(meta: Optional[Dict[str, Any]]) -> List[str]:
    """
    Return human-readable mismatch warnings (empty if OK / no meta).

    Missing sidecar yields a single advisory so old runs stay loadable.
    """
    if not meta:
        return [
            'No version sidecar (*.pkl.meta.json) found beside this .pkl; '
            'cannot verify library versions used when the model was saved.'
        ]
    warnings: List[str] = []
    saved_packages = meta.get('packages')
    if not isinstance(saved_packages, dict):
        return ['Pipeline metadata is missing a packages map; skip version check.']
    current = collect_tracked_package_versions()
    for name, saved_ver in sorted(saved_packages.items()):
        saved = str(saved_ver or '').strip()
        if not saved:
            continue
        now = current.get(name)
        if now is None:
            warnings.append(
                f'{name}: saved with {saved}, but it is not installed in this environment.'
            )
        elif now != saved:
            warnings.append(f'{name}: saved with {saved}, current is {now}.')
    saved_quadml = str(meta.get('quadml_version') or '').strip()
    try:
        from shared.results.environment_manifest import QUADML_VERSION
        current_quadml = QUADML_VERSION
    except Exception:
        current_quadml = ''
    if saved_quadml and current_quadml and saved_quadml != current_quadml:
        warnings.append(
            f'QuadML: saved with {saved_quadml}, current is {current_quadml}.'
        )
    return warnings


def save_pipeline_joblib(pkl_path: str, estimator: Any) -> str:
    """``joblib.dump`` plus version sidecar. Returns ``pkl_path``."""
    from joblib import dump

    parent = os.path.dirname(pkl_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    dump(estimator, pkl_path)
    write_pipeline_meta(pkl_path, format_name='joblib')
    return pkl_path


def save_pipeline_pickle_or_joblib(pkl_path: str, estimator: Any) -> str:
    """
    Prefer stdlib pickle, fall back to joblib (Survival DeepSurv path), then
    write the version sidecar.
    """
    import pickle

    import joblib

    parent = os.path.dirname(pkl_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    format_name = 'pickle'
    try:
        with open(pkl_path, 'wb') as handle:
            pickle.dump(estimator, handle, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        joblib.dump(estimator, pkl_path)
        format_name = 'joblib'
    write_pipeline_meta(pkl_path, format_name=format_name)
    return pkl_path


# Pre-PEP 8 package and module names, so pipelines pickled before the rename still load.
_LEGACY_PACKAGES = {
    'Shared': 'shared', 'Classification': 'classification', 'Regression': 'regression',
    'Clustering': 'clustering',
}
_LEGACY_MODULES = {
    # classification/
    'ClassificationVisualization': 'classification_visualization',
    'Classification_explanations': 'classification_explanations',
    'Classification_plots': 'classification_plots', 'Classifiers': 'classifiers',
    'ClassifiersGUI': 'classifiers_gui', 'SEARCH_CLASSIFICATION': 'search_classification',
    # clustering/
    'ClusteringDisco': 'clustering_disco', 'ClusteringEstimator': 'clustering_estimator',
    'ClusteringGUI': 'clustering_gui', 'ClusteringMetrics': 'clustering_metrics',
    'ClusteringModelExport': 'clustering_model_export', 'ClusteringModels': 'clustering_models',
    'ClusteringPipelineTransforms': 'clustering_pipeline_transforms',
    'ClusteringPipelineVisualization': 'clustering_pipeline_visualization',
    'ClusteringPlotButtonGroups': 'clustering_plot_button_groups',
    'ClusteringResultsFormat': 'clustering_results_format',
    'ClusteringVisualization': 'clustering_visualization',
    'Clustering_explanations': 'clustering_explanations', 'SEARCH_CLUSTERING': 'search_clustering',
    # regression/
    'RegressionResultsFormat': 'regression_results_format',
    'RegressionVisualization': 'regression_visualization',
    'Regression_explanations': 'regression_explanations', 'Regression_plots': 'regression_plots',
    'Regressors': 'regressors', 'RegressorsGUI': 'regressors_gui',
    'SEARCH_REGRESSION': 'search_regression',
    # shared/
    'Abbreviations': 'abbreviations', 'Correlation_Methods': 'correlation_methods',
    'DataClean': 'data_clean', 'DataIdentifier': 'data_identifier', 'Data_Reading': 'data_reading',
    'FeatureSelectionGUI': 'feature_selection_gui', 'FeatureSelector': 'feature_selector',
    'HyperparameterTuningGUI': 'hyperparameter_tuning_gui', 'Imputation': 'imputation',
    'ImputationGUI': 'imputation_gui', 'Interpretability': 'interpretability',
    'InterpretabilityGUI': 'interpretability_gui',
    'InterpretabilityPlotAnalyzer': 'interpretability_plot_analyzer',
    'PlotAnalyzer': 'plot_analyzer', 'Plotting': 'plotting', 'ProcedureReport': 'procedure_report',
    'ResourceMonitor': 'resource_monitor', 'ResultsFormat': 'results_format',
    'ResultsGUI': 'results_gui', 'Scaling': 'scaling', 'ScalingGUI': 'scaling_gui',
    'SelectAllToggle': 'select_all_toggle',
    'SelectedConfigurationSummary': 'selected_configuration_summary',
    'VisualizationGUI': 'visualization_gui',
    # survival_analysis/ (imported as top-level modules)
    'SEARCH_SURVIVAL': 'search_survival', 'SurvivalArtifacts': 'survival_artifacts',
    'SurvivalEstimator': 'survival_estimator', 'SurvivalGUI': 'survival_gui',
    'SurvivalInterpretabilityPipeline': 'survival_interpretability_pipeline',
    'SurvivalMetrics': 'survival_metrics', 'SurvivalModelExport': 'survival_model_export',
    'SurvivalModels': 'survival_models', 'SurvivalPipelineTransforms': 'survival_pipeline_transforms',
    'SurvivalResultsFormat': 'survival_results_format', 'SurvivalValidation': 'survival_validation',
    'SurvivalVisualization': 'survival_visualization',
    'Survival_Interpretability': 'survival_interpretability',
    'Survival_explanations': 'survival_explanations', 'Survival_plots': 'survival_plots',
}


# Modules that lived directly in shared/ before it was split into subpackages.
_SHARED_SUBPACKAGE_MODULES = {
    'data_reading': 'data.data_reading', 'data_clean': 'data.data_clean',
    'data_identifier': 'data.data_identifier', 'categorical_preprocessing': 'data.categorical_preprocessing',
    'missing_values': 'data.missing_values', 'sample_id': 'data.sample_id',
    'external_columns': 'data.external_columns', 'correlation_methods': 'data.correlation_methods',
    'imputation': 'pipeline.imputation', 'scaling': 'pipeline.scaling',
    'feature_selector': 'pipeline.feature_selector', 'pipeline_cache': 'pipeline.pipeline_cache',
    'pipeline_serialization': 'pipeline.pipeline_serialization',
    'parallel_config': 'search.parallel_config', 'outer_pool': 'search.outer_pool',
    'worker_entry': 'search.worker_entry', 'ml_search_subprocess': 'search.ml_search_subprocess',
    'search_progress': 'search.search_progress', 'search_failures': 'search.search_failures',
    'combo_results_store': 'search.combo_results_store', 'resource_monitor': 'search.resource_monitor',
    'results_format': 'results.results_format', 'abbreviations': 'results.abbreviations',
    'bootstrap_ci': 'results.bootstrap_ci', 'procedure_report': 'results.procedure_report',
    'run_config_report': 'results.run_config_report', 'environment_manifest': 'results.environment_manifest',
    'interpretability': 'interpretability.interpretability_session',
    'interpretability_pipeline': 'interpretability.interpretability_pipeline',
    'interpretability_artifacts': 'interpretability.interpretability_artifacts',
    'interpretability_messages': 'interpretability.interpretability_messages',
    'interpretability_plot_style': 'interpretability.interpretability_plot_style',
    'interpretability_plot_analyzer': 'interpretability.interpretability_plot_analyzer',
    'plotting': 'plots.plotting', 'plot_analyzer': 'plots.plot_analyzer',
    'feature_selection_gui': 'gui.feature_selection_gui', 'hyperparameter_tuning_gui': 'gui.hyperparameter_tuning_gui',
    'imputation_gui': 'gui.imputation_gui', 'interpretability_gui': 'gui.interpretability_gui',
    'results_gui': 'gui.results_gui', 'scaling_gui': 'gui.scaling_gui',
    'visualization_gui': 'gui.visualization_gui', 'gui_theme': 'gui.gui_theme', 'gui_layout': 'gui.gui_layout',
    'select_all_toggle': 'gui.select_all_toggle',
    'selected_configuration_summary': 'gui.selected_configuration_summary',
    'app_paths': 'app.app_paths', 'quadml_logging': 'app.quadml_logging', 'random_seed': 'app.random_seed',
    'mac_modifications': 'app.mac_modifications', 'clustering_loader': 'app.clustering_loader',
    'survival_loader': 'app.survival_loader',
}


def _legacy_module_target(fullname: str) -> Optional[str]:
    parts = fullname.split('.')
    if parts[0] in _LEGACY_PACKAGES:
        target = '.'.join([_LEGACY_PACKAGES[parts[0]]] + [_LEGACY_MODULES.get(p, p) for p in parts[1:]])
    elif len(parts) == 1 and fullname in _LEGACY_MODULES:
        return _LEGACY_MODULES[fullname]
    else:
        target = fullname
    target_parts = target.split('.')
    if len(target_parts) >= 2 and target_parts[0] == 'shared' and target_parts[1] in _SHARED_SUBPACKAGE_MODULES:
        target = '.'.join(['shared', _SHARED_SUBPACKAGE_MODULES[target_parts[1]]] + target_parts[2:])
    return target if target != fullname else None


class _LegacyModuleFinder:
    """Last-resort import hook that resolves an old module name to the renamed module."""

    def find_spec(self, fullname, path=None, target=None):
        import importlib
        import importlib.util

        new_name = _legacy_module_target(fullname)
        if new_name is None:
            return None
        try:
            module = importlib.import_module(new_name)
        except ImportError:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(module))


class _AliasLoader:
    def __init__(self, module):
        self._module = module
        self._spec = module.__spec__

    def create_module(self, spec):
        return self._module

    def exec_module(self, module):
        # The import system set __spec__ to the alias spec; keep the real one.
        module.__spec__ = self._spec


def install_legacy_module_aliases() -> None:
    """Let pickles that reference pre-rename module names load (idempotent)."""
    import sys

    if not any(isinstance(f, _LegacyModuleFinder) for f in sys.meta_path):
        sys.meta_path.append(_LegacyModuleFinder())


def load_pipeline_pkl(
    pkl_path: str,
    *,
    check_versions: bool = True,
) -> Tuple[Any, List[str]]:
    """
    Load a pipeline with joblib and optionally compare the version sidecar.

    Returns ``(model, version_warnings)``. Does not raise on version mismatch;
    callers should surface ``version_warnings`` to the user/log.
    """
    import joblib

    install_legacy_module_aliases()
    warnings: List[str] = []
    if check_versions:
        warnings = compare_pipeline_versions(read_pipeline_meta(pkl_path))
        for message in warnings:
            logger.warning('[PKL] %s (%s)', message, pkl_path)
    with open(pkl_path, 'rb') as handle:
        model = joblib.load(handle)
    return model, warnings
