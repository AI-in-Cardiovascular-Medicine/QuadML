# -*- coding: utf-8 -*-
"""
Import bridge so shared modules and main_window can use the clustering package.

Finds the src root (also under PyInstaller, sys._MEIPASS), prepends
clustering/ to sys.path and re-exports the clustering APIs.
clustering_explanations is optional: if missing,
CLUSTERING_EXPLANATIONS_AVAILABLE is False and the getters return ''.
load_clustering_gui_class() and load_clustering_main_search() load lazily; the
latter registers search_clustering in sys.modules so a second call does not
re-execute the file.
"""
import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if getattr(sys, 'frozen', False):
    _CODE_DIR = getattr(sys, '_MEIPASS', _CODE_DIR)
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
if _CLUSTERING_DIR not in sys.path:
    sys.path.insert(0, _CLUSTERING_DIR)

from clustering_models import ClusteringModels  # noqa: E402
from clustering_config import (  # noqa: E402
    CLUSTERING_UNSUPERVISED_FEATURE_METHODS,
    CLUSTERING_FEATURE_SELECTION_METHODS,
    CLUSTERING_DIM_REDUCTION_METHODS,
    CLUSTERING_ONLY_DIM_REDUCTION_METHODS,
    CLUSTERING_FEATURE_PIPELINE_METHODS,
    CLUSTERING_BENCHMARK_NONE_OPTION,
    DEFAULT_CLUSTERING_CONFIG,
    coerce_dr_for_feature_selection,
    dimensionality_reduction_forced_none,
    filter_clustering_dim_reduction_algorithms,
    filter_clustering_feature_selection_algorithms,
    filter_clustering_fs_dr_pairs,
    format_feature_pipeline,
    is_laplacian_feature_selection,
    is_valid_fs_dr_pair,
    normalize_ground_truth_column,
)
from clustering_metrics import compute_internal_metrics, build_cluster_profiles  # noqa: E402
from clustering_results_format import (  # noqa: E402
    clustering_metrics_card_rows,
    clustering_metrics_layout_for_row,
    format_clustering_csv_details_text,
    format_final_results_dataframe,
    looks_like_clustering_results,
    normalize_clustering_result_row,
    normalize_clustering_results_dataframe,
)
from clustering_model_export import (  # noqa: E402
    model_dir_has_clustering_exports,
    model_output_dir,
    pipeline_storage_id,
)
try:
    from clustering_explanations import (  # noqa: E402
        get_clustering_results_metric_explanations,
        get_clustering_visualization_plot_explanations,
    )
    CLUSTERING_EXPLANATIONS_AVAILABLE = True
except ImportError:
    CLUSTERING_EXPLANATIONS_AVAILABLE = False

    def get_clustering_results_metric_explanations() -> str:
        return ''

    def get_clustering_visualization_plot_explanations() -> str:
        return ''


def load_clustering_gui_class():
    import importlib.util
    gui_path = os.path.join(_CLUSTERING_DIR, 'clustering_gui.py')
    spec = importlib.util.spec_from_file_location('ClusteringGUI_module', gui_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ClusteringGUI


def load_clustering_main_search():
    import importlib.util
    search_path = os.path.join(_CLUSTERING_DIR, 'search_clustering.py')
    module_name = 'search_clustering'
    if module_name in sys.modules:
        return sys.modules[module_name].main_search
    spec = importlib.util.spec_from_file_location(module_name, search_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod.main_search


__all__ = [
    'ClusteringModels',
    'CLUSTERING_UNSUPERVISED_FEATURE_METHODS',
    'CLUSTERING_FEATURE_SELECTION_METHODS',
    'CLUSTERING_DIM_REDUCTION_METHODS',
    'CLUSTERING_ONLY_DIM_REDUCTION_METHODS',
    'CLUSTERING_FEATURE_PIPELINE_METHODS',
    'CLUSTERING_BENCHMARK_NONE_OPTION',
    'DEFAULT_CLUSTERING_CONFIG',
    'coerce_dr_for_feature_selection',
    'dimensionality_reduction_forced_none',
    'filter_clustering_dim_reduction_algorithms',
    'filter_clustering_feature_selection_algorithms',
    'filter_clustering_fs_dr_pairs',
    'format_feature_pipeline',
    'is_laplacian_feature_selection',
    'is_valid_fs_dr_pair',
    'normalize_ground_truth_column',
    'compute_internal_metrics',
    'build_cluster_profiles',
    'clustering_metrics_card_rows',
    'clustering_metrics_layout_for_row',
    'format_clustering_csv_details_text',
    'format_final_results_dataframe',
    'looks_like_clustering_results',
    'normalize_clustering_result_row',
    'normalize_clustering_results_dataframe',
    'model_dir_has_clustering_exports',
    'model_output_dir',
    'pipeline_storage_id',
    'load_clustering_gui_class',
    'load_clustering_main_search',
    'get_clustering_results_metric_explanations',
    'get_clustering_visualization_plot_explanations',
    'CLUSTERING_EXPLANATIONS_AVAILABLE',
]
