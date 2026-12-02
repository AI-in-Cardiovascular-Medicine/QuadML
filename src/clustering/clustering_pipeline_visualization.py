# -*- coding: utf-8 -*-
"""
VisualizationGUI layer for clustering diagnostics: live redraw from search
CSVs, fallback to saved PNGs, and multi-pipeline compare.

Button specs hide plots of other model families (partition, GMM, hierarchical,
density). Geometry helpers come from clustering_visualization.
load_clustering_plot_inputs() caches the CSV inputs by mtime;
draw_saved_clustering_plots() is used when artifacts are missing. Compare shows
side-by-side snapshots (scatter, elbow, k-distance, sizes, silhouette hist).
"""
from __future__ import annotations

import colorsys
import os
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from shared.results.abbreviations import (
    format_results_pipeline_header,
    prepare_pipeline_row_data,
    safe_pipeline_filename_stem,
)
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors

try:
    from clustering_visualization import (
        ClusteringPlots,
        _DENSITY_MODELS,
        _HIERARCHICAL_DENDROGRAM_MODELS,
        _PARTITION_MODELS,
        _as_2d_array,
        _cluster_separation_scores,
        _feature_frame,
        _labels_array,
        _subsample_indices,
        _fit_tsne_embedding,
        _umap_embedding,
        compute_cluster_volcano_table,
        draw_volcano_scatter,
        _VOLCANO_DEFAULT_EFFECT_CUTOFF,
        _VOLCANO_DEFAULT_P_CUTOFF,
        agglomerative_linkage_matrix,
        apply_parallel_coordinates_xlabels,
        compare_display_figsize,
        compare_snapshot_figsize,
        dendrogram_color_threshold,
        extract_float_param,
        extract_min_samples_from_params,
        extract_str_param,
        format_cluster_display_name,
        gmm_information_scores_vs_k,
        partition_model_scores_vs_k,
        default_k_sweep_range,
        density_param_scores,
        selected_partition_k_value,
        _fixed_kwargs_for_model,
        _PARTITION_K_PARAM,
        _DENSITY_PARAM_FOR_MODEL,
        build_optics_graph,
        optics_labels_from_graph,
        spectral_affinity_matrix,
        spectral_labels_from_affinity,
        is_degenerate_density_labels,
        limit_profiles_for_heatmap,
        profile_heatmap_values,
        annotate_profile_heatmap,
        PROFILE_HEATMAP_COLORBAR_LABEL,
        _PROFILE_HEATMAP_Z_LIMIT,
        _DENDROGRAM_TRUNCATE_P,
        _MAX_TSNE_SAMPLES,
        _MAX_MANIFOLD_PLOT_SAMPLES,
        _MAX_FEATURE_PLOT_SAMPLES,
        _MAX_FEATURES_DISTRIBUTION,
        _MAX_FEATURES_PARALLEL,
        load_manifold_sweep,
        manifold_sweep_cache_path,
        preprocessing_cache_key,
        tsne_perplexity_sweep_values,
        umap_n_neighbors_sweep_values,
    )
    from clustering_config import DEFAULT_RANDOM_STATE, KMEANS_N_CLUSTERS
except ImportError:
    from .clustering_visualization import (
        ClusteringPlots,
        _DENSITY_MODELS,
        _HIERARCHICAL_DENDROGRAM_MODELS,
        _PARTITION_MODELS,
        _as_2d_array,
        _cluster_separation_scores,
        _feature_frame,
        _labels_array,
        _subsample_indices,
        _fit_tsne_embedding,
        _umap_embedding,
        compute_cluster_volcano_table,
        draw_volcano_scatter,
        _VOLCANO_DEFAULT_EFFECT_CUTOFF,
        _VOLCANO_DEFAULT_P_CUTOFF,
        agglomerative_linkage_matrix,
        apply_parallel_coordinates_xlabels,
        compare_display_figsize,
        compare_snapshot_figsize,
        dendrogram_color_threshold,
        extract_float_param,
        extract_min_samples_from_params,
        extract_str_param,
        format_cluster_display_name,
        gmm_information_scores_vs_k,
        partition_model_scores_vs_k,
        default_k_sweep_range,
        density_param_scores,
        selected_partition_k_value,
        _fixed_kwargs_for_model,
        _PARTITION_K_PARAM,
        _DENSITY_PARAM_FOR_MODEL,
        build_optics_graph,
        optics_labels_from_graph,
        spectral_affinity_matrix,
        spectral_labels_from_affinity,
        is_degenerate_density_labels,
        limit_profiles_for_heatmap,
        profile_heatmap_values,
        annotate_profile_heatmap,
        PROFILE_HEATMAP_COLORBAR_LABEL,
        _PROFILE_HEATMAP_Z_LIMIT,
        _DENDROGRAM_TRUNCATE_P,
        _MAX_TSNE_SAMPLES,
        _MAX_MANIFOLD_PLOT_SAMPLES,
        _MAX_FEATURE_PLOT_SAMPLES,
        _MAX_FEATURES_DISTRIBUTION,
        _MAX_FEATURES_PARALLEL,
        load_manifold_sweep,
        manifold_sweep_cache_path,
        preprocessing_cache_key,
        tsne_perplexity_sweep_values,
        umap_n_neighbors_sweep_values,
    )
    from .clustering_config import DEFAULT_RANDOM_STATE, KMEANS_N_CLUSTERS

try:
    from clustering_results_format import clustering_params_from_result_row
except ImportError:
    from .clustering_results_format import clustering_params_from_result_row
try:
    from clustering_metrics import build_cluster_profiles
except ImportError:
    from .clustering_metrics import build_cluster_profiles
try:
    from clustering_model_export import (
        ASSIGNMENT_ID_COLUMNS,
        assignments_csv_path,
        profiles_csv_path,
        transformed_features_csv_path,
    )
except ImportError:
    from .clustering_model_export import (
        ASSIGNMENT_ID_COLUMNS,
        assignments_csv_path,
        profiles_csv_path,
        transformed_features_csv_path,
    )

try:
    from search_clustering import build_feature_matrix
except ImportError:
    try:
        from .search_clustering import build_feature_matrix
    except ImportError:
        def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
            numeric = df.select_dtypes(include=[np.number])
            if numeric.shape[1] == 0:
                raise ValueError('No numeric columns available for clustering plots.')
            return numeric.copy()

_OVERLAY_MARKERS = ('o', 's', '^', 'D', 'v', 'P', '*', 'X', 'h', '<', '>', 'p')
_OVERLAY_COMPARE_CATEGORIES = frozenset({
    'pca_cluster_scatter',
    'tsne_cluster_scatter',
    'umap_cluster_scatter',
    'elbow_plot',
    'calinski_harabasz_plot',
    'davies_bouldin_plot',
    'gmm_bic_aic_plot',
    'kdistance_graph',
    'density_param_dependence',
    'optics_reachability',
    'cluster_sizes',
    'silhouette_hist',
})
_SIDE_BY_SIDE_COMPARE_EXCLUDE = frozenset({
    'feature_boxplot',
    'feature_violin',
    'sample_clustered_heatmap',
    'volcano_plot',
})

# Plots without a repositionable legend in the style toolbar.
CLUSTERING_PLOTS_WITHOUT_LEGEND_CONTROL = frozenset({
    'elbow_plot',
    'calinski_harabasz_plot',
    'davies_bouldin_plot',
    'kdistance_graph',
    'optics_reachability',
    'dendrogram_plot',
    'cluster_sizes',
    'cluster_profile_heatmap',
    'sample_clustered_heatmap',
    'feature_boxplot',
    'feature_violin',
})

# tab10 (10 vivid hues) first, then their tab20 "light" companions in the
# same hue order; clusters 1-10 always get the vivid tab10 colors unchanged;
# 11-20 fall back to a lighter shade of the same 10 hues instead of wrapping
# and reusing a color already on screen.
_CLUSTER_COLOR_PRESETS = (
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
    '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
)
_NOISE_CLUSTER_COLOR = '#636e72'


def _cluster_color_beyond_palette(index: int) -> str:
    """Perceptually-spread color for a cluster index beyond the fixed palette.

    Golden-angle hue stepping keeps consecutive extra clusters visually far
    apart instead of cycling back through colors already used (which would
    make two different clusters look identical).
    """
    golden_ratio_conjugate = 0.6180339887498949
    hue = (index * golden_ratio_conjugate) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.85)
    return '#{:02x}{:02x}{:02x}'.format(int(r * 255), int(g * 255), int(b * 255))


def cluster_palette_color(index: int) -> str:
    """Color for the Nth cluster: a tab20 preset, then an HSV cycle beyond that."""
    if 0 <= index < len(_CLUSTER_COLOR_PRESETS):
        return _CLUSTER_COLOR_PRESETS[index]
    return _cluster_color_beyond_palette(index)


_DEFAULT_PLOT_COLOR = '#6c5ce7'
_DEFAULT_HIST_COLOR = '#00b894'
_DEFAULT_MEAN_LINE_COLOR = '#d63031'
_SELECTED_K_MARKER_COLOR = '#d62728'
_KDISTANCE_LINEWIDTH = 2.4
_CONDENSED_TREE_CMAP = 'viridis'
_NOISE_FRACTION_LINE_COLOR = '#e67e22'
_CLUSTERING_PCA_FEATURE_SELECTION = 'Principal Component Analysis'
_CLUSTERING_ICA_FEATURE_SELECTION = 'Independent Component Analysis'
_CLUSTERING_KPCA_FEATURE_SELECTION = 'Kernel Principal Component Analysis'
_DENSITY_ROLE_ORDER = ('Core', 'Border', 'Clustered', 'Noise')
_DENSITY_ROLE_COLORS = {
    'Core': '#0984e3',
    'Border': '#fdcb6e',
    'Clustered': '#00b894',
    'Noise': _NOISE_CLUSTER_COLOR,
}
_MAX_OPTICS_REACHABILITY_SAMPLES = _MAX_TSNE_SAMPLES

_CLUSTER_COLOR_PLOT_CATEGORIES = frozenset({
    'pca_cluster_scatter',
    'original_features_scatter',
    'tsne_cluster_scatter',
    'umap_cluster_scatter',
    'density_roles_scatter',
    'cluster_sizes',
    'silhouette_knife',
    'parallel_coordinates',
    'feature_boxplot',
    'feature_violin',
    'sample_clustered_heatmap',
    'hdbscan_condensed_tree',
})

_PLOT_COLOR_CATEGORIES = frozenset({
    'elbow_plot',
    'calinski_harabasz_plot',
    'davies_bouldin_plot',
    'gmm_bic_aic_plot',
    'kdistance_graph',
    'optics_reachability',
    'dendrogram_plot',
    'silhouette_hist',
    'volcano_plot',
})

_COLORMAP_CATEGORIES = frozenset({
    'cluster_profile_heatmap',
})

# Genomics-style sample x feature heatmap limits (assignments can be large).
_MAX_SAMPLE_HEATMAP_SAMPLES = 500
_MAX_SAMPLE_HEATMAP_FEATURES = 1000
_MAX_SAMPLE_HEATMAP_LINKAGE_SAMPLES = 150
# Results saved before the benchmark column name was recorded: likely benchmark names.
_LEGACY_BENCHMARK_COLUMN_NAMES = frozenset({
    'label', 'labels', 'target', 'y', 'class', 'ground_truth', 'ground truth',
})
_SAMPLE_HEATMAP_DEFAULT_CMAP = 'vlag'
SAMPLE_HEATMAP_DEFAULT_PALETTE = 'Blue / Red (vlag)'
_SAMPLE_HEATMAP_VMIN = -2.0
_SAMPLE_HEATMAP_VMAX = 2.0
# Dendrogram panel sizing / line weight for the sample heatmap (readability).
_SAMPLE_HEATMAP_DENDRO_LINEWIDTH = 1.85
_SAMPLE_HEATMAP_SAMPLE_DENDRO_HEIGHT = 0.34
_SAMPLE_HEATMAP_FEATURE_DENDRO_WIDTH = 0.20


def clustering_plot_supports_legend_control(category: str) -> bool:
    """True when the pipeline plot dialog should show the legend-position combo."""
    return (category or '').strip().lower() not in CLUSTERING_PLOTS_WITHOUT_LEGEND_CONTROL


def cluster_label(cluster_id) -> str:
    return format_cluster_display_name(cluster_id)


def resolve_plot_style(style: Optional[dict]) -> dict:
    resolved = style or {}
    try:
        font_size = max(5, int(resolved.get('font_size', 7)))
    except (TypeError, ValueError):
        font_size = 7
    legend_position = resolved.get('legend_position', 'Top Right')
    pipeline_alphas = resolved.get('pipeline_alphas') or {}
    if not isinstance(pipeline_alphas, dict):
        pipeline_alphas = {}
    cluster_colors = resolved.get('cluster_colors') or {}
    if not isinstance(cluster_colors, dict):
        cluster_colors = {}
    return {
        'font_size': font_size,
        'legend_position': str(legend_position),
        'pipeline_alphas': pipeline_alphas,
        'cluster_colors': cluster_colors,
        'plot_color': str(resolved.get('plot_color') or _DEFAULT_PLOT_COLOR),
        'mean_line_color': str(resolved.get('mean_line_color') or _DEFAULT_MEAN_LINE_COLOR),
        'color_scheme': str(resolved.get('color_scheme') or 'coolwarm'),
        'show_values': bool(resolved.get('show_values', False)),
        'log_scale': bool(resolved.get('log_scale', False)),
        'color_feature_tree': bool(resolved.get('color_feature_tree', False)),
        'heatmap_palette': str(resolved.get('heatmap_palette') or SAMPLE_HEATMAP_DEFAULT_PALETTE),
        'solo_cluster': bool(resolved.get('solo_cluster', False)),
        'solo_cluster_name': str(resolved.get('solo_cluster_name') or ''),
    }


def selected_partition_k(params: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """Return the pipeline's chosen cluster count (k) from hyper-parameters.

    Partition models use ``n_clusters``; Gaussian Mixture Model uses
    ``n_components`` (both short and ``clustering_model__`` prefixed keys).
    """
    params = params or {}
    for key in (
        'n_clusters',
        'clustering_model__n_clusters',
        'n_components',
        'clustering_model__n_components',
    ):
        if key in params and params[key] is not None:
            try:
                return int(params[key])
            except (TypeError, ValueError):
                continue
    return None


def _highlight_selected_k_point(
    ax,
    ks: Sequence[int],
    values: Sequence[float],
    chosen_k: Optional[int],
    *,
    with_label: bool = True,
):
    """Mark the selected k with a red circle on a partition-metric curve."""
    if chosen_k is None:
        return None
    try:
        idx = list(ks).index(int(chosen_k))
    except ValueError:
        return None
    return ax.scatter(
        [chosen_k],
        [values[idx]],
        marker='o',
        s=90,
        color=_SELECTED_K_MARKER_COLOR,
        edgecolors='white',
        linewidths=1.0,
        zorder=5,
        label=(f'Selected k={chosen_k}' if with_label else None),
    )


def _apply_selected_k_legend(
    fig,
    ax,
    highlight,
    legend_position: str,
    font_size: int,
) -> None:
    """Finish a k-curve plot with the Selected-k legend when a marker exists."""
    ax.grid(True, alpha=0.3)
    if highlight is not None:
        outside = apply_clustering_legend(
            ax, [highlight], legend_position, font_size,
        )
        _tight_with_legend(
            fig, outside,
            legend_position=legend_position,
            legend_handles_count=1,
        )
    else:
        apply_clustering_axis_style(ax, font_size)
        fig.tight_layout()


def clustering_component_space_kind(feature_selection: str) -> str:
    """Return ``pca``, ``ica``, ``kpca``, or ``features`` for clustering-space scatter plots."""
    fs = str(feature_selection or '').strip()
    if fs == _CLUSTERING_PCA_FEATURE_SELECTION:
        return 'pca'
    if fs == _CLUSTERING_ICA_FEATURE_SELECTION:
        return 'ica'
    if fs == _CLUSTERING_KPCA_FEATURE_SELECTION:
        return 'kpca'
    return 'features'


def clustering_effective_component_method(
    feature_selection: str = '',
    dimensionality_reduction: str = '',
) -> str:
    """Prefer Dimensionality Reduction when present; else Feature Selection."""
    dr = str(dimensionality_reduction or '').strip()
    if dr and dr.lower() not in {'none', 'nan', 'null', 'n/a'}:
        return dr
    return str(feature_selection or '').strip()


def clustering_component_axis_labels(feature_selection: str, n_components: int) -> List[str]:
    """Human-readable axis labels for columns in the clustering feature matrix."""
    kind = clustering_component_space_kind(feature_selection)
    n = max(1, int(n_components))
    if kind == 'pca':
        return [f'PC{i + 1}' for i in range(n)]
    if kind == 'ica':
        return [f'IC{i + 1}' for i in range(n)]
    if kind == 'kpca':
        return [f'KPC{i + 1}' for i in range(n)]
    return [f'Feature {i + 1}' for i in range(n)]


def clustering_transformed_dataframe(
    X,
    feature_selection: str = '',
) -> pd.DataFrame:
    """Numeric clustering-space matrix with readable column names for scatter plots."""
    if isinstance(X, pd.DataFrame):
        df = X.select_dtypes(include=[np.number]).copy()
    else:
        arr = _as_2d_array(X)
        if arr.size == 0:
            return pd.DataFrame()
        df = pd.DataFrame(arr)

    if df.empty:
        return df

    kind = clustering_component_space_kind(feature_selection)
    if kind == 'pca':
        df.columns = clustering_component_axis_labels(feature_selection, df.shape[1])
    elif kind == 'ica':
        df.columns = clustering_component_axis_labels(feature_selection, df.shape[1])
    elif all(str(c).startswith('feature_') for c in df.columns):
        df.columns = clustering_component_axis_labels(feature_selection, df.shape[1])
    return df


def resolve_component_axis_indices(
    n_axes: int,
    x_idx: Any = 0,
    y_idx: Any = 1,
) -> Tuple[int, int]:
    """Clamp and de-duplicate component / feature axis indices."""
    n_axes = max(1, int(n_axes))
    try:
        xi = int(x_idx)
    except (TypeError, ValueError):
        xi = 0
    try:
        yi = int(y_idx)
    except (TypeError, ValueError):
        yi = 1
    xi = max(0, min(xi, n_axes - 1))
    yi = max(0, min(yi, n_axes - 1))
    if xi == yi and n_axes > 1:
        yi = 1 if xi == 0 else 0
    return xi, yi


def clustering_component_scatter_coords(
    X_transformed,
    feature_selection: str,
    *,
    x_idx: int = 0,
    y_idx: int = 1,
) -> Tuple[np.ndarray, np.ndarray, str, str, bool]:
    """Return scatter axes, labels, and whether points use the clustering space directly."""
    df = clustering_transformed_dataframe(X_transformed, feature_selection)
    if df.empty or df.shape[0] < 2:
        raise ValueError('Not enough transformed feature data for a scatter plot.')

    labels = [str(c) for c in df.columns]
    n_cols = df.shape[1]
    xi, yi = resolve_component_axis_indices(n_cols, x_idx, y_idx)
    kind = clustering_component_space_kind(feature_selection)
    direct = kind in ('pca', 'ica')

    x_vals = df.iloc[:, xi].to_numpy(dtype=float)
    if n_cols == 1:
        y_vals = np.zeros(len(x_vals), dtype=float)
        return x_vals, y_vals, labels[0], '0', direct

    y_vals = df.iloc[:, yi].to_numpy(dtype=float)
    return x_vals, y_vals, labels[xi], labels[yi], direct


def clustering_plot_supports_component_axes(category: str) -> bool:
    """True when the plot dialog should expose X/Y component axis pickers."""
    return (category or '').strip().lower() in (
        'pca_cluster_scatter', 'original_features_scatter', 'density_roles_scatter',
    )


def _clustering_plot_transformed_matrix(
    X_transformed_df: Optional[pd.DataFrame],
    X_transformed,
):
    """Prefer the labelled transformed-features DataFrame when available."""
    if isinstance(X_transformed_df, pd.DataFrame) and not X_transformed_df.empty:
        return X_transformed_df
    return X_transformed


def init_clustering_component_style_state(
    style_state: dict,
    data: Optional[Dict[str, Any]],
    results_root: Optional[str],
    category: str,
) -> None:
    """Populate component axis labels and default indices in a plot style dict."""
    if not clustering_plot_supports_component_axes(category):
        return
    style_state.setdefault('component_x_idx', 0)
    style_state.setdefault('component_y_idx', 1)
    style_state['component_axis_labels'] = []
    style_state['component_space_kind'] = 'features'
    if not data or not results_root:
        return
    inputs = load_clustering_plot_inputs(data, results_root)
    if inputs is None:
        return
    category = (category or '').strip().lower()
    if category == 'original_features_scatter':
        raw_feature_selection = str(inputs.get('feature_selection') or '')
        if clustering_component_space_kind(raw_feature_selection) == 'features':
            feature_selection = raw_feature_selection
            df = clustering_transformed_dataframe(
                _clustering_plot_transformed_matrix(
                    inputs.get('X_transformed_df'),
                    inputs.get('X_transformed'),
                ),
                feature_selection,
            )
        else:
            feature_selection = ''
            df = clustering_transformed_dataframe(inputs.get('X_raw'), feature_selection)
    else:
        feature_selection = str(inputs.get('feature_selection') or '')
        df = clustering_transformed_dataframe(
            _clustering_plot_transformed_matrix(
                inputs.get('X_transformed_df'),
                inputs.get('X_transformed'),
            ),
            feature_selection,
        )
    if df.empty:
        return
    style_state['component_axis_labels'] = [str(c) for c in df.columns]
    style_state['component_space_kind'] = clustering_component_space_kind(feature_selection)
    xi, yi = resolve_component_axis_indices(
        df.shape[1],
        style_state.get('component_x_idx', 0),
        style_state.get('component_y_idx', 1),
    )
    style_state['component_x_idx'] = xi
    style_state['component_y_idx'] = yi


def clustering_plot_supports_volcano_controls(category: str) -> bool:
    """True when the plot dialog should show volcano comparison selectors."""
    return (category or '').strip().lower() == 'volcano_plot'


def init_clustering_volcano_style_state(
    style_state: dict,
    data: Optional[Dict[str, Any]],
    results_root: Optional[str],
    category: str,
) -> None:
    """Populate volcano comparison defaults (mode, groups A/B, cutoffs)."""
    if not clustering_plot_supports_volcano_controls(category):
        return
    style_state.setdefault('volcano_mode', 'one_vs_rest')
    style_state.setdefault('volcano_p_cutoff', _VOLCANO_DEFAULT_P_CUTOFF)
    style_state.setdefault('volcano_effect_cutoff', _VOLCANO_DEFAULT_EFFECT_CUTOFF)
    style_state.setdefault('volcano_group_a', '')
    style_state.setdefault('volcano_group_b', '')
    style_state.setdefault('volcano_group_b_list', [])
    if not data or not results_root:
        return
    cluster_ids = [
        cid for cid in cluster_ids_for_pipeline_plot(data, results_root, category)
        if str(cid).strip().lower() != 'noise'
    ]
    if not cluster_ids:
        return
    if not str(style_state.get('volcano_group_a') or '').strip():
        style_state['volcano_group_a'] = cluster_ids[0]
    elif style_state['volcano_group_a'] not in cluster_ids:
        style_state['volcano_group_a'] = cluster_ids[0]
    if len(cluster_ids) >= 2:
        default_b = next(
            (cid for cid in cluster_ids if cid != style_state['volcano_group_a']),
            cluster_ids[1],
        )
        if not str(style_state.get('volcano_group_b') or '').strip():
            style_state['volcano_group_b'] = default_b
        elif style_state['volcano_group_b'] not in cluster_ids:
            style_state['volcano_group_b'] = default_b
        selected = [
            cid for cid in list(style_state.get('volcano_group_b_list') or [])
            if cid in cluster_ids and cid != style_state['volcano_group_a']
        ]
        if not selected:
            # Default multi-select: up to three other clusters (screenshot-style).
            selected = [
                cid for cid in cluster_ids
                if cid != style_state['volcano_group_a']
            ][:3]
        style_state['volcano_group_b_list'] = selected
    style_state['volcano_cluster_ids'] = list(cluster_ids)


def clustering_plot_supports_solo_cluster(category: str) -> bool:
    """True when the plot can isolate one cluster and hide the rest."""
    category = (category or '').strip().lower()
    return category in _CLUSTER_COLOR_PLOT_CATEGORIES and category not in (
        'sample_clustered_heatmap', 'hdbscan_condensed_tree',
    )


def clustering_plot_color_mode(category: str) -> Optional[str]:
    """Return ``cluster``, ``plot``, ``colormap``, or None for the plot category."""
    category = (category or '').strip().lower()
    if category in _CLUSTER_COLOR_PLOT_CATEGORIES:
        return 'cluster'
    if category in _PLOT_COLOR_CATEGORIES:
        return 'plot'
    if category in _COLORMAP_CATEGORIES:
        return 'colormap'
    return None


def clustering_plot_supports_show_values(category: str) -> bool:
    return (category or '').strip().lower() == 'cluster_sizes'


def clustering_plot_supports_log_scale(category: str) -> bool:
    """Inertia falls by orders of magnitude, so the elbow is often clearer on a log axis."""
    return (category or '').strip().lower() == 'elbow_plot'


def clustering_plot_supports_feature_tree_color(category: str) -> bool:
    return (category or '').strip().lower() == 'sample_clustered_heatmap'


def clustering_plot_supports_heatmap_palette(category: str) -> bool:
    return (category or '').strip().lower() == 'sample_clustered_heatmap'


def sample_heatmap_palette_names() -> Tuple[str, ...]:
    """Diverging palettes for the z-scored sample heatmap: seaborn vlag, then the SHAP presets."""
    from shared.interpretability.interpretability_plot_style import INTERPRET_COLOR_PRESET_NAMES

    return (SAMPLE_HEATMAP_DEFAULT_PALETTE,) + tuple(INTERPRET_COLOR_PRESET_NAMES)


def sample_heatmap_cmap(palette: Optional[str]):
    """Colormap for a palette name: low colour, through white, to high colour."""
    from shared.interpretability.interpretability_plot_style import INTERPRET_COLOR_PRESETS, shap_beeswarm_colormap

    pair = INTERPRET_COLOR_PRESETS.get(str(palette or '').strip())
    if pair is None:
        try:
            import seaborn  # noqa: F401  registers 'vlag' with matplotlib
        except ImportError:
            return 'RdBu_r'
        return _SAMPLE_HEATMAP_DEFAULT_CMAP
    high, low = pair
    return shap_beeswarm_colormap(low, high)


def _sorted_cluster_ids(labels: Sequence[int]) -> List[Any]:
    labels_arr = _labels_array(labels)
    unique = np.unique(labels_arr)
    return sorted(unique.tolist(), key=lambda cid: (int(cid) >= 0, int(cid) if cid >= 0 else cid))


def cluster_ids_for_pipeline_plot(
    data: Dict[str, Any],
    results_root: str,
    category: str,
) -> List[str]:
    """Human-readable cluster labels for the color toolbar."""
    category = (category or '').strip().lower()
    if category == 'cluster_profile_heatmap':
        model_dir = clustering_model_output_dir(results_root, data)
        storage_id = storage_id_from_row(data)
        profiles_path = profiles_csv_path(model_dir, storage_id)
        if os.path.isfile(profiles_path):
            try:
                profiles = pd.read_csv(profiles_path)
                if 'cluster' in profiles.columns:
                    return [format_cluster_display_name(c) for c in profiles['cluster']]
            except Exception:
                pass
        return []
    if category == 'density_roles_scatter':
        inputs = load_clustering_plot_inputs(data, results_root)
        if inputs is None:
            return list(_DENSITY_ROLE_ORDER)
        roles = compute_density_role_labels(
            inputs['X_transformed'],
            inputs['labels'],
            inputs.get('model_name') or '',
            inputs.get('best_params') or {},
        )
        present = []
        for role in _DENSITY_ROLE_ORDER:
            if np.any(roles == role):
                present.append(role)
        return present or list(_DENSITY_ROLE_ORDER)
    inputs = load_clustering_plot_inputs(data, results_root)
    if inputs is None:
        return []
    return [cluster_label(cid) for cid in _sorted_cluster_ids(inputs['labels'])]


def default_cluster_colors(cluster_ids: Sequence[str]) -> Dict[str, str]:
    colors: Dict[str, str] = {}
    color_index = 0
    for cid in cluster_ids:
        label = cluster_label(cid)
        role_key = label if label in _DENSITY_ROLE_COLORS else label.title()
        if role_key in _DENSITY_ROLE_COLORS:
            colors[label] = _DENSITY_ROLE_COLORS[role_key]
        elif label.lower() == 'noise':
            colors[label] = _NOISE_CLUSTER_COLOR
        else:
            colors[label] = cluster_palette_color(color_index)
            color_index += 1
    return colors


def _resolve_cluster_color(style: dict, cluster_id, index: int) -> str:
    label = cluster_label(cluster_id)
    colors = style.get('cluster_colors') or {}
    if label in colors:
        return str(colors[label])
    raw_key = str(cluster_id)
    if raw_key in colors:
        return str(colors[raw_key])
    if label.lower() == 'noise':
        return _NOISE_CLUSTER_COLOR
    return cluster_palette_color(index)


def _sample_heatmap_feature_frame(X_features) -> pd.DataFrame:
    """Numeric feature matrix for sample heatmaps, excluding the cluster column (the
    benchmark column is already left out by load_clustering_plot_inputs)."""
    feature_df = _feature_frame(X_features, max_features=None)
    if feature_df.empty:
        return feature_df
    keep = []
    for col in feature_df.columns:
        name = str(col).strip().lower()
        if name == 'cluster':
            continue
        if name.startswith('unnamed:'):
            continue
        keep.append(col)
    if not keep:
        return pd.DataFrame()
    return feature_df[keep].copy()


def sample_heatmap_uses_row_dendrogram(model_name: str) -> bool:
    """True when Sample Clustered Heatmap shows a sample (column) dendrogram."""
    return (model_name or '').strip() in _HIERARCHICAL_DENDROGRAM_MODELS


def _hex_to_rgb01(color: str) -> Tuple[float, float, float]:
    text = str(color or '#888888').strip().lstrip('#')
    if len(text) == 3:
        text = ''.join(ch * 2 for ch in text)
    try:
        return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except (TypeError, ValueError):
        return (0.5, 0.5, 0.5)


def _column_zscore_matrix(arr: np.ndarray) -> np.ndarray:
    """Column-wise z-score for genomics-style heatmap colouring."""
    out = np.asarray(arr, dtype=float)
    if out.ndim != 2 or out.size == 0:
        return out
    means = np.nanmean(out, axis=0)
    stds = np.nanstd(out, axis=0)
    stds = np.where(stds < 1e-12, 1.0, stds)
    scored = (out - means) / stds
    return np.nan_to_num(scored, nan=0.0, posinf=0.0, neginf=0.0)


def _subsample_indices_by_cluster(
    labels: Sequence[int],
    max_samples: int,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    """Subsample rows while keeping representation across clusters."""
    labels_arr = _labels_array(labels)
    n = int(labels_arr.shape[0])
    max_samples = max(2, int(max_samples))
    if n <= max_samples:
        return np.arange(n, dtype=int)
    rng = np.random.RandomState(random_state)
    unique = list(_sorted_cluster_ids(labels_arr))
    if not unique:
        return _subsample_indices(n, max_samples, random_state)
    per = max(1, max_samples // len(unique))
    chosen: List[int] = []
    for cid in unique:
        idxs = np.flatnonzero(labels_arr == cid)
        if idxs.size == 0:
            continue
        take = min(per, int(idxs.size))
        chosen.extend(rng.choice(idxs, size=take, replace=False).tolist())
    if len(chosen) < max_samples:
        remaining = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=int))
        need = min(max_samples - len(chosen), int(remaining.size))
        if need > 0:
            chosen.extend(rng.choice(remaining, size=need, replace=False).tolist())
    chosen_arr = np.asarray(sorted(set(chosen)), dtype=int)
    if chosen_arr.size > max_samples:
        chosen_arr = np.sort(rng.choice(chosen_arr, size=max_samples, replace=False))
    return chosen_arr


def _cluster_block_centers(
    cluster_labels_ord: Sequence[str],
) -> Tuple[List[float], List[str]]:
    """Mid-column position and label for each contiguous cluster block."""
    centers: List[float] = []
    names: List[str] = []
    n = len(cluster_labels_ord)
    start = 0
    while start < n:
        end = start + 1
        while end < n and cluster_labels_ord[end] == cluster_labels_ord[start]:
            end += 1
        centers.append(0.5 * (start + end - 1))
        names.append(str(cluster_labels_ord[start]))
        start = end
    return centers, names


def build_sample_clustered_heatmap_data(
    X_features,
    labels,
    *,
    X_transformed=None,
    model_name: str = '',
    best_params: Optional[Dict[str, Any]] = None,
    style: Optional[dict] = None,
    max_samples: int = _MAX_SAMPLE_HEATMAP_SAMPLES,
    max_features: int = _MAX_SAMPLE_HEATMAP_FEATURES,
) -> Optional[Dict[str, Any]]:
    """
    Build a samples x features matrix for the genomics-style clustered heatmap.

    Returns scaled matrix, feature names, per-row cluster labels/colors, and
    optional hierarchical linkage ``Z`` for Agglomerative Clustering.
    """
    labels_arr = _labels_array(labels)
    feature_df = _sample_heatmap_feature_frame(X_features)
    if feature_df.empty or labels_arr.size != len(feature_df):
        return None

    # Keep the features that best separate the clusters (eta², unit-free), as the
    # other feature views do; raw variance would depend on units.
    if feature_df.shape[1] > max_features:
        ranking = _cluster_separation_scores(feature_df, labels_arr).sort_values(
            ascending=False, kind='stable',
        )
        keep = list(ranking.head(max_features).index)
        feature_df = feature_df[keep]
        features_truncated = True
    else:
        features_truncated = False

    use_dendrogram = sample_heatmap_uses_row_dendrogram(model_name)
    sample_cap = (
        min(max_samples, _MAX_SAMPLE_HEATMAP_LINKAGE_SAMPLES)
        if use_dendrogram
        else max_samples
    )
    sample_idx = _subsample_indices_by_cluster(labels_arr, sample_cap)
    samples_truncated = int(sample_idx.size) < int(labels_arr.size)

    feature_df = feature_df.iloc[sample_idx].reset_index(drop=True)
    labels_use = labels_arr[sample_idx]
    matrix = _column_zscore_matrix(feature_df.to_numpy(dtype=float))
    feature_names = [str(c) for c in feature_df.columns]

    unique_ids = _sorted_cluster_ids(labels_use)
    id_to_index = {cid: i for i, cid in enumerate(unique_ids)}
    resolved = resolve_plot_style(style)
    row_cluster_ids = [int(c) for c in labels_use.tolist()]
    row_cluster_labels = [format_cluster_display_name(c) for c in row_cluster_ids]
    row_colors = [
        _resolve_cluster_color(resolved, cid, id_to_index.get(cid, 0))
        for cid in row_cluster_ids
    ]

    Z = None
    if use_dendrogram:
        params = best_params or {}
        linkage_method = extract_str_param(params, 'linkage', default='ward') or 'ward'
        X_link = X_transformed if X_transformed is not None else feature_df
        X_link_arr = _clean_feature_matrix(X_link)
        if X_link_arr.shape[0] == labels_arr.shape[0]:
            X_link_arr = X_link_arr[sample_idx]
        elif X_link_arr.shape[0] != sample_idx.size:
            X_link_arr = _clean_feature_matrix(feature_df)
        from scipy.cluster.hierarchy import linkage as scipy_linkage

        method = str(linkage_method).strip().lower() or 'ward'
        if method not in ('ward', 'complete', 'average', 'single'):
            method = 'ward'
        try:
            if method == 'ward':
                Z = scipy_linkage(X_link_arr, method='ward')
            else:
                Z = scipy_linkage(X_link_arr, method=method, metric='euclidean')
        except Exception:
            Z = None
            use_dendrogram = False

    if not use_dendrogram or Z is None:
        # Label-sorted order: noise last, then ascending cluster id, stable within cluster.
        order = np.lexsort((
            np.arange(len(labels_use)),
            np.where(labels_use < 0, 10**9, labels_use),
        ))
        matrix = matrix[order]
        row_cluster_ids = [row_cluster_ids[i] for i in order]
        row_cluster_labels = [row_cluster_labels[i] for i in order]
        row_colors = [row_colors[i] for i in order]
        use_dendrogram = False
        Z = None
    else:
        # Keep subsample row order so ``Z`` leaf indices match the matrix rows.
        pass

    notes = []
    if samples_truncated:
        notes.append(f'{matrix.shape[0]} samples shown')
    if features_truncated:
        notes.append(f'top {len(feature_names)} features by cluster separation (eta²)')

    return {
        'matrix': matrix,
        'feature_names': feature_names,
        'row_cluster_ids': row_cluster_ids,
        'row_cluster_labels': row_cluster_labels,
        'row_colors': row_colors,
        'use_dendrogram': bool(use_dendrogram and Z is not None),
        'Z': Z,
        'notes': notes,
    }


def _sample_heatmap_cluster_count_hint(bundle: Dict[str, Any]) -> Optional[int]:
    """Positive cluster count used to colour dendrogram branches by cut height."""
    ids = []
    for cid in bundle.get('row_cluster_ids') or []:
        try:
            value = int(cid)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            ids.append(value)
    n_unique = len(set(ids))
    return n_unique if n_unique >= 2 else None


def _sample_heatmap_dendrogram_threshold(Z, n_clusters_hint: Optional[int]) -> float:
    """Branch colour cut: prefer pipeline k, else a seaborn-like fraction of max height."""
    threshold = dendrogram_color_threshold(Z, n_clusters_hint)
    if threshold is not None and np.isfinite(threshold):
        return float(threshold)
    if Z is None or getattr(Z, 'size', 0) == 0:
        return 0.0
    return 0.7 * float(np.max(Z[:, 2]))


_FEATURE_TREE_COLOR = '#000000'
# Branch colours for feature groups, drawn from palettes other than the cluster one.
_FEATURE_TREE_PALETTE = (
    '#e7298a', '#a6761d', '#666666', '#7570b3', '#1b9e77', '#e6ab02',
    '#66a61e', '#d95f02', '#000080', '#808000',
)
_FEATURE_TREE_MIN_COLOR_DISTANCE = 0.35
_FEATURE_TREE_COLOR_THRESHOLD = 0.7


def _feature_tree_palette(n_colors: int, avoid) -> List[str]:
    """n_colors branch colours far (RGB distance) from the cluster colours and from each other."""
    taken = [np.asarray(_hex_to_rgb01(c)) for c in avoid]
    chosen: List[str] = []
    for c in _FEATURE_TREE_PALETTE:
        rgb = np.asarray(_hex_to_rgb01(c))
        if all(np.linalg.norm(rgb - t) >= _FEATURE_TREE_MIN_COLOR_DISTANCE for t in taken):
            chosen.append(c)
            taken.append(rgb)
    pool = chosen + [c for c in _FEATURE_TREE_PALETTE if c not in chosen]
    return [pool[i % len(pool)] for i in range(n_colors)]


def _feature_tree_link_colors(Z, threshold: float, avoid=()) -> Dict[int, str]:
    """Map from link id to colour for subtrees merged below ``threshold``; other links stay black."""
    from scipy.cluster.hierarchy import leaves_list

    n_leaves = int(Z.shape[0]) + 1
    parent: Dict[int, int] = {}
    for i, (a, b) in enumerate(np.asarray(Z[:, :2], dtype=int)):
        parent[int(a)] = parent[int(b)] = n_leaves + i
    # Top-most coloured ancestor of each coloured link names its group.
    group_of: Dict[int, int] = {}
    for i in range(int(Z.shape[0]) - 1, -1, -1):
        if Z[i, 2] >= threshold:
            continue
        link = n_leaves + i
        group_of[link] = group_of.get(parent.get(link, -1), link)
    # Number groups top to bottom so colours follow the drawing order.
    first_leaf: Dict[int, int] = {leaf: pos for pos, leaf in enumerate(leaves_list(Z))}
    for i, (a, b) in enumerate(np.asarray(Z[:, :2], dtype=int)):
        first_leaf[n_leaves + i] = min(first_leaf[int(a)], first_leaf[int(b)])
    groups = sorted(set(group_of.values()), key=lambda g: first_leaf[g])
    colors = dict(zip(groups, _feature_tree_palette(len(groups), avoid)))
    return {link: colors[g] for link, g in group_of.items()}


def _style_sample_heatmap_dendrogram_ax(ax, *, linewidth: float = _SAMPLE_HEATMAP_DENDRO_LINEWIDTH) -> None:
    """Thicken dendrogram strokes and hide chrome so the tree reads clearly."""
    from matplotlib.collections import LineCollection

    for line in ax.lines:
        line.set_linewidth(linewidth)
        line.set_solid_capstyle('round')
        line.set_solid_joinstyle('round')
    for coll in ax.collections:
        if isinstance(coll, LineCollection):
            coll.set_linewidths(linewidth)
            try:
                coll.set_capstyle('round')
                coll.set_joinstyle('round')
            except Exception:
                pass
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.margins(x=0.01, y=0.05)


def _draw_sample_clustered_heatmap_on_figure(
    fig,
    bundle: Dict[str, Any],
    *,
    title_base: str,
    style: Optional[dict] = None,
) -> bool:
    """
    Render genomics-style heatmap:
    - Y-axis / rows = features
    - X-axis / columns = samples grouped by cluster
    - Top colour strip = cluster identity for each sample
    - Agglomerative: top dendrogram clusters samples; optional left dendrogram for features
    """
    from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
    from scipy.cluster.hierarchy import linkage as scipy_linkage, leaves_list

    resolved = resolve_plot_style(style)
    font_size = resolved['font_size']
    cmap = sample_heatmap_cmap(resolved['heatmap_palette'])

    # Bundle matrix is samples x features.
    matrix = np.asarray(bundle.get('matrix'), dtype=float)
    feature_names = list(bundle.get('feature_names') or [])
    sample_colors = list(bundle.get('row_colors') or [])
    if matrix.size == 0 or not feature_names or len(sample_colors) != matrix.shape[0]:
        return False

    notes = list(bundle.get('notes') or [])
    title = f'{title_base} — Sample heatmap'
    if notes:
        title = f'{title} ({"; ".join(notes)})'

    n_samples, n_features = matrix.shape
    color_rgb = np.asarray([_hex_to_rgb01(c) for c in sample_colors], dtype=float)
    use_sample_dendro = bool(bundle.get('use_dendrogram') and bundle.get('Z') is not None)
    use_feature_dendro = n_features >= 4
    cluster_count_hint = _sample_heatmap_cluster_count_hint(bundle)

    sample_order = np.arange(n_samples, dtype=int)
    sample_dendro_kwargs = {
        'orientation': 'top',
        'above_threshold_color': '#636e72',
        'no_labels': True,
        'count_sort': False,
        'distance_sort': False,
    }
    if use_sample_dendro:
        try:
            preview = scipy_dendrogram(
                bundle['Z'],
                no_plot=True,
                color_threshold=0,
                **{k: v for k, v in sample_dendro_kwargs.items() if k != 'orientation'},
            )
            sample_order = np.asarray(preview.get('leaves') or sample_order, dtype=int)
        except Exception:
            use_sample_dendro = False
            sample_order = np.arange(n_samples, dtype=int)

    feature_order = np.arange(n_features, dtype=int)
    Z_feat = None
    feature_dendro_kwargs = {
        'orientation': 'left',
        'no_labels': True,
        'count_sort': False,
        'distance_sort': False,
    }
    if use_feature_dendro:
        try:
            Z_feat = scipy_linkage(matrix.T, method='average', metric='euclidean')
            feature_order = np.asarray(leaves_list(Z_feat), dtype=int)
        except Exception:
            Z_feat = None
            use_feature_dendro = False
            feature_order = np.arange(n_features, dtype=int)

    # Display orientation: features (rows) x samples/clusters (columns).
    display = matrix[np.ix_(sample_order, feature_order)].T
    color_ord = color_rgb[sample_order]
    feature_ord = [feature_names[i] for i in feature_order]
    cluster_labels_ord = [
        (bundle.get('row_cluster_labels') or [''])[i]
        if i < len(bundle.get('row_cluster_labels') or [])
        else ''
        for i in sample_order
    ]
    # Prefer stored display names; fall back to cluster ids if needed.
    if not any(str(lab).strip() for lab in cluster_labels_ord):
        cluster_ids = list(bundle.get('row_cluster_ids') or [])
        cluster_labels_ord = [
            format_cluster_display_name(cluster_ids[i]) if i < len(cluster_ids) else ''
            for i in sample_order
        ]

    # Give dendrograms enough panel space so leaves/branches stay readable.
    sample_den_h = (
        _SAMPLE_HEATMAP_SAMPLE_DENDRO_HEIGHT if use_sample_dendro else 0.001
    )
    color_h = 0.035
    feat_den_w = (
        _SAMPLE_HEATMAP_FEATURE_DENDRO_WIDTH if use_feature_dendro else 0.001
    )
    # Extra column between heatmap and colorbar so right-side feature names fit.
    label_gap_w = 0.14 if n_features <= 40 else 0.02
    cbar_w = 0.045
    gs = fig.add_gridspec(
        3, 4,
        height_ratios=[sample_den_h, color_h, 1.0],
        width_ratios=[feat_den_w, 1.0, label_gap_w, cbar_w],
        hspace=0.04,
        wspace=0.04,
    )

    ax_sample_den = fig.add_subplot(gs[0, 1]) if use_sample_dendro else None
    ax_colors = fig.add_subplot(gs[1, 1])
    ax_feat_den = fig.add_subplot(gs[2, 0]) if use_feature_dendro else None
    ax_hm = fig.add_subplot(gs[2, 1])
    ax_cbar = fig.add_subplot(gs[2, 3])

    if use_sample_dendro and ax_sample_den is not None:
        z = bundle['Z']
        color_threshold = _sample_heatmap_dendrogram_threshold(z, cluster_count_hint)
        scipy_dendrogram(
            z,
            ax=ax_sample_den,
            color_threshold=color_threshold,
            **sample_dendro_kwargs,
        )
        _style_sample_heatmap_dendrogram_ax(ax_sample_den)

    # Cluster identity strip above the heatmap (one colour per sample / column).
    ax_colors.imshow(color_ord[None, :, :], aspect='auto', origin='upper')
    ax_colors.set_xticks([])
    ax_colors.set_yticks([0])
    ax_colors.set_yticklabels(['Cluster'], fontsize=max(4, font_size - 1))
    for spine in ax_colors.spines.values():
        spine.set_visible(False)

    if use_feature_dendro and ax_feat_den is not None and Z_feat is not None:
        link_colors = {}
        if resolved['color_feature_tree']:
            # MATLAB / scipy dendrogram default: colour subtrees below 0.7 x the top merge.
            link_colors = _feature_tree_link_colors(
                Z_feat,
                _FEATURE_TREE_COLOR_THRESHOLD * float(np.max(Z_feat[:, 2])),
                avoid=set(sample_colors),
            )
        scipy_dendrogram(
            Z_feat,
            ax=ax_feat_den,
            link_color_func=lambda link: link_colors.get(link, _FEATURE_TREE_COLOR),
            **feature_dendro_kwargs,
        )
        ax_feat_den.invert_yaxis()
        _style_sample_heatmap_dendrogram_ax(ax_feat_den)

    im = ax_hm.imshow(
        display,
        aspect='auto',
        cmap=cmap,
        origin='upper',
        vmin=_SAMPLE_HEATMAP_VMIN,
        vmax=_SAMPLE_HEATMAP_VMAX,
        interpolation='nearest',
    )

    # X-axis: cluster names under each contiguous sample block.
    tick_positions, tick_labels = _cluster_block_centers(cluster_labels_ord)
    if len(tick_positions) > 40:
        step = max(1, int(np.ceil(len(tick_positions) / 40.0)))
        tick_positions = tick_positions[::step]
        tick_labels = tick_labels[::step]
    ax_hm.set_xticks(tick_positions)
    ax_hm.set_xticklabels(
        tick_labels,
        rotation=90,
        fontsize=max(4, font_size - 1),
    )
    ax_hm.set_xlabel('Clusters', fontsize=max(5, font_size))

    # Y-axis: feature names on the right side (matching the reference layout).
    ax_hm.yaxis.tick_right()
    ax_hm.yaxis.set_label_position('right')
    if n_features <= 40:
        ax_hm.set_yticks(range(n_features))
        ax_hm.set_yticklabels(feature_ord, fontsize=max(4, font_size - 1))
    else:
        ax_hm.set_yticks([])
    ax_hm.set_ylabel('Features', fontsize=max(5, font_size))

    # Keep the title out of the dendrogram / colour-strip area.
    fig.suptitle(title, fontsize=font_size + 1, y=0.98)

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.ax.tick_params(labelsize=max(4, font_size - 1))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.90, bottom=0.16)
    return True


def _cluster_label_matches(cluster_id, selected_name: str) -> bool:
    if not str(selected_name or '').strip():
        return False
    return cluster_label(cluster_id) == cluster_label(selected_name)


def _visible_cluster_ids(labels, style: dict) -> List[Any]:
    """Cluster ids to draw; when solo mode is on, only the selected cluster."""
    unique_labels = _sorted_cluster_ids(labels)
    if not style.get('solo_cluster'):
        return unique_labels
    solo_name = str(style.get('solo_cluster_name') or '').strip()
    if not solo_name:
        return unique_labels
    filtered = [cid for cid in unique_labels if _cluster_label_matches(cid, solo_name)]
    return filtered if filtered else unique_labels


def _solo_cluster_empty_message(style: dict) -> str:
    solo_name = cluster_label(style.get('solo_cluster_name') or 'selected cluster')
    return f'No points for {solo_name}.'


def _draw_solo_cluster_empty_ax(ax, style: dict, font_size: int) -> None:
    ax.text(
        0.5, 0.5, _solo_cluster_empty_message(style),
        ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
    )
    ax.axis('off')


def _finite_values(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _scatter_axis_limits(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    padding: float = 0.08,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """Axis limits spanning all points (used to keep solo-cluster view at full scale)."""
    x_arr = np.asarray(x_coords, dtype=float).ravel()
    y_arr = np.asarray(y_coords, dtype=float).ravel()
    # Raw features can hold NaN (pre-imputation); matplotlib skips those points.
    x_arr = x_arr[np.isfinite(x_arr)]
    y_arr = y_arr[np.isfinite(y_arr)]
    if x_arr.size == 0 or y_arr.size == 0:
        return None, None
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
    if x_max <= x_min:
        half = max(abs(x_min), 1.0) * 0.05
        x_min, x_max = x_min - half, x_max + half
    if y_max <= y_min:
        half = max(abs(y_min), 1.0) * 0.05
        y_min, y_max = y_min - half, y_max + half
    x_pad = (x_max - x_min) * padding
    y_pad = (y_max - y_min) * padding
    return (x_min - x_pad, x_max + x_pad), (y_min - y_pad, y_max + y_pad)


def _apply_full_scatter_view(
    ax,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    *,
    padding: float = 0.08,
) -> None:
    """Lock scatter axes to the full-data extent so solo-cluster mode does not zoom in."""
    xlim, ylim = _scatter_axis_limits(x_coords, y_coords, padding=padding)
    if xlim is not None and ylim is not None:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    ax.set_autoscale_on(False)


def _numeric_axis_limits(
    values: Sequence[float],
    *,
    padding: float = 0.08,
    min_span: float = 1e-6,
) -> Optional[Tuple[float, float]]:
    """Padded min/max limits for a numeric axis."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    low, high = float(np.min(arr)), float(np.max(arr))
    if high <= low:
        half = max(abs(low), min_span) * 0.05
        low, high = low - half, high + half
    pad = (high - low) * padding
    return low - pad, high + pad


def _apply_axis_limits(ax, xlim=None, ylim=None) -> None:
    """Lock axis limits so solo-cluster mode does not rescale the view."""
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_autoscale_on(False)


def _solo_draw_cluster_ids(labels, style: dict) -> List[Any]:
    """Cluster ids to render; in solo mode only the selected cluster."""
    all_ids = _sorted_cluster_ids(labels)
    if not style.get('solo_cluster'):
        return all_ids
    visible = _visible_cluster_ids(labels, style)
    if len(visible) < len(all_ids):
        return visible
    return all_ids


def _silhouette_knife_bands(
    labels_use: np.ndarray,
    sample_silhouette_values: np.ndarray,
    cluster_ids: Sequence[Any],
) -> Dict[Any, Tuple[float, float, np.ndarray]]:
    """Map each cluster id to (y_lower, y_upper, sorted silhouette samples)."""
    bands: Dict[Any, Tuple[float, float, np.ndarray]] = {}
    y_lower = 10.0
    for cluster_id in cluster_ids:
        cluster_sil = sample_silhouette_values[labels_use == cluster_id]
        if cluster_sil.size == 0:
            continue
        cluster_sil = np.sort(cluster_sil)
        y_upper = y_lower + float(cluster_sil.shape[0])
        bands[cluster_id] = (y_lower, y_upper, cluster_sil)
        y_lower = y_upper + 10.0
    return bands


def _umap_available() -> bool:
    try:
        import umap
        from umap import UMAP  # noqa: F401
        return callable(UMAP)
    except (ImportError, AttributeError, ModuleNotFoundError):
        return False


def _draw_umap_unavailable_message(fig, title_base: str, font_size: int) -> bool:
    fig.clear()
    ax = fig.add_subplot(111)
    ax.text(
        0.5,
        0.5,
        'UMAP scatter could not be generated.\n\n'
        'Install the UMAP package:\n'
        '  pip install umap-learn\n\n'
        'Then reopen this plot, or re-run the clustering search with '
        '"UMAP Scatter Plot" enabled in Visualization settings.',
        ha='center',
        va='center',
        transform=ax.transAxes,
        fontsize=max(5, font_size),
    )
    ax.set_title(f'{title_base} — UMAP', fontsize=font_size + 1)
    ax.axis('off')
    fig.tight_layout()
    return True


def _scatter_clusters(
    ax,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    labels: np.ndarray,
    style: dict,
) -> List[Any]:
    """Scatter points coloured by cluster with legend handles."""
    handles = []
    unique_labels = _visible_cluster_ids(labels, style)
    for index, cluster_id in enumerate(unique_labels):
        mask = labels == cluster_id
        if not np.any(mask):
            continue
        color = _resolve_cluster_color(style, cluster_id, index)
        scatter = ax.scatter(
            x_coords[mask],
            y_coords[mask],
            c=color,
            s=24,
            alpha=0.85,
            label=cluster_label(cluster_id),
            edgecolors='none',
        )
        handles.append(scatter)
    return handles


def _visible_role_names(roles: np.ndarray, style: dict) -> List[str]:
    present = [role for role in _DENSITY_ROLE_ORDER if np.any(roles == role)]
    if not style.get('solo_cluster'):
        return present
    solo = str(style.get('solo_cluster_name') or '').strip()
    if not solo:
        return present
    return [role for role in present if role == solo]


def _resolve_role_color(style: dict, role: str) -> str:
    colors = style.get('cluster_colors') or {}
    if role in colors:
        return str(colors[role])
    return _DENSITY_ROLE_COLORS.get(role, _CLUSTER_COLOR_PRESETS[0])


def _scatter_density_roles(
    ax,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    roles: np.ndarray,
    style: dict,
) -> List[Any]:
    handles = []
    for role in _visible_role_names(roles, style):
        mask = roles == role
        if not np.any(mask):
            continue
        scatter = ax.scatter(
            x_coords[mask],
            y_coords[mask],
            c=_resolve_role_color(style, role),
            s=24,
            alpha=0.85,
            label=role,
            edgecolors='none',
        )
        handles.append(scatter)
    return handles


def compute_density_role_labels(
    X,
    labels,
    model_name: str,
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Per-point density roles: Core / Border / Noise.

    Noise comes from saved labels (−1). Core/border are recovered from the
    transformed feature space using Best parameters (DBSCAN neighborhood rule,
    HDBSCAN membership strength); OPTICS points are Clustered or Noise.
    """
    X_arr = _clean_feature_matrix(X)
    labels_arr = _labels_array(labels)
    n = int(labels_arr.size)
    roles = np.full(n, 'Noise', dtype=object)
    if n == 0 or X_arr.shape[0] != n:
        return roles

    noise_mask = labels_arr < 0
    roles[~noise_mask] = 'Border'
    params = params or {}
    name = (model_name or '').strip()

    try:
        if name == 'DBSCAN':
            eps = extract_float_param(params, 'eps', default=0.5)
            if eps is None or eps <= 0:
                eps = 0.5
            min_samples = extract_min_samples_from_params(params, default=5)
            nn = NearestNeighbors(radius=float(eps))
            nn.fit(X_arr)
            neighbors = nn.radius_neighbors(X_arr, return_distance=False)
            core_mask = np.array(
                [len(idxs) >= min_samples for idxs in neighbors],
                dtype=bool,
            ) & (~noise_mask)
            roles[core_mask] = 'Core'
            roles[(~noise_mask) & (~core_mask)] = 'Border'
        elif name == 'OPTICS':
            # No single-radius core points (unlimited max_eps): clustered vs noise.
            roles[~noise_mask] = 'Clustered'
        elif name == 'HDBSCAN':
            est = _fit_hdbscan_estimator(X_arr, params)
            if est is not None:
                probabilities = np.asarray(
                    getattr(est, 'probabilities_', None), dtype=float,
                ).ravel()
                if probabilities.size == n:
                    # probabilities_ is cluster-membership strength (0-1);
                    # >=0.5 is the usual "confidently in its cluster" cutoff.
                    core_mask = (probabilities >= 0.5) & (~noise_mask)
                    roles[core_mask] = 'Core'
                    roles[(~noise_mask) & (~core_mask)] = 'Border'
    except Exception:
        pass
    return roles


def hdbscan_condensed_tree(X_arr: np.ndarray, params: Optional[Dict[str, Any]] = None):
    """(CondensedTree, {selected tree node: cluster label}) for the pipeline's HDBSCAN.

    Condensed from the refitted sklearn model's single-linkage tree with the hdbscan
    library (McInnes et al. 2017), so the selected branches are the model's clusters.
    """
    from hdbscan._hdbscan_tree import condense_tree
    from hdbscan.plots import CondensedTree

    est = _fit_hdbscan_estimator(X_arr, params)
    slt = getattr(est, '_single_linkage_tree_', None)
    if slt is None:
        return None
    hierarchy = np.column_stack([
        slt['left_node'], slt['right_node'], slt['value'], slt['cluster_size'],
    ]).astype(np.double)
    params = params or {}
    min_cluster_size = max(2, int(extract_float_param(params, 'min_cluster_size', default=5.0) or 5))
    method = extract_str_param(params, 'cluster_selection_method', default='eom') or 'eom'
    raw_tree = condense_tree(hierarchy, min_cluster_size)
    tree = CondensedTree(raw_tree, cluster_selection_method=method)
    # Selected node maps to the majority label of its points (sklearn numbers them in node order).
    n_points = len(X_arr)
    children: Dict[int, List[int]] = {}
    for row in raw_tree:
        children.setdefault(int(row['parent']), []).append(int(row['child']))
    node_labels: Dict[int, int] = {}
    for node in tree._select_clusters():
        stack, points = [int(node)], []
        while stack:
            for child in children.get(stack.pop(), []):
                (points if child < n_points else stack).append(child)
        member = est.labels_[points] if points else np.array([], dtype=int)
        member = member[member >= 0]
        if member.size:
            values, counts = np.unique(member, return_counts=True)
            node_labels[int(node)] = int(values[np.argmax(counts)])
    return tree, node_labels


def _fit_hdbscan_estimator(X_arr: np.ndarray, params: Optional[Dict[str, Any]] = None):
    """Fit a fresh HDBSCAN estimator for core/border role recovery."""
    from sklearn.cluster import HDBSCAN

    params = params or {}
    # None (not a numeric default) when unset, so this mirrors the fitted
    # model: HDBSCAN resolves min_samples=None to min_cluster_size, and the
    # search never tunes it.
    min_samples = extract_min_samples_from_params(params, default=None)
    min_cluster_size = extract_float_param(params, 'min_cluster_size', default=5.0) or 5.0
    cluster_selection_method = extract_str_param(
        params, 'cluster_selection_method', default='eom',
    ) or 'eom'
    try:
        est = HDBSCAN(
            min_cluster_size=max(2, int(min_cluster_size)),
            min_samples=min_samples,
            cluster_selection_method=cluster_selection_method,
        )
        est.fit(X_arr)
        return est
    except Exception:
        return None


def _fit_optics_estimator(X_arr: np.ndarray, params: Optional[Dict[str, Any]] = None):
    """Fit a fresh OPTICS estimator for reachability / core-distance plots."""
    from sklearn.cluster import OPTICS

    params = params or {}
    min_samples = extract_min_samples_from_params(params, default=10)
    xi = extract_float_param(params, 'xi', default=0.05)
    if xi is None:
        xi = 0.05
    min_cluster_size = extract_float_param(params, 'min_cluster_size', default=0.1)
    if min_cluster_size is None:
        min_cluster_size = 0.1
    # sklearn accepts fraction in (0, 1] or absolute count.
    if 0 < float(min_cluster_size) <= 1:
        mcs: Any = float(min_cluster_size)
    else:
        try:
            mcs = max(2, int(min_cluster_size))
        except (TypeError, ValueError):
            mcs = 0.1
    metric = extract_str_param(params, 'metric', default='euclidean') or 'euclidean'
    cluster_method = extract_str_param(params, 'cluster_method', default='xi') or 'xi'
    try:
        est = OPTICS(
            min_samples=min_samples,
            xi=float(xi),
            min_cluster_size=mcs,
            metric=metric,
            cluster_method=cluster_method,
        )
        est.fit(X_arr)
        return est
    except Exception:
        return None


def optics_reachability_series(
    X,
    labels=None,
    params: Optional[Dict[str, Any]] = None,
    *,
    max_samples: int = _MAX_OPTICS_REACHABILITY_SAMPLES,
) -> Optional[Dict[str, Any]]:
    """
    Return OPTICS ordering / reachability for plotting.

    Keys: ``x``, ``reachability``, ``labels_ordered``, ``subsampled``.
    """
    X_arr = _clean_feature_matrix(X)
    n = int(X_arr.shape[0])
    if n < 5:
        return None
    idx = _subsample_indices(n, max_samples, DEFAULT_RANDOM_STATE)
    subsampled = len(idx) < n
    X_use = X_arr[idx]
    labels_use = None
    if labels is not None:
        labels_arr = _labels_array(labels)
        if labels_arr.size == n:
            labels_use = labels_arr[idx]
    est = _fit_optics_estimator(X_use, params)
    if est is None:
        return None
    ordering = np.asarray(est.ordering_, dtype=int).ravel()
    reachability = np.asarray(est.reachability_, dtype=float).ravel()
    if ordering.size == 0 or reachability.size != X_use.shape[0]:
        return None
    reach_ordered = reachability[ordering].astype(float)
    # Replace +inf (typical for first points) so the curve remains finite.
    finite = reach_ordered[np.isfinite(reach_ordered)]
    fill = float(np.nanmax(finite)) if finite.size else 0.0
    reach_ordered = np.where(np.isfinite(reach_ordered), reach_ordered, fill)
    labels_ordered = labels_use[ordering] if labels_use is not None else None
    return {
        'x': np.arange(len(reach_ordered)),
        'reachability': reach_ordered,
        'labels_ordered': labels_ordered,
        'subsampled': subsampled,
        'n_used': int(len(reach_ordered)),
    }


def _pipeline_color(style: dict, pid: str, index: int) -> str:
    colors = style.get('pipeline_colors') or {}
    if pid in colors:
        return str(colors[pid])
    return cluster_palette_color(index)


def _pipeline_alpha(style: Optional[dict], pid: str, default: float = 0.4) -> float:
    alphas = (style or {}).get('pipeline_alphas') or {}
    try:
        return max(0.05, min(1.0, float(alphas.get(pid, default))))
    except (TypeError, ValueError):
        return default


def _clean_feature_matrix(X) -> np.ndarray:
    arr = _as_2d_array(X)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def apply_clustering_axis_style(ax, font_size: int, *, x_rotation: Optional[float] = None) -> None:
    from shared.gui.gui_theme import apply_matplotlib_axes_theme, matplotlib_theme_tokens
    t = matplotlib_theme_tokens()
    apply_matplotlib_axes_theme(ax, t=t)
    ax.tick_params(labelsize=font_size, colors=t['tick'])
    ax.xaxis.label.set_fontsize(font_size)
    ax.yaxis.label.set_fontsize(font_size)
    if x_rotation is not None:
        for label in ax.get_xticklabels():
            label.set_rotation(x_rotation)
            label.set_ha('center')


def apply_clustering_legend(
    ax,
    handles,
    legend_position: str,
    font_size: int,
    *,
    title: str = '',
    ncol: int = 1,
) -> bool:
    """Place legend; return True when legend is outside the axes.

    Also applies tick/axis-label font sizing, because call sites only call
    ``apply_clustering_axis_style`` on the no-legend branch; this keeps sizes
    tracking the font-size control on plots with a legend.
    """
    apply_clustering_axis_style(ax, font_size)
    outside_positions = {
        'Outside Right (Default)': ('center left', (1.02, 0.5)),
        'Outside Top Left': ('lower left', (0, 1.02)),
        'Outside Top Center': ('lower center', (0.5, 1.02)),
        'Outside Top Right': ('lower right', (1, 1.02)),
        'Outside Bottom Left': ('upper left', (0, -0.18)),
        'Outside Bottom Center': ('upper center', (0.5, -0.18)),
        'Outside Bottom Right': ('upper right', (1, -0.18)),
    }
    inside_positions = {
        'Top Right': 'upper right',
        'Top Left': 'upper left',
        'Bottom Right': 'lower right',
        'Bottom Left': 'lower left',
        'Best': 'best',
    }
    legend_fontsize = max(9, font_size + 1)
    if legend_position in outside_positions:
        loc, bbox = outside_positions[legend_position]
        ax.legend(
            handles=handles,
            loc=loc,
            bbox_to_anchor=bbox,
            fontsize=legend_fontsize,
            title=title or None,
            ncol=ncol,
        )
        return True
    ax.legend(
        handles=handles,
        loc=inside_positions.get(legend_position, 'best'),
        fontsize=legend_fontsize,
        title=title or None,
        ncol=ncol,
    )
    return False


def _tight_with_legend(
    fig,
    outside_legend: bool,
    *,
    bottom: float = 0.0,
    legend_position: str = '',
    legend_handles_count: int = 0,
) -> None:
    pos = (legend_position or '').strip()
    if pos.startswith('Outside Top'):
        top = max(0.50, 0.92 - 0.045 * max(0, legend_handles_count - 1))
        fig.subplots_adjust(top=top, bottom=max(bottom, 0.08), left=0.08, right=0.98)
    elif pos.startswith('Outside Bottom'):
        fig.subplots_adjust(bottom=max(0.24, bottom), top=0.92, left=0.08, right=0.98)
    elif outside_legend and pos.startswith('Outside'):
        fig.subplots_adjust(
            right=0.78,
            bottom=max(bottom, 0.08),
            left=0.08,
            top=0.90,
        )
    elif bottom:
        fig.subplots_adjust(bottom=bottom, left=0.08, right=0.96, top=0.90)
    else:
        # An inside legend taller than the axes would make tight_layout shrink
        # the plot, so panels with more clusters would get smaller axes.
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend is not None:
                legend.set_in_layout(False)
        fig.tight_layout()


_CLUSTERING_SPACE_LABELS = {
    'features': 'the original features',
    'pca': 'the PCA components',
    'ica': 'the ICA components',
    'kpca': 'the KernelPCA components',
}


def _clustering_space_label(feature_selection: str) -> str:
    kind = clustering_component_space_kind(feature_selection)
    return _CLUSTERING_SPACE_LABELS.get(kind, 'the DR components')


def _draw_visualization_only_caption(fig, actual_space_label: str, font_size: int) -> None:
    """Caveat below a plot whose axes are not the space clustering ran on."""
    fig.text(
        0.5, 0.012,
        f'For visualization purposes only — clustering was performed on {actual_space_label}, not this projection.',
        ha='center', va='bottom', fontsize=max(7, font_size - 1),
        color='#636e72', style='italic',
    )


CLUSTERING_PLOT_CATEGORIES = frozenset({
    'pca_cluster_scatter',
    'original_features_scatter',
    'tsne_cluster_scatter',
    'umap_cluster_scatter',
    'elbow_plot',
    'calinski_harabasz_plot',
    'davies_bouldin_plot',
    'gmm_bic_aic_plot',
    'dendrogram_plot',
    'kdistance_graph',
    'density_param_dependence',
    'density_roles_scatter',
    'optics_reachability',
    'hdbscan_condensed_tree',
    'cluster_sizes',
    'silhouette_hist',
    'silhouette_knife',
    'cluster_profile_heatmap',
    'sample_clustered_heatmap',
    'parallel_coordinates',
    'feature_boxplot',
    'feature_violin',
    'volcano_plot',
})

CLUSTERING_PLOT_BUTTON_SPECS = (
    (
        'Feature Space',
        'original_features_scatter',
        '#00b894',
        'Scatter in the clustering feature space: selected features after '
        'scaling, or the original pre-dimensionality-reduction features when '
        'Dimensionality Reduction was used (see "Reduced Components" for that case).',
    ),
    (
        'Reduced Components',
        'pca_cluster_scatter',
        '#6c5ce7',
        'Scatter in the dimensionality-reduction space (PCA/ICA/KernelPCA components).',
    ),
    (
        't-SNE Scatter Plot',
        'tsne_cluster_scatter',
        '#a29bfe',
        '2D t-SNE embedding coloured by cluster (subsampled for large datasets).',
    ),
    (
        'UMAP Scatter Plot',
        'umap_cluster_scatter',
        '#fd79a8',
        '2D UMAP embedding coloured by cluster (requires umap-learn).',
    ),
    (
        'Elbow Plot',
        'elbow_plot',
        '#e17055',
        'K-Means inertia vs. k for partition-based models.',
    ),
    (
        'Calinski–Harabasz Plot',
        'calinski_harabasz_plot',
        '#00b894',
        'Calinski–Harabasz Index vs. k (higher is better; partition-based models).',
    ),
    (
        'Davies–Bouldin Plot',
        'davies_bouldin_plot',
        '#d63031',
        'Davies–Bouldin Index vs. k (lower is better; partition-based models).',
    ),
    (
        'GMM BIC / AIC Plot',
        'gmm_bic_aic_plot',
        '#6c5ce7',
        'BIC and AIC vs number of GMM components (lower is better; GMM only).',
    ),
    (
        'Dendrogram',
        'dendrogram_plot',
        '#e17055',
        'Hierarchical merge tree for Agglomerative Clustering (cut height marks selected k).',
    ),
    (
        'k-Distance Graph',
        'kdistance_graph',
        '#00cec9',
        'Sorted k-nearest-neighbour distances (DBSCAN eps tuning; DBSCAN and OPTICS).',
    ),
    (
        'Density Parameter Plot',
        'density_param_dependence',
        '#fdcb6e',
        'Silhouette Score and noise fraction vs. eps (DBSCAN) / xi (OPTICS) / '
        'min_cluster_size (HDBSCAN) — the k-dependence analog for density-based models.',
    ),
    (
        'Core / Border / Noise',
        'density_roles_scatter',
        '#0984e3',
        'PCA projection coloured by density role (core, border, noise) for DBSCAN/OPTICS.',
    ),
    (
        'OPTICS Reachability',
        'optics_reachability',
        '#6c5ce7',
        'OPTICS reachability plot — valleys indicate dense clusters.',
    ),
    (
        'HDBSCAN Condensed Tree',
        'hdbscan_condensed_tree',
        '#00b894',
        'HDBSCAN condensed cluster tree: clusters split as density increases; '
        'circled branches are the selected clusters.',
    ),
    (
        'Cluster Sizes',
        'cluster_sizes',
        '#00b894',
        'Bar chart of points per cluster, plus pie shares when few clusters (incl. DBSCAN noise).',
    ),
    (
        'Silhouette Histogram',
        'silhouette_hist',
        '#0984e3',
        'Distribution of per-point silhouette coefficients.',
    ),
    (
        'Silhouette Knife Plot',
        'silhouette_knife',
        '#74b9ff',
        'Per-cluster silhouette coefficients (knife plot).',
    ),
    (
        'Cluster Profile Heatmap',
        'cluster_profile_heatmap',
        '#e17055',
        'Mean feature values per cluster (from cluster profiles export).',
    ),
    (
        'Sample Clustered Heatmap',
        'sample_clustered_heatmap',
        '#e84393',
        'Samples × features heatmap (genomics-style); grouped by cluster, '
        'with a row dendrogram for Agglomerative Clustering.',
    ),
    (
        'Parallel Coordinates Plot',
        'parallel_coordinates',
        '#fdcb6e',
        'Cluster-centroid profiles across the best-separating features.',
    ),
    (
        'Box Plot',
        'feature_boxplot',
        '#636e72',
        'Per-feature value distributions by cluster.',
    ),
    (
        'Violin Plot',
        'feature_violin',
        '#2d3436',
        'Per-feature violin distributions by cluster.',
    ),
    (
        'Volcano Plot',
        'volcano_plot',
        '#e84393',
        "Per-feature effect size (Cohen's d) vs FDR significance "
        "(NS / Cohen's d / padj / both; one vs rest, A vs B, or A vs selected).",
    ),
)

# UI grouping for Single Pipeline / Pipelines Comparison (VisualizationGUI).
CLUSTERING_PLOT_GROUP_ORDER: Tuple[str, ...] = (
    'Cluster Visualization',
    'Parameter Selection',
    'Cluster Quality Diagnostics',
    'Cluster Profiling',
)

CLUSTERING_PLOT_CATEGORY_TO_GROUP: Dict[str, str] = {
    'pca_cluster_scatter': 'Cluster Visualization',
    'original_features_scatter': 'Cluster Visualization',
    'tsne_cluster_scatter': 'Cluster Visualization',
    'umap_cluster_scatter': 'Cluster Visualization',
    'elbow_plot': 'Parameter Selection',
    'calinski_harabasz_plot': 'Parameter Selection',
    'davies_bouldin_plot': 'Parameter Selection',
    'gmm_bic_aic_plot': 'Parameter Selection',
    'dendrogram_plot': 'Parameter Selection',
    'kdistance_graph': 'Parameter Selection',
    'density_param_dependence': 'Parameter Selection',
    'optics_reachability': 'Parameter Selection',
    'hdbscan_condensed_tree': 'Parameter Selection',
    'silhouette_knife': 'Cluster Quality Diagnostics',
    'silhouette_hist': 'Cluster Quality Diagnostics',
    'density_roles_scatter': 'Cluster Quality Diagnostics',
    'cluster_sizes': 'Cluster Profiling',
    'feature_boxplot': 'Cluster Profiling',
    'feature_violin': 'Cluster Profiling',
    'cluster_profile_heatmap': 'Cluster Profiling',
    'sample_clustered_heatmap': 'Cluster Profiling',
    'parallel_coordinates': 'Cluster Profiling',
    'volcano_plot': 'Cluster Profiling',
}

CLUSTERING_PLOT_TYPE_ORDER: Tuple[str, ...] = tuple(
    CLUSTERING_PLOT_CATEGORY_TO_GROUP.keys()
)


def clustering_plot_group_for_category(category: str) -> str:
    """Return the Visualization UI group title for a clustering plot category."""
    cat = (category or '').strip().lower()
    return CLUSTERING_PLOT_CATEGORY_TO_GROUP.get(cat, 'Cluster Profiling')


def clustering_plot_specs_as_grouped_input(
    specs: Sequence[Tuple[str, str, str, str]],
) -> List[Tuple[str, str, str, str, str]]:
    """Adapt ``(label, category, color, tip)`` rows to grouped plot specs."""
    grouped_specs: List[Tuple[str, str, str, str, str]] = []
    for row in specs or ():
        if not row or len(row) < 4:
            continue
        text, category, color, tooltip = row[0], row[1], row[2], row[3]
        grouped_specs.append(
            (str(text), str(category), str(color), str(tooltip), str(category)),
        )
    return grouped_specs


def group_clustering_plot_button_specs(
    specs: Sequence[Tuple[str, str, str, str]],
) -> List[Tuple[str, List[Tuple[str, str, str, str, str]]]]:
    """
    Bucket clustering plot-button specs into ordered UI groups.

    Empty groups are omitted. Spec order within each group follows
    ``CLUSTERING_PLOT_TYPE_ORDER``.
    """
    buckets: Dict[str, List[Tuple[str, str, str, str, str]]] = {
        title: [] for title in CLUSTERING_PLOT_GROUP_ORDER
    }
    extras: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    order_index = {
        cat: idx for idx, cat in enumerate(CLUSTERING_PLOT_TYPE_ORDER)
    }
    for item in clustering_plot_specs_as_grouped_input(specs):
        group = clustering_plot_group_for_category(item[4])
        if group in buckets:
            buckets[group].append(item)
        else:
            extras.setdefault(group, []).append(item)

    def _sort_key(entry: Tuple[str, str, str, str, str]) -> int:
        return order_index.get((entry[4] or '').strip().lower(), len(order_index))

    grouped: List[Tuple[str, List[Tuple[str, str, str, str, str]]]] = []
    for title in CLUSTERING_PLOT_GROUP_ORDER:
        items = buckets.get(title) or []
        if items:
            items.sort(key=_sort_key)
            grouped.append((title, items))
    for title, items in extras.items():
        if items:
            items.sort(key=_sort_key)
            grouped.append((title, items))
    return grouped


# Plot categories that only apply to certain algorithm families.
_PLOT_CATEGORIES_PARTITION_ONLY = frozenset({
    'elbow_plot',
    'calinski_harabasz_plot',
    'davies_bouldin_plot',
})
_PLOT_CATEGORIES_GMM_ONLY = frozenset({
    'gmm_bic_aic_plot',
})
_PLOT_CATEGORIES_HIERARCHICAL_ONLY = frozenset({
    'dendrogram_plot',
})
_PLOT_CATEGORIES_DENSITY_ONLY = frozenset({
    'density_param_dependence',
    'density_roles_scatter',
})
# eps-style k-distance: DBSCAN / OPTICS (HDBSCAN uses its condensed tree instead).
_PLOT_CATEGORIES_DBSCAN_OPTICS_ONLY = frozenset({
    'kdistance_graph',
})
_PLOT_CATEGORIES_OPTICS_ONLY = frozenset({
    'optics_reachability',
})
_PLOT_CATEGORIES_HDBSCAN_ONLY = frozenset({
    'hdbscan_condensed_tree',
})


def clustering_plot_available_for_model(category: str, model_name: str) -> bool:
    """Return True when ``category`` is meaningful for the given clustering model."""
    cat = (category or '').strip().lower()
    name = (model_name or '').strip()
    if cat in _PLOT_CATEGORIES_PARTITION_ONLY:
        return name in _PARTITION_MODELS
    if cat in _PLOT_CATEGORIES_GMM_ONLY:
        return name == 'Gaussian Mixture Model'
    if cat in _PLOT_CATEGORIES_HIERARCHICAL_ONLY:
        return name in _HIERARCHICAL_DENDROGRAM_MODELS
    if cat in _PLOT_CATEGORIES_OPTICS_ONLY:
        return name == 'OPTICS'
    if cat in _PLOT_CATEGORIES_HDBSCAN_ONLY:
        return name == 'HDBSCAN'
    if cat in _PLOT_CATEGORIES_DBSCAN_OPTICS_ONLY:
        return name in ('DBSCAN', 'OPTICS')
    if cat in _PLOT_CATEGORIES_DENSITY_ONLY:
        return name in _DENSITY_MODELS
    return True


def clustering_plot_button_specs_for_model(model_name: str):
    """Pipeline plot button specs filtered for one clustering algorithm."""
    return [
        spec for spec in CLUSTERING_PLOT_BUTTON_SPECS
        if clustering_plot_available_for_model(spec[1], model_name)
    ]


def clustering_plot_button_specs_for_models(model_names: Optional[Sequence[str]] = None):
    """
    Specs valid for every listed model (intersection).

    When ``model_names`` is empty/None, return the full button catalogue.
    """
    names = [
        str(n or '').strip()
        for n in (model_names or [])
        if str(n or '').strip()
    ]
    if not names:
        return list(CLUSTERING_PLOT_BUTTON_SPECS)
    allowed: Optional[set] = None
    for name in names:
        cats = {spec[1] for spec in clustering_plot_button_specs_for_model(name)}
        allowed = cats if allowed is None else (allowed & cats)
    return [spec for spec in CLUSTERING_PLOT_BUTTON_SPECS if spec[1] in (allowed or set())]


_PLOT_PREFIXES = {
    'pca_cluster_scatter': 'pca_cluster_scatter_',
    'original_features_scatter': 'original_features_scatter_',
    'tsne_cluster_scatter': 'tsne_cluster_scatter_',
    'umap_cluster_scatter': 'umap_cluster_scatter_',
    'elbow_plot': 'elbow_plot_',
    'calinski_harabasz_plot': 'calinski_harabasz_plot_',
    'davies_bouldin_plot': 'davies_bouldin_plot_',
    'gmm_bic_aic_plot': 'gmm_bic_aic_plot_',
    'dendrogram_plot': 'dendrogram_plot_',
    'kdistance_graph': 'kdistance_graph_',
    'density_param_dependence': 'density_param_dependence_',
    'density_roles_scatter': 'density_roles_scatter_',
    'optics_reachability': 'optics_reachability_',
    'hdbscan_condensed_tree': 'hdbscan_condensed_tree_',
    'cluster_sizes': 'cluster_sizes_',
    'silhouette_hist': 'silhouette_hist_',
    'silhouette_knife': 'silhouette_knife_',
    'cluster_profile_heatmap': 'cluster_profile_heatmap_',
    'sample_clustered_heatmap': 'sample_clustered_heatmap_',
    'parallel_coordinates': 'parallel_coordinates_',
    'feature_boxplot': 'feature_boxplot_',
    'feature_violin': 'feature_violin_',
    'volcano_plot': 'volcano_plot_',
}


def results_root_from_gui(parent) -> Optional[str]:
    """Directory containing Final_Results.csv and per-model pipeline folders."""
    path = getattr(parent, 'results_file_path', None)
    if path and os.path.isfile(path):
        return os.path.dirname(os.path.abspath(path))
    out = getattr(parent, 'output_dir', None) or ''
    if out and os.path.isdir(out):
        return os.path.abspath(out)
    return None


def pipeline_id_from_csv_row(data: Dict[str, Any]) -> str:
    return safe_pipeline_filename_stem(prepare_pipeline_row_data(data), 'clustering')


def pipeline_display_label(data: Dict[str, Any]) -> str:
    return format_results_pipeline_header(data, 'clustering')


def storage_id_from_row(data: Dict[str, Any]) -> str:
    try:
        from clustering_model_export import pipeline_storage_id
    except ImportError:
        from .clustering_model_export import pipeline_storage_id
    return pipeline_storage_id(
        str(data.get('Clustering Model', '') or ''),
        str(data.get('Feature Selection', '') or ''),
        str(data.get('Scaling Method', '') or ''),
        str(data.get('Imputation Algorithm', '') or ''),
        dimensionality_reduction=str(data.get('Dimensionality Reduction', 'None') or 'None'),
    )


def clustering_model_output_dir(results_root: str, data: Dict[str, Any]) -> str:
    model = str(data.get('Clustering Model', '') or '').strip()
    return os.path.join(results_root, model)


_PLOT_PATH_CACHE: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}


def _folder_signature(folder: str) -> Tuple[bool, Optional[float]]:
    if not folder or not os.path.isdir(folder):
        return (False, None)
    try:
        return (True, os.path.getmtime(folder))
    except OSError:
        return (True, None)


def _resolve_png_in_folder(folder: str, exact_name: str, prefix: str, storage_id: str) -> Optional[str]:
    exact_path = os.path.join(folder, exact_name)
    if os.path.isfile(exact_path):
        return exact_path
    if not os.path.isdir(folder):
        return None
    suffix = f'_{storage_id}.png'
    candidates = [
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.startswith(prefix) and name.endswith(suffix)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]
    return None


def clustering_plot_path(
    data: Dict[str, Any],
    results_root: str,
    category: str,
) -> Optional[str]:
    """Return absolute path to one saved clustering PNG, or None if missing."""
    category = (category or '').strip().lower()
    if category not in _PLOT_PREFIXES:
        return None
    folder = clustering_model_output_dir(results_root, data)
    storage_id = storage_id_from_row(data)
    prefix = _PLOT_PREFIXES[category]
    filename = f'{prefix}{storage_id}.png'
    cache_key = (os.path.abspath(folder), category, prefix, storage_id)
    signature = _folder_signature(folder)
    cached = _PLOT_PATH_CACHE.get(cache_key)
    if cached and cached.get('signature') == signature:
        return cached.get('path')
    resolved = _resolve_png_in_folder(folder, filename, prefix, storage_id)
    _PLOT_PATH_CACHE[cache_key] = {'signature': signature, 'path': resolved}
    return resolved


def plot_paths_for_selection(
    data: Dict[str, Any],
    results_root: str,
    category: str,
) -> List[Tuple[str, Optional[str]]]:
    """Return ordered (label, path) pairs for display."""
    category = (category or '').strip().lower()
    label = category.replace('_', ' ').title()
    return [(label, clustering_plot_path(data, results_root, category))]


def draw_saved_clustering_plots(
    fig,
    labeled_paths: Sequence[Tuple[str, Optional[str]]],
    *,
    style: Optional[dict] = None,
) -> None:
    """Render one or more saved PNG plots on a matplotlib figure."""
    fig.clear()
    resolved = style or {}
    try:
        title_font = max(5, int(resolved.get('font_size', 7)))
    except (TypeError, ValueError):
        title_font = 7
    valid = [(label, path) for label, path in labeled_paths if path and os.path.isfile(path)]
    if not valid:
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5,
            'Plot file not found.\n\n'
            'Run a clustering ML search with Output Directory set, then load '
            'Final_Results.csv from that folder.',
            ha='center', va='center', transform=ax.transAxes, fontsize=title_font,
        )
        ax.axis('off')
        return

    n = len(valid)
    # Cap at 2 columns so panels stay readable (same approach as ROC compare).
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    for idx, (label, path) in enumerate(valid, start=1):
        ax = fig.add_subplot(nrows, ncols, idx)
        try:
            img = plt.imread(path)
            ax.imshow(img)
        except Exception:
            ax.text(
                0.5, 0.5, f'Could not load:\n{os.path.basename(path)}',
                ha='center', va='center', transform=ax.transAxes, fontsize=title_font,
            )
        ax.axis('off')
        if label:
            ax.set_title(label, fontsize=title_font, pad=4)
    fig.tight_layout()


def _assignments_available(results_root: str, data: Dict[str, Any]) -> bool:
    storage_id = storage_id_from_row(data)
    model_dir = clustering_model_output_dir(results_root, data)
    return os.path.isfile(assignments_csv_path(model_dir, storage_id))


def clustering_live_available(
    data: Dict[str, Any],
    results_root: str,
    category: str,
) -> bool:
    """True when saved artifacts support interactive redraw."""
    category = (category or '').strip().lower()
    if not results_root or not data:
        return False
    storage_id = storage_id_from_row(data)
    model_dir = clustering_model_output_dir(results_root, data)
    if category == 'cluster_profile_heatmap':
        return os.path.isfile(profiles_csv_path(model_dir, storage_id))
    if category not in _PLOT_PREFIXES:
        return False
    return _assignments_available(results_root, data)


_GLOBAL_CLUSTERING_INPUT_CACHE: Dict[str, Dict[str, Any]] = {}


def _clustering_cache_key(results_root: str, data: Dict[str, Any]) -> str:
    storage_id = storage_id_from_row(data)
    model_dir = clustering_model_output_dir(results_root, data)
    return f'{os.path.abspath(model_dir)}::{storage_id}'


def _clustering_artifact_signature(results_root: str, data: Dict[str, Any]) -> Tuple[Any, ...]:
    """Signature of source artifacts used for cache invalidation."""
    storage_id = storage_id_from_row(data)
    model_dir = clustering_model_output_dir(results_root, data)
    assignments = assignments_csv_path(model_dir, storage_id)
    transformed = transformed_features_csv_path(model_dir, storage_id)
    profiles = profiles_csv_path(model_dir, storage_id)

    def _mtime_or_none(path: str):
        if not os.path.isfile(path):
            return None
        try:
            return os.path.getmtime(path)
        except OSError:
            return None

    return (
        assignments,
        _mtime_or_none(assignments),
        transformed,
        _mtime_or_none(transformed),
        profiles,
        _mtime_or_none(profiles),
    )


def _clustering_pipeline_field(data: Dict[str, Any], key: str) -> str:
    """String value for a pipeline-stage CSV field ('Feature Selection' etc.).

    Handles pandas.read_csv turning the text "None" into NaN (where
    ``str(nan or '')`` would give ``'nan'``), even if the caller skipped the GUI
    restore step. Missing/NaN
    maps back to ``'None'`` (never empty), matching what the search wrote, so
    preprocessing_cache_key stays stable.
    """
    value = data.get(key)
    if value is None:
        return 'None'
    try:
        if pd.isna(value):
            return 'None'
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text else 'None'


def benchmark_columns_to_exclude(data: Dict[str, Any], columns) -> List[str]:
    """Benchmark (ground-truth) column(s) to leave out of plot features: the recorded
    'Benchmark Column'; for older results that used a benchmark (an Adjusted Rand
    Index is present) but did not record it, columns with a typical label name."""
    columns = list(columns)
    name = data.get('Benchmark Column')
    if isinstance(name, str) and name.strip():
        return [c for c in columns if str(c) == name.strip()]
    try:
        had_benchmark = np.isfinite(float(data.get('Adjusted Rand Index')))
    except (TypeError, ValueError):
        had_benchmark = False
    if not had_benchmark:
        return []
    return [c for c in columns if str(c).strip().lower() in _LEGACY_BENCHMARK_COLUMN_NAMES]


def load_clustering_plot_inputs(
    data: Dict[str, Any],
    results_root: str,
    cache: Optional[MutableMapping[str, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Load labels, feature matrix, and profiles from saved clustering CSV exports."""
    cache_obj = _GLOBAL_CLUSTERING_INPUT_CACHE if cache is None else cache
    cache_key = _clustering_cache_key(results_root, data)
    signature = _clustering_artifact_signature(results_root, data)
    cached = cache_obj.get(cache_key) if cache_obj is not None else None
    if cached and cached.get('signature') == signature:
        inputs = cached.get('inputs')
        if isinstance(inputs, dict):
            return inputs

    storage_id = storage_id_from_row(data)
    model_dir = clustering_model_output_dir(results_root, data)
    assignments_path = assignments_csv_path(model_dir, storage_id)
    if not os.path.isfile(assignments_path):
        return None
    try:
        assignments_df = pd.read_csv(assignments_path, index_col=0)
        if 'cluster' not in assignments_df.columns:
            return None
        labels = assignments_df['cluster'].to_numpy()
        id_columns = [c for c in ASSIGNMENT_ID_COLUMNS if c in assignments_df.columns]
        row_ids = assignments_df[id_columns].reset_index(drop=True)
        feature_df = assignments_df.drop(columns=['cluster', *id_columns])
        X_raw = build_feature_matrix(
            feature_df, exclude_columns=benchmark_columns_to_exclude(data, feature_df.columns),
        )
        transformed_path = transformed_features_csv_path(model_dir, storage_id)
        feature_selection = _clustering_pipeline_field(data, 'Feature Selection')
        dimensionality_reduction = _clustering_pipeline_field(data, 'Dimensionality Reduction')
        component_method = clustering_effective_component_method(
            feature_selection, dimensionality_reduction,
        )
        if os.path.isfile(transformed_path):
            try:
                transformed_df = pd.read_csv(transformed_path, index_col=0)
                X_transformed_df = clustering_transformed_dataframe(
                    transformed_df,
                    component_method,
                )
                X_transformed = _clean_feature_matrix(X_transformed_df)
            except Exception:
                X_transformed_df = clustering_transformed_dataframe(X_raw, component_method)
                X_transformed = _clean_feature_matrix(X_transformed_df)
        else:
            # Legacy exports: assignments hold raw features only; embedding plots may
            # differ from PNGs saved during search until the pipeline is re-run.
            X_transformed_df = clustering_transformed_dataframe(X_raw, component_method)
            X_transformed = _clean_feature_matrix(X_transformed_df)
        profiles = None
        profiles_path = profiles_csv_path(model_dir, storage_id)
        if os.path.isfile(profiles_path):
            profiles = pd.read_csv(profiles_path)
        best_params = clustering_params_from_result_row(data)
        cache_id = preprocessing_cache_key(
            feature_selection,
            _clustering_pipeline_field(data, 'Scaling Method'),
            _clustering_pipeline_field(data, 'Imputation Algorithm'),
            dimensionality_reduction=dimensionality_reduction,
            X_transformed=X_transformed,
        )
        tsne_sweep_data = load_manifold_sweep(
            manifold_sweep_cache_path(results_root, cache_id, 'tsne'),
        )
        umap_sweep_data = load_manifold_sweep(
            manifold_sweep_cache_path(results_root, cache_id, 'umap'),
        )
        inputs = {
            'labels': labels,
            'X_raw': X_raw,
            'row_ids': row_ids,
            'X_transformed': X_transformed,
            'X_transformed_df': X_transformed_df,
            'feature_selection': component_method,
            'dimensionality_reduction': dimensionality_reduction,
            'profiles': profiles,
            'model_name': str(data.get('Clustering Model', '') or ''),
            'best_params': best_params,
            'storage_id': storage_id,
            'tsne_sweep': tsne_sweep_data[0] if tsne_sweep_data else None,
            'tsne_sweep_sample_idx': tsne_sweep_data[1] if tsne_sweep_data else None,
            'umap_sweep': umap_sweep_data[0] if umap_sweep_data else None,
            'umap_sweep_sample_idx': umap_sweep_data[1] if umap_sweep_data else None,
        }
        if cache_obj is not None:
            cache_obj[cache_key] = {'signature': signature, 'inputs': inputs}
        return inputs
    except Exception:
        return None


# t-SNE / UMAP projections are visualization-only: their main hyperparameter
# (perplexity / n_neighbors) reshapes point positions but never touches
# cluster labels, unlike the k/eps override above. Handled as a separate
# style-state channel so both sliders can coexist on the same plot.
_MANIFOLD_OVERRIDE_CATEGORIES = frozenset({'tsne_cluster_scatter', 'umap_cluster_scatter'})
_MANIFOLD_OVERRIDE_PARAM_NAME = {'tsne_cluster_scatter': 'perplexity', 'umap_cluster_scatter': 'n_neighbors'}
_MANIFOLD_OVERRIDE_SWEEP_KEY = {'tsne_cluster_scatter': 'tsne_sweep', 'umap_cluster_scatter': 'umap_sweep'}
_MANIFOLD_OVERRIDE_SAMPLE_IDX_KEY = {
    'tsne_cluster_scatter': 'tsne_sweep_sample_idx',
    'umap_cluster_scatter': 'umap_sweep_sample_idx',
}


def clustering_plot_supports_manifold_override(category: str) -> bool:
    return (category or '').strip().lower() in _MANIFOLD_OVERRIDE_CATEGORIES


def _manifold_override_default_value(category: str, n_samples: int) -> float:
    if category == 'tsne_cluster_scatter':
        return float(min(30, max(5, int(n_samples or 0) // 4)))
    return float(min(15, max(2, int(n_samples or 0) - 1)))


def init_clustering_manifold_override_style_state(
    style_state: dict,
    data: Optional[Dict[str, Any]],
    results_root: Optional[str],
    category: str,
) -> None:
    """Populate manifold_override_* keys when a precomputed t-SNE/UMAP sweep exists.

    No-op (no slider shown) when the search run predates this cache, or the
    dataset was too small for a sweep to be computed.
    """
    category = (category or '').strip().lower()
    if not data or not results_root or category not in _MANIFOLD_OVERRIDE_CATEGORIES:
        return
    inputs = load_clustering_plot_inputs(data, results_root)
    if inputs is None:
        return
    sweep = inputs.get(_MANIFOLD_OVERRIDE_SWEEP_KEY[category])
    if not sweep:
        return
    values = sorted(float(v) for v in sweep.keys())
    if not values:
        return
    n_samples = int(np.asarray(inputs.get('X_transformed')).shape[0])
    default_value = _manifold_override_default_value(category, n_samples)
    closest_default = min(values, key=lambda v: abs(v - default_value))
    style_state['manifold_override_name'] = _MANIFOLD_OVERRIDE_PARAM_NAME[category]
    style_state['manifold_override_values'] = values
    style_state.setdefault('manifold_override_value', closest_default)
    style_state['manifold_override_default'] = closest_default


def _manifold_override_coords(
    inputs: Dict[str, Any],
    style: Optional[dict],
    category: str,
    labels: Any = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(coords, labels_subset) from the precomputed sweep honoring ``style``, or None.

    ``labels`` are the displayed labels (k/eps override applied); default: saved labels.
    """
    category = (category or '').strip().lower()
    sweep = inputs.get(_MANIFOLD_OVERRIDE_SWEEP_KEY.get(category, ''))
    sample_idx = inputs.get(_MANIFOLD_OVERRIDE_SAMPLE_IDX_KEY.get(category, ''))
    if not sweep or sample_idx is None:
        return None
    override_value = (style or {}).get('manifold_override_value')
    if override_value is None:
        n_samples = int(np.asarray(inputs.get('X_transformed')).shape[0])
        override_value = _manifold_override_default_value(category, n_samples)
    try:
        key = min(sweep.keys(), key=lambda k: abs(k - float(override_value)))
    except (TypeError, ValueError):
        return None
    coords = sweep.get(key)
    if coords is None:
        return None
    labels_arr = _labels_array(inputs.get('labels') if labels is None else labels)
    sample_idx = np.asarray(sample_idx)
    if sample_idx.size == 0 or int(sample_idx.max()) >= labels_arr.shape[0]:
        return None
    return np.asarray(coords), labels_arr[sample_idx]


# Per-instance plots whose content depends on cluster assignments; these can
# be recomputed live for an alternate k / density parameter. Diagnostic
# sweep plots (elbow, CH/DB, k-distance, density dependence, ...) already
# show every value on one curve and are not part of this set.
_OVERRIDABLE_LABEL_CATEGORIES = frozenset({
    'pca_cluster_scatter',
    'original_features_scatter',
    'tsne_cluster_scatter',
    'umap_cluster_scatter',
    'density_roles_scatter',
    'cluster_sizes',
    'silhouette_hist',
    'silhouette_knife',
    'cluster_profile_heatmap',
    'sample_clustered_heatmap',
    'parallel_coordinates',
    'feature_boxplot',
    'feature_violin',
    'volcano_plot',
})


def clustering_plot_supports_param_override(category: str, model_name: str) -> bool:
    """True when ``category`` can be recomputed live for an alternate k/parameter."""
    cat = (category or '').strip().lower()
    if cat not in _OVERRIDABLE_LABEL_CATEGORIES:
        return False
    name = (model_name or '').strip()
    return name in _PARTITION_K_PARAM or name in _DENSITY_PARAM_FOR_MODEL


def clustering_override_param_name(model_name: str) -> str:
    """Pipeline hyperparameter name a k/parameter override slider controls."""
    name = (model_name or '').strip()
    if name in _PARTITION_K_PARAM:
        return _PARTITION_K_PARAM[name]
    return _DENSITY_PARAM_FOR_MODEL.get(name, '')


def clustering_override_param_bounds(
    model_name: str,
    n_samples: int,
    best_params: Optional[Dict[str, Any]],
) -> Tuple[float, float, float, bool]:
    """(lo, hi, default_value, is_float) for a model's override slider."""
    name = (model_name or '').strip()
    if name in _PARTITION_K_PARAM:
        chosen_k = selected_partition_k_value(best_params)
        rng = default_k_sweep_range(name, max(3, int(n_samples or 3)), chosen_k)
        default_value = chosen_k if chosen_k is not None else min(rng)
        return float(min(rng)), float(max(rng)), float(default_value), False
    if name == 'DBSCAN':
        eps = extract_float_param(best_params, 'eps', default=0.5) or 0.5
        return max(0.01, eps * 0.2), eps * 3.0 + 0.01, eps, True
    if name == 'OPTICS':
        xi = extract_float_param(best_params, 'xi', default=0.05) or 0.05
        return 0.01, 0.5, xi, True
    if name == 'HDBSCAN':
        mcs = extract_float_param(best_params, 'min_cluster_size', default=5.0) or 5.0
        # A small multiple of the winning value is often still far below the
        # size of the dataset's smallest natural cluster, showing no visible
        # effect at all, so scale the ceiling with dataset size too.
        hi = max(30.0, float(n_samples or 0) / 5.0, mcs * 3.0)
        return 2.0, hi, mcs, False
    return 0.0, 0.0, 0.0, False


def refit_clustering_labels_for_override(
    X_transformed,
    model_name: str,
    best_params: Optional[Dict[str, Any]],
    override_value: Any,
) -> Optional[np.ndarray]:
    """Refit only the clustering step at an alternate k/parameter.

    ``X_transformed`` has already gone through impute, scale, FS and DR, so this is a cheap
    in-memory refit. OPTICS and Spectral Clustering reuse the same
    graph/affinity-matrix fast paths as the search loop.
    """
    param_name = clustering_override_param_name(model_name)
    if not param_name or override_value is None:
        return None
    best_params = best_params or {}
    X_arr = _as_2d_array(X_transformed)
    try:
        if model_name == 'OPTICS':
            min_samples = extract_min_samples_from_params(best_params, default=5)
            metric = extract_str_param(best_params, 'metric', default='euclidean') or 'euclidean'
            min_cluster_size = extract_float_param(best_params, 'min_cluster_size', default=None)
            graph = build_optics_graph(X_arr, min_samples, metric)
            return optics_labels_from_graph(
                graph, xi=float(override_value), min_cluster_size=min_cluster_size,
            )
        if model_name == 'Spectral Clustering':
            affinity = extract_str_param(best_params, 'affinity', default='rbf') or 'rbf'
            gamma = extract_float_param(best_params, 'gamma', default=1.0)
            n_neighbors = int(extract_float_param(best_params, 'n_neighbors', default=10) or 10)
            mat = spectral_affinity_matrix(X_arr, affinity=affinity, gamma=gamma, n_neighbors=n_neighbors)
            return spectral_labels_from_affinity(
                mat, int(round(float(override_value))), random_state=DEFAULT_RANDOM_STATE,
            )
    except Exception:
        return None

    try:
        from clustering_estimator import build_clustering_estimator
    except ImportError:
        from .clustering_estimator import build_clustering_estimator
    fixed_kwargs = _fixed_kwargs_for_model(model_name, best_params)
    fixed_kwargs.pop(param_name, None)
    value: Any = (
        int(round(float(override_value)))
        if model_name in _PARTITION_K_PARAM or model_name == 'HDBSCAN'
        else float(override_value)
    )
    try:
        est = build_clustering_estimator(
            model_name,
            random_state=DEFAULT_RANDOM_STATE,
            **{param_name: value},
            **fixed_kwargs,
        )
        return np.asarray(est.fit_predict(X_arr))
    except Exception:
        return None


def distinct_override_param_values(
    X_transformed,
    model_name: str,
    best_params: Optional[Dict[str, Any]],
    lo: float,
    hi: float,
    is_float: bool,
    *,
    n_probe: int = 40,
) -> List[float]:
    """
    Probe the override range and collapse consecutive values that give the
    same clustering, so a slider only stops where the result changes. Cluster
    count (k / n_components) always changes it, so every value stays a stop.
    """
    if model_name in _PARTITION_K_PARAM:
        return [float(v) for v in range(int(lo), int(hi) + 1)]
    if hi <= lo:
        return [float(lo)]
    if is_float:
        raw: List[Any] = [float(v) for v in np.linspace(lo, hi, n_probe)]
    else:
        span = int(hi) - int(lo) + 1
        if span <= n_probe:
            raw = list(range(int(lo), int(hi) + 1))
        else:
            # A pure linear spread over a wide range (e.g. HDBSCAN's
            # min_cluster_size, which can run into the hundreds for a large
            # dataset) skips right over small, commonly-used values like 15
            # (its step here would be (hi-lo)/n_probe, easily >10). Step by 1
            # up to 30, by 5 up to 100, then coarser beyond that instead, so
            # the low end (where the interesting behavior concentrates, and
            # where documented reference values usually live) stays fully
            # covered regardless of how large the dataset is.
            raw = []
            v = int(lo)
            hi_i = int(hi)
            coarse_step = max(5, (hi_i - 100) // 10) if hi_i > 100 else 5
            while v <= hi_i:
                raw.append(v)
                if v < 30:
                    v += 1
                elif v < 100:
                    v += 5
                else:
                    v += coarse_step
            if raw[-1] != hi_i:
                raw.append(hi_i)

    X_arr = _as_2d_array(X_transformed)
    best_params = best_params or {}
    labels_fn = None
    try:
        if model_name == 'Spectral Clustering':
            affinity = extract_str_param(best_params, 'affinity', default='rbf') or 'rbf'
            gamma = extract_float_param(best_params, 'gamma', default=1.0)
            n_neighbors = int(extract_float_param(best_params, 'n_neighbors', default=10) or 10)
            mat = spectral_affinity_matrix(X_arr, affinity=affinity, gamma=gamma, n_neighbors=n_neighbors)
            labels_fn = lambda v: spectral_labels_from_affinity(
                mat, int(round(float(v))), random_state=DEFAULT_RANDOM_STATE,
            )
        elif model_name == 'OPTICS':
            min_samples = extract_min_samples_from_params(best_params, default=5)
            metric = extract_str_param(best_params, 'metric', default='euclidean') or 'euclidean'
            min_cluster_size = extract_float_param(best_params, 'min_cluster_size', default=None)
            graph = build_optics_graph(X_arr, min_samples, metric)
            labels_fn = lambda v: optics_labels_from_graph(
                graph, xi=float(v), min_cluster_size=min_cluster_size,
            )
    except Exception:
        labels_fn = None
    if labels_fn is None:
        labels_fn = lambda v: refit_clustering_labels_for_override(
            X_transformed, model_name, best_params, v,
        )

    # Below this, every probed value stays individually selectable even if it
    # happens to produce the same clustering as its neighbor: this is the
    # dense, most-explored region (e.g. HDBSCAN's min_cluster_size 2-29),
    # where commonly-cited reference values (like the official HDBSCAN docs'
    # min_cluster_size=15 example) need to stay reachable on the slider, not
    # get silently collapsed into whichever neighbor was probed first.
    always_keep_below = 30 if not is_float else None

    distinct: List[float] = []
    prev_labels = None
    for value in raw:
        try:
            labels = labels_fn(value)
        except Exception:
            labels = None
        if labels is None:
            continue
        if model_name in _DENSITY_PARAM_FOR_MODEL and is_degenerate_density_labels(labels, X_arr.shape[0]):
            # Skip mostly-noise / too-many-tiny-clusters results: they are
            # not a useful stop for a "browse the result" slider.
            continue
        is_fine_zone = always_keep_below is not None and value < always_keep_below
        if is_fine_zone or prev_labels is None or not np.array_equal(labels, prev_labels):
            distinct.append(float(value))
            prev_labels = labels
    return distinct or [float(lo)]


def _override_labels_for_style(
    inputs: Dict[str, Any],
    style: Optional[dict],
) -> Optional[np.ndarray]:
    """Alternate labels for ``style['override_param_value']``, or None to use the saved ones."""
    if not style:
        return None
    override_value = style.get('override_param_value')
    if override_value is None:
        return None
    model_name = str(inputs.get('model_name') or '')
    best_params = inputs.get('best_params') or {}
    if model_name in _PARTITION_K_PARAM:
        current = selected_partition_k_value(best_params)
    else:
        current = extract_float_param(best_params, _DENSITY_PARAM_FOR_MODEL.get(model_name, ''))
    try:
        if current is not None and float(override_value) == float(current):
            return None
    except (TypeError, ValueError):
        pass
    return refit_clustering_labels_for_override(
        inputs.get('X_transformed'), model_name, best_params, override_value,
    )


def clustering_effective_labels_for_style(
    inputs: Dict[str, Any],
    style: Optional[dict],
) -> np.ndarray:
    """Labels currently displayed for this style state: base, or k/eps/xi-overridden.

    Lets an "export what's on screen" action stay correct without duplicating
    the override-refit logic that already drives the live plot redraw.
    """
    override_labels = _override_labels_for_style(inputs, style)
    if override_labels is not None:
        return override_labels
    return _labels_array(inputs.get('labels'))


def init_clustering_param_override_style_state(
    style_state: dict,
    data: Optional[Dict[str, Any]],
    results_root: Optional[str],
    category: str,
) -> None:
    """Populate override_param_* keys for plots that can be recomputed at an alternate k/parameter."""
    category = (category or '').strip().lower()
    if not data or not results_root or category not in _OVERRIDABLE_LABEL_CATEGORIES:
        return
    inputs = load_clustering_plot_inputs(data, results_root)
    if inputs is None:
        return
    model_name = str(inputs.get('model_name') or '')
    if not clustering_plot_supports_param_override(category, model_name):
        return
    best_params = inputs.get('best_params') or {}
    X_transformed = inputs.get('X_transformed')
    n_samples = int(np.asarray(X_transformed).shape[0]) if X_transformed is not None else 0
    lo, hi, default_value, is_float = clustering_override_param_bounds(model_name, n_samples, best_params)
    if hi <= lo:
        return
    values = distinct_override_param_values(X_transformed, model_name, best_params, lo, hi, is_float)
    if not any(abs(v - default_value) < 1e-9 for v in values):
        values.append(float(default_value))
        values.sort()
    style_state['override_param_name'] = clustering_override_param_name(model_name)
    style_state['override_param_is_float'] = is_float
    style_state['override_param_is_k'] = model_name in _PARTITION_K_PARAM
    style_state['override_param_values'] = values
    style_state.setdefault('override_param_value', default_value)
    style_state['override_param_default'] = default_value


# Compare dialog shares one style across pipelines. These keys must not ride
# along: pipeline 0's k/eps (or manifold default) would refit every panel.
_COMPARE_STYLE_OVERRIDE_KEYS = (
    'override_param_name',
    'override_param_values',
    'override_param_value',
    'override_param_default',
    'override_param_is_float',
    'override_param_is_k',
    'manifold_override_name',
    'manifold_override_values',
    'manifold_override_value',
    'manifold_override_default',
    'manifold_override_is_float',
)


def strip_clustering_compare_param_overrides(style: Optional[dict]) -> dict:
    """Drop k/eps and manifold override keys from a shared Compare style dict."""
    out = dict(style or {})
    for key in _COMPARE_STYLE_OVERRIDE_KEYS:
        out.pop(key, None)
    return out


def _draw_clustering_plot_on_figure(
    fig,
    category: str,
    *,
    labels,
    X_transformed,
    profiles: Optional[pd.DataFrame] = None,
    X_features: Optional[pd.DataFrame] = None,
    X_transformed_df: Optional[pd.DataFrame] = None,
    model_name: str = '',
    title_base: str = 'Clustering',
    min_samples: int = 5,
    best_params: Optional[Dict[str, Any]] = None,
    feature_selection: str = '',
    style: Optional[dict] = None,
    manifold_coords: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> bool:
    """Render one clustering diagnostic plot directly on a matplotlib figure."""
    from shared.gui.gui_theme import apply_matplotlib_figure_theme
    apply_matplotlib_figure_theme(fig)
    category = (category or '').strip().lower()
    resolved = resolve_plot_style(style)
    font_size = resolved['font_size']
    legend_position = resolved['legend_position']
    X_arr = _clean_feature_matrix(X_transformed)
    labels_arr = _labels_array(labels)
    params = best_params or {}

    if category == 'original_features_scatter':
        # Clustering was performed on X_transformed (selected features, after
        # scaling) -- plot that, with its real column names, so labels match
        # what the model actually partitioned. Only fall back to true raw
        # X_features when Dimensionality Reduction was used: DR produces
        # synthetic axes with no "selected original feature" to show here
        # (that combo's own space is the separate "Cluster Visualization"
        # tab), so this stays a labelled reference view with its caption.
        used_for_clustering = clustering_component_space_kind(feature_selection) == 'features'
        plot_matrix = (
            _clustering_plot_transformed_matrix(X_transformed_df, X_transformed)
            if used_for_clustering
            else (X_features if X_features is not None else X_transformed)
        )
        plot_feature_selection = feature_selection if used_for_clustering else ''
        try:
            x_idx = int((style or {}).get('component_x_idx', 0))
            y_idx = int((style or {}).get('component_y_idx', 1))
            x_vals, y_vals, x_label, y_label, _direct = clustering_component_scatter_coords(
                plot_matrix,
                plot_feature_selection,
                x_idx=x_idx,
                y_idx=y_idx,
            )
        except (ValueError, TypeError):
            return False
        ax = fig.add_subplot(111)
        handles = _scatter_clusters(ax, x_vals, y_vals, labels_arr, resolved)
        _apply_full_scatter_view(ax, x_vals, y_vals)
        title_suffix = 'Selected features (scaled)' if used_for_clustering else 'Original features'
        ax.set_title(f'{title_base} — {title_suffix}', fontsize=font_size + 1)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if not used_for_clustering:
            _draw_visualization_only_caption(fig, _clustering_space_label(feature_selection), font_size)
        caption_bottom = 0.0 if used_for_clustering else 0.12
        if not handles and resolved.get('solo_cluster'):
            _draw_solo_cluster_empty_ax(ax, resolved, font_size)
        elif handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size, title='clusters')
            _tight_with_legend(
                fig, outside, bottom=caption_bottom,
                legend_position=legend_position, legend_handles_count=len(handles),
            )
        else:
            apply_clustering_axis_style(ax, font_size)
            if caption_bottom:
                fig.subplots_adjust(bottom=caption_bottom)
            else:
                fig.tight_layout()
        return True

    if category == 'pca_cluster_scatter':
        kind = clustering_component_space_kind(feature_selection)
        if kind == 'features':
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'No dimensionality reduction was applied for this pipeline.\n'
                'See "Feature Space" for its feature-space scatter.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        matrix = _clustering_plot_transformed_matrix(X_transformed_df, X_transformed)
        try:
            x_idx = int((style or {}).get('component_x_idx', 0))
            y_idx = int((style or {}).get('component_y_idx', 1))
            x_vals, y_vals, x_label, y_label, _direct_space = clustering_component_scatter_coords(
                matrix,
                feature_selection,
                x_idx=x_idx,
                y_idx=y_idx,
            )
        except (ValueError, TypeError):
            return False
        ax = fig.add_subplot(111)
        handles = _scatter_clusters(ax, x_vals, y_vals, labels_arr, resolved)
        _apply_full_scatter_view(ax, x_vals, y_vals)
        space_title = {
            'pca': 'PCA components',
            'ica': 'ICA components',
            'kpca': 'KernelPCA components',
        }.get(kind, 'DR components')
        ax.set_title(f'{title_base} — {space_title}', fontsize=font_size + 1)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if not handles and resolved.get('solo_cluster'):
            _draw_solo_cluster_empty_ax(ax, resolved, font_size)
        elif handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size, title='clusters')
            _tight_with_legend(fig, outside, legend_position=legend_position, legend_handles_count=len(handles))
        else:
            apply_clustering_axis_style(ax, font_size)
            fig.tight_layout()
        return True

    if category == 'tsne_cluster_scatter':
        if manifold_coords is not None:
            coords, labels_use = manifold_coords
        else:
            if X_arr.shape[0] < 5:
                return False
            idx = _subsample_indices(X_arr.shape[0], _MAX_MANIFOLD_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
            X_use = X_arr[idx]
            labels_use = labels_arr[idx]
            coords = _fit_tsne_embedding(X_use, DEFAULT_RANDOM_STATE)
            if coords is None:
                return False
        ax = fig.add_subplot(111)
        handles = _scatter_clusters(ax, coords[:, 0], coords[:, 1], labels_use, resolved)
        _apply_full_scatter_view(ax, coords[:, 0], coords[:, 1])
        ax.set_title(f'{title_base} — t-SNE', fontsize=font_size + 1)
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        _draw_visualization_only_caption(fig, _clustering_space_label(feature_selection), font_size)
        if not handles and resolved.get('solo_cluster'):
            _draw_solo_cluster_empty_ax(ax, resolved, font_size)
        elif handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size, title='clusters')
            _tight_with_legend(
                fig, outside, bottom=0.12,
                legend_position=legend_position, legend_handles_count=len(handles),
            )
        else:
            apply_clustering_axis_style(ax, font_size)
            fig.tight_layout()
            fig.subplots_adjust(bottom=0.12)
        return True

    if category == 'umap_cluster_scatter':
        if manifold_coords is not None:
            coords, labels_use = manifold_coords
        else:
            if X_arr.shape[0] < 5:
                return False
            if not _umap_available():
                return _draw_umap_unavailable_message(fig, title_base, font_size)
            idx = _subsample_indices(X_arr.shape[0], _MAX_MANIFOLD_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
            X_use = X_arr[idx]
            labels_use = labels_arr[idx]
            try:
                coords = _umap_embedding(X_use, DEFAULT_RANDOM_STATE)
            except Exception:
                coords = None
            if coords is None:
                return _draw_umap_unavailable_message(fig, title_base, font_size)
        ax = fig.add_subplot(111)
        handles = _scatter_clusters(ax, coords[:, 0], coords[:, 1], labels_use, resolved)
        _apply_full_scatter_view(ax, coords[:, 0], coords[:, 1])
        ax.set_title(f'{title_base} — UMAP', fontsize=font_size + 1)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        _draw_visualization_only_caption(fig, _clustering_space_label(feature_selection), font_size)
        if not handles and resolved.get('solo_cluster'):
            _draw_solo_cluster_empty_ax(ax, resolved, font_size)
        elif handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size, title='clusters')
            _tight_with_legend(
                fig, outside, bottom=0.12,
                legend_position=legend_position, legend_handles_count=len(handles),
            )
        else:
            apply_clustering_axis_style(ax, font_size)
            fig.tight_layout()
            fig.subplots_adjust(bottom=0.12)
        return True

    if category == 'elbow_plot':
        if model_name not in _PARTITION_MODELS:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Elbow plot is available for partition-based models only\n'
                '(K-Means, GMM, Agglomerative, Genie, Spectral, Birch).',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        if X_arr.shape[0] < 3:
            return False
        chosen_k = selected_partition_k(params)
        bundle = partition_model_scores_vs_k(X_arr, model_name, params)
        ks, inertias = bundle['ks'], bundle['scores']['inertia']
        if len(ks) < 2:
            return False
        ax = fig.add_subplot(111)
        ax.plot(
            ks, inertias, marker='o',
            color=resolved['plot_color'], linewidth=2,
        )
        if resolved['log_scale'] and np.all(np.asarray(inertias, dtype=float) > 0):
            ax.set_yscale('log')
        highlight = _highlight_selected_k_point(ax, ks, inertias, chosen_k)
        ax.set_title(f'{title_base} — Elbow', fontsize=font_size + 1)
        ax.set_xlabel('Number of clusters (k)')
        ax.set_ylabel('Inertia (within-cluster SSE)')
        _apply_selected_k_legend(fig, ax, highlight, legend_position, font_size)
        return True

    if category == 'calinski_harabasz_plot':
        if model_name not in _PARTITION_MODELS:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Calinski–Harabasz plot is available for partition-based models only\n'
                '(K-Means, GMM, Agglomerative, Genie, Spectral, Birch).',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        if X_arr.shape[0] < 3:
            return False
        chosen_k = selected_partition_k(params)
        bundle = partition_model_scores_vs_k(X_arr, model_name, params)
        ks, scores = bundle['ks'], bundle['scores']['calinski_harabasz']
        if len(ks) < 2:
            return False
        ax = fig.add_subplot(111)
        ax.plot(
            ks, scores, marker='o',
            color=resolved['plot_color'], linewidth=2,
        )
        highlight = _highlight_selected_k_point(ax, ks, scores, chosen_k)
        ax.set_title(f'{title_base} — Calinski–Harabasz', fontsize=font_size + 1)
        ax.set_xlabel('Number of clusters (k)')
        ax.set_ylabel('Calinski–Harabasz Index')
        _apply_selected_k_legend(fig, ax, highlight, legend_position, font_size)
        return True

    if category == 'davies_bouldin_plot':
        if model_name not in _PARTITION_MODELS:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Davies–Bouldin plot is available for partition-based models only\n'
                '(K-Means, GMM, Agglomerative, Genie, Spectral, Birch).',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        if X_arr.shape[0] < 3:
            return False
        chosen_k = selected_partition_k(params)
        bundle = partition_model_scores_vs_k(X_arr, model_name, params)
        ks, scores = bundle['ks'], bundle['scores']['davies_bouldin']
        if len(ks) < 2:
            return False
        ax = fig.add_subplot(111)
        ax.plot(
            ks, scores, marker='o',
            color=resolved['plot_color'], linewidth=2,
        )
        highlight = _highlight_selected_k_point(ax, ks, scores, chosen_k)
        ax.set_title(f'{title_base} — Davies–Bouldin', fontsize=font_size + 1)
        ax.set_xlabel('Number of clusters (k)')
        ax.set_ylabel('Davies–Bouldin Index')
        _apply_selected_k_legend(fig, ax, highlight, legend_position, font_size)
        return True

    if category == 'gmm_bic_aic_plot':
        if model_name != 'Gaussian Mixture Model':
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'GMM BIC / AIC plot is available for Gaussian Mixture Model pipelines only.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        if X_arr.shape[0] < 3:
            return False
        cov = extract_str_param(params, 'covariance_type', default='full') or 'full'
        chosen_k = selected_partition_k(params)
        k_values = default_k_sweep_range('Gaussian Mixture Model', X_arr.shape[0], chosen_k)
        curves = gmm_information_scores_vs_k(X_arr, covariance_type=cov, k_values=k_values)
        ks = curves.get('ks') or []
        if len(ks) < 2:
            return False
        ax = fig.add_subplot(111)
        bic_line, = ax.plot(
            ks, curves['bic'], marker='o',
            color=resolved['plot_color'], linewidth=2, label='BIC',
        )
        aic_line, = ax.plot(
            ks, curves['aic'], marker='s',
            color=resolved['mean_line_color'], linewidth=2, linestyle='--', label='AIC',
        )
        # Match Elbow: red circle at selected k (on both curves; one legend entry).
        highlight = _highlight_selected_k_point(ax, ks, curves['bic'], chosen_k)
        _highlight_selected_k_point(
            ax, ks, curves['aic'], chosen_k, with_label=False,
        )
        ax.set_title(
            f'{title_base} — BIC / AIC (cov={cov})',
            fontsize=font_size + 1,
        )
        ax.set_xlabel('Number of components (k)')
        ax.set_ylabel('Information criterion')
        ax.grid(True, alpha=0.3)
        handles = [bic_line, aic_line]
        if highlight is not None:
            handles.append(highlight)
        outside = apply_clustering_legend(ax, handles, legend_position, font_size)
        _tight_with_legend(fig, outside, legend_position=legend_position, legend_handles_count=len(handles))
        return True

    if category == 'dendrogram_plot':
        if model_name not in _HIERARCHICAL_DENDROGRAM_MODELS:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Dendrogram is available for Agglomerative Clustering pipelines only.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        if X_arr.shape[0] < 3:
            return False
        from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram

        linkage_method = extract_str_param(params, 'linkage', default='ward') or 'ward'
        bundle = agglomerative_linkage_matrix(X_arr, linkage_method=linkage_method)
        if bundle is None:
            return False
        Z = bundle['Z']
        n_used = int(bundle['n_used'])
        chosen_k = selected_partition_k(params)
        threshold = dendrogram_color_threshold(Z, chosen_k)
        ax = fig.add_subplot(111)
        truncate_p = min(_DENDROGRAM_TRUNCATE_P, max(2, n_used - 1))
        dendro_kwargs = {
            'ax': ax,
            'truncate_mode': 'lastp',
            'p': truncate_p,
            'leaf_rotation': 90.0,
            'leaf_font_size': max(5, font_size - 1),
            'above_threshold_color': '#b2bec3',
        }
        if threshold is not None and np.isfinite(threshold):
            dendro_kwargs['color_threshold'] = float(threshold)
        scipy_dendrogram(Z, **dendro_kwargs)
        # Prefer user plot colour for the cut line.
        if threshold is not None and np.isfinite(threshold):
            ax.axhline(
                threshold,
                color=resolved['plot_color'],
                linestyle='--',
                linewidth=1.4,
                label=f'Cut for k={chosen_k}',
            )
            ax.legend(fontsize=max(9, font_size + 1), loc='upper right')
        title = f'{title_base} — Dendrogram ({bundle["method"]})'
        if bundle.get('subsampled'):
            title = f'{title} (n={n_used})'
        ax.set_title(title, fontsize=font_size + 1)
        ax.set_xlabel('Merged clusters (truncated tree)')
        ax.set_ylabel('Linkage distance')
        apply_clustering_axis_style(ax, font_size, x_rotation=90)
        fig.tight_layout()
        return True

    if category == 'kdistance_graph':
        if model_name not in _DENSITY_MODELS:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'k-Distance graph is available for density-based models only\n'
                '(DBSCAN, OPTICS, HDBSCAN).',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        k = max(2, int(min_samples))
        if model_name == 'HDBSCAN' and extract_min_samples_from_params(params, default=None) is None:
            # HDBSCAN resolves min_samples=None to min_cluster_size.
            min_cluster_size = extract_float_param(params, 'min_cluster_size')
            if min_cluster_size is not None and np.isfinite(min_cluster_size):
                k = max(2, int(min_cluster_size))
        if X_arr.shape[0] < k + 1:
            return False
        nn = NearestNeighbors(n_neighbors=k)
        nn.fit(X_arr)
        distances, _ = nn.kneighbors(X_arr)
        order = np.argsort(distances[:, -1], kind='stable')
        k_distances = distances[order, -1]
        ax = fig.add_subplot(111)
        x_pos = np.arange(len(k_distances))
        is_noise = (
            labels_arr[order] < 0 if labels_arr.size == order.size
            else np.zeros(order.size, dtype=bool)
        )
        handles = []
        if is_noise.any():
            from matplotlib.collections import LineCollection
            from matplotlib.lines import Line2D

            # Each segment takes the colour of the point it leads to.
            points = np.column_stack([x_pos, k_distances])
            segments = np.stack([points[:-1], points[1:]], axis=1)
            seg_colors = np.where(is_noise[1:], _NOISE_CLUSTER_COLOR, resolved['plot_color'])
            ax.add_collection(LineCollection(
                segments, colors=list(seg_colors), linewidths=_KDISTANCE_LINEWIDTH,
                capstyle='round', joinstyle='round',
            ))
            ax.autoscale_view()
            n_noise = int(is_noise.sum())
            handles.append(Line2D(
                [], [], color=resolved['plot_color'], linewidth=_KDISTANCE_LINEWIDTH,
                label=f'Clustered points ({is_noise.size - n_noise})',
            ))
            handles.append(Line2D(
                [], [], color=_NOISE_CLUSTER_COLOR, linewidth=_KDISTANCE_LINEWIDTH,
                label=f'Noise points ({n_noise})',
            ))
        else:
            ax.plot(x_pos, k_distances, color=resolved['plot_color'], linewidth=_KDISTANCE_LINEWIDTH)
        eps_used = extract_float_param(params, 'eps') if model_name == 'DBSCAN' else None
        if eps_used is not None and np.isfinite(eps_used):
            handles.append(ax.axhline(
                eps_used, color=_SELECTED_K_MARKER_COLOR, linestyle='--', linewidth=1.4,
                label=f'Selected eps={eps_used:g}',
            ))
        if model_name == 'HDBSCAN':
            ax.set_title(f'{title_base} — core distance (min_samples={k})', fontsize=font_size + 1)
            ax.set_ylabel(f'Core distance ({k}-NN)')
        else:
            ax.set_title(f'{title_base} — k-distance (k={k})', fontsize=font_size + 1)
            ax.set_ylabel(f'{k}-NN distance')
        ax.set_xlabel('Points sorted by distance')
        ax.grid(True, alpha=0.3)
        if handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size)
            _tight_with_legend(fig, outside, legend_position=legend_position, legend_handles_count=len(handles))
        else:
            apply_clustering_axis_style(ax, font_size)
            fig.tight_layout()
        return True

    if category == 'density_param_dependence':
        if model_name not in _DENSITY_MODELS:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Density parameter plot is available for density-based models only\n'
                '(DBSCAN, OPTICS, HDBSCAN).',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        param_name = _DENSITY_PARAM_FOR_MODEL.get(model_name, '')
        used_value = extract_float_param(params, param_name) if param_name else None
        if used_value is not None and not np.isfinite(used_value):
            used_value = None
        curves = density_param_scores(X_arr, model_name, params, selected_value=used_value)
        values = curves.get('values') or []
        if len(values) < 2:
            return False
        ax = fig.add_subplot(111)
        sil_line, = ax.plot(
            values, curves['silhouette'], marker='o',
            color=resolved['plot_color'], linewidth=2, label='Silhouette Score',
        )
        noise_line, = ax.plot(
            values, curves['noise_fraction'], marker='s',
            color=_NOISE_FRACTION_LINE_COLOR, linewidth=2, linestyle='--', label='Noise fraction',
        )
        handles = [sil_line, noise_line]
        selected = curves.get('selected')
        if selected is not None:
            # Evaluated at the selected value itself (may lie outside the sweep).
            label = f'Selected {curves["param"]}={selected["value"]:g}'
            if np.isfinite(selected['silhouette']):
                handles.append(ax.scatter(
                    [selected['value']], [selected['silhouette']],
                    marker='o', s=90, color=_SELECTED_K_MARKER_COLOR,
                    edgecolors='white', linewidths=1.0, zorder=5,
                    label=label,
                ))
            else:
                handles.append(ax.axvline(
                    selected['value'], color=_SELECTED_K_MARKER_COLOR,
                    linestyle=':', linewidth=1.5, label=f'{label} (silhouette undefined)',
                ))
        ax.set_title(f'{title_base} — {curves["param"]} dependence', fontsize=font_size + 1)
        ax.set_xlabel(curves['param'])
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3)
        outside = apply_clustering_legend(ax, handles, legend_position, font_size)
        _tight_with_legend(fig, outside, legend_position=legend_position, legend_handles_count=len(handles))
        return True

    if category == 'density_roles_scatter':
        if model_name not in _DENSITY_MODELS:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Core / Border / Noise plot is available for density-based models only\n'
                '(DBSCAN, OPTICS, HDBSCAN).',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        if X_arr.shape[0] < 2 or X_arr.shape[1] < 1:
            return False
        roles = compute_density_role_labels(X_arr, labels_arr, model_name, params)
        # Drawn in the space the model clustered: features, or DR components.
        try:
            x_vals, y_vals, x_label, y_label, _direct_space = clustering_component_scatter_coords(
                _clustering_plot_transformed_matrix(X_transformed_df, X_transformed),
                feature_selection,
                x_idx=int((style or {}).get('component_x_idx', 0)),
                y_idx=int((style or {}).get('component_y_idx', 1)),
            )
        except (ValueError, TypeError):
            return False
        ax = fig.add_subplot(111)
        handles = _scatter_density_roles(ax, x_vals, y_vals, roles, resolved)
        _apply_full_scatter_view(ax, x_vals, y_vals)
        ax.set_title(f'{title_base} — Core / Border / Noise', fontsize=font_size + 1)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if not handles and resolved.get('solo_cluster'):
            _draw_solo_cluster_empty_ax(ax, resolved, font_size)
        elif handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size, title='roles')
            _tight_with_legend(fig, outside, legend_position=legend_position, legend_handles_count=len(handles))
        else:
            apply_clustering_axis_style(ax, font_size)
            fig.tight_layout()
        return True

    if category == 'hdbscan_condensed_tree':
        if model_name != 'HDBSCAN':
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Condensed tree is available for HDBSCAN pipelines only.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        try:
            result = hdbscan_condensed_tree(X_arr, params)
        except Exception:
            result = None
        if result is None:
            return False
        tree, node_labels = result
        ids = _sorted_cluster_ids(labels_arr)
        index_of = {cid: i for i, cid in enumerate(ids)}
        palette = [
            _resolve_cluster_color(resolved, node_labels.get(int(node), -1), index_of.get(node_labels.get(int(node)), 0))
            for node in tree._select_clusters()
        ]
        ax = fig.add_subplot(111)
        tree.plot(
            axis=ax, select_clusters=True, selection_palette=palette,
            cmap=_CONDENSED_TREE_CMAP, colorbar=False,
        )
        widths = tree.get_plot_data()['bar_widths']
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        mappable = ScalarMappable(cmap=_CONDENSED_TREE_CMAP, norm=Normalize(0, max(widths) if len(widths) else 1))
        cbar = fig.colorbar(mappable, ax=ax)
        cbar.set_label('Number of points', fontsize=font_size)
        cbar.ax.tick_params(labelsize=max(5, font_size - 1))
        from matplotlib.lines import Line2D

        handles = [
            Line2D([], [], marker='o', linestyle='', markerfacecolor='none', markeredgewidth=2,
                   markersize=10, color=color, label=cluster_label(node_labels.get(int(node), -1)))
            for node, color in zip(tree._select_clusters(), palette)
            if int(node) in node_labels
        ]
        ax.set_title(f'{title_base} — HDBSCAN condensed tree', fontsize=font_size + 1)
        ax.set_ylabel('λ = 1 / distance')
        ax.set_xticks([])
        if handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size, title='clusters')
            _tight_with_legend(fig, outside, legend_position=legend_position, legend_handles_count=len(handles))
        else:
            apply_clustering_axis_style(ax, font_size)
            fig.tight_layout()
        return True

    if category == 'optics_reachability':
        if model_name != 'OPTICS':
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'OPTICS reachability plot is available for OPTICS pipelines only.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        series = optics_reachability_series(X_arr, labels_arr, params)
        if series is None:
            return False
        ax = fig.add_subplot(111)
        x_vals = series['x']
        reach = series['reachability']
        labels_ordered = series.get('labels_ordered')
        if labels_ordered is not None and len(labels_ordered) == len(reach):
            for index, cluster_id in enumerate(_sorted_cluster_ids(labels_ordered)):
                mask = labels_ordered == cluster_id
                if not np.any(mask):
                    continue
                ax.scatter(
                    x_vals[mask],
                    reach[mask],
                    c=_resolve_cluster_color(resolved, cluster_id, index),
                    s=8,
                    alpha=0.7,
                    edgecolors='none',
                    label=cluster_label(cluster_id),
                    zorder=2,
                )
        else:
            ax.scatter(
                x_vals, reach,
                color=resolved['plot_color'], s=8, alpha=0.7, edgecolors='none',
            )
        title = f'{title_base} — OPTICS reachability'
        if series.get('subsampled'):
            title = f'{title} (n={series.get("n_used")})'
        ax.set_title(title, fontsize=font_size + 1)
        ax.set_xlabel('Points in OPTICS order')
        ax.set_ylabel('Reachability distance')
        ax.grid(True, alpha=0.3)
        apply_clustering_axis_style(ax, font_size)
        fig.tight_layout()
        return True

    if category == 'cluster_sizes':
        all_ids = _sorted_cluster_ids(labels_arr)
        counts_map = dict(zip(*np.unique(labels_arr, return_counts=True)))
        draw_ids = _solo_draw_cluster_ids(labels_arr, resolved)
        if not draw_ids:
            ax = fig.add_subplot(111)
            solo_name = str(resolved.get('solo_cluster_name') or 'selected cluster')
            ax.text(
                0.5, 0.5, f'No data for {solo_name}.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        names = [cluster_label(u) for u in all_ids]
        heights = [counts_map.get(u, 0) for u in all_ids]
        bar_colors = [
            _resolve_cluster_color(resolved, u, i) if u in draw_ids else '#00000000'
            for i, u in enumerate(all_ids)
        ]
        alphas = [0.85 if u in draw_ids else 0.0 for u in all_ids]
        pie_ids = list(draw_ids) if resolved.get('solo_cluster') else list(all_ids)
        show_pie = 1 < len(pie_ids) <= 12
        if show_pie:
            axes = fig.subplots(2, 1, gridspec_kw={'height_ratios': [1.15, 1.0]})
            ax_bar, ax_pie = axes[0], axes[1]
        else:
            ax_bar = fig.add_subplot(111)
            ax_pie = None
        x_pos = np.arange(len(all_ids))
        bars = ax_bar.bar(x_pos, heights, color=bar_colors, edgecolor='white', linewidth=0.7)
        for bar, alpha in zip(bars, alphas):
            bar.set_alpha(alpha)
        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(names)
        ax_bar.set_title(f'{title_base} — Cluster sizes', fontsize=font_size + 1)
        ax_bar.set_xlabel('Cluster')
        ax_bar.set_ylabel('Count')
        if heights:
            y_max = float(max(heights))
            headroom = 1.22 if resolved.get('show_values') else 1.12
            ax_bar.set_ylim(0, y_max * headroom)
            ax_bar.set_autoscale_on(False)
        if resolved.get('show_values'):
            total = float(sum(heights)) if heights else 0.0
            for bar, count, cluster_id in zip(bars, heights, all_ids):
                if cluster_id not in draw_ids:
                    continue
                share = (float(count) / total) if total > 0 else 0.0
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f'{int(count)}\n({share * 100:.0f}%)',
                    ha='center',
                    va='bottom',
                    fontsize=max(5, font_size - 1),
                    clip_on=True,
                )
        apply_clustering_axis_style(ax_bar, font_size, x_rotation=90)
        if show_pie and ax_pie is not None:
            id_to_index = {u: i for i, u in enumerate(all_ids)}
            pie_names = [cluster_label(u) for u in pie_ids]
            pie_heights = np.asarray([counts_map.get(u, 0) for u in pie_ids], dtype=float)
            pie_colors = [
                _resolve_cluster_color(resolved, u, id_to_index.get(u, i))
                for i, u in enumerate(pie_ids)
            ]
            pie_counts = pie_heights if float(np.sum(pie_heights)) > 0 else np.ones_like(pie_heights)
            wedges, _texts, autotexts = ax_pie.pie(
                pie_counts,
                labels=None,
                colors=pie_colors,
                autopct=lambda pct: f'{pct:.0f}%' if pct >= 5 else '',
                startangle=90,
                wedgeprops={'linewidth': 0.6, 'edgecolor': 'white'},
            )
            for text in autotexts:
                text.set_fontsize(max(6, font_size - 1))
            # Keep cluster names readable: legend beside the pie (no x/y labels on pie).
            n_pie = len(pie_names)
            legend_kwargs = {
                'title': 'Clusters',
                'fontsize': max(9, font_size + 1),
                'title_fontsize': max(9, font_size + 1),
                'frameon': False,
                'borderaxespad': 0.0,
                'handletextpad': 0.5,
                'labelspacing': 0.45,
            }
            if n_pie <= 6:
                ax_pie.legend(
                    wedges,
                    pie_names,
                    loc='center left',
                    bbox_to_anchor=(1.02, 0.5),
                    **legend_kwargs,
                )
                fig.tight_layout(rect=[0, 0.0, 0.88, 1])
            else:
                ax_pie.legend(
                    wedges,
                    pie_names,
                    loc='upper center',
                    bbox_to_anchor=(0.5, -0.06),
                    ncol=min(4, n_pie),
                    columnspacing=1.1,
                    **legend_kwargs,
                )
                fig.tight_layout(rect=[0, 0.10, 1, 1])
        else:
            fig.tight_layout()
        return True

    if category == 'silhouette_hist':
        mask = labels_arr >= 0
        if mask.sum() < 3 or len(np.unique(labels_arr[mask])) < 2:
            return False
        sample_values = silhouette_samples(X_arr[mask], labels_arr[mask])
        ax = fig.add_subplot(111)
        ax.hist(
            sample_values, bins=20,
            color=resolved['plot_color'], edgecolor='white',
        )
        mean_line = ax.axvline(
            sample_values.mean(),
            color=resolved['mean_line_color'],
            linestyle='--',
            label='Mean',
        )
        ax.set_title(f'{title_base} — Silhouette histogram', fontsize=font_size + 1)
        ax.set_xlabel('Silhouette coefficient')
        ax.set_ylabel('Frequency')
        outside = apply_clustering_legend(
            ax, [mean_line], legend_position, font_size,
        )
        apply_clustering_axis_style(ax, font_size)
        _tight_with_legend(fig, outside, legend_position=legend_position, legend_handles_count=1)
        return True

    if category == 'silhouette_knife':
        mask = labels_arr >= 0
        labels_use = labels_arr[mask]
        X_use = X_arr[mask]
        if labels_use.size < 3 or len(np.unique(labels_use)) < 2:
            return False
        sample_silhouette_values = silhouette_samples(X_use, labels_use)
        all_cluster_ids = sorted(_sorted_cluster_ids(labels_use))
        bands = _silhouette_knife_bands(labels_use, sample_silhouette_values, all_cluster_ids)
        draw_ids = _solo_draw_cluster_ids(labels_use, resolved)
        if resolved.get('solo_cluster') and not draw_ids:
            ax = fig.add_subplot(111)
            solo_name = str(resolved.get('solo_cluster_name') or 'selected cluster')
            ax.text(
                0.5, 0.5, f'No data for {solo_name}.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        ax = fig.add_subplot(111)
        legend_handles = []
        for index, cluster_id in enumerate(all_cluster_ids):
            band = bands.get(cluster_id)
            if band is None or cluster_id not in draw_ids:
                continue
            y_lower, y_upper, cluster_sil = band
            color = _resolve_cluster_color(resolved, cluster_id, index)
            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                cluster_sil,
                facecolor=color,
                edgecolor=color,
                alpha=0.7,
            )
            legend_handles.append(
                plt.Line2D([0], [0], color=color, lw=4, label=cluster_label(cluster_id)),
            )
        if resolved.get('solo_cluster') and draw_ids:
            solo_vals = sample_silhouette_values[labels_use == draw_ids[0]]
            mean_sil = float(solo_vals.mean()) if solo_vals.size else float('nan')
        else:
            mean_sil = float(sample_silhouette_values.mean())
        mean_line = ax.axvline(
            mean_sil,
            color=resolved['mean_line_color'],
            linestyle='--',
            label='Mean',
        )
        ax.set_title(f'{title_base} — Silhouette knife', fontsize=font_size + 1)
        ax.set_xlabel('Silhouette coefficient')
        ax.set_ylabel('Cluster label (sorted)')
        ax.set_yticks([])
        if bands:
            first_band = next(iter(bands.values()))
            last_band = list(bands.values())[-1]
            _apply_axis_limits(ax, ylim=(first_band[0], last_band[1]))
        xlim = _numeric_axis_limits(sample_silhouette_values)
        if xlim is not None:
            _apply_axis_limits(ax, xlim=xlim)
        knife_handles = list(legend_handles)
        knife_handles.append(mean_line)
        outside = apply_clustering_legend(
            ax,
            knife_handles,
            legend_position,
            font_size,
            title='clusters',
        )
        apply_clustering_axis_style(ax, font_size)
        _tight_with_legend(
            fig,
            outside,
            legend_position=legend_position,
            legend_handles_count=len(knife_handles),
        )
        return True

    if category == 'cluster_profile_heatmap':
        if profiles is None or profiles.empty:
            return False
        if resolved.get('solo_cluster'):
            solo_name = cluster_label(resolved.get('solo_cluster_name'))
            profiles = profiles[
                profiles['cluster'].apply(lambda c: cluster_label(c) == solo_name)
            ].copy()
            if profiles.empty:
                ax = fig.add_subplot(111)
                ax.text(
                    0.5, 0.5, f'No profile data for {solo_name}.',
                    ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
                )
                ax.axis('off')
                return True
        mean_cols = [c for c in profiles.columns if c.endswith(' | mean')]
        if not mean_cols:
            return False
        profiles, truncated = limit_profiles_for_heatmap(profiles)
        if truncated:
            title_base = f'{title_base} (top clusters shown)'
        matrix, raw = profile_heatmap_values(profiles, mean_cols)
        row_labels = [format_cluster_display_name(c) for c in profiles['cluster']]
        col_labels = [c.replace(' | mean', '') for c in mean_cols]
        ax = fig.add_subplot(111)
        im = ax.imshow(
            matrix, aspect='auto', cmap=resolved.get('color_scheme', 'coolwarm'),
            vmin=-_PROFILE_HEATMAP_Z_LIMIT, vmax=_PROFILE_HEATMAP_Z_LIMIT,
        )
        annotate_profile_heatmap(ax, raw, max(5, font_size - 2))
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(
            col_labels,
            rotation=90,
            ha='right',
            va='top',
            fontsize=max(5, font_size - 1),
        )
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=max(5, font_size - 1))
        ax.set_xlabel('Features', fontsize=max(5, font_size))
        ax.set_ylabel('Clusters', fontsize=max(5, font_size))
        ax.set_title(f'{title_base} — Profiles', fontsize=font_size + 1)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(PROFILE_HEATMAP_COLORBAR_LABEL, fontsize=max(5, font_size))
        fig.tight_layout()
        return True

    if category == 'sample_clustered_heatmap':
        feature_source = X_features if X_features is not None else X_arr
        bundle = build_sample_clustered_heatmap_data(
            feature_source,
            labels_arr,
            X_transformed=X_arr,
            model_name=model_name,
            best_params=params,
            style=resolved,
        )
        if bundle is None:
            return False
        return _draw_sample_clustered_heatmap_on_figure(
            fig,
            bundle,
            title_base=title_base,
            style=resolved,
        )

    if category == 'parallel_coordinates':
        feature_source = X_features if X_features is not None else X_arr
        df = _feature_frame(feature_source, max_features=_MAX_FEATURES_PARALLEL, labels=labels_arr)
        if df.empty or labels_arr.size != len(df):
            return False
        plot_df = df.copy()
        plot_df['cluster'] = [format_cluster_display_name(lab) for lab in labels_arr]
        cluster_means = plot_df.groupby('cluster', as_index=False).mean(numeric_only=True)
        feature_cols = [c for c in cluster_means.columns if c != 'cluster']
        if cluster_means.empty or not feature_cols:
            ax = fig.add_subplot(111)
            solo_name = str(resolved.get('solo_cluster_name') or 'selected cluster')
            ax.text(
                0.5, 0.5, f'No data for {solo_name}.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            return True
        ylim = _numeric_axis_limits(cluster_means[feature_cols].to_numpy(dtype=float).ravel())
        draw_names = {
            cluster_label(cid)
            for cid in _solo_draw_cluster_ids(labels_arr, resolved)
        }
        if resolved.get('solo_cluster'):
            solo_name = cluster_label(resolved.get('solo_cluster_name'))
            draw_names = {solo_name} if solo_name in set(cluster_means['cluster']) else set()
            if not draw_names:
                ax = fig.add_subplot(111)
                ax.text(
                    0.5, 0.5, f'No data for {solo_name}.',
                    ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
                )
                ax.axis('off')
                return True
        ax = fig.add_subplot(111)
        cluster_names = cluster_means['cluster'].tolist()
        for index, cluster_name in enumerate(cluster_names):
            if cluster_name not in draw_names:
                continue
            row = cluster_means.loc[cluster_means['cluster'] == cluster_name].iloc[0]
            y_vals = [float(row[col]) for col in feature_cols]
            color = _resolve_cluster_color(resolved, cluster_name, index)
            ax.plot(
                range(len(feature_cols)),
                y_vals,
                color=color,
                linewidth=2,
                marker='o',
                markersize=4,
                label=str(cluster_name),
            )
        ax.set_xticks(range(len(feature_cols)))
        ax.set_xticklabels(feature_cols)
        ax.set_xlabel('Features')
        ax.set_ylabel('Mean feature value')
        ax.set_title(f'{title_base} — Parallel coordinates', fontsize=font_size + 1)
        if ylim is not None:
            _apply_axis_limits(ax, ylim=ylim)
        bottom = apply_parallel_coordinates_xlabels(ax, feature_cols, font_size)
        ax.tick_params(axis='y', labelsize=max(5, font_size - 1))
        ax.grid(True, alpha=0.25)
        handles, _labels = ax.get_legend_handles_labels()
        outside = apply_clustering_legend(
            ax,
            handles,
            legend_position,
            font_size,
        )
        _tight_with_legend(
            fig,
            outside,
            bottom=bottom,
            legend_position=legend_position,
            legend_handles_count=len(handles),
        )
        return True

    if category in ('feature_boxplot', 'feature_violin'):
        max_features = _MAX_FEATURES_DISTRIBUTION
        feature_source = X_features if X_features is not None else X_arr
        df = _feature_frame(feature_source, max_features=max_features, labels=labels_arr)
        if df.empty or labels_arr.size != len(df):
            return False
        idx = _subsample_indices(len(df), _MAX_FEATURE_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
        plot_df = df.iloc[idx].copy()
        plot_df['_cluster'] = [cluster_label(lab) for lab in labels_arr[idx]]
        cluster_order = sorted(plot_df['_cluster'].unique())
        draw_names = {
            cluster_label(cid)
            for cid in _solo_draw_cluster_ids(labels_arr[idx], resolved)
        }
        if resolved.get('solo_cluster'):
            solo_name = cluster_label(resolved.get('solo_cluster_name'))
            if solo_name not in cluster_order:
                ax = fig.add_subplot(111)
                ax.text(
                    0.5, 0.5, f'No data for {solo_name}.',
                    ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
                )
                ax.axis('off')
                fig.tight_layout()
                return True
            draw_names = {solo_name}
        feature_cols = [c for c in plot_df.columns if c != '_cluster']
        n_features = len(feature_cols)
        if n_features == 0:
            return False
        ncols = max(1, (n_features + 1) // 2)
        axes = fig.subplots(2, ncols, squeeze=False)
        for i, col in enumerate(feature_cols):
            ax = axes[i // ncols][i % ncols]
            col_values = plot_df[col].to_numpy(dtype=float)
            ylim = _numeric_axis_limits(col_values)
            # Raw features can hold NaN (pre-imputation): drop per group.
            groups = [
                _finite_values(plot_df.loc[plot_df['_cluster'] == name, col].to_numpy(dtype=float))
                if name in draw_names
                else np.array([], dtype=float)
                for name in cluster_order
            ]
            if category == 'feature_boxplot':
                box = ax.boxplot(
                    groups,
                    labels=cluster_order,
                    showfliers=False,
                    patch_artist=True,
                )
                for patch, cluster_name in zip(box['boxes'], cluster_order):
                    if cluster_name not in draw_names:
                        patch.set_visible(False)
                        continue
                    patch.set_facecolor(
                        _resolve_cluster_color(
                            resolved, cluster_name, cluster_order.index(cluster_name),
                        ),
                    )
                    patch.set_alpha(0.75)
            else:
                # violinplot raises on empty groups: draw non-empty ones at their own positions.
                positions = [i + 1 for i, g in enumerate(groups) if g.size]
                parts = (
                    ax.violinplot(
                        [groups[pos - 1] for pos in positions],
                        positions=positions, showmeans=True, showmedians=True,
                    )
                    if positions else {'bodies': []}
                )
                for body, pos in zip(parts['bodies'], positions):
                    cluster_name = cluster_order[pos - 1]
                    body.set_facecolor(
                        _resolve_cluster_color(
                            resolved, cluster_name, cluster_order.index(cluster_name),
                        ),
                    )
                    body.set_alpha(0.7)
                ax.set_xticks(np.arange(1, len(cluster_order) + 1))
                ax.set_xticklabels(cluster_order, rotation=45, fontsize=max(5, font_size - 2))
            if ylim is not None:
                _apply_axis_limits(ax, ylim=ylim)
            ax.set_xlabel('Cluster', fontsize=max(5, font_size - 1))
            ax.set_ylabel(str(col), fontsize=max(5, font_size - 1))
            ax.tick_params(axis='x', rotation=45, labelsize=max(5, font_size - 2))
        for j in range(n_features, axes.size):
            axes[j // ncols][j % ncols].axis('off')
        title = (
            f'{title_base} — Feature boxplots'
            if category == 'feature_boxplot'
            else f'{title_base} — Feature violins'
        )
        fig.suptitle(title, fontsize=font_size + 2)
        fig.tight_layout()
        return True

    if category == 'volcano_plot':
        feature_source = X_features if X_features is not None else X_arr
        if feature_source is None:
            return False
        style_in = style or {}
        try:
            p_cutoff = float(style_in.get('volcano_p_cutoff', _VOLCANO_DEFAULT_P_CUTOFF))
        except (TypeError, ValueError):
            p_cutoff = _VOLCANO_DEFAULT_P_CUTOFF
        try:
            effect_cutoff = float(
                style_in.get('volcano_effect_cutoff', _VOLCANO_DEFAULT_EFFECT_CUTOFF),
            )
        except (TypeError, ValueError):
            effect_cutoff = _VOLCANO_DEFAULT_EFFECT_CUTOFF
        mode = str(style_in.get('volcano_mode') or 'one_vs_rest').strip().lower()
        group_a = style_in.get('volcano_group_a') or ''
        group_b = style_in.get('volcano_group_b') or ''
        if mode in ('one_vs_selected', 'a_vs_selected', 'vs_selected'):
            group_b = style_in.get('volcano_group_b_list') or group_b
        if not group_a:
            ids = [
                cluster_label(cid)
                for cid in _sorted_cluster_ids(labels_arr)
                if int(cid) >= 0
            ]
            if not ids:
                return False
            group_a = ids[0]
            if len(ids) >= 2:
                group_b = ids[1:] if mode in ('one_vs_selected', 'a_vs_selected', 'vs_selected') else ids[1]
        table, comparison = compute_cluster_volcano_table(
            feature_source,
            labels_arr,
            group_a=group_a,
            group_b=group_b,
            mode=mode,
            p_cutoff=p_cutoff,
            effect_cutoff=effect_cutoff,
        )
        ax = fig.add_subplot(111)
        if table is None or table.empty:
            ax.text(
                0.5, 0.5,
                'Volcano plot unavailable.\n'
                'Need enough samples in group A and the comparison group,\n'
                'and at least one numeric feature.',
                ha='center', va='center', transform=ax.transAxes, fontsize=font_size,
            )
            ax.axis('off')
            fig.tight_layout()
            return True
        handles = draw_volcano_scatter(
            ax,
            table,
            comparison_label=comparison or title_base,
            p_cutoff=p_cutoff,
            effect_cutoff=effect_cutoff,
            font_size=font_size,
            ns_color=str(resolved.get('plot_color') or '#95a5a6'),
        )
        # Screenshot-style title is the comparison itself.
        if comparison:
            ax.set_title(comparison, fontsize=font_size + 1)
        if handles:
            outside = apply_clustering_legend(ax, handles, legend_position, font_size)
            _tight_with_legend(
                fig, outside, legend_position=legend_position, legend_handles_count=len(handles),
            )
        else:
            apply_clustering_axis_style(ax, font_size)
            fig.tight_layout()
        return True

    return False


def draw_live_clustering_plot(
    fig,
    data: Dict[str, Any],
    results_root: str,
    category: str,
    *,
    style: Optional[dict] = None,
) -> bool:
    """Redraw one clustering plot interactively on ``fig``. Returns True on success."""
    category = (category or '').strip().lower()
    fig.clear()
    title_base = str(data.get('Clustering Model', '') or 'Clustering')

    if category == 'cluster_profile_heatmap':
        inputs = load_clustering_plot_inputs(data, results_root)
        if inputs is None or inputs.get('profiles') is None:
            return False
        profiles = inputs.get('profiles')
        override_labels = _override_labels_for_style(inputs, style)
        if override_labels is not None:
            x_raw = inputs.get('X_raw')
            if isinstance(x_raw, pd.DataFrame) and not x_raw.empty:
                profiles = build_cluster_profiles(x_raw, override_labels)
        return _draw_clustering_plot_on_figure(
            fig,
            category,
            labels=[],
            X_transformed=[],
            profiles=profiles,
            title_base=title_base,
            style=style,
        )

    inputs = load_clustering_plot_inputs(data, results_root)
    if inputs is None:
        return False

    labels = inputs['labels']
    best_params = inputs.get('best_params') or {}
    override_labels = _override_labels_for_style(inputs, style)
    if override_labels is not None:
        labels = override_labels
        param_name = clustering_override_param_name(inputs['model_name'])
        if category == 'density_roles_scatter' and param_name:
            # Core/border at the same parameter that produced the override labels.
            value = style.get('override_param_value')
            best_params = {**best_params, param_name: value, f'clustering_model__{param_name}': value}

    manifold_coords = None
    if category in _MANIFOLD_OVERRIDE_CATEGORIES:
        manifold_coords = _manifold_override_coords(inputs, style, category, labels)

    return _draw_clustering_plot_on_figure(
        fig,
        category,
        labels=labels,
        X_transformed=inputs['X_transformed'],
        X_features=inputs.get('X_raw'),
        X_transformed_df=inputs.get('X_transformed_df'),
        profiles=inputs.get('profiles'),
        model_name=inputs['model_name'],
        title_base=title_base,
        min_samples=extract_min_samples_from_params(best_params),
        best_params=best_params,
        feature_selection=str(inputs.get('feature_selection') or ''),
        manifold_coords=manifold_coords,
        style=style,
    )


def compare_plot_button_specs(model_names: Optional[Sequence[str]] = None):
    """Plot types for side-by-side multi-pipeline comparison."""
    base = clustering_plot_button_specs_for_models(model_names)
    return [
        spec for spec in base
        if spec[1] not in _SIDE_BY_SIDE_COMPARE_EXCLUDE
    ]


def _compare_snapshot_feature_count(
    pipeline_rows: Sequence[Dict[str, Any]],
    results_root: str,
    category: str,
) -> int:
    category = (category or '').strip().lower()
    if category != 'parallel_coordinates' or not pipeline_rows:
        return _MAX_FEATURES_PARALLEL
    inputs = load_clustering_plot_inputs(pipeline_rows[0].get('data') or {}, results_root)
    if inputs is None:
        return _MAX_FEATURES_PARALLEL
    x_raw = inputs.get('X_raw')
    if isinstance(x_raw, pd.DataFrame) and not x_raw.empty:
        return min(_MAX_FEATURES_PARALLEL, x_raw.shape[1])
    return _MAX_FEATURES_PARALLEL


def _snapshot_clustering_plot(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    *,
    style: Optional[dict] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Optional[np.ndarray]:
    """Render one pipeline plot off-screen and return an RGB image array."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if figsize is None:
        figsize = compare_snapshot_figsize(category)
    panel = Figure(figsize=figsize)
    canvas = FigureCanvasAgg(panel)
    if draw_live_clustering_plot(panel, data, results_root, category, style=style):
        canvas.draw()
        width, height = canvas.get_width_height()
        return np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8).reshape(height, width, 3)

    path = clustering_plot_path(data, results_root, category)
    if path and os.path.isfile(path):
        panel = Figure(figsize=figsize)
        canvas = FigureCanvasAgg(panel)
        draw_saved_clustering_plots(
            panel,
            [(pipeline_display_label(data), path)],
            style=style,
        )
        canvas.draw()
        width, height = canvas.get_width_height()
        return np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8).reshape(height, width, 3)
    return None


def draw_clustering_compare_plots(
    fig,
    pipeline_rows: Sequence[Dict[str, Any]],
    results_root: str,
    category: str,
    *,
    style: Optional[dict] = None,
) -> None:
    """Render the same clustering plot type for multiple pipelines side by side."""
    fig.clear()
    category = (category or '').strip().lower()
    snapshot_figsize = compare_snapshot_figsize(
        category,
        _compare_snapshot_feature_count(pipeline_rows, results_root, category),
    )
    panels: List[Tuple[str, Optional[np.ndarray]]] = []
    for row in pipeline_rows:
        data = row.get('data') or {}
        pid = pipeline_id_from_csv_row(data)
        img = _snapshot_clustering_plot(
            data,
            results_root,
            category,
            style=style,
            figsize=snapshot_figsize,
        )
        panels.append((pid, img))

    valid = [(pid, img) for pid, img in panels if img is not None]
    if not valid:
        ax = fig.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            'No plot data found for the selected pipelines.\n\n'
            'Run clustering search with plots enabled, then load Final_Results.csv.',
            ha='center',
            va='center',
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.axis('off')
        return

    n = len(valid)
    # At most two panels per figure row; callers stack rows in a scroll area.
    # Display size is independent of off-screen snapshot size so wide plots
    # (parallel coordinates) fit the Compare popup without horizontal scroll.
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    display_w, display_h = compare_display_figsize(n)
    fig.set_size_inches(display_w, display_h, forward=True)
    title_font = 7
    if style:
        try:
            title_font = max(5, int(style.get('font_size', 7)))
        except (TypeError, ValueError):
            pass
    for idx, (pid, img) in enumerate(valid, start=1):
        ax = fig.add_subplot(nrows, ncols, idx)
        ax.imshow(img, aspect='auto')
        ax.axis('off')
        short_pid = pid if len(pid) <= 72 else f'{pid[:69]}...'
        ax.set_title(short_pid, fontsize=title_font, pad=4)
    fig.tight_layout()


def supports_overlay_compare(category: str) -> bool:
    return (category or '').strip().lower() in _OVERLAY_COMPARE_CATEGORIES


def _pipeline_legend_label(pid: str) -> str:
    return str(pid or '').strip()


def _short_pipeline_label(pid: str, max_len: int = 96) -> str:
    pid = str(pid or '').strip()
    if len(pid) <= max_len:
        return pid
    return f'{pid[: max_len - 3]}...'


def _collect_compare_entries(
    pipeline_rows: Sequence[Dict[str, Any]],
    results_root: str,
) -> List[Dict[str, Any]]:
    entries = []
    for row in pipeline_rows:
        data = row.get('data') or {}
        inputs = load_clustering_plot_inputs(data, results_root)
        if inputs is None:
            continue
        entries.append({
            'pid': pipeline_id_from_csv_row(data),
            'data': data,
            'inputs': inputs,
        })
    return entries


def _shared_embedding_coords(
    X_arr: np.ndarray,
    category: str,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute one 2D embedding shared by all pipelines (same sample rows)."""
    category = category.strip().lower()
    X_arr = _clean_feature_matrix(X_arr)
    if X_arr.shape[0] < 5:
        return None
    idx = _subsample_indices(X_arr.shape[0], _MAX_MANIFOLD_PLOT_SAMPLES, DEFAULT_RANDOM_STATE)
    X_use = X_arr[idx]
    if category == 'pca_cluster_scatter':
        n_components = min(2, X_use.shape[1], X_use.shape[0])
        coords = PCA(n_components=n_components, random_state=DEFAULT_RANDOM_STATE).fit_transform(X_use)
        if coords.shape[1] == 1:
            coords = np.column_stack([coords[:, 0], np.zeros(len(coords))])
        return idx, coords
    if category == 'tsne_cluster_scatter':
        coords = _fit_tsne_embedding(X_use, DEFAULT_RANDOM_STATE)
        if coords is None:
            return None
        return idx, coords
    if category == 'umap_cluster_scatter':
        coords = _umap_embedding(X_use, DEFAULT_RANDOM_STATE)
        if coords is None:
            return None
        return idx, coords
    return None
