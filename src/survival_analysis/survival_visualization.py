# -*- coding: utf-8 -*-
"""
Load survival pipeline output folders and display search-time PNG plots in VisualizationGUI.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from shared.results.abbreviations import (
    format_pipeline_component_display,
    format_results_pipeline_header,
    normalize_results_mode,
    prepare_pipeline_row_data,
    safe_pipeline_filename_stem,
)
from survival_config import (
    SURVIVAL_AFT_QUANTILE_XLABEL,
    SURVIVAL_DURATION_XLABEL,
    SURVIVAL_FOLLOWUP_TIME_XLABEL,
)

logger = logging.getLogger(__name__)


def _apply_survival_figure_theme(fig) -> None:
    if fig is None:
        return
    try:
        from shared.gui.gui_theme import apply_matplotlib_figure_theme
        apply_matplotlib_figure_theme(fig)
    except Exception:
        pass


def _theme_text_color() -> str:
    try:
        from shared.gui.gui_theme import matplotlib_theme_tokens
        return matplotlib_theme_tokens()['text']
    except Exception:
        return '#2d3436'


def _theme_ref_color() -> str:
    try:
        from shared.gui.gui_theme import matplotlib_theme_tokens
        t = matplotlib_theme_tokens()
        return t['tick'] if str(t.get('figure', '')).lower() != '#ffffff' else '#636e72'
    except Exception:
        return '#636e72'


def _theme_muted_text() -> str:
    try:
        from shared.gui.gui_theme import matplotlib_theme_tokens
        return matplotlib_theme_tokens()['text']
    except Exception:
        return '#555555'


_COMPARE_PIPELINE_PALETTE = (
    '#4a90d9', '#e74c3c', '#27ae60', '#8e44ad',
    '#f39c12', '#16a085', '#e67e22', '#fd79a8',
)

LEGACY_ARTIFACTS_DIRNAME = 'artifacts'
MANIFEST_FILENAME = 'manifest.json'

DESCRIPTIVE_MODELS = frozenset({'Kaplan-Meier', 'Nelson-Aalen'})


def descriptive_model_name_for_category(category: str) -> Optional[str]:
    """Kaplan-Meier or Nelson-Aalen for a KM/NA plot category, else None."""
    cat = (category or '').strip().lower().replace('_selected', '')
    if cat.startswith('km'):
        return 'Kaplan-Meier'
    if cat.startswith('na'):
        return 'Nelson-Aalen'
    return None

SURVIVAL_TEST_ONLY_CATEGORIES = frozenset()

CALIBRATION_METRIC_VIZ_SPECS: Tuple[Tuple[str, str, str, float], ...] = (
    # (button/category key, display metric name, comparison PNG filename, ideal)
    ('mean_calibration', 'Mean Calibration', 'mean_calibration_train_test_comparison.png', 1.0),
    ('calibration_slope', 'Calibration Slope', 'calibration_slope_train_test_comparison.png', 1.0),
    ('ici', 'Integrated Calibration Index', 'ici_train_test_comparison.png', 0.0),
)

CALIBRATION_METRIC_CATEGORIES = frozenset(spec[0] for spec in CALIBRATION_METRIC_VIZ_SPECS)

CALIBRATION_HORIZON_CATEGORIES = frozenset({
    'calibration_horizon_train',
    'calibration_horizon_test',
    'calibration_horizon_both',
    'calibration_horizon_external',
    'calibration_horizon_test_external',
    'calibration_horizon_train_external',
    'calibration_horizon_all',
})

TD_AUC_HORIZON_CATEGORIES = frozenset({
    'td_auc_horizon_train',
    'td_auc_horizon_test',
    'td_auc_horizon_both',
    'td_auc_horizon_external',
    'td_auc_horizon_test_external',
    'td_auc_horizon_train_external',
    'td_auc_horizon_all',
})


def calibration_metric_spec_for_category(category: str) -> Optional[Tuple[str, float, str]]:
    """Return (metric_name, ideal, comparison_png) for a calibration-metric viz category."""
    cat = (category or '').strip().lower().replace('_selected', '')
    for key, metric_name, fname, ideal in CALIBRATION_METRIC_VIZ_SPECS:
        if cat == key:
            return metric_name, ideal, fname
    return None


def td_auc_horizon_split_for_category(category: str) -> Optional[str]:
    """Return 'Train'/'Test'/'External', or None for a multi-split overlay."""
    cat = (category or '').strip().lower().replace('_selected', '')
    if cat == 'td_auc_horizon_train':
        return 'Train'
    if cat == 'td_auc_horizon_test':
        return 'Test'
    if cat == 'td_auc_horizon_external':
        return 'External'
    if cat in (
        'td_auc_horizon_both',
        'td_auc_horizon_test_external',
        'td_auc_horizon_all',
    ):
        return None
    return None


def calibration_horizon_split_for_category(category: str) -> Optional[str]:
    """Return 'Train'/'Test'/'External', or None for a multi-split overlay."""
    cat = (category or '').strip().lower().replace('_selected', '')
    if cat == 'calibration_horizon_train':
        return 'Train'
    if cat == 'calibration_horizon_test':
        return 'Test'
    if cat == 'calibration_horizon_external':
        return 'External'
    if cat in (
        'calibration_horizon_both',
        'calibration_horizon_test_external',
        'calibration_horizon_all',
    ):
        return None
    return None


def _horizon_overlay_splits_for_category(category: str) -> Optional[Tuple[str, ...]]:
    """Multi-split overlay for Calibration vs Time / td-AUC when Results to display is combined."""
    cat = (category or '').strip().lower().replace('_selected', '')
    if cat in ('calibration_horizon_test_external', 'td_auc_horizon_test_external'):
        return ('Test', 'External')
    if cat in ('calibration_horizon_all', 'td_auc_horizon_all'):
        return ('Train', 'Test', 'External')
    if cat in ('calibration_horizon_both', 'td_auc_horizon_both'):
        return ('Train', 'Test')
    if cat in ('calibration_horizon_train_external', 'td_auc_horizon_train_external'):
        return ('Train', 'External')
    return None


def _horizon_split_line_color(split: str, overrides: Optional[Dict[str, Any]] = None) -> str:
    key = str(split or '').strip().lower()
    defaults = {'train': '#28a745', 'test': '#6c5ce7', 'external': '#e67e22'}
    return (overrides or {}).get(key) or defaults.get(key, '#6c5ce7')


def _normalize_survival_subset_key(subset_key: str) -> str:
    key = (subset_key or 'train_test').strip().lower()
    if key in ('both', 'train_test'):
        return 'train_test'
    if key in ('test_external', 'test & external'):
        return 'test_external'
    if key in ('train_external', 'train & external', 'train v external'):
        return 'train_external'
    if key in ('train_test_external', 'train & test & external', 'all_splits'):
        return 'train_test_external'
    return key


def external_model_dir_for_row(data: Dict[str, Any], results_root: str) -> Optional[str]:
    """Per-model folder under external_folder/ (external evaluation plots and caches)."""
    model = str(data.get('Survival Model', '') or '')
    if not model:
        return None
    path = os.path.join(results_root, 'external_folder', model)
    return path if os.path.isdir(path) else None


def shared_censoring_folder(results_root: str, subset: str) -> Optional[str]:
    """Folder for the single cohort-level right-censoring timeline (train/test/external)."""
    if not results_root:
        return None
    subset = (subset or 'test').strip().lower()
    if subset == 'external':
        path = os.path.join(results_root, 'external_folder')
        return path if os.path.isdir(path) else None
    return results_root if os.path.isdir(results_root) else None


def resolve_censoring_timeline_png(
    results_root: str,
    subset: str,
    data: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Prefer shared cohort PNG; fall back to legacy per-combo files under the model dir."""
    subset = (subset or 'test').strip().lower()
    if subset not in ('train', 'test', 'external'):
        subset = 'test'
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return None

    shared_dir = shared_censoring_folder(results_root, subset)
    if shared_dir:
        shared_path = os.path.join(shared_dir, SurvivalPlots.shared_censoring_png_name(subset))
        if os.path.isfile(shared_path):
            return shared_path

    if not data:
        return None
    folder = plot_folder_for_subset(data, results_root, subset)
    if not folder:
        return None
    sid = storage_id_from_row(data)
    if not sid:
        return None
    return _resolve_png(
        folder,
        f'right_censoring_timeline_{subset}_{sid}.png',
        f'right_censoring_timeline_{subset}_',
        [sid],
    )


def load_viz_censoring_cache(
    results_root: str,
    subset: str,
    data: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Load cohort censoring cache; fall back to legacy per-combo cache."""
    subset = (subset or 'test').strip().lower()
    if subset not in ('train', 'test', 'external'):
        subset = 'test'
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return None

    shared_dir = shared_censoring_folder(results_root, subset)
    if shared_dir:
        cache = SurvivalPlots.load_shared_censoring_cache(shared_dir, subset=subset)
        if cache is not None:
            return cache

    if data:
        folder = plot_folder_for_subset(data, results_root, subset)
        sid = storage_id_from_row(data)
        if folder and sid:
            cache = SurvivalPlots.load_censoring_cache(folder, sid, subset=subset)
            if cache is not None:
                return cache

    if subset in ('train', 'test'):
        outcomes = SurvivalPlots.load_outcome_cache(results_root)
        if outcomes is not None:
            duration = outcomes.get(f'duration_{subset}')
            event = outcomes.get(f'event_{subset}')
            if duration is not None and event is not None and len(duration):
                return {
                    'duration': np.asarray(duration, dtype=float),
                    'event': np.asarray(event, dtype=int),
                    'labels': None,
                }
    return None


def plot_folder_for_subset(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[str]:
    """Resolve output folder for one split (train/test in model dir, external in external_folder)."""
    subset = (subset or 'test').strip().lower()
    if subset == 'external':
        return external_model_dir_for_row(data, results_root)
    return model_dir_for_row(data, results_root)


def external_results_available(results_root: str) -> bool:
    """True when external evaluation outputs exist for visualization."""
    if not results_root or not os.path.isdir(results_root):
        return False
    external_csv = os.path.join(results_root, 'external_folder', 'Final_Results_External.csv')
    if os.path.isfile(external_csv):
        return True
    ext_root = os.path.join(results_root, 'external_folder')
    if not os.path.isdir(ext_root):
        return False
    for name in os.listdir(ext_root):
        sub = os.path.join(ext_root, name)
        if os.path.isdir(sub) and any(
            fn.lower().endswith('.png') for fn in os.listdir(sub)
        ):
            return True
    return False


def _atomic_splits_from_subset_key(subset_key: str) -> FrozenSet[str]:
    sk = _normalize_survival_subset_key(subset_key)
    mapping = {
        'train': frozenset({'train'}),
        'test': frozenset({'test'}),
        'external': frozenset({'external'}),
        'train_test': frozenset({'train', 'test'}),
        'test_external': frozenset({'test', 'external'}),
        'train_external': frozenset({'train', 'external'}),
        'train_test_external': frozenset({'train', 'test', 'external'}),
    }
    return mapping.get(sk, frozenset({'train', 'test'}))


def atomic_splits_for_survival_plot(category: str) -> FrozenSet[str]:
    """Which cohort splits a Survival Models Plots button can render."""
    cat = (category or '').strip().lower().replace('_selected', '')
    if cat in ('aft_qq', 'aft_probability', 'aft_timeline', 'aft'):
        return frozenset({'train', 'test', 'external'})
    if cat == 'censoring_timeline':
        return frozenset({'train', 'test', 'external'})
    if cat == 'calibration':
        return frozenset({'train', 'test', 'external'})
    if cat == 'risk_vs_duration':
        return frozenset({'train', 'test', 'external'})
    if cat in (
        'risk_distribution',
        'risk_hist_train', 'risk_hist_test', 'risk_hist_external',
        'risk_comparison', 'risk_hist_test_external', 'risk_hist_train_external',
        'risk_hist_all',
    ):
        return frozenset({'train', 'test', 'external'})
    if cat in (
        'km', 'na',
        'km_train', 'km_test', 'km_both', 'km_external', 'km_test_external',
        'km_train_external', 'km_all',
        'na_train', 'na_test', 'na_both', 'na_external', 'na_test_external',
        'na_train_external', 'na_all',
    ):
        return frozenset({'train', 'test', 'external'})
    if cat in (
        'calibration_horizon', 'td_auc_horizon',
        'calibration_horizon_train', 'calibration_horizon_test',
        'calibration_horizon_both', 'calibration_horizon_external',
        'calibration_horizon_test_external', 'calibration_horizon_train_external',
        'calibration_horizon_all',
        'td_auc_horizon_train', 'td_auc_horizon_test', 'td_auc_horizon_both',
        'td_auc_horizon_external', 'td_auc_horizon_test_external',
        'td_auc_horizon_train_external',
        'td_auc_horizon_all',
    ):
        return frozenset({'train', 'test', 'external'})
    if cat in (
        'risk_km', 'median_survival', 'discrimination_metrics',
        'mean_calibration', 'calibration_slope', 'ici',
        'decision_curve',
    ):
        return frozenset({'train', 'test', 'external'})
    return frozenset({'train', 'test', 'external'})


def ordered_splits_from_subset_key(subset_key: str) -> Tuple[str, ...]:
    """Train / Test / External atoms in display order for the subset combo."""
    atoms = _atomic_splits_from_subset_key(subset_key)
    return tuple(name for name in ('train', 'test', 'external') if name in atoms)


def _aft_subsets_for_display(subset_key: str) -> Tuple[str, ...]:
    """Train / Test / External atoms for AFT QQ, P-P, and accelerated timeline."""
    return ordered_splits_from_subset_key(subset_key)


def _calibration_subsets_for_display(subset_key: str) -> Tuple[str, ...]:
    """Train / Test / External atoms to load for the Calibration plot."""
    atoms = _atomic_splits_from_subset_key(subset_key)
    return tuple(name for name in ('train', 'test', 'external') if name in atoms)


def _censoring_subsets_for_display(subset_key: str) -> Tuple[str, ...]:
    """Train / Test / External atoms for the right-censoring timeline."""
    atoms = _atomic_splits_from_subset_key(subset_key)
    return tuple(name for name in ('train', 'test', 'external') if name in atoms)


def _primary_calibration_subset(subset_key: str) -> str:
    """Single cache to redraw live; combined keys keep Test when present."""
    subsets = _calibration_subsets_for_display(subset_key)
    if not subsets:
        return 'test'
    if len(subsets) == 1:
        return subsets[0]
    if 'test' in subsets:
        return 'test'
    return subsets[0]


def titled_splits_for_subset_key(subset_key: str) -> Tuple[str, ...]:
    """Display splits for Results to display: ('Train',), ('Test',), ('Train', 'Test'), ..."""
    atoms = _atomic_splits_from_subset_key(subset_key)
    labels = {'train': 'Train', 'test': 'Test', 'external': 'External'}
    return tuple(labels[name] for name in ('train', 'test', 'external') if name in atoms)


def analyzer_subset_for_subset_key(subset_key: str) -> str:
    """Split the analyzer text describes: the held-out one (Test, else External) when
    several splits are shown; Train only when it is the only one."""
    shown = [name.lower() for name in titled_splits_for_subset_key(subset_key)] or ['test']
    return next((k for k in ('test', 'external') if k in shown), shown[0])


CALIBRATION_METRIC_BAR_CATEGORIES = frozenset({
    'mean_calibration', 'calibration_slope', 'ici',
})


def calibration_metric_bar_needs_multi_split(subset_key: str) -> bool:
    """Single Pipeline calibration bars need 2+ cohorts to be meaningful."""
    return len(titled_splits_for_subset_key(subset_key)) < 2


def show_calibration_metric_multi_split_prompt(fig, *, font_size: Optional[int] = None) -> bool:
    """Placeholder when Results to display selects only one cohort."""
    fig.clear()
    ax = fig.add_subplot(111)
    fs = int(font_size) if font_size is not None else 11
    ax.text(
        0.5, 0.5,
        'Select at least two cohorts in Results to display\n'
        '(e.g. Train vs Test, Test vs External)\n'
        'to compare calibration metrics across splits.',
        ha='center', va='center', transform=ax.transAxes, fontsize=fs,
        color=_theme_muted_text(), wrap=True,
    )
    ax.axis('off')
    _apply_survival_figure_theme(fig)
    return True


def survival_plot_supported_for_subset(category: str, subset_key: str) -> bool:
    """True when Results to display overlaps the splits this plot can show."""
    return bool(
        _atomic_splits_from_subset_key(subset_key)
        & atomic_splits_for_survival_plot(category)
    )


_KM_RESOLVED_CATEGORIES = frozenset({
    'km_train', 'km_test', 'km_both', 'km_external', 'km_test_external',
    'km_train_external', 'km_all',
})
_NA_RESOLVED_CATEGORIES = frozenset({
    'na_train', 'na_test', 'na_both', 'na_external', 'na_test_external',
    'na_train_external', 'na_all',
})
_KM_NA_LIVE_CATEGORIES = _KM_RESOLVED_CATEGORIES | _NA_RESOLVED_CATEGORIES | frozenset({'km', 'na'})


def _descriptive_splits_for_category(category: str) -> Tuple[str, ...]:
    """Train / Test / External atoms for a resolved KM or NA category."""
    cat = (category or '').strip().lower().replace('_selected', '')
    return {
        'km_train': ('train',),
        'km_test': ('test',),
        'km': ('test',),
        'km_external': ('external',),
        'km_both': ('train', 'test'),
        'km_test_external': ('test', 'external'),
        'km_train_external': ('train', 'external'),
        'km_all': ('train', 'test', 'external'),
        'na_train': ('train',),
        'na_test': ('test',),
        'na': ('test',),
        'na_external': ('external',),
        'na_both': ('train', 'test'),
        'na_test_external': ('test', 'external'),
        'na_train_external': ('train', 'external'),
        'na_all': ('train', 'test', 'external'),
    }.get(cat, ())


def resolve_survival_category_for_split(category: str, subset_key: str) -> str:
    """Map Results-to-display combo onto the renderer category (like classification)."""
    cat = (category or '').strip().lower().replace('_selected', '')
    sk = _normalize_survival_subset_key(subset_key)
    if cat in ('km',) or (cat.startswith('km') and cat not in _KM_RESOLVED_CATEGORIES):
        return {
            'train': 'km_train',
            'train_test': 'km_both',
            'external': 'km_external',
            'test_external': 'km_test_external',
            'train_external': 'km_train_external',
            'train_test_external': 'km_all',
        }.get(sk, 'km_test')
    if cat in ('na',) or (cat.startswith('na') and cat not in _NA_RESOLVED_CATEGORIES):
        return {
            'train': 'na_train',
            'train_test': 'na_both',
            'external': 'na_external',
            'test_external': 'na_test_external',
            'train_external': 'na_train_external',
            'train_test_external': 'na_all',
        }.get(sk, 'na_test')
    if cat == 'risk_distribution':
        return {
            'train': 'risk_hist_train',
            'train_test': 'risk_comparison',
            'external': 'risk_hist_external',
            'test_external': 'risk_hist_test_external',
            'train_external': 'risk_hist_train_external',
            'train_test_external': 'risk_hist_all',
        }.get(sk, 'risk_hist_test')
    if cat == 'calibration_horizon':
        return {
            'train': 'calibration_horizon_train',
            'train_test': 'calibration_horizon_both',
            'external': 'calibration_horizon_external',
            'test_external': 'calibration_horizon_test_external',
            'train_external': 'calibration_horizon_train_external',
            'train_test_external': 'calibration_horizon_all',
        }.get(sk, 'calibration_horizon_test')
    if cat == 'td_auc_horizon':
        return {
            'train': 'td_auc_horizon_train',
            'train_test': 'td_auc_horizon_both',
            'external': 'td_auc_horizon_external',
            'test_external': 'td_auc_horizon_test_external',
            'train_external': 'td_auc_horizon_train_external',
            'train_test_external': 'td_auc_horizon_all',
        }.get(sk, 'td_auc_horizon_test')
    return cat


def survival_split_footnote(category: str, subset_key: str) -> Optional[str]:
    """Explain when a plot is tied to train or test by design."""
    cat = (category or '').strip().lower().replace('_selected', '')
    sk = _normalize_survival_subset_key(subset_key)
    if cat in SURVIVAL_TEST_ONLY_CATEGORIES:
        return (
            'This diagnostic is generated on the test cohort (held-out evaluation). '
            'Choose Test (or Test & External) in Results to display.'
        )
    if cat == 'risk_km' and sk in ('train', 'test', 'external'):
        return (
            'Risk groups are defined by the training-set median predicted risk, '
            'then applied to the displayed cohort. Use Results to display to switch Train / Test / External.'
        )
    if cat == 'risk_km' and sk == 'train_test':
        return (
            'Risk-group KM compares low vs high predicted risk on train and test, '
            'using the training-set median as the cut for both cohorts.'
        )
    if cat == 'risk_km' and sk == 'test_external':
        return (
            'Risk-group KM on held-out test and external validation cohorts, '
            'split at the training-set median risk. '
            'External plots are saved under external_folder/{model}/.'
        )
    if cat == 'risk_km' and sk == 'train_external':
        return (
            'Risk-group KM on train and external validation cohorts, '
            'split at the training-set median risk. '
            'External plots are saved under external_folder/{model}/.'
        )
    if cat in SURVIVAL_TEST_ONLY_CATEGORIES and sk == 'external':
        return (
            'This diagnostic is generated on the external validation cohort. '
            'External plots are saved under external_folder/{model}/.'
        )
    return None

CATEGORY_MODEL_FILTER = {
    'km': frozenset({'Kaplan-Meier'}),
    'na': frozenset({'Nelson-Aalen'}),
}

# Chart types that need only one selected pipeline (saved PNG is per combo).
SINGLE_PIPELINE_CHART_TYPES = frozenset({
    'km_curves', 'km_curves_selected',
    'km_train', 'km_train_selected',
    'km_test', 'km_test_selected',
    'km_both', 'km_both_selected',
    'km_external', 'km_external_selected',
    'km_test_external', 'km_test_external_selected',
    'km_train_external', 'km_train_external_selected',
    'km_all', 'km_all_selected',
    'na_curves', 'na_curves_selected',
    'na_train', 'na_train_selected',
    'na_test', 'na_test_selected',
    'na_both', 'na_both_selected',
    'na_external', 'na_external_selected',
    'na_test_external', 'na_test_external_selected',
    'na_train_external', 'na_train_external_selected',
    'na_all', 'na_all_selected',
    'risk_km', 'risk_km_selected',
    'calibration', 'calibration_selected',
    'censoring_timeline', 'censoring_timeline_selected',
    'aft_qq', 'aft_qq_selected',
    'aft_probability', 'aft_probability_selected',
    'aft_timeline', 'aft_timeline_selected',
    'aft_diagnostics', 'aft_diagnostics_selected',
    'all_pipeline_plots', 'all_pipeline_plots_selected',
})

ARTIFACT_CHART_TYPES = SINGLE_PIPELINE_CHART_TYPES
ARTIFACT_SINGLE_PIPELINE_CHARTS = SINGLE_PIPELINE_CHART_TYPES


def results_root_from_gui(parent) -> Optional[str]:
    """Directory containing Final_Results.csv and per-model pipeline folders."""
    path = getattr(parent, 'results_file_path', None)
    if path and os.path.isfile(path):
        return os.path.dirname(os.path.abspath(path))
    out = getattr(parent, 'output_dir', None) or ''
    if out and os.path.isdir(out):
        return os.path.abspath(out)
    return None


def pipeline_id_from_csv_row(data: Dict[str, Any], mode: str = 'survival') -> str:
    mode_key = normalize_results_mode(mode)
    return safe_pipeline_filename_stem(prepare_pipeline_row_data(data), mode_key)


def pipeline_display_label(data: Dict[str, Any], mode: str = 'survival') -> str:
    return format_results_pipeline_header(data, mode)


# Pipeline dimensions a Compare-Pipelines chart can vary across.
SURVIVAL_PIPELINE_DIMENSIONS: Tuple[Tuple[str, str], ...] = (
    ('Survival Model', 'Model'),
    ('Feature Selection', 'Feature Selection'),
    ('Dimensionality Reduction', 'Dimensionality Reduction'),
    ('Scaling Method', 'Scaling'),
    ('Imputation Algorithm', 'Imputation'),
    ('Cleaning Method', 'Cleaning'),
)
SURVIVAL_PIPELINE_DIMENSION_LABELS: Dict[str, str] = dict(SURVIVAL_PIPELINE_DIMENSIONS)

SURVIVAL_PIPELINE_CAPTION_DIMENSION_ORDER: Tuple[str, ...] = (
    'Cleaning Method',
    'Imputation Algorithm',
    'Scaling Method',
    'Feature Selection',
    'Dimensionality Reduction',
    'Survival Model',
)

# Constant value meaning a stage did nothing; reads as "no X" in the caption.
SURVIVAL_PIPELINE_NO_OP_DISPLAY_VALUES: Dict[str, str] = {
    'Cleaning Method': 'No cleaning',
    'Scaling Method': 'No scaling',
    'Feature Selection': 'No selection',
    'Dimensionality Reduction': 'No DR',
}


def survival_pipeline_dimension_values(df) -> Dict[str, List[str]]:
    """Distinct display-formatted values per survival pipeline dimension present in ``df``."""
    values: Dict[str, List[str]] = {}
    if df is None or getattr(df, 'empty', True):
        return values
    for column, _label in SURVIVAL_PIPELINE_DIMENSIONS:
        if column not in df.columns:
            continue
        seen: List[str] = []
        seen_set = set()
        for raw in df[column]:
            display = format_pipeline_component_display(raw, column=column, mode='survival')
            if not display or display == 'N/A':
                continue
            if display not in seen_set:
                seen_set.add(display)
                seen.append(display)
        if seen:
            values[column] = seen
    return values


def survival_pipeline_constant_dimensions(dim_values: Dict[str, List[str]]) -> Dict[str, str]:
    """Dimensions with exactly one distinct value across every compared pipeline."""
    return {dim: values[0] for dim, values in dim_values.items() if len(values) == 1}


def survival_pipeline_constant_dimensions_caption(constant: Dict[str, str]) -> str:
    """Gray caption sentence for dimensions that never varied, or ''."""
    if not constant:
        return ''
    ordered_dims = [
        dim for dim in SURVIVAL_PIPELINE_CAPTION_DIMENSION_ORDER if dim in constant
    ]
    parts = []
    for dim in ordered_dims:
        value = constant[dim]
        label = SURVIVAL_PIPELINE_DIMENSION_LABELS.get(dim, dim)
        if SURVIVAL_PIPELINE_NO_OP_DISPLAY_VALUES.get(dim) == value:
            parts.append(f'no {label}')
        else:
            parts.append(f'{value} for {label}')
    if len(parts) == 1:
        joined = parts[0]
    elif len(parts) == 2:
        joined = f'{parts[0]} and {parts[1]}'
    else:
        joined = ', '.join(parts[:-1]) + f', and {parts[-1]}'
    return f'All pipelines used {joined}.'


def combo_key_from_row(data: Dict[str, Any]) -> str:
    """Same label stem used when saving descriptive KM/NA plots during search."""
    return ' '.join(
        str(data.get(col, '') or '')
        for col in ('Feature Selection', 'Scaling Method', 'Imputation Algorithm')
    ).strip()


def sanitize_plot_title(title: str) -> str:
    try:
        from survival_plots import SurvivalPlots
        return SurvivalPlots.sanitize_plot_title(title)
    except ImportError:
        return ''.join(c if c.isalnum() or c in ' _-' else '_' for c in str(title))[:80]


def dimensionality_reduction_from_row(data: Dict[str, Any]) -> str:
    """DR method of a results row; ``None`` when absent / NA (pre-DR results)."""
    import pandas as pd

    raw = data.get('Dimensionality Reduction')
    if raw is None:
        return 'None'
    try:
        if pd.isna(raw):
            return 'None'
    except (TypeError, ValueError):
        pass
    return str(raw).strip() or 'None'


def storage_id_from_row(data: Dict[str, Any]) -> str:
    from survival_model_export import pipeline_storage_id
    return pipeline_storage_id(
        str(data.get('Survival Model', '') or ''),
        str(data.get('Feature Selection', '') or ''),
        str(data.get('Scaling Method', '') or ''),
        str(data.get('Imputation Algorithm', '') or ''),
        dimensionality_reduction=dimensionality_reduction_from_row(data),
    )


def model_dir_for_row(data: Dict[str, Any], results_root: str) -> Optional[str]:
    model = str(data.get('Survival Model', '') or '')
    if not model:
        return None
    path = os.path.join(results_root, model)
    return path if os.path.isdir(path) else None


def _png_match_tags(data: Dict[str, Any]) -> List[str]:
    """
    Filename stems for matching saved descriptive KM/NA PNGs.

    Only the full combo stem and storage id are used, never lone FS/scaling/
    imputation tokens, which would match other pipeline combinations.
    """
    tags: List[str] = []
    combo = combo_key_from_row(data)
    if combo:
        tags.append(sanitize_plot_title(combo))
    try:
        sid = storage_id_from_row(data)
        if sid:
            tags.append(sid)
    except Exception:
        pass
    return tags


def _resolve_png(
    model_dir: str,
    exact_name: str,
    prefix: str,
    tags: Sequence[str],
) -> Optional[str]:
    """Return exact path if present, else best PNG matching *prefix* + combo/id tags."""
    if not model_dir or not os.path.isdir(model_dir):
        return None
    exact = os.path.join(model_dir, exact_name)
    if os.path.isfile(exact):
        return exact

    normalized = [sanitize_plot_title(t) for t in tags if t]
    if not normalized:
        # Without combo/id tags, only accept a unique prefix match.
        prefix_matches = [
            os.path.join(model_dir, fn)
            for fn in sorted(os.listdir(model_dir))
            if fn.lower().endswith('.png') and fn.startswith(prefix)
        ]
        return prefix_matches[0] if len(prefix_matches) == 1 else None

    candidates: List[Tuple[int, str]] = []
    for fn in sorted(os.listdir(model_dir)):
        if not fn.lower().endswith('.png') or not fn.startswith(prefix):
            continue
        path = os.path.join(model_dir, fn)
        score = 0
        for tag in normalized:
            if tag and tag in fn:
                score += len(tag)
        if score > 0:
            candidates.append((score, path))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    return None


def _aft_model_allowed(model: str) -> bool:
    name = str(model or '').strip()
    if not name:
        return False
    compact = name.lower().replace('_', ' ').replace('-', ' ')
    try:
        from survival_config import LIFELINES_AFT_MODEL_NAMES
        if name in LIFELINES_AFT_MODEL_NAMES:
            return True
        for canonical in LIFELINES_AFT_MODEL_NAMES:
            canon = canonical.lower()
            if compact == canon or compact == canon.replace(' aft', ''):
                return True
    except ImportError:
        pass
    if 'aft' in compact:
        return True
    return name in ('WbAFT', 'LnAFT', 'LLAFT')


def _aft_plot_spec_for_category(
    category: str,
    storage_id: str,
    subset: str = 'train',
) -> Optional[Tuple[str, str, str]]:
    """Return (label, exact_png, prefix) for one AFT diagnostic category and split."""
    subset = (subset or 'train').strip().lower() or 'train'
    specs = {
        'aft_qq': (
            f'AFT QQ ({subset})',
            f'aft_qq_{subset}_{storage_id}.png',
            f'aft_qq_{subset}_',
        ),
        'aft_probability': (
            f'AFT probability P–P ({subset})',
            f'aft_probability_pp_{subset}_{storage_id}.png',
            f'aft_probability_pp_{subset}_',
        ),
        'aft_timeline': (
            f'AFT accelerated timeline ({subset})',
            f'aft_accelerated_timeline_{subset}_{storage_id}.png',
            f'aft_accelerated_timeline_{subset}_',
        ),
    }
    return specs.get((category or '').strip().lower())


def _category_root_for_model_filter(category: str) -> str:
    """Normalize a plot category to the button / availability root key."""
    cat = (category or '').strip().lower().replace('_selected', '')
    if cat.startswith('km'):
        return 'km'
    if cat.startswith('na'):
        return 'na'
    for root in ('aft_qq', 'aft_probability', 'aft_timeline'):
        if cat == root or cat.startswith(f'{root}_'):
            return root
    # Side-by-Side snapshots resolve td_auc_horizon to td_auc_horizon_test / _both / ...
    if cat.startswith('td_auc_horizon'):
        return 'td_auc_horizon'
    if cat.startswith('calibration_horizon'):
        return 'calibration_horizon'
    if cat.startswith('risk_hist') or cat in ('risk_comparison',):
        return 'risk_distribution'
    return cat


def _model_allowed_for_category(model: str, category: str) -> bool:
    """True when *model* exposes *category* on Survival Models / Side by Side."""
    model = str(model or '').strip()
    if not model:
        return False
    root = _category_root_for_model_filter(category)
    if root == 'km':
        return model == 'Kaplan-Meier'
    if root == 'na':
        return model == 'Nelson-Aalen'
    allowed = CATEGORY_MODEL_FILTER.get(root)
    if allowed is not None:
        return model in allowed
    specs = plot_button_specs_for_model(model)
    return any(spec[4] == root for spec in specs)


def aft_plot_display_name(category: str) -> str:
    cat = _category_root_for_model_filter(category)
    return {
        'aft_qq': 'AFT QQ',
        'aft_probability': 'AFT Probability P–P',
        'aft_timeline': 'AFT Accelerated Timeline',
    }.get(cat, 'AFT diagnostic')


def side_by_side_plot_display_name(category: str) -> str:
    """Short UI label for a Side-by-Side plot category."""
    root = _category_root_for_model_filter(category)
    if root.startswith('aft'):
        return aft_plot_display_name(root)
    for probe in (
        'Cox Proportional Hazards',
        'Weibull AFT',
        'Kaplan-Meier',
        'Nelson-Aalen',
    ):
        for spec in plot_button_specs_for_model(probe):
            if spec[4] == root:
                return str(spec[0])
    return root.replace('_', ' ').title()


def _format_model_name_list(models: Sequence[str]) -> str:
    names = [str(m).strip() for m in models if str(m).strip()]
    if not names:
        return ''
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f'{names[0]} and {names[1]}'
    return f'{", ".join(names[:-1])}, and {names[-1]}'


def aft_plot_unavailable_message(category: str, model: str = '') -> str:
    """User-facing reason an AFT diagnostic cannot be drawn for this model."""
    label = aft_plot_display_name(category)
    model_txt = str(model or '').strip()
    extra = f'\n\nThis combination uses {model_txt}.' if model_txt else ''
    return (
        f'{label} is only available for Weibull AFT, Log-Normal AFT, '
        f'and Log-Logistic AFT models.{extra}'
    )


def side_by_side_unavailable_models_message(
    category: str,
    models: Sequence[str],
) -> str:
    """One consolidated note for models that cannot generate *category*."""
    names = [str(m).strip() for m in models if str(m).strip()]
    if not names:
        return ''
    root = _category_root_for_model_filter(category)
    label = side_by_side_plot_display_name(category)
    models_txt = _format_model_name_list(names)
    if root in ('aft_qq', 'aft_probability', 'aft_timeline'):
        return (
            f'{label} is only available for Weibull AFT, Log-Normal AFT, '
            f'and Log-Logistic AFT models.\n\n'
            f'Not available for {models_txt}.'
        )
    return f'{label} is not available for {models_txt}.'


def partition_side_by_side_pipeline_rows(
    pipeline_rows: Sequence[Dict[str, Any]],
    category: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Split Side-by-Side rows into plottable combos vs unsupported models.

    Returns ``(available_rows, unsupported_model_names)``. Unsupported names
    are unique and keep first-seen order. Descriptive KM/NA categories still
    drop rows for the other descriptive estimator.
    """
    cat = (category or '').strip().lower()
    wanted_descriptive = descriptive_model_name_for_category(cat)
    available: List[Dict[str, Any]] = []
    unsupported: List[str] = []
    seen_unsupported: set = set()
    for row in pipeline_rows or ():
        data = (row.get('data') if isinstance(row, dict) else None) or {}
        model = str(
            data.get('Survival Model') or data.get('Model') or '',
        ).strip()
        if wanted_descriptive and model != wanted_descriptive:
            continue
        if _model_allowed_for_category(model, cat):
            available.append(row)  # type: ignore[arg-type]
            continue
        if model and model not in seen_unsupported:
            seen_unsupported.add(model)
            unsupported.append(model)
    return available, unsupported


def _descriptive_png_specs(
    data: Dict[str, Any],
    results_root: str,
    *,
    model_folder: str,
    train_prefix: str,
    test_prefix: str,
    overlay_prefix: str,
    train_label: str,
    test_label: str,
    overlay_label: str,
    external_prefix: str = '',
    external_label: str = '',
) -> Tuple[str, List[str], List[Tuple[str, str, str]]]:
    model_dir = os.path.join(results_root, model_folder)
    tags = _png_match_tags(data)
    safe = tags[0] if tags else sanitize_plot_title(combo_key_from_row(data))
    specs = [
        (train_label, f'{train_prefix}{safe}.png', train_prefix),
        (test_label, f'{test_prefix}{safe}.png', test_prefix),
        (overlay_label, f'{overlay_prefix}{safe}.png', overlay_prefix),
    ]
    if external_prefix:
        specs.append((
            external_label or f'{model_folder} (External)',
            f'{external_prefix}{safe}.png',
            external_prefix,
        ))
    return model_dir, tags, specs


def _select_descriptive_png_specs(
    category: str,
    family: str,
    all_specs: List[Tuple[str, str, str]],
) -> List[Tuple[str, str, str]]:
    train, test, overlay = all_specs[0], all_specs[1], all_specs[2]
    external = all_specs[3] if len(all_specs) > 3 else None
    if category == f'{family}_train':
        return [train]
    if category == f'{family}_test':
        return [test]
    if category == f'{family}_both':
        return [overlay]
    if category == f'{family}_external':
        return [external] if external else []
    if category == f'{family}_test_external':
        specs = [test]
        if external:
            specs.append(external)
        return specs
    if category == f'{family}_all':
        specs = [train, test]
        if external:
            specs.append(external)
        return specs
    return list(all_specs)


def plot_paths_for_category(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    *,
    subset_key: str = 'train_test',
) -> List[Tuple[str, str]]:
    """
    Return ordered (label, absolute path) pairs for one CSV row and plot category.
    Missing files are omitted.
    """
    category = (category or '').strip().lower()

    if category.startswith('km'):
        model_dir, tags, all_specs = _descriptive_png_specs(
            data, results_root,
            model_folder='Kaplan-Meier',
            train_prefix='KM_train_',
            test_prefix='KM_test_',
            overlay_prefix='KM_train_vs_test_',
            train_label='Kaplan–Meier (Train)',
            test_label='Kaplan–Meier (Test)',
            overlay_label='Kaplan–Meier — Train vs Test',
            external_prefix='KM_external_',
            external_label='Kaplan–Meier (External)',
        )
        specs = _select_descriptive_png_specs(category, 'km', all_specs)
        return [
            (label, path)
            for label, exact, prefix in specs
            if (path := _resolve_png(model_dir, exact, prefix, tags))
        ]

    if category.startswith('na'):
        model_dir, tags, all_specs = _descriptive_png_specs(
            data, results_root,
            model_folder='Nelson-Aalen',
            train_prefix='NA_train_',
            test_prefix='NA_test_',
            overlay_prefix='NA_train_vs_test_',
            train_label='Nelson–Aalen (Train)',
            test_label='Nelson–Aalen (Test)',
            overlay_label='Nelson–Aalen — Train vs Test',
            external_prefix='NA_external_',
            external_label='Nelson–Aalen (External)',
        )
        specs = _select_descriptive_png_specs(category, 'na', all_specs)
        return [
            (label, path)
            for label, exact, prefix in specs
            if (path := _resolve_png(model_dir, exact, prefix, tags))
        ]

    model = str(data.get('Survival Model', '') or '')
    model_dir = model_dir_for_row(data, results_root)
    sid = storage_id_from_row(data)
    sk = _normalize_survival_subset_key(subset_key)

    def _collect_subset_pngs(
        entries: Sequence[Tuple[str, str, str, str]],
    ) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for label, subset, exact, prefix in entries:
            folder = plot_folder_for_subset(data, results_root, subset)
            if not folder:
                continue
            path = _resolve_png(folder, exact, prefix, [sid])
            if path:
                out.append((label, path))
        return out

    if category == 'risk_km':
        if sk == 'train_test':
            return _collect_subset_pngs((
                ('Risk-group KM (train)', 'train', f'risk_group_km_train_{sid}.png', 'risk_group_km_train_'),
                ('Risk-group KM (test)', 'test', f'risk_group_km_test_{sid}.png', 'risk_group_km_test_'),
            ))
        if sk == 'train_test_external':
            return _collect_subset_pngs((
                ('Risk-group KM (train)', 'train', f'risk_group_km_train_{sid}.png', 'risk_group_km_train_'),
                ('Risk-group KM (test)', 'test', f'risk_group_km_test_{sid}.png', 'risk_group_km_test_'),
                ('Risk-group KM (external)', 'external', f'risk_group_km_external_{sid}.png', 'risk_group_km_external_'),
            ))
        if sk == 'test_external':
            return _collect_subset_pngs((
                ('Risk-group KM (test)', 'test', f'risk_group_km_test_{sid}.png', 'risk_group_km_test_'),
                ('Risk-group KM (external)', 'external', f'risk_group_km_external_{sid}.png', 'risk_group_km_external_'),
            ))
        if sk == 'train_external':
            return _collect_subset_pngs((
                ('Risk-group KM (train)', 'train', f'risk_group_km_train_{sid}.png', 'risk_group_km_train_'),
                ('Risk-group KM (external)', 'external', f'risk_group_km_external_{sid}.png', 'risk_group_km_external_'),
            ))
        if sk == 'train':
            return _collect_subset_pngs((
                ('Risk-group KM (train)', 'train', f'risk_group_km_train_{sid}.png', 'risk_group_km_train_'),
            ))
        if sk == 'external':
            return _collect_subset_pngs((
                ('Risk-group KM (external)', 'external', f'risk_group_km_external_{sid}.png', 'risk_group_km_external_'),
            ))
        return _collect_subset_pngs((
            ('Risk-group KM (test)', 'test', f'risk_group_km_test_{sid}.png', 'risk_group_km_test_'),
        ))

    if category == 'calibration':
        subsets = _calibration_subsets_for_display(sk)
        if not subsets:
            subsets = ('test',)
        return _collect_subset_pngs(tuple(
            (f'Calibration ({sub})', sub, f'calibration_{sub}_{sid}.png', f'calibration_{sub}_')
            for sub in subsets
        ))

    if category == 'censoring_timeline':
        out: List[Tuple[str, str]] = []
        subsets = _censoring_subsets_for_display(sk)
        for subset in subsets:
            path = resolve_censoring_timeline_png(results_root, subset, data)
            if path:
                out.append((f'Right censoring timeline ({subset})', path))
        return out

    if not model_dir:
        return []

    if category in ('aft_qq', 'aft_probability', 'aft_timeline'):
        if not _aft_model_allowed(model):
            return []
        out_aft: List[Tuple[str, str]] = []
        for subset in _aft_subsets_for_display(sk):
            aft_spec = _aft_plot_spec_for_category(category, sid, subset)
            if not aft_spec:
                continue
            folder = plot_folder_for_subset(data, results_root, subset)
            if not folder:
                continue
            label, exact, prefix = aft_spec
            path = _resolve_png(folder, exact, prefix, _png_match_tags(data))
            if path:
                out_aft.append((label, path))
        return out_aft
    elif category == 'aft':
        if not _aft_model_allowed(model):
            return []
        out_aft: List[Tuple[str, str]] = []
        for cat in ('aft_qq', 'aft_probability', 'aft_timeline'):
            out_aft.extend(plot_paths_for_category(
                data, results_root, cat, subset_key=subset_key,
            ))
        return out_aft
    elif category == 'calibration_metrics' or category in CALIBRATION_METRIC_CATEGORIES:
        out_cal: List[Tuple[str, str]] = []
        metric_spec = calibration_metric_spec_for_category(category)
        if metric_spec is not None:
            metric_name, _ideal, fname = metric_spec
            path = os.path.join(model_dir, fname)
            if os.path.isfile(path):
                out_cal.append((f'{metric_name} (across pipelines)', path))
            return out_cal

        tagged_summary = os.path.join(model_dir, f'calibration_metrics_summary_{sid}.png')
        if os.path.isfile(tagged_summary):
            out_cal.append(('Calibration metrics (train/test/external)', tagged_summary))
        for horizon_split in ('test', 'train'):
            tagged_h = os.path.join(
                model_dir, f'calibration_horizon_profile_{horizon_split}_summary_{sid}.png',
            )
            if os.path.isfile(tagged_h):
                out_cal.append((f'Calibration by horizon ({horizon_split})', tagged_h))
        for _key, metric_name, fname, _ideal in CALIBRATION_METRIC_VIZ_SPECS:
            path = os.path.join(model_dir, fname)
            if os.path.isfile(path):
                out_cal.append((f'{metric_name} (across pipelines)', path))
        return out_cal
    elif category in CALIBRATION_HORIZON_CATEGORIES:
        out_h: List[Tuple[str, str]] = []
        split = calibration_horizon_split_for_category(category)
        splits = ('train', 'test') if split is None else (split.lower(),)
        for horizon_split in splits:
            tagged_h = os.path.join(
                model_dir, f'calibration_horizon_profile_{horizon_split}_summary_{sid}.png',
            )
            if os.path.isfile(tagged_h):
                out_h.append((f'Calibration by horizon ({horizon_split})', tagged_h))
            else:
                # Untagged fallback from older runs
                legacy = os.path.join(
                    model_dir, f'calibration_horizon_profile_{horizon_split}_summary.png',
                )
                if os.path.isfile(legacy):
                    out_h.append((f'Calibration by horizon ({horizon_split})', legacy))
        return out_h
    elif category == 'all':
        out: List[Tuple[str, str]] = []
        if model in DESCRIPTIVE_MODELS:
            cat = 'km' if model == 'Kaplan-Meier' else 'na'
            out.extend(plot_paths_for_category(data, results_root, cat))
        else:
            extra = (
                'censoring_timeline', 'risk_km', 'calibration',
                'calibration_metrics',
                'calibration_horizon_both',
                'aft_qq', 'aft_probability', 'aft_timeline',
            )
            for cat in extra:
                out.extend(plot_paths_for_category(data, results_root, cat))
        return out
    else:
        return []

    return [
        (label, path)
        for label, exact, prefix in specs
        if (path := _resolve_png(model_dir, exact, prefix, [sid]))
    ]


def collect_gallery_entries(
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    category: str,
    *,
    subset_key: str = 'train_test',
) -> List[Tuple[str, str]]:
    """Build (panel title, png path) list for all CSV rows in *pipeline_results*."""
    entries: List[Tuple[str, str]] = []
    seen_paths: set = set()

    for result in pipeline_results:
        if result.get('type') != 'csv':
            continue
        data = result['data']
        model = str(data.get('Survival Model', '') or '')
        if not _model_allowed_for_category(model, category):
            continue
        for _label, path in plot_paths_for_category(
            data, results_root, category, subset_key=subset_key,
        ):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            # Saved PNGs already include their own title; avoid duplicate matplotlib labels.
            entries.append(('', path))
    return entries


def _first_csv_row(
    pipeline_results: Sequence[Dict[str, Any]],
    category: str,
) -> Optional[Dict[str, Any]]:
    for result in pipeline_results:
        if result.get('type') != 'csv':
            continue
        data = result['data']
        model = str(data.get('Survival Model', '') or '')
        if not _model_allowed_for_category(model, category):
            continue
        return data
    return None


CALIBRATION_HORIZON_CHOICES: Tuple[Tuple[str, float], ...] = (
    ('30d (t=30d)', 30.0),
    ('90d (t=90d)', 90.0),
    ('180d (t=180d)', 180.0),
    ('1y (t=365d)', 365.0),
    ('2y (t=730d)', 730.0),
    ('3y (t=1095d)', 1095.0),
    ('4y (t=1460d)', 1460.0),
    ('5y (t=1825d)', 1825.0),
)
CALIBRATION_ALL_LABEL = 'All'
CALIBRATION_ALL_IN_ONE_LABEL = 'All in One'
CALIBRATION_METRIC_AVERAGE_LABEL = 'Average'


def calibration_horizon_choice_label(days: float) -> str:
    """Combo label like ``1y (t=365d)`` for a horizon in days."""
    t = float(days)
    try:
        from survival_config import label_for_eval_time_days
        short = label_for_eval_time_days(t)
    except ImportError:
        short = f'{int(t)}d' if abs(t - int(t)) < 1e-6 else f'{t:.0f}d'
    day_txt = str(int(t)) if abs(t - int(t)) < 1e-6 else f'{t:.1f}'
    return f'{short} (t={day_txt}d)'


def calibration_horizon_choices_for_times(
    eval_times: Optional[Sequence[float]] = None,
) -> List[Tuple[str, float]]:
    """Build (label, days) choices from a run's eval_times, else the static preset list."""
    if eval_times is not None:
        times = np.asarray(eval_times, dtype=float).ravel()
        times = times[np.isfinite(times)]
        if times.size:
            return [(calibration_horizon_choice_label(t), float(t)) for t in times]
    return list(CALIBRATION_HORIZON_CHOICES)


def calibration_horizon_combo_labels(
    eval_times: Optional[Sequence[float]] = None,
) -> List[str]:
    choices = calibration_horizon_choices_for_times(eval_times)
    return (
        [label for label, _ in choices]
        + [CALIBRATION_ALL_LABEL, CALIBRATION_ALL_IN_ONE_LABEL]
    )


def default_calibration_horizon_selection(
    eval_times: Optional[Sequence[float]] = None,
) -> str:
    """Preferred default combo text for a run (prefer the 1-year horizon when present)."""
    choices = calibration_horizon_choices_for_times(eval_times)
    if not choices:
        return '1y (t=365d)'
    for label, days in choices:
        if abs(float(days) - 365.0) < 1.0:
            return label
    return choices[0][0]


def event_risk_horizon_combo_labels(
    eval_times: Optional[Sequence[float]] = None,
) -> List[str]:
    """Time combo for event-risk histograms: one horizon, no All overlay."""
    return [label for label, _ in calibration_horizon_choices_for_times(eval_times)]


def _combo_label_from_short_horizon(short: str) -> str:
    """Map CSV tokens like ``1y`` / ``30d`` to combo labels like ``1y (t=365d)``."""
    text = (short or '').strip()
    if not text:
        return text
    if '(t=' in text:
        return text
    try:
        from survival_config import (
            DEFAULT_EVAL_TIME_LABELS,
            DEFAULT_EVAL_TIMES,
            SHORT_TERM_EVAL_TIME_LABELS,
            SHORT_TERM_EVAL_TIMES,
        )
        pairs = list(zip(DEFAULT_EVAL_TIMES, DEFAULT_EVAL_TIME_LABELS)) + list(
            zip(SHORT_TERM_EVAL_TIMES, SHORT_TERM_EVAL_TIME_LABELS),
        )
        for days, lab in pairs:
            if str(lab).lower() == text.lower():
                return calibration_horizon_choice_label(float(days))
    except ImportError:
        pass
    m = re.match(r'^(\d+(?:\.\d+)?)([dy])$', text, flags=re.IGNORECASE)
    if m:
        n = float(m.group(1))
        days = n * 365.0 if m.group(2).lower() == 'y' else n
        return calibration_horizon_choice_label(days)
    return text


def calibration_metric_horizon_combo_labels(
    eval_times: Optional[Sequence[float]] = None,
    csv_row: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Time combo for ICI / Mean Cal / Slope bars: Average plus per-horizon."""
    labels = [CALIBRATION_METRIC_AVERAGE_LABEL]
    times_arr = None
    if eval_times is not None:
        times_arr = np.asarray(eval_times, dtype=float).ravel()
        times_arr = times_arr[np.isfinite(times_arr)]
    if times_arr is not None and times_arr.size:
        labels.extend(label for label, _ in calibration_horizon_choices_for_times(times_arr))
        return labels
    if csv_row:
        try:
            from survival_plots import SurvivalPlots
            shorts = SurvivalPlots._horizon_labels_from_metrics(csv_row, 'Test')
            if not shorts:
                shorts = SurvivalPlots._horizon_labels_from_metrics(csv_row, 'Train')
            if not shorts:
                shorts = SurvivalPlots._horizon_labels_from_metrics(csv_row, 'External')
        except Exception:
            shorts = []
        for short in shorts:
            labels.append(_combo_label_from_short_horizon(short))
    return labels


def default_calibration_metric_horizon_selection(
    eval_times: Optional[Sequence[float]] = None,
    csv_row: Optional[Dict[str, Any]] = None,
) -> str:
    """Default ICI / Mean Cal / Slope bar time target: horizon-averaged summary."""
    return CALIBRATION_METRIC_AVERAGE_LABEL


def metric_horizon_key_from_selection(selection: str) -> Optional[str]:
    """CSV horizon token (``1y``) or None for the Average summary columns."""
    text = (selection or '').strip()
    if not text or text == CALIBRATION_METRIC_AVERAGE_LABEL:
        return None
    days = _parse_days_from_horizon_selection(text)
    if days is not None:
        try:
            from survival_config import label_for_eval_time_days
            return label_for_eval_time_days(days)
        except ImportError:
            return calibration_horizon_choice_label(days).split(' ')[0]
    return text


def metric_horizon_title_suffix(selection: str) -> str:
    key = metric_horizon_key_from_selection(selection)
    if key:
        return f' — {key}'
    return ' — Average'


def _parse_days_from_horizon_selection(selection: str) -> Optional[float]:
    """Extract days from labels like ``1y (t=365d)`` or match a static choice."""
    text = (selection or '').strip()
    if not text or text in (CALIBRATION_ALL_LABEL, CALIBRATION_ALL_IN_ONE_LABEL):
        return None
    for label, days in CALIBRATION_HORIZON_CHOICES:
        if label == text:
            return float(days)
    # Dynamic labels: "... (t=NNNd)" or "... (t=NNN.Nd)"
    m = re.search(r'\(t=([0-9]+(?:\.[0-9]+)?)d\)', text, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _nearest_horizon_index(eval_times: Sequence[float], target_days: float) -> Optional[int]:
    times = np.asarray(eval_times, dtype=float).ravel()
    if len(times) == 0:
        return None
    idx = int(np.argmin(np.abs(times - float(target_days))))
    # Allow slightly wider match for auto/custom grids
    tol = max(45.0, 0.05 * abs(float(target_days)))
    if abs(times[idx] - float(target_days)) > tol:
        # Default 1y selection on a short auto/follow-up grid: use nearest stored time.
        if float(target_days) >= 365.0 and float(np.max(times)) + 1.0 < float(target_days):
            return idx
        return None
    return idx


def resolve_calibration_horizon_indices(
    eval_times: Sequence[float],
    selection: str,
) -> List[int]:
    """Map combo-box selection to column indices in *eval_times*."""
    times = np.asarray(eval_times, dtype=float).ravel()
    if times.size == 0:
        return []

    if selection == CALIBRATION_ALL_LABEL:
        # Use every horizon stored for this run (not only the static 1y-5y grid).
        return list(range(int(times.size)))

    target_days = _parse_days_from_horizon_selection(selection)
    if target_days is None:
        # Exact label match against this run's dynamic choices
        for label, days in calibration_horizon_choices_for_times(times):
            if label == selection:
                target_days = days
                break
    if target_days is None:
        return []

    idx = _nearest_horizon_index(times, target_days)
    return [idx] if idx is not None else []


def event_risk_vector_at_horizon(
    survival_probs,
    eval_times,
    selection: str,
) -> Optional[np.ndarray]:
    """``r(T) = 1 - S(T)`` for one combo-box horizon selection."""
    times = np.asarray(eval_times, dtype=float).ravel()
    surv = np.asarray(survival_probs, dtype=float)
    if surv.ndim != 2 or surv.shape[1] != times.size or times.size == 0:
        return None
    sel = (selection or '').strip() or default_calibration_horizon_selection(times)
    indices = resolve_calibration_horizon_indices(times, sel)
    if not indices:
        return None
    col = int(indices[0])
    return np.clip(1.0 - surv[:, col], 0.0, 1.0)


def load_event_risk_cache_for_row(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[Dict[str, np.ndarray]]:
    """Load duration, event, S(t), eval_times for one split."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return None
    folder = plot_folder_for_subset(data, results_root, subset)
    sid = storage_id_from_row(data)
    if not folder or not sid:
        return None
    return SurvivalPlots.load_event_risk_cache(folder, sid, subset=subset)


def load_decision_curve_cache_for_row(
    data: Dict[str, Any],
    results_root: str,
    subset: str,
) -> Optional[Dict[str, np.ndarray]]:
    """Load stacked stdca arrays for one split."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return None
    folder = plot_folder_for_subset(data, results_root, subset)
    sid = storage_id_from_row(data)
    if not folder or not sid:
        return None
    return SurvivalPlots.load_decision_curve_cache(folder, sid, subset=subset)


def decision_curve_payload_at_horizon(
    stacked: Optional[Dict[str, Any]],
    horizon_selection: str,
) -> Optional[Dict[str, Any]]:
    """Single-horizon net-benefit payload from stacked stdca cache."""
    if not stacked:
        return None
    times = np.asarray(stacked.get('eval_times'), dtype=float).ravel()
    sel = (horizon_selection or '').strip() or default_calibration_horizon_selection(times)
    indices = resolve_calibration_horizon_indices(times, sel)
    if not indices:
        return None
    target = float(times[int(indices[0])])
    try:
        from survival_metrics import slice_decision_curve_at_horizon
    except ImportError:
        return None
    return slice_decision_curve_at_horizon(stacked, target)


def decision_curve_eval_times_from_pipeline(
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
) -> List[float]:
    """Eval times from stdca cache, else calibration / event-risk cache."""
    row = _first_csv_row(pipeline_results, 'decision_curve')
    if not row:
        row = _first_csv_row(pipeline_results, 'calibration')
    if row:
        for subset in ('test', 'train', 'external'):
            cache = load_decision_curve_cache_for_row(row, results_root, subset)
            if cache is not None and 'eval_times' in cache:
                times = np.asarray(cache['eval_times'], dtype=float).ravel()
                times = times[np.isfinite(times)]
                if times.size:
                    return [float(t) for t in times]
    return calibration_eval_times_from_pipeline(pipeline_results, results_root)


def event_risk_eval_times_from_pipeline(
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
) -> List[float]:
    """Eval times from event-risk cache, else calibration cache / CSV."""
    row = _first_csv_row(pipeline_results, 'risk_hist_test')
    if not row:
        row = _first_csv_row(pipeline_results, 'calibration')
    if row:
        for subset in ('test', 'train', 'external'):
            cache = load_event_risk_cache_for_row(row, results_root, subset)
            if cache is not None and 'eval_times' in cache:
                times = np.asarray(cache['eval_times'], dtype=float).ravel()
                times = times[np.isfinite(times)]
                if times.size:
                    return [float(t) for t in times]
    return calibration_eval_times_from_pipeline(pipeline_results, results_root)


def calibration_eval_times_from_pipeline(
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    *,
    subset_key: str = 'test',
) -> List[float]:
    """Load eval_times from the first available calibration cache for this results set."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return []
    row = _first_csv_row(pipeline_results, 'calibration')
    if not row:
        # Fall back to Final_Results column when cache is missing
        for r in pipeline_results or []:
            raw = r.get('Eval horizons (days)')
            if raw:
                try:
                    from survival_config import parse_custom_eval_times_days
                    return parse_custom_eval_times_days(str(raw).replace(';', ','))
                except Exception:
                    parts = []
                    for tok in str(raw).replace(';', ',').split(','):
                        tok = tok.strip()
                        if not tok:
                            continue
                        try:
                            parts.append(float(tok))
                        except ValueError:
                            continue
                    return parts
        return []

    sk = _normalize_survival_subset_key(subset_key)
    preferred = [_primary_calibration_subset(sk)]
    for extra in _calibration_subsets_for_display(sk):
        if extra not in preferred:
            preferred.append(extra)
    if 'train' not in preferred:
        preferred.append('train')
    cache = None
    subset = preferred[0]
    model_dir = None
    for candidate in preferred:
        model_dir = plot_folder_for_subset(row, results_root, candidate)
        if not model_dir:
            continue
        cache = SurvivalPlots.load_calibration_cache(
            model_dir, storage_id_from_row(row), subset=candidate,
        )
        if cache is not None:
            subset = candidate
            break
    if not cache or 'eval_times' not in cache:
        return []
    return [float(t) for t in np.asarray(cache['eval_times'], dtype=float).ravel()]


def live_redraw_available(
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    category: str,
) -> bool:
    """True when cached arrays exist for vector restyle (not PNG-only)."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    row = _first_csv_row(pipeline_results, category)
    if not row:
        return False

    cat = (category or '').strip().lower().replace('_selected', '')
    if cat == 'risk_km':
        model_dir = model_dir_for_row(row, results_root)
        if not model_dir:
            return False
        sid = storage_id_from_row(row)
        ext_dir = external_model_dir_for_row(row, results_root)
        return (
            SurvivalPlots.load_risk_km_cache(model_dir, sid, subset='test') is not None
            or SurvivalPlots.load_risk_km_cache(model_dir, sid, subset='train') is not None
            or (
                ext_dir is not None
                and SurvivalPlots.load_risk_km_cache(ext_dir, sid, subset='external') is not None
            )
        )

    if cat in _KM_NA_LIVE_CATEGORIES:
        return SurvivalPlots.load_outcome_cache(results_root) is not None

    if cat == 'censoring_timeline':
        for subset in ('train', 'test', 'external'):
            if load_viz_censoring_cache(results_root, subset, row) is not None:
                return True
        return False

    if cat == 'calibration':
        sid = storage_id_from_row(row)
        for subset in ('train', 'test', 'external'):
            folder = plot_folder_for_subset(row, results_root, subset)
            if folder and SurvivalPlots.load_calibration_cache(folder, sid, subset=subset) is not None:
                return True
        return False

    if cat == 'decision_curve':
        for subset in ('train', 'test', 'external'):
            if load_decision_curve_cache_for_row(row, results_root, subset) is not None:
                return True
        return False

    if cat in ('aft_qq', 'aft_probability', 'aft_timeline'):
        sid = storage_id_from_row(row)
        try:
            from survival_plots import SurvivalPlots
        except ImportError:
            SurvivalPlots = None
        if SurvivalPlots is not None and sid:
            for subset in ('train', 'test', 'external'):
                folder = plot_folder_for_subset(row, results_root, subset)
                if not folder:
                    continue
                if cat == 'aft_qq' and SurvivalPlots.load_aft_qq_cache(
                    folder, sid, subset=subset,
                ) is not None:
                    return True
                if cat == 'aft_probability' and SurvivalPlots.load_aft_probability_cache(
                    folder, sid, subset=subset,
                ) is not None:
                    return True
                if cat == 'aft_timeline' and SurvivalPlots.load_aft_timeline_cache(
                    folder, sid, subset=subset,
                ) is not None:
                    return True
        return load_aft_plot_context(row, results_root) is not None

    return False


def draw_live_calibration_plot(
    fig,
    data: Dict[str, Any],
    results_root: str,
    *,
    horizon_selection: str = '1y (t=365d)',
    subset_key: str = 'test',
    embedded: bool = False,
    curve_mode: str = 'binned',
    n_bins: int = 10,
    color_overrides=None,
    show_whiskers: bool = True,
    show_curve_ci: bool = False,
    show_smooth_curve: bool = True,
    font_size: Optional[int] = None,
) -> bool:
    """Redraw calibration for one horizon or all horizons (KM bins + Cox+RCS)."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    sk = _normalize_survival_subset_key(subset_key)
    subsets = _calibration_subsets_for_display(sk)
    if not subsets:
        subsets = ('test',)

    overlay = horizon_selection == CALIBRATION_ALL_IN_ONE_LABEL
    lookup = CALIBRATION_ALL_LABEL if overlay else horizon_selection
    panels = []
    saw_cache = False
    sid = storage_id_from_row(data)
    for subset in subsets:
        model_dir = plot_folder_for_subset(data, results_root, subset)
        if not model_dir:
            continue
        cache = SurvivalPlots.load_calibration_cache(
            model_dir, sid, subset=subset,
        )
        if not cache:
            continue
        saw_cache = True
        indices = resolve_calibration_horizon_indices(cache['eval_times'], lookup)
        if not indices:
            continue
        panels.append((subset, cache, indices))

    if not panels:
        if saw_cache:
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                f'Horizon "{horizon_selection}" is not available\n'
                'for this pipeline (insufficient follow-up).',
                ha='center', va='center', transform=ax.transAxes, fontsize=11,
            )
            ax.axis('off')
            return True
        return False

    plots = SurvivalPlots()
    overrides = color_overrides or {}
    if len(panels) == 1:
        subset, cache, indices = panels[0]
        return plots.draw_calibration_on_figure(
            fig,
            cache['duration_train'],
            cache['event_train'],
            cache['duration_test'],
            cache['event_test'],
            cache['survival_probs'],
            cache['eval_times'],
            horizon_indices=indices,
            subset=subset,
            overlay=overlay,
            embedded=embedded,
            curve_mode=curve_mode,
            n_bins=n_bins,
            color_overrides=overrides,
            show_whiskers=show_whiskers,
            show_curve_ci=show_curve_ci,
            show_smooth_curve=show_smooth_curve,
            font_size=font_size,
        )

    return plots.draw_calibration_splits_on_figure(
        fig,
        [
            (
                subset,
                cache['duration_test'],
                cache['event_test'],
                cache['survival_probs'],
                cache['eval_times'],
                indices,
            )
            for subset, cache, indices in panels
        ],
        overlay=overlay,
        embedded=embedded,
        curve_mode=curve_mode,
        n_bins=n_bins,
        color_overrides=overrides,
        show_whiskers=show_whiskers,
        show_curve_ci=show_curve_ci,
        show_smooth_curve=show_smooth_curve,
        font_size=font_size,
    )


def draw_live_decision_curve(
    fig,
    data: Dict[str, Any],
    results_root: str,
    *,
    horizon_selection: str = '1y (t=365d)',
    subset_key: str = 'test',
    color_overrides=None,
    font_size=None,
    legend_position=None,
    graph_type: str = 'net_benefit',
    min_threshold: float = 0.0,
    max_threshold: float = 0.5,
    smooth_frac: float = 0.0,
    ymin: float = -0.01,
    ymax=None,
) -> bool:
    """Redraw stdca for the selected horizon and Results-to-display split(s)."""
    try:
        from survival_plots import SurvivalPlots
        from classification.classification_plots import ClassificationPlots
    except ImportError:
        return False

    sk = _normalize_survival_subset_key(subset_key)
    atoms = [name for name in ('train', 'test', 'external') if name in _atomic_splits_from_subset_key(sk)]
    if not atoms:
        atoms = ['test']
    overrides = color_overrides or {}
    default_colors = {'train': '#36A2EB', 'test': '#FF6384', 'external': '#16a085'}
    default_ls = {'train': '-', 'test': '-', 'external': '-'}
    panels = []
    for subset in atoms:
        stacked = load_decision_curve_cache_for_row(data, results_root, subset)
        payload = decision_curve_payload_at_horizon(stacked, horizon_selection)
        if payload:
            panels.append((subset, payload))
    if not panels:
        fig.clear()
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5,
            _decision_curve_unavailable_message(data, horizon_selection),
            ha='center', va='center', transform=ax.transAxes, fontsize=11,
        )
        ax.axis('off')
        return True

    dca_kw = dict(
        graph_type=graph_type,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        smooth_frac=smooth_frac,
        ymin=ymin,
        ymax=ymax,
        font_size=font_size,
        legend_position=legend_position,
    )
    plots = SurvivalPlots()
    if len(panels) == 1:
        subset, payload = panels[0]
        return plots.draw_decision_curve_on_figure(
            fig, payload, subset=subset,
            model_color=overrides.get(subset) or default_colors.get(subset, '#36A2EB'),
            model_linestyle=default_ls.get(subset, '-'),
            **dca_kw,
        )
    clf_plots = ClassificationPlots()
    if len(panels) == 2:
        (s_a, p_a), (s_b, p_b) = panels
        clf_plots.draw_both_on_figure(
            fig, 'decision_curve', p_a, p_b,
            train_color=overrides.get(s_a) or default_colors.get(s_a, '#36A2EB'),
            test_color=overrides.get(s_b) or default_colors.get(s_b, '#FF6384'),
            train_linestyle=default_ls.get(s_a, '-'),
            test_linestyle=default_ls.get(s_b, '-'),
            first_subset=s_a,
            second_subset=s_b,
            **dca_kw,
        )
        return True
    clf_plots.draw_triple_on_figure(
        fig, 'decision_curve',
        [p for _s, p in panels],
        [s for s, _p in panels],
        colors=[overrides.get(s) or default_colors.get(s, '#36A2EB') for s, _p in panels],
        linestyles=[default_ls.get(s, '-') for s, _p in panels],
        **dca_kw,
    )
    return True


def _decision_curve_unavailable_message(data: Dict[str, Any], horizon_selection: str) -> str:
    model = str(data.get('Survival Model', '') or '')
    try:
        from survival_config import SSVM_MODEL_NAME
        if model == SSVM_MODEL_NAME:
            return (
                'Decision curve analysis needs predicted S(t).\n'
                'Survival SVM ranks risk only and has no individual survival curves.'
            )
    except ImportError:
        pass
    return (
        f'Decision-curve cache not found for "{horizon_selection}".\n'
        'Re-run survival search in a new output folder after this feature was added.\n'
        'Unavailable for models without S(t) (SSVM).'
    )


def censoring_subject_count(
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    *,
    subset_key: str = 'test',
) -> int:
    """Number of subjects in the cached censoring timeline, or 0."""
    row = _first_csv_row(pipeline_results, 'censoring_timeline')
    counts = []
    for subset in _censoring_subsets_for_display(subset_key):
        cache = load_viz_censoring_cache(results_root, subset, row)
        if cache:
            counts.append(int(len(cache['duration'])))
    return max(counts) if counts else 0


def draw_live_censoring_timeline(
    fig,
    data: Dict[str, Any],
    results_root: str,
    *,
    viewport_start: int = 0,
    viewport_size: int = 40,
    subset_key: str = 'test',
    color_overrides=None,
    font_size=None,
) -> bool:
    """Redraw censoring timeline with a subject viewport window."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    panels = []
    for subset in _censoring_subsets_for_display(subset_key):
        cache = load_viz_censoring_cache(results_root, subset, data)
        if cache:
            panels.append((subset, cache))
    if not panels:
        return False

    overrides = color_overrides or {}
    plots = SurvivalPlots()
    draw_kw = dict(
        viewport_start=viewport_start,
        viewport_size=viewport_size,
        event_color=overrides.get('train'),
        censor_color=overrides.get('test'),
        font_size=font_size,
    )
    if len(panels) == 1:
        subset, cache = panels[0]
        return plots.draw_censoring_timeline_on_figure(
            fig,
            cache['duration'],
            cache['event'],
            subset=subset,
            subject_labels=cache.get('labels'),
            **draw_kw,
        )

    fig.clear()
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    any_ok = False
    for ax, (subset, cache) in zip(axes, panels):
        ok = plots.draw_censoring_timeline_on_figure(
            fig,
            cache['duration'],
            cache['event'],
            subset=subset,
            subject_labels=cache.get('labels'),
            ax=ax,
            **draw_kw,
        )
        any_ok = any_ok or ok
    if any_ok:
        try:
            fig.tight_layout(rect=[0, 0.04, 1, 1])
        except Exception:
            pass
    return any_ok


def _find_split_features_csv(
    model_dir: str,
    data: Dict[str, Any],
    subset: str = 'train',
) -> Optional[str]:
    subset = (subset or 'train').strip().lower() or 'train'
    sid = storage_id_from_row(data)
    model = str(data.get('Survival Model', '') or '')
    fs = str(data.get('Feature Selection', '') or '')
    scale = str(data.get('Scaling Method', '') or '')
    imp = str(data.get('Imputation Algorithm', '') or '')
    needle = f'selected features {subset}'
    candidates = [
        os.path.join(model_dir, f'{sid} {needle}.csv'),
        os.path.join(model_dir, f'{model} {fs} {scale} {imp} {needle}.csv'),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    if os.path.isdir(model_dir):
        for name in os.listdir(model_dir):
            low = name.lower()
            if needle in low and name.endswith('.csv') and sid in name:
                return os.path.join(model_dir, name)
    return None


def _find_train_features_csv(model_dir: str, data: Dict[str, Any]) -> Optional[str]:
    return _find_split_features_csv(model_dir, data, 'train')


def load_aft_plot_context(
    data: Dict[str, Any],
    results_root: str,
    *,
    subset: str = 'train',
) -> Optional[Tuple[Any, Any, str]]:
    """Load fitted AFT model and a Train / Test / External cohort frame."""
    try:
        import joblib
        import pandas as pd
        from survival_model_export import PKL_SUBDIR, resolve_existing_pkl_path
        from survival_metrics import extract_aft_fitter
        from shared.results.abbreviations import pipeline_row_from_search_combo
        import survival_estimator  # noqa: F401
        import shared.pipeline.feature_selector as FeatureSelector  # noqa: F401
        import survival_pipeline_transforms  # noqa: F401
        import shared.pipeline.imputation as Imputation  # noqa: F401
        import shared.pipeline.scaling  # noqa: F401
    except ImportError:
        return None

    model_name = str(data.get('Survival Model', '') or '')
    if not _aft_model_allowed(model_name):
        return None
    subset = (subset or 'train').strip().lower() or 'train'
    folder = plot_folder_for_subset(data, results_root, subset)
    if not folder:
        return None
    features_csv = _find_split_features_csv(folder, data, subset)
    if not features_csv:
        return None
    pkl_dir = os.path.join(results_root, PKL_SUBDIR)
    row = pipeline_row_from_search_combo(
        'survival',
        model_name,
        str(data.get('Feature Selection', '') or ''),
        str(data.get('Scaling Method', '') or ''),
        str(data.get('Imputation Algorithm', '') or ''),
        '',
        dimensionality_reduction=dimensionality_reduction_from_row(data),
    )
    pkl_path = resolve_existing_pkl_path(pkl_dir, row, 'survival')
    if not pkl_path:
        return None
    try:
        from shared.pipeline.pipeline_serialization import load_pipeline_pkl
        pipeline, _version_warnings = load_pipeline_pkl(pkl_path)
        cohort_df = pd.read_csv(features_csv)
        if 'duration' not in cohort_df.columns or 'event' not in cohort_df.columns:
            return None
        aft = extract_aft_fitter(pipeline, model_name)
        if aft is None:
            return None
        return aft, cohort_df, model_name
    except Exception:
        return None


def draw_live_aft_plot(
    fig,
    data: Dict[str, Any],
    results_root: str,
    category: str,
    *,
    subset_key: str = 'train',
    color_overrides=None,
    font_size=None,
    embedded: bool = False,
) -> bool:
    """Redraw AFT diagnostic plots from per-split cache or pipeline + features CSV."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    overrides = color_overrides or {}
    plots = SurvivalPlots()
    cat = (category or '').strip().lower().replace('_selected', '')
    resolved_font = font_size if font_size is not None else (10 if embedded else 9)
    sid = storage_id_from_row(data)
    common = dict(font_size=resolved_font, embedded=embedded)
    subsets = _aft_subsets_for_display(subset_key)
    if not subsets:
        subsets = ('train',)

    def _cache_for(subset: str):
        folder = plot_folder_for_subset(data, results_root, subset)
        if not folder or not sid:
            return None
        if cat == 'aft_qq':
            return SurvivalPlots.load_aft_qq_cache(folder, sid, subset=subset)
        if cat == 'aft_probability':
            return SurvivalPlots.load_aft_probability_cache(folder, sid, subset=subset)
        if cat == 'aft_timeline':
            return SurvivalPlots.load_aft_timeline_cache(folder, sid, subset=subset)
        return None

    def _draw_qq(ax, subset: str, cache, ctx) -> bool:
        if cache is None and ctx:
            aft, cohort_df, model_name = ctx
            try:
                pts = plots._compute_aft_qq_points(aft, cohort_df, model_name)
            except Exception as exc:
                # The CSV fallback lacks the model's outcome columns / transformed
                # covariates; show the plot as unavailable, never crash.
                logger.warning(f'AFT plot fallback failed for {subset}: {exc}')
                return False
            if pts is None:
                return False
            fitted, empirical = pts
            folder = plot_folder_for_subset(data, results_root, subset)
            if folder and sid:
                plots.persist_aft_qq_cache(
                    folder, sid, fitted, empirical, subset=subset,
                )
            cache = {'fitted': fitted, 'empirical': empirical}
        if cache is None:
            return False
        return plots.draw_aft_qq_arrays_on_figure(
            fig, cache['fitted'], cache['empirical'],
            subset=subset,
            point_color=overrides.get('train'),
            reference_color=overrides.get('test'),
            ax=ax,
            **common,
        )

    def _draw_pp(ax, subset: str, cache, ctx) -> bool:
        if cache is None and ctx:
            aft, cohort_df, model_name = ctx
            try:
                pts = plots._compute_aft_probability_points(aft, cohort_df, model_name)
            except Exception as exc:
                # The CSV fallback lacks the model's outcome columns / transformed
                # covariates; show the plot as unavailable, never crash.
                logger.warning(f'AFT plot fallback failed for {subset}: {exc}')
                return False
            if pts is None:
                return False
            emp_s, pred_s = pts
            folder = plot_folder_for_subset(data, results_root, subset)
            if folder and sid:
                plots.persist_aft_probability_cache(
                    folder, sid, emp_s, pred_s, subset=subset,
                )
            cache = {'empirical_s': emp_s, 'predicted_s': pred_s}
        if cache is None:
            return False
        return plots.draw_aft_probability_arrays_on_figure(
            fig, cache['empirical_s'], cache['predicted_s'],
            subset=subset,
            point_color=overrides.get('train'),
            reference_color=overrides.get('test'),
            ax=ax,
            **common,
        )

    def _draw_timeline(ax, subset: str, cache, ctx) -> bool:
        if cache is None and ctx:
            aft, cohort_df, model_name = ctx
            series = plots._compute_aft_timeline_curves(aft, cohort_df, model_name)
            if not series:
                return False
            folder = plot_folder_for_subset(data, results_root, subset)
            if folder and sid:
                plots.persist_aft_timeline_cache(
                    folder, sid,
                    times_low=series['times_low'],
                    surv_low=series['surv_low'],
                    times_median=series['times_median'],
                    surv_median=series['surv_median'],
                    times_high=series['times_high'],
                    surv_high=series['surv_high'],
                    labels=series['labels'],
                    subset=subset,
                )
            cache = series
        if cache is None:
            return False
        labels = [str(x) for x in np.asarray(cache['labels']).ravel().tolist()]
        return plots.draw_aft_timeline_arrays_on_figure(
            fig,
            times_low=cache['times_low'],
            surv_low=cache['surv_low'],
            times_median=cache['times_median'],
            surv_median=cache['surv_median'],
            times_high=cache['times_high'],
            surv_high=cache['surv_high'],
            labels=labels,
            subset=subset,
            low_color=overrides.get('train'),
            median_color=overrides.get('test'),
            high_color=overrides.get('external'),
            ax=ax,
            **common,
        )

    draw_fn = {
        'aft_qq': _draw_qq,
        'aft_probability': _draw_pp,
        'aft_timeline': _draw_timeline,
    }.get(cat)
    if draw_fn is None:
        return False

    panels = []
    for subset in subsets:
        cache = _cache_for(subset)
        ctx = None if cache is not None else load_aft_plot_context(
            data, results_root, subset=subset,
        )
        if cache is None and ctx is None:
            continue
        panels.append((subset, cache, ctx))
    if not panels:
        return False

    if len(panels) == 1:
        subset, cache, ctx = panels[0]
        return draw_fn(None, subset, cache, ctx)

    fig.clear()
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    any_ok = False
    for ax, (subset, cache, ctx) in zip(axes, panels):
        ok = draw_fn(ax, subset, cache, ctx)
        any_ok = any_ok or ok
    if any_ok:
        try:
            fig.tight_layout()
        except Exception:
            pass
    return any_ok


def category_supports_style_sliders(category: str) -> bool:
    """True when line/shadow sliders can restyle curves via live redraw."""
    cat = (category or '').strip().lower().replace('_selected', '')
    return cat in ({'risk_km'} | _KM_NA_LIVE_CATEGORIES)


def _style_kwargs_from_toolbar(
    color_overrides=None,
    font_size=None,
    legend_position=None,
    show_values=True,
) -> dict:
    """Normalize toolbar kwargs passed from VisualizationGUI."""
    overrides = color_overrides or {}
    try:
        from survival_plots import SurvivalPlots
        legend_loc = SurvivalPlots._legend_loc_from_label(legend_position)
    except ImportError:
        legend_loc = 'upper right'
    return {
        'color_overrides': overrides,
        'font_size': font_size,
        'legend_position': legend_position,
        'legend_loc': legend_loc,
        'show_values': show_values,
    }


def _finalize_embedded_risk_figure(fig, *, embedded: bool) -> None:
    """Keep single-panel risk diagnostics readable inside Plot Analyzer."""
    if embedded and fig is not None:
        fig.set_size_inches(6.5, 5.0)
        try:
            fig.tight_layout(rect=[0, 0.08, 1, 0.94], pad=0.6)
            fig.subplots_adjust(bottom=0.16, left=0.12, right=0.97)
        except Exception:
            try:
                fig.subplots_adjust(bottom=0.14, left=0.12, right=0.97, top=0.90)
            except Exception:
                pass
    _apply_survival_figure_theme(fig)


def _event_risk_unavailable_message(data: Dict[str, Any]) -> str:
    model = str(data.get('Survival Model', '') or '')
    try:
        from survival_config import SSVM_MODEL_NAME
        if model == SSVM_MODEL_NAME:
            return (
                'Time-dependent event risk r(T) = 1 − S(T) is not available.\n'
                'Survival SVM predicts ranking scores only (no individual S(t) curves).'
            )
    except ImportError:
        pass
    return (
        'Predicted S(t) cache not found for this pipeline.\n'
        'Re-run the survival search with Results display enabled\n'
        'to plot event risk r(T) = 1 − S(T) at a chosen horizon.'
    )


def draw_risk_score_analysis_plot(
    fig,
    data: Dict[str, Any],
    results_root: str,
    plot_id: str,
    *,
    color_overrides=None,
    font_size=None,
    legend_position=None,
    show_values=True,
    embedded: bool = False,
    horizon_selection: Optional[str] = None,
    subset_key: str = 'test',
    overlay_splits: bool = False,
) -> bool:
    """
    Render time-dependent event-risk plots: r(T) = 1 − S(T) at a chosen horizon.

    Uses the ``event_risk`` / calibration S(t) cache written during search.
    ``risk_vs_duration`` follows Results to display (Train / Test / External).
    ``overlay_splits`` draws those cohorts on one axes (Side by Side compare).
    """
    style = _style_kwargs_from_toolbar(
        color_overrides, font_size, legend_position, show_values,
    )
    overrides = style['color_overrides']
    tick_font = style['font_size'] or (8 if embedded else 10)
    train_color = overrides.get('train', '#28a745')
    test_color = overrides.get('test', '#6c5ce7')
    ext_color = overrides.get('external', '#16a085')
    legend_loc = style['legend_loc']

    train_cache = load_event_risk_cache_for_row(data, results_root, 'train')
    test_cache = load_event_risk_cache_for_row(data, results_root, 'test')
    external_cache = load_event_risk_cache_for_row(data, results_root, 'external')

    times_src = None
    for cache in (test_cache, train_cache, external_cache):
        if cache is not None and cache.get('eval_times') is not None:
            times_src = cache.get('eval_times')
            break
    selection = (horizon_selection or '').strip() or default_calibration_horizon_selection(
        times_src,
    )

    def _risk_from_cache(cache) -> Optional[np.ndarray]:
        if cache is None:
            return None
        return event_risk_vector_at_horizon(
            cache['surv'], cache['eval_times'], selection,
        )

    train_risk = _risk_from_cache(train_cache)
    test_risk = _risk_from_cache(test_cache)
    external_risk = _risk_from_cache(external_cache)

    missing_msg = _event_risk_unavailable_message(data)
    xlabel = 'Predicted event risk P(T<=t)'
    horizon_txt = selection or 'selected horizon'
    title_font = tick_font + 1

    if plot_id == 'risk_vs_duration':
        caches = {
            'train': (train_cache, train_risk),
            'test': (test_cache, test_risk),
            'external': (external_cache, external_risk),
        }
        wanted = _atomic_splits_from_subset_key(subset_key)
        splits = [name for name in ('train', 'test', 'external') if name in wanted]
        if not splits:
            splits = ['test']
        titles = {'train': 'Train', 'test': 'Test', 'external': 'External'}
        split_markers = {'train': 's', 'test': 'o', 'external': 'D'}
        event_color = overrides.get('train', '#e74c3c')
        censor_color = overrides.get('test', '#95a5a6')
        overlay = bool(overlay_splits)
        n_panels = 1 if overlay or len(splits) == 1 else len(splits)
        if n_panels == 1:
            axes = [fig.add_subplot(111)]
        else:
            axes = fig.subplots(1, n_panels, squeeze=False)[0]
            fig.subplots_adjust(wspace=0.28, left=0.07, right=0.98, top=0.88, bottom=0.14)

        def _scatter_split(ax, split: str) -> bool:
            cache, risk = caches[split]
            if risk is None or cache is None:
                return False
            duration = np.asarray(cache['duration'], dtype=float).ravel()
            event = np.asarray(cache['event'], dtype=int).ravel()
            n = min(len(duration), len(event), len(risk))
            if n <= 0:
                return False
            marker = split_markers.get(split, 'o') if overlay and len(splits) > 1 else 'o'
            ev = event[:n] == 1
            ax.scatter(
                duration[:n][ev], risk[:n][ev],
                c=event_color, marker=marker, alpha=0.65, s=22, edgecolors='none',
                label='Event' if (not overlay or len(splits) == 1) else None,
            )
            ax.scatter(
                duration[:n][~ev], risk[:n][~ev],
                c=censor_color, marker=marker, alpha=0.55, s=22, edgecolors='none',
                label='Censor' if (not overlay or len(splits) == 1) else None,
            )
            return True

        if overlay:
            ax = axes[0]
            drawn = False
            for split in splits:
                drawn = _scatter_split(ax, split) or drawn
            if not drawn:
                ax.text(0.5, 0.5, missing_msg, ha='center', va='center', transform=ax.transAxes)
            ax.set_xlabel(SURVIVAL_DURATION_XLABEL, fontsize=tick_font)
            ax.set_ylabel(xlabel, fontsize=tick_font)
            split_txt = ' / '.join(titles[s] for s in splits)
            ax.set_title(
                f'{split_txt} Event Risk vs Duration at {horizon_txt}',
                fontsize=title_font, fontweight='bold',
            )
            ax.tick_params(labelsize=tick_font)
            ax.grid(alpha=0.3)
            ax.set_ylim(-0.02, 1.02)
            if drawn and len(splits) > 1:
                from matplotlib.lines import Line2D
                handles = [
                    Line2D([0], [0], marker=split_markers[s], color=_theme_text_color(),
                           linestyle='None', label=titles[s])
                    for s in splits
                ]
                handles.extend([
                    Line2D([0], [0], marker='o', color=event_color,
                           linestyle='None', label='Event'),
                    Line2D([0], [0], marker='o', color=censor_color,
                           linestyle='None', label='Censor'),
                ])
                ax.legend(handles=handles, loc=legend_loc, fontsize=max(6, tick_font - 1))
            elif drawn:
                ax.legend(loc=legend_loc, fontsize=max(6, tick_font - 1))
            _finalize_embedded_risk_figure(fig, embedded=embedded)
            return True

        for ax, split in zip(axes, splits):
            split_title = titles[split]
            if not _scatter_split(ax, split):
                ax.text(0.5, 0.5, missing_msg, ha='center', va='center', transform=ax.transAxes)
            ax.set_xlabel(SURVIVAL_DURATION_XLABEL, fontsize=tick_font)
            ax.set_ylabel(xlabel, fontsize=tick_font)
            ax.set_title(
                f'{split_title} Event Risk vs Duration at {horizon_txt}',
                fontsize=title_font, fontweight='bold',
            )
            ax.tick_params(labelsize=tick_font)
            ax.grid(alpha=0.3)
            ax.set_ylim(-0.02, 1.02)
        if n_panels == 1:
            _finalize_embedded_risk_figure(fig, embedded=embedded)
        else:
            _apply_survival_figure_theme(fig)
        return True

    ax = fig.add_subplot(111)

    def _style_hist_axes(title: str, ylabel: str = 'Count') -> None:
        ax.set_xlabel(xlabel, fontsize=tick_font)
        ax.set_ylabel(ylabel, fontsize=tick_font)
        ax.set_title(title, fontsize=title_font, fontweight='bold')
        ax.tick_params(labelsize=tick_font)
        ax.grid(axis='y', alpha=0.3)
        ax.set_xlim(-0.02, 1.02)

    hist_splits = {
        'risk_hist_train': ('train',),
        'risk_hist_test': ('test',),
        'risk_hist_external': ('external',),
        'risk_comparison': ('train', 'test'),
        'risk_hist_test_external': ('test', 'external'),
        'risk_hist_train_external': ('train', 'external'),
        'risk_hist_all': ('train', 'test', 'external'),
    }.get(plot_id)
    if hist_splits is not None:
        risks = {
            'train': train_risk,
            'test': test_risk,
            'external': external_risk,
        }
        colors = {
            'train': train_color,
            'test': test_color,
            'external': ext_color,
        }
        labels = {'train': 'Train', 'test': 'Test', 'external': 'External'}
        titles = {
            ('train',): f'Training Event Risk at {horizon_txt}',
            ('test',): f'Test Event Risk at {horizon_txt}',
            ('external',): f'External Event Risk at {horizon_txt}',
            ('train', 'test'): f'Train vs Test Event Risk at {horizon_txt}',
            ('test', 'external'): f'Test vs External Event Risk at {horizon_txt}',
            ('train', 'external'): f'Train vs External Event Risk at {horizon_txt}',
            ('train', 'test', 'external'): (
                f'Train vs Test vs External Event Risk at {horizon_txt}'
            ),
        }
        overlay = len(hist_splits) > 1
        present = [split for split in hist_splits if risks[split] is not None]
        if not present:
            ax.text(0.5, 0.5, missing_msg, ha='center', va='center', transform=ax.transAxes)
            ax.set_title(titles.get(hist_splits, f'Event Risk at {horizon_txt}'), fontsize=14, fontweight='bold')
            return True
        for split in hist_splits:
            risk = risks[split]
            if risk is None:
                continue
            ax.hist(
                risk,
                bins=25 if overlay else min(30, max(5, len(risk) // 5)),
                color=colors[split],
                alpha=0.55 if overlay else 0.75,
                edgecolor='white' if not overlay else None,
                range=(0.0, 1.0),
                density=overlay,
                label=labels[split] if overlay else None,
            )
        _style_hist_axes(
            titles.get(hist_splits, f'Event Risk at {horizon_txt}'),
            ylabel='Density' if overlay else 'Count',
        )
        if overlay:
            ax.legend(loc=legend_loc, fontsize=tick_font)
        _finalize_embedded_risk_figure(fig, embedded=embedded)
        return True

    return False


def apply_solo_pipeline_filter(
    combo_rows: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    solo_pipeline: bool = False,
    solo_pipeline_id: str = '',
) -> List[Tuple[str, Dict[str, Any]]]:
    """Keep every combo, or only the Pipeline-dropdown selection."""
    rows = [
        (str(label), data)
        for label, data in (combo_rows or [])
        if isinstance(data, dict)
    ]
    if not solo_pipeline:
        return rows
    solo = str(solo_pipeline_id or '').strip()
    if not solo:
        return rows
    filtered = [(label, data) for label, data in rows if label == solo]
    return filtered if filtered else rows


def draw_risk_vs_duration_compare_on_figure(
    fig,
    combo_rows: Sequence[Tuple[str, Dict[str, Any]]],
    results_root: str,
    *,
    splits: Sequence[str] = ('test',),
    horizon_selection: Optional[str] = None,
    pipeline_colors: Optional[Sequence] = None,
    font_size: Optional[int] = None,
    legend_loc: str = 'best',
    title: Optional[str] = None,
    footnote: Optional[str] = None,
) -> bool:
    """Overlay Event Risk vs Duration for several pipelines on one axes."""
    from matplotlib.lines import Line2D

    split_keys = []
    for raw in splits or ():
        key = str(raw or '').strip().lower()
        if key in ('train', 'test', 'external') and key not in split_keys:
            split_keys.append(key)
    if not split_keys:
        split_keys = ['test']
    titles = {'train': 'Train', 'test': 'Test', 'external': 'External'}
    markers = {'train': 's', 'test': 'o', 'external': 'D'}
    rows = [
        (str(label), data)
        for label, data in (combo_rows or [])
        if isinstance(data, dict)
    ]
    tick_font = int(font_size) if font_size is not None else 9
    fig.clear()
    ax = fig.add_subplot(111)
    empty_msg = (
        'No event-risk cache for selected pipelines.\n'
        'Re-run the survival search so train/test/external S(t) caches are written.'
    )
    if not rows:
        ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        return False

    colors = list(pipeline_colors or [])
    if len(colors) < len(rows):
        palette = _COMPARE_PIPELINE_PALETTE
        colors = [palette[i % len(palette)] for i in range(len(rows))]

    times_src = None
    for _label, data in rows:
        for split in split_keys:
            cache = load_event_risk_cache_for_row(data, results_root, split)
            if cache is not None and cache.get('eval_times') is not None:
                times_src = cache.get('eval_times')
                break
        if times_src is not None:
            break
    selection = (horizon_selection or '').strip() or default_calibration_horizon_selection(
        times_src,
    )
    horizon_txt = selection or 'selected horizon'
    drawn = False
    for p_idx, (combo_label, data) in enumerate(rows):
        color = colors[p_idx]
        for split in split_keys:
            cache = load_event_risk_cache_for_row(data, results_root, split)
            if cache is None:
                continue
            risk = event_risk_vector_at_horizon(
                cache['surv'], cache['eval_times'], selection,
            )
            if risk is None:
                continue
            duration = np.asarray(cache['duration'], dtype=float).ravel()
            event = np.asarray(cache['event'], dtype=int).ravel()
            n = min(len(duration), len(event), len(risk))
            if n <= 0:
                continue
            marker = markers[split] if len(split_keys) > 1 else 'o'
            ev = event[:n] == 1
            ax.scatter(
                duration[:n][ev], risk[:n][ev],
                c=[color], marker=marker, alpha=0.7, s=22, edgecolors='none',
            )
            ax.scatter(
                duration[:n][~ev], risk[:n][~ev],
                facecolors='none', edgecolors=[color], marker=marker,
                alpha=0.7, s=22, linewidths=0.9,
            )
            drawn = True

    if not drawn:
        ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        return False

    ax.set_xlabel(SURVIVAL_DURATION_XLABEL, fontsize=tick_font)
    ax.set_ylabel('Predicted event risk P(T<=t)', fontsize=tick_font)
    ax.set_title(
        title or f'Event Risk vs Duration at {horizon_txt}',
        fontsize=tick_font + 1, fontweight='bold',
    )
    ax.tick_params(labelsize=tick_font)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.02, 1.02)
    handles = [
        Line2D([0], [0], marker='o', color=colors[i], linestyle='None',
               label=rows[i][0])
        for i in range(len(rows))
    ]
    if len(split_keys) > 1:
        handles.extend(
            Line2D(
                [0], [0], marker=markers[s], color=_theme_text_color(),
                linestyle='None', label=titles[s],
            )
            for s in split_keys
        )
    handles.extend([
        Line2D([0], [0], marker='o', color=_theme_text_color(), linestyle='None',
               label='Event'),
        Line2D(
            [0], [0], marker='o', markerfacecolor='none',
            markeredgecolor=_theme_text_color(), linestyle='None', label='Censor',
        ),
    ])
    ax.legend(handles=handles, loc=legend_loc, fontsize=max(6, tick_font - 1))
    if footnote:
        fig.text(0.01, 0.01, str(footnote), fontsize=max(6, tick_font - 2), ha='left')
    try:
        fig.tight_layout()
    except Exception:
        pass
    _apply_survival_figure_theme(fig)
    return True


def _load_aft_compare_cache(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    subset: str,
) -> Optional[Dict[str, Any]]:
    """Cache (or live-compute) one AFT diagnostic series for Compare Pipelines."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return None
    if not _aft_model_allowed(str(data.get('Survival Model', '') or '')):
        return None
    cat = (category or '').strip().lower().replace('_selected', '')
    plots = SurvivalPlots()
    sid = storage_id_from_row(data)
    folder = plot_folder_for_subset(data, results_root, subset)
    cache = None
    if folder and sid:
        if cat == 'aft_qq':
            cache = SurvivalPlots.load_aft_qq_cache(folder, sid, subset=subset)
        elif cat == 'aft_probability':
            cache = SurvivalPlots.load_aft_probability_cache(folder, sid, subset=subset)
        elif cat == 'aft_timeline':
            cache = SurvivalPlots.load_aft_timeline_cache(folder, sid, subset=subset)
    if cache is not None:
        return cache
    ctx = load_aft_plot_context(data, results_root, subset=subset)
    if ctx is None:
        return None
    aft, cohort_df, model_name = ctx
    try:
        return _aft_cache_from_fallback(plots, cat, aft, cohort_df, model_name, folder, sid, subset)
    except Exception as exc:
        # CSV fallback cannot always rebuild the model's inputs; unavailable, not a crash.
        logger.warning(f'AFT comparison fallback failed for {subset}: {exc}')
        return None


def _aft_cache_from_fallback(plots, cat, aft, cohort_df, model_name, folder, sid, subset):
    if cat == 'aft_qq':
        pts = plots._compute_aft_qq_points(aft, cohort_df, model_name)
        if pts is None:
            return None
        fitted, empirical = pts
        if folder and sid:
            plots.persist_aft_qq_cache(
                folder, sid, fitted, empirical, subset=subset,
            )
        return {'fitted': fitted, 'empirical': empirical}
    if cat == 'aft_probability':
        pts = plots._compute_aft_probability_points(aft, cohort_df, model_name)
        if pts is None:
            return None
        emp_s, pred_s = pts
        if folder and sid:
            plots.persist_aft_probability_cache(
                folder, sid, emp_s, pred_s, subset=subset,
            )
        return {'empirical_s': emp_s, 'predicted_s': pred_s}
    if cat == 'aft_timeline':
        series = plots._compute_aft_timeline_curves(aft, cohort_df, model_name)
        if not series:
            return None
        if folder and sid:
            plots.persist_aft_timeline_cache(
                folder, sid,
                times_low=series['times_low'],
                surv_low=series['surv_low'],
                times_median=series['times_median'],
                surv_median=series['surv_median'],
                times_high=series['times_high'],
                surv_high=series['surv_high'],
                labels=series['labels'],
                subset=subset,
            )
        return series
    return None


def draw_aft_compare_on_figure(
    fig,
    combo_rows: Sequence[Tuple[str, Dict[str, Any]]],
    results_root: str,
    category: str,
    *,
    splits: Sequence[str] = ('test',),
    pipeline_colors: Optional[Sequence] = None,
    font_size: Optional[int] = None,
    legend_loc: str = 'best',
    title: Optional[str] = None,
    footnote: Optional[str] = None,
) -> bool:
    """Overlay AFT QQ / P-P / accelerated-timeline for selected AFT pipelines."""
    from matplotlib.lines import Line2D

    cat = (category or '').strip().lower().replace('_selected', '')
    split_keys = []
    for raw in splits or ():
        key = str(raw or '').strip().lower()
        if key in ('train', 'test', 'external') and key not in split_keys:
            split_keys.append(key)
    if not split_keys:
        split_keys = ['test']
    split_titles = {'train': 'Train', 'test': 'Test', 'external': 'External'}
    rows = [
        (str(label), data)
        for label, data in (combo_rows or [])
        if isinstance(data, dict) and _aft_model_allowed(
            str(data.get('Survival Model', '') or ''),
        )
    ]
    tick_font = int(font_size) if font_size is not None else 9
    fig.clear()
    empty_msg = (
        'No AFT diagnostic data for the selected pipelines.\n\n'
        'AFT QQ / P–P / Accelerated Timeline are available for Weibull AFT, '
        'Log-Normal AFT, and Log-Logistic AFT. Re-run search if caches are missing.'
    )
    if not rows:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        return False

    palette = _COMPARE_PIPELINE_PALETTE
    colors = list(pipeline_colors or [])
    if len(colors) < len(rows):
        colors = [palette[i % len(palette)] for i in range(len(rows))]

    n_splits = len(split_keys)
    axes = fig.subplots(1, n_splits, squeeze=False)[0]
    any_ok = False
    chart_titles = {
        'aft_qq': 'AFT QQ plot',
        'aft_probability': 'AFT probability P–P plot',
        'aft_timeline': 'AFT accelerated timeline',
    }
    heading = title or chart_titles.get(cat, 'AFT diagnostic')

    for ax, subset in zip(axes, split_keys):
        split_ok = False
        if cat == 'aft_qq':
            xs, ys = [], []
            for (label, data), color in zip(rows, colors):
                cache = _load_aft_compare_cache(data, results_root, cat, subset)
                if not cache:
                    continue
                fitted = np.asarray(cache.get('fitted'), dtype=float).ravel()
                empirical = np.asarray(cache.get('empirical'), dtype=float).ravel()
                if len(fitted) < 3 or len(fitted) != len(empirical):
                    continue
                ax.scatter(
                    fitted, empirical, facecolors=color, edgecolors='k',
                    linewidths=0.25, s=28, zorder=3, label=label, alpha=0.85,
                )
                xs.append(fitted)
                ys.append(empirical)
                split_ok = True
            if split_ok:
                all_x = np.concatenate(xs)
                all_y = np.concatenate(ys)
                min_v = float(min(np.nanmin(all_x), np.nanmin(all_y)))
                max_v = float(max(np.nanmax(all_x), np.nanmax(all_y)))
                if np.isfinite(min_v) and np.isfinite(max_v) and max_v > min_v:
                    ax.plot(
                        [min_v, max_v], [min_v, max_v],
                        linestyle='--', color=_theme_ref_color(), linewidth=1.6,
                        zorder=2, label='y = x',
                    )
                    ax.set_xlim(min_v, max_v)
                    ax.set_ylim(min_v, max_v)
                ax.set_xlabel(SURVIVAL_AFT_QUANTILE_XLABEL, fontsize=tick_font)
                ax.set_ylabel('Empirical time quantiles (KM)', fontsize=tick_font)
        elif cat == 'aft_probability':
            for (label, data), color in zip(rows, colors):
                cache = _load_aft_compare_cache(data, results_root, cat, subset)
                if not cache:
                    continue
                emp_s = np.asarray(cache.get('empirical_s'), dtype=float).ravel()
                pred_s = np.asarray(cache.get('predicted_s'), dtype=float).ravel()
                if len(emp_s) < 3 or len(emp_s) != len(pred_s):
                    continue
                ax.plot(
                    emp_s, pred_s, 'o', color=color, markersize=4,
                    alpha=0.8, linestyle='none', zorder=3, label=label,
                )
                split_ok = True
            if split_ok:
                ax.plot(
                    [0, 1], [0, 1], linestyle='--', color=_theme_ref_color(),
                    linewidth=1.6, zorder=2, label='y = x',
                )
                ax.set_xlim(0, 1.05)
                ax.set_ylim(0, 1.05)
                ax.set_xlabel('Empirical survival S(t) — KM', fontsize=tick_font)
                ax.set_ylabel('Mean predicted survival — AFT', fontsize=tick_font)
        elif cat == 'aft_timeline':
            styles = (':', '-', '--')
            keys = (
                ('times_low', 'surv_low'),
                ('times_median', 'surv_median'),
                ('times_high', 'surv_high'),
            )
            for (label, data), color in zip(rows, colors):
                cache = _load_aft_compare_cache(data, results_root, cat, subset)
                if not cache:
                    continue
                drawn = False
                for ls, (t_key, s_key) in zip(styles, keys):
                    times = np.asarray(cache.get(t_key), dtype=float).ravel()
                    surv = np.asarray(cache.get(s_key), dtype=float).ravel()
                    if len(times) < 2 or len(times) != len(surv):
                        continue
                    ax.plot(
                        times, surv, color=color, linestyle=ls,
                        linewidth=1.8, alpha=0.9, label=label if not drawn else None,
                    )
                    drawn = True
                split_ok = split_ok or drawn
            if split_ok:
                ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL, fontsize=tick_font)
                ax.set_ylabel('Survival S(t)', fontsize=tick_font)
                ax.set_ylim(-0.02, 1.02)
        if not split_ok:
            ax.text(
                0.5, 0.5, f'No {heading} cache ({split_titles[subset]})',
                ha='center', va='center', transform=ax.transAxes, fontsize=tick_font,
            )
            ax.axis('off')
        else:
            any_ok = True
            ax.set_title(
                f'{heading} ({split_titles[subset]})',
                fontsize=tick_font + 1, fontweight='bold',
            )
            ax.tick_params(labelsize=tick_font)
            ax.grid(alpha=0.25)
            handles = [
                Line2D([0], [0], marker='o', color=colors[i], linestyle='None',
                       label=rows[i][0])
                for i in range(len(rows))
            ]
            if cat == 'aft_timeline':
                handles.extend([
                    Line2D([0], [0], color=_theme_text_color(), linestyle=':', label='Low E[T]'),
                    Line2D([0], [0], color=_theme_text_color(), linestyle='-', label='Median E[T]'),
                    Line2D([0], [0], color=_theme_text_color(), linestyle='--', label='High E[T]'),
                ])
            elif cat in ('aft_qq', 'aft_probability'):
                handles.append(
                    Line2D([0], [0], color=_theme_ref_color(), linestyle='--', label='y = x'),
                )
            ax.legend(
                handles=handles, loc=legend_loc, fontsize=max(6, tick_font - 1),
            )

    if not any_ok:
        fig.clear()
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        _apply_survival_figure_theme(fig)
        return False
    if footnote:
        fig.text(0.01, 0.01, str(footnote), fontsize=max(6, tick_font - 2), ha='left')
    try:
        fig.tight_layout()
    except Exception:
        pass
    _apply_survival_figure_theme(fig)
    return True


def draw_live_discrimination_metrics_bar(
    fig,
    data: Dict[str, Any],
    *,
    subset_key: str = 'train_test',
    color_overrides=None,
    font_size=None,
    show_values: bool = True,
    show_ci: bool = True,
) -> bool:
    """Harrell / Uno C-index bars grouped by metric (Train/Test/External clustered)."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    sk = _normalize_survival_subset_key(subset_key)
    splits = list(titled_splits_for_subset_key(sk))
    if not splits:
        splits = ['Train', 'Test']

    plots = SurvivalPlots()
    overrides = color_overrides or {}
    split_color = {
        'Train': overrides.get('train', '#36A2EB'),
        'Test': overrides.get('test', '#FF6384'),
        'External': overrides.get('external', '#16a085'),
    }

    ci_error_matrix = None
    bootstrap_ci_kw = {}
    bootstrap_ci_bounds_or_none = None
    if show_ci:
        try:
            from shared.results.bootstrap_ci import (
                BOOTSTRAP_CI_ERROR_KW,
                bootstrap_ci_bounds_or_none,
                ci_error_matrix,
            )
            bootstrap_ci_kw = dict(BOOTSTRAP_CI_ERROR_KW)
        except ImportError:
            pass

    groups = []
    for metric_name, reader in (
        ('Harrell C-index', plots.harrell_c_index_from_row),
        ('Uno C-index', plots.uno_c_index_from_row),
    ):
        series = []
        for split in splits:
            val = reader(data, split)
            if not np.isfinite(val):
                continue
            ci = None
            if show_ci and bootstrap_ci_bounds_or_none is not None:
                try:
                    ci = bootstrap_ci_bounds_or_none(data, metric_name, split)
                except Exception:
                    ci = None
            series.append((
                split, float(val), ci, split_color.get(split, '#636e72'),
            ))
        if series:
            groups.append((metric_name, series))

    if not groups:
        return False

    fig.clear()
    ax = fig.add_subplot(111)
    tick_fs = max(6, int(font_size or 8) - 1)
    n_metrics = len(groups)
    max_series = max(len(series) for _, series in groups)
    bar_h = min(0.28, 0.72 / max(1, max_series))
    x_right = 1.05
    drew_ci = False

    for metric_idx, (_metric_name, series) in enumerate(groups):
        n = len(series)
        offsets = (
            np.linspace(-(n - 1) / 2.0, (n - 1) / 2.0, n) * bar_h
            if n > 1 else np.array([0.0])
        )
        for (split, val, ci, color), dy in zip(series, offsets):
            y = metric_idx + float(dy)
            bar_kwargs = dict(
                height=bar_h * 0.92,
                color=color,
                edgecolor='white',
            )
            if show_ci and ci is not None and ci_error_matrix is not None:
                try:
                    bar_kwargs['xerr'] = ci_error_matrix([val], [ci])
                    bar_kwargs['error_kw'] = dict(bootstrap_ci_kw)
                    drew_ci = True
                except Exception:
                    pass
            ax.barh([y], [val], **bar_kwargs)
            if show_values:
                label_x = float(val)
                if ci is not None and np.isfinite(ci[1]):
                    label_x = max(label_x, float(ci[1]))
                ax.text(
                    label_x + 0.012, y, f'{val:.3f}',
                    va='center', fontsize=max(6, tick_fs),
                    color='#2d3436',
                )
            if ci is not None and np.isfinite(ci[1]):
                x_right = max(x_right, float(ci[1]) + 0.08)
            elif np.isfinite(val):
                x_right = max(x_right, float(val) + 0.08)

    ax.set_yticks(list(range(n_metrics)))
    ax.set_yticklabels([name for name, _ in groups], fontsize=tick_fs)
    ax.invert_yaxis()
    ax.set_xlabel(
        'Value (95% CI)' if drew_ci else 'C-index',
        fontsize=tick_fs,
    )
    ax.set_xlim(0.0, x_right)
    ax.set_title('C-indices Summary', fontsize=max(7, int(font_size or 8)))
    from matplotlib.patches import Patch
    handles = []
    present = {split for _, series in groups for split, _v, _ci, _c in series}
    for split, key in (('Train', 'train'), ('Test', 'test'), ('External', 'external')):
        if split in present:
            handles.append(Patch(facecolor=split_color[split], edgecolor='white', label=split))
    if drew_ci:
        try:
            from shared.results.bootstrap_ci import bootstrap_ci_legend_handle
            handles.append(bootstrap_ci_legend_handle())
        except ImportError:
            pass
    if handles:
        ax.legend(handles=handles, loc='best', fontsize=max(5, tick_fs - 1))
    fig.tight_layout()
    return True


def draw_live_calibration_metrics_bar(
    fig,
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    anchor_row: Dict[str, Any],
    *,
    metric_name: str = 'Mean Calibration',
    ideal: float = 1.0,
    color_overrides=None,
    font_size=None,
    legend_loc: str = 'upper right',
    show_values: bool = False,
    show_ci: bool = True,
    horizon_label: Optional[str] = None,
    subset_key: str = 'train_test',
    require_multi_split: bool = True,
) -> bool:
    """Calibration-metric bars for the pipeline rows passed in (selected combo).

    *require_multi_split* applies to Single Pipeline only. Side-by-Side passes
    one cohort per panel (``subset_key`` = ``train`` / ``test`` / ``external``).
    """
    if require_multi_split and calibration_metric_bar_needs_multi_split(subset_key):
        return show_calibration_metric_multi_split_prompt(fig, font_size=font_size)

    try:
        import pandas as pd
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    model_name = str(anchor_row.get('Survival Model', '') or '')
    if not model_name or model_name in DESCRIPTIVE_MODELS:
        return False

    rows = []
    for result in pipeline_results:
        if result.get('type') != 'csv':
            continue
        data = result['data']
        if str(data.get('Survival Model', '') or '') == model_name:
            rows.append(data)
    if not rows:
        rows = [anchor_row]

    model_df = pd.DataFrame(rows)
    overrides = color_overrides or {}
    return SurvivalPlots().draw_model_calibration_metric_comparison_on_figure(
        fig,
        model_df,
        model_name,
        metric_name=metric_name,
        ideal=ideal,
        train_color=overrides.get('train'),
        test_color=overrides.get('test'),
        external_color=overrides.get('external'),
        font_size=font_size,
        legend_loc=legend_loc,
        show_values=show_values,
        show_ci=show_ci,
        horizon_label=horizon_label,
        splits=titled_splits_for_subset_key(subset_key),
        y_axis_from_zero=True,
    )


def draw_live_calibration_horizon_profile(
    fig,
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    anchor_row: Dict[str, Any],
    *,
    category: str = 'calibration_horizon_test',
    color_overrides=None,
    font_size=None,
    legend_position=None,
    show_values: bool = False,
    connect_points: bool = True,
    show_ci: bool = True,
) -> bool:
    """3-panel Mean Cal / Slope / ICI vs horizon for the selected pipeline row."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    model_name = str(anchor_row.get('Survival Model', '') or '')
    if not model_name or model_name in DESCRIPTIVE_MODELS:
        return False

    cat = (category or '').strip().lower().replace('_selected', '')
    split = calibration_horizon_split_for_category(category)
    overlay_splits = _horizon_overlay_splits_for_category(category)
    overrides = color_overrides or {}
    style = _style_kwargs_from_toolbar(
        color_overrides, font_size, legend_position, show_values,
    )
    plots = SurvivalPlots()

    if overlay_splits:
        colors_by_split = {
            name: [_horizon_split_line_color(name, overrides)]
            for name in overlay_splits
        }
        return plots.draw_calibration_horizon_compare_on_figure(
            fig,
            [('', anchor_row)],
            splits=overlay_splits,
            colors_by_split=colors_by_split,
            title='Calibration by horizon ('
            + ' & '.join(s.lower() for s in overlay_splits)
            + ')',
            font_size=style['font_size'],
            legend_loc=style['legend_loc'],
            show_values=bool(style['show_values']),
            connect_points=bool(connect_points),
            show_ci=bool(show_ci),
        )

    if split is None:
        return False

    return plots.draw_calibration_horizon_profile_on_figure(
        fig,
        anchor_row,
        split=split,
        title=f'Calibration by horizon ({split.lower()})',
        line_color=_horizon_split_line_color(split, overrides),
        font_size=style['font_size'],
        legend_loc=style['legend_loc'],
        show_values=bool(style['show_values']),
        connect_points=bool(connect_points),
        show_ci=bool(show_ci),
    )


def draw_live_td_auc_horizon_profile(
    fig,
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    anchor_row: Dict[str, Any],
    *,
    category: str = 'td_auc_horizon_test',
    color_overrides=None,
    font_size=None,
    legend_position=None,
    show_values: bool = False,
    connect_points: bool = True,
    show_ci: bool = True,
) -> bool:
    """td-AUC vs evaluation horizons for the selected pipeline row."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    model_name = str(anchor_row.get('Survival Model', '') or '')
    if not model_name or model_name in DESCRIPTIVE_MODELS:
        return False

    split = td_auc_horizon_split_for_category(category)
    cat = (category or '').strip().lower().replace('_selected', '')
    overrides = color_overrides or {}
    style = _style_kwargs_from_toolbar(
        color_overrides, font_size, legend_position, show_values,
    )
    plots = SurvivalPlots()
    overlay_splits = _horizon_overlay_splits_for_category(category)
    if cat == 'td_auc_horizon_both':
        return plots.draw_td_auc_horizon_profile_on_figure(
            fig,
            anchor_row,
            split='Both',
            title='Time-dependent AUC vs time (train & test)',
            line_color=overrides.get('test') or '#0984e3',
            train_color=overrides.get('train') or '#74b9ff',
            font_size=style['font_size'],
            legend_loc=style['legend_loc'],
            show_values=bool(style['show_values']),
            connect_points=bool(connect_points),
            show_ci=bool(show_ci),
        )
    if overlay_splits and cat != 'td_auc_horizon_both':
        colors_by_split = {
            name: [_horizon_split_line_color(name, overrides)]
            for name in overlay_splits
        }
        return plots.draw_td_auc_horizon_compare_on_figure(
            fig,
            [('', anchor_row)],
            splits=overlay_splits,
            colors_by_split=colors_by_split,
            title='Time-dependent AUC vs time ('
            + ' & '.join(s.lower() for s in overlay_splits)
            + ')',
            font_size=style['font_size'],
            legend_loc=style['legend_loc'],
            show_values=bool(style['show_values']),
            connect_points=bool(connect_points),
            show_ci=bool(show_ci),
        )
    if split is None:
        return False

    return plots.draw_td_auc_horizon_profile_on_figure(
        fig,
        anchor_row,
        split=split,
        title=f'Time-dependent AUC vs time ({split.lower()})',
        line_color=_horizon_split_line_color(split, overrides),
        font_size=style['font_size'],
        legend_loc=style['legend_loc'],
        show_values=bool(style['show_values']),
        connect_points=bool(connect_points),
        show_ci=bool(show_ci),
    )


def draw_live_line_ci_plot(
    fig,
    data: Dict[str, Any],
    results_root: str,
    category: str,
    *,
    subset_key: str = 'train_test',
    line_saturation: float = 1.0,
    ci_saturation: float = 1.0,
    color_overrides=None,
    font_size=None,
    legend_position=None,
    show_values=True,
    embedded: bool = False,
) -> bool:
    """Redraw survival curves with separate line and CI-band saturation."""
    try:
        from survival_plots import SurvivalPlots
    except ImportError:
        return False

    plots = SurvivalPlots()
    cat = (category or '').strip().lower().replace('_selected', '')
    sk = _normalize_survival_subset_key(subset_key)
    model_dir = model_dir_for_row(data, results_root)
    sid = storage_id_from_row(data)
    style = _style_kwargs_from_toolbar(
        color_overrides, font_size, legend_position, show_values,
    )
    overrides = style['color_overrides']
    resolved_font = style['font_size'] if style['font_size'] is not None else (8 if embedded else None)
    curve_kw = dict(
        line_saturation=line_saturation,
        ci_saturation=ci_saturation,
        font_size=resolved_font,
        legend_loc=style['legend_loc'],
        embedded=embedded,
    )

    if cat == 'risk_km':
        if not model_dir and sk != 'external':
            return False
        train_cache = (
            SurvivalPlots.load_risk_km_cache(model_dir, sid, subset='train')
            if model_dir else None
        )
        test_cache = (
            SurvivalPlots.load_risk_km_cache(model_dir, sid, subset='test')
            if model_dir else None
        )
        ext_dir = plot_folder_for_subset(data, results_root, 'external')
        ext_cache = (
            SurvivalPlots.load_risk_km_cache(ext_dir, sid, subset='external')
            if ext_dir else None
        )
        threshold = SurvivalPlots.resolve_train_risk_threshold(
            train_cache, test_cache, ext_cache,
        )
        wanted = {
            'train': [('train', train_cache)],
            'test': [('test', test_cache)],
            'external': [('external', ext_cache)],
            'train_test': [('train', train_cache), ('test', test_cache)],
            'test_external': [('test', test_cache), ('external', ext_cache)],
            'train_external': [('train', train_cache), ('external', ext_cache)],
            'train_test_external': [
                ('train', train_cache), ('test', test_cache), ('external', ext_cache),
            ],
        }.get(sk, [('test', test_cache)])
        panels = [
            (subset, cache['duration'], cache['event'], cache['risk'])
            for subset, cache in wanted
            if cache is not None
        ]
        if not panels:
            return False
        return plots.draw_risk_km_panels_on_figure(
            fig,
            panels,
            risk_threshold=threshold,
            line_saturation=line_saturation,
            ci_saturation=ci_saturation,
            embedded=embedded,
            font_size=resolved_font,
            legend_loc=style['legend_loc'],
            color_overrides=overrides,
        )

    outcomes = SurvivalPlots.load_outcome_cache(results_root)
    if not outcomes:
        return False

    splits = _descriptive_splits_for_category(cat)
    if not splits:
        return False
    is_km = cat.startswith('km')
    draw_fn = (
        plots.draw_kaplan_meier_on_figure if is_km else plots.draw_nelson_aalen_on_figure
    )
    fig.clear()
    axes = fig.subplots(1, len(splits), squeeze=False)[0]
    any_ok = False
    for ax, split in zip(axes, splits):
        duration = outcomes.get(f'duration_{split}')
        event = outcomes.get(f'event_{split}')
        if duration is None or event is None:
            ax.text(
                0.5, 0.5,
                f'No {split.title()} outcomes in cache.\n'
                'Re-run the search with an external dataset to plot this split.',
                ha='center', va='center', transform=ax.transAxes, fontsize=10,
                color=_theme_muted_text(),
            )
            ax.axis('off')
            continue
        line_color = overrides.get(split) or SurvivalPlots.CALIBRATION_SPLIT_COLORS.get(split)
        ok = draw_fn(
            fig, duration, event,
            subset=split,
            line_color=line_color,
            ax=ax,
            **curve_kw,
        )
        any_ok = any_ok or bool(ok)
    if any_ok:
        try:
            fig.tight_layout()
        except Exception:
            pass
    return any_ok


def render_png_gallery(
    fig,
    entries: Sequence[Tuple[str, str]],
    *,
    max_panels: int = 12,
    suptitle: Optional[str] = None,
) -> bool:
    """Display saved PNG files in a matplotlib figure grid."""
    import matplotlib.image as mpimg

    valid = [(title, path) for title, path in entries if path and os.path.isfile(path)]
    if not valid:
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5,
            'No saved plot files found.\n\n'
            'Run a survival search with plots enabled, then load Final_Results.csv '
            'from the same output folder.',
            ha='center', va='center', transform=ax.transAxes, fontsize=11,
        )
        ax.axis('off')
        return False

    valid = valid[:max_panels]
    n = len(valid)
    ncol = 1 if n == 1 else min(3, n)
    nrow = int(np.ceil(n / ncol))

    for idx, (_title, path) in enumerate(valid):
        ax = fig.add_subplot(nrow, ncol, idx + 1)
        try:
            ax.imshow(mpimg.imread(path))
        except Exception as exc:
            logger.debug('Could not read %s: %s', path, exc)
            ax.text(0.5, 0.5, f'Could not load:\n{os.path.basename(path)}',
                    ha='center', va='center', transform=ax.transAxes, fontsize=9)
        ax.axis('off')

    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight='bold')
    fig.tight_layout()
    if suptitle:
        fig.subplots_adjust(top=0.92)
    return True


def draw_saved_survival_plots(
    fig,
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    category: str,
    *,
    suptitle: Optional[str] = None,
    subset_key: str = 'train_test',
    line_saturation: float = 1.0,
    ci_saturation: float = 1.0,
    prefer_live: bool = True,
    censoring_viewport_start: int = 0,
    censoring_viewport_size: int = 40,
    calibration_horizon: str = '1y (t=365d)',
    color_overrides=None,
    font_size=None,
    legend_position=None,
    show_values=True,
    connect_points=True,
    show_ci=True,
    show_footnote: bool = True,
    embedded: bool = False,
    calibration_curve_mode: str = 'binned',
    calibration_n_bins: int = 10,
    show_whiskers: bool = True,
    show_curve_ci: bool = False,
    show_smooth_curve: bool = True,
    dca_graph_type: str = 'net_benefit',
    dca_min_threshold: float = 0.0,
    dca_max_threshold: float = 0.5,
    dca_smooth_frac: float = 0.0,
    dca_ymin: float = -0.01,
    dca_ymax=None,
    require_multi_split_calibration_bars: bool = True,
) -> bool:
    """Load PNG plots produced during search_survival for the given category."""
    if not results_root or not os.path.isdir(results_root):
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5,
            'Output folder not found.\nSet Results file or Output Directory to the search output folder.',
            ha='center', va='center', transform=ax.transAxes,
        )
        ax.axis('off')
        return False

    cat = resolve_survival_category_for_split(
        (category or '').strip().lower().replace('_selected', ''),
        subset_key,
    )
    footnote = survival_split_footnote(cat, subset_key) if show_footnote else None
    if prefer_live and cat == 'censoring_timeline':
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_censoring_timeline(
            fig, row, results_root,
            viewport_start=censoring_viewport_start,
            viewport_size=censoring_viewport_size,
            subset_key=subset_key,
            color_overrides=color_overrides,
            font_size=font_size,
        ):
            return True

    if prefer_live and cat in ('aft_qq', 'aft_probability', 'aft_timeline'):
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_aft_plot(
            fig, row, results_root, cat,
            subset_key=subset_key,
            color_overrides=color_overrides,
            font_size=font_size,
            embedded=embedded,
        ):
            return True

    if prefer_live and cat == 'calibration':
        row = _first_csv_row(pipeline_results, category)
        try:
            if row and draw_live_calibration_plot(
                fig, row, results_root,
                horizon_selection=calibration_horizon,
                subset_key=subset_key,
                embedded=embedded,
                curve_mode=calibration_curve_mode,
                n_bins=calibration_n_bins,
                color_overrides=color_overrides,
                show_whiskers=show_whiskers,
                show_curve_ci=show_curve_ci,
                show_smooth_curve=show_smooth_curve,
                font_size=font_size,
            ):
                return True
        except Exception:
            logger.exception('Live calibration plot failed for subset %s', subset_key)

    if prefer_live and cat == 'decision_curve':
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_decision_curve(
            fig, row, results_root,
            horizon_selection=calibration_horizon,
            subset_key=subset_key,
            color_overrides=color_overrides,
            font_size=font_size,
            legend_position=legend_position,
            graph_type=dca_graph_type,
            min_threshold=dca_min_threshold,
            max_threshold=dca_max_threshold,
            smooth_frac=dca_smooth_frac,
            ymin=dca_ymin,
            ymax=dca_ymax,
        ):
            return True

    if prefer_live and cat in ({'risk_km'} | _KM_NA_LIVE_CATEGORIES):
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_line_ci_plot(
            fig, row, results_root, cat,
            subset_key=subset_key,
            line_saturation=line_saturation,
            ci_saturation=ci_saturation,
            color_overrides=color_overrides,
            font_size=font_size,
            legend_position=legend_position,
            show_values=show_values,
            embedded=embedded,
        ):
            if footnote:
                fig.text(
                    0.5, 0.01, footnote,
                    ha='center', va='bottom', fontsize=8, color=_theme_muted_text(),
                )
                if cat != 'risk_km':
                    fig.subplots_adjust(bottom=0.12)
            return True

    if cat == 'discrimination_metrics':
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_discrimination_metrics_bar(
            fig, row,
            subset_key=subset_key,
            color_overrides=color_overrides,
            font_size=font_size,
            show_values=show_values,
            show_ci=show_ci,
        ):
            return True

    metric_spec = calibration_metric_spec_for_category(cat)
    if metric_spec is not None:
        metric_name, ideal, _fname = metric_spec
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_calibration_metrics_bar(
            fig, pipeline_results, results_root, row,
            metric_name=metric_name,
            ideal=ideal,
            color_overrides=color_overrides,
            font_size=font_size,
            legend_loc=_style_kwargs_from_toolbar(
                color_overrides, font_size, legend_position, show_values,
            )['legend_loc'],
            show_values=show_values,
            horizon_label=metric_horizon_key_from_selection(calibration_horizon),
            subset_key=subset_key,
            show_ci=show_ci,
            require_multi_split=require_multi_split_calibration_bars,
        ):
            return True

    if cat in CALIBRATION_HORIZON_CATEGORIES:
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_calibration_horizon_profile(
            fig, pipeline_results, results_root, row,
            category=cat,
            color_overrides=color_overrides,
            font_size=font_size,
            legend_position=legend_position,
            show_values=show_values,
            connect_points=connect_points,
            show_ci=show_ci,
        ):
            return True

    if cat in TD_AUC_HORIZON_CATEGORIES:
        row = _first_csv_row(pipeline_results, category)
        if row and draw_live_td_auc_horizon_profile(
            fig, pipeline_results, results_root, row,
            category=cat,
            color_overrides=color_overrides,
            font_size=font_size,
            legend_position=legend_position,
            show_values=show_values,
            connect_points=connect_points,
            show_ci=show_ci,
        ):
            return True

    entries = collect_gallery_entries(pipeline_results, results_root, cat, subset_key=subset_key)
    if not entries:
        hint_dir = ''
        category_l = (category or '').strip().lower()
        if category_l.startswith('km'):
            hint_dir = os.path.join(results_root, 'Kaplan-Meier')
        elif category_l.startswith('na'):
            hint_dir = os.path.join(results_root, 'Nelson-Aalen')
        folder_note = (
            f'\n\nExpected folder:\n{hint_dir}'
            if hint_dir and os.path.isdir(hint_dir)
            else (
                f'\n\nExpected folder (missing):\n{hint_dir}'
                if hint_dir else ''
            )
        )
        ax = fig.add_subplot(111)
        if cat.startswith('km') or cat.startswith('na') or category_l.startswith('km') or category_l.startswith('na'):
            missing_msg = (
                'No saved plot files found for this pipeline.\n\n'
                'Run a survival search with Nelson–Aalen / Kaplan–Meier plots enabled, '
                'then load Final_Results.csv from the same output folder.'
                f'{folder_note}'
            )
        elif cat == 'calibration' or category_l == 'calibration':
            missing_msg = (
                'No calibration plot is available for this pipeline and '
                'Results-to-display split.\n\n'
                'Run a survival search with Calibration Plot enabled, then load '
                'Final_Results.csv from the same output folder.'
            )
        else:
            missing_msg = (
                'No saved plot files found for this pipeline.\n\n'
                'Run a survival search with this plot type enabled, then load '
                'Final_Results.csv from the same output folder.'
            )
        ax.text(
            0.5, 0.5,
            missing_msg,
            ha='center', va='center', transform=ax.transAxes, fontsize=10,
        )
        ax.axis('off')
        return False

    rendered = render_png_gallery(fig, entries, suptitle=suptitle)
    if rendered and footnote:
        fig.text(
            0.5, 0.01, footnote,
            ha='center', va='bottom', fontsize=8, color=_theme_muted_text(),
        )
        fig.subplots_adjust(bottom=0.12)
    return rendered


def _entry_matches_row(entry: Dict[str, Any], data: Dict[str, Any]) -> bool:
    return (
        str(entry.get('model', '')) == str(data.get('Survival Model', ''))
        and str(entry.get('feature_selection', data.get('Feature Selection', ''))) == str(
            data.get('Feature Selection', ''),
        )
        and str(entry.get('scaling_method', data.get('Scaling Method', ''))) == str(
            data.get('Scaling Method', ''),
        )
        and str(entry.get('imputation', data.get('Imputation Algorithm', ''))) == str(
            data.get('Imputation Algorithm', ''),
        )
        and str(entry.get('dimensionality_reduction', 'None')) == dimensionality_reduction_from_row(data)
    )


def load_artifacts_catalog(results_root: str) -> List[Dict[str, Any]]:
    try:
        from survival_artifacts import scan_pipeline_catalog
        return scan_pipeline_catalog(results_root)
    except Exception as exc:
        logger.debug('Could not scan pipeline catalog: %s', exc)
        return []


def resolve_artifact_dir(
    data: Dict[str, Any],
    results_root: str,
    catalog: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    if catalog is None:
        catalog = load_artifacts_catalog(results_root)

    for entry in catalog:
        if _entry_matches_row(entry, data):
            adir = entry.get('artifact_dir') or entry.get('model_dir')
            if adir and os.path.isdir(adir):
                return adir

    try:
        from survival_artifacts import resolve_pipeline_artifact_dir
    except ImportError:
        return None

    model_name = str(data.get('Survival Model', ''))
    fs = str(data.get('Feature Selection', ''))
    scaling = str(data.get('Scaling Method', ''))
    impute = str(data.get('Imputation Algorithm', ''))
    model_dir = resolve_pipeline_artifact_dir(results_root, model_name, fs, scaling, impute)
    if model_dir and os.path.isdir(model_dir):
        return model_dir
    return None


def resolve_artifact_dirs_for_results(
    pipeline_results: Sequence[Dict[str, Any]],
    results_root: str,
    *,
    selected_pipeline_ids: Optional[Sequence[str]] = None,
    mode: str = 'survival',
) -> List[Tuple[str, str, Dict[str, Any]]]:
    catalog = load_artifacts_catalog(results_root)
    selected = set(selected_pipeline_ids or [])
    out: List[Tuple[str, str, Dict[str, Any]]] = []

    for result in pipeline_results:
        if result.get('type') != 'csv':
            continue
        data = result['data']
        pid = pipeline_id_from_csv_row(data, mode)
        if selected and pid not in selected:
            continue
        adir = resolve_artifact_dir(data, results_root, catalog)
        if adir:
            out.append((pid, adir, data))
    return out


def _metric_series_from_csv_row(
    csv_data: Dict[str, Any],
    subset: str,
    metric_prefix: str,
) -> Tuple[np.ndarray, List[float]]:
    from survival_metrics import DEFAULT_EVAL_TIMES, _labels_for_times

    times = np.asarray(DEFAULT_EVAL_TIMES, dtype=float)
    labels = _labels_for_times(times)
    split_suffix = f' | {subset.title()}'
    values = []
    for lbl in labels:
        col = f'{metric_prefix} {lbl}{split_suffix}'
        legacy = f'{metric_prefix} {lbl} {subset.title()}'
        v = csv_data.get(col, csv_data.get(legacy, float('nan')))
        try:
            values.append(float(v) if v is not None and v != '' else float('nan'))
        except (TypeError, ValueError):
            values.append(float('nan'))
    return times, values


def plot_button_specs_for_model(
    model_name: str,
) -> List[Tuple[str, str, str, str, str]]:
    """
    Plot buttons for one survival model.

    Returns list of (label, chart_type, color, tooltip, category).
    ``category`` is passed to ``plot_paths_for_category`` or marks a CSV-only view.
    """
    model_name = str(model_name or '').strip()

    if model_name == 'Kaplan-Meier':
        return [
            ('Kaplan-Meier', 'km', '#00b894',
             'Kaplan–Meier survival curve for the split chosen in Results to display', 'km'),
        ]

    if model_name == 'Nelson-Aalen':
        return [
            ('Nelson-Aalen', 'na', '#00cec9',
             'Nelson–Aalen cumulative hazard for the split chosen in Results to display', 'na'),
        ]

    try:
        from survival_config import SSVM_MODEL_NAME
        is_ssvm = model_name == SSVM_MODEL_NAME
    except ImportError:
        is_ssvm = 'SSVM' in model_name
    is_aft = _aft_model_allowed(model_name)

    specs: List[Tuple[str, str, str, str, str]] = []
    if not is_ssvm:
        # SSVM has ranking / time scores only; no individual S(t), so skip
        # event-risk and calibration plots that need predicted survival curves.
        specs.extend([
            ('Risk Group KM', 'risk_km', '#2ecc71',
             'Low vs high predicted risk using the training-set median cut (split from Results to display)',
             'risk_km'),
            ('Risk Dist.', 'risk_distribution', '#28a745',
             'Histogram of predicted event risk r(T)=1−S(T) for the split chosen in Results to display (Train / Test / External)',
             'risk_distribution'),
            ('Risk vs Duration', 'risk_vs_duration', '#20c997',
             'Event risk r(T) vs follow-up time for the split in Results to display (red = event, gray = censored)',
             'risk_vs_duration'),
            ('Calibration Plot', 'calibration', '#6c5ce7',
             'Binned predicted risk vs KM incidence for the split chosen in Results to display (risk quantile bins)',
             'calibration'),
        ])
    specs.extend([
        ('Censoring Timeline', 'censoring_timeline', '#636e72',
         'Right-censoring timeline for the split chosen in Results to display', 'censoring_timeline'),
        ('C-indices Summary', 'discrimination_metrics', '#f39c12',
         'Harrell / Uno C-index (higher is better); error bars = bootstrap 95% CI when available',
         'discrimination_metrics'),
    ])
    if not is_ssvm:
        cal_idx = next(
            (i for i, s in enumerate(specs) if s[1] == 'calibration'),
            len(specs),
        )
        cal_buttons = [
            ('Decision Curve', 'decision_curve', '#1a7a4c',
             'stdca net benefit vs threshold at the Time horizon (KM among treated). Requires S(t).',
             'decision_curve'),
            ('Mean Calibration', 'mean_calibration', '#00b894',
             'Mean Calibration bars for the split chosen in Results to display (Average or a chosen horizon; ideal ≈ 1)',
             'mean_calibration'),
            ('Calibration Slope', 'calibration_slope', '#00a884',
             'Calibration Slope bars for the split chosen in Results to display (Average or a chosen horizon; ideal ≈ 1)',
             'calibration_slope'),
            ('ICI', 'ici', '#009670',
             'Integrated Calibration Index bars for the split chosen in Results to display (Average or a chosen horizon; ideal ≈ 0)',
             'ici'),
            ('Calibration vs Time', 'calibration_horizon', '#6c5ce7',
             'Mean Cal / Slope / ICI vs 1y–5y for the split chosen in Results to display; whiskers = bootstrap 95% CI when available',
             'calibration_horizon'),
        ]
        for offset, btn in enumerate(cal_buttons):
            specs.insert(cal_idx + 1 + offset, btn)

    insert_at = next(
        (i for i, s in enumerate(specs) if s[1] == 'calibration_horizon'),
        next(
            (i for i, s in enumerate(specs) if s[1] == 'calibration'),
            len(specs) - 1,
        ),
    ) + 1
    td_auc_buttons = [
        ('td-AUC vs Time', 'td_auc_horizon', '#0984e3',
         'Time-dependent AUC at File Selection eval horizons (split from Results to display; dashed = mean; whiskers = bootstrap 95% CI when available)',
         'td_auc_horizon'),
    ]
    for offset, btn in enumerate(td_auc_buttons):
        specs.insert(insert_at + offset, btn)

    if is_aft:
        specs.extend([
            ('AFT QQ Plot', 'aft_qq', '#9b59b6',
             'QQ plot: KM vs fitted AFT times (Train / Test / External from Results to display)', 'aft_qq'),
            ('AFT Probability P–P', 'aft_probability', '#8e44ad',
             'P–P plot: KM vs mean predicted survival (Train / Test / External from Results to display)', 'aft_probability'),
            ('AFT Accelerated Timeline', 'aft_timeline', '#6c5ce7',
             'Survival curves for low / median / high E[T] profiles (Train / Test / External from Results to display)', 'aft_timeline'),
        ])

    return specs


# UI grouping for Survival Models / Compare plot buttons (VisualizationGUI).
SURVIVAL_PLOT_GROUP_ORDER: Tuple[str, ...] = (
    'Discrimination',
    'Calibration',
    'Clinical Utility',
    'Risk Stratification',
    'Cohort & Model Output Description',
    'Baseline Curves',
)

SURVIVAL_PLOT_CATEGORY_TO_GROUP: Dict[str, str] = {
    # Discrimination (Survival Models + Compare Pipelines metric overlays)
    'c_index': 'Discrimination',
    'harrell_c_index': 'Discrimination',
    'uno_c_index': 'Discrimination',
    'td_auc': 'Discrimination',
    'td_auc_horizon': 'Discrimination',
    'discrimination_metrics': 'Discrimination',
    'risk_vs_duration': 'Discrimination',
    'ibs': 'Discrimination',
    # Calibration (+ AFT fit diagnostics)
    'calibration': 'Calibration',
    'calibration_slope': 'Calibration',
    'mean_calibration': 'Calibration',
    'ici': 'Calibration',
    'calibration_horizon': 'Calibration',
    'aft_qq': 'Calibration',
    'aft_probability': 'Calibration',
    # Clinical Utility
    'decision_curve': 'Clinical Utility',
    # Risk Stratification (+ AFT risk-profile curves)
    'risk_km': 'Risk Stratification',
    'aft_timeline': 'Risk Stratification',
    # Cohort & model output
    'censoring_timeline': 'Cohort & Model Output Description',
    'risk_distribution': 'Cohort & Model Output Description',
    # KM / Nelson-Aalen only
    'km': 'Baseline Curves',
    'median_survival': 'Baseline Curves',
    'na': 'Baseline Curves',
}


def survival_plot_group_for_category(category: str) -> str:
    """Return the Visualization UI group title for a plot category."""
    cat = (category or '').strip().lower().replace('_selected', '')
    # Exact match first so shorter keys (e.g. td_auc) do not steal longer ones.
    for key, group in SURVIVAL_PLOT_CATEGORY_TO_GROUP.items():
        if cat == key:
            return group
    for key, group in SURVIVAL_PLOT_CATEGORY_TO_GROUP.items():
        if cat.startswith(f'{key}_'):
            return group
    return 'Cohort & Model Output Description'


def chart_buttons_as_plot_specs(
    buttons: Sequence[Tuple[str, str, str, str]],
) -> List[Tuple[str, str, str, str, str]]:
    """Adapt Compare Pipelines ``(label, chart_type, color, tip)`` rows to plot specs."""
    specs: List[Tuple[str, str, str, str, str]] = []
    for row in buttons or ():
        if not row or len(row) < 4:
            continue
        text, chart_type, color, tooltip = row[0], row[1], row[2], row[3]
        specs.append((str(text), str(chart_type), str(color), str(tooltip), str(chart_type)))
    return specs


def group_plot_button_specs(
    specs: Sequence[Tuple[str, str, str, str, str]],
) -> List[Tuple[str, List[Tuple[str, str, str, str, str]]]]:
    """
    Bucket plot-button specs into ordered UI groups.

    Empty groups are omitted. Spec order within each group follows *specs*.
    """
    buckets: Dict[str, List[Tuple[str, str, str, str, str]]] = {
        title: [] for title in SURVIVAL_PLOT_GROUP_ORDER
    }
    extras: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for spec in specs:
        if not spec or len(spec) < 5:
            continue
        group = survival_plot_group_for_category(spec[4])
        if group in buckets:
            buckets[group].append(tuple(spec))  # type: ignore[arg-type]
        else:
            extras.setdefault(group, []).append(tuple(spec))  # type: ignore[arg-type]
    grouped: List[Tuple[str, List[Tuple[str, str, str, str, str]]]] = []
    for title in SURVIVAL_PLOT_GROUP_ORDER:
        items = buckets.get(title) or []
        if items:
            grouped.append((title, items))
    for title, items in extras.items():
        if items:
            grouped.append((title, items))
    return grouped


def unique_models_from_results(
    pipeline_results: Sequence[Dict[str, Any]],
) -> List[str]:
    """Unique ``Survival Model`` values in display order."""
    try:
        from survival_config import SURVIVAL_MODEL_DISPLAY_ORDER
        order = list(SURVIVAL_MODEL_DISPLAY_ORDER)
    except ImportError:
        order = []

    seen: set = set()
    found: List[str] = []
    for result in pipeline_results:
        if result.get('type') != 'csv':
            continue
        model = str(result['data'].get('Survival Model', '') or '')
        if model and model not in seen:
            seen.add(model)
            found.append(model)

    ordered = [m for m in order if m in seen]
    for model in found:
        if model not in ordered:
            ordered.append(model)
    return ordered


# ---------------------------------------------------------------------------
# Side-by-Side compare: one panel per selected pipeline combination
# ---------------------------------------------------------------------------

# Single-panel, combo-specific curve/diagnostic plots (not galleries), plus the
# CSV metric bars available on Survival Models Plots (Mean Cal, Slope, ICI, ...).
_SIDE_BY_SIDE_COMPARE_CATEGORIES: FrozenSet[str] = frozenset({
    'risk_km',
    'calibration',
    'decision_curve',
    'mean_calibration',
    'calibration_slope',
    'ici',
    'calibration_horizon',
    'td_auc_horizon',
    'discrimination_metrics',
    'risk_distribution',
    'risk_vs_duration',
    'aft_qq',
    'aft_probability',
    'aft_timeline',
})

_SIDE_BY_SIDE_AFT_CATEGORIES: FrozenSet[str] = frozenset({
    'aft_qq',
    'aft_probability',
    'aft_timeline',
})

_RISK_SCORE_COMPARE_CATEGORIES: FrozenSet[str] = frozenset({
    'risk_distribution',
    'risk_hist_train',
    'risk_hist_test',
    'risk_hist_external',
    'risk_comparison',
    'risk_hist_test_external',
    'risk_hist_train_external',
    'risk_hist_all',
    'risk_vs_duration',
})

_SIDE_BY_SIDE_METRIC_BAR_CATEGORIES: FrozenSet[str] = frozenset({
    'mean_calibration',
    'calibration_slope',
    'ici',
    'discrimination_metrics',
})


def survival_compare_snapshot_figsize(category: str) -> Tuple[float, float]:
    """Off-screen figure size for side-by-side survival plot snapshots."""
    cat = (category or '').strip().lower()
    if cat in ('calibration', 'risk_km', 'decision_curve', 'km', 'na'):
        return (5.8, 4.4)
    if cat in _SIDE_BY_SIDE_METRIC_BAR_CATEGORIES:
        return (5.2, 4.4)
    if cat in CALIBRATION_HORIZON_CATEGORIES or cat == 'calibration_horizon':
        return (7.4, 4.8)
    if cat in TD_AUC_HORIZON_CATEGORIES or cat == 'td_auc_horizon':
        return (5.8, 4.4)
    if cat in _RISK_SCORE_COMPARE_CATEGORIES:
        return (5.4, 4.0)
    if cat.startswith('aft_'):
        return (5.4, 4.2)
    return (5.5, 4.2)


def compare_plot_button_specs_for_models(
    model_names: Optional[Sequence[str]] = None,
) -> List[Tuple[str, str, str, str, str]]:
    """
    Side-by-Side plot buttons shared by selected survival models, plus AFT
    diagnostics when any selected model is Weibull / Log-Normal / Log-Logistic.

    Returns ``(label, chart_type, color, tooltip, category)`` tuples, same
    shape as ``plot_button_specs_for_model``.
    """
    names = [
        str(m or '').strip()
        for m in (model_names or [])
        if str(m or '').strip()
    ]
    if not names:
        return []

    common: Optional[set] = None
    aft_extra: set = set()
    for name in names:
        if name in ('Kaplan-Meier', 'Nelson-Aalen'):
            continue
        specs = plot_button_specs_for_model(name)
        cats = {
            spec[4] for spec in specs
            if spec[4] in _SIDE_BY_SIDE_COMPARE_CATEGORIES
        }
        common = cats if common is None else (common & cats)
        aft_extra |= {
            spec[4] for spec in specs
            if spec[4] in _SIDE_BY_SIDE_AFT_CATEGORIES
        }
    if aft_extra:
        common = (common or set()) | aft_extra
    if not common:
        return []

    ordered: List[Tuple[str, str, str, str, str]] = []
    seen: set = set()
    for name in names:
        for spec in plot_button_specs_for_model(name):
            cat = spec[4]
            if cat in common and cat not in seen:
                seen.add(cat)
                ordered.append(spec)
    return ordered


def _snapshot_survival_plot(
    data: Dict[str, Any],
    results_root: str,
    category: str,
    *,
    style: Optional[dict] = None,
    figsize: Optional[Tuple[float, float]] = None,
    calibration_horizon: Optional[str] = None,
    subset_key: str = 'train_test',
) -> Optional[np.ndarray]:
    """Render one pipeline plot off-screen and return an RGB image array."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    cat = (category or '').strip().lower().replace('_selected', '')
    sk = _normalize_survival_subset_key(subset_key)
    cat = resolve_survival_category_for_split(cat, sk)
    if figsize is None:
        figsize = survival_compare_snapshot_figsize(cat)
    style = style or {}
    font_size = style.get('font_size')
    legend_position = style.get('legend_position')
    show_values = bool(style.get('show_values', True))
    color_overrides = style.get('color_overrides')
    horizon = calibration_horizon or default_calibration_horizon_selection(
        calibration_eval_times_from_pipeline(
            [{'type': 'csv', 'data': data}], results_root,
        ),
    )

    panel = Figure(figsize=figsize)
    try:
        from shared.gui.gui_theme import apply_matplotlib_figure_theme
        apply_matplotlib_figure_theme(panel)
    except Exception:
        pass
    canvas = FigureCanvasAgg(panel)
    ok = False
    try:
        if cat in _RISK_SCORE_COMPARE_CATEGORIES:
            ok = bool(
                draw_risk_score_analysis_plot(
                    panel, data, results_root, cat,
                    color_overrides=color_overrides,
                    font_size=font_size,
                    embedded=True,
                    horizon_selection=horizon,
                    subset_key=sk,
                    overlay_splits=True,
                )
            )
        else:
            ok = bool(
                draw_saved_survival_plots(
                    panel,
                    [{'type': 'csv', 'data': data}],
                    results_root,
                    cat,
                    prefer_live=True,
                    embedded=True,
                    show_footnote=False,
                    calibration_horizon=horizon,
                    color_overrides=color_overrides,
                    font_size=font_size,
                    legend_position=legend_position,
                    show_values=show_values,
                    connect_points=bool(style.get('connect_points', True)),
                    show_ci=bool(style.get('show_ci', True)),
                    subset_key=sk,
                    show_whiskers=bool(style.get('show_whiskers', True)),
                    show_curve_ci=bool(style.get('show_curve_ci', False)),
                    show_smooth_curve=bool(
                        style.get(
                            'show_smooth_curve',
                            not bool(style.get('hide_smooth_curve', False)),
                        )
                    ),
                    calibration_n_bins=int(style.get('calibration_n_bins') or 10),
                    dca_graph_type=str(style.get('dca_graph_type') or 'net_benefit'),
                    dca_min_threshold=float(style.get('dca_min_threshold', 0.0) or 0.0),
                    dca_max_threshold=float(style.get('dca_max_threshold', 0.5) or 0.5),
                    dca_smooth_frac=float(style.get('dca_smooth_frac', 0.0) or 0.0),
                    dca_ymin=float(style.get('dca_ymin', -0.01) if style.get('dca_ymin') is not None else -0.01),
                    dca_ymax=style.get('dca_ymax'),
                    require_multi_split_calibration_bars=False,
                )
            )
    except Exception:
        ok = False

    if not ok:
        try:
            import matplotlib.pyplot as plt
            plt.close(panel)
        except Exception:
            pass
        return None

    try:
        from shared.gui.gui_theme import apply_matplotlib_figure_theme
        apply_matplotlib_figure_theme(panel)
    except Exception:
        pass
    canvas.draw()
    width, height = canvas.get_width_height()
    # tostring_rgb is the same path Clustering uses for side-by-side snapshots.
    buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8).reshape(height, width, 3)
    try:
        import matplotlib.pyplot as plt
        plt.close(panel)
    except Exception:
        pass
    return buf.copy()


def draw_survival_compare_plots(
    fig,
    pipeline_rows: Sequence[Dict[str, Any]],
    results_root: str,
    category: str,
    *,
    style: Optional[dict] = None,
    calibration_horizon: Optional[str] = None,
    subset_key: str = 'train_test',
) -> None:
    """Render one combo as a row: one readable panel per selected split.

    ``pipeline_rows`` is typically a single combination. Columns follow
    Results to display (Train, Test, External). Multiple rows stack as
    additional figure rows.
    """
    fig.clear()
    cat = (category or '').strip().lower().replace('_selected', '')
    sk = _normalize_survival_subset_key(subset_key)
    split_keys = ordered_splits_from_subset_key(sk)
    if not split_keys:
        split_keys = ('test',)
    split_titles = {'train': 'Train', 'test': 'Test', 'external': 'External'}
    snapshot_figsize = survival_compare_snapshot_figsize(cat)

    available_rows, unsupported_models = partition_side_by_side_pipeline_rows(
        pipeline_rows, cat,
    )

    combo_rows: List[Tuple[str, List[Tuple[str, Optional[np.ndarray]]]]] = []
    for row in available_rows:
        data = row.get('data') or {}
        pid = pipeline_display_label(data) or pipeline_id_from_csv_row(data)
        panels = []
        for split in split_keys:
            img = _snapshot_survival_plot(
                data,
                results_root,
                cat,
                style=style,
                figsize=snapshot_figsize,
                calibration_horizon=calibration_horizon,
                subset_key=split,
            )
            panels.append((split_titles.get(split, split.title()), img))
        combo_rows.append((pid, panels))

    any_image = any(
        img is not None
        for _pid, panels in combo_rows
        for _title, img in panels
    )
    if not any_image:
        ax = fig.add_subplot(111)
        if unsupported_models:
            message = side_by_side_unavailable_models_message(cat, unsupported_models)
        else:
            message = (
                'No plot data found for the selected pipelines.\n\n'
                'Run survival search with plots enabled, then load Final_Results.csv.'
            )
        try:
            from shared.gui.gui_theme import apply_matplotlib_axes_theme, matplotlib_theme_tokens
            t = matplotlib_theme_tokens()
            apply_matplotlib_axes_theme(ax, t=t)
            ax.text(
                0.5, 0.5, message,
                ha='center', va='center', transform=ax.transAxes, fontsize=10,
                color=t['text'], wrap=True,
            )
        except Exception:
            ax.text(
                0.5, 0.5, message,
                ha='center', va='center', transform=ax.transAxes, fontsize=10,
            )
        ax.axis('off')
        return

    plot_rows = len(combo_rows)
    footer = 1 if unsupported_models else 0
    nrows = plot_rows + footer
    ncols = len(split_keys)
    panel_w, panel_h = snapshot_figsize
    fig.set_size_inches(
        max(6.5, float(panel_w) * ncols),
        max(4.9, float(panel_h) * plot_rows + (0.9 if footer else 0.0)),
        forward=True,
    )
    title_font = 8
    if style:
        try:
            title_font = max(6, int(style.get('font_size', 8)))
        except (TypeError, ValueError):
            pass
    try:
        from shared.gui.gui_theme import apply_matplotlib_axes_theme, matplotlib_theme_tokens
        t = matplotlib_theme_tokens()
    except Exception:
        t = None
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(nrows, ncols, figure=fig, height_ratios=(
        [1.0] * plot_rows + ([0.28] if footer else [])
    ))
    for row_idx, (pid, panels) in enumerate(combo_rows):
        short_pid = pid if len(pid) <= 72 else f'{pid[:69]}...'
        for col_idx, (split_title, img) in enumerate(panels):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            if img is not None:
                ax.imshow(img)
            else:
                note = f'No {split_title} plot'
                if t is not None:
                    apply_matplotlib_axes_theme(ax, t=t)
                    ax.text(
                        0.5, 0.5, note,
                        ha='center', va='center', transform=ax.transAxes, fontsize=9,
                        color=t['text'], wrap=True,
                    )
                else:
                    ax.text(
                        0.5, 0.5, note,
                        ha='center', va='center', transform=ax.transAxes, fontsize=9,
                    )
            ax.axis('off')
            if plot_rows == 1:
                ax.set_title(split_title, fontsize=title_font, pad=4)
            else:
                ax.set_title(
                    f'{short_pid} — {split_title}',
                    fontsize=title_font, pad=4,
                )
        if plot_rows == 1:
            fig.suptitle(short_pid, fontsize=title_font + 1)
    if unsupported_models:
        ax = fig.add_subplot(gs[plot_rows, :])
        note = side_by_side_unavailable_models_message(cat, unsupported_models)
        if t is not None:
            apply_matplotlib_axes_theme(ax, t=t)
            ax.text(
                0.5, 0.5, note,
                ha='center', va='center', transform=ax.transAxes, fontsize=9,
                color=t['text'], wrap=True,
            )
        else:
            ax.text(
                0.5, 0.5, note,
                ha='center', va='center', transform=ax.transAxes, fontsize=9,
            )
        ax.axis('off')
    fig.tight_layout()
    if plot_rows == 1:
        fig.subplots_adjust(top=0.88)

