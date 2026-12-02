# -*- coding: utf-8 -*-
"""
Build the Selected Configuration tree on Parameter Tuning and unselect entries.

The tree lists the selected cleaning, correlation (not for clustering),
imputation, scaling, feature selection and model methods, plus display-only settings such as the search
budget, bootstrap CI and decision threshold. Removable entries carry a
section_key and method_key so they can be unchecked again; cleaning resets to
None, while the search budget and iterations are kept.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from shared.results.abbreviations import format_gui_method_label

try:
    from shared.pipeline.feature_selector import format_pca_n_components_summary
except ImportError:
    from feature_selector import format_pca_n_components_summary

# Flat row: section, method, details, section_key, method_key, removable
SelectionRow = Tuple[str, str, str, str, str, bool]

# Grouped line for UI: one row per pipeline section
# entries: list of {"section_key", "method_key", "removable"}
GroupedLine = Dict[str, Any]


def _fmt_details(cfg: dict, keys: Tuple[str, ...] = ()) -> str:
    if not cfg:
        return ''
    parts = []
    for k in keys:
        if k in cfg and cfg[k] not in (None, ''):
            parts.append(f'{k}={cfg[k]}')
    if not parts and cfg:
        extras = {k: v for k, v in cfg.items() if k != 'method'}
        if extras:
            parts.append(', '.join(f'{k}={v}' for k, v in list(extras.items())[:3]))
    return ', '.join(parts)


def _fs_detail(method: str, cfg: dict) -> str:
    if method == 'Principal Component Analysis':
        try:
            return format_pca_n_components_summary(cfg)
        except (TypeError, ValueError):
            return _fmt_details(cfg, ('n_components',))
    return _fmt_details(cfg, ('n_features', 'k', 'percentile', 'n_components'))


def _method_label(method: str, details: str, *, category: str) -> str:
    base = format_gui_method_label(method, category)
    if details:
        return f'{base} ({details})'
    return base


def format_eval_horizon_summary_line(parent) -> str:
    """One-line reminder of File Selection evaluation horizons (survival only)."""
    if getattr(parent, 'current_mode', None) != 'survival':
        return ''
    if not hasattr(parent, 'get_survival_eval_horizon_settings'):
        return ''
    try:
        settings = parent.get_survival_eval_horizon_settings() or {}
    except Exception:
        return ''

    mode = str(settings.get('eval_horizon_mode') or 'clinical_1y5y')
    custom = str(settings.get('eval_times_custom') or '').strip()
    try:
        from survival_config import (
            EVAL_HORIZON_MODE_AUTO,
            EVAL_HORIZON_MODE_CHOICES,
            EVAL_HORIZON_MODE_CUSTOM,
            labels_for_eval_times,
        )
        mode_label = next(
            (label for label, key in EVAL_HORIZON_MODE_CHOICES if key == mode),
            mode,
        )
    except ImportError:
        EVAL_HORIZON_MODE_AUTO = 'auto'
        EVAL_HORIZON_MODE_CUSTOM = 'custom'
        mode_label = mode
        labels_for_eval_times = None

    if mode == EVAL_HORIZON_MODE_AUTO:
        return f'{mode_label} (resolved at search start from train follow-up)'
    if mode == EVAL_HORIZON_MODE_CUSTOM and custom:
        return f'{mode_label}: {custom} d'

    times = settings.get('eval_times')
    if times and labels_for_eval_times is not None:
        short = ', '.join(labels_for_eval_times(list(times)))
        days = ', '.join(
            str(int(t)) if float(t) == int(t) else str(round(float(t), 1))
            for t in times
        )
        return f'{mode_label}: {short} ({days} d)'
    if times:
        days = ', '.join(str(int(t)) if float(t) == int(t) else str(t) for t in times)
        return f'{mode_label}: {days} d'
    return mode_label


def format_bootstrap_ci_summary_line(parent) -> str:
    """One-line reminder of Parameter Tuning bootstrap CI settings.

    Shown for classification, regression, and survival (not clustering).
    """
    from shared.results.bootstrap_ci import (
        DEFAULT_BOOTSTRAP_CI,
        DEFAULT_BOOTSTRAP_ITERATIONS,
        mode_shows_bootstrap_ci,
    )

    if not mode_shows_bootstrap_ci(getattr(parent, 'current_mode', None)):
        return ''
    enabled = None
    n_boot = None
    if hasattr(parent, 'bootstrap_ci_checkbox') and parent.bootstrap_ci_checkbox is not None:
        enabled = bool(parent.bootstrap_ci_checkbox.isChecked())
    if hasattr(parent, 'bootstrap_iterations_spin') and parent.bootstrap_iterations_spin is not None:
        try:
            n_boot = int(parent.bootstrap_iterations_spin.value())
        except (TypeError, ValueError):
            n_boot = None
    hp_cfg = getattr(parent, 'hyperparameter_config', None) or {}
    if enabled is None and 'bootstrap_ci' in hp_cfg:
        enabled = bool(hp_cfg.get('bootstrap_ci'))
    if n_boot is None and hp_cfg.get('bootstrap_iterations') is not None:
        try:
            n_boot = int(hp_cfg.get('bootstrap_iterations') or DEFAULT_BOOTSTRAP_ITERATIONS)
        except (TypeError, ValueError):
            n_boot = DEFAULT_BOOTSTRAP_ITERATIONS
    if enabled is None:
        enabled = bool(DEFAULT_BOOTSTRAP_CI)
    if n_boot is None:
        n_boot = 1
    if not enabled:
        return 'off'
    return f'on (n={n_boot}, 95% percentile)'


def _bootstrap_ci_summary_group(parent) -> Optional[GroupedLine]:
    bootstrap_label = format_bootstrap_ci_summary_line(parent)
    if not bootstrap_label:
        return None
    return {
        'text': 'Bootstrap metric CIs',
        'method_labels': [bootstrap_label],
        'entries': [],
        'removable': False,
    }


def _bootstrap_ci_summary_row(parent) -> Optional[dict]:
    bootstrap_label = format_bootstrap_ci_summary_line(parent)
    if not bootstrap_label:
        return None
    return {
        'text': f'Bootstrap metric CIs: {bootstrap_label}',
        'section_key': 'bootstrap_ci',
        'method_key': 'bootstrap_ci',
        'removable': False,
    }


def format_decision_threshold_summary_line(parent) -> str:
    """One-line summary of the File Selection decision threshold (binary classification)."""
    if getattr(parent, 'current_mode', None) != 'classification':
        return ''
    visible_fn = getattr(parent, '_classification_decision_threshold_ui_visible', None)
    if callable(visible_fn):
        try:
            if not visible_fn():
                return ''
        except Exception:
            return ''
    getter = getattr(parent, 'get_classification_decision_threshold_settings', None)
    if not callable(getter):
        return ''
    try:
        settings = getter() or {}
    except Exception:
        return ''
    try:
        from classification.classification_threshold import format_decision_threshold_settings
    except ImportError:
        return ''
    return format_decision_threshold_settings(
        settings.get('decision_threshold_mode'),
        settings.get('decision_threshold_manual'),
    )


def format_search_budget_summary_line(parent) -> str:
    """One-line Search Budget (Fast / Balanced / Thorough) for all task modes."""
    profile = None
    if hasattr(parent, 'search_budget_combo') and parent.search_budget_combo is not None:
        try:
            profile = parent.search_budget_combo.currentText()
        except Exception:
            profile = None
    if not profile:
        profile = getattr(parent, 'search_budget_profile', None)
    hp_cfg = getattr(parent, 'hyperparameter_config', None) or {}
    if not profile:
        profile = hp_cfg.get('search_budget_profile')
    try:
        from shared.gui.hyperparameter_tuning_gui import normalize_search_budget_profile
        return normalize_search_budget_profile(profile)
    except Exception:
        return str(profile or 'Balanced')


def format_random_search_n_iter_summary_line(parent) -> str:
    """One-line Random Search iterations when Random Search is selected."""
    if getattr(parent, 'current_mode', 'classification') == 'clustering':
        return ''  # Grid/Random split does not apply to Clustering's unified search.
    try:
        from shared.gui.hyperparameter_tuning_gui import (
            SEARCH_METHOD_RANDOM,
            coerce_random_search_n_iter,
            normalize_search_method,
        )
    except Exception:
        return ''
    choice = getattr(parent, 'search_algorithm_choice', None)
    if choice is None and hasattr(parent, 'random_radio') and parent.random_radio is not None:
        choice = SEARCH_METHOD_RANDOM if parent.random_radio.isChecked() else 'Grid Search'
    try:
        if normalize_search_method(choice or SEARCH_METHOD_RANDOM) != SEARCH_METHOD_RANDOM:
            return ''
    except Exception:
        return ''
    n_iter = None
    if hasattr(parent, 'random_search_n_iter_spin') and parent.random_search_n_iter_spin is not None:
        try:
            n_iter = int(parent.random_search_n_iter_spin.value())
        except (TypeError, ValueError):
            n_iter = None
    if n_iter is None:
        n_iter = getattr(parent, 'random_search_n_iter', None)
    hp_cfg = getattr(parent, 'hyperparameter_config', None) or {}
    if n_iter is None:
        n_iter = hp_cfg.get('random_search_n_iter')
    return f'n_iter={coerce_random_search_n_iter(n_iter)}'


def _data_cleaning_entries(parent) -> List[Dict[str, Any]]:
    """
    Up to two independent data-cleaning entries: Feature-Level (masks outlier
    cells to NaN) and Sample-Level (drops whole outlier rows) are not
    mutually exclusive, so each gets its own removable entry when active.
    Distinct section_keys ('data_cleaning_feature' / 'data_cleaning_sample')
    let unselect_configuration reset only the one the user removed.
    """
    entries: List[Dict[str, Any]] = []
    none_name = getattr(parent, 'CLEANING_METHOD_NONE', 'None')

    if hasattr(parent, 'clean_combo'):
        feature_method = parent.clean_combo.currentText()
        canonical = feature_method
        if hasattr(parent, '_cleaning_combo_canonical'):
            try:
                canonical = parent._cleaning_combo_canonical() or feature_method
            except Exception:
                canonical = feature_method
        if canonical and canonical != none_name:
            label = f'{format_gui_method_label(canonical, "cleaning")} (feature-level; cell → NaN)'
            entries.append({
                'label': label,
                'section_key': 'data_cleaning_feature',
                'method_key': canonical,
            })

    if hasattr(parent, 'sample_level_clean_combo'):
        sample_method = parent.sample_level_clean_combo.currentText()
        canonical = sample_method
        if hasattr(parent, '_sample_level_combo_canonical'):
            try:
                canonical = parent._sample_level_combo_canonical() or sample_method
            except Exception:
                canonical = sample_method
        if canonical and canonical != none_name:
            label = f'{format_gui_method_label(canonical, "cleaning")} (sample-level; drop outlier rows)'
            entries.append({
                'label': label,
                'section_key': 'data_cleaning_sample',
                'method_key': canonical,
            })

    return entries


def collect_grouped_configuration_display(parent) -> List[GroupedLine]:
    """
    Build one section group with a short title and per-method labels/entries.
    UI shows:
      Feature selection:
        Boruta
        Select K Best
    """
    groups: List[GroupedLine] = []
    mode = getattr(parent, 'current_mode', 'classification')

    n_iter_label = format_random_search_n_iter_summary_line(parent)
    if n_iter_label:
        groups.append({
            'text': 'Iterations',
            'method_labels': [n_iter_label],
            'entries': [],
            'removable': False,
        })

    budget_label = format_search_budget_summary_line(parent)
    if budget_label:
        groups.append({
            'text': 'Search budget',
            'method_labels': [budget_label],
            'entries': [],
            'removable': False,
        })

    if mode == 'clustering':
        gt_col = '(None)'
        if hasattr(parent, 'get_clustering_ground_truth_column'):
            gt_col = parent.get_clustering_ground_truth_column() or '(None)'
        suffix = ' (ARI / NMI / FM after search)' if gt_col != '(None)' else ' (optional)'
        groups.append({
            'text': 'Benchmark evaluation',
            'method_labels': [f'Ground-truth column: {gt_col}{suffix}'],
            'entries': [],
            'removable': False,
        })

    cleaning_entries = _data_cleaning_entries(parent)
    if cleaning_entries:
        groups.append({
            'text': 'Data cleaning',
            'method_labels': [e['label'] for e in cleaning_entries],
            'entries': [
                {
                    'section_key': e['section_key'],
                    'method_key': e['method_key'],
                    'removable': True,
                }
                for e in cleaning_entries
            ],
            'removable': True,
        })

    if mode != 'clustering':
        corr_enabled = False
        corr_method = 'pearson'
        corr_threshold = 0.99
        corr_cb = getattr(parent, 'correlation_analysis_checkbox', None)
        if corr_cb is not None:
            corr_enabled = bool(corr_cb.isChecked())
        corr_combo = getattr(parent, 'correlation_method_combo', None)
        if corr_combo is not None:
            corr_method = (corr_combo.currentText() or 'pearson').strip().lower()
        corr_spin = getattr(parent, 'correlation_threshold_spin', None)
        if corr_spin is not None:
            try:
                corr_threshold = float(corr_spin.value())
            except (TypeError, ValueError):
                corr_threshold = 0.99
        if corr_enabled:
            corr_label = (
                f'{corr_method.title()} (threshold={corr_threshold:g}; '
                f'train only after split)'
            )
            groups.append({
                'text': 'Correlation analysis',
                'method_labels': [corr_label],
                'entries': [{
                    'section_key': 'correlation',
                    'method_key': corr_method,
                    'removable': True,
                }],
                'removable': True,
            })

    imp_boxes = getattr(parent, 'imp_method_checkboxes', {})
    imp_cfg = getattr(parent, 'imputation_configs', {})
    imp_labels: List[str] = []
    imp_entries: List[dict] = []
    for method, cb in imp_boxes.items():
        if cb.isChecked():
            detail = ''
            if method == 'Simple Imputation':
                detail = _fmt_details(imp_cfg.get(method, {}), ('strategy', 'fill_value'))
            imp_labels.append(_method_label(method, detail, category='imputation'))
            imp_entries.append({
                'section_key': 'imputation',
                'method_key': method,
                'removable': True,
            })
    if imp_labels:
        groups.append({
            'text': 'Imputations',
            'method_labels': imp_labels,
            'entries': imp_entries,
            'removable': True,
        })

    scale_boxes = getattr(parent, 'scaling_method_checkboxes', {})
    scale_cfg = getattr(parent, 'scaling_configs', {})
    scale_labels: List[str] = []
    scale_entries: List[dict] = []
    for method, cb in scale_boxes.items():
        if cb.isChecked():
            detail = _fmt_details(scale_cfg.get(method, {}))
            scale_labels.append(_method_label(method, detail, category='scaling'))
            scale_entries.append({
                'section_key': 'scaling',
                'method_key': method,
                'removable': True,
            })
    if scale_labels:
        groups.append({
            'text': 'Scalings',
            'method_labels': scale_labels,
            'entries': scale_entries,
            'removable': True,
        })

    fs_boxes = getattr(parent, 'feature_method_checkboxes', {})
    fs_cfg = getattr(parent, 'feature_selection_configs', {})
    fs_labels: List[str] = []
    fs_entries: List[dict] = []
    dr_labels: List[str] = []
    dr_entries: List[dict] = []
    fs_gui = getattr(parent, 'feature_selection_gui', None)
    if mode in ('clustering', 'regression', 'classification', 'survival') and fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
        for method, params in (fs_gui.get_feature_selection_config() or []):
            detail = _fs_detail(method, params if isinstance(params, dict) else fs_cfg.get(method, {}))
            fs_labels.append(_method_label(method, detail, category='feature_selection'))
            fs_entries.append({
                'section_key': 'feature_selection',
                'method_key': method,
                'removable': True,
            })
        for method, params in (fs_gui.get_dimensionality_reduction_config() or []):
            detail = _fs_detail(method, params if isinstance(params, dict) else {})
            dr_labels.append(_method_label(method, detail, category='feature_selection'))
            dr_entries.append({
                'section_key': 'dimensionality_reduction',
                'method_key': method,
                'removable': method != 'None',
            })
        if fs_labels:
            groups.append({
                'text': 'Feature selection',
                'method_labels': fs_labels,
                'entries': fs_entries,
                'removable': True,
            })
        if dr_labels:
            groups.append({
                'text': 'Dimensionality reduction',
                'method_labels': dr_labels,
                'entries': dr_entries,
                'removable': True,
            })
        if fs_labels or dr_labels:
            format_feature_pipeline = None
            if mode == 'regression':
                try:
                    from regression.regression_config import format_feature_pipeline
                except ImportError:
                    try:
                        from regression_config import format_feature_pipeline
                    except ImportError:
                        format_feature_pipeline = None
            elif mode == 'classification':
                try:
                    from classification.classification_config import format_feature_pipeline
                except ImportError:
                    try:
                        from classification_config import format_feature_pipeline
                    except ImportError:
                        format_feature_pipeline = None
            else:
                try:
                    from clustering.clustering_config import format_feature_pipeline
                except ImportError:
                    try:
                        from clustering_config import format_feature_pipeline
                    except ImportError:
                        format_feature_pipeline = None
            if format_feature_pipeline is not None:
                fs0 = (fs_gui.get_feature_selection_config() or [('None', {})])[0]
                dr0 = (fs_gui.get_dimensionality_reduction_config() or [('None', {})])[0]
                order = format_feature_pipeline(fs0[0], fs0[1], dr0[0], dr0[1])
                groups.append({
                    'text': 'Feature pipeline order',
                    'method_labels': [order],
                    'entries': [],
                    'removable': False,
                })
    else:
        for method, cb in fs_boxes.items():
            if cb.isChecked():
                detail = _fs_detail(method, fs_cfg.get(method, {}))
                fs_labels.append(_method_label(method, detail, category='feature_selection'))
                fs_entries.append({
                    'section_key': 'feature_selection',
                    'method_key': method,
                    'removable': True,
                })
        if fs_labels:
            groups.append({
                'text': 'Feature selection',
                'method_labels': fs_labels,
                'entries': fs_entries,
                'removable': True,
            })

    model_labels: List[str] = []
    model_entries: List[dict] = []
    section_title = 'Classifiers'

    if mode == 'classification':
        threshold_label = format_decision_threshold_summary_line(parent)
        if threshold_label:
            groups.append({
                'text': 'Decision threshold',
                'method_labels': [threshold_label],
                'entries': [],
                'removable': False,
            })
        group = _bootstrap_ci_summary_group(parent)
        if group:
            groups.append(group)

    if mode == 'regression':
        group = _bootstrap_ci_summary_group(parent)
        if group:
            groups.append(group)

    if mode == 'regression' and hasattr(parent, 'regressors_gui'):
        section_title = 'Regressors'
        model_category = 'regressor'
        reg_boxes = getattr(parent.regressors_gui, 'regressor_checkboxes', {})
        for name, cb in reg_boxes.items():
            if cb.isChecked():
                model_labels.append(format_gui_method_label(name, model_category))
                model_entries.append({
                    'section_key': 'regressor',
                    'method_key': name,
                    'removable': True,
                })
    elif mode == 'survival':
        horizon_label = format_eval_horizon_summary_line(parent)
        if horizon_label:
            groups.append({
                'text': 'Evaluation horizons',
                'method_labels': [horizon_label],
                'entries': [],
                'removable': False,
            })
        group = _bootstrap_ci_summary_group(parent)
        if group:
            groups.append(group)
        model_category = 'survival_model'
        surv_boxes = getattr(parent, 'survival_checkboxes', {})
        descriptive_labels = []
        descriptive_entries = []
        predictive_labels = []
        predictive_entries = []
        try:
            from survival_loader import SURVIVAL_MODELS_DESCRIPTIVE_ONLY
        except ImportError:
            SURVIVAL_MODELS_DESCRIPTIVE_ONLY = frozenset({
                'Kaplan-Meier',
                'Nelson-Aalen',
            })
        for name, cb in surv_boxes.items():
            if not cb.isChecked():
                continue
            label = format_gui_method_label(name, model_category)
            entry = {
                'section_key': 'survival_model',
                'method_key': name,
                'removable': True,
            }
            if name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY:
                descriptive_labels.append(label)
                descriptive_entries.append(entry)
            else:
                predictive_labels.append(label)
                predictive_entries.append(entry)
        if descriptive_labels:
            groups.append({
                'text': 'Descriptive analysis',
                'method_labels': descriptive_labels,
                'entries': descriptive_entries,
                'removable': True,
            })
        if predictive_labels:
            groups.append({
                'text': 'Survival models',
                'method_labels': predictive_labels,
                'entries': predictive_entries,
                'removable': True,
            })
    elif mode == 'clustering':
        section_title = 'Clustering models'
        model_category = 'clustering_model'
        clust_boxes = getattr(parent, 'clustering_checkboxes', {})
        for name, cb in clust_boxes.items():
            if cb.isChecked():
                model_labels.append(format_gui_method_label(name, model_category))
                model_entries.append({
                    'section_key': 'clustering_model',
                    'method_key': name,
                    'removable': True,
                })
    else:
        model_category = 'classifier'
        clf_boxes = getattr(parent, 'classifier_checkboxes', {})
        for name, cb in clf_boxes.items():
            if cb.isChecked():
                model_labels.append(format_gui_method_label(name, model_category))
                model_entries.append({
                    'section_key': 'classifier',
                    'method_key': name,
                    'removable': True,
                })

    if model_labels:
        groups.append({
            'text': section_title,
            'method_labels': model_labels,
            'entries': model_entries,
            'removable': True,
        })

    return groups


def collect_per_method_configuration_display(parent) -> List[GroupedLine]:
    """
    One list row per selected method so Remove can uncheck a single choice.

    Active data-cleaning methods are removable and reset to None.
    """
    rows: List[GroupedLine] = []
    mode = getattr(parent, 'current_mode', 'classification')

    for entry in _data_cleaning_entries(parent):
        rows.append({
            'text': f'Data cleaning: {entry["label"]}',
            'section_key': entry['section_key'],
            'method_key': entry['method_key'],
            'removable': True,
        })

    if mode != 'clustering':
        corr_cb = getattr(parent, 'correlation_analysis_checkbox', None)
        if corr_cb is not None and corr_cb.isChecked():
            corr_method = 'pearson'
            corr_threshold = 0.99
            corr_combo = getattr(parent, 'correlation_method_combo', None)
            if corr_combo is not None:
                corr_method = (corr_combo.currentText() or 'pearson').strip().lower()
            corr_spin = getattr(parent, 'correlation_threshold_spin', None)
            if corr_spin is not None:
                try:
                    corr_threshold = float(corr_spin.value())
                except (TypeError, ValueError):
                    corr_threshold = 0.99
            rows.append({
                'text': (
                    f'Correlation analysis: {corr_method.title()} '
                    f'(threshold={corr_threshold:g}; train only after split)'
                ),
                'section_key': 'correlation',
                'method_key': corr_method,
                'removable': True,
            })

    imp_boxes = getattr(parent, 'imp_method_checkboxes', {})
    imp_cfg = getattr(parent, 'imputation_configs', {})
    for method, cb in imp_boxes.items():
        if not cb.isChecked():
            continue
        detail = ''
        if method == 'Simple Imputation':
            detail = _fmt_details(imp_cfg.get(method, {}), ('strategy', 'fill_value'))
        rows.append({
            'text': f'Imputation: {_method_label(method, detail, category="imputation")}',
            'section_key': 'imputation',
            'method_key': method,
            'removable': True,
        })

    scale_boxes = getattr(parent, 'scaling_method_checkboxes', {})
    scale_cfg = getattr(parent, 'scaling_configs', {})
    for method, cb in scale_boxes.items():
        if not cb.isChecked():
            continue
        detail = _fmt_details(scale_cfg.get(method, {}))
        rows.append({
            'text': f'Scaling: {_method_label(method, detail, category="scaling")}',
            'section_key': 'scaling',
            'method_key': method,
            'removable': True,
        })

    fs_boxes = getattr(parent, 'feature_method_checkboxes', {})
    fs_cfg = getattr(parent, 'feature_selection_configs', {})
    for method, cb in fs_boxes.items():
        if not cb.isChecked():
            continue
        detail = _fs_detail(method, fs_cfg.get(method, {}))
        rows.append({
            'text': f'Feature selection: {_method_label(method, detail, category="feature_selection")}',
            'section_key': 'feature_selection',
            'method_key': method,
            'removable': True,
        })

    budget_label = format_search_budget_summary_line(parent)
    if budget_label:
        rows.append({
            'text': f'Search budget: {budget_label}',
            'section_key': 'search_budget',
            'method_key': 'search_budget',
            'removable': False,
        })

    if mode == 'classification':
        threshold_label = format_decision_threshold_summary_line(parent)
        if threshold_label:
            rows.append({
                'text': f'Decision threshold: {threshold_label}',
                'section_key': 'decision_threshold',
                'method_key': 'decision_threshold',
                'removable': False,
            })

    if mode in ('classification', 'regression'):
        row = _bootstrap_ci_summary_row(parent)
        if row:
            rows.append(row)

    if mode == 'regression' and hasattr(parent, 'regressors_gui'):
        section_title = 'Regressor'
        section_key = 'regressor'
        model_category = 'regressor'
        boxes = getattr(parent.regressors_gui, 'regressor_checkboxes', {})
    elif mode == 'survival':
        horizon_label = format_eval_horizon_summary_line(parent)
        if horizon_label:
            rows.append({
                'text': f'Evaluation horizons: {horizon_label}',
                'section_key': 'eval_horizons',
                'method_key': 'eval_horizons',
                'removable': False,
            })
        bootstrap_row = _bootstrap_ci_summary_row(parent)
        if bootstrap_row:
            rows.append(bootstrap_row)
        section_title = 'Survival model'
        section_key = 'survival_model'
        model_category = 'survival_model'
        boxes = getattr(parent, 'survival_checkboxes', {})
    elif mode == 'clustering':
        section_title = 'Clustering model'
        section_key = 'clustering_model'
        model_category = 'clustering_model'
        boxes = getattr(parent, 'clustering_checkboxes', {})
    else:
        section_title = 'Classifier'
        section_key = 'classifier'
        model_category = 'classifier'
        boxes = getattr(parent, 'classifier_checkboxes', {})

    for name, cb in boxes.items():
        if not cb.isChecked():
            continue
        rows.append({
            'text': f'{section_title}: {format_gui_method_label(name, model_category)}',
            'section_key': section_key,
            'method_key': name,
            'removable': True,
        })

    return rows


def collect_selected_configuration_rows(parent) -> List[SelectionRow]:
    """Flatten grouped display back to per-method rows (for clear-all helpers)."""
    rows: List[SelectionRow] = []
    for group in collect_grouped_configuration_display(parent):
        for ent in group.get('entries') or []:
            sk = ent['section_key']
            mk = ent['method_key']
            rows.append((sk, mk, '', sk, mk, ent.get('removable', True)))
    return rows


def unselect_configuration(parent, section_key: str, method_key: str) -> None:
    """Uncheck / deselect one pipeline item (mirrors section-specific toggle off)."""
    if section_key == 'data_cleaning_feature':
        none_method = getattr(parent, 'CLEANING_METHOD_NONE', 'None')
        if hasattr(parent, '_set_cleaning_method'):
            parent._set_cleaning_method(none_method)
        return

    if section_key == 'data_cleaning_sample':
        none_method = getattr(parent, 'CLEANING_METHOD_NONE', 'None')
        if hasattr(parent, '_set_sample_level_method'):
            parent._set_sample_level_method(none_method)
        return

    if section_key == 'data_cleaning':
        # 'data_cleaning' is the key from before cleaning was split into
        # 'data_cleaning_feature' and 'data_cleaning_sample'. The info-only rows of
        # the tuning tree still use it; kept for compatibility.
        none_method = getattr(parent, 'CLEANING_METHOD_NONE', 'None')
        if hasattr(parent, '_set_cleaning_method'):
            parent._set_cleaning_method(none_method)
        return

    if section_key == 'correlation':
        corr_cb = getattr(parent, 'correlation_analysis_checkbox', None)
        if corr_cb is not None:
            corr_cb.blockSignals(True)
            corr_cb.setChecked(False)
            corr_cb.blockSignals(False)
            if hasattr(parent, '_toggle_correlation_controls_enabled'):
                parent._toggle_correlation_controls_enabled(False)
        return

    if section_key == 'imputation':
        gui = getattr(parent, 'imputation_gui', None)
        if gui and hasattr(gui, '_uncheck_imputation_method'):
            gui._uncheck_imputation_method(method_key)
        return

    if section_key == 'scaling':
        cb = getattr(parent, 'scaling_method_checkboxes', {}).get(method_key)
        if cb:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            if hasattr(parent, 'scaling_gui'):
                parent.scaling_gui.toggle_scaling_method_visibility(method_key, False)
        return

    if section_key == 'feature_selection':
        cb = getattr(parent, 'feature_method_checkboxes', {}).get(method_key)
        if cb:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            if hasattr(parent, 'feature_selection_gui'):
                parent.feature_selection_gui.toggle_feature_method_visibility(method_key, False)
        return

    if section_key == 'dimensionality_reduction':
        fs_gui = getattr(parent, 'feature_selection_gui', None)
        if method_key == 'None':
            none_cb = getattr(fs_gui, 'clustering_dr_none_checkbox', None) if fs_gui else None
            if none_cb is not None:
                none_cb.blockSignals(True)
                none_cb.setChecked(False)
                none_cb.blockSignals(False)
                if hasattr(fs_gui, '_sync_dr_select_all_button'):
                    fs_gui._sync_dr_select_all_button()
            return
        cb = getattr(parent, 'feature_method_checkboxes', {}).get(method_key)
        if cb:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            if fs_gui is not None:
                fs_gui.toggle_feature_method_visibility(method_key, False)
        return

    if section_key == 'classifier':
        cb = getattr(parent, 'classifier_checkboxes', {}).get(method_key)
        if cb:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            if hasattr(parent, 'classifiers_gui'):
                parent.classifiers_gui.toggle_classifier_method_visibility(method_key, False)
        return

    if section_key == 'regressor':
        reg_gui = getattr(parent, 'regressors_gui', None)
        cb = getattr(reg_gui, 'regressor_checkboxes', {}).get(method_key) if reg_gui else None
        if cb:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            reg_gui.toggle_regressor_method_visibility(method_key, False)
        return

    if section_key == 'survival_model':
        cb = getattr(parent, 'survival_checkboxes', {}).get(method_key)
        if cb:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            if hasattr(parent, 'survival_gui'):
                parent.survival_gui.toggle_survival_method_visibility(method_key, False)
        return

    if section_key == 'clustering_model':
        cb = getattr(parent, 'clustering_checkboxes', {}).get(method_key)
        if cb:
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            clustering_gui = getattr(parent, 'clustering_gui', None)
            if clustering_gui is not None:
                clustering_gui.toggle_clustering_method_visibility(method_key, False)
        return


def unselect_group_entries(parent, entries: List[dict]) -> None:
    for ent in entries or []:
        unselect_configuration(parent, ent['section_key'], ent['method_key'])


def clear_removable_selections(parent) -> None:
    """Uncheck all removable pipeline selections (active cleaning resets to None)."""
    for group in collect_grouped_configuration_display(parent):
        if group.get('removable'):
            unselect_group_entries(parent, group.get('entries'))
