# -*- coding: utf-8 -*-
"""
Procedure report of a QuadML run.

Settings come from the output folder's ``<mode>_run_config.json`` when a
finished run left one (what the run actually used), otherwise from the current
interface, labelled as such. collect_procedure_report_data(parent) reads the
main_window widgets; save_procedure_report_txt / save_procedure_report_docx
write files for the HyperparameterTuningGUI Procedure Report dialog. Clustering
omits correlation and CV; classification, regression and survival include
bootstrap CIs; survival adds duration/event.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from shared.results.abbreviations import format_gui_method_label
from shared.results.bootstrap_ci import DEFAULT_BOOTSTRAP_ITERATIONS, mode_shows_bootstrap_ci

ReportSection = Dict[str, Any]
ProcedureReportData = Dict[str, Any]

# Dimensionality-reduction methods share the feature-selection checkbox dict.
_DR_METHODS = frozenset({
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Linear Discriminant Analysis',
    'Kernel Principal Component Analysis',
})

_RUN_CONFIG_MODELS = {
    'classification': ('classifiers', 'classifier'),
    'regression': ('regressors', 'regressor'),
    'survival': ('survival_models', 'survival_model'),
}

_MODE_TITLES = {
    'classification': 'Classification',
    'regression': 'Regression',
    'survival': 'Survival Analysis',
    'clustering': 'Clustering',
}


def _safe_text(value: Any, default: str = '—') -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _fmt_params(params: Optional[dict]) -> str:
    if not params:
        return ''
    parts = []
    for key, value in params.items():
        if key == 'method' or value in (None, ''):
            continue
        parts.append(f'{key}={value}')
    return ', '.join(parts)


def _checked_methods(
    checkbox_dict: dict,
    configs: Optional[dict] = None,
    *,
    category: str,
    detail_keys: Tuple[str, ...] = (),
    keep: Optional[Callable[[str], bool]] = None,
) -> List[Dict[str, str]]:
    configs = configs or {}
    rows: List[Dict[str, str]] = []
    for method, checkbox in (checkbox_dict or {}).items():
        if not checkbox.isChecked():
            continue
        if keep is not None and not keep(method):
            continue
        cfg = configs.get(method, {}) if isinstance(configs, dict) else {}
        details = ''
        if detail_keys:
            parts = [f'{k}={cfg[k]}' for k in detail_keys if k in cfg and cfg[k] not in (None, '')]
            details = ', '.join(parts)
        if not details and isinstance(cfg, dict):
            details = _fmt_params(cfg)
        rows.append({
            'name': format_gui_method_label(method, category),
            'details': details,
        })
    return rows


def _cleaning_params(parent) -> dict:
    params = getattr(parent, 'cleaning_params', None) or {}
    if params:
        return dict(params)
    collect = getattr(parent, '_collect_cleaning_kwargs', None)
    if callable(collect):
        try:
            collected = collect()
            if collected:
                return dict(collected)
        except Exception:
            pass
    widgets = getattr(parent, 'config_widgets', None) or {}
    if not widgets:
        return {}
    serialize = getattr(parent, '_serialize_cleaning_widgets', None)
    if callable(serialize):
        return serialize(widgets)
    out = {}
    for name, widget in widgets.items():
        if widget is None:
            continue
        if hasattr(widget, 'isChecked') and not hasattr(widget, 'value'):
            out[name] = widget.isChecked()
        elif hasattr(widget, 'value'):
            out[name] = widget.value()
    return out


_SAMPLE_LEVEL_CLEANING_METHODS = (
    'Isolation Forest',
    'Local Outlier Factor',
    'DBSCAN',
    'One-Class SVM',
)
_FEATURE_LEVEL_CLEANING_METHODS = (
    'Interquartile Range',
    'Z-Score',
    'Modified Z-Score',
)


def _cleaning_method_label(parent, method: str, sample_level_method: str) -> str:
    """Display label combining both independent cleaning selections, mirroring
    main_window's own ``_combined_cleaning_method_label`` so the report always
    matches what the GUI showed."""
    if hasattr(parent, '_combined_cleaning_method_label'):
        try:
            return parent._combined_cleaning_method_label()
        except Exception:
            pass
    none_name = getattr(parent, 'CLEANING_METHOD_NONE', 'None')
    method = (method or '').strip()
    sample_level_method = (sample_level_method or '').strip()
    has_feature = bool(method) and method != none_name
    has_sample = bool(sample_level_method) and sample_level_method != none_name and sample_level_method != method
    if has_feature and has_sample:
        return f'{format_gui_method_label(method, "cleaning")} + {format_gui_method_label(sample_level_method, "cleaning")}'
    if has_feature:
        return format_gui_method_label(method, 'cleaning')
    if has_sample:
        return format_gui_method_label(sample_level_method, 'cleaning')
    return none_name


def _cleaning_behavior_note(
    method: str,
    parent=None,
    *,
    sample_level_method: Optional[str] = None,
) -> Dict[str, str]:
    """Detection-level metadata for procedure reports.

    ``sample_level_method`` is an independently-selected additional
    Sample-Level method layered on top of a Feature-Level ``method``; the
    two are not mutually exclusive (see main_window's dual cleaning combos).
    """
    sample = getattr(parent, 'SAMPLE_LEVEL_CLEANING_METHODS', None) or _SAMPLE_LEVEL_CLEANING_METHODS
    feature = getattr(parent, 'FEATURE_LEVEL_CLEANING_METHODS', None) or _FEATURE_LEVEL_CLEANING_METHODS
    none_name = getattr(parent, 'CLEANING_METHOD_NONE', 'None')
    method = (method or '').strip()
    sample_level_method = (sample_level_method or '').strip()
    if sample_level_method == none_name:
        sample_level_method = ''
    if method in feature and sample_level_method and sample_level_method in sample:
        return {
            'detection_level': 'feature-level + sample-level',
            'detection_level_label': 'Feature-level, then sample-level',
            'note': (
                f'Both are fitted inside each CV fold on that fold\'s training rows only '
                f'(supervised search). {method} masks outlier cells to NaN first (filled '
                f'later in Imputation) — the same bounds are applied to validation/test/'
                f'external data, never recomputed from it. {sample_level_method} then '
                'scores the training fold and drops outlier samples as whole rows — '
                'validation/test/external rows are never removed. Scoring uses a '
                'temporary median-filled, RobustScaler-transformed copy; saved CSV values '
                'stay in original units.'
            ),
        }
    if not method or method == none_name:
        if sample_level_method and sample_level_method in sample:
            return _cleaning_behavior_note(sample_level_method, parent)
        return {
            'detection_level': 'none',
            'detection_level_label': 'None (baseline hygiene only)',
            'note': (
                'Outlier detection skipped. Baseline hygiene still removes exact '
                'duplicate rows and rows whose features are all missing (plus any '
                'user-excluded columns). It does not apply an absolute-150 missing '
                'rule or remove all-zero rows/columns; optional percentage missing '
                'thresholds apply only when enabled as train-fitted cleaning.'
            ),
        }
    if method in sample:
        return {
            'detection_level': 'sample-level',
            'detection_level_label': 'Sample-level (multivariate)',
            'note': (
                'Fitted inside each CV fold on that fold\'s training rows only '
                '(supervised search); outlier samples are dropped as whole rows from '
                'training folds — validation/test/external rows are never removed. '
                'Scoring uses a temporary median-filled, RobustScaler-transformed copy; '
                'saved CSV values stay in original units. Labels and IDs are excluded '
                'from scoring.'
            ),
        }
    if method in feature:
        return {
            'detection_level': 'feature-level',
            'detection_level_label': 'Feature-level (column-wise)',
            'note': (
                'Thresholds are fitted inside each CV fold on that fold\'s training rows '
                'only (supervised search); outlier cells are set to NaN (filled later in '
                'Imputation), and the same thresholds mask validation/test/external '
                'data — never recomputed from it. Optional Missing / Outlier Threshold '
                'can drop columns identically everywhere; high-missing training rows are '
                'dropped inside the fold, and the same fixed percentage can drop '
                'test/external rows independently.'
            ),
        }
    return {
        'detection_level': 'unknown',
        'detection_level_label': 'Unknown',
        'note': '',
    }


def collect_procedure_report_data(parent) -> ProcedureReportData:
    """Collect current GUI configuration into a structured report dict."""
    mode = getattr(parent, 'current_mode', 'classification') or 'classification'
    now = datetime.now()

    cleaning_method = ''
    if hasattr(parent, '_cleaning_combo_canonical'):
        cleaning_method = parent._cleaning_combo_canonical()
    elif hasattr(parent, 'clean_combo'):
        cleaning_method = parent.clean_combo.currentText()

    sample_level_cleaning_method = ''
    if hasattr(parent, '_sample_level_combo_canonical'):
        sample_level_cleaning_method = parent._sample_level_combo_canonical()
    elif hasattr(parent, 'sample_level_clean_combo'):
        sample_level_cleaning_method = parent.sample_level_clean_combo.currentText()

    corr_enabled = False
    corr_method = 'pearson'
    corr_threshold = 0.99
    if hasattr(parent, 'correlation_analysis_checkbox') and parent.correlation_analysis_checkbox is not None:
        corr_enabled = bool(parent.correlation_analysis_checkbox.isChecked())
    if hasattr(parent, 'correlation_method_combo') and parent.correlation_method_combo is not None:
        corr_method = parent.correlation_method_combo.currentText().lower()
    if hasattr(parent, 'correlation_threshold_spin') and parent.correlation_threshold_spin is not None:
        corr_threshold = float(parent.correlation_threshold_spin.value())
    # Prefer collected config if Start Procedure already ran collect_configuration
    corr_cfg = getattr(parent, 'correlation_config', None) or {}
    if corr_cfg:
        corr_enabled = bool(corr_cfg.get('enabled', corr_enabled))
        corr_method = str(corr_cfg.get('method', corr_method))
        corr_threshold = float(corr_cfg.get('threshold', corr_threshold))

    train_on_all_data = False
    if hasattr(parent, '_train_on_all_data_selected'):
        train_on_all_data = bool(parent._train_on_all_data_selected())
    elif hasattr(parent, '_classification_train_on_all_data_selected'):
        train_on_all_data = bool(parent._classification_train_on_all_data_selected())
    elif hasattr(parent, 'train_on_all_data_checkbox'):
        train_on_all_data = bool(parent.train_on_all_data_checkbox.isChecked()) and mode in (
            'classification', 'regression', 'survival',
        )

    train_pct = getattr(parent, 'train_pct', None)
    test_pct = getattr(parent, 'test_pct', None)
    if hasattr(parent, 'train_spin'):
        train_pct = parent.train_spin.value()
    if hasattr(parent, 'test_spin'):
        test_pct = parent.test_spin.value()
    elif train_pct is not None:
        test_pct = 100 - float(train_pct)
    if train_on_all_data:
        train_pct, test_pct = 100, 0

    search_method = getattr(parent, 'search_algorithm_choice', 'Random Search')
    search_budget_profile = None
    cv_method = ''
    cv_splits = None
    if hasattr(parent, 'cv_method_combo') and parent.cv_method_combo is not None:
        cv_method = parent.cv_method_combo.currentText()
    if hasattr(parent, 'cv_splits_spin') and parent.cv_splits_spin is not None:
        cv_splits = parent.cv_splits_spin.value()
    random_search_n_iter = None
    if getattr(parent, 'search_budget_combo', None) is not None:
        search_budget_profile = parent.search_budget_combo.currentText()
    elif getattr(parent, 'search_budget_profile', None):
        search_budget_profile = parent.search_budget_profile
    if getattr(parent, 'random_search_n_iter_spin', None) is not None:
        random_search_n_iter = parent.random_search_n_iter_spin.value()
    elif getattr(parent, 'random_search_n_iter', None) is not None:
        random_search_n_iter = parent.random_search_n_iter

    bootstrap_ci = False
    bootstrap_iterations = DEFAULT_BOOTSTRAP_ITERATIONS
    if mode_shows_bootstrap_ci(mode):
        if hasattr(parent, 'bootstrap_ci_checkbox') and parent.bootstrap_ci_checkbox is not None:
            bootstrap_ci = bool(parent.bootstrap_ci_checkbox.isChecked())
        if hasattr(parent, 'bootstrap_iterations_spin') and parent.bootstrap_iterations_spin is not None:
            try:
                bootstrap_iterations = int(parent.bootstrap_iterations_spin.value())
            except (TypeError, ValueError):
                bootstrap_iterations = DEFAULT_BOOTSTRAP_ITERATIONS

    cpu_percent = None
    ram_percent = None
    n_jobs_outer = None
    n_jobs_inner = None
    n_jobs_outer_uncapped = None
    cpu_budget = None
    ram_budget_gb = None
    estimated_gb_per_outer = None
    ram_capped = False
    ram_critical = False
    hp_gui = getattr(parent, 'hyperparameter_tuning_gui', None)
    if hp_gui is not None and hasattr(hp_gui, 'get_resource_percentages'):
        resources = hp_gui.get_resource_percentages()
        cpu_percent = int(resources.get('cpu_percent'))
        ram_percent = int(resources.get('ram_percent'))
    elif hasattr(parent, 'cpu_percent_spin') and parent.cpu_percent_spin is not None:
        cpu_percent = int(parent.cpu_percent_spin.value())
        if hasattr(parent, 'ram_percent_spin') and parent.ram_percent_spin is not None:
            ram_percent = int(parent.ram_percent_spin.value())
    hp_cfg = getattr(parent, 'hyperparameter_config', None) or {}
    if hp_cfg:
        search_method = hp_cfg.get('search_method', search_method)
        cv_method = hp_cfg.get('cv_method', cv_method) or cv_method
        if hp_cfg.get('cv_splits') is not None:
            cv_splits = hp_cfg.get('cv_splits')
        if hp_cfg.get('search_budget_profile'):
            search_budget_profile = hp_cfg.get('search_budget_profile')
        if hp_cfg.get('random_search_n_iter') is not None:
            random_search_n_iter = hp_cfg.get('random_search_n_iter')
        if mode_shows_bootstrap_ci(mode):
            if 'bootstrap_ci' in hp_cfg:
                bootstrap_ci = bool(hp_cfg.get('bootstrap_ci'))
            if hp_cfg.get('bootstrap_iterations') is not None:
                try:
                    bootstrap_iterations = int(hp_cfg.get('bootstrap_iterations') or bootstrap_iterations)
                except (TypeError, ValueError):
                    pass
        cpu_percent = hp_cfg.get('cpu_percent', cpu_percent)
        ram_percent = hp_cfg.get('ram_percent', ram_percent)
        n_jobs_outer = hp_cfg.get('n_jobs_outer')
        n_jobs_inner = hp_cfg.get('n_jobs_inner')
        n_jobs_outer_uncapped = hp_cfg.get('n_jobs_outer_uncapped')
        cpu_budget = hp_cfg.get('cpu_budget')
        ram_budget_gb = hp_cfg.get('ram_budget_gb')
        estimated_gb_per_outer = hp_cfg.get('estimated_gb_per_outer')
        ram_capped = bool(hp_cfg.get('ram_capped'))
        ram_critical = bool(hp_cfg.get('ram_critical'))
    if cpu_percent is not None and (n_jobs_outer is None or n_jobs_inner is None):
        try:
            from shared.search.parallel_config import compute_parallel_jobs

            plan = compute_parallel_jobs(cpu_percent, ram_percent if ram_percent is not None else 50)
            n_jobs_outer = plan['n_jobs_outer']
            n_jobs_inner = plan['n_jobs_inner']
            n_jobs_outer_uncapped = plan.get('n_jobs_outer_uncapped')
            cpu_budget = plan['cpu_budget']
            ram_budget_gb = plan['ram_budget_gb']
            estimated_gb_per_outer = plan.get('estimated_gb_per_outer')
            ram_capped = bool(plan.get('ram_capped'))
            ram_critical = bool(plan.get('ram_critical'))
            if ram_percent is None:
                ram_percent = plan['ram_percent']
        except Exception:
            pass

    imbalance_mode = ''
    balance_strategy = ''
    if mode == 'classification':
        if hasattr(parent, 'imbalance_mode_combo') and parent.imbalance_mode_combo is not None:
            imbalance_mode = parent.imbalance_mode_combo.currentText()
        if hasattr(parent, 'balance_strategy_combo') and parent.balance_strategy_combo is not None:
            balance_strategy = parent.balance_strategy_combo.currentText()
        if hp_cfg:
            imbalance_mode = hp_cfg.get('imbalance_mode', imbalance_mode) or imbalance_mode
            balance_strategy = hp_cfg.get('balance_strategy', balance_strategy) or balance_strategy

    label_column = None
    if hasattr(parent, 'get_selected_label_column'):
        label_column = parent.get_selected_label_column()
    record_id = None
    if hasattr(parent, 'get_selected_record_id_column'):
        record_id = parent.get_selected_record_id_column()
    columns_to_remove = []
    if hasattr(parent, 'get_selected_columns_to_remove'):
        columns_to_remove = parent.get_selected_columns_to_remove() or []

    survival_roles = {}
    if mode == 'survival' and hasattr(parent, 'get_survival_column_roles'):
        roles = parent.get_survival_column_roles()
        survival_roles = {
            'duration_column': getattr(roles, 'duration_column', '') or '',
            'event_column': getattr(roles, 'event_column', '') or '',
            'event_positive': getattr(roles, 'event_positive', ''),
        }

    models: List[Dict[str, str]] = []
    models_title = 'Models'
    if mode == 'regression':
        models_title = 'Regressors'
        reg_gui = getattr(parent, 'regressors_gui', None)
        boxes = getattr(reg_gui, 'regressor_checkboxes', {}) if reg_gui else {}
        models = _checked_methods(boxes, category='regressor')
    elif mode == 'survival':
        models_title = 'Survival models'
        models = _checked_methods(
            getattr(parent, 'survival_checkboxes', {}),
            category='survival_model',
        )
    elif mode == 'clustering':
        models_title = 'Clustering models'
        models = _checked_methods(
            getattr(parent, 'clustering_checkboxes', {}),
            category='clustering_model',
        )
    else:
        models_title = 'Classifiers'
        models = _checked_methods(
            getattr(parent, 'classifier_checkboxes', {}),
            category='classifier',
        )

    output_dir = getattr(parent, 'output_dir', '') or ''
    output_base = ''
    if hasattr(parent, '_output_base_directory'):
        try:
            output_base = parent._output_base_directory() or ''
        except Exception:
            output_base = getattr(parent, 'output_base_dir', '') or ''
    else:
        output_base = getattr(parent, 'output_base_dir', '') or ''

    # final_file.csv is written by preprocessing before any search; a run is complete
    # only with Final_Results.csv and no partial marker.
    run_status = 'none'
    results_status = None
    if output_dir and os.path.isdir(output_dir):
        if os.path.exists(os.path.join(output_dir, 'Final_Results.csv')):
            try:
                from shared.search.combo_results_store import read_final_results_status
                results_status = read_final_results_status(output_dir)
            except Exception:
                results_status = None
            run_status = 'partial' if (results_status or {}).get('status') == 'partial' else 'completed'
        elif os.path.exists(os.path.join(output_dir, 'final_file.csv')):
            run_status = 'started'
    run_completed = run_status == 'completed'

    data = {
        'generated_at': now.isoformat(timespec='seconds'),
        'generated_at_display': now.strftime('%Y-%m-%d %H:%M:%S'),
        'mode': mode,
        'mode_title': _MODE_TITLES.get(mode, mode.title()),
        'input_file_path': getattr(parent, 'input_file_path', '') or '',
        'external_test_file_path': getattr(parent, 'external_test_file_path', '') or '',
        'output_base_dir': output_base,
        'output_dir': output_dir,
        'label_column': label_column or '',
        'record_id_column': record_id or '',
        'columns_to_remove': list(columns_to_remove),
        'survival_roles': survival_roles,
        'cleaning': {
            'method': cleaning_method,
            'method_label': _cleaning_method_label(parent, cleaning_method, sample_level_cleaning_method),
            'sample_level_method': sample_level_cleaning_method,
            'params': _cleaning_params(parent),
            **_cleaning_behavior_note(
                cleaning_method, parent, sample_level_method=sample_level_cleaning_method,
            ),
        },
        'correlation': {
            'enabled': corr_enabled and mode != 'clustering',
            'method': corr_method,
            'threshold': corr_threshold,
            'available': mode != 'clustering',
            'scope': 'train_after_split',
        },
        'imputation': _checked_methods(
            getattr(parent, 'imp_method_checkboxes', {}),
            getattr(parent, 'imputation_configs', {}),
            category='imputation',
            detail_keys=('strategy', 'fill_value'),
        ),
        'scaling': _checked_methods(
            getattr(parent, 'scaling_method_checkboxes', {}),
            getattr(parent, 'scaling_configs', {}),
            category='scaling',
        ),
        'feature_selection': _checked_methods(
            getattr(parent, 'feature_method_checkboxes', {}),
            getattr(parent, 'feature_selection_configs', {}),
            category='feature_selection',
            detail_keys=('n_features', 'k', 'percentile'),
            keep=lambda m: m not in _DR_METHODS,
        ),
        'dimensionality_reduction': _checked_methods(
            getattr(parent, 'feature_method_checkboxes', {}),
            getattr(parent, 'feature_selection_configs', {}),
            category='feature_selection',
            detail_keys=('n_features', 'n_components'),
            keep=lambda m: m in _DR_METHODS,
        ),
        'decision_threshold': _gui_decision_threshold(parent, mode),
        'eval_horizons': _gui_eval_horizons(parent, mode),
        'source': 'gui',
        'source_path': '',
        'models_title': models_title,
        'models': models,
        'data_splitting': {
            'train_pct': train_pct,
            'test_pct': test_pct,
            'train_on_all_data': train_on_all_data,
        },
        'parameter_tuning': {
            'search_method': search_method,
            'search_budget_profile': search_budget_profile,
            'show_search_budget': True,
            'random_search_n_iter': random_search_n_iter,
            'cv_method': cv_method,
            'cv_splits': cv_splits,
            'bootstrap_ci': bootstrap_ci if mode_shows_bootstrap_ci(mode) else None,
            'bootstrap_iterations': bootstrap_iterations if mode_shows_bootstrap_ci(mode) else None,
            'show_bootstrap_ci': mode_shows_bootstrap_ci(mode),
            'imbalance_mode': imbalance_mode,
            'balance_strategy': balance_strategy,
            'show_cv': mode != 'clustering',
            'show_imbalance': mode == 'classification',
            'cpu_percent': cpu_percent,
            'ram_percent': ram_percent,
            'n_jobs_outer': n_jobs_outer,
            'n_jobs_inner': n_jobs_inner,
            'n_jobs_outer_uncapped': n_jobs_outer_uncapped,
            'cpu_budget': cpu_budget,
            'ram_budget_gb': ram_budget_gb,
            'estimated_gb_per_outer': estimated_gb_per_outer,
            'ram_capped': ram_capped,
            'ram_critical': ram_critical,
        },
        'run_summary': {
            'completed': run_completed,
            'status': run_status,
            'configurations_finished': (results_status or {}).get('configurations_finished'),
            'output_dir': output_dir,
        },
    }
    run_config = _load_run_config(output_dir, mode)
    if run_config is not None:
        _apply_run_config(data, run_config)
    if output_dir:
        _apply_run_data_identity(data, output_dir)
    return data


RUN_DATA_IDENTITY_FILENAME = 'run_data_identity.json'
_IDENTITY_FIELDS = (
    'input_file_path', 'external_test_file_path', 'label_column',
    'record_id_column', 'columns_to_remove', 'survival_roles',
)


def _file_fingerprint(path: str) -> Dict[str, Any]:
    """SHA-256 and size of a data file (empty when unreadable)."""
    import hashlib

    if not path or not os.path.isfile(path):
        return {}
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return {'sha256': digest.hexdigest(), 'size_bytes': os.path.getsize(path)}


def write_run_data_identity(parent, run_dir: str) -> None:
    """At run start, write which data this run used (paths, SHA-256, roles) to
    run_data_identity.json in ``run_dir``, so the report does not take them from
    whatever the GUI shows later."""
    data = collect_procedure_report_data(parent)
    payload: Dict[str, Any] = {k: data.get(k) for k in _IDENTITY_FIELDS}
    payload['recorded_at'] = datetime.now().isoformat(timespec='seconds')
    payload['input_file_fingerprint'] = _file_fingerprint(payload.get('input_file_path') or '')
    payload['external_file_fingerprint'] = _file_fingerprint(payload.get('external_test_file_path') or '')
    df = getattr(parent, 'df', None)
    if df is not None and hasattr(df, 'shape'):
        payload['loaded_rows'], payload['loaded_columns'] = int(df.shape[0]), int(df.shape[1])
    with open(os.path.join(run_dir, RUN_DATA_IDENTITY_FILENAME), 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, default=str)


def _apply_run_data_identity(data: ProcedureReportData, output_dir: str) -> None:
    """Use the identity recorded at run start; warn if the loaded file has changed."""
    try:
        with open(os.path.join(output_dir, RUN_DATA_IDENTITY_FILENAME), encoding='utf-8') as fh:
            ident = json.load(fh)
    except (OSError, ValueError, TypeError):
        return
    if not isinstance(ident, dict):
        return
    live_input = data.get('input_file_path') or ''
    for key in _IDENTITY_FIELDS:
        if key in ident and ident[key] is not None:
            data[key] = ident[key]
    data['data_identity'] = ident
    if live_input and os.path.abspath(live_input) != os.path.abspath(ident.get('input_file_path') or ''):
        data['data_identity_warning'] = (
            f'The currently loaded file ({live_input}) is not the file this run used.'
        )


def _gui_decision_threshold(parent, mode: str) -> str:
    """Binary decision-threshold policy shown in File Selection ('' if not applicable)."""
    if mode != 'classification':
        return ''
    try:
        from shared.gui.selected_configuration_summary import format_decision_threshold_summary_line
        return format_decision_threshold_summary_line(parent) or ''
    except Exception:
        return ''


def _format_horizons(eval_times: Any) -> str:
    try:
        days = [float(t) for t in eval_times or []]
    except (TypeError, ValueError):
        return ''
    return ', '.join(f'{d:g}' for d in days)


def _gui_eval_horizons(parent, mode: str) -> str:
    """Survival evaluation horizons as set in File Selection ('' if not applicable)."""
    if mode != 'survival':
        return ''
    getter = getattr(parent, 'get_survival_eval_horizon_settings', None)
    if not callable(getter):
        return ''
    try:
        settings = getter() or {}
    except Exception:
        return ''
    if settings.get('eval_horizon_mode') == 'auto':
        return 'Auto (10th, 30th, 50th, 70th, 90th percentiles of training event times)'
    times = _format_horizons(settings.get('eval_times'))
    return f'{times} days' if times else _safe_text(settings.get('eval_horizon_mode'))


def _load_run_config(output_dir: str, mode: str) -> Optional[Dict[str, Any]]:
    """The finished run's ``<mode>_run_config.json`` in ``output_dir``, or None."""
    if mode not in _RUN_CONFIG_MODELS or not output_dir:
        return None
    path = os.path.join(output_dir, f'{mode}_run_config.json')
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            cfg = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict) or cfg.get('mode', mode) != mode:
        return None
    cfg['_path'] = path
    return cfg


def _run_config_methods(items: Any, category: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        name = item.get('method') or item.get('name')
        if not name:
            continue
        rows.append({
            'name': format_gui_method_label(str(name), category),
            'details': _fmt_params(item.get('parameters') or {}),
        })
    return rows


def _apply_run_config(data: ProcedureReportData, cfg: Dict[str, Any]) -> None:
    """Replace interface settings with the values the run recorded."""
    mode = data['mode']
    data['source'] = 'run_config'
    data['source_path'] = cfg.get('_path', '')

    for key in ('imputation', 'scaling', 'feature_selection', 'dimensionality_reduction'):
        if key in cfg:
            category = 'feature_selection' if key == 'dimensionality_reduction' else key
            data[key] = _run_config_methods(cfg.get(key), category)
    models_key, models_category = _RUN_CONFIG_MODELS[mode]
    if models_key in cfg:
        data['models'] = _run_config_methods(cfg.get(models_key), models_category)

    if cfg.get('target_column'):
        data['label_column'] = cfg['target_column']
    if mode == 'survival':
        roles = dict(data.get('survival_roles') or {})
        for key in ('duration_column', 'event_column', 'event_positive'):
            if cfg.get(key) not in (None, ''):
                roles[key] = cfg[key]
        data['survival_roles'] = roles
        times = _format_horizons(cfg.get('eval_times'))
        if times:
            data['eval_horizons'] = f'{times} days'

    if mode == 'classification':
        if cfg.get('problem_type') == 'binary' and cfg.get('decision_threshold_mode'):
            try:
                from classification.classification_threshold import format_decision_threshold_settings
                data['decision_threshold'] = format_decision_threshold_settings(
                    cfg.get('decision_threshold_mode'), cfg.get('decision_threshold_manual'),
                )
            except Exception:
                data['decision_threshold'] = str(cfg.get('decision_threshold_mode'))
        elif cfg.get('problem_type'):
            data['decision_threshold'] = ''

    cleaning = cfg.get('data_cleaning') if isinstance(cfg.get('data_cleaning'), dict) else {}
    method = cleaning.get('method') or cfg.get('cleaning_method') or 'None'
    data['cleaning'] = {
        'method': method,
        'method_label': str(method),
        'params': cleaning.get('parameters') or {},
        'note': cleaning.get('notes') or '',
    }

    corr = cfg.get('correlation_analysis')
    if isinstance(corr, dict):
        data['correlation'] = dict(
            data.get('correlation') or {}, enabled=True,
            method=corr.get('method') or '', threshold=corr.get('threshold'),
        )
    elif corr is not None:
        data['correlation'] = dict(data.get('correlation') or {}, enabled=False)

    split = data['data_splitting']
    for key in ('train_pct', 'test_pct', 'train_on_all_data'):
        if key in cfg:
            split[key] = cfg[key]

    tuning = data['parameter_tuning']
    for key in (
        'search_method', 'search_budget_profile', 'random_search_n_iter', 'cv_method',
        'cv_splits', 'imbalance_mode', 'balance_strategy', 'n_jobs_outer', 'n_jobs_inner',
    ):
        if key in cfg:
            tuning[key] = cfg[key]
    if mode_shows_bootstrap_ci(mode):
        if 'bootstrap_ci' in cfg:
            tuning['bootstrap_ci'] = bool(cfg['bootstrap_ci'])
        if cfg.get('bootstrap_iterations') is not None:
            tuning['bootstrap_iterations'] = cfg['bootstrap_iterations']
    # Interface-only resource settings are not part of the recorded run.
    for key in (
        'cpu_percent', 'ram_percent', 'n_jobs_outer_uncapped', 'cpu_budget',
        'ram_budget_gb', 'estimated_gb_per_outer',
    ):
        tuning[key] = None
    tuning['ram_capped'] = False


def _method_lines(items: List[Dict[str, str]], empty: str = '  (none selected)') -> List[str]:
    if not items:
        return [empty]
    lines = []
    for item in items:
        name = item.get('name', '')
        details = item.get('details', '')
        if details:
            lines.append(f'  - {name} ({details})')
        else:
            lines.append(f'  - {name}')
    return lines


def format_procedure_report_text(data: ProcedureReportData) -> str:
    """Render procedure report data as plain text."""
    lines: List[str] = []
    lines.append('QuadML Procedure Report')
    lines.append('=' * 60)
    lines.append(f"Generated: {data.get('generated_at_display', '')}")
    lines.append(f"Analysis mode: {data.get('mode_title', '')}")
    if data.get('source') == 'run_config':
        lines.append(
            f"Settings source: run configuration file {_safe_text(data.get('source_path'))} "
            '(recorded at search start)'
        )
    else:
        lines.append(
            'Settings source: current interface settings '
            '(no run configuration in the output directory)'
        )
    lines.append('')

    lines.append('1. Input / Output')
    lines.append('-' * 40)
    ident = data.get('data_identity') or {}
    if ident:
        lines.append(f"  Data identity: recorded at run start ({_safe_text(ident.get('recorded_at'))})")
    else:
        lines.append('  Data identity: current interface (no run_data_identity.json in the output directory)')
    if data.get('data_identity_warning'):
        lines.append(f"  WARNING: {data['data_identity_warning']}")
    lines.append(f"  Input file: {_safe_text(data.get('input_file_path'))}")
    fp = ident.get('input_file_fingerprint') or {}
    if fp.get('sha256'):
        lines.append(f"  Input file SHA-256: {fp['sha256']}")
    if ident.get('loaded_rows') is not None:
        lines.append(f"  Loaded data: {ident['loaded_rows']} rows x {ident.get('loaded_columns')} columns")
    lines.append(f"  External test file: {_safe_text(data.get('external_test_file_path'), 'None')}")
    efp = ident.get('external_file_fingerprint') or {}
    if efp.get('sha256'):
        lines.append(f"  External file SHA-256: {efp['sha256']}")
    lines.append(f"  Output base directory: {_safe_text(data.get('output_base_dir'))}")
    lines.append(f"  Run output directory: {_safe_text(data.get('output_dir'))}")
    mode = data.get('mode')
    if mode == 'survival':
        roles = data.get('survival_roles') or {}
        lines.append(f"  Duration column: {_safe_text(roles.get('duration_column'))}")
        lines.append(f"  Event column: {_safe_text(roles.get('event_column'))}")
        lines.append(f"  Event positive value: {_safe_text(roles.get('event_positive'))}")
        if data.get('eval_horizons'):
            lines.append(f"  Evaluation horizons: {data['eval_horizons']}")
    elif mode != 'clustering':
        lines.append(f"  Label / target column: {_safe_text(data.get('label_column'))}")
        if data.get('decision_threshold'):
            lines.append(f"  Decision threshold (binary): {data['decision_threshold']}")
    lines.append(f"  Record ID column: {_safe_text(data.get('record_id_column'), 'None')}")
    remove_cols = data.get('columns_to_remove') or []
    if remove_cols:
        lines.append(f"  Columns marked for removal: {', '.join(remove_cols)}")
    else:
        lines.append('  Columns marked for removal: None')
    lines.append('')

    cleaning = data.get('cleaning') or {}
    lines.append('2. Data Cleaning')
    lines.append('-' * 40)
    lines.append(f"  Method: {_safe_text(cleaning.get('method_label') or cleaning.get('method'))}")
    level_label = cleaning.get('detection_level_label')
    if level_label:
        lines.append(f"  Detection level: {_safe_text(level_label)}")
    note = cleaning.get('note')
    if note:
        lines.append(f"  Note: {_safe_text(note)}")
    params = cleaning.get('params') or {}
    if params:
        lines.append(f"  Advanced parameters: {_fmt_params(params)}")
    else:
        lines.append('  Advanced parameters: (defaults / not customized)')
    lines.append('')

    corr = data.get('correlation') or {}
    lines.append('3. Correlation Analysis')
    lines.append('-' * 40)
    if not corr.get('available', True):
        lines.append('  Not available in Clustering mode.')
    elif corr.get('enabled'):
        lines.append('  Enabled: Yes')
        lines.append(f"  Method: {_safe_text(str(corr.get('method', '')).title())}")
        lines.append(f"  Threshold: {corr.get('threshold')}")
        lines.append(
            '  Scope: Fitted inside cross-validation on each fold\'s training rows '
            '(after outlier cleaning, before imputation); the final model refits it on the '
            'training set and applies the same feature drops to test/external.'
        )
    else:
        lines.append('  Enabled: No')
    lines.append('')

    lines.append('4. Imputation')
    lines.append('-' * 40)
    lines.extend(_method_lines(data.get('imputation') or []))
    lines.append('')

    lines.append('5. Scaling')
    lines.append('-' * 40)
    lines.extend(_method_lines(data.get('scaling') or []))
    lines.append('')

    lines.append('6. Feature Selection')
    lines.append('-' * 40)
    lines.extend(_method_lines(data.get('feature_selection') or []))
    lines.append('')

    lines.append('7. Dimensionality Reduction')
    lines.append('-' * 40)
    lines.extend(_method_lines(data.get('dimensionality_reduction') or []))
    lines.append('')

    models_title = data.get('models_title') or 'Models'
    lines.append(f'8. {models_title}')
    lines.append('-' * 40)
    lines.extend(_method_lines(data.get('models') or []))
    lines.append('')

    split = data.get('data_splitting') or {}
    lines.append('9. Data Splitting')
    lines.append('-' * 40)
    lines.append(f"  Train: {_safe_text(split.get('train_pct'))}%")
    lines.append(f"  Test: {_safe_text(split.get('test_pct'))}%")
    if split.get('train_on_all_data'):
        lines.append(
            '  Extra option: Train on all data (no internal Test split; '
            'evaluation on External only).'
        )
    lines.append('')

    tuning = data.get('parameter_tuning') or {}
    lines.append('10. Parameter Tuning')
    lines.append('-' * 40)
    lines.append(f"  Search method: {_safe_text(tuning.get('search_method'))}")
    if tuning.get('show_search_budget'):
        lines.append(f"  Search budget: {_safe_text(tuning.get('search_budget_profile') or '—')}")
    if 'random' in str(tuning.get('search_method') or '').lower():
        n_iter = tuning.get('random_search_n_iter')
        lines.append(
            f"  Random Search iterations: {_safe_text(n_iter if n_iter is not None else '—')} "
            f"per pipeline (fewer when a small grid has fewer combinations)"
        )
    if tuning.get('show_cv', True):
        lines.append(f"  Cross-validation: {_safe_text(tuning.get('cv_method'))}")
        lines.append(f"  CV splits: {_safe_text(tuning.get('cv_splits'))}")
    else:
        lines.append('  Cross-validation: Not used in Clustering mode')
    if tuning.get('show_bootstrap_ci'):
        if tuning.get('bootstrap_ci'):
            lines.append(
                f"  Bootstrap metric CIs: on "
                f"(n={_safe_text(tuning.get('bootstrap_iterations'))}, 95%)"
            )
        else:
            lines.append('  Bootstrap metric CIs: off')
    if tuning.get('show_imbalance'):
        lines.append(f"  Imbalance handling: {_safe_text(tuning.get('imbalance_mode'))}")
        lines.append(f"  Balance strategy: {_safe_text(tuning.get('balance_strategy'))}")
    if tuning.get('cpu_percent') is not None:
        lines.append(f"  CPU usage: {_safe_text(tuning.get('cpu_percent'))}%")
    if tuning.get('ram_percent') is not None:
        lines.append(f"  RAM usage: {_safe_text(tuning.get('ram_percent'))}%")
    if tuning.get('n_jobs_outer') is not None:
        lines.append(
            f"  Simultaneous combinations: up to {_safe_text(tuning.get('n_jobs_outer'))}"
        )
    if tuning.get('ram_capped'):
        uncapped = tuning.get('n_jobs_outer_uncapped')
        lines.append(
            f"  RAM limit on simultaneous combinations: "
            f"{_safe_text(uncapped)} → {_safe_text(tuning.get('n_jobs_outer'))}"
        )
    if tuning.get('cpu_budget') is not None:
        lines.append(f"  CPU cores used: {_safe_text(tuning.get('cpu_budget'))}")
    if tuning.get('ram_budget_gb') is not None:
        try:
            ram_gb = float(tuning.get('ram_budget_gb'))
            lines.append(f"  RAM budget: {ram_gb:.1f} GB")
        except (TypeError, ValueError):
            lines.append(f"  RAM budget: {_safe_text(tuning.get('ram_budget_gb'))} GB")
    lines.append('')

    run = data.get('run_summary') or {}
    lines.append('11. Run Summary')
    lines.append('-' * 40)
    status = run.get('status') or ('completed' if run.get('completed') else 'none')
    if status == 'completed':
        lines.append('  Status: Completed (Final_Results.csv present)')
        lines.append(f"  Output directory: {_safe_text(run.get('output_dir'))}")
    elif status == 'partial':
        n_done = run.get('configurations_finished')
        lines.append(
            '  Status: PARTIAL - search stopped or failed; Final_Results.csv holds only '
            f"{_safe_text(n_done)} finished configuration(s)"
        )
        lines.append(f"  Output directory: {_safe_text(run.get('output_dir'))}")
    elif status == 'started':
        lines.append('  Status: Not completed - data prepared, but no Final_Results.csv')
        lines.append(f"  Output directory: {_safe_text(run.get('output_dir'))}")
    else:
        lines.append('  Status: No completed-run artifacts detected yet')
        lines.append('  (Report reflects the current UI configuration.)')
    lines.append('')
    lines.append('End of report')
    lines.append('')
    return '\n'.join(lines)


def default_procedure_report_basename(data: ProcedureReportData) -> str:
    mode = data.get('mode') or 'procedure'
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    return f'QuadML_procedure_report_{mode}_{stamp}'


def default_procedure_report_directory(parent) -> str:
    output_dir = getattr(parent, 'output_dir', '') or ''
    if output_dir and os.path.isdir(output_dir):
        return output_dir
    if hasattr(parent, '_output_base_directory'):
        try:
            base = parent._output_base_directory() or ''
            if base and os.path.isdir(base):
                return base
        except Exception:
            pass
    return os.path.expanduser('~')


def save_procedure_report_txt(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)
        if not text.endswith('\n'):
            handle.write('\n')
    return path


def save_procedure_report_docx(path: str, data: ProcedureReportData, text: Optional[str] = None) -> str:
    try:
        from docx import Document
        from docx.shared import Pt
    except ImportError as exc:
        raise RuntimeError(
            'Word export requires the python-docx package.\n'
            'Install it with: pip install python-docx'
        ) from exc

    report_text = text if text is not None else format_procedure_report_text(data)
    doc = Document()
    heading = doc.add_heading('QuadML Procedure Report', level=1)
    for run in heading.runs:
        run.font.size = Pt(16)

    # Skip the first title line from plain text to avoid duplication
    body_lines = report_text.splitlines()
    if body_lines and body_lines[0].strip() == 'QuadML Procedure Report':
        body_lines = body_lines[1:]
    if body_lines and set(body_lines[0].strip()) <= {'='}:
        body_lines = body_lines[1:]

    for raw in body_lines:
        stripped = raw.strip()
        if stripped and set(stripped) <= {'-'}:
            continue
        if stripped and stripped[0].isdigit() and '. ' in stripped[:4]:
            para = doc.add_heading(stripped, level=2)
            for run in para.runs:
                run.font.size = Pt(13)
            continue
        para = doc.add_paragraph(raw)
        for run in para.runs:
            run.font.size = Pt(11)
            run.font.name = 'Calibri'

    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    doc.save(path)
    return path
