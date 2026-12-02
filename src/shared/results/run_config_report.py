# -*- coding: utf-8 -*-
"""
JSON catalogs of selected pipeline methods for the
classification/regression/survival_run_config.json files written by SEARCH_*.

Each entry (imputation, scaling, feature selection, models) has method/name,
parameters, parameter_selection (user / auto / default / fixed), optional
hyperparameter_grid (pipeline prefixes stripped) and notes. Auto grids come
from IMPUTATION/SCALING OPTIMIZATION_GRIDS or the model param grids; empty FS
params fall back to FEATURE_SELECTION_PARAM_GRIDS. resolve_cleaning_detail
prefers the GUI's in-memory cleaning_detail.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence


def resolve_cleaning_detail(search: Any) -> Dict[str, Any]:
    """Prefer in-memory cleaning_detail from the GUI/search kwargs, else method name only.

    When outlier cleaning is deferred (class/reg/surv), the cleaning step may leave
    ``cleaning_detail['method']`` as ``None`` while ``cleaning_method`` still
    holds the user's selection (e.g. ``Z-Score``). Prefer that label so run
    configs do not report None incorrectly.
    """
    cleaning_method = getattr(search, 'cleaning_method', None)
    cleaning_detail = getattr(search, 'cleaning_detail', None)
    if isinstance(cleaning_detail, dict) and cleaning_detail:
        detail_method = cleaning_detail.get('method')
        detail_is_none = (
            detail_method is None
            or str(detail_method).strip() in ('', 'None')
        )
        method_is_real = bool(
            cleaning_method is not None
            and str(cleaning_method).strip() not in ('', 'None')
        )
        if detail_is_none and method_is_real:
            patched = dict(cleaning_detail)
            patched['method'] = cleaning_method
            return patched
        return cleaning_detail
    return {
        'method': cleaning_method,
        'parameters': {},
        'parameter_selection': 'unknown',
    }


def _json_safe(value: Any) -> Any:
    """Convert numpy / nested structures into JSON-serializable Python types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return [_json_safe(v) for v in value.tolist()]
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    if hasattr(value, 'tolist') and callable(value.tolist):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def _as_dict(params: Any) -> Dict[str, Any]:
    if params is None:
        return {}
    if isinstance(params, Mapping):
        return {str(k): _json_safe(v) for k, v in params.items()}
    return {}


def _strip_pipeline_prefix(grid: Mapping[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for key, values in (grid or {}).items():
        short = key.split('__', 1)[-1] if isinstance(key, str) else str(key)
        clean[short] = _json_safe(values)
    return clean


def summarize_search_space(space: Any, formatter) -> Any:
    """JSON-friendly summary of a searched space (grid lists or distributions), with
    pipeline prefixes stripped; ``formatter`` renders one value (task module's
    ``format_distribution_for_display``). A list of spaces gives one entry per branch."""
    if space is None:
        return {}
    if isinstance(space, (list, tuple)):
        return [summarize_search_space(branch, formatter) for branch in space]
    return {
        (key.split('__', 1)[-1] if isinstance(key, str) else str(key)): formatter(value)
        for key, value in dict(space).items()
    }


SEARCH_CANDIDATES_COLUMN = 'Search Candidates'


def search_candidates_evaluated(search_algorithm: Any) -> Optional[int]:
    """Hyperparameter candidates a fitted Grid/Random search actually evaluated."""
    results = getattr(search_algorithm, 'cv_results_', None) or {}
    params = results.get('params') if isinstance(results, dict) else None
    return len(params) if params is not None else None


def search_budget_fields(search: Any) -> Dict[str, Any]:
    """Search budget and requested Random Search iterations for a run config."""
    method = str(getattr(search, 'method', '') or '')
    is_random = 'random' in method.lower()
    return {
        'search_budget_profile': getattr(search, 'search_budget_profile', None),
        'random_search_n_iter': getattr(search, 'random_search_n_iter', None) if is_random else None,
        'search_candidates_note': (
            'Hyperparameter spaces below are those searched (after the search budget). '
            'Candidates evaluated per pipeline are in the Final_Results "Search Candidates" '
            'column (Random Search uses fewer when a discrete space has fewer combinations).'
        ),
    }


def input_feature_fields(search: Any) -> Dict[str, Any]:
    """Number of encoded features entering every pipeline of the run (same for all)."""
    X_train = getattr(search, 'X_train', None)
    n_input = int(X_train.shape[1]) if getattr(X_train, 'shape', None) is not None else None
    return {
        'n_input_features': n_input,
        'n_input_features_note': (
            'Encoded features entering each pipeline, before the in-pipeline column drops '
            '(missing-value threshold, correlation filter) and feature selection; the count '
            'kept by feature selection is the "Selected Features" column of Final_Results.csv.'
        ),
    }


def attach_searched_spaces(search: Any, pipeline: Dict[str, Any], models_key: str, formatter) -> None:
    """Replace backend catalog grids with the spaces the search uses (search budget and
    search method applied), via the search's ``_model_search_space`` /
    ``_imputation_search_space``."""
    model_space = getattr(search, '_model_search_space', None)
    imputation_space = getattr(search, '_imputation_search_space', None)
    for entry in pipeline.get(models_key) or []:
        if not isinstance(entry, dict) or model_space is None:
            continue
        try:
            entry['hyperparameter_grid'] = summarize_search_space(model_space(entry.get('name')), formatter)
        except Exception:
            continue
        entry.pop('param_distributions', None)
        if entry.get('parameter_selection') == 'user':
            entry['notes'] = (
                'Searched space with More Configs pins fixed to one value; '
                'other keys remain searchable.'
            )
        else:
            entry['notes'] = 'Searched space (search budget and search method applied).'
    for entry in pipeline.get('imputation') or []:
        if not isinstance(entry, dict) or imputation_space is None:
            continue
        try:
            space = imputation_space(entry.get('method'))
        except Exception:
            continue
        if space is not None:
            entry['hyperparameter_grid'] = summarize_search_space(space, formatter)


def _fs_default_params(method: Any) -> Dict[str, Any]:
    """Readable defaults from FEATURE_SELECTION_PARAM_GRIDS (skip meta keys)."""
    try:
        from shared.pipeline.feature_selector import FEATURE_SELECTION_PARAM_GRIDS
    except ImportError:
        return {}
    grid = FEATURE_SELECTION_PARAM_GRIDS.get(method, {}) or {}
    out: Dict[str, Any] = {}
    for pname, pinfo in grid.items():
        if pname in ('auto_optimized',) or not isinstance(pinfo, Mapping):
            continue
        if 'default' in pinfo:
            out[pname] = _json_safe(pinfo['default'])
        elif 'values' in pinfo:
            out[pname] = _json_safe(pinfo['values'])
    return out


def summarize_imputation_methods(
    imputation_methods: Optional[Sequence[Any]],
    *,
    optimization_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Format ``[(strategy, method, params), ...]`` for run config.

    Includes backend ``IMPUTATION_OPTIMIZATION_GRIDS`` when the method is
    auto-tuned during search.
    """
    if optimization_grids is None:
        try:
            from shared.pipeline.imputation import IMPUTATION_OPTIMIZATION_GRIDS as _grids
            optimization_grids = _grids
        except ImportError:
            optimization_grids = {}

    rows: List[Dict[str, Any]] = []
    for item in imputation_methods or []:
        strategy, method, params = None, None, {}
        if isinstance(item, (list, tuple)):
            if len(item) >= 3:
                strategy, method, params = item[0], item[1], item[2]
            elif len(item) == 2:
                method, params = item[0], item[1]
            elif len(item) == 1:
                method = item[0]
        elif isinstance(item, Mapping):
            strategy = item.get('strategy')
            method = item.get('method') or item.get('name')
            params = item.get('parameters') or item.get('params') or {}
        else:
            method = item
        params_d = _as_dict(params)
        opt = dict((optimization_grids or {}).get(method, {}) or {})
        entry: Dict[str, Any] = {
            'method': method,
            'parameters': params_d,
        }
        if strategy is not None and str(strategy).strip() != '':
            entry['strategy'] = strategy
        if opt:
            entry['hyperparameter_grid'] = _strip_pipeline_prefix(opt)
            entry['parameter_selection'] = 'auto'
            entry['notes'] = (
                'Hyperparameters tuned during Grid/Random search from backend ranges.'
            )
        elif params_d:
            entry['parameter_selection'] = 'user'
            entry['notes'] = 'GUI / More Configs values applied for this imputer.'
        else:
            entry['parameter_selection'] = 'fixed'
            entry['notes'] = (
                'No tunable hyperparameters beyond strategy (if set); '
                'backend defaults apply.'
            )
        rows.append(entry)
    return rows


def summarize_scaling_methods(
    scaling_methods: Optional[Sequence[Any]],
    *,
    optimization_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Format ``[(method, params), ...]`` plus optional backend optimization grids."""
    if optimization_grids is None:
        try:
            from shared.pipeline.scaling import SCALING_OPTIMIZATION_GRIDS as _grids
            optimization_grids = _grids
        except ImportError:
            optimization_grids = {}

    rows: List[Dict[str, Any]] = []
    for item in scaling_methods or []:
        method, params = None, {}
        if isinstance(item, (list, tuple)):
            if len(item) >= 2:
                method, params = item[0], item[1]
            elif len(item) == 1:
                method = item[0]
        elif isinstance(item, Mapping):
            method = item.get('method') or item.get('name')
            params = item.get('parameters') or item.get('params') or {}
        else:
            method = item
        params_d = _as_dict(params)
        opt = dict((optimization_grids or {}).get(method, {}) or {})
        entry: Dict[str, Any] = {
            'method': method,
            'parameters': params_d,
        }
        if opt:
            entry['hyperparameter_grid'] = _strip_pipeline_prefix(opt)
            entry['parameter_selection'] = 'auto'
            entry['notes'] = (
                'Hyperparameters tuned during Grid/Random search from backend ranges.'
            )
        elif params_d:
            entry['parameter_selection'] = 'user'
        else:
            entry['parameter_selection'] = 'fixed'
            entry['notes'] = 'No tunable hyperparameters for this scaler.'
        rows.append(entry)
    return rows


def summarize_feature_selection_methods(
    feature_selection_algorithms: Optional[Sequence[Any]],
) -> List[Dict[str, Any]]:
    """Format ``[(method, params), ...]`` for run config."""
    rows: List[Dict[str, Any]] = []
    for item in feature_selection_algorithms or []:
        method, params = None, {}
        if isinstance(item, (list, tuple)):
            if len(item) >= 2:
                method, params = item[0], item[1]
            elif len(item) == 1:
                method = item[0]
        elif isinstance(item, Mapping):
            method = item.get('method') or item.get('name')
            params = item.get('parameters') or item.get('params') or {}
        else:
            method = item
        params_d = _as_dict(params)
        defaults = _fs_default_params(method)
        entry: Dict[str, Any] = {
            'method': method,
            'parameters': params_d,
        }
        if params_d:
            entry['parameter_selection'] = 'user'
            entry['notes'] = (
                'GUI / More Configs values (and any backend grid merge) used in search.'
            )
        elif defaults:
            entry['parameters'] = defaults
            entry['parameter_selection'] = 'default'
            entry['notes'] = (
                'GUI left empty; FEATURE_SELECTION_PARAM_GRIDS defaults applied.'
            )
        else:
            entry['parameter_selection'] = 'fixed'
            entry['notes'] = 'No configurable hyperparameters for this method.'
        rows.append(entry)
    return rows


def summarize_estimators(
    estimators_to_use: Optional[Mapping[str, Any]],
    *,
    backend_param_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
    role: str = 'classifier',
) -> List[Dict[str, Any]]:
    """Format ``{name: user_params}`` with optional backend param grids."""
    backend_param_grids = backend_param_grids or {}
    rows: List[Dict[str, Any]] = []
    for name, params in (estimators_to_use or {}).items():
        params_d = _as_dict(params)
        backend = dict(backend_param_grids.get(name, {}) or {})
        entry: Dict[str, Any] = {
            'name': name,
            'parameters': params_d,
        }
        if params_d:
            entry['hyperparameter_grid'] = params_d
            entry['parameter_selection'] = 'user'
        elif backend:
            entry['hyperparameter_grid'] = _strip_pipeline_prefix(backend)
            entry['parameter_selection'] = 'auto'
            entry['notes'] = (
                f'User left {role} More Configs empty; '
                f'backend param grid is searched.'
            )
        else:
            entry['hyperparameter_grid'] = {}
            entry['parameter_selection'] = 'fixed'
            entry['notes'] = f'No hyperparameter grid registered for this {role}.'
        rows.append(entry)
    return rows


def summarize_classifiers(
    classifiers_to_use: Optional[Mapping[str, Any]],
    *,
    backend_param_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Format classifiers for classification run config."""
    return summarize_estimators(
        classifiers_to_use,
        backend_param_grids=backend_param_grids,
        role='classifier',
    )


def summarize_regressors(
    regressors_to_use: Optional[Mapping[str, Any]],
    *,
    backend_param_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Format regressors for regression run config."""
    return summarize_estimators(
        regressors_to_use,
        backend_param_grids=backend_param_grids,
        role='regressor',
    )


def summarize_survival_models(
    survival_models_to_use: Optional[Mapping[str, Any]],
    *,
    backend_param_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Format survival models for survival run config."""
    return summarize_estimators(
        survival_models_to_use,
        backend_param_grids=backend_param_grids,
        role='survival model',
    )


def summarize_pipeline_catalogs(
    *,
    imputation_methods: Optional[Sequence[Any]] = None,
    scaling_methods: Optional[Sequence[Any]] = None,
    feature_selection_algorithms: Optional[Sequence[Any]] = None,
    classifiers_to_use: Optional[Mapping[str, Any]] = None,
    regressors_to_use: Optional[Mapping[str, Any]] = None,
    survival_models_to_use: Optional[Mapping[str, Any]] = None,
    backend_classifier_param_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
    backend_regressor_param_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
    backend_survival_param_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
    scaling_optimization_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
    imputation_optimization_grids: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Bundle imputation / scaling / FS / model sections for a run-level report."""
    out: Dict[str, List[Dict[str, Any]]] = {
        'imputation': summarize_imputation_methods(
            imputation_methods,
            optimization_grids=imputation_optimization_grids,
        ),
        'scaling': summarize_scaling_methods(
            scaling_methods,
            optimization_grids=scaling_optimization_grids,
        ),
        'feature_selection': summarize_feature_selection_methods(
            feature_selection_algorithms,
        ),
    }
    if classifiers_to_use is not None:
        out['classifiers'] = summarize_classifiers(
            classifiers_to_use,
            backend_param_grids=backend_classifier_param_grids,
        )
    if regressors_to_use is not None:
        out['regressors'] = summarize_regressors(
            regressors_to_use,
            backend_param_grids=backend_regressor_param_grids,
        )
    if survival_models_to_use is not None:
        out['survival_models'] = summarize_survival_models(
            survival_models_to_use,
            backend_param_grids=backend_survival_param_grids,
        )
    return out
