# -*- coding: utf-8 -*-
"""
Interpretability session for classification and regression.

DataLoader reads the train/test CSVs and optionally aligns their schemas
(case-insensitive) or raises InterpretabilitySchemaMismatchError. ModelHandler
loads the pipeline pickle (survival_interpretability reuses it). Interpret
runs SHAP (shap.Explainer, algorithm="auto"), Kernel SHAP or LIME, caches SHAP
values per split and draws permutation importance, SHAP dependence and PDP/ICE.
"""
import argparse
import logging
import os
import sys
from typing import Any, List, Optional, Tuple

import pandas as pd
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, ExtraTreesClassifier
from lime import lime_tabular
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
import joblib

try:
    if not getattr(sys, 'frozen', False):
        shap.initjs()
        shap.plots.initjs()
except Exception:
    pass

from shared.interpretability.interpretability_pipeline import split_features_and_outcomes
from shared.app.app_paths import quadml_user_data_dir

import contextlib


@contextlib.contextmanager
def _capture_tqdm_row_progress(callback):
    """Report shap's own per-row tqdm progress (rows explained / total) via ``callback``."""
    if callback is None:
        yield
        return
    import tqdm as _tqdm_module

    original_update = _tqdm_module.tqdm.update

    def patched_update(self, n=1):
        result = original_update(self, n)
        try:
            if self.total:
                callback(int(self.n), int(self.total))
        except Exception:
            pass
        return result

    _tqdm_module.tqdm.update = patched_update
    try:
        yield
    finally:
        _tqdm_module.tqdm.update = original_update

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# shap.Explainer(algorithm="auto") subclass to user-facing name.
_SHAP_ALGORITHM_LABELS = {
    'exact': 'Exact SHAP',
    'permutation': 'Permutation SHAP',
    'partition': 'Partition SHAP',
    'tree': 'TreeSHAP',
    'gputree': 'TreeSHAP (GPU)',
    'linear': 'Linear SHAP',
    'additive': 'Additive SHAP',
    'deep': 'Deep SHAP',
    'kernel': 'Kernel SHAP',
    'auto': 'SHAP (auto)',
}


def shap_algorithm_key_from_explainer(explainer) -> str:
    """Map a shap explainer instance to the algorithm key (exact, permutation, ...)."""
    if explainer is None:
        return ''
    raw = type(explainer).__name__.replace('Explainer', '').strip().lower()
    raw = raw.replace('gpu tree', 'gputree').replace('gpu_tree', 'gputree')
    aliases = {
        'exact': 'exact',
        'permutation': 'permutation',
        'partition': 'partition',
        'tree': 'tree',
        'gputree': 'gputree',
        'linear': 'linear',
        'additive': 'additive',
        'deep': 'deep',
        'kernel': 'kernel',
        '': 'auto',
    }
    return aliases.get(raw, raw or 'auto')


def shap_algorithm_display_name(key: str) -> str:
    """User-facing label for a shap.Explainer algorithm key."""
    token = (key or '').strip().lower()
    if not token:
        return ''
    return _SHAP_ALGORITHM_LABELS.get(token, token.replace('_', ' ').title())

def resolve_classification_classes(model, *y_refs) -> List[Any]:
    """
    Class labels aligned with ``predict_proba`` columns.

    Prefer ``estimator.classes_`` (and common pipeline / GridSearch wrappers).
    Fall back to ordered unique labels from reference ``y`` arrays.
    """
    candidates = []
    seen = set()

    def _push(obj) -> None:
        if obj is None:
            return
        key = id(obj)
        if key in seen:
            return
        seen.add(key)
        candidates.append(obj)

    _push(model)
    _push(getattr(model, 'model', None))
    _push(getattr(model, 'estimator', None))
    for obj in list(candidates):
        _push(getattr(obj, 'best_estimator_', None))
        steps = getattr(obj, 'named_steps', None) or {}
        _push(steps.get('classifier'))
        _push(steps.get('model'))

    for obj in candidates:
        classes = getattr(obj, 'classes_', None)
        if classes is None:
            continue
        try:
            arr = np.asarray(classes)
            if arr.size:
                return [x for x in arr.tolist()]
        except Exception:
            continue

    labels: List[Any] = []
    for y in y_refs:
        if y is None:
            continue
        try:
            unique = pd.Series(y).dropna().unique().tolist()
        except Exception:
            continue
        for value in unique:
            if value not in labels:
                labels.append(value)
    if labels:
        # Stable display order when model.classes_ is unavailable.
        return sorted(labels, key=lambda x: str(x))
    return []


def default_shap_class_index(n_classes: int) -> int:
    """Default SHAP class index: the positive class (1) for binary, the first class (0) for multiclass."""
    if int(n_classes) >= 2:
        return 1 if int(n_classes) == 2 else 0
    return 0


def shap_values_as_2d_array(shap_values, class_index: Optional[int] = None) -> np.ndarray:
    """Return an ``(n_samples, n_features)`` SHAP matrix from Explanation or array."""
    values = getattr(shap_values, 'values', shap_values)
    values = np.asarray(values)
    if values.ndim == 3:
        idx = int(class_index) if class_index is not None else int(values.shape[-1] - 1)
        idx = max(0, min(idx, values.shape[-1] - 1))
        # Usual TreeExplainer layout: (samples, features, outputs).
        if values.shape[0] >= values.shape[2] and values.shape[1] >= values.shape[2]:
            values = values[:, :, idx]
        else:
            idx = int(class_index) if class_index is not None else 0
            idx = max(0, min(idx, values.shape[0] - 1))
            values = values[idx]
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError(f'Expected 2D SHAP matrix, got shape {values.shape}')
    return values


SHAP_DEPENDENCE_COLOR_AUTO_LABEL = 'Auto (strongest interaction)'
SHAP_DEPENDENCE_COLOR_NONE_LABEL = 'None (no colour)'
_SHAP_DEPENDENCE_COLOR_NONE_KEYS = frozenset({
    'none',
    'off',
    'no colour',
    'no color',
    'none (no colour)',
    'none (no color)',
})
_SHAP_DEPENDENCE_COLOR_AUTO_KEYS = frozenset({
    'auto',
    'auto (strongest interaction)',
})


def resolve_shap_dependence_feature(X, feature: Any) -> Any:
    """Return a column name or index accepted by ``shap.dependence_plot``."""
    if isinstance(feature, (int, np.integer)):
        n_cols = int(getattr(X, 'shape', [0, 0])[1]) if X is not None else 0
        idx = int(feature)
        if n_cols and not (0 <= idx < n_cols):
            raise ValueError(f'Feature index {idx} is out of range for {n_cols} columns')
        if hasattr(X, 'columns'):
            return X.columns[idx]
        return idx
    name = str(feature or '').strip()
    if not name:
        raise ValueError('No feature selected for SHAP dependence plot')
    if hasattr(X, 'columns'):
        cols = list(X.columns)
        if name in cols:
            return name
        lowered = {str(c).lower(): c for c in cols}
        if name.lower() in lowered:
            return lowered[name.lower()]
        for col in cols:
            if str(col) == name:
                return col
        raise ValueError(f'Feature {name!r} is not in the explained matrix')
    return name


def resolve_shap_dependence_interaction_index(X, color_feature: Any) -> Any:
    """Map a colour-by choice to ``shap.dependence_plot`` ``interaction_index``.

    Returns ``None`` (no colour), ``'auto'``, or a column name/index.
    """
    if color_feature is None:
        return None
    if isinstance(color_feature, bool):
        return 'auto' if color_feature else None
    if isinstance(color_feature, (int, np.integer)):
        return resolve_shap_dependence_feature(X, color_feature)
    name = str(color_feature).strip()
    if not name:
        return 'auto'
    key = name.lower()
    if key in _SHAP_DEPENDENCE_COLOR_NONE_KEYS:
        return None
    if key in _SHAP_DEPENDENCE_COLOR_AUTO_KEYS:
        return 'auto'
    return resolve_shap_dependence_feature(X, name)


def shap_dependence_color_context_value(color_feature: Any) -> str:
    """Compact Analyze label: ``none``, ``auto``, or a feature name."""
    try:
        resolved = resolve_shap_dependence_interaction_index(None, color_feature)
    except Exception:
        resolved = 'auto'
    if resolved is None:
        return 'none'
    if resolved == 'auto':
        return 'auto'
    return str(resolved)


def draw_shap_dependence_contribution(
    shap_values,
    X,
    feature: Any,
    *,
    interaction_index: Any = 'auto',
    class_index: Optional[int] = None,
    color: Any = None,
    cmap: Any = None,
    ax=None,
    show: bool = False,
) -> str:
    """Classic SHAP dependence / contribution scatter: φ vs feature value.

    This is **not** a model partial-dependence curve. Each point is one sample's
    SHAP attribution for ``feature``. Colour uses the strongest interacting
    feature when ``interaction_index='auto'``, a chosen feature when a name or
    index is given, and no overlay when ``interaction_index`` is ``None``.
    """
    resolved = resolve_shap_dependence_feature(X, feature)
    try:
        resolved_color = resolve_shap_dependence_interaction_index(X, interaction_index)
    except Exception:
        resolved_color = 'auto'
    shap_mat = shap_values_as_2d_array(shap_values, class_index=class_index)
    plotted = False
    dep_fn = getattr(shap, 'dependence_plot', None)
    if callable(dep_fn):
        kwargs = {
            'interaction_index': resolved_color,
            'show': show,
        }
        if color is not None:
            kwargs['color'] = color
        if cmap is not None:
            kwargs['cmap'] = cmap
        try:
            if ax is not None:
                try:
                    dep_fn(resolved, shap_mat, X, ax=ax, **kwargs)
                except TypeError:
                    dep_fn(resolved, shap_mat, X, **kwargs)
            else:
                dep_fn(resolved, shap_mat, X, **kwargs)
            plotted = True
        except Exception:
            plotted = False
    if not plotted:
        _fallback_shap_dependence_scatter(
            shap_mat, X, resolved,
            interaction_index=resolved_color, color=color, cmap=cmap, ax=ax, show=show,
        )
    return str(resolved)


def _dependence_column_values(X, feature) -> Tuple[np.ndarray, int, str]:
    """Return ``(values, column_index, display_name)`` for a dependence feature."""
    if hasattr(X, 'columns'):
        cols = [str(c) for c in X.columns]
        name = str(feature)
        feat_idx = cols.index(name) if name in cols else 0
        if hasattr(X, 'iloc'):
            x_vals = np.asarray(X.iloc[:, feat_idx])
        else:
            x_vals = np.asarray(X[feature])
        return x_vals, feat_idx, str(X.columns[feat_idx])
    feat_idx = int(feature) if isinstance(feature, (int, np.integer)) else 0
    x_vals = np.asarray(X)[:, feat_idx]
    return x_vals, feat_idx, str(feature)


def classification_display_frame(interpret, split: Optional[str] = None):
    """Pre-scale feature rows for Classification interpretability plot labels."""
    if getattr(interpret, 'gui_mode', None) != 'classification':
        return None
    split_key = (split or getattr(interpret, 'explain_split', 'test') or 'test').strip().lower()
    if hasattr(interpret, 'normalize_explain_split'):
        try:
            split_key = interpret.normalize_explain_split(split_key)
        except Exception:
            pass
    by_split = getattr(interpret, 'shap_X_display_by_split', None) or {}
    if split_key in by_split and by_split.get(split_key) is not None:
        return by_split[split_key]
    if split_key.startswith('train'):
        return getattr(interpret, 'X_display_train', None)
    if split_key.startswith('external'):
        return getattr(interpret, 'X_display_external', None)
    return getattr(interpret, 'X_display_test', None)


def align_display_to_model_frame(X_model, X_display):
    """Align pre-scale display rows/columns to the model-space explain matrix."""
    if X_display is None:
        return X_model
    if X_model is None:
        return X_display
    model_cols = list(getattr(X_model, 'columns', []))
    disp_cols = list(getattr(X_display, 'columns', []))
    if (
        len(X_display) == len(X_model)
        and model_cols
        and model_cols == disp_cols
    ):
        out = X_display.copy()
        out.index = X_model.index
        return out
    try:
        aligned = X_display.reindex(index=X_model.index, columns=model_cols)
        if aligned.isna().all(axis=None):
            if len(X_display) == len(X_model) and model_cols == disp_cols:
                out = X_display.copy()
                out.index = X_model.index
                return out
            return X_display
        if len(X_display) == len(X_model) and model_cols == disp_cols:
            out = X_display.copy()
            out.index = X_model.index
            return out
        return aligned
    except Exception:
        if (
            len(X_display) == len(X_model)
            and disp_cols == model_cols
        ):
            out = X_display.copy()
            out.index = X_model.index
            return out
        return X_display


def classification_plot_feature_matrix(interpret, X_model, split: Optional[str] = None):
    """Return pre-scale feature values for plot labels when available."""
    X_display = classification_display_frame(interpret, split=split)
    return align_display_to_model_frame(X_model, X_display)


def classification_explanation_with_display(shap_row, interpret, instance_index: int = 0):
    """Single-row SHAP Explanation with pre-scale feature values for waterfall labels."""
    split = getattr(interpret, 'explain_split', 'test')
    display_row = None
    getter = getattr(interpret, 'classification_display_row', None)
    if callable(getter):
        try:
            display_row = getter(int(instance_index), split=split)
        except Exception:
            display_row = None

    if display_row is None:
        X_model = None
        model_getter = getattr(interpret, '_X_for_explain_split', None)
        if callable(model_getter):
            try:
                X_model = model_getter(split)
            except ValueError:
                X_model = None
        if X_model is None:
            split_key = (split or 'test').strip().lower()
            if split_key.startswith('train'):
                X_model = getattr(interpret, 'X_train', None)
            elif split_key.startswith('external'):
                X_model = getattr(interpret, 'X_external', None)
            else:
                X_model = getattr(interpret, 'X_test', None)
        X_disp = classification_plot_feature_matrix(interpret, X_model, split=split)
        if X_disp is None or X_model is None or len(X_disp) <= int(instance_index):
            return shap_row
        display_row = X_disp.iloc[int(instance_index)]

    try:
        data = np.asarray(display_row, dtype=float).reshape(-1)
        values = np.asarray(
            shap_row.values if hasattr(shap_row, 'values') else shap_row,
            dtype=float,
        )
        if values.ndim > 1:
            values = values.reshape(-1)
        base = getattr(shap_row, 'base_values', 0.0)
        if hasattr(base, '__len__') and np.ndim(base) > 0:
            base_values = float(np.asarray(base).reshape(-1)[0])
        else:
            base_values = float(base)
        names = list(
            getattr(shap_row, 'feature_names', None)
            or list(getattr(display_row, 'index', []))
        )
        return shap.Explanation(
            values,
            base_values=base_values,
            data=data,
            feature_names=names[: values.size],
        )
    except Exception:
        return shap_row


def classification_decision_plot_inputs(
    shap_values_plot,
    X_plot,
    interpret,
    instance_index: int,
):
    """Single-instance SHAP decision plot inputs with pre-scale feature labels."""
    import pandas as pd

    idx = int(instance_index)
    shap_explanation = classification_explanation_with_display(
        shap_values_plot[idx],
        interpret,
        instance_index=idx,
    )
    features_df = X_plot.iloc[idx:idx + 1]
    display_getter = getattr(interpret, 'classification_display_row', None)
    if callable(display_getter):
        try:
            display_row = display_getter(idx, split=getattr(interpret, 'explain_split', 'test'))
            if display_row is not None:
                features_df = pd.DataFrame([display_row])
        except Exception:
            pass

    base_value = getattr(shap_explanation, 'base_values', None)
    if base_value is None:
        base_value = getattr(shap_values_plot, 'base_values', None)
    if hasattr(base_value, '__len__') and not isinstance(base_value, str):
        base_value = float(np.asarray(base_value).reshape(-1)[0])
    elif base_value is not None:
        base_value = float(base_value)
    else:
        base_value = float(getattr(interpret, 'expected_value', 0.0))

    values = shap_explanation.values if hasattr(shap_explanation, 'values') else shap_explanation
    shap_values_array = np.asarray(values, dtype=float).reshape(1, -1)
    raw_names = list(getattr(X_plot, 'columns', []))
    return base_value, shap_values_array, features_df, raw_names


def classification_lime_bar_labels(explanation, display_row, *, label=None) -> Optional[List[str]]:
    """Build ``feature = value`` tick labels for LIME local plots (Classification)."""
    if display_row is None or explanation is None:
        return None
    mapper = getattr(explanation, 'domain_mapper', None)
    feature_names = list(getattr(mapper, 'feature_names', None) or [])
    pairs = lime_explanation_as_list(explanation, label=label)
    if not pairs:
        return None
    labels: List[str] = []
    for condition, _weight in pairs:
        name = lime_feature_name_from_condition(condition, feature_names)
        if name in display_row.index:
            val = display_row[name]
            labels.append(f'{name} = {_format_lime_display_number(val)}')
        else:
            labels.append(str(condition))
    return labels or None


def lime_explanation_as_list(explanation, *, label=None) -> List[tuple]:
    """Return LIME ``(condition, weight)`` pairs for the explained class/output."""
    if explanation is None:
        return []
    if label is None:
        label = lime_explained_label(explanation)
    if label is not None:
        try:
            return [(str(f), float(v)) for f, v in explanation.as_list(label=label)]
        except TypeError:
            pass
    return [(str(f), float(v)) for f, v in explanation.as_list()]


def lime_explained_label(explanation) -> Optional[int]:
    """Class label key used in ``explanation.local_exp`` (Classification)."""
    local_exp = getattr(explanation, 'local_exp', None)
    if not isinstance(local_exp, dict) or not local_exp:
        return None
    top = getattr(explanation, 'top_labels', None)
    if top:
        try:
            return int(top[0])
        except (TypeError, ValueError, IndexError):
            pass
    try:
        return int(next(iter(local_exp.keys())))
    except (StopIteration, TypeError, ValueError):
        return None


def lime_feature_name_from_condition(condition, feature_names) -> str:
    """Extract a feature column name embedded in a LIME rule string."""
    text = str(condition)
    names = [str(n) for n in (feature_names or [])]
    for name in sorted(names, key=len, reverse=True):
        if name in text:
            return name
    return text


def classification_lime_importance_labels(
    feature_keys,
    display_frame=None,
    *,
    feature_names=None,
) -> List[str]:
    """Readable y-axis labels for aggregated LIME importance (Classification)."""
    labels: List[str] = []
    names = [str(n) for n in (feature_names or [])]
    for key in feature_keys:
        feat = lime_feature_name_from_condition(key, names)
        if (
            display_frame is not None
            and hasattr(display_frame, 'columns')
            and feat in display_frame.columns
        ):
            try:
                val = float(display_frame[feat].mean())
                labels.append(f'{feat} = {_format_lime_display_number(val)}')
                continue
            except (TypeError, ValueError):
                pass
        labels.append(feat)
    return labels


class ClassificationPdpDisplayEstimator:
    """
    Sklearn-compatible adapter for Classification PDP/ICE in pre-scale space.

    ``PartialDependenceDisplay`` grids feature values using the ``X`` passed in.
    This wrapper accepts pre-scale rows, converts them to model space for
    ``predict`` / ``predict_proba``, and leaves axis values in display units.
    """

    _estimator_type = 'classifier'

    def __init__(
        self,
        inner_estimator,
        reference_columns,
        *,
        scale_step=None,
        pipeline_input_columns=None,
    ):
        self.inner_estimator = inner_estimator
        self.reference_columns = list(reference_columns or [])
        self.scale_step = scale_step
        self.pipeline_input_columns = list(
            pipeline_input_columns or self.reference_columns,
        )
        self.n_features_in_ = len(self.reference_columns)
        self.feature_names_in_ = np.asarray(self.reference_columns, dtype=object)

    def get_params(self, deep: bool = True) -> dict:
        return {
            'inner_estimator': self.inner_estimator,
            'reference_columns': self.reference_columns,
            'scale_step': self.scale_step,
            'pipeline_input_columns': self.pipeline_input_columns,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X, y=None):
        return self

    def _as_dataframe(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            df = pd.DataFrame(arr, columns=self.reference_columns[: arr.shape[1]])
        if self.reference_columns:
            df = df.reindex(columns=self.reference_columns)
        return df

    def _to_model_frame(self, X) -> pd.DataFrame:
        from shared.interpretability.interpretability_pipeline import (
            classification_display_values_to_model_frame,
        )

        display_df = self._as_dataframe(X)
        return classification_display_values_to_model_frame(
            display_df,
            self.scale_step,
            self.pipeline_input_columns,
        )

    def predict(self, X):
        X_model = self._to_model_frame(X)
        return np.asarray(self.inner_estimator.predict(X_model)).ravel()

    def predict_proba(self, X):
        X_model = self._to_model_frame(X)
        if not hasattr(self.inner_estimator, 'predict_proba'):
            raise AttributeError('predict_proba not available for this model')
        return self.inner_estimator.predict_proba(X_model)

    def decision_function(self, X):
        if not hasattr(self.inner_estimator, 'decision_function'):
            raise AttributeError('decision_function not available for this model')
        X_model = self._to_model_frame(X)
        return self.inner_estimator.decision_function(X_model)

    def __getattr__(self, name):
        return getattr(self.inner_estimator, name)


def classification_pdp_data_split(interpret) -> str:
    """Split key aligned with PDP feature matrix selection (test, then external, then train)."""
    for _attr, key in (('X_test', 'test'), ('X_external', 'external'), ('X_train', 'train')):
        if getattr(interpret, _attr, None) is not None:
            return key
    return 'test'


def classification_pdp_estimator_and_data(interpret):
    """
    Return ``(estimator, X_display)`` for Classification PDP/ICE when scaling exists.

    Returns ``None`` when DR is active (plot in component space), or when
    pre-scale display is unavailable or identical to model space.
    """
    if getattr(interpret, 'gui_mode', None) != 'classification':
        return None
    pipeline = getattr(interpret, 'pipeline_model', None)
    if pipeline is None:
        return None
    from shared.interpretability.interpretability_pipeline import (
        load_pipeline_input_feature_names,
        pipeline_dimensionality_reduction_is_active,
        resolve_classification_pipeline,
    )

    pipe = resolve_classification_pipeline(pipeline)
    if pipe is None:
        return None
    if pipeline_dimensionality_reduction_is_active(pipe):
        return None
    scale_step = pipe.named_steps.get('scaling_method')
    if scale_step is None:
        return None
    # Normalizer is not column-separable, so fall back to model-space PDP/ICE.
    from shared.interpretability.interpretability_pipeline import scaling_step_is_row_normalizer
    if scaling_step_is_row_normalizer(scale_step):
        return None

    split = classification_pdp_data_split(interpret)
    X_model = None
    if split == 'train':
        X_model = getattr(interpret, 'X_train', None)
    elif split == 'external':
        X_model = getattr(interpret, 'X_external', None)
    else:
        X_model = getattr(interpret, 'X_test', None)
    if X_model is None:
        return None

    X_display = classification_plot_feature_matrix(interpret, X_model, split=split)
    if X_display is None:
        return None
    try:
        if np.allclose(
            np.asarray(X_display, dtype=float),
            np.asarray(X_model, dtype=float),
            equal_nan=True,
        ):
            return None
    except Exception:
        return None

    wrapped = getattr(interpret, 'model', None)
    inner = getattr(wrapped, 'model', None) if wrapped is not None else None
    if inner is None:
        inner = wrapped
    if inner is None:
        return None

    pipeline_cols = load_pipeline_input_feature_names(pipe) or list(X_model.columns)
    estimator = ClassificationPdpDisplayEstimator(
        inner,
        list(X_model.columns),
        scale_step=scale_step,
        pipeline_input_columns=pipeline_cols,
    )
    return estimator, X_display


def regression_display_frame(interpret, split: Optional[str] = None):
    """Pre-scale feature rows for Regression interpretability plot labels."""
    if getattr(interpret, 'gui_mode', None) != 'regression':
        return None
    split_key = (split or getattr(interpret, 'explain_split', 'test') or 'test').strip().lower()
    if hasattr(interpret, 'normalize_explain_split'):
        try:
            split_key = interpret.normalize_explain_split(split_key)
        except Exception:
            pass
    by_split = getattr(interpret, 'shap_X_display_by_split', None) or {}
    if split_key in by_split and by_split.get(split_key) is not None:
        return by_split[split_key]
    if split_key.startswith('train'):
        return getattr(interpret, 'X_display_train', None)
    if split_key.startswith('external'):
        return getattr(interpret, 'X_display_external', None)
    return getattr(interpret, 'X_display_test', None)


def regression_plot_feature_matrix(interpret, X_model, split: Optional[str] = None):
    """Return pre-scale feature values for plot labels when available."""
    X_display = regression_display_frame(interpret, split=split)
    return align_display_to_model_frame(X_model, X_display)


def regression_explanation_with_display(shap_row, interpret, instance_index: int = 0):
    """Single-row SHAP Explanation with pre-scale feature values for waterfall labels."""
    split = getattr(interpret, 'explain_split', 'test')
    display_row = None
    getter = getattr(interpret, 'regression_display_row', None)
    if callable(getter):
        try:
            display_row = getter(int(instance_index), split=split)
        except Exception:
            display_row = None

    if display_row is None:
        X_model = None
        model_getter = getattr(interpret, '_X_for_explain_split', None)
        if callable(model_getter):
            try:
                X_model = model_getter(split)
            except ValueError:
                X_model = None
        if X_model is None:
            split_key = (split or 'test').strip().lower()
            if split_key.startswith('train'):
                X_model = getattr(interpret, 'X_train', None)
            elif split_key.startswith('external'):
                X_model = getattr(interpret, 'X_external', None)
            else:
                X_model = getattr(interpret, 'X_test', None)
        X_disp = regression_plot_feature_matrix(interpret, X_model, split=split)
        if X_disp is None or X_model is None or len(X_disp) <= int(instance_index):
            return shap_row
        display_row = X_disp.iloc[int(instance_index)]

    try:
        data = np.asarray(display_row, dtype=float).reshape(-1)
        values = np.asarray(
            shap_row.values if hasattr(shap_row, 'values') else shap_row,
            dtype=float,
        )
        if values.ndim > 1:
            values = values.reshape(-1)
        base = getattr(shap_row, 'base_values', 0.0)
        if hasattr(base, '__len__') and np.ndim(base) > 0:
            base_values = float(np.asarray(base).reshape(-1)[0])
        else:
            base_values = float(base)
        names = list(
            getattr(shap_row, 'feature_names', None)
            or list(getattr(display_row, 'index', []))
        )
        return shap.Explanation(
            values,
            base_values=base_values,
            data=data,
            display_data=data,
            feature_names=names[: values.size],
        )
    except Exception:
        return shap_row


def regression_decision_plot_inputs(
    shap_values_plot,
    X_plot,
    interpret,
    instance_index: int,
):
    """Single-instance SHAP decision plot inputs with pre-scale feature labels."""
    import pandas as pd

    idx = int(instance_index)
    shap_explanation = regression_explanation_with_display(
        shap_values_plot[idx],
        interpret,
        instance_index=idx,
    )
    features_df = X_plot.iloc[idx:idx + 1]
    display_getter = getattr(interpret, 'regression_display_row', None)
    if callable(display_getter):
        try:
            display_row = display_getter(idx, split=getattr(interpret, 'explain_split', 'test'))
            if display_row is not None:
                features_df = pd.DataFrame([display_row])
        except Exception:
            pass

    base_value = getattr(shap_explanation, 'base_values', None)
    if base_value is None:
        base_value = getattr(shap_values_plot, 'base_values', None)
    if hasattr(base_value, '__len__') and not isinstance(base_value, str):
        base_value = float(np.asarray(base_value).reshape(-1)[0])
    elif base_value is not None:
        base_value = float(base_value)
    else:
        base_value = float(getattr(interpret, 'expected_value', 0.0))

    values = shap_explanation.values if hasattr(shap_explanation, 'values') else shap_explanation
    shap_values_array = np.asarray(values, dtype=float).reshape(1, -1)
    raw_names = list(getattr(X_plot, 'columns', []))
    return base_value, shap_values_array, features_df, raw_names


class RegressionPdpDisplayEstimator:
    """
    Sklearn-compatible adapter for Regression PDP/ICE in pre-scale space.

    ``PartialDependenceDisplay`` grids feature values using the ``X`` passed in.
    This wrapper accepts pre-scale rows, converts them to model space for
    ``predict``, and leaves axis values in display units.
    """

    _estimator_type = 'regressor'

    def __init__(
        self,
        inner_estimator,
        reference_columns,
        *,
        scale_step=None,
        pipeline_input_columns=None,
    ):
        self.inner_estimator = inner_estimator
        self.reference_columns = list(reference_columns or [])
        self.scale_step = scale_step
        self.pipeline_input_columns = list(
            pipeline_input_columns or self.reference_columns,
        )
        self.n_features_in_ = len(self.reference_columns)
        self.feature_names_in_ = np.asarray(self.reference_columns, dtype=object)

    def get_params(self, deep: bool = True) -> dict:
        return {
            'inner_estimator': self.inner_estimator,
            'reference_columns': self.reference_columns,
            'scale_step': self.scale_step,
            'pipeline_input_columns': self.pipeline_input_columns,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X, y=None):
        return self

    def _as_dataframe(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            df = pd.DataFrame(arr, columns=self.reference_columns[: arr.shape[1]])
        if self.reference_columns:
            df = df.reindex(columns=self.reference_columns)
        return df

    def _to_model_frame(self, X) -> pd.DataFrame:
        from shared.interpretability.interpretability_pipeline import (
            regression_display_values_to_model_frame,
        )

        display_df = self._as_dataframe(X)
        return regression_display_values_to_model_frame(
            display_df,
            self.scale_step,
            self.pipeline_input_columns,
        )

    def predict(self, X):
        X_model = self._to_model_frame(X)
        return np.asarray(self.inner_estimator.predict(X_model)).ravel()

    def __getattr__(self, name):
        return getattr(self.inner_estimator, name)


def regression_pdp_data_split(interpret) -> str:
    """Split key aligned with PDP feature matrix selection (test, then external, then train)."""
    for _attr, key in (('X_test', 'test'), ('X_external', 'external'), ('X_train', 'train')):
        if getattr(interpret, _attr, None) is not None:
            return key
    return 'test'


def regression_pdp_estimator_and_data(interpret):
    """
    Return ``(estimator, X_display)`` for Regression PDP/ICE when scaling exists.

    Returns ``None`` when DR is active (plot in component space), or when
    pre-scale display is unavailable or identical to model space.
    """
    if getattr(interpret, 'gui_mode', None) != 'regression':
        return None
    pipeline = getattr(interpret, 'pipeline_model', None)
    if pipeline is None:
        return None
    from shared.interpretability.interpretability_pipeline import (
        load_pipeline_input_feature_names,
        pipeline_dimensionality_reduction_is_active,
        resolve_regression_pipeline,
    )

    pipe = resolve_regression_pipeline(pipeline)
    if pipe is None:
        return None
    if pipeline_dimensionality_reduction_is_active(pipe):
        return None
    scale_step = pipe.named_steps.get('scaling_method')
    if scale_step is None:
        return None
    # Normalizer is not column-separable, so fall back to model-space PDP/ICE.
    from shared.interpretability.interpretability_pipeline import scaling_step_is_row_normalizer
    if scaling_step_is_row_normalizer(scale_step):
        return None

    split = regression_pdp_data_split(interpret)
    X_model = None
    if split == 'train':
        X_model = getattr(interpret, 'X_train', None)
    elif split == 'external':
        X_model = getattr(interpret, 'X_external', None)
    else:
        X_model = getattr(interpret, 'X_test', None)
    if X_model is None:
        return None

    X_display = regression_plot_feature_matrix(interpret, X_model, split=split)
    if X_display is None:
        return None
    try:
        if np.allclose(
            np.asarray(X_display, dtype=float),
            np.asarray(X_model, dtype=float),
            equal_nan=True,
        ):
            return None
    except Exception:
        return None

    wrapped = getattr(interpret, 'model', None)
    inner = getattr(wrapped, 'model', None) if wrapped is not None else None
    if inner is None:
        inner = wrapped
    if inner is None:
        return None

    pipeline_cols = load_pipeline_input_feature_names(pipe) or list(X_model.columns)
    estimator = RegressionPdpDisplayEstimator(
        inner,
        list(X_model.columns),
        scale_step=scale_step,
        pipeline_input_columns=pipeline_cols,
    )
    return estimator, X_display


def _format_lime_display_number(value) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(num) >= 1000 or (abs(num) > 0 and abs(num) < 0.001):
        return f'{num:.4g}'
    if float(num).is_integer():
        return str(int(num))
    return f'{num:.4g}'


def _fallback_shap_dependence_scatter(
    shap_mat,
    X,
    feature,
    *,
    interaction_index: Any = 'auto',
    color: Any = None,
    cmap: Any = None,
    ax=None,
    show: bool = False,
) -> None:
    """Minimal φ vs x scatter when ``shap.dependence_plot`` is unavailable."""
    if ax is None:
        _, ax = plt.subplots()
    x_vals, feat_idx, _ = _dependence_column_values(X, feature)
    color_vals = None
    color_label = None
    if interaction_index == 'auto':
        try:
            from shap.utils import approximate_interactions

            X_arr = np.asarray(X)
            auto_idx = int(approximate_interactions(feat_idx, shap_mat, X_arr)[0])
            if hasattr(X, 'columns') and 0 <= auto_idx < len(X.columns):
                color_label = str(X.columns[auto_idx])
                color_vals = np.asarray(
                    X.iloc[:, auto_idx] if hasattr(X, 'iloc') else X_arr[:, auto_idx],
                )
            else:
                color_label = f'feature {auto_idx}'
                color_vals = np.asarray(X)[:, auto_idx]
        except Exception:
            color_vals = None
            color_label = None
    elif interaction_index is not None:
        try:
            color_vals, _, color_label = _dependence_column_values(X, interaction_index)
        except Exception:
            color_vals = None
            color_label = None
    if color_vals is not None:
        scatter_kwargs = {
            'c': color_vals,
            'alpha': 0.65,
            's': 18,
            'edgecolors': 'none',
        }
        if cmap is not None:
            scatter_kwargs['cmap'] = cmap
        scatter = ax.scatter(x_vals, shap_mat[:, feat_idx], **scatter_kwargs)
        try:
            colorbar = ax.figure.colorbar(scatter, ax=ax)
            if color_label:
                colorbar.set_label(color_label)
        except Exception:
            pass
    else:
        ax.scatter(
            x_vals, shap_mat[:, feat_idx],
            color=color or '#1E88E5',
            alpha=0.65, s=18, edgecolors='none',
        )
    ax.set_xlabel(str(feature))
    ax.set_ylabel('SHAP value')
    ax.set_title(f'Dependence Scatter Plot — {feature}')
    if show:
        plt.show()


def lime_task_settings(model, *, is_survival: bool = False, gui_mode: Optional[str] = None):
    """
    Return ``(lime_mode, predict_fn)`` for LIME.

    Classification uses ``predict_proba``; regression and survival use ``predict``.
    """
    if is_survival or gui_mode == 'regression':
        return 'regression', model.predict

    inner = getattr(model, 'model', model)
    if gui_mode == 'classification' or (
        gui_mode is None and hasattr(inner, 'predict_proba')
    ):
        return 'classification', model.predict_proba

    return 'regression', model.predict


# Display label -> sklearn scorer name for regression permutation importance.
REGRESSION_PERMUTATION_SCORERS: Tuple[Tuple[str, str], ...] = (
    ('R²', 'r2'),
    ('MAE', 'neg_mean_absolute_error'),
    ('RMSE', 'neg_root_mean_squared_error'),
    ('MSE', 'neg_mean_squared_error'),
    ('MedAE', 'neg_median_absolute_error'),
)
DEFAULT_REGRESSION_PERMUTATION_SCORER = 'r2'


def regression_permutation_scorer_choices() -> List[Tuple[str, str]]:
    """Return ``(display_label, sklearn_scorer)`` options for regression permutation importance."""
    return list(REGRESSION_PERMUTATION_SCORERS)


def resolve_regression_permutation_scoring(
    scoring: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Resolve sklearn scoring name and short display label for axis/titles.

    Returns ``(sklearn_scorer, display_label)``.
    """
    requested = (scoring or '').strip()
    if not requested:
        requested = DEFAULT_REGRESSION_PERMUTATION_SCORER
    for label, scorer in REGRESSION_PERMUTATION_SCORERS:
        if requested == scorer or requested.lower() == label.lower():
            return scorer, label
    # Accept raw sklearn scorer names even if not in the curated UI list.
    if requested.startswith('neg_') or requested in ('r2', 'max_error'):
        return requested, requested
    return DEFAULT_REGRESSION_PERMUTATION_SCORER, 'R²'


def permutation_importance_metric_label(
    *,
    gui_mode: Optional[str] = None,
    is_survival: bool = False,
    scoring: Optional[str] = None,
) -> str:
    """Human-readable metric used in permutation-importance axis labels."""
    if is_survival:
        return 'C-index'
    if gui_mode == 'regression':
        _scorer, label = resolve_regression_permutation_scoring(scoring)
        return label
    return ''


def compute_permutation_importance(
    model,
    X_train,
    y_train,
    *,
    gui_mode: Optional[str] = None,
    scoring: Optional[str] = None,
    n_repeats: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, List[str]]:
    """
    Model-agnostic permutation importance via sklearn (avoids eli5/sklearn version clashes).

    For regression, ``scoring`` selects the sklearn metric (default ``r2``).
    Classification keeps sklearn's estimator default when ``scoring`` is None.
    """
    from sklearn.inspection import permutation_importance

    resolved_scoring = scoring
    if gui_mode == 'regression':
        resolved_scoring, _label = resolve_regression_permutation_scoring(scoring)
    result = permutation_importance(
        model,
        X_train,
        y_train,
        scoring=resolved_scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    if hasattr(X_train, 'columns'):
        feature_names = list(X_train.columns)
    else:
        feature_names = [f'f{i}' for i in range(np.asarray(X_train).shape[1])]
    return result.importances_mean, feature_names


class InterpretabilitySchemaMismatchError(Exception):
    """Raised when train/test feature schemas are incompatible for interpretability.

    The message explains the mismatch between the two schemas.
    """


class DataLoader:
    """Loads training and testing data from CSV files.

    The data is split into features and outcomes, and the schemas can optionally
    be validated (raising an error when they are incompatible).
    """
    def __init__(
        self,
        train_path,
        test_path,
        *,
        external_path=None,
        strict_schema_validation: bool = False,
        allow_schema_auto_align: bool = False,
        preferred_target: Optional[str] = None,
    ):
        self.train_path = train_path
        self.test_path = test_path
        self.external_path = external_path
        self.strict_schema_validation = bool(strict_schema_validation)
        self.allow_schema_auto_align = bool(allow_schema_auto_align)
        self.preferred_target = (preferred_target or '').strip() or None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_external = None
        self.y_external = None
        self.target_column = None
        # Full feature matrix for pipeline.predict (may include NaN-padded columns)
        self.X_pipeline_train = None
        self.X_pipeline_test = None
        self.X_pipeline_external = None

    @staticmethod
    def _schema_mismatch_message(train_cols, test_cols, common_cols) -> str:
        train_set = set(train_cols)
        test_set = set(test_cols)
        missing_in_test = [col for col in train_cols if col not in test_set]
        extra_in_test = [col for col in test_cols if col not in train_set]
        order_mismatch = list(train_cols) != list(test_cols) and not missing_in_test and not extra_in_test

        def _preview(values, limit=20):
            if not values:
                return "(none)"
            shown = values[:limit]
            suffix = "" if len(values) <= limit else f" ... (+{len(values) - limit} more)"
            return ", ".join(str(v) for v in shown) + suffix

        return (
            "Interpretability input schema mismatch detected.\n\n"
            f"Train feature count: {len(train_cols)}\n"
            f"Test feature count: {len(test_cols)}\n"
            f"Common feature count: {len(common_cols)}\n"
            f"Order mismatch only: {'Yes' if order_mismatch else 'No'}\n\n"
            f"Missing in test ({len(missing_in_test)}):\n{_preview(missing_in_test)}\n\n"
            f"Extra in test ({len(extra_in_test)}):\n{_preview(extra_in_test)}\n\n"
            "Use matching selected-features CSVs exported with the same pipeline."
        )

    def _has_test_csv(self) -> bool:
        path = (self.test_path or '').strip()
        return bool(path) and os.path.isfile(path)

    def load(self):
        try:
            train = pd.read_csv(self.train_path)
            if self._has_test_csv():
                test = pd.read_csv(self.test_path)

                self.X_train, self.y_train, self.X_test, self.y_test, self.target_column = (
                    split_features_and_outcomes(
                        train, test, preferred_target=self.preferred_target,
                    )
                )
                self.X_pipeline_train = self.X_train
                self.X_pipeline_test = self.X_test

                # Clean feature names to handle common mismatches
                self.X_train.columns = self.X_train.columns.str.strip()  # Remove leading/trailing spaces
                self.X_test.columns = self.X_test.columns.str.strip()

                # Always try to map test columns to training columns (case-insensitive)
                logging.info("Attempting case-insensitive feature mapping...")
                col_mapping = {}
                for test_col in self.X_test.columns:
                    test_col_lower = test_col.lower()
                    matching_train_col = None
                    for train_col in self.X_train.columns:
                        if train_col.lower() == test_col_lower:
                            matching_train_col = train_col
                            break

                    if matching_train_col:
                        col_mapping[test_col] = matching_train_col
                        logging.info(f"Mapping '{test_col}' -> '{matching_train_col}'")
                    else:
                        logging.warning(f"No matching column found for '{test_col}' in training data")

                if col_mapping:
                    self.X_test = self.X_test.rename(columns=col_mapping)
                    logging.info(f"Renamed {len(col_mapping)} columns to match training data")

                # Ensure both datasets have the same columns in the same order.
                # Keep train-order to avoid non-deterministic feature ordering.
                train_cols = list(self.X_train.columns)
                test_cols = list(self.X_test.columns)
                test_col_set = set(test_cols)
                common_cols = [col for col in train_cols if col in test_col_set]
                schema_mismatch = (
                    len(common_cols) != len(train_cols)
                    or len(common_cols) != len(test_cols)
                    or train_cols != test_cols
                )
                if schema_mismatch:
                    details = self._schema_mismatch_message(train_cols, test_cols, common_cols)
                    if self.strict_schema_validation and not self.allow_schema_auto_align:
                        raise InterpretabilitySchemaMismatchError(details)

                    logging.warning(details)
                    if not common_cols:
                        raise InterpretabilitySchemaMismatchError(
                            "Interpretability input schema mismatch: no common features between "
                            "train and test files.",
                        )

                    # Auto-align only when allowed (or in non-strict mode).
                    self.X_train = self.X_train[common_cols]
                    self.X_test = self.X_test[common_cols]
                    self.X_test = self.X_test[self.X_train.columns]
                    logging.info(
                        "Auto-aligned interpretability features to common columns: %s",
                        len(common_cols),
                    )
                logging.info(
                    f"Loaded train and test data from {self.train_path} and {self.test_path}"
                )
            else:
                self.X_train, self.y_train, _, _, self.target_column = (
                    split_features_and_outcomes(
                        train, train, preferred_target=self.preferred_target,
                    )
                )
                self.X_test = None
                self.y_test = None
                self.X_pipeline_train = self.X_train
                self.X_pipeline_test = None
                self.X_train.columns = self.X_train.columns.str.strip()
                logging.info(
                    f"Loaded train data from {self.train_path} (no test split; using external hold-out if provided)"
                )

            self._load_external_split()

            logging.info(f"Using target column: {self.target_column}")
            logging.info(f"Features shape: {self.X_train.shape}, Target shape: {self.y_train.shape}")
            logging.info(f"Feature names: {list(self.X_train.columns)}")
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            raise

    def _load_external_split(self) -> None:
        """Load optional external selected-features CSV and align it to train columns."""
        path = getattr(self, 'external_path', None)
        if not path or not os.path.isfile(path):
            self.X_external = None
            self.y_external = None
            self.X_pipeline_external = None
            return

        ext = pd.read_csv(path)
        ext.columns = ext.columns.str.strip()
        from shared.interpretability.interpretability_pipeline import match_column_name, split_features_and_outcomes

        target = self.target_column or self.preferred_target
        matched_target = match_column_name(ext.columns, target) if target else None
        # Exports store the hold-out outcome as true_label, not the training name.
        matched_export = match_column_name(ext.columns, 'true_label')
        if (
            target
            and matched_target is None
            and matched_export is None
        ):
            # Unlabelled external file: keep every feature; no outcome to score against.
            from shared.interpretability.interpretability_pipeline import EXPORT_METADATA_COLUMN_NAMES
            from shared.data.sample_id import feature_columns_excluding_metadata

            export_meta = [c for c in ext.columns if str(c).strip().lower() in EXPORT_METADATA_COLUMN_NAMES]
            feature_cols = feature_columns_excluding_metadata(ext, outcome_columns=export_meta)
            X_ext, y_ext = ext[feature_cols].copy(), None
            logging.warning(
                "External file has no outcome column %r: explanations use its features; "
                "methods that need outcomes (permutation importance) are unavailable for it.",
                target,
            )
        else:
            X_ext, y_ext, _X_unused, _y_unused, _target = split_features_and_outcomes(
                ext, ext, preferred_target=matched_target or matched_export,
            )
        col_mapping = {}
        for ext_col in X_ext.columns:
            matching = next(
                (train_col for train_col in self.X_train.columns if train_col.lower() == ext_col.lower()),
                None,
            )
            if matching:
                col_mapping[ext_col] = matching
        if col_mapping:
            X_ext = X_ext.rename(columns=col_mapping)

        train_cols = list(self.X_train.columns)
        ext_cols = list(X_ext.columns)
        common_cols = [col for col in train_cols if col in set(ext_cols)]
        schema_mismatch = (
            len(common_cols) != len(train_cols)
            or len(common_cols) != len(ext_cols)
            or train_cols != ext_cols
        )
        if schema_mismatch:
            details = self._schema_mismatch_message(train_cols, ext_cols, common_cols)
            if self.strict_schema_validation and not self.allow_schema_auto_align:
                raise InterpretabilitySchemaMismatchError(
                    details.replace('test', 'external'),
                )
            logging.warning(details.replace('test', 'external'))
            if not common_cols:
                raise InterpretabilitySchemaMismatchError(
                    "Interpretability input schema mismatch: no common features between "
                    "train and external files.",
                )
            X_ext = X_ext[common_cols]
        X_ext = X_ext.reindex(columns=self.X_train.columns)
        self.X_external = X_ext
        self.y_external = y_ext
        self.X_pipeline_external = X_ext
        logging.info(
            "Loaded external data from %s (shape %s)",
            path,
            getattr(X_ext, 'shape', None),
        )

class ModelHandler:
    """Loads a model from a pickle file.

    Version sidecars (``*.pkl.meta.json``) are checked when present.
    """
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.version_warnings = []

    def load(self):
        try:
            from shared.pipeline.pipeline_serialization import (
                PICKLE_TRUST_WARNING,
                load_pipeline_pkl,
            )
            logging.warning(PICKLE_TRUST_WARNING)
            self.model, self.version_warnings = load_pipeline_pkl(self.model_path)
            for message in self.version_warnings:
                logging.warning(f"[PKL] {message}")
            logging.info(f"Loaded model from {self.model_path}")
        except Exception as e:
            logging.error(f"Error loading model: {e}")
            raise
        return self.model

class Interpret:
    """Runs interpretability methods (SHAP, LIME) and plots for a given model and data."""
    def __init__(self, model, X_train, X_test, y_train, y_test, method='shap'):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.method = method
        self.shap_values = None
        # Per-split SHAP cache so Train, Test, and External can each be prepared once.
        self.shap_values_by_split = {}
        # Optional row subsample used for Kernel SHAP (must match shap_values rows).
        self.shap_X_by_split = {}
        # Pre-scale feature matrix per split (Classification plot labels only).
        self.shap_X_display_by_split = {}
        # Which matrix Prepare Explainer / _run_shap* should explain ('train' | 'test' | 'external').
        self.explain_split = 'test'
        self.X_external = None
        self.y_external = None
        self.X_pipeline_external = None
        self.shap_class_index = None
        self.shap_values_class_index = None
        # Placeholder until SHAP base_values (or regression mean) are available.
        self.expected_value = 0.0
        try:
            if hasattr(y_train, 'mean'):
                self.expected_value = float(y_train.mean())
            elif hasattr(y_train, '__iter__'):
                self.expected_value = float(np.mean(y_train))
            else:
                self.expected_value = float(y_train)
        except (TypeError, ValueError):
            self.expected_value = 0.0
        self.max_shap_feature = None
        self.shap_algorithm = None
        self.shap_algorithm_label = ''

    @staticmethod
    def normalize_explain_split(split) -> str:
        text = (str(split) if split is not None else '').strip().lower()
        if text.startswith('train'):
            return 'train'
        if text.startswith('external'):
            return 'external'
        return 'test'

    def _X_for_explain_split(self, split=None):
        """Feature matrix for the active (or given) explain split."""
        key = self.normalize_explain_split(
            split if split is not None else getattr(self, 'explain_split', 'test'),
        )
        by_x = getattr(self, 'shap_X_by_split', None) or {}
        if key in by_x and by_x[key] is not None:
            return by_x[key]
        if key == 'train':
            return self.X_train
        if key == 'external':
            X_ext = getattr(self, 'X_external', None)
            if X_ext is None:
                raise ValueError(
                    'External selected-features data is not loaded. '
                    'Load the external CSV or switch Explain on to Test/Train.',
                )
            return X_ext
        if self.X_test is None:
            raise ValueError(
                'No test selected-features data is loaded. '
                'Explain on Train or External instead.',
            )
        return self.X_test

    def classification_display_row(self, instance_index: int, split=None):
        """Pre-scale feature values for one row (Classification plot labels only)."""
        if getattr(self, 'gui_mode', None) != 'classification':
            return None
        split_key = self.normalize_explain_split(
            split if split is not None else getattr(self, 'explain_split', 'test'),
        )
        frame = classification_display_frame(self, split=split_key)
        if frame is None:
            return None
        idx = int(instance_index)
        if idx < 0 or idx >= len(frame):
            return None
        return frame.iloc[idx]

    def regression_display_row(self, instance_index: int, split=None):
        """Pre-scale feature values for one row (Regression plot labels only)."""
        if getattr(self, 'gui_mode', None) != 'regression':
            return None
        split_key = self.normalize_explain_split(
            split if split is not None else getattr(self, 'explain_split', 'test'),
        )
        frame = regression_display_frame(self, split=split_key)
        if frame is None:
            return None
        idx = int(instance_index)
        if idx < 0 or idx >= len(frame):
            return None
        return frame.iloc[idx]

    def _y_for_explain_split(self, split=None):
        key = self.normalize_explain_split(
            split if split is not None else getattr(self, 'explain_split', 'test'),
        )
        if key == 'train':
            return self.y_train
        if key == 'external':
            return getattr(self, 'y_external', None)
        return self.y_test

    def get_shap_values_for_split(self, split=None):
        """Return cached SHAP values for a split, or None if not prepared."""
        key = self.normalize_explain_split(
            split if split is not None else getattr(self, 'explain_split', 'test'),
        )
        by_split = getattr(self, 'shap_values_by_split', None) or {}
        cached = by_split.get(key)
        if cached is not None:
            return cached
        # Old sessions: a single shap_values prepared for test (or explain_split).
        if by_split:
            return None
        if getattr(self, 'shap_values', None) is None:
            return None
        prepared = self.normalize_explain_split(getattr(self, 'explain_split', 'test'))
        return self.shap_values if key == prepared else None

    def has_shap_values_for_split(self, split=None) -> bool:
        return self.get_shap_values_for_split(split) is not None

    def explainer(self, max_features=20, progress_callback=None):
        """Run the selected interpretability method."""
        # Store max_features for use in plot generation
        self.max_features = max_features
        self.explain_split = self.normalize_explain_split(
            getattr(self, 'explain_split', 'test'),
        )

        if self.method == 'shap':
            self._run_shap(progress_callback=progress_callback)
        elif self.method == 'shap_kernel':
            self._run_shap_kernel(progress_callback=progress_callback)
        elif self.method == 'lime':
            self._run_lime()
        else:
            logging.warning(f"Unknown method: {self.method}")

    def _uses_classification_proba_for_shap(self) -> bool:
        """True when SHAP should explain class probability (not hard labels)."""
        if getattr(self, 'is_survival', False):
            return False
        gui_mode = getattr(self, 'gui_mode', None)
        if gui_mode == 'regression':
            return False
        if gui_mode == 'classification':
            return True
        model = self.model
        return hasattr(model, 'predict_proba') or hasattr(
            getattr(model, 'model', None), 'predict_proba',
        )

    def _shap_output_class_index(self) -> int:
        """Column index into ``predict_proba`` for the SHAP scalar output."""
        classes = resolve_classification_classes(self.model, self.y_train, self.y_test)
        n_classes = len(classes) if classes else 2
        idx = getattr(self, 'shap_class_index', None)
        if idx is None:
            idx = default_shap_class_index(n_classes)
            self.shap_class_index = idx
        idx = int(idx)
        if classes and not (0 <= idx < len(classes)):
            idx = default_shap_class_index(len(classes))
            self.shap_class_index = idx
        return idx

    def _prepare_model_input(self, X):
        """Preserve feature names when the underlying model expects a DataFrame."""
        if isinstance(X, pd.DataFrame):
            return X
        if hasattr(X, 'values'):
            X = X.values
        elif hasattr(X, 'to_numpy'):
            X = X.to_numpy()
        if hasattr(self.X_train, 'columns') and isinstance(X, np.ndarray):
            n = X.shape[1] if X.ndim > 1 else 1
            if n == len(self.X_train.columns):
                return pd.DataFrame(X, columns=self.X_train.columns)
        return X

    def _predict_for_shap(self, X):
        """
        Scalar model output for SHAP.

        Classification uses ``predict_proba[:, class_idx]`` (binary default: positive
        class; multiclass: selected / first class). Regression / survival use ``predict``.
        """
        X_in = self._prepare_model_input(X)
        if self._uses_classification_proba_for_shap():
            if not hasattr(self.model, 'predict_proba'):
                return np.asarray(self.model.predict(X_in)).ravel()
            proba = np.asarray(self.model.predict_proba(X_in), dtype=float)
            if proba.ndim == 1:
                return proba.ravel()
            class_idx = self._shap_output_class_index()
            if class_idx >= proba.shape[1]:
                class_idx = int(proba.shape[1]) - 1
                self.shap_class_index = class_idx
            return proba[:, class_idx]
        return np.asarray(self.model.predict(X_in)).ravel()

    def _finalize_shap_values(self, shap_values, X_explain=None) -> None:
        """Store SHAP values for the active explain split and refresh metadata."""
        split = self.normalize_explain_split(getattr(self, 'explain_split', 'test'))
        self.explain_split = split
        if getattr(self, 'shap_values_by_split', None) is None:
            self.shap_values_by_split = {}
        self.shap_values_by_split[split] = shap_values
        self.shap_values = shap_values
        if X_explain is not None:
            if getattr(self, 'shap_X_by_split', None) is None:
                self.shap_X_by_split = {}
            self.shap_X_by_split[split] = X_explain
        if (
            X_explain is not None
            and getattr(self, 'gui_mode', None) == 'classification'
        ):
            if getattr(self, 'shap_X_display_by_split', None) is None:
                self.shap_X_display_by_split = {}
            X_display = classification_display_frame(self, split=split)
            aligned_display = align_display_to_model_frame(X_explain, X_display)
            if (
                aligned_display is not None
                and aligned_display is not X_explain
                and not np.allclose(
                    np.asarray(aligned_display, dtype=float),
                    np.asarray(X_explain, dtype=float),
                    equal_nan=True,
                )
            ):
                self.shap_X_display_by_split[split] = aligned_display
        if self._uses_classification_proba_for_shap():
            self.shap_values_class_index = self._shap_output_class_index()
        else:
            self.shap_values_class_index = None
        # Class each split was explained for (multiclass splits may differ).
        if getattr(self, 'shap_class_index_by_split', None) is None:
            self.shap_class_index_by_split = {}
        self.shap_class_index_by_split[split] = self.shap_values_class_index
        try:
            base_values = getattr(shap_values, 'base_values', None)
            if base_values is not None:
                self.expected_value = float(np.mean(np.asarray(base_values).ravel()))
        except Exception:
            pass
        logging.info(f"The shape of SHAP values ({split}): {shap_values.shape}")
        np.save(
            os.path.join(quadml_user_data_dir(), 'SHAP_VALUES.npy'),
            shap_values.values,
        )
        logging.info(f"The Expected Value is: {self.expected_value}")
        max_shap_feature_index = np.argmax(np.abs(self.shap_values.values).mean(0))
        X_ref = self._X_for_explain_split(split)
        if hasattr(X_ref, 'columns'):
            self.max_shap_feature = X_ref.columns[max_shap_feature_index]
        else:
            self.max_shap_feature = f"Feature_{max_shap_feature_index}"
        logging.info(f"Feature with Maximum SHAP Value is: {self.max_shap_feature}")

    def record_shap_algorithm(self, explainer, *, fallback: str = '') -> str:
        """Store which shap.Explainer subclass was selected (algorithm=auto)."""
        key = shap_algorithm_key_from_explainer(explainer) or (fallback or '').strip().lower()
        self.shap_algorithm = key or None
        self.shap_algorithm_label = shap_algorithm_display_name(key)
        if self.shap_algorithm_label:
            logging.info('SHAP algorithm: %s (shap.Explainer algorithm=auto)', self.shap_algorithm_label)
        return self.shap_algorithm_label

    def _run_shap(self, progress_callback=None):
        try:
            X_explain = self._X_for_explain_split()
            X_train_sample = shap.sample(self.X_train, min(30, len(self.X_train)))
            self.explainer = shap.Explainer(self._predict_for_shap, X_train_sample)
            self.record_shap_algorithm(self.explainer)
            call_kwargs = {}
            n_features = int(np.shape(X_explain)[1])
            if type(self.explainer).__name__ == 'PermutationExplainer' and 2 * n_features + 1 > 500:
                # The permutation algorithm needs at least 2 * features + 1 evaluations
                # (shap's default of 500 fails from 250 features on).
                call_kwargs['max_evals'] = 2 * n_features + 1
            with _capture_tqdm_row_progress(progress_callback):
                shap_values = self.explainer(X_explain, **call_kwargs)
            self._finalize_shap_values(shap_values, X_explain=X_explain)
        except Exception as e:
            logging.error(f"Error running SHAP: {e}")
            raise

    def _run_shap_kernel(self, progress_callback=None):
        try:
            import os

            os.environ.setdefault("TQDM_DISABLE", "1")
            X_explain = self._X_for_explain_split()
            is_survival = bool(getattr(self, 'is_survival', False))
            if is_survival:
                from shared.app.survival_loader import (
                    HEAVY_SURVSHAP_MAX_BACKGROUND,
                    HEAVY_SURVSHAP_MAX_EVAL,
                    HEAVY_SURVSHAP_NSAMPLES,
                    KERNEL_SHAP_NSAMPLES,
                    SURVIVAL_KERNEL_SHAP_MAX_BACKGROUND,
                    SURVIVAL_KERNEL_SHAP_MAX_EVAL,
                    explain_with_capped_kernel_shap,
                    is_heavy_survshap_kernel_model,
                )
                max_bg = SURVIVAL_KERNEL_SHAP_MAX_BACKGROUND
                max_eval = SURVIVAL_KERNEL_SHAP_MAX_EVAL
                nsamples = KERNEL_SHAP_NSAMPLES
                model_name = (
                    getattr(self, 'survival_model_name', None)
                    or getattr(self.model, 'model_name', None)
                )
                if is_heavy_survshap_kernel_model(model_name):
                    max_bg = min(max_bg, HEAVY_SURVSHAP_MAX_BACKGROUND)
                    max_eval = min(max_eval, HEAVY_SURVSHAP_MAX_EVAL)
                    nsamples = HEAVY_SURVSHAP_NSAMPLES
                X_train_sample = shap.sample(self.X_train, min(max_bg, len(self.X_train)))
                if len(X_explain) > max_eval:
                    X_explain = shap.sample(X_explain, max_eval)
                    if not isinstance(X_explain, pd.DataFrame):
                        cols = list(self.X_train.columns) if hasattr(self.X_train, 'columns') else None
                        X_explain = pd.DataFrame(np.asarray(X_explain), columns=cols)
                self.explainer = shap.KernelExplainer(self._predict_for_shap, X_train_sample)
                self.record_shap_algorithm(self.explainer, fallback='kernel')
                shap_values = explain_with_capped_kernel_shap(
                    self.explainer, X_explain, nsamples=nsamples,
                )
                self._finalize_shap_values(shap_values, X_explain=X_explain)
                return

            from shared.app.survival_loader import explain_with_capped_kernel_shap

            X_train_sample = shap.sample(self.X_train, min(50, len(self.X_train)))
            self.explainer = shap.KernelExplainer(self._predict_for_shap, X_train_sample)
            self.record_shap_algorithm(self.explainer, fallback='kernel')
            # KernelExplainer.__call__ doesn't forward nsamples, so it silently
            # defaults to 2*n_features+2048 evaluations per sample; this caps it
            # the same way the Survival module does. 100 is too low for nonlinear
            # models with many features: estimation noise swamps the small signal
            # of most weakly influential features.
            with _capture_tqdm_row_progress(progress_callback):
                shap_values = explain_with_capped_kernel_shap(
                    self.explainer, X_explain, nsamples=400,
                    silent=progress_callback is None,
                )
            self._finalize_shap_values(shap_values, X_explain=X_explain)
        except Exception as e:
            logging.error(f"Error running Kernel SHAP: {e}")
            raise

    def _run_lime(self):
        """Prepare a reusable LIME tabular explainer (no instance explanation yet)."""
        try:
            lime_mode, predict_fn = lime_task_settings(
                self.model,
                is_survival=getattr(self, 'is_survival', False),
                gui_mode=getattr(self, 'gui_mode', None),
            )
            self.lime_mode = lime_mode
            self.lime_predict_fn = predict_fn
            self.lime_explainer = lime_tabular.LimeTabularExplainer(
                self.X_train.values,
                feature_names=self.X_train.columns,
                feature_selection='auto',
                mode=lime_mode,
            )
            self._lime_fingerprint = (lime_mode, ())
            self.lime_explanation = None
            self._lime_explanation_cache = {}
            logging.info("LIME explainer prepared (mode=%s); explanations run on demand.", lime_mode)
        except Exception as e:
            logging.error(f"Error running LIME: {e}")
            raise

    def ensure_lime_explainer(self, **extra_kwargs):
        """
        Return ``(lime_explainer, predict_fn)``, rebuilding only when mode/config changes.

        ``extra_kwargs`` are forwarded to ``LimeTabularExplainer`` (e.g. ``class_names``).
        """
        lime_mode, predict_fn = lime_task_settings(
            self.model,
            is_survival=getattr(self, 'is_survival', False),
            gui_mode=getattr(self, 'gui_mode', None),
        )
        class_names = tuple(extra_kwargs.get('class_names') or ())
        fingerprint = (lime_mode, class_names)
        cached = getattr(self, 'lime_explainer', None)
        if cached is not None and getattr(self, '_lime_fingerprint', None) == fingerprint:
            self.lime_predict_fn = predict_fn
            return cached, predict_fn

        builder_kwargs = {'mode': lime_mode, **extra_kwargs}
        self.lime_explainer = lime_tabular.LimeTabularExplainer(
            self.X_train.values,
            feature_names=self.X_train.columns,
            feature_selection='auto',
            **builder_kwargs,
        )
        self.lime_mode = lime_mode
        self.lime_predict_fn = predict_fn
        self._lime_fingerprint = fingerprint
        # Config change invalidates prior instance explanations.
        self._lime_explanation_cache = {}
        self.lime_explanation = None
        return self.lime_explainer, predict_fn

    def explain_lime_instance(
        self,
        instance_index: int,
        *,
        predict_fn=None,
        num_features: Optional[int] = None,
        labels: Optional[Tuple[Any, ...]] = None,
        force: bool = False,
        split=None,
    ):
        """
        Explain one instance from the active (or given) split.

        Reuses cached results when instance, split, and configuration match.
        """
        explainer = getattr(self, 'lime_explainer', None)
        if explainer is None:
            explainer, predict_fn = self.ensure_lime_explainer()
        if predict_fn is None:
            predict_fn = getattr(self, 'lime_predict_fn', None) or self.model.predict

        split = self.normalize_explain_split(
            split if split is not None else getattr(self, 'explain_split', 'test'),
        )
        X_split = self._X_for_explain_split(split)
        n_features = int(num_features) if num_features is not None else len(X_split.columns)
        idx = int(instance_index)
        label_key = tuple(labels) if labels is not None else None
        cache_key = (idx, label_key, n_features, getattr(self, '_lime_fingerprint', None), split)
        cache = getattr(self, '_lime_explanation_cache', None)
        if cache is None:
            self._lime_explanation_cache = {}
            cache = self._lime_explanation_cache

        if not force and cache_key in cache:
            explanation = cache[cache_key]
            self.lime_explanation = explanation
            self.lime_instance_index = idx
            return explanation

        kwargs = {}
        if labels is not None:
            kwargs['labels'] = labels
        explanation = explainer.explain_instance(
            X_split.iloc[idx],
            predict_fn,
            num_features=n_features,
            **kwargs,
        )
        cache[cache_key] = explanation
        self.lime_explanation = explanation
        self.lime_instance_index = idx
        return explanation

    def plot_part(self):
        """Generate SHAP plots."""
        if self.shap_values is None:
            logging.warning("SHAP values are not available. Please run the explainer method first.")
            return
        
        # Use stored max_features or default to 20
        max_features = getattr(self, 'max_features', 20)
        
        try:
            shap.violin_plot(self.shap_values, features=self.X_test, feature_names=self.X_test.columns)
            shap.plots.bar(self.shap_values, max_display=max_features, show_data='auto', show=True)
            shap.waterfall_plot(self.shap_values[0], max_display=max_features)
            shap.summary_plot(self.shap_values, features=self.X_test, feature_names=self.X_test.columns)
            draw_shap_dependence_contribution(
                self.shap_values, self.X_test, self.max_shap_feature, show=True,
            )
            shap.plots.heatmap(self.shap_values, max_display=max_features)
            shap.plots.scatter(self.shap_values[:, self.max_shap_feature], color=self.shap_values, alpha=0.6)
            shap.plots.scatter(self.shap_values, ylabel="SHAP value\n(higher means more likely)")
            plt.xticks(rotation=90)
            plt.show()
            shap_values_array = self.shap_values.values if isinstance(self.shap_values, shap.Explanation) else self.shap_values
            shap.decision_plot(self.expected_value, shap_values_array, features=self.X_test, feature_names=self.X_test.columns.tolist())
            base_value = self.shap_values.base_values
            shap.force_plot(base_value, self.shap_values.values[:1, :], self.X_test.iloc[:1, :], matplotlib=True)
            plt.xticks(rotation=90, fontsize=8)
        except Exception as e:
            logging.error(f"Error generating SHAP plots: {e}")

    def permutation_importance(self):
        """Show permutation importance (sklearn-native)."""
        try:
            importances, feature_names = compute_permutation_importance(
                self.model,
                self.X_train,
                self.y_train,
                gui_mode=getattr(self, 'gui_mode', None),
            )
            logging.info(
                "Permutation importance (top 5): %s",
                sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:5],
            )
        except Exception as e:
            logging.error(f"Error generating permutation importance: {e}")



