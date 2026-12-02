# -*- coding: utf-8 -*-
"""
Class-imbalance helpers for QuadML classification pipelines.

Sits between the GUI and training: detects target imbalance, resolves binary vs
multiclass, decides whether handling runs (Auto / On / Off), and adjusts the
search (stratified CV, ``class_weight`` / ``scale_pos_weight`` / sample weights,
optional SMOTE). Candidate selection always uses ROC-AUC (``get_search_scoring``)
regardless of imbalance handling.

Also builds plot-ready class distributions, writes ``class_balance_report.json``
beside run outputs and imbalance metadata onto ``Final_Results.csv`` rows, and
formats Results banners / View Details fields. When handling was active,
pipeline ranking prefers test F1 and MCC over accuracy alone.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from shared.gui.hyperparameter_tuning_gui import SHUFFLE_SPLIT_TEST_SIZE

DEFAULT_MINORITY_THRESHOLD = 0.25
DEFAULT_RATIO_THRESHOLD = 3.0
CLASS_BALANCE_REPORT_FILENAME = 'class_balance_report.json'

IMBALANCE_MODE_AUTO = 'Auto (recommended)'
IMBALANCE_MODE_ON = 'On'
IMBALANCE_MODE_OFF = 'Off'

IMBALANCE_MODE_CHOICES = (
    IMBALANCE_MODE_AUTO,
    IMBALANCE_MODE_ON,
    IMBALANCE_MODE_OFF,
)

BALANCE_STRATEGY_NONE = 'None'
BALANCE_STRATEGY_SMOTE = 'SMOTE'

BALANCE_STRATEGY_CHOICES = (
    BALANCE_STRATEGY_NONE,
    BALANCE_STRATEGY_SMOTE,
)


def count_target_classes(y: Union[pd.Series, np.ndarray, list, None]) -> int:
    """
    Count distinct non-NaN class labels in ``y`` (Series, array, list or ``None``).

    Returns ``0`` when ``y`` is ``None`` or empty after dropping nulls. Used to
    decide binary vs multiclass and to reject targets with fewer than two classes.
    """
    if y is None:
        return 0
    series = y if isinstance(y, pd.Series) else pd.Series(y)
    return int(series.dropna().nunique())


def normalize_problem_type(value: Optional[str]) -> Optional[str]:
    """
    Canonicalize a GUI or config problem-type string (stripped, lowercased).

    - ``None`` (auto-detect): ``None``, empty, ``auto``, ``auto-detect``,
      ``none``, ``null``.
    - ``'binary'``: ``binary``, ``bin``.
    - ``'multiclass'``: ``multiclass``, ``multi-class``, ``multi class``,
      ``multi``, ``multilabel``.

    Unrecognized strings are returned lowercased so
    ``resolve_classification_problem_type`` can reject them with a clear error.
    Does not inspect the label column.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in ('auto', 'auto-detect', 'none', 'null'):
        return None
    if text in ('binary', 'bin'):
        return 'binary'
    if text in ('multiclass', 'multi-class', 'multi class', 'multi', 'multilabel'):
        return 'multiclass'
    return text


def resolve_classification_problem_type(
    requested: Optional[str],
    n_classes: int,
) -> Dict[str, Any]:
    """
    Align requested task type with the label column's class count.

    - Auto (``requested is None``): binary if exactly 2 classes, else multiclass.
    - Forced binary with other than 2 classes: override to match the data.
    - Forced multiclass with exactly 2 classes: override to binary
      (avoids sklearn ``label_binarize`` 2-class quirk).
    - Fewer than 2 classes: ``ValueError``.
    """
    if n_classes < 2:
        raise ValueError(
            f'Classification requires at least 2 classes in the label column; '
            f'found {n_classes}.'
        )

    data_type = 'binary' if n_classes == 2 else 'multiclass'
    req = normalize_problem_type(requested)

    if req is None:
        return {
            'problem_type': data_type,
            'n_classes': n_classes,
            'requested': None,
            'overridden': False,
            'message': (
                f'Auto-detected problem type: {data_type} '
                f'({n_classes} unique classes).'
            ),
        }

    if req not in ('binary', 'multiclass'):
        raise ValueError(
            f'Unknown classification problem type {requested!r}; '
            f'use binary, multiclass, or auto.'
        )

    if req == data_type:
        return {
            'problem_type': data_type,
            'n_classes': n_classes,
            'requested': req,
            'overridden': False,
            'message': (
                f'Using user-specified problem type: {data_type} '
                f'({n_classes} unique classes).'
            ),
        }

    message = (
        f'User selected {req} classification, but the label column has '
        f'{n_classes} unique class(es). Using {data_type} to match the data '
        f'(forced {req} would produce incorrect metrics or crashes).'
    )
    return {
        'problem_type': data_type,
        'n_classes': n_classes,
        'requested': req,
        'overridden': True,
        'message': message,
    }


# Maps classifier display names to sklearn Pipeline parameter paths for
# ``class_weight``. When imbalance handling is active,
# ``extend_classifier_param_grid`` injects ``[None, 'balanced']`` at these keys
# so Grid/RandomizedSearch can try default vs balanced class weights.
# Stacking targets the meta-learner's weight via
# ``classifier__final_estimator__class_weight``. XGBoost is omitted here:
# binary uses ``scale_pos_weight``; multiclass uses sample weights / SMOTE.
CLASSIFIER_CLASS_WEIGHT_PARAMS: Dict[str, str] = {
    'Logistic Regression': 'classifier__class_weight',
    'Lasso Regression': 'classifier__class_weight',
    'Elastic Net': 'classifier__class_weight',
    'Decision Tree': 'classifier__class_weight',
    'Support Vector Classifier': 'classifier__class_weight',
    'Random Forest': 'classifier__class_weight',
    'Extra Trees': 'classifier__class_weight',
    'Stacking': 'classifier__final_estimator__class_weight',
}

XGBOOST_SCALE_POS_WEIGHT_PARAM = 'classifier__scale_pos_weight'


def _as_series(y: Union[pd.Series, np.ndarray, list]) -> pd.Series:
    """Return ``y`` as a pandas Series (unchanged if already one)."""
    if isinstance(y, pd.Series):
        return y
    return pd.Series(y)


def class_distribution_payload(
    y: Union[pd.Series, np.ndarray, list, None],
    *,
    class_codes: Optional[List[Any]] = None,
    display_labels: Optional[List[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Plot-ready class counts/proportions for one data split.

    When ``class_codes`` is provided, every code is included (zero counts allowed)
    and order matches that list. ``display_labels`` are used for chart tick labels
    when provided and aligned with ``class_codes``.
    """
    if y is None:
        return None
    series = _as_series(y).dropna()
    n_samples = int(len(series))
    if n_samples == 0:
        return None

    if class_codes is not None and len(class_codes) > 0:
        codes = list(class_codes)
        raw_counts = series.value_counts(dropna=True)
        counts_list = [int(raw_counts.get(code, 0)) for code in codes]
        if display_labels is not None and len(display_labels) == len(codes):
            labels = [str(x) for x in display_labels]
        else:
            labels = [str(x) for x in codes]
    else:
        raw_counts = series.value_counts(dropna=True)
        codes = list(raw_counts.index.tolist())
        counts_list = [int(v) for v in raw_counts.tolist()]
        labels = [str(x) for x in codes]

    if not labels or sum(counts_list) <= 0:
        return None

    proportions = [
        float(c) / float(n_samples) if n_samples else 0.0 for c in counts_list
    ]
    return {
        'labels': labels,
        'codes': [str(c) for c in codes],
        'counts': counts_list,
        'proportions': proportions,
        'n_samples': n_samples,
        'n_classes': len(labels),
    }


def class_distribution_from_cm(
    cm: Any,
    *,
    display_labels: Optional[List[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build a class-distribution payload from a square confusion matrix.

    Row sums are the true-label counts. Returns the ``class_distribution_payload``
    shape (labels, codes, counts, proportions, n_samples, n_classes), or ``None``
    if ``cm`` is missing, non-square, empty, or invalid. Legacy fallback for older
    bundles that stored only the matrix; prefer ``class_distribution_payload``
    when true labels exist. ``display_labels`` must match the matrix size, else
    indices ``0..n-1`` are used as tick names.
    """
    try:
        matrix = np.asarray(cm, dtype=float)
    except (TypeError, ValueError):
        return None
    if matrix.ndim != 2 or matrix.size == 0 or matrix.shape[0] != matrix.shape[1]:
        return None
    counts_list = [int(round(v)) for v in matrix.sum(axis=1).tolist()]
    n_samples = int(sum(counts_list))
    if n_samples <= 0:
        return None
    n = len(counts_list)
    if display_labels is not None and len(display_labels) == n:
        labels = [str(x) for x in display_labels]
    else:
        labels = [str(i) for i in range(n)]
    proportions = [float(c) / float(n_samples) for c in counts_list]
    return {
        'labels': labels,
        'codes': list(labels),
        'counts': counts_list,
        'proportions': proportions,
        'n_samples': n_samples,
        'n_classes': n,
    }


def analyze_class_balance(
    y: Union[pd.Series, np.ndarray, list],
    *,
    minority_threshold: float = DEFAULT_MINORITY_THRESHOLD,
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
) -> Dict[str, Any]:
    """
    Summarize class counts and whether the target looks imbalanced.

    A dataset is flagged imbalanced when the smallest class share is below
    ``minority_threshold`` (default 25%) or the largest/smallest count ratio
    is at least ``ratio_threshold`` (default 3:1).
    """
    series = _as_series(y).dropna()
    n_samples = int(len(series))
    if n_samples == 0:
        return {
            'n_samples': 0,
            'n_classes': 0,
            'counts': {},
            'proportions': {},
            'minority_class': None,
            'majority_class': None,
            'minority_proportion': None,
            'imbalance_ratio': None,
            'is_imbalanced': False,
            'applicable': False,
            'reason': 'no_valid_samples',
        }

    counts = series.value_counts(dropna=True)
    n_classes = int(counts.shape[0])
    if n_classes < 2:
        return {
            'n_samples': n_samples,
            'n_classes': n_classes,
            'counts': {str(k): int(v) for k, v in counts.items()},
            'proportions': {},
            'minority_class': None,
            'majority_class': None,
            'minority_proportion': None,
            'imbalance_ratio': None,
            'is_imbalanced': False,
            'applicable': False,
            'reason': 'single_class',
        }

    proportions = (counts / n_samples).to_dict()
    minority_class = counts.index[-1]
    majority_class = counts.index[0]
    minority_count = int(counts.iloc[-1])
    majority_count = int(counts.iloc[0])
    minority_proportion = float(counts.iloc[-1] / n_samples)
    imbalance_ratio = float(majority_count / minority_count) if minority_count else None

    is_imbalanced = (
        minority_proportion < minority_threshold
        or (imbalance_ratio is not None and imbalance_ratio >= ratio_threshold)
    )

    return {
        'n_samples': n_samples,
        'n_classes': n_classes,
        'counts': {str(k): int(v) for k, v in counts.items()},
        'proportions': {str(k): float(v) for k, v in proportions.items()},
        'minority_class': str(minority_class),
        'majority_class': str(majority_class),
        'minority_proportion': minority_proportion,
        'imbalance_ratio': imbalance_ratio,
        'is_imbalanced': is_imbalanced,
        'applicable': True,
        'reason': None,
    }


def _format_class_share(class_label: str, proportion: float) -> str:
    """Format one class as ``Label (xx.x%)`` for status lines and result banners."""
    return f'{class_label} ({proportion * 100:.1f}%)'


def format_imbalance_status_message(report: Dict[str, Any]) -> Optional[str]:
    """Return a user-facing status line for the file-selection page, or None to hide."""
    if not report or not report.get('applicable'):
        return None

    proportions: Dict[str, float] = report.get('proportions') or {}
    ordered: List[str] = sorted(
        proportions.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    distribution = ' · '.join(
        _format_class_share(label, share) for label, share in ordered[:6]
    )
    extra = ''
    if len(ordered) > 6:
        extra = f' · +{len(ordered) - 6} more'

    if report.get('is_imbalanced'):
        ratio = report.get('imbalance_ratio')
        ratio_text = f' — ratio {ratio:.1f}:1' if ratio is not None else ''
        return (
            '⚠ Imbalanced classes detected: '
            + distribution
            + extra
            + ratio_text
            + ' — set Class Imbalance Handling to Auto in Hyperparameter Tuning (recommended) '
            + 'and compare pipelines by F1 / MCC on the test split.'
        )

    return 'Class distribution looks balanced: ' + distribution + extra + '.'


def imbalance_status_stylesheet(is_imbalanced: bool) -> str:
    """
    Return a Qt stylesheet string for the file-selection imbalance status label.

    Red (#c0392b) when classes are imbalanced; green (#27ae60) when balanced.
    Applied to the same label that shows ``format_imbalance_status_message``.
    """
    if is_imbalanced:
        return (
            'color: #c0392b; font-size: 12px; font-weight: bold; '
            'margin-top: 4px; padding: 0 8px;'
        )
    return (
        'color: #27ae60; font-size: 12px; font-weight: bold; '
        'margin-top: 4px; padding: 0 8px;'
    )


def normalize_imbalance_mode(mode: Optional[str]) -> str:
    """
    Canonicalize a mode string to one of ``IMBALANCE_MODE_CHOICES``:
    ``Auto (recommended)``, ``On``, or ``Off``.

    Accepts loose aliases (e.g. ``auto``, ``on``, ``off``); missing or unknown
    values default to ``Auto (recommended)``. Used before
    ``should_apply_imbalance_handling`` so mode checks do not depend on spelling.
    """
    text = (mode or IMBALANCE_MODE_AUTO).strip()
    compact = text.replace(' ', '').replace('(', '').replace(')', '').lower()
    aliases = {
        'auto': IMBALANCE_MODE_AUTO,
        'autorecommended': IMBALANCE_MODE_AUTO,
        'on': IMBALANCE_MODE_ON,
        'off': IMBALANCE_MODE_OFF,
    }
    if compact in aliases:
        return aliases[compact]
    if text in IMBALANCE_MODE_CHOICES:
        return text
    return IMBALANCE_MODE_AUTO


def normalize_balance_strategy(strategy: Optional[str]) -> str:
    """
    Canonicalize a string to one of ``BALANCE_STRATEGY_CHOICES``: ``None`` or ``SMOTE``.

    Accepts loose aliases (e.g. ``none``, ``off``, ``smote``); missing or unknown
    values default to ``None`` (no oversampling). This is the resampling strategy
    used when handling is active, separate from the Auto/On/Off mode.
    """
    text = (strategy or BALANCE_STRATEGY_NONE).strip()
    compact = text.replace(' ', '').lower()
    aliases = {
        'none': BALANCE_STRATEGY_NONE,
        'off': BALANCE_STRATEGY_NONE,
        'smote': BALANCE_STRATEGY_SMOTE,
    }
    if compact in aliases:
        return aliases[compact]
    if text in BALANCE_STRATEGY_CHOICES:
        return text
    return BALANCE_STRATEGY_NONE


def should_apply_imbalance_handling(mode: str, report: Dict[str, Any]) -> bool:
    """Return True when search should use imbalance-aware CV, scoring, and weights."""
    mode = normalize_imbalance_mode(mode)
    if mode == IMBALANCE_MODE_OFF:
        return False
    if mode == IMBALANCE_MODE_ON:
        return bool(report.get('applicable'))
    return bool(report.get('applicable') and report.get('is_imbalanced'))


def resolve_effective_cv_method(user_cv_method: str) -> str:
    """
    Classification CV is always stratified: ROC-AUC needs every class in each
    validation fold. K-Fold and Leave One Out (legacy configs) become Stratified
    K Fold; Shuffle Split becomes Stratified Shuffle Split.
    """
    from shared.gui.hyperparameter_tuning_gui import (
        CV_METHOD_K_FOLD,
        CV_METHOD_LEAVE_ONE_OUT,
        CV_METHOD_SHUFFLE_SPLIT,
        CV_METHOD_STRATIFIED_K_FOLD,
        CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
        normalize_cv_method,
    )

    user_cv_method = normalize_cv_method(user_cv_method)
    if user_cv_method in (CV_METHOD_K_FOLD, CV_METHOD_LEAVE_ONE_OUT):
        return CV_METHOD_STRATIFIED_K_FOLD
    if user_cv_method == CV_METHOD_SHUFFLE_SPLIT:
        return CV_METHOD_STRATIFIED_SHUFFLE_SPLIT
    return user_cv_method


def stratified_cv_settings(y, n_splits: int, cv_method: str) -> Dict[str, Any]:
    """
    Fold settings that give every class at least one validation sample.

    Stratified K Fold: ``n_splits`` capped at the smallest class count.
    Stratified Shuffle Split: validation fraction raised to 1/smallest count
    when needed. Raises ValueError if a class has fewer than 2 samples.
    """
    from shared.gui.hyperparameter_tuning_gui import CV_METHOD_STRATIFIED_SHUFFLE_SPLIT

    counts = pd.Series(np.asarray(y).ravel()).value_counts()
    min_count = int(counts.min()) if len(counts) else 0
    if min_count < 2:
        rare = [str(c) for c, n in counts.items() if n < 2]
        raise ValueError(
            f"Class(es) {', '.join(rare)} have fewer than 2 samples in the training set, "
            "so they cannot appear in both the training and validation folds of "
            "cross-validation. Merge or remove the rare class(es), or use more data."
        )
    settings = {
        'n_splits': int(n_splits),
        'requested_n_splits': int(n_splits),
        'test_size': None,
        'min_class_count': min_count,
    }
    if cv_method == CV_METHOD_STRATIFIED_SHUFFLE_SPLIT:
        settings['test_size'] = max(SHUFFLE_SPLIT_TEST_SIZE, 1.0 / min_count)
    elif int(n_splits) > min_count:
        settings['n_splits'] = min_count
    return settings


def check_cv_scores_finite(search, scoring: str) -> None:
    """Raise when every candidate's mean CV score is NaN (no real tuning happened)."""
    scores = np.asarray(
        (getattr(search, 'cv_results_', None) or {}).get('mean_test_score', []), dtype=float,
    )
    if scores.size and not np.isfinite(scores).any():
        raise ValueError(
            f"All {scores.size} hyperparameter candidate(s) have a NaN cross-validated "
            f"{scoring} score (a validation fold probably lacked a class), so no "
            "hyperparameters could be selected."
        )


def get_search_scoring(problem_type: str) -> str:
    """Scoring metric for GridSearchCV / RandomizedSearchCV candidate selection.

    ROC-AUC (macro one-vs-rest for multiclass) is threshold-independent,
    unlike F1/accuracy; used for every classification search regardless of
    imbalance handling.
    """
    if (problem_type or '').lower() == 'multiclass':
        return 'roc_auc_ovr'
    return 'roc_auc'


def xgboost_scale_pos_weight(y: Union[pd.Series, np.ndarray, list]) -> Optional[float]:
    """
    XGBoost ``scale_pos_weight`` as n_negative / n_positive, the positive class
    being encoded label 1 (else the larger label, as XGBoost sorts labels).

    Binary only; below 1 when the positive class is the majority. Returns ``None``
    for non-binary targets, an empty class, or a balanced split (ratio 1, already
    the default). ``extend_classifier_param_grid`` adds it as a candidate beside
    ``1`` (no scaling) when imbalance handling is active.
    """
    series = _as_series(y).dropna()
    counts = series.value_counts()
    if len(counts) != 2:
        return None
    labels = sorted(counts.index)
    positive = next((lb for lb in labels if lb == 1), labels[-1])
    n_pos = int(counts[positive])
    n_neg = int(counts.sum() - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return None
    ratio = float(n_neg / n_pos)
    return None if np.isclose(ratio, 1.0) else ratio


def stratified_split_problem(y, test_pct) -> Optional[str]:
    """Why a stratified Train/Test split by class is impossible, or None if it is fine.

    Needs at least 2 rows per class, and at least one row per class in both Test and
    Train (sizes computed as scikit-learn does: n_test = ceil(test fraction * n)).
    """
    series = _as_series(y).dropna()
    counts = series.value_counts()
    k = int(len(counts))
    if k < 2:
        return None
    singles = [str(c) for c, n in counts.items() if n < 2]
    if singles:
        shown = ', '.join(repr(c) for c in singles[:10]) + (' ...' if len(singles) > 10 else '')
        return (
            f'Class(es) {shown} have only 1 row. Each class needs at least 2 rows to appear '
            f'in both Train and Test. Merge them with a related class or remove those rows.'
        )
    n = int(len(series))

    def _sizes(pct):
        n_test = int(np.ceil(float(pct) / 100 * n))
        return n_test, n - n_test

    n_test, n_train = _sizes(test_pct)
    if n_test >= k and n_train >= k:
        return None
    # With >= 2 rows per class, a 50% split always works, so ``ok`` is never empty.
    ok = [p for p in range(1, 100) if min(_sizes(p)) >= k]
    if n_test < k:
        return (
            f'The Test split would have {n_test} rows but there are {k} classes; each class '
            f'needs at least one row in Test. Increase the Test percentage to at least {ok[0]}%.'
        )
    return (
        f'The Train split would have {n_train} rows but there are {k} classes; each class '
        f'needs at least one row in Train. Decrease the Test percentage to at most {ok[-1]}%.'
    )


def xgboost_uses_balanced_weights(
    clf_name: str,
    *,
    problem_type: str = 'binary',
    imbalance_handling_active: bool = False,
    balance_strategy: str = BALANCE_STRATEGY_NONE,
) -> bool:
    """True when multiclass XGBoost should up-weight minority classes at fit time.

    - Binary: ``scale_pos_weight`` is searched via the param grid instead.
    - Multiclass: XGBoost has no ``class_weight`` / multiclass ``scale_pos_weight``;
      with imbalance handling active and no SMOTE (which already rebalances), the
      classifier is swapped for :class:`BalancedXGBClassifier`.
    """
    return (
        imbalance_handling_active
        and clf_name == 'XGBoost'
        and (problem_type or '').lower() == 'multiclass'
        and normalize_balance_strategy(balance_strategy) != BALANCE_STRATEGY_SMOTE
    )


try:
    from xgboost import XGBClassifier as _XGBClassifier
except ImportError:  # pragma: no cover - xgboost is a requirement
    _XGBClassifier = None

if _XGBClassifier is not None:
    class BalancedXGBClassifier(_XGBClassifier):
        """XGBClassifier with balanced sample weights computed in ``fit`` from the rows
        it receives, i.e. after any in-pipeline row cleaning (a weight vector computed
        beforehand would no longer match the rows)."""

        def fit(self, X, y, *, sample_weight=None, **kwargs):
            if sample_weight is None:
                from sklearn.utils.class_weight import compute_sample_weight

                sample_weight = compute_sample_weight('balanced', y)
            return super().fit(X, y, sample_weight=sample_weight, **kwargs)


def balanced_xgboost_classifier(clf):
    """Same settings as ``clf``, as a :class:`BalancedXGBClassifier`."""
    return BalancedXGBClassifier(**clf.get_params())


def extend_classifier_param_grid(
    clf_name: str,
    param_grid: Union[Dict[str, Any], List[Dict[str, Any]]],
    y_train: Union[pd.Series, np.ndarray, list],
    *,
    problem_type: str = 'binary',
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Add class_weight / scale_pos_weight search dimensions for supported classifiers.

    Mutates and returns ``param_grid``, a dict or list of dicts (e.g. Random Search
    SVC symbolic vs numeric gamma). ``scale_pos_weight`` is binary-only; multiclass
    XGBoost uses balanced sample weights via :class:`BalancedXGBClassifier` (or SMOTE).
    """
    if isinstance(param_grid, list):
        for branch in param_grid:
            if isinstance(branch, dict):
                extend_classifier_param_grid(
                    clf_name,
                    branch,
                    y_train,
                    problem_type=problem_type,
                )
        return param_grid

    weight_param = CLASSIFIER_CLASS_WEIGHT_PARAMS.get(clf_name)
    if weight_param and weight_param not in param_grid:
        param_grid[weight_param] = [None, 'balanced']

    if clf_name == 'XGBoost' and (problem_type or 'binary') == 'binary':
        ratio = xgboost_scale_pos_weight(y_train)
        if ratio is not None and XGBOOST_SCALE_POS_WEIGHT_PARAM not in param_grid:
            param_grid[XGBOOST_SCALE_POS_WEIGHT_PARAM] = [1, ratio]

    return param_grid


def write_imbalance_run_config(output_folder: str, payload: Dict[str, Any]) -> Optional[str]:
    """
    Write ``class_balance_report.json`` into ``output_folder`` (created if needed).

    ``payload`` typically holds the class-balance analysis plus the imbalance mode,
    CV method, search scoring and balance strategy used. Returns the file path, or
    ``None`` if ``output_folder`` is empty or the write fails.
    """
    if not output_folder:
        return None
    path = os.path.join(output_folder, CLASS_BALANCE_REPORT_FILENAME)
    try:
        os.makedirs(output_folder, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        return path
    except OSError:
        return None


def load_class_balance_report(output_folder: str) -> Optional[Dict[str, Any]]:
    """Load ``class_balance_report.json`` written during classification search."""
    if not output_folder:
        return None
    path = os.path.join(output_folder, CLASS_BALANCE_REPORT_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def format_class_distribution_short(class_balance: Optional[Dict[str, Any]]) -> str:
    """
    Build a short ``Label (xx.x%) · ...`` string from a class-balance report.

    Uses ``proportions`` (from ``analyze_class_balance``), largest share first, up
    to six entries plus ``+N more``. Used in ``Final_Results.csv`` metadata and
    Results banners. Returns an empty string when the report or proportions are
    missing.
    """
    if not class_balance:
        return ''
    proportions: Dict[str, float] = class_balance.get('proportions') or {}
    if not proportions:
        return ''
    ordered = sorted(proportions.items(), key=lambda item: item[1], reverse=True)
    parts = [_format_class_share(label, share) for label, share in ordered[:6]]
    extra = f' · +{len(ordered) - 6} more' if len(ordered) > 6 else ''
    return ' · '.join(parts) + extra


def imbalance_run_metadata_columns(
    *,
    imbalance_mode: str,
    imbalance_handling_active: bool,
    search_scoring: Optional[str],
    effective_cv_method: str,
    balance_strategy: str,
    class_balance_report: Optional[Dict[str, Any]],
) -> Dict[str, str]:
    """
    Build the imbalance columns copied onto every ``Final_Results.csv`` row.

    Keys: Imbalance mode, Imbalance handling active (Yes/No), Search scoring
    (default roc_auc), Effective CV method, Class balance strategy, Class
    distribution (short share string). Lets Results / View Details show imbalance
    handling without reopening ``class_balance_report.json``.
    """
    return {
        'Imbalance mode': normalize_imbalance_mode(imbalance_mode),
        'Imbalance handling active': 'Yes' if imbalance_handling_active else 'No',
        'Search scoring': search_scoring or 'roc_auc',
        'Effective CV method': effective_cv_method or '',
        'Class balance strategy': normalize_balance_strategy(balance_strategy),
        'Class distribution': format_class_distribution_short(class_balance_report),
    }


def format_imbalance_results_banner(payload: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    Build a one-line imbalance banner for the classification Results page.

    ``payload`` is usually the loaded ``class_balance_report.json``. If handling
    was active, names the scoring, CV and strategy and advises prioritizing test
    F1 and MCC; otherwise notes that imbalance was detected but ignored, or that
    classes looked balanced. Returns ``None`` if ``payload`` is missing.
    """
    if not payload:
        return None

    class_balance = payload.get('class_balance') or {}
    distribution = format_class_distribution_short(class_balance)
    mode = payload.get('imbalance_mode', IMBALANCE_MODE_AUTO)
    active = bool(payload.get('imbalance_handling_active'))
    scoring = payload.get('search_scoring') or 'roc_auc'
    cv_method = payload.get('effective_cv_method') or payload.get('user_cv_method') or ''
    strategy = normalize_balance_strategy(payload.get('balance_strategy'))

    parts: List[str] = []
    if active:
        parts.append(f'Class imbalance handling was active ({mode}).')
        parts.append(
            f'Search optimized {scoring} using {cv_method} (balance strategy: {strategy}).'
            + (f' Class distribution: {distribution}.' if distribution else '')
        )
        parts.append('When comparing pipelines, prioritize test F1-score and MCC over accuracy alone.')
    else:
        is_imbalanced = bool(class_balance.get('is_imbalanced'))
        if is_imbalanced:
            parts.append(
                f'Imbalanced classes were detected ({mode} handling was off). '
                'Search used accuracy-based scoring.'
            )
        else:
            parts.append(f'Class distribution looks balanced ({mode} handling was not required).')
        if distribution:
            parts.append(f'Classes: {distribution}.')
    return ' '.join(parts)


def imbalance_details_for_view_details(row: Dict[str, Any]) -> List[tuple]:
    """Optional (label, value) pairs for the classification View Details dialog."""
    fields = (
        'Imbalance mode',
        'Imbalance handling active',
        'Search scoring',
        'Effective CV method',
        'Class balance strategy',
        'Class distribution',
    )
    pairs: List[tuple] = []
    for name in fields:
        val = row.get(name)
        if val is None or str(val).strip() in ('', 'nan', 'None'):
            continue
        pairs.append((name, val))
    return pairs


def imbalance_handling_active_from_row(row: Optional[Dict[str, Any]]) -> bool:
    """True when a ``Final_Results.csv`` row indicates imbalance handling was active."""
    if not row:
        return False
    active_text = str(row.get('Imbalance handling active', '')).strip().lower()
    return active_text in ('yes', 'true', '1')


def imbalance_handling_active_from_pipeline_results(
    pipeline_results: Optional[List[Dict[str, Any]]],
) -> bool:
    """Detect imbalance-active runs from loaded pipeline result payloads."""
    if not pipeline_results:
        return False
    for result in pipeline_results:
        if result.get('type') != 'csv':
            continue
        if imbalance_handling_active_from_row(result.get('data') or {}):
            return True
    return False


def format_classification_ranking_note(
    *,
    holdout: str = 'Test',
    uses_cv_rank: bool = False,
    cv_metric_name: Optional[str] = None,
) -> str:
    """Short UI note for Performance Comparison ranking (never by Test/External)."""
    split = (holdout or 'Test').strip() or 'Test'
    if uses_cv_rank:
        metric = (cv_metric_name or 'accuracy').replace('_', ' ')
        note = (
            f'Pipelines are ranked by their cross-validated {metric} score (used to '
            f'pick each configuration\'s hyperparameters), not by {split} metrics.'
        )
        if split == 'External':
            note += (
                ' External metrics are shown for reference only (this run used Train '
                'on all data, so there is no internal Test split).'
            )
        else:
            note += ' Test metrics are shown for reference only.'
        return note
    return (
        'No cross-validated scores are available for these results, so the table is '
        f'not ranked (rows are in run order). {split} metrics are shown for reference '
        'only and should not be used to choose a pipeline.'
    )


def sort_pipeline_results_for_display(
    pipeline_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Sort pipeline cards best-first by full-precision cross-validated score,
    ties broken by the lower fold-to-fold SD; never by Test/External.

    Results saved before CV scores existed (no CV score anywhere) keep their
    original order: every row gets the same -inf key, and ``sorted`` is stable.
    """
    if not pipeline_results:
        return list(pipeline_results)

    from shared.results.results_format import cv_rank_key

    def _rank_key(result: Dict[str, Any]):
        if result.get('type') != 'csv':
            return (float('-inf'), float('-inf'))
        return cv_rank_key(result.get('data') or {}, 'classification')

    return sorted(pipeline_results, key=_rank_key, reverse=True)
