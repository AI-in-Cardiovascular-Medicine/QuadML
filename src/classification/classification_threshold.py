# -*- coding: utf-8 -*-
"""Binary decision-threshold policy for classification hard-label metrics.

Resolve one probability cut ``p_t`` on Train (Youden / prevalence / manual / 0.5),
then apply ``P(positive) >= p_t`` on Train, Test, and External. Youden uses
out-of-fold Train probabilities. Prevalence uses the Train label fraction unless
this pipeline actually rebalanced scores (SMOTE / class_weight / scale_pos_weight
/ BalancedXGB), in which case it uses the mean OOF / Train P(positive) as an
effective prior. Multiclass stays argmax (this module is unused there).
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_curve
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    StratifiedKFold,
    cross_val_predict,
)

DECISION_THRESHOLD_YOUDEN = 'youden_train'
DECISION_THRESHOLD_PREVALENCE = 'prevalence_train'
DECISION_THRESHOLD_MANUAL = 'manual'
DECISION_THRESHOLD_HALF = '0.5'

DECISION_THRESHOLD_MODE_DEFAULT = DECISION_THRESHOLD_YOUDEN
DEFAULT_MANUAL_DECISION_THRESHOLD = 0.5

# (combo label, stored key)
DECISION_THRESHOLD_MODE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ('Youden (Train)', DECISION_THRESHOLD_YOUDEN),
    ('Prevalence (Train)', DECISION_THRESHOLD_PREVALENCE),
    ('Manual', DECISION_THRESHOLD_MANUAL),
    ('0.5', DECISION_THRESHOLD_HALF),
)

_MODE_ALIASES = {
    DECISION_THRESHOLD_YOUDEN: DECISION_THRESHOLD_YOUDEN,
    'youden': DECISION_THRESHOLD_YOUDEN,
    'youden (train)': DECISION_THRESHOLD_YOUDEN,
    'j': DECISION_THRESHOLD_YOUDEN,
    DECISION_THRESHOLD_PREVALENCE: DECISION_THRESHOLD_PREVALENCE,
    'prevalence': DECISION_THRESHOLD_PREVALENCE,
    'prevalence (train)': DECISION_THRESHOLD_PREVALENCE,
    'prior': DECISION_THRESHOLD_PREVALENCE,
    DECISION_THRESHOLD_MANUAL: DECISION_THRESHOLD_MANUAL,
    DECISION_THRESHOLD_HALF: DECISION_THRESHOLD_HALF,
    '0.50': DECISION_THRESHOLD_HALF,
    'half': DECISION_THRESHOLD_HALF,
    'sklearn': DECISION_THRESHOLD_HALF,
    'default': DECISION_THRESHOLD_HALF,
}


def normalize_decision_threshold_mode(value: Any) -> str:
    """Map GUI / config text to a stored mode key. Unknown values map to Youden."""
    if value is None:
        return DECISION_THRESHOLD_MODE_DEFAULT
    text = str(value).strip().lower()
    if not text:
        return DECISION_THRESHOLD_MODE_DEFAULT
    return _MODE_ALIASES.get(text, DECISION_THRESHOLD_MODE_DEFAULT)


def parse_manual_decision_threshold(value: Any) -> Optional[float]:
    """Parse a probability in (0, 1). Invalid or empty input returns ``None``."""
    if value is None or value == '':
        return None
    try:
        p = float(value)
    except (TypeError, ValueError):
        return None
    if not (0.0 < p < 1.0):
        return None
    return float(p)


def decision_threshold_mode_label(mode: Any) -> str:
    key = normalize_decision_threshold_mode(mode)
    for label, stored in DECISION_THRESHOLD_MODE_CHOICES:
        if stored == key:
            return label
    return key


def format_decision_threshold_settings(
    mode: Any,
    manual_value: Any = None,
) -> str:
    """One-line summary for Selected Configuration / run notes."""
    key = normalize_decision_threshold_mode(mode)
    label = decision_threshold_mode_label(key)
    if key != DECISION_THRESHOLD_MANUAL:
        return label
    p = parse_manual_decision_threshold(manual_value)
    if p is None:
        return f'{label} (enter a probability in (0, 1))'
    text = f'{p:.2f}' if abs(p * 100.0 - round(p * 100.0)) < 1e-9 else f'{p:g}'
    return f'{label} ({text})'


_DECISION_THRESHOLD_INFO = {
    DECISION_THRESHOLD_YOUDEN: (
        'Youden (Train)',
        'Youden\'s J on the out-of-fold training ROC: the probability cut p_t that\n'
        'maximises Sensitivity + Specificity − 1 (equivalently TPR − FPR). The\n'
        'probabilities come from cross-validation on Train, so each sample is\n'
        'scored by a model that did not see it. If no valid cut is found, 0.5\n'
        'is used.\n'
        '\n'
        'That p_t is used for Accuracy, Precision (PPV), Recall (Sensitivity),\n'
        'F1, Specificity, NPV, MCC, kappa, and the confusion matrix. It is computed\n'
        'on Train only, then frozen for Test and External so those scores are\n'
        'not optimistically retuned. ROC-AUC, PR-AUC, log loss, Brier, ECE, and\n'
        'the decision curve do not use this cut.\n'
        '\n'
        'This is the recommended default. It balances missed positives against\n'
        'false alarms when you do not already have a clinical or protocol cut-off.',
    ),
    DECISION_THRESHOLD_PREVALENCE: (
        'Prevalence (Train)',
        'The probability cut p_t is the positive-class fraction on Train.\n'
        'Example: if 20% of training samples are positive, p_t = 0.20.\n'
        '\n'
        'That p_t is used for Accuracy, Precision (PPV), Recall (Sensitivity),\n'
        'F1, Specificity, NPV, MCC, kappa, and the confusion matrix. It is taken from\n'
        'Train only, then frozen for Test and External. ROC-AUC, PR-AUC, log loss,\n'
        'Brier, ECE, and the decision curve do not use this cut.\n'
        '\n'
        'A lower prevalence yields a lower cut (more predicted positives); a\n'
        'higher prevalence yields a stricter cut. Use this when the decision\n'
        'should roughly match how common the positive class is in training data\n'
        '(typical for rare events).\n'
        '\n'
        'When class-imbalance handling is active (SMOTE, class_weight, or\n'
        'scale_pos_weight), model probabilities are already rebalanced toward\n'
        '~0.5. In that case p_t is the mean out-of-fold Train P(positive)\n'
        '(effective prior) instead of the raw label fraction, so hard-label\n'
        'metrics are not flooded with false positives.',
    ),
    DECISION_THRESHOLD_MANUAL: (
        'Manual',
        'You type a probability strictly between 0 and 1 (for example 0.30).\n'
        'A sample is called positive when P(positive) is at least that value.\n'
        '\n'
        'That p_t is used for Accuracy, Precision (PPV), Recall (Sensitivity),\n'
        'F1, Specificity, NPV, MCC, kappa, and the confusion matrix on Train, Test,\n'
        'and External. ROC-AUC, PR-AUC, log loss, Brier, ECE, and the decision\n'
        'curve do not use this cut.\n'
        '\n'
        'The number box appears only in this mode. Use Manual when a protocol,\n'
        'guideline, or cost trade-off already specifies the cut (e.g. a lower\n'
        'cut when false negatives are more costly than false positives).',
    ),
    DECISION_THRESHOLD_HALF: (
        '0.5',
        'The sklearn default: positive if P(positive) ≥ 0.5 (same as argmax for\n'
        'a two-class probability vector).\n'
        '\n'
        'That p_t is used for Accuracy, Precision (PPV), Recall (Sensitivity),\n'
        'F1, Specificity, NPV, MCC, kappa, and the confusion matrix on Train, Test,\n'
        'and External. ROC-AUC, PR-AUC, log loss, Brier, ECE, and the decision\n'
        'curve do not use this cut.\n'
        '\n'
        'Keep this only for comparability with papers or software that report\n'
        'accuracy at 0.5. On imbalanced medical data 0.5 is often a poor\n'
        'operating point; prefer Youden (Train) unless you need that comparison.',
    ),
}


def decision_threshold_info_text(mode: Any = None, manual_value: Any = None) -> str:
    """Help text for the currently selected decision-threshold method only."""
    key = normalize_decision_threshold_mode(mode)
    title, body = _DECISION_THRESHOLD_INFO[key]
    extra = ''
    if key == DECISION_THRESHOLD_MANUAL:
        p = parse_manual_decision_threshold(manual_value)
        if p is not None:
            extra = f'\n\nCurrently entered value: {p:g}'
    return f'{title}\n\n{body}{extra}'


def validate_decision_threshold_settings(
    mode: Any,
    manual_value: Any = None,
) -> Tuple[bool, str]:
    """UI / start-search check. Non-manual modes always pass."""
    key = normalize_decision_threshold_mode(mode)
    if key != DECISION_THRESHOLD_MANUAL:
        return True, ''
    if parse_manual_decision_threshold(manual_value) is None:
        return False, (
            'Manual decision threshold must be a probability strictly between '
            '0 and 1 (for example 0.35).'
        )
    return True, ''


def clip_roc_threshold(value: Any, *, default: float = DEFAULT_MANUAL_DECISION_THRESHOLD) -> float:
    """Map a ROC operating-point threshold onto a usable probability cut."""
    try:
        p = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(p):
        return float(default)
    if p > 1.0:
        return 1.0
    if p < 0.0:
        return 0.0
    return p


def roc_curve_index_for_threshold(
    thresholds,
    p_t: float,
) -> int:
    """Index on an ``roc_curve`` threshold array for the frozen decision cut ``p_t``.

    sklearn's first threshold is ``max(score) + 1`` (no positives). The operating
    point for ``score >= p_t`` is the last threshold that is still ``>= p_t``,
    or the final index if every threshold is below ``p_t``.
    """
    thr = np.asarray(thresholds, dtype=float).ravel()
    if thr.size == 0:
        return 0
    p = float(p_t)
    # Prefer thresholds[i] >= p_t with smallest such threshold (last True in decreasing thr).
    ge = thr >= p
    if np.any(ge):
        return int(np.where(ge)[0][-1])
    return int(thr.size - 1)


def roc_curve_with_operating_point(y_true, y_score, pos_label=None, p_t: Optional[float] = None):
    """``roc_curve`` plus the exact ``score >= p_t`` point when sklearn dropped it as
    intermediate, so the marker matches the hard-label confusion matrix.
    The added point lies on the drawn curve; shape and AUC are unchanged."""
    fpr, tpr, thr = roc_curve(y_true, y_score, pos_label=pos_label)
    if p_t is None:
        return fpr, tpr, thr
    full_fpr, full_tpr, full_thr = roc_curve(
        y_true, y_score, pos_label=pos_label, drop_intermediate=False,
    )
    i = roc_curve_index_for_threshold(full_thr, p_t)
    t = full_thr[i]
    if np.any(thr == t):
        return fpr, tpr, thr
    pos = int(np.searchsorted(-thr, -t))  # thresholds are decreasing
    return (
        np.insert(fpr, pos, full_fpr[i]),
        np.insert(tpr, pos, full_tpr[i]),
        np.insert(thr, pos, t),
    )


def youden_threshold_from_scores(
    y_true,
    y_score,
    pos_label,
    *,
    default: float = DEFAULT_MANUAL_DECISION_THRESHOLD,
) -> float:
    """Train ROC cut that maximises Youden's J = sensitivity + specificity − 1."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float).ravel()
    if y_true.size == 0 or y_score.size == 0 or y_true.size != y_score.size:
        return float(default)
    try:
        _fpr, _tpr, thresholds = roc_curve(y_true, y_score, pos_label=pos_label)
    except ValueError:
        return float(default)
    youden = np.asarray(_tpr, dtype=float) - np.asarray(_fpr, dtype=float)
    if youden.size == 0:
        return float(default)
    idx = int(np.argmax(youden))
    return clip_roc_threshold(thresholds[idx], default=default)


def prevalence_threshold(
    y_true,
    pos_label,
    *,
    default: float = DEFAULT_MANUAL_DECISION_THRESHOLD,
) -> float:
    """Positive-class fraction on Train (used as the probability cut)."""
    y_true = np.asarray(y_true)
    if y_true.size == 0:
        return float(default)
    return float(np.mean(y_true == pos_label))


def effective_prior_threshold(
    y_score,
    *,
    default: float = DEFAULT_MANUAL_DECISION_THRESHOLD,
) -> float:
    """Mean predicted P(positive): the effective prior after rebalancing."""
    scores = np.asarray(y_score, dtype=float).ravel()
    if scores.size == 0:
        return float(default)
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return float(default)
    return float(np.mean(finite))


def _estimator_uses_class_rebalancing(estimator: Any) -> bool:
    """True when a classifier itself applies class reweighting / balanced XGB."""
    if estimator is None:
        return False
    type_name = type(estimator).__name__
    if 'BalancedXGB' in type_name:
        return True
    try:
        params = estimator.get_params(deep=False)
    except Exception:
        params = {}
    cw = params.get('class_weight', None)
    if cw is not None:
        return True
    spw = params.get('scale_pos_weight', None)
    if spw is not None:
        try:
            if abs(float(spw) - 1.0) > 1e-12:
                return True
        except (TypeError, ValueError):
            return True
    for attr in ('final_estimator_', 'final_estimator', 'estimator_', 'estimator', 'base_estimator'):
        nested = getattr(estimator, attr, None)
        if nested is not None and nested is not estimator:
            if _estimator_uses_class_rebalancing(nested):
                return True
    return False


def pipeline_probabilities_rebalanced(estimator: Any) -> bool:
    """True when this fitted search/pipeline actually rebalanced class scores.

    Checks a SMOTE ``sampler`` step (not ``outlier_sampler``), non-default
    ``class_weight`` / ``scale_pos_weight`` and ``BalancedXGBClassifier``. Ignores
    ``imbalance_handling_active``, which can disagree with what was applied.
    """
    if estimator is None:
        return False
    root = getattr(estimator, 'best_estimator_', estimator)
    steps = getattr(root, 'named_steps', None)
    if isinstance(steps, dict) and 'sampler' in steps:
        return True
    candidates = []
    if isinstance(steps, dict) and 'classifier' in steps:
        candidates.append(steps['classifier'])
    candidates.append(root)
    for est in candidates:
        if _estimator_uses_class_rebalancing(est):
            return True
    try:
        params = root.get_params(deep=True)
    except Exception:
        params = {}
    for key, val in params.items():
        if not isinstance(key, str) or val is None:
            continue
        if key.endswith('class_weight'):
            return True
        if key.endswith('scale_pos_weight'):
            try:
                if abs(float(val) - 1.0) > 1e-12:
                    return True
            except (TypeError, ValueError):
                return True
    return False


def resolve_train_decision_threshold(
    mode: Any,
    *,
    y_true=None,
    y_score=None,
    pos_label=None,
    manual_value: Any = None,
    probabilities_rebalanced: bool = False,
) -> Tuple[float, str]:
    """Return ``(p_t, mode_key)`` from the user policy and Train labels/scores.

    When Prevalence is selected and ``probabilities_rebalanced`` is True
    (this pipeline used SMOTE / class_weight / scale_pos_weight / BalancedXGB),
    use the mean of ``y_score`` as the effective prior instead of the raw
    label fraction.
    """
    key = normalize_decision_threshold_mode(mode)
    if key == DECISION_THRESHOLD_HALF:
        return float(DEFAULT_MANUAL_DECISION_THRESHOLD), key
    if key == DECISION_THRESHOLD_MANUAL:
        parsed = parse_manual_decision_threshold(manual_value)
        if parsed is None:
            return float(DEFAULT_MANUAL_DECISION_THRESHOLD), key
        return parsed, key
    if key == DECISION_THRESHOLD_PREVALENCE:
        if probabilities_rebalanced and y_score is not None:
            return effective_prior_threshold(y_score), key
        return prevalence_threshold(y_true, pos_label), key
    return youden_threshold_from_scores(y_true, y_score, pos_label), key


def decision_threshold_source_description(
    mode: Any,
    *,
    probabilities_rebalanced: bool = False,
) -> str:
    """Where the probability cut comes from, for the run config and results."""
    key = normalize_decision_threshold_mode(mode)
    if key == DECISION_THRESHOLD_YOUDEN:
        return 'out-of-fold Train probabilities (cross_val_predict); 0.5 if no valid cut'
    if key == DECISION_THRESHOLD_PREVALENCE:
        if probabilities_rebalanced:
            return (
                'effective prior (mean Train P(pos); '
                'SMOTE / class weights rebalanced scores)'
            )
        return 'Train prevalence'
    if key == DECISION_THRESHOLD_MANUAL:
        return 'manual'
    return 'fixed 0.5'


_PARTITION_CV = (KFold, StratifiedKFold, LeaveOneOut)


def oof_cv_splitter(cv, y_true, *, n_splits: int = 5, random_state: int = 0):
    """Partition splitter for out-of-fold predictions, or ``None`` if impossible.

    K-Fold / Stratified K-Fold / Leave-One-Out are reused; other splitters
    (Shuffle Split) are replaced by Stratified K-Fold with the same split count,
    capped by the smaller class size.
    """
    _, counts = np.unique(np.asarray(y_true), return_counts=True)
    if counts.size < 2 or counts.min() < 2:
        return None
    try:
        n_splits = int(cv.get_n_splits(y_true))
    except Exception:
        pass
    if isinstance(cv, LeaveOneOut) or (isinstance(cv, _PARTITION_CV) and n_splits <= counts.min()):
        return cv
    n_splits = min(max(int(n_splits), 2), int(counts.min()))
    if n_splits < 2:
        return None
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def describe_cv_splitter(cv) -> str:
    try:
        n = int(cv.get_n_splits())
    except Exception:
        n = None
    name = type(cv).__name__
    return f'{name}, {n} folds' if n and not isinstance(cv, LeaveOneOut) else name


def oof_youden_threshold(
    estimator,
    X,
    y_true,
    *,
    cv,
    classes: Sequence[Any],
    n_jobs: Optional[int] = None,
    fit_params: Optional[dict] = None,
    random_state: int = 0,
) -> Tuple[float, str]:
    """Youden cut on out-of-fold Train probabilities; 0.5 fallback.

    Returns ``(p_t, source)`` where ``source`` describes where the cut came from.
    """
    fallback = float(DEFAULT_MANUAL_DECISION_THRESHOLD)
    splitter = oof_cv_splitter(cv, y_true, random_state=random_state)
    if splitter is None:
        return fallback, 'fallback 0.5 (too few samples per class for out-of-fold CV)'
    try:
        proba = cross_val_predict(
            clone(estimator), X, y_true, cv=splitter, method='predict_proba',
            n_jobs=n_jobs, params=fit_params or None,
        )
    except Exception as exc:
        return fallback, f'fallback 0.5 (out-of-fold CV failed: {type(exc).__name__})'
    proba = np.asarray(proba)
    if proba.ndim != 2 or proba.shape[1] < 2:
        return fallback, 'fallback 0.5 (no out-of-fold probabilities)'
    p_t = youden_threshold_from_scores(y_true, proba[:, 1], classes[1], default=np.nan)
    if not np.isfinite(p_t) or p_t <= 0.0 or p_t >= 1.0:
        return fallback, f'fallback 0.5 (out-of-fold Youden cut {p_t:g} outside (0, 1))'
    return float(p_t), f'out-of-fold ({describe_cv_splitter(splitter)})'


def oof_effective_prior_threshold(
    estimator,
    X,
    y_true,
    *,
    cv,
    classes: Sequence[Any],
    n_jobs: Optional[int] = None,
    fit_params: Optional[dict] = None,
    random_state: int = 0,
) -> Tuple[float, str]:
    """Mean out-of-fold Train P(positive) for Prevalence when scores are rebalanced.

    Returns ``(p_t, source)``. Falls back to label prevalence, then 0.5.
    """
    fallback = float(DEFAULT_MANUAL_DECISION_THRESHOLD)
    pos = classes[1] if len(classes) >= 2 else 1
    label_prev = prevalence_threshold(y_true, pos, default=fallback)
    splitter = oof_cv_splitter(cv, y_true, random_state=random_state)
    if splitter is None:
        return label_prev, (
            f'fallback Train prevalence {label_prev:g} '
            f'(too few samples per class for out-of-fold CV)'
        )
    try:
        proba = cross_val_predict(
            clone(estimator), X, y_true, cv=splitter, method='predict_proba',
            n_jobs=n_jobs, params=fit_params or None,
        )
    except Exception as exc:
        return label_prev, (
            f'fallback Train prevalence {label_prev:g} '
            f'(out-of-fold CV failed: {type(exc).__name__})'
        )
    proba = np.asarray(proba)
    if proba.ndim != 2 or proba.shape[1] < 2:
        return label_prev, (
            f'fallback Train prevalence {label_prev:g} '
            f'(no out-of-fold probabilities)'
        )
    p_t = effective_prior_threshold(proba[:, 1], default=label_prev)
    return float(p_t), (
        f'effective prior / out-of-fold mean P(pos) '
        f'({describe_cv_splitter(splitter)}; label prevalence was {label_prev:g})'
    )


def binary_labels_from_proba(
    y_proba,
    classes: Sequence[Any],
    threshold: float,
) -> np.ndarray:
    """Hard labels: positive if ``P(positive) >= threshold`` (column 1)."""
    y_proba = np.asarray(y_proba)
    classes = np.asarray(classes)
    if y_proba.ndim != 2:
        raise ValueError(f'predict_proba must be 2-D, got shape {y_proba.shape}')
    if classes.shape[0] != y_proba.shape[1]:
        raise ValueError(
            f'classes length ({classes.shape[0]}) must match proba columns ({y_proba.shape[1]})'
        )
    if y_proba.shape[1] < 2:
        return classes[np.argmax(y_proba, axis=1)]
    pos = classes[1]
    neg = classes[0]
    return np.where(y_proba[:, 1] >= float(threshold), pos, neg)


def specificity_from_confusion_counts(tn, fp) -> float:
    """TN / (TN + FP) from the same confusion matrix as the other hard-label scores."""
    try:
        tn_f = float(tn)
        fp_f = float(fp)
    except (TypeError, ValueError):
        return 0.0
    denom = tn_f + fp_f
    if denom <= 0:
        return float('nan')  # no negative subjects: specificity undefined
    return tn_f / denom


def npv_from_confusion_counts(tn, fn) -> float:
    """TN / (TN + FN) from the same confusion matrix as the other hard-label scores."""
    try:
        tn_f = float(tn)
        fn_f = float(fn)
    except (TypeError, ValueError):
        return float('nan')
    denom = tn_f + fn_f
    if denom <= 0:
        return float('nan')  # no predicted negatives: NPV undefined
    return tn_f / denom
