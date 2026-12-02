# -*- coding: utf-8 -*-
"""ROC decision marker sits at the hard-label (FPR, TPR) for score >= p_t, also when
roc_curve dropped that point as intermediate; curve shape and AUC unchanged."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, roc_curve

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.classification_threshold import (  # noqa: E402
    roc_curve_index_for_threshold,
    roc_curve_with_operating_point,
)


def _hard_point(y, s, p_t):
    pred = s >= p_t
    tp = np.sum(pred & (y == 1)); fn = np.sum(~pred & (y == 1))
    fp = np.sum(pred & (y == 0)); tn = np.sum(~pred & (y == 0))
    return fp / (fp + tn), tp / (tp + fn)


def test_marker_matches_confusion_matrix_on_random_splits():
    rng = np.random.default_rng(0)
    old_off = 0
    for _ in range(300):
        n = int(rng.integers(30, 200))
        y = rng.integers(0, 2, n)
        if y.min() == y.max():
            continue
        s = np.clip(rng.normal(0.35 + 0.3 * y, 0.2), 0, 1)
        p_t = float(rng.uniform(0.2, 0.8))
        fpr0, tpr0, thr0 = roc_curve(y, s)
        i0 = roc_curve_index_for_threshold(thr0, p_t)
        expected = _hard_point(y, s, p_t)
        old_off += not np.allclose((fpr0[i0], tpr0[i0]), expected)

        fpr, tpr, thr = roc_curve_with_operating_point(y, s, p_t=p_t)
        i = roc_curve_index_for_threshold(thr, p_t)
        assert np.allclose((fpr[i], tpr[i]), expected)
        assert np.isclose(auc(fpr, tpr), auc(fpr0, tpr0))
        assert len(fpr) <= len(fpr0) + 1
    assert old_off > 0  # the plain roc_curve marker is off in some splits


def test_no_threshold_returns_plain_curve():
    y = np.array([0, 1, 0, 1, 1, 0])
    s = np.array([0.1, 0.9, 0.4, 0.6, 0.8, 0.3])
    a = roc_curve(y, s)
    b = roc_curve_with_operating_point(y, s, p_t=None)
    for x, z in zip(a, b):
        assert np.array_equal(x, z)


def test_train_marker_label_names_rule():
    from types import SimpleNamespace
    from classification.search_classification import SearchMethod
    fake = SimpleNamespace(_combo_decision_threshold=0.37, _combo_decision_threshold_rule='youden_train')
    label = SearchMethod._roc_train_marker_label(fake)
    assert label == 'Decision threshold p_t = 0.37 (Youden (Train))'
    assert SearchMethod._roc_train_marker_label(SimpleNamespace()) is None
