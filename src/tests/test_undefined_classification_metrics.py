# -*- coding: utf-8 -*-
"""Undefined metrics stay empty: binary Precision with no predicted positives,
micro ROC-AUC and macro AP on a one-class multiclass partition."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.search_classification import SearchMethod  # noqa: E402


def _multi():
    return SimpleNamespace(class_names=[0, 1, 2], n_classes=3)


def test_binary_precision_nan_without_predicted_positives():
    fake = SimpleNamespace(_binary_positive_label=lambda: 1)
    prec, rec, f1 = SearchMethod._binary_hard_label_prf(fake, np.array([0, 1, 1, 0]), np.array([0, 0, 0, 0]))
    assert math.isnan(prec)
    assert rec == 0.0


def test_one_class_partition_has_no_micro_auc_or_ap():
    rng = np.random.default_rng(0)
    y = np.zeros(20, dtype=int)
    proba = rng.dirichlet([1, 1, 1], 20)
    fake = _multi()
    assert SearchMethod._multiclass_roc_auc_ovo_micro(fake, y, proba) == (None, None)
    assert SearchMethod._multiclass_macro_average_precision(fake, y, proba) is None


def test_two_classes_present_still_scored():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 10)
    proba = rng.dirichlet([1, 1, 1], 20)
    fake = _multi()
    _ovo, micro = SearchMethod._multiclass_roc_auc_ovo_micro(fake, y, proba)
    assert micro is not None and np.isfinite(micro)
    assert SearchMethod._multiclass_macro_average_precision(fake, y, proba) is not None
