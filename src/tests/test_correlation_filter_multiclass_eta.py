# -*- coding: utf-8 -*-
"""Correlation filter, multiclass labels: association is the correlation ratio eta
(on ranks for Spearman), which does not depend on how classes are coded; binary
labels keep the point-biserial correlation unchanged."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, kruskal
from sklearn.base import clone

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.data.correlation_methods import CorrelationAnalyzer, CorrelationFilterTransformer  # noqa: E402


def _three_class_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    # 'sep_c' separates class 2 from the others; 'weak' barely differs between classes.
    X = pd.DataFrame({
        'sep_c': np.where(y == 2, 3.0, 0.0) + rng.normal(size=n),
        'weak': 0.2 * y + rng.normal(size=n),
    })
    return X, pd.Series(y)


def _eta(X, y, method='pearson'):
    res = CorrelationAnalyzer(categorical_outcome=True)._calculate_target_correlations(X, y, method)
    return {k: v['abs_correlation'] for k, v in res.items()}


def test_eta_does_not_depend_on_class_coding():
    X, y = _three_class_data()
    recoded = y.map({0: 2, 1: 0, 2: 1})
    for method in ('pearson', 'spearman'):
        a, b = _eta(X, y, method), _eta(X, recoded, method)
        assert all(np.isclose(a[k], b[k]) for k in a)
        assert a['sep_c'] > a['weak']


def test_eta_squared_matches_anova_and_kruskal_wallis():
    X, y = _three_class_data()
    n, k = len(y), 3
    groups = [X['sep_c'][y == c] for c in range(k)]
    eta2 = _eta(X, y)['sep_c'] ** 2
    F = f_oneway(*groups).statistic
    assert np.isclose(F, (eta2 / (k - 1)) / ((1 - eta2) / (n - k)))
    H = kruskal(*groups).statistic
    assert np.isclose(_eta(X, y, 'spearman')['sep_c'] ** 2, H / (n - 1))


def test_binary_labels_unchanged():
    X, y = _three_class_data()
    yb = (y == 2).astype(int)
    for method in ('pearson', 'spearman'):
        flagged = CorrelationAnalyzer(categorical_outcome=True)._calculate_target_correlations(X, yb, method)
        plain = CorrelationAnalyzer()._calculate_target_correlations(X, yb, method)
        assert flagged == plain


def test_filter_decision_does_not_depend_on_class_coding():
    X, y = _three_class_data()
    rng = np.random.default_rng(3)
    X['sep_twin'] = X['sep_c'] + rng.normal(scale=0.05, size=len(X))  # r > 0.99 with sep_c
    eta = _eta(X, y)
    stronger = 'sep_c' if eta['sep_c'] > eta['sep_twin'] else 'sep_twin'
    removed = [
        CorrelationFilterTransformer('pearson', 0.99, categorical_outcome=True).fit(X, labels).removed_features_
        for labels in (y, y.map({0: 2, 1: 0, 2: 1}), y.map({0: 1, 1: 2, 2: 0}))
    ]
    assert removed[0] == removed[1] == removed[2]
    assert stronger not in removed[0] and len(removed[0]) == 1


def test_transformer_pickled_without_option_still_clones():
    old = CorrelationFilterTransformer('pearson', 0.99)
    del old.__dict__['categorical_outcome']  # as saved by a version without this option
    restored = pickle.loads(pickle.dumps(old))
    assert clone(restored).get_params()['categorical_outcome'] is False


def test_only_classification_marks_the_outcome_categorical():
    from types import SimpleNamespace
    import classification.search_classification as sc
    import regression.search_regression as sr
    from shared.data.data_clean import build_pre_imputation_steps

    search = SimpleNamespace(correlation_analysis=True, correlation_method='pearson', correlation_threshold=0.9)
    cls_settings = sc.SearchMethod.correlation_filter_settings(search)
    reg_settings = next(
        c for c in vars(sr).values() if isinstance(c, type) and hasattr(c, 'correlation_filter_settings')
    ).correlation_filter_settings(search)
    steps, _ = build_pre_imputation_steps(correlation=cls_settings)
    assert dict(steps)['correlation_filter'].categorical_outcome is True
    steps, _ = build_pre_imputation_steps(correlation=reg_settings)
    assert dict(steps)['correlation_filter'].categorical_outcome is False
