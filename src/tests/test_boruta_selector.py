# -*- coding: utf-8 -*-
"""Boruta via BorutaPy: iterative hit tests confirm signal and reject noise."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from shared.pipeline.feature_selector import (  # noqa: E402
    BorutaNoFeatureError,
    BorutaSelector,
    FeatureSelector,
    log_selected_features,
    raise_if_boruta_failed_in_cv,
)


def _signal_and_noise(n=400, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 8))
    y = (X[:, 0] + X[:, 1] - X[:, 2] + 0.3 * rng.normal(size=n) > 0).astype(int)
    return X, y


def _rf():
    return RandomForestClassifier(n_estimators=50, max_depth=7, random_state=0)


def test_signal_confirmed_noise_rejected():
    X, y = _signal_and_noise()
    sel = BorutaSelector(_rf(), max_iter=100).fit(X, y)
    assert sel.support_[:3].all()
    assert (sel.support_[3:] | sel.support_weak_[3:]).sum() <= 1  # chance false positive at most
    assert sel.transform(X).shape[1] == sel.support_.sum()


def test_no_confirmed_feature_skips_the_pipeline():
    # Pure noise: Boruta confirms nothing, so the pipeline is skipped instead of
    # silently keeping the best-ranked noise feature.
    rng = np.random.RandomState(1)
    X = rng.normal(size=(200, 5))
    y = rng.randint(0, 2, 200)
    with pytest.raises(BorutaNoFeatureError, match='Feature Selection "None"'):
        BorutaSelector(_rf(), max_iter=30).fit(X, y)


def test_search_with_boruta_on_noise_fails_with_boruta_message():
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    rng = np.random.RandomState(2)
    X = pd.DataFrame(rng.normal(size=(200, 5)), columns=[f'f{i}' for i in range(5)])
    y = pd.Series(rng.randint(0, 2, 200))
    pipe = Pipeline([
        ('feature_selection', FeatureSelector('Boruta', 5, task_type='classification')),
        ('classifier', LogisticRegression()),
    ])
    search = GridSearchCV(pipe, {'classifier__C': [1.0]}, cv=StratifiedKFold(3), scoring='roc_auc')
    with pytest.raises(ValueError, match='Boruta confirmed no feature'):
        search.fit(X, y)


def test_cv_check_only_skips_boruta_with_undefined_score():
    raise_if_boruta_failed_in_cv(0.7, 'Boruta')
    raise_if_boruta_failed_in_cv(float('nan'), 'Select K Best')  # other methods: unchanged
    with pytest.raises(BorutaNoFeatureError, match='cross-validation fold'):
        raise_if_boruta_failed_in_cv(float('nan'), 'Boruta')
    with pytest.raises(BorutaNoFeatureError):
        raise_if_boruta_failed_in_cv(None, 'Boruta')


def test_selected_features_log_line(capsys):
    log_selected_features('Boruta', [f'f{i}' for i in range(25)], 40)
    out = capsys.readouterr().out
    assert '[FS] Boruta: 25 of 40 features selected: f0, f1' in out
    assert '... (+5)' in out


def test_feature_selector_boruta_uses_depth_7_and_early_stopping():
    X, y = _signal_and_noise()
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(8)])
    fs = FeatureSelector('Boruta', 10, task_type='classification')
    fs.fit(df, pd.Series(y))
    assert fs.selector.estimator.max_depth == 7
    assert fs.selector.n_iter_no_change == 20
    selected = fs.get_selected_features(df)
    assert {'f0', 'f1', 'f2'} <= set(selected) and len(selected) <= 4


def test_all_fits_failed_error_is_reraised_with_boruta_message():
    from shared.pipeline.feature_selector import reraise_boruta_failure

    generic = ValueError('All the 4 fits failed. ... BorutaNoFeatureError: Boruta confirmed no feature as ...')
    with pytest.raises(BorutaNoFeatureError, match='pipeline is skipped'):
        reraise_boruta_failure(generic)
    reraise_boruta_failure(ValueError('All the 4 fits failed: singular matrix'))  # other causes: no change


class _FakeBoruta:
    """Stands in for BorutaPy: tentative only after a short early-stopped run."""
    calls = []

    def __init__(self, estimator, *, max_iter, early_stopping, confirm_when_extended=True, **kwargs):
        self.max_iter, self.early_stopping = max_iter, early_stopping
        _FakeBoruta.calls.append((max_iter, early_stopping))

    def fit(self, X, y):
        extended = self.max_iter == 200 and not self.early_stopping
        n = X.shape[1]
        self.support_ = np.zeros(n, dtype=bool)
        self.support_weak_ = np.zeros(n, dtype=bool)
        if extended and _FakeBoruta.confirm_when_extended:
            self.support_[0] = True
        elif not extended and _FakeBoruta.tentative_first:
            self.support_weak_[0] = True
        return self


def _fake(monkeypatch, *, tentative_first, confirm_when_extended):
    import boruta
    _FakeBoruta.calls = []
    _FakeBoruta.tentative_first = tentative_first
    _FakeBoruta.confirm_when_extended = confirm_when_extended
    monkeypatch.setattr(boruta, 'BorutaPy', _FakeBoruta)


def test_tentative_only_reruns_longer_without_early_stopping(monkeypatch, capsys):
    _fake(monkeypatch, tentative_first=True, confirm_when_extended=True)
    sel = BorutaSelector(_rf()).fit(np.zeros((10, 3)), np.zeros(10))
    assert _FakeBoruta.calls == [(100, True), (200, False)]
    assert sel.support_.tolist() == [True, False, False]
    assert 're-running with 200 iterations' in capsys.readouterr().out


def test_tentative_still_unconfirmed_after_rerun_skips(monkeypatch):
    _fake(monkeypatch, tentative_first=True, confirm_when_extended=False)
    with pytest.raises(BorutaNoFeatureError):
        BorutaSelector(_rf()).fit(np.zeros((10, 3)), np.zeros(10))
    assert _FakeBoruta.calls == [(100, True), (200, False)]


def test_no_tentative_skips_without_rerun(monkeypatch):
    _fake(monkeypatch, tentative_first=False, confirm_when_extended=True)
    with pytest.raises(BorutaNoFeatureError):
        BorutaSelector(_rf()).fit(np.zeros((10, 3)), np.zeros(10))
    assert _FakeBoruta.calls == [(100, True)]
