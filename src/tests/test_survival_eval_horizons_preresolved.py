# -*- coding: utf-8 -*-
"""GUI can pass pre-resolved eval horizons; search skips duplicate clipping."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_validation import (  # noqa: E402
    train_duration_for_eval_horizons,
    train_test_frac_from_pcts,
)


def _tiny_df(n: int = 20) -> pd.DataFrame:
    rng = np.random.RandomState(7)
    return pd.DataFrame({
        'time': rng.uniform(50.0, 800.0, size=n),
        'event': rng.binomial(1, 0.5, size=n),
        'x1': rng.normal(size=n),
    })


def test_train_duration_matches_search_split_indices():
    from survival_validation import stratified_train_test_indices

    df = _tiny_df()
    test_frac = train_test_frac_from_pcts(70, 30)
    train_idx, _test_idx, _ = stratified_train_test_indices(
        len(df), df['event'].values, test_frac, random_state=42,
    )
    expected = df['time'].values[train_idx]
    got = train_duration_for_eval_horizons(
        df['time'].values, df['event'].values, 70, 30, random_state=42,
    )
    np.testing.assert_allclose(got, expected)


def test_search_skips_resolve_when_eval_times_resolved(tmp_path, monkeypatch):
    import search_survival as mod
    import survival_metrics as sm

    resolve_calls = {'n': 0}
    real_resolve = sm.resolve_eval_times_for_mode_with_notes

    def _counting_resolve(*args, **kwargs):
        resolve_calls['n'] += 1
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(mod, 'load_dataframe_from_output_dir', lambda *_a, **_k: None)
    monkeypatch.setattr(sm, 'log_survival_metrics_environment', lambda: None)
    monkeypatch.setattr(sm, 'resolve_eval_times_for_mode_with_notes', _counting_resolve)
    monkeypatch.setattr(sm, 'log_survival_cohort_eval_context', lambda *a, **k: None)

    df = _tiny_df()

    def _fake_split(self):
        self.X_train = df[['x1']].iloc[:14].copy()
        self.X_test = df[['x1']].iloc[14:].copy()
        self.duration_train = df['time'].iloc[:14].copy()
        self.event_train = df['event'].iloc[:14].copy()
        self.duration_test = df['time'].iloc[14:].copy()
        self.event_test = df['event'].iloc[14:].copy()
        # Early events in both splits, so no horizon precedes the first event.
        self.duration_train.iloc[0], self.event_train.iloc[0] = 60.0, 1
        self.duration_test.iloc[0], self.event_test.iloc[0] = 60.0, 1
        self.y_train = pd.DataFrame({
            'duration': self.duration_train.values,
            'event': self.event_train.values,
        })
        self.y_test = pd.DataFrame({
            'duration': self.duration_test.values,
            'event': self.event_test.values,
        })
        self.split_event_summary = {
            'n_train': 14, 'n_test': 6,
            'events_train': 7, 'events_test': 3,
            'censoring_pct_train': 50.0, 'censoring_pct_test': 50.0,
        }

    monkeypatch.setattr(mod.SearchMethodSurvival, 'split_data', _fake_split)
    monkeypatch.setattr(mod.SearchMethodSurvival, '_load_external', lambda self: None)
    monkeypatch.setattr(mod.SearchMethodSurvival, 'search_algorithm', lambda self: None)

    pre = [90.0, 180.0, 365.0]
    notes = ['Pre-resolved by GUI.']
    obj = mod.SearchMethodSurvival(
        output_folder=str(tmp_path),
        imputation_methods=[('Simple', 'mean', {})],
        scaling_methods=[('MinMax', {})],
        feature_selection_algorithms=[('SelectKBest', {'n_features': 1})],
        survival_models_to_use={'Kaplan-Meier': {}},
        duration_column='time',
        event_column='event',
        prepared_data=df,
        skip_prepared_validation=True,
        eval_times=pre,
        eval_horizon_mode='clinical_1y5y',
        eval_times_resolved=True,
        eval_horizon_notes=notes,
    )
    assert resolve_calls['n'] == 0
    assert list(obj.eval_times) == pre
    assert obj._eval_horizon_notes == notes


def test_search_still_resolves_without_flag(tmp_path, monkeypatch):
    import search_survival as mod
    import survival_metrics as sm

    resolve_calls = {'n': 0}

    def _counting_resolve(*args, **kwargs):
        resolve_calls['n'] += 1
        return np.array([100.0, 200.0]), ['clipped']

    monkeypatch.setattr(mod, 'load_dataframe_from_output_dir', lambda *_a, **_k: None)
    monkeypatch.setattr(sm, 'log_survival_metrics_environment', lambda: None)
    monkeypatch.setattr(sm, 'resolve_eval_times_for_mode_with_notes', _counting_resolve)
    monkeypatch.setattr(sm, 'log_survival_cohort_eval_context', lambda *a, **k: None)

    df = _tiny_df()

    def _fake_split(self):
        self.X_train = df[['x1']].iloc[:14].copy()
        self.X_test = df[['x1']].iloc[14:].copy()
        self.duration_train = df['time'].iloc[:14].copy()
        self.event_train = df['event'].iloc[:14].copy()
        self.duration_test = df['time'].iloc[14:].copy()
        self.event_test = df['event'].iloc[14:].copy()
        # Early events in both splits, so no horizon precedes the first event.
        self.duration_train.iloc[0], self.event_train.iloc[0] = 60.0, 1
        self.duration_test.iloc[0], self.event_test.iloc[0] = 60.0, 1
        self.y_train = pd.DataFrame({
            'duration': self.duration_train.values,
            'event': self.event_train.values,
        })
        self.y_test = pd.DataFrame({
            'duration': self.duration_test.values,
            'event': self.event_test.values,
        })
        self.split_event_summary = {
            'n_train': 14, 'n_test': 6,
            'events_train': 7, 'events_test': 3,
            'censoring_pct_train': 50.0, 'censoring_pct_test': 50.0,
        }

    monkeypatch.setattr(mod.SearchMethodSurvival, 'split_data', _fake_split)
    monkeypatch.setattr(mod.SearchMethodSurvival, '_load_external', lambda self: None)
    monkeypatch.setattr(mod.SearchMethodSurvival, 'search_algorithm', lambda self: None)

    obj = mod.SearchMethodSurvival(
        output_folder=str(tmp_path),
        imputation_methods=[('Simple', 'mean', {})],
        scaling_methods=[('MinMax', {})],
        feature_selection_algorithms=[('SelectKBest', {'n_features': 1})],
        survival_models_to_use={'Kaplan-Meier': {}},
        duration_column='time',
        event_column='event',
        prepared_data=df,
        skip_prepared_validation=True,
        eval_times=[365.0, 730.0],
        eval_horizon_mode='clinical_1y5y',
    )
    assert resolve_calls['n'] == 1
    assert list(obj.eval_times) == [100.0, 200.0]
    assert obj._eval_horizon_notes == ['clipped']
