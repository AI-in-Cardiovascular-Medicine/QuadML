# -*- coding: utf-8 -*-
"""Search can use in-memory prepared / external frames instead of reloading CSVs."""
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

from survival_validation import SurvivalColumnRoles  # noqa: E402


def _tiny_df(n: int = 12) -> pd.DataFrame:
    rng = np.random.RandomState(1)
    return pd.DataFrame({
        'time': rng.uniform(20.0, 400.0, size=n),
        'event': rng.binomial(1, 0.55, size=n),
        'x1': rng.normal(size=n),
    })


def test_search_init_uses_prepared_data_without_disk_reload(tmp_path, monkeypatch):
    import search_survival as mod
    import survival_metrics as sm

    disk_calls = {'n': 0}

    def _disk_load(_output_dir):
        disk_calls['n'] += 1
        return None

    monkeypatch.setattr(mod, 'load_dataframe_from_output_dir', _disk_load)
    monkeypatch.setattr(sm, 'log_survival_metrics_environment', lambda: None)
    monkeypatch.setattr(
        sm,
        'resolve_eval_times_for_mode_with_notes',
        lambda *a, **k: ([365.0], []),
    )
    monkeypatch.setattr(sm, 'log_survival_cohort_eval_context', lambda *a, **k: None)

    df = _tiny_df()

    def _fake_split(self):
        self.X_train = df[['x1']].iloc[:8].copy()
        self.X_test = df[['x1']].iloc[8:].copy()
        self.duration_train = df['time'].iloc[:8].copy()
        self.event_train = df['event'].iloc[:8].copy()
        self.duration_test = df['time'].iloc[8:].copy()
        self.event_test = df['event'].iloc[8:].copy()
        self.y_train = pd.DataFrame({
            'duration': self.duration_train.values,
            'event': self.event_train.values,
        })
        self.y_test = pd.DataFrame({
            'duration': self.duration_test.values,
            'event': self.event_test.values,
        })
        self.split_event_summary = {
            'n_train': 8, 'n_test': 4,
            'events_train': 4, 'events_test': 2,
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
        n_jobs_outer=1,
        n_jobs_inner=1,
    )
    assert disk_calls['n'] == 0
    assert len(obj.prepared_data) == 12


def test_load_external_prefers_in_memory_frame(tmp_path, monkeypatch):
    import search_survival as mod

    df_ext = _tiny_df(15)
    read_calls = {'n': 0}
    original_read = pd.read_csv

    def _counting_read(*args, **kwargs):
        read_calls['n'] += 1
        return original_read(*args, **kwargs)

    monkeypatch.setattr(pd, 'read_csv', _counting_read)

    search = mod.SearchMethodSurvival.__new__(mod.SearchMethodSurvival)
    search.external_path = str(tmp_path / 'ext.csv')
    search._provided_external_data = df_ext
    search.output_folder = str(tmp_path)
    search.duration_column = 'time'
    search.event_column = 'event'
    search.roles = SurvivalColumnRoles('time', 'event', event_positive=1)
    search.skip_prepared_validation = True
    search.X_external = None
    search.y_external = None
    search.duration_external = None
    search.event_external = None
    search.sample_id_external = None

    monkeypatch.setattr(
        mod,
        'build_survival_frame',
        lambda df, roles, feature_columns=None, *, validate=True: (
            df[['x1']].copy(),
            df['time'].astype(float),
            df['event'].astype(int),
            ['x1'],
        ),
    )
    monkeypatch.setattr(
        mod,
        'build_survival_y_frame',
        lambda d, e: pd.DataFrame({'duration': d, 'event': e}),
    )

    search._load_external()
    assert read_calls['n'] == 0
    assert search.X_external is not None
    assert len(search.X_external) == 15


def test_load_external_reads_disk_when_no_in_memory_frame(tmp_path, monkeypatch):
    import search_survival as mod

    df_ext = _tiny_df(10)
    path = tmp_path / 'ext.csv'
    df_ext.to_csv(path, index=False)

    search = mod.SearchMethodSurvival.__new__(mod.SearchMethodSurvival)
    search.external_path = str(path)
    search._provided_external_data = None
    search.output_folder = str(tmp_path)
    search.duration_column = 'time'
    search.event_column = 'event'
    search.roles = SurvivalColumnRoles('time', 'event', event_positive=1)
    search.skip_prepared_validation = True
    search.X_external = None
    search.y_external = None
    search.duration_external = None
    search.event_external = None
    search.sample_id_external = None

    monkeypatch.setattr(
        mod,
        'build_survival_frame',
        lambda df, roles, feature_columns=None, *, validate=True: (
            df[['x1']].copy(),
            df['time'].astype(float),
            df['event'].astype(int),
            ['x1'],
        ),
    )
    monkeypatch.setattr(
        mod,
        'build_survival_y_frame',
        lambda d, e: pd.DataFrame({'duration': d, 'event': e}),
    )

    search._load_external()
    assert search.X_external is not None
    assert len(search.X_external) == 10
