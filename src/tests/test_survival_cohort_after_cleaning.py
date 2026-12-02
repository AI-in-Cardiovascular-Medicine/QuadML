# -*- coding: utf-8 -*-
"""Survival split summary, outcome cache and censoring timelines describe the
training cohort (outlier cleaning runs inside CV and leaves it whole); horizons
re-clipped to the training follow-up."""
import tempfile
from importlib import import_module
from unittest import mock

import numpy as np
import pandas as pd

search_survival = import_module('survival_analysis.search_survival')
SearchMethodSurvival = search_survival.SearchMethodSurvival
SurvivalPlots = search_survival.SurvivalPlots


def _frame(n, seed):
    rng = np.random.RandomState(seed)
    return pd.DataFrame(rng.randn(n, 3), columns=['f0', 'f1', 'f2'])


def _search(folder):
    rng = np.random.RandomState(0)
    X_train, X_test = _frame(160, 0), _frame(40, 1)
    X_train.iloc[:4] = 30.0
    search = SearchMethodSurvival.__new__(SearchMethodSurvival)
    search.X_train, search.X_test, search.X_external = X_train, X_test, None
    search.duration_train = pd.Series(rng.uniform(1, 300, 160), index=X_train.index)
    search.event_train = pd.Series(rng.randint(0, 2, 160), index=X_train.index)
    search.duration_test = pd.Series(rng.uniform(1, 300, 40), index=X_test.index)
    search.event_test = pd.Series(rng.randint(0, 2, 40), index=X_test.index)
    search.sample_id_train = search.sample_id_test = None
    search.output_folder = folder
    search.cleaning_feature_level_method = 'None'
    search.cleaning_run_kwargs = {'sample_level_method': 'Isolation Forest', 'contamination': 0.05}
    search.split_event_summary = search_survival.survival_split_event_summary(
        search.event_train, search.event_test,
    )
    return search


def test_in_cv_cleaning_keeps_training_cohort_whole():
    # Outlier cleaning is fitted inside each CV fold, so the training partition
    # (and its summary, outcome cache and timelines) keeps every row.
    with tempfile.TemporaryDirectory() as folder:
        search = _search(folder)
        search.run_outlier_cleaning()
        n_train = len(search.X_train)
        assert n_train == 160
        written = {}
        with mock.patch.object(
            SearchMethodSurvival, '_write_shared_censoring_timeline_train',
            lambda self: written.__setitem__('train', len(self.duration_train)),
        ), mock.patch.object(
            SearchMethodSurvival, '_write_shared_censoring_timeline_test',
            lambda self: written.__setitem__('test', len(self.duration_test)),
        ):
            search._write_cohort_outputs()
        cache = SurvivalPlots.load_outcome_cache(folder)
    summary = search.split_event_summary
    assert summary['n_train'] == n_train
    assert summary['events_train'] == int(search.event_train.sum())
    assert summary['n_test'] == 40
    assert len(cache['duration_train']) == n_train
    assert written == {'train': n_train, 'test': 40}


def test_pre_resolved_horizons_reclipped_to_cleaned_followup():
    search = SearchMethodSurvival.__new__(SearchMethodSurvival)
    search.duration_train = pd.Series([10.0, 50.0, 150.0, 250.0])
    search.eval_times = [30.0, 100.0, 200.0, 280.0]
    search._eval_horizon_notes = []
    search._reclip_eval_times_to_train_followup()
    assert search.eval_times == [30.0, 100.0, 200.0]
    assert any('Re-clipped' in note for note in search._eval_horizon_notes)


def test_survival_sample_ids_indexed_like_split_rows():
    from types import SimpleNamespace

    from shared.data import sample_id as sid

    X = _frame(10, 2)
    X.index = X.index + 100
    ids = pd.Series([f'P{i}' for i in X.index], index=X.index)
    obj = SimpleNamespace(output_folder=None, prepared_data=X)
    train_idx, test_idx = [0, 2, 4, 6, 8, 9], [1, 3, 5, 7]
    with mock.patch.object(sid, 'load_sample_id_series_for_prepared_data', return_value=ids):
        sid.assign_sample_id_survival_split(obj, X, train_idx, test_idx)
    X_train = X.iloc[train_idx]
    assert obj.sample_id_train.index.equals(X_train.index)
    kept = X_train.index[[0, 2, 5]]
    assert list(obj.sample_id_train.loc[kept]) == [f'P{i}' for i in kept]
    assert obj.sample_id_test.index.equals(X.iloc[test_idx].index)


def test_run_config_records_horizon_rule_and_notes():
    from types import SimpleNamespace

    search = SimpleNamespace(
        imputation_methods=[], scaling_methods=[], feature_selection_algorithms=[],
        survival_models_to_use={}, method='Random Search', output_folder=None,
        train_pct=80, test_pct=20, cv_splits=5, cv_method='Stratified K Fold',
        cleaning_method='None', eval_times=[100.0, 200.0],
        _eval_horizon_mode='auto',
        _eval_horizon_notes=['Re-clipped to the training follow-up after cleaning: x'],
    )
    payload = search_survival.build_survival_run_config(search)
    assert payload['eval_times'] == [100.0, 200.0]
    assert payload['eval_horizon_mode'] == 'auto'
    assert payload['eval_horizon_notes'][0].startswith('Re-clipped')


def test_run_config_records_duration_unit():
    from types import SimpleNamespace

    search = SimpleNamespace(
        imputation_methods=[], scaling_methods=[], feature_selection_algorithms=[],
        survival_models_to_use={}, method='Random Search', output_folder=None,
        train_pct=80, test_pct=20, cv_splits=5, cv_method='Stratified K Fold',
        cleaning_method='None', eval_times=[],
        roles=SimpleNamespace(duration_unit='months'),
        duration_unit_requested='auto', duration_unit_source='column name',
    )
    unit = search_survival.build_survival_run_config(search)['duration_unit']
    assert unit == {
        'requested': 'auto', 'resolved': 'months', 'source': 'column name',
        'days_per_unit': 365.25 / 12.0,
    }
