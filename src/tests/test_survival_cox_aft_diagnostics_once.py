# -*- coding: utf-8 -*-
"""Cox/AFT diagnostics extract fitter and train frame once per combo."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_prepare_cox_diagnostics_single_extract_and_frame(monkeypatch):
    import survival_metrics as sm

    extract_calls = {'n': 0}
    frame_calls = {'n': 0}
    fake_cph = object()
    fake_df = pd.DataFrame({'duration': [1.0], 'event': [1], 'x': [0.5]})

    def _extract(_pipe):
        extract_calls['n'] += 1
        return fake_cph

    def _frame(_pipe, _X, _y):
        frame_calls['n'] += 1
        return fake_df

    monkeypatch.setattr(sm, 'extract_cox_ph_fitter', _extract)
    monkeypatch.setattr(sm, 'build_survival_training_frame', _frame)
    monkeypatch.setattr(
        sm,
        'compute_cox_ph_fit_metrics',
        lambda cph, train_df: {'Cox AIC (partial)': 1.23},
    )

    X = pd.DataFrame({'a': [1.0]})
    y = pd.DataFrame({'duration': [10.0], 'event': [1]})
    diag = sm.prepare_cox_ph_diagnostics(object(), X, y)

    assert extract_calls['n'] == 1
    assert frame_calls['n'] == 1
    assert diag['fitter'] is fake_cph
    assert diag['train_df'] is fake_df
    assert diag['fit_metrics']['Cox AIC (partial)'] == 1.23


def test_prepare_aft_diagnostics_optional_train_frame(monkeypatch):
    import survival_metrics as sm

    extract_calls = {'n': 0}
    frame_calls = {'n': 0}
    fake_aft = object()

    def _extract(_pipe, _name):
        extract_calls['n'] += 1
        return fake_aft

    def _frame(_pipe, _X, _y):
        frame_calls['n'] += 1
        return pd.DataFrame({'duration': [1.0], 'event': [1]})

    monkeypatch.setattr(sm, 'extract_aft_fitter', _extract)
    monkeypatch.setattr(sm, 'build_survival_training_frame', _frame)
    monkeypatch.setattr(
        sm,
        'compute_aft_fit_metrics',
        lambda aft, name: {f'{name} AIC': 9.0},
    )

    X = pd.DataFrame({'a': [1.0]})
    y = pd.DataFrame({'duration': [10.0], 'event': [1]})

    no_frame = sm.prepare_aft_diagnostics(
        object(), X, y, 'Weibull AFT', need_train_frame=False,
    )
    assert extract_calls['n'] == 1
    assert frame_calls['n'] == 0
    assert no_frame['train_df'] is None
    assert no_frame['fit_metrics']['Weibull AFT AIC'] == 9.0

    with_frame = sm.prepare_aft_diagnostics(
        object(), X, y, 'Weibull AFT', need_train_frame=True,
    )
    assert extract_calls['n'] == 2
    assert frame_calls['n'] == 1
    assert with_frame['train_df'] is not None


def test_save_cox_json_reuses_cph(tmp_path, monkeypatch):
    import survival_model_export as sme
    import survival_metrics as sm

    extract_calls = {'n': 0}

    def _extract(_pipe):
        extract_calls['n'] += 1
        return object()

    monkeypatch.setattr(sm, 'extract_cox_ph_fitter', _extract)
    monkeypatch.setattr(
        sm,
        'build_cox_coefficients_payload',
        lambda cph, **kw: {'coefficients': [], 'storage_id': kw['storage_id']},
    )

    cph = object()
    path = sme.save_cox_coefficients_json(
        str(tmp_path),
        'sid',
        object(),
        'SelectKBest',
        'MinMax',
        'mean',
        cph=cph,
    )
    assert path and os.path.isfile(path)
    assert extract_calls['n'] == 0


def test_generate_aft_plots_reuses_bundle(monkeypatch):
    from survival_plots import SurvivalPlots

    import survival_metrics as sm

    extract_calls = {'n': 0}
    frame_calls = {'n': 0}

    monkeypatch.setattr(
        sm,
        'extract_aft_fitter',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('extract')),
    )
    monkeypatch.setattr(
        sm,
        'build_survival_training_frame',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('frame')),
    )

    plots = SurvivalPlots()
    monkeypatch.setattr(plots, 'plot_aft_qq', lambda *a, **k: None)
    monkeypatch.setattr(plots, 'plot_aft_probability_pp', lambda *a, **k: None)
    monkeypatch.setattr(plots, 'plot_aft_accelerated_timeline', lambda *a, **k: None)

    aft = object()
    train_df = pd.DataFrame({'duration': [1.0], 'event': [1], 'x': [0.2]})
    saved = plots.generate_aft_diagnostic_plots(
        None,
        pd.DataFrame({'a': [1.0]}),
        pd.DataFrame({'duration': [1.0], 'event': [1]}),
        'Weibull AFT',
        '.',
        should_generate=lambda _n: False,
        aft=aft,
        train_df=train_df,
    )
    assert saved == []
    assert extract_calls['n'] == 0
    assert frame_calls['n'] == 0
