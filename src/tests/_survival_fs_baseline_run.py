# -*- coding: utf-8 -*-
"""
Baseline: Survival feature selection only.

Read-only: imports FeatureSelector; does not modify Classification/Regression/Clustering.
Records selected features, post-FS Cox C-index, and silent-fallback oddities.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

_CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _CODE)
sys.path.insert(0, os.path.join(_CODE, 'survival_analysis'))

from sksurv.datasets import load_breast_cancer, load_whas500  # noqa: E402
from sksurv.linear_model import CoxPHSurvivalAnalysis  # noqa: E402
from sksurv.metrics import concordance_index_censored  # noqa: E402
from sksurv.util import Surv  # noqa: E402

from shared.pipeline.feature_selector import FeatureSelector  # noqa: E402
from survival_estimator import build_survival_y_frame  # noqa: E402

RNG = 42
warnings.filterwarnings('ignore')


def y_to_frame(y_struct):
    names = y_struct.dtype.names
    event = np.asarray(y_struct[names[0]], dtype=bool)
    time = np.asarray(y_struct[names[1]], dtype=float)
    yf = build_survival_y_frame(pd.Series(time), pd.Series(event.astype(int)))
    return yf, event, time


def make_sparse_from_whas(event_rate=0.08, seed=0):
    X, y = load_whas500()
    X = X.select_dtypes(include=[np.number]).copy()
    yf, event, time = y_to_frame(y)
    rng = np.random.RandomState(seed)
    event_idx = np.where(event)[0]
    n = len(event)
    target_events = max(5, int(round(event_rate * n)))
    keep_events = rng.choice(event_idx, size=min(target_events, len(event_idx)), replace=False)
    new_event = event.copy()
    drop = np.setdiff1d(event_idx, keep_events)
    new_event[drop] = False
    yf = build_survival_y_frame(pd.Series(time), pd.Series(new_event.astype(int)))
    return X, yf, float(new_event.mean()), 'whas500_sparse_events'


def load_named(name):
    if name == 'breast_cancer':
        X, y = load_breast_cancer()
        X = pd.get_dummies(X, drop_first=True)
        X = X.select_dtypes(include=[np.number]).astype(float)
        yf, event, _time = y_to_frame(y)
        return X, yf, float(event.mean()), name
    if name == 'whas500':
        X, y = load_whas500()
        X = X.select_dtypes(include=[np.number]).astype(float)
        yf, event, _time = y_to_frame(y)
        return X, yf, float(event.mean()), name
    if name == 'whas500_sparse':
        return make_sparse_from_whas(0.08, seed=RNG)
    raise ValueError(name)


def cox_cindex(X, yf):
    event = yf['event'].astype(bool).values
    time = yf['duration'].astype(float).values
    if X.shape[1] == 0:
        return None, 'no_features'
    Xn = np.asarray(X, dtype=float)
    ok = np.isfinite(Xn).all(axis=0)
    Xn = Xn[:, ok]
    if Xn.shape[1] == 0:
        return None, 'no_finite_features'
    std = Xn.std(axis=0)
    Xn = Xn[:, std > 0]
    if Xn.shape[1] == 0:
        return None, 'all_constant'
    try:
        model = CoxPHSurvivalAnalysis(alpha=0.1)
        model.fit(Xn, Surv.from_arrays(event, time))
        risk = model.predict(Xn)
        c = float(concordance_index_censored(event, time, risk)[0])
        return c, 'ok'
    except Exception as exc:
        return None, f'cox_fit_error:{type(exc).__name__}:{exc}'


def selected_names(fs, X):
    try:
        mask = fs.selector.get_support()
        cols = list(X.columns)
        return [c for c, keep in zip(cols, mask) if keep]
    except Exception:
        idx = fs.selector.get_support(indices=True)
        return [list(X.columns)[i] for i in idx]


def run_method(method, X, yf, k):
    t0 = time.time()
    row = {
        'method': method,
        'n_features_request': k,
        'n_rows': len(X),
        'n_cols_in': int(X.shape[1]),
        'selected': [],
        'n_selected': None,
        'cox_cindex_on_selected': None,
        'cox_status': None,
        'elapsed_s': None,
        'error': None,
        'oddities': [],
    }
    try:
        fs = FeatureSelector(method=method, n_features=k, task_type='survival')
        fs.fit(X, yf)
        names = selected_names(fs, X)
        row['selected'] = names
        row['n_selected'] = len(names)
        Xs = X[names] if names and all(n in X.columns for n in names) else fs.transform(X)
        if not isinstance(Xs, pd.DataFrame):
            Xs = pd.DataFrame(Xs)
        c_idx, status = cox_cindex(Xs, yf)
        row['cox_cindex_on_selected'] = c_idx
        row['cox_status'] = status
        if method == 'Lasso' and hasattr(fs.selector, 'chosen_alpha_'):
            alpha = fs.selector.chosen_alpha_
            row['chosen_alpha'] = float(alpha) if alpha is not None else None
        if method == 'Select K Best' and hasattr(fs.selector, 'scores_'):
            scores = np.asarray(fs.selector.scores_, dtype=float)
            n_neg_inf = int(np.sum(np.isneginf(scores)))
            row['skb_n_neg_inf_scores'] = n_neg_inf
            row['skb_n_scores'] = int(len(scores))
            if n_neg_inf:
                row['oddities'].append(
                    f'SelectKBest:{n_neg_inf}/{len(scores)} features scored -inf '
                    '(silent weak/fail)'
                )
            if n_neg_inf == len(scores):
                row['oddities'].append('ALL features -inf')
        if row['n_selected'] == 0:
            row['oddities'].append('empty_selection')
        if row['n_selected'] is not None and row['n_selected'] < k:
            row['oddities'].append(f'kept_fewer_than_k ({row["n_selected"]}<{k})')
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
        row['oddities'].append('exception')
    row['elapsed_s'] = round(time.time() - t0, 3)
    return row


def main():
    datasets = ['whas500_sparse', 'breast_cancer', 'whas500']
    methods = ['Select K Best', 'Lasso', 'Sequential Forward Selection']
    k_map = {'whas500_sparse': 5, 'breast_cancer': 5, 'whas500': 5}

    report = {
        'phase': 0,
        'purpose': (
            'Baseline before fixing silent FS fallbacks (Survival only). '
            'No Classification/Regression/Clustering code touched.'
        ),
        'seed': RNG,
        'datasets': {},
        'runs': [],
    }

    for dname in datasets:
        X, yf, event_rate, label = load_named(dname)
        mask = np.isfinite(yf['duration'].values)
        X = X.loc[mask].reset_index(drop=True)
        yf = yf.loc[mask].reset_index(drop=True)
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median(numeric_only=True))

        report['datasets'][label] = {
            'n_rows': int(len(X)),
            'n_features': int(X.shape[1]),
            'event_rate': round(float(event_rate), 4),
            'n_events': int(yf['event'].sum()),
            'role': (
                'sparse_events' if event_rate < 0.15
                else ('moderate_low' if event_rate < 0.35 else 'normal')
            ),
        }

        for method in methods:
            k_use = 3 if (method == 'Sequential Forward Selection' and X.shape[1] > 30) else k_map[dname]
            print(f'Running {label} | {method} | k={k_use} ...', flush=True)
            row = run_method(method, X, yf, k_use)
            row['dataset'] = label
            row['event_rate'] = round(float(event_rate), 4)
            report['runs'].append(row)
            summary = {
                kk: row[kk]
                for kk in (
                    'n_selected',
                    'cox_cindex_on_selected',
                    'cox_status',
                    'error',
                    'oddities',
                    'elapsed_s',
                    'skb_n_neg_inf_scores',
                    'chosen_alpha',
                )
                if kk in row
            }
            print('  ->', summary, flush=True)

    out = os.path.join(os.path.dirname(__file__), '_survival_fs_baseline.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    print('WROTE', out)
    print(json.dumps(report['datasets'], indent=2))


if __name__ == '__main__':
    main()
