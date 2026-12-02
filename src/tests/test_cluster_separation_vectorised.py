# -*- coding: utf-8 -*-
"""Vectorised eta-squared ranking gives the same scores as the per-column loop,
including NaNs, noise labels, constant and near-empty columns."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from clustering_visualization import _cluster_separation_scores  # noqa: E402


def _loop(df, labels):
    lab = pd.Series(np.asarray(labels), index=df.index)
    keep = (lab >= 0).to_numpy()
    sub, lab = df.loc[keep], lab.loc[keep]
    out = {}
    for col in sub.columns:
        v = sub[col][sub[col].notna()]
        g = lab[sub[col].notna()]
        if len(v) < 2:
            out[col] = 0.0
            continue
        total = float(((v - v.mean()) ** 2).sum())
        if total <= 0:
            out[col] = 0.0
            continue
        st = v.groupby(g).agg(['mean', 'count'])
        out[col] = float((st['count'] * (st['mean'] - v.mean()) ** 2).sum()) / total
    return pd.Series(out, dtype=float)


def test_matches_loop():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(120, 6)), columns=list('abcdef'))
    labels = rng.integers(-1, 3, 120)  # includes noise (-1)
    df.loc[rng.random(120) < 0.2, 'b'] = np.nan
    df['c'] = 5.0  # constant
    df.loc[df.index[1:], 'd'] = np.nan  # one value left
    df['e'] = df['e'] + labels * 3  # separates clusters
    new = _cluster_separation_scores(df, labels)
    old = _loop(df, labels)
    assert list(new.index) == list(df.columns)
    assert np.allclose(new.to_numpy(), old.reindex(new.index).to_numpy())
    assert new.idxmax() == 'e'
