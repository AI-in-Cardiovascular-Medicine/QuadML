# -*- coding: utf-8 -*-
"""An external file without the outcome column keeps all features and has no
outcome; no feature is taken as the target."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.interpretability.interpretability_session import DataLoader  # noqa: E402


def _write(tmp_path, with_outcome):
    rng = np.random.RandomState(0)
    train = pd.DataFrame({'age': rng.normal(60, 9, 30), 'crp': rng.uniform(1, 9, 30), 'target': [0, 1] * 15})
    train.to_csv(tmp_path / 'train.csv', index=False)
    ext = train.drop(columns=[] if with_outcome else ['target']).head(10)
    ext.to_csv(tmp_path / 'ext.csv', index=False)
    loader = DataLoader(str(tmp_path / 'train.csv'), '', external_path=str(tmp_path / 'ext.csv'), preferred_target='target')
    loader.load()
    return loader


def test_unlabelled_external_keeps_all_features(tmp_path):
    loader = _write(tmp_path, with_outcome=False)
    assert loader.y_external is None
    assert list(loader.X_external.columns) == ['age', 'crp']
    assert loader.X_external['crp'].notna().all()


def test_labelled_external_unchanged(tmp_path):
    loader = _write(tmp_path, with_outcome=True)
    assert loader.y_external.tolist() == [0, 1] * 5
    assert list(loader.X_external.columns) == ['age', 'crp']


def test_unlabelled_export_drops_prediction_columns(tmp_path):
    rng = np.random.RandomState(1)
    train = pd.DataFrame({'age': rng.normal(60, 9, 20), 'crp': rng.uniform(1, 9, 20), 'target': [0, 1] * 10})
    train.to_csv(tmp_path / 'train.csv', index=False)
    ext = train.drop(columns=['target']).head(6).assign(prediction=[0, 1] * 3)
    ext.to_csv(tmp_path / 'ext.csv', index=False)
    loader = DataLoader(str(tmp_path / 'train.csv'), '', external_path=str(tmp_path / 'ext.csv'), preferred_target='target')
    loader.load()
    assert loader.y_external is None
    assert list(loader.X_external.columns) == ['age', 'crp']
