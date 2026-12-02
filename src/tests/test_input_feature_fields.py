# -*- coding: utf-8 -*-
"""The run config records how many encoded features enter every pipeline."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.results.run_config_report import input_feature_fields  # noqa: E402


def test_input_feature_count_from_training_matrix():
    search = SimpleNamespace(X_train=pd.DataFrame({'a': [1], 'b': [2], 'c': [3]}))
    fields = input_feature_fields(search)
    assert fields['n_input_features'] == 3
    assert 'Selected Features' in fields['n_input_features_note']


def test_missing_training_matrix_gives_none():
    assert input_feature_fields(SimpleNamespace())['n_input_features'] is None
