# -*- coding: utf-8 -*-
"""Interpretability Analyze context uses the explained split's rows and SHAP values,
so n and local feature values match the plotted explanation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.interpretability.interpretability_plot_analyzer import extract_interpretability_analysis_context  # noqa: E402


class _Interp:
    def __init__(self):
        self.X_train = pd.DataFrame({'a': [10.0, 20.0, 30.0, 40.0], 'b': [1.0, 2.0, 3.0, 4.0]})
        self.X_test = pd.DataFrame({'a': [-1.0, -2.0], 'b': [-3.0, -4.0]})
        self.feature_names = ['a', 'b']
        self.shap_values_by_split = {
            'train': np.array([[0.5, 0.1], [0.4, 0.1], [0.3, 0.2], [0.9, 0.1]]),
            'test': np.array([[0.2, 0.1], [0.1, 0.3]]),
        }
        self.shap_values = self.shap_values_by_split['test']

    def _X_for_explain_split(self, split=None):
        return self.X_train if split == 'train' else self.X_test

    def get_shap_values_for_split(self, split=None):
        return self.shap_values_by_split.get(split or 'test')


def test_train_explanation_uses_train_rows():
    ctx = extract_interpretability_analysis_context(_Interp(), explain_split='train', instance_index=3)
    assert ctx['n_samples'] == 4
    top = ctx['local_contributions'][0]
    assert top['name'] == 'a' and top['value'] == 0.9
    assert top['feature_value'] == 40.0


def test_shape_mismatch_drops_feature_values():
    obj = _Interp()
    obj.shap_values_by_split['train'] = obj.shap_values_by_split['train'][:3]  # e.g. subsampled
    ctx = extract_interpretability_analysis_context(obj, explain_split='train', instance_index=0)
    assert ctx['n_samples'] == 3
    assert all('feature_value' not in item for item in ctx['local_contributions'])
