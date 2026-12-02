# -*- coding: utf-8 -*-
"""Plot Analyzer uses only the requested split's SHAP values; an unprepared split
gets no rankings instead of another split's values."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.interpretability.interpretability_session import Interpret  # noqa: E402
from shared.interpretability.interpretability_plot_analyzer import extract_interpretability_analysis_context  # noqa: E402


def _interpret():
    obj = Interpret.__new__(Interpret)
    test_vals = np.tile([[0.5, 0.1, 0.01]], (30, 1))
    obj.X_train = pd.DataFrame(np.ones((70, 3)), columns=['a', 'b', 'c'])
    obj.X_test = pd.DataFrame(np.ones((30, 3)), columns=['a', 'b', 'c'])
    obj.shap_values_by_split = {'test': test_vals}
    obj.shap_values = test_vals
    obj.explain_split = 'test'
    obj.feature_names = ['a', 'b', 'c']
    return obj


def test_prepared_split_ranked():
    ctx = extract_interpretability_analysis_context(
        _interpret(), plot_id='shap_bar', method='SHAP', explain_split='test',
    )
    assert ctx['top_features'][0] == 'a'
    assert ctx['n_samples'] == 30


def test_unprepared_split_not_filled_from_other_split():
    ctx = extract_interpretability_analysis_context(
        _interpret(), plot_id='shap_bar', method='SHAP', explain_split='train',
    )
    assert 'feature_rankings' not in ctx
    assert ctx.get('n_samples') != 30
