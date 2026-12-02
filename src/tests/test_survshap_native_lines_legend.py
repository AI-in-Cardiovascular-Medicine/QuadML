# -*- coding: utf-8 -*-
"""SurvSHAP Time-dependent SHAP(t) legend shows feature = value for the instance."""
from __future__ import annotations

import os
import sys

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURV_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _p in (_CODE_DIR, _SURV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_survshap_line_legend_includes_feature_value():
    from survival_interpretability import (
        _format_survshap_feature_value,
        _survshap_line_legend_label,
    )

    assert _format_survshap_feature_value(0.5) == '0.5'
    assert _format_survshap_feature_value(2.0) == '2'
    assert _format_survshap_feature_value(3) == '3'

    row = pd.Series({'fac_study': 0.5, 'num_age': 61.0, 'fac_histol': 1})
    assert _survshap_line_legend_label('fac_study', row) == 'fac_study = 0.5'
    assert _survshap_line_legend_label('num_age', row) == 'num_age = 61'
    assert _survshap_line_legend_label('missing_feat', row) == 'missing_feat'
    assert _survshap_line_legend_label('fac_study', None) == 'fac_study'
