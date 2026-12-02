# -*- coding: utf-8 -*-
"""Clustering benchmark auto-detect is name-only and not mid-name tokens."""
from __future__ import annotations

import os
import sys

import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.data_clean import (  # noqa: E402
    score_column_as_clustering_benchmark_name,
    suggest_clustering_benchmark_column,
    suggest_target_column_name,
)


def test_sex_covariate_not_auto_selected_as_clustering_benchmark():
    df = pd.DataFrame({
        'age': [20, 30, 40, 50],
        'sex': ['M', 'F', 'M', 'F'],
        'bmi': [22.0, 25.0, 28.0, 24.0],
    })
    # Classification heuristics would pick the binary column.
    assert suggest_target_column_name(df, mode='classification') == 'sex'
    assert suggest_clustering_benchmark_column(df) is None


def test_explicit_class_column_is_suggested():
    df = pd.DataFrame({
        'age': [20, 30, 40, 50],
        'sex': ['M', 'F', 'M', 'F'],
        'class': ['a', 'b', 'a', 'b'],
    })
    assert suggest_clustering_benchmark_column(df) == 'class'


def test_compound_label_token_is_suggested():
    df = pd.DataFrame({
        'feat': [1, 2, 3, 4],
        'true_label': ['x', 'y', 'x', 'y'],
    })
    assert suggest_clustering_benchmark_column(df) == 'true_label'


def test_group_covariate_names_are_not_auto_selected():
    """BloodGroup / treatment_group / age_group must stay as features."""
    for name in ('BloodGroup', 'treatment_group', 'age_group', 'group_id'):
        df = pd.DataFrame({
            'age': [20, 30, 40, 50],
            name: ['a', 'b', 'a', 'b'],
            'bmi': [22.0, 25.0, 28.0, 24.0],
        })
        assert score_column_as_clustering_benchmark_name(name) < 12
        assert suggest_clustering_benchmark_column(df) is None


def test_class_size_covariate_is_not_auto_selected():
    df = pd.DataFrame({
        'feat': [1, 2, 3, 4],
        'class_size': [10, 12, 11, 13],
    })
    assert suggest_clustering_benchmark_column(df) is None


def test_exact_group_header_still_suggested():
    df = pd.DataFrame({
        'age': [20, 30, 40, 50],
        'group': ['a', 'b', 'a', 'b'],
    })
    assert suggest_clustering_benchmark_column(df) == 'group'
