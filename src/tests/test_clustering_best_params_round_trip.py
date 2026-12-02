# -*- coding: utf-8 -*-
"""Clustering best parameters survive Final_Results.csv: preprocessing values keep
their step prefix and never overwrite model hyperparameters."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'clustering'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from clustering.clustering_results_format import (  # noqa: E402
    clustering_params_from_result_row,
    format_best_parameters,
    parse_best_parameters_string,
)
from clustering.clustering_visualization import _fixed_kwargs_for_model  # noqa: E402

BEST = {
    'imputation_method__n_neighbors': 7,
    'imputation_method__max_iter': 5,
    'clustering_model__n_neighbors': 20,
    'clustering_model__gamma': 0.123456789012,
    'clustering_model__affinity': 'nearest_neighbors',
}


def test_round_trip_keeps_model_values():
    params = parse_best_parameters_string(format_best_parameters(BEST))
    assert params['n_neighbors'] == params['clustering_model__n_neighbors'] == 20
    assert params['imputation_method__n_neighbors'] == 7
    assert 'max_iter' not in params  # imputer max_iter is not a model parameter
    assert abs(params['gamma'] - 0.123456789012) < 1e-12
    refit = _fixed_kwargs_for_model('Spectral Clustering', params)
    assert refit['n_neighbors'] == 20 and refit['affinity'] == 'nearest_neighbors'


def test_dict_path_matches_string_path():
    from_dict = clustering_params_from_result_row({'best_params': BEST})
    from_text = clustering_params_from_result_row({'Best parameters': format_best_parameters(BEST)})
    assert from_dict == from_text


def test_old_unprefixed_strings_still_parse():
    params = parse_best_parameters_string('eps=0.5; min_samples=5')
    assert params == {'eps': 0.5, 'clustering_model__eps': 0.5, 'min_samples': 5, 'clustering_model__min_samples': 5}


def test_none_and_same_short_name_round_trip():
    # Model and imputer max_iter stay separate; None comes back as None.
    from clustering_results_format import format_best_parameters, parse_best_parameters_string

    text = format_best_parameters({
        'clustering_model__min_samples': None,
        'clustering_model__max_iter': 300,
        'imputation_method__max_iter': 10,
    })
    parsed = parse_best_parameters_string(text)
    assert parsed['clustering_model__min_samples'] is None
    assert parsed['clustering_model__max_iter'] == 300
    assert parsed['imputation_method__max_iter'] == 10
