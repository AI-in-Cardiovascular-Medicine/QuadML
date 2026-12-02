# -*- coding: utf-8 -*-
"""Adaptive Search Profile uses search_algorithm_choice (not search_method)."""
from __future__ import annotations

import os
import sys

from scipy.stats import loguniform, uniform

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    DEFAULT_RANDOM_SEARCH_N_ITER,
    SEARCH_METHOD_GRID,
    SEARCH_METHOD_RANDOM,
)
from survival_gui import SurvivalGUI  # noqa: E402


class _Parent:
    def __init__(self, choice=None, config=None, n_iter=None):
        if choice is not None:
            self.search_algorithm_choice = choice
        if config is not None:
            self.hyperparameter_config = config
        if n_iter is not None:
            self.random_search_n_iter = n_iter


def _mock_models(*, with_distributions: bool = False):
    grid = {
        'survival_model__penalizer': [0.01, 0.1],
        'survival_model__l1_ratio': [0.0, 1.0],
    }
    attrs = {
        'get_param_grid': staticmethod(
            lambda name, n_subjects=None, search_budget_profile=None: dict(grid)
        ),
    }
    if with_distributions:
        attrs['param_distributions'] = {
            'Cox Proportional Hazards': {
                'survival_model__penalizer': loguniform(1e-4, 10.0),
                'survival_model__l1_ratio': uniform(0.0, 1.0),
            },
        }
    return type('M', (), attrs)()


def _profile(parent, model_name='Cox Proportional Hazards', *, with_distributions=False):
    gui = SurvivalGUI.__new__(SurvivalGUI)
    gui.parent = parent
    gui._models = _mock_models(with_distributions=with_distributions)
    gui._read_prepared_survival_row_count = lambda: 800
    gui._current_train_percent = lambda: 70.0
    return gui._format_adaptive_search_profile(model_name)


def test_adaptive_profile_uses_search_algorithm_choice_for_grid():
    text = _profile(_Parent(choice=SEARCH_METHOD_GRID))
    assert 'Selected search method: Grid Search' in text
    assert 'N/A (Grid Search' in text
    assert 'Random Search draws: N/A' in text
    assert 'Adaptive Grid Search ranges:' in text


def test_adaptive_profile_shows_draw_count_for_random():
    text = _profile(
        _Parent(choice=SEARCH_METHOD_RANDOM, n_iter=100),
        with_distributions=True,
    )
    assert 'Selected search method: Random Search' in text
    assert 'Random Search draws: 100' in text
    assert 'not capped by Grid size' in text
    assert 'N/A (Grid Search' not in text
    assert 'Search budget: Balanced' in text
    assert 'Random Search distributions' in text
    assert 'loguniform(' in text
    assert 'Cohort profile: medium' in text
    assert 'Suggested CV folds for this budget: 5' in text


def test_adaptive_profile_falls_back_to_hyperparameter_config():
    text = _profile(_Parent(config={'search_method': SEARCH_METHOD_GRID}))
    assert 'Selected search method: Grid Search' in text
    assert 'N/A (Grid Search' in text


def test_adaptive_profile_defaults_to_random_when_unset():
    text = _profile(_Parent(), with_distributions=True)
    assert 'Selected search method: Random Search' in text
    assert 'Search budget: Balanced' in text
    assert f'Random Search draws: {DEFAULT_RANDOM_SEARCH_N_ITER}' in text
