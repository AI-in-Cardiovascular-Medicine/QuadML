# -*- coding: utf-8 -*-
"""UI / shared helpers for Random Search n_iter."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.gui.hyperparameter_tuning_gui import (  # noqa: E402
    DEFAULT_RANDOM_SEARCH_N_ITER,
    coerce_random_search_n_iter,
    count_discrete_param_grid_combinations,
    resolve_random_search_n_iter,
)


def test_default_random_search_n_iter_is_sklearn_default():
    assert DEFAULT_RANDOM_SEARCH_N_ITER == 10


def test_coerce_random_search_n_iter_bounds():
    assert coerce_random_search_n_iter(None) == 10
    assert coerce_random_search_n_iter('25') == 25
    assert coerce_random_search_n_iter(0) == 1
    assert coerce_random_search_n_iter(-3) == 1
    assert coerce_random_search_n_iter(999999) == 10000


def test_resolve_random_search_n_iter_caps_by_grid():
    grid = {'a': [1, 2, 3], 'b': [10, 20]}
    assert count_discrete_param_grid_combinations(grid) == 6
    assert resolve_random_search_n_iter(10, grid) == 6
    assert resolve_random_search_n_iter(4, grid) == 4
    assert resolve_random_search_n_iter(50, None) == 50
