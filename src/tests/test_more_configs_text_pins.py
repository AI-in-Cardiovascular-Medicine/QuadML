# -*- coding: utf-8 -*-
"""More Configs pins stored as combo text ('10', 'None', '(50, 50)', ...) are converted
back to the grid's Python values, so every pinned value fits."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.gui.hyperparameter_tuning_gui import pin_user_params_in_search_space  # noqa: E402
from classification.classifiers import Classifiers  # noqa: E402
from regression.regressors import Regressors  # noqa: E402


def _combo_params(grids):
    """(model, key, values) for grid lists that the panels show as a QComboBox."""
    for model, grid in grids.items():
        if not isinstance(grid, dict):
            continue
        for key, values in grid.items():
            if not isinstance(values, (list, tuple)) or not values:
                continue
            if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
                continue
            if all(isinstance(v, float) for v in values):
                continue
            yield model, key, list(values)


def _models(registry):
    return getattr(registry, 'classifiers', None) or registry.regressors


def _cases(registry, prefix):
    out = []
    for model, key, values in _combo_params(registry.param_grids):
        if _models(registry).get(model) is None:
            continue
        for value in values:
            out.append(pytest.param(registry, model, key, value, prefix, id=f'{model}-{key}-{value}'))
    return out


_CLS, _REG = Classifiers(), Regressors()
_XC, _YC = make_classification(n_samples=80, n_features=6, random_state=0)
_XR, _YR = make_regression(n_samples=80, n_features=6, random_state=0)


@pytest.mark.parametrize('registry, model, key, value, prefix',
                         _cases(_CLS, 'classifier__') + _cases(_REG, 'regressor__'))
def test_text_pin_converted_and_fits(registry, model, key, value, prefix):
    space = pin_user_params_in_search_space(dict(registry.param_grids[model]), {key: str(value)})
    pinned = space[key]
    assert len(pinned) == 1 and pinned[0] == value or str(pinned[0]) == str(value)
    est = clone(_models(registry)[model])
    est.set_params(**{key.replace(prefix, '', 1): pinned[0]})
    X, y = (_XC, _YC) if prefix == 'classifier__' else (_XR, _YR)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        est.fit(X, y)


def test_tuple_pin_is_one_value():
    space = pin_user_params_in_search_space(
        {'classifier__hidden_layer_sizes': [(50,), (50, 50)]},
        {'classifier__hidden_layer_sizes': (50, 50)},
    )
    assert space['classifier__hidden_layer_sizes'] == [(50, 50)]


def test_legacy_int_pin_for_bool_option_becomes_bool():
    space = pin_user_params_in_search_space(
        {'classifier__fit_intercept': [True, False]}, {'classifier__fit_intercept': 1},
    )
    assert space['classifier__fit_intercept'] == [True]


def test_regression_svr_keys_keep_inner_prefix():
    from regression.regressors import build_svr
    params = {'regressor__regressor__C': 3.0}
    bare = {(k[len('regressor__'):] if k.startswith('regressor__') else k): v for k, v in params.items()}
    est = build_svr().set_params(**bare)
    assert est.regressor.C == 3.0
