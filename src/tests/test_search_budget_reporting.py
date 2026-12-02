# -*- coding: utf-8 -*-
"""The procedure report and run configs record the search budget, the Random Search
iterations and the spaces actually searched, in every mode."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.results.procedure_report import collect_procedure_report_data, format_procedure_report_text  # noqa: E402
from shared.results.run_config_report import (  # noqa: E402
    attach_searched_spaces,
    search_budget_fields,
    search_candidates_evaluated,
    summarize_search_space,
)


def _report(mode, **hp):
    parent = SimpleNamespace(current_mode=mode, hyperparameter_config=hp)
    return format_procedure_report_text(collect_procedure_report_data(parent))


def test_report_shows_real_budget_and_iterations_for_classification():
    text = _report('classification', search_method='Random Search', search_budget_profile='Fast', random_search_n_iter=25)
    assert 'Search budget: Fast' in text
    assert 'Random Search iterations: 25' in text


def test_report_does_not_invent_balanced_and_omits_iterations_for_grid():
    text = _report('regression', search_method='Grid Search')
    assert 'Search budget: —' in text
    assert 'Random Search iterations' not in text


def test_run_config_fields_and_searched_spaces():
    from scipy.stats import loguniform

    search = SimpleNamespace(
        method='Random Search', search_budget_profile='Thorough', random_search_n_iter=40,
        _model_search_space=lambda name: {'classifier__C': loguniform(0.01, 100), 'classifier__penalty': ['l2']},
        _imputation_search_space=lambda method: {'imputation_method__n_neighbors': [3, 5]} if method == 'KNN' else None,
    )
    fields = search_budget_fields(search)
    assert fields['search_budget_profile'] == 'Thorough' and fields['random_search_n_iter'] == 40
    pipeline = {
        'classifiers': [{'name': 'Logistic Regression', 'hyperparameter_grid': {'C': [1, 10, 100]}, 'parameter_selection': 'auto'}],
        'imputation': [{'method': 'KNN'}, {'method': 'Simple'}],
    }
    from classification.classifiers import format_distribution_for_display

    attach_searched_spaces(search, pipeline, 'classifiers', format_distribution_for_display)
    assert pipeline['classifiers'][0]['hyperparameter_grid'] == {'C': 'loguniform(0.01, 100)', 'penalty': "'l2'"}
    assert pipeline['imputation'][0]['hyperparameter_grid'] == {'n_neighbors': '3, 5'}
    assert 'hyperparameter_grid' not in pipeline['imputation'][1]
    assert summarize_search_space([{'a__x': [1]}, {'a__y': [2]}], format_distribution_for_display) == [{'x': '1'}, {'y': '2'}]
    assert search_budget_fields(SimpleNamespace(method='Grid Search', search_budget_profile='Fast'))['random_search_n_iter'] is None


def test_search_candidates_counts_evaluated_candidates():
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

    rng = np.random.RandomState(0)
    X, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    grid = GridSearchCV(Ridge(), {'alpha': [0.1, 1.0, 10.0]}, cv=3).fit(X, y)
    rand = RandomizedSearchCV(Ridge(), {'alpha': [0.1, 1.0]}, n_iter=5, cv=3, random_state=0).fit(X, y)
    assert search_candidates_evaluated(grid) == 3
    assert search_candidates_evaluated(rand) == 2  # small discrete space: fewer than n_iter
    assert search_candidates_evaluated(object()) is None


def test_classification_search_space_methods_match_search(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    import classification.search_classification as sc

    rng = np.random.RandomState(0)
    pd.DataFrame({'x1': rng.normal(size=40), 'x2': rng.normal(size=40), 'class': [0, 1] * 20}).to_csv(
        tmp_path / 'final_file.csv', index=False,
    )
    monkeypatch.setattr(sc.SearchMethod, 'search_algorithm', lambda self: None)
    search = sc.SearchMethod(
        str(tmp_path), [('Simple Imputation', 'mean', {})], [('Standard Scaler', {})], [('None', {})],
        {'Logistic Regression': {}}, target_column='class', search_method='Grid Search', search_budget_profile='Fast',
    )
    space = search._model_search_space('Logistic Regression')
    raw = search.classifier_obj.param_grids['Logistic Regression']
    assert space != {} and all(len(space[k]) <= len(raw[k]) for k in space if k in raw)
    assert search._imputation_search_space('Simple Imputation') is None
