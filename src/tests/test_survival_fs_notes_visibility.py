# -*- coding: utf-8 -*-
"""Survival FS notes buffered and exposed to search / results."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (
    _CODE_DIR,
    os.path.join(_CODE_DIR, 'shared'),
    os.path.join(_CODE_DIR, 'survival_analysis'),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_record_and_drain_feature_selection_notes():
    from shared.pipeline.feature_selector import (
        clear_feature_selection_notes,
        drain_feature_selection_notes,
        format_feature_selection_notes,
        record_feature_selection_note,
    )

    clear_feature_selection_notes()
    record_feature_selection_note('note-a', also_print=False)
    record_feature_selection_note('note-a', also_print=False)  # dedupe in buffer
    record_feature_selection_note('note-b', also_print=False)
    notes = drain_feature_selection_notes()
    assert notes == ['note-a', 'note-b']
    assert drain_feature_selection_notes() == []
    assert format_feature_selection_notes(notes) == 'note-a | note-b'


def test_survival_fs_step_stores_notes_after_fit(capsys):
    from survival_estimator import build_survival_y_frame
    from survival_pipeline_transforms import survival_feature_selection

    rng = np.random.RandomState(0)
    n = 40
    X = pd.DataFrame({
        'age': rng.normal(60, 8, size=n),
        'bmi': rng.normal(25, 3, size=n),
        'const': np.ones(n),
    })
    time = rng.exponential(10.0, size=n)
    event = (rng.rand(n) < 0.5).astype(int)
    y = build_survival_y_frame(pd.Series(time), pd.Series(event))

    step = survival_feature_selection(method='Select K Best', n_features=2)
    step.fit(X, y)
    text = step.get_fs_notes_text()
    assert 'failed univariate Cox' in text or 'constant' in text
    assert 'FS notes' not in text  # notes are the message body
    out = capsys.readouterr().out
    assert 'Select K Best (survival)' in out


def test_extract_fs_notes_from_fitted_pipeline():
    from sklearn.pipeline import Pipeline

    from survival_estimator import build_survival_y_frame
    from survival_pipeline_transforms import (
        extract_fs_notes_from_fitted_pipeline,
        survival_feature_selection,
    )

    rng = np.random.RandomState(1)
    n = 50
    X = pd.DataFrame({
        'a': rng.normal(size=n),
        'b': rng.normal(size=n),
        'c': rng.normal(size=n),
    })
    y = build_survival_y_frame(
        pd.Series(rng.exponential(8.0, size=n)),
        pd.Series((rng.rand(n) < 0.4).astype(int)),
    )
    pipe = Pipeline([
        ('feature_selection', survival_feature_selection('Select K Best', n_features=2)),
    ])
    pipe.fit(X, y)
    text = extract_fs_notes_from_fitted_pipeline(pipe)
    # May be empty if no failures; attribute path still works
    assert isinstance(text, str)
    assert pipe.named_steps['feature_selection'].fs_notes_ is not None


def test_report_combination_detail_writes_progress(tmp_path):
    from shared.search.search_progress import (
        init_search_progress,
        read_search_progress,
        report_combination_detail,
    )

    folder = str(tmp_path)
    init_search_progress(folder, 2, max_parallel=1)
    report_combination_detail(folder, 'Cox-LASSO event-stratified 5-fold')
    state = read_search_progress(folder)
    assert state.get('detail') == 'Cox-LASSO event-stratified 5-fold'
