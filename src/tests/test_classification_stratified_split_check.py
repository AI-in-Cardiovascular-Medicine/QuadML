# -*- coding: utf-8 -*-
"""A stratified Train/Test split that scikit-learn would refuse (class with one row,
or a split smaller than the number of classes) stops with a clear message, at Start
in the GUI and in split_data."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from classification.classification_imbalance import stratified_split_problem  # noqa: E402


def test_singleton_class_reported():
    msg = stratified_split_problem(['a'] * 20 + ['b'] * 20 + ['rare'], 20)
    assert "'rare'" in msg and 'only 1 row' in msg


def test_test_split_smaller_than_class_count_suggests_minimum():
    y = np.repeat(range(6), 3)  # 18 rows, 6 classes; 20% test = 4 rows
    msg = stratified_split_problem(y, 20)
    assert 'Test split would have 4 rows' in msg and 'at least 28%' in msg
    assert stratified_split_problem(y, 28) is None


def test_train_split_too_small_and_impossible_cases():
    y = np.repeat(range(3), 2)  # 6 rows, 3 classes
    assert stratified_split_problem(y, 50) is None
    assert 'Decrease the Test percentage to at most 50%' in stratified_split_problem(y, 60)


def test_normal_split_and_missing_labels_ok():
    assert stratified_split_problem([0, 1] * 30 + [None] * 3, 20) is None
    assert stratified_split_problem([1] * 10, 20) is None  # single class: nothing to stratify


def test_search_split_raises_clear_message(tmp_path, monkeypatch):
    import classification.search_classification as sc

    rng = np.random.RandomState(0)
    df = pd.DataFrame({'x1': rng.normal(size=41), 'x2': rng.normal(size=41), 'class': [0, 1] * 20 + [2]})
    df.to_csv(tmp_path / 'final_file.csv', index=False)
    monkeypatch.setattr(sc.SearchMethod, 'search_algorithm', lambda self: None)
    with pytest.raises(ValueError, match='only 1 row'):
        sc.SearchMethod(
            str(tmp_path), [('Simple Imputation', 'mean', {})], [('Standard Scaler', {})],
            [('None', {})], {'Logistic Regression': {}}, target_column='class',
        )


def test_gui_check_before_start():
    import main_window

    gui = SimpleNamespace(
        current_mode='classification',
        df=pd.DataFrame({'target': np.repeat(range(6), 3)}),
        get_selected_label_column=lambda: 'target',
        test_spin=SimpleNamespace(value=lambda: 20.0),
        _train_on_all_data_selected=lambda: False,
    )
    ok, msg = main_window.MLPipelineGUI._validate_classification_class_split(gui)
    assert not ok and 'at least 28%' in msg
    gui._train_on_all_data_selected = lambda: True
    assert main_window.MLPipelineGUI._validate_classification_class_split(gui) == (True, '')
    gui._train_on_all_data_selected = lambda: False
    gui.current_mode = 'regression'
    assert main_window.MLPipelineGUI._validate_classification_class_split(gui) == (True, '')
