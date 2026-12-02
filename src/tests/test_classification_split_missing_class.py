# -*- coding: utf-8 -*-
"""A split missing a class keeps its other metrics: ROC-AUC, recall, F1 and
specificity are undefined (NaN) or averaged over the classes present."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import classification.search_classification as sc  # noqa: E402

rng = np.random.RandomState(0)


def _proba(n, k):
    p = rng.rand(n, k)
    return p / p.sum(axis=1, keepdims=True)


def test_binary_single_class_auc_is_nan():
    assert np.isnan(sc.guarded_roc_auc(np.zeros(20), _proba(20, 2), [0, 1], 'binary'))


def test_binary_auc_unchanged_when_both_classes_present():
    y, p = np.r_[np.zeros(10), np.ones(10)], _proba(20, 2)
    assert sc.guarded_roc_auc(y, p, [0, 1], 'binary') == pytest.approx(roc_auc_score(y, p[:, 1]))


def test_multiclass_missing_class_macro_over_present():
    y = np.repeat([0, 1, 2], 10)
    p = _proba(30, 4)
    expected = np.mean([roc_auc_score(y == k, p[:, k]) for k in range(3)])
    assert sc.guarded_roc_auc(y, p, [0, 1, 2, 3], 'multiclass') == pytest.approx(expected)


def test_multiclass_all_present_matches_sklearn():
    y, p = np.repeat([0, 1, 2], 10), _proba(30, 3)
    expected = roc_auc_score(y, p, multi_class='ovr', average='macro')
    assert sc.guarded_roc_auc(y, p, [0, 1, 2], 'multiclass') == pytest.approx(expected)


def _probe(class_names, problem_type):
    probe = sc.SearchMethod.__new__(sc.SearchMethod)
    probe.class_names = class_names
    probe.class_display_names = [f'c{c}' for c in class_names]
    probe.problem_type = problem_type
    probe.n_classes = len(class_names)
    return probe


def test_binary_no_positives_recall_f1_nan():
    probe = _probe([0, 1], 'binary')
    precision, recall, f1 = probe._binary_hard_label_prf(np.zeros(10), np.r_[np.zeros(8), np.ones(2)])
    assert precision == 0.0 and np.isnan(recall) and np.isnan(f1)


def test_predicting_an_absent_class_counts_in_macro_precision():
    # A/B present, C absent but predicted for 5 A patients.
    probe = _probe([0, 1, 2], 'multiclass')
    y_true = np.r_[np.zeros(50), np.ones(50)]
    y_pred = np.r_[np.zeros(45), np.full(5, 2), np.ones(50)]
    prec, rec, f1 = probe._calculate_multiclass_metrics(y_true, y_pred)
    assert prec == [1.0, 1.0, 0.0]
    assert np.isnan(rec[2]) and np.isnan(f1[2])
    fields = probe._get_multiclass_result_dict(prec, rec, f1, None, None, None, suffix='External')
    assert fields['Precision External'] == pytest.approx(2 / 3)
    assert fields['Recall External'] == pytest.approx(0.95)


def test_binary_precision_nan_when_positive_neither_present_nor_predicted():
    probe = _probe([0, 1], 'binary')
    precision, recall, f1 = probe._binary_hard_label_prf(np.zeros(10), np.zeros(10))
    assert np.isnan(precision) and np.isnan(recall) and np.isnan(f1)


def test_multiclass_absent_class_left_out_of_macros():
    probe = _probe([0, 1, 2, 3], 'multiclass')
    y_true = np.repeat([0, 1, 2], 4)
    y_pred = y_true.copy()
    prec, rec, f1 = probe._calculate_multiclass_metrics(y_true, y_pred)
    assert np.isnan(rec[3]) and np.isnan(f1[3]) and np.isnan(prec[3])
    fields = probe._get_multiclass_result_dict(prec, rec, f1, None, None, None, suffix='External')
    assert fields['Recall External'] == 1.0 and fields['F1-score External'] == 1.0


def test_specificity_undefined_without_negatives():
    from classification.classification_threshold import specificity_from_confusion_counts

    assert np.isnan(specificity_from_confusion_counts(0, 0))


def test_note_and_run_config_field():
    search = SimpleNamespace(
        class_names=[0, 1, 2], class_display_names=['a', 'b', 'c'],
        y_test=pd.Series([0, 1, 2]), y_external=pd.Series([0, 0, 1]),
    )
    missing = sc.missing_classes_by_split(search)
    assert missing == {'external': ['c']}
    note = sc.missing_classes_note('external', ['c'], [0, 1, 2], ['a', 'b', 'c'], 'multiclass')
    assert "['c']" in note and 'averaged over the classes present' in note
    binary = sc.missing_classes_note('external', ['yes'], [0, 1], ['no', 'yes'], 'binary')
    assert 'Recall and F1-score' in binary
    assert 'Specificity' in sc.missing_classes_note('external', ['no'], [0, 1], ['no', 'yes'], 'binary')


def test_per_class_lists_with_nan_are_parsed_for_plots():
    from classification.classification_visualization import (
        extract_per_class_metrics_payload,
        parse_nested_list_value,
    )

    assert np.isnan(parse_nested_list_value('[1.0, nan, 0.5]')[1])
    assert np.isnan(parse_nested_list_value('1.0 | nan | 0.5')[1])
    payload = extract_per_class_metrics_payload({
        'Precision per class External': '1.0 | nan | 0.5',
        'Recall per class External': '1.0 | nan | 1.0',
        'F1-score Values External': '1.0 | nan | 0.6667',
        'Recall External': 1.0,
    }, 'external')
    assert payload is not None and np.isnan(payload['recall'][1]) and payload['macro_recall'] == 1.0


def test_pipe_joined_class_labels_stay_text():
    from classification.classification_visualization import class_names_from_row

    assert class_names_from_row({'Class Labels': '0 | 1 | 2'}) == ['0', '1', '2']
    assert class_names_from_row({'Class Names': '0 | 1', 'Class Label Map': '{"no": 0, "yes": 1}'}) == ['no', 'yes']
