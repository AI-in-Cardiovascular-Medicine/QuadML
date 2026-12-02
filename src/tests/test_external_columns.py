# -*- coding: utf-8 -*-
"""External test set vs training columns: missing target/features, extras, renames."""
from shared.data.external_columns import compare_external_columns, format_external_column_report

TRAIN = ['patient_id', 'Age', 'bmi', 'smoker', 'site', 'target']


def _compare(external, **kwargs):
    kwargs.setdefault('target_columns', ['target'])
    kwargs.setdefault('ignore_columns', ['patient_id'])
    return compare_external_columns(TRAIN, external, **kwargs)


def test_matching_columns_no_mismatch():
    report = _compare(['patient_id', 'Age', 'bmi', 'smoker', 'site', 'target'])
    assert not report.has_mismatch
    assert format_external_column_report(report) == ''


def test_order_and_ignored_columns_do_not_matter():
    report = _compare(['target', 'site', 'smoker', 'bmi', 'Age'])
    assert not report.has_mismatch


def test_missing_target_reported_separately():
    report = _compare(['Age', 'bmi', 'smoker', 'site'])
    assert report.missing_targets == ['target']
    assert report.missing_features == []
    assert 'cannot start' in format_external_column_report(report)


def test_missing_extra_and_renames():
    report = _compare(['age', 'BMI_', 'smoker', 'hospital', 'target'])
    assert report.missing_features == ['Age', 'bmi', 'site']
    assert report.extra_columns == ['age', 'BMI_', 'hospital']
    assert report.likely_renames == [('Age', 'age'), ('bmi', 'BMI_')]
    text = format_external_column_report(report)
    assert 'imputed from the training data' in text
    assert 'will be dropped' in text
    assert 'Age → age' in text


def test_close_name_counts_as_rename_but_unrelated_does_not():
    report = _compare(['Age', 'bmi', 'smoker', 'sites', 'target'])
    assert report.likely_renames == [('site', 'sites')]
    report = _compare(['Age', 'bmi', 'smoker', 'region', 'target'])
    assert report.likely_renames == []


def test_screen_removed_and_user_removed_columns_ignored():
    report = _compare(
        ['Unnamed: 0', 'Age', 'bmi', 'smoker', 'site', 'notes', 'target'],
        screen_removed_columns=['Unnamed: 0'],
        ignore_columns=['patient_id', 'notes'],
    )
    assert not report.has_mismatch


def test_survival_targets():
    report = compare_external_columns(
        ['age', 'time', 'event'], ['age', 'time'], target_columns=['time', 'event'],
    )
    assert report.missing_targets == ['event']


def test_long_lists_truncated():
    train = [f'f{i}' for i in range(40)]
    report = compare_external_columns(train, [], target_columns=[])
    assert '(+25 more)' in format_external_column_report(report)


def test_align_reindexes_to_training_columns(tmp_path):
    import json

    import pandas as pd

    from shared.data.external_columns import (
        ALIGNMENT_REPORT_FILENAME,
        align_external_to_training,
        read_external_alignment,
    )

    run = tmp_path / 'run'
    (run / 'external_folder').mkdir(parents=True)
    train_csv = run / 'final_file.csv'
    ext_csv = run / 'external_folder' / 'final_file_external.csv'
    pd.DataFrame({'age': [50, 60], 'bmi': [22.0, 30.0], 'sex': [0, 1], 'target': [0, 1]}).to_csv(train_csv, index=False)
    pd.DataFrame({'target': [1, 0], 'extra': [9, 9], 'age': [70, 40], 'sex': [1, 1]}).to_csv(ext_csv, index=False)

    aligned = align_external_to_training(str(ext_csv), str(train_csv))
    assert aligned == {'added': ['bmi'], 'dropped': ['extra']}
    out = pd.read_csv(ext_csv)
    assert list(out.columns) == ['age', 'bmi', 'sex', 'target']
    assert out['bmi'].isna().all()
    assert out['age'].tolist() == [70, 40] and out['target'].tolist() == [1, 0]
    assert json.loads((ext_csv.parent / ALIGNMENT_REPORT_FILENAME).read_text()) == aligned
    assert read_external_alignment(str(run)) == aligned


def test_align_reorders_only_when_columns_match(tmp_path):
    import pandas as pd

    from shared.data.external_columns import align_external_to_training

    train_csv, ext_csv = tmp_path / 'train.csv', tmp_path / 'ext.csv'
    pd.DataFrame({'a': [1], 'b': [2]}).to_csv(train_csv, index=False)
    pd.DataFrame({'b': [5], 'a': [4]}).to_csv(ext_csv, index=False)
    assert align_external_to_training(str(ext_csv), str(train_csv)) == {'added': [], 'dropped': []}
    assert list(pd.read_csv(ext_csv).columns) == ['a', 'b']


def test_read_external_alignment_without_external_file(tmp_path):
    from shared.data.external_columns import read_external_alignment

    assert read_external_alignment(str(tmp_path)) is None
