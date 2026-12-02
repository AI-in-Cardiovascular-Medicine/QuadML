# -*- coding: utf-8 -*-
"""External/deployment data is encoded through the training-fit category
vocabulary, not independently re-fit.

If prepare_dataframe_for_ml (or the DataIdentifier/run_data_identifier layers
above it) encoded each file on its own, a file-specific category would add a
one-hot dummy found nowhere else (silently dropped by reindexing) or leave a
training dummy missing (silently NaN-padded and imputed), and factorize codes
follow first appearance, so a code could mean a different category per file.
Reusing the training ``encoding_spec`` avoids both. The same applies to a binary
text TARGET outside BINARY_VALUE_MAP (e.g. 'Group A'/'Group B'): unlike
multiclass labels, remapped by class name in
classification_visualization.remap_external_multiclass_labels, it has no remap,
so its code map is reused too.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.data.categorical_preprocessing import (  # noqa: E402
    encoding_map_from_report,
    prepare_dataframe_for_ml,
)


def test_one_hot_columns_match_exactly_between_train_and_external():
    train = pd.DataFrame({
        'color': ['red', 'blue', 'red', 'green', 'blue', 'red'],
        'age': [10, 20, 30, 40, 50, 60],
        'target': [0, 1, 0, 1, 0, 1],
    })
    # 'purple' never appears in training.
    external = pd.DataFrame({
        'color': ['red', 'purple', 'blue'],
        'age': [15, 25, 35],
        'target': [0, 1, 0],
    })

    out_train, report = prepare_dataframe_for_ml(
        train, protected_columns=['target'], drop_identifiers=False,
    )
    spec = report['encoding_spec']
    out_ext, _ = prepare_dataframe_for_ml(
        external, protected_columns=['target'], drop_identifiers=False,
        reuse_encoding_spec=spec,
    )

    assert list(out_train.columns) == list(out_ext.columns)
    # The unseen category reads as "none of the known colors" rather than
    # inventing a dummy of its own or being silently dropped elsewhere.
    color_cols = [c for c in out_ext.columns if c.startswith('color_')]
    purple_row = out_ext.loc[out_ext['age'] == 25, color_cols]
    assert (purple_row == 0).all(axis=None)


def test_one_hot_25_levels_plus_nan_keeps_missing_out_of_other():
    """Exactly 25 observed levels + NaN must not fold a real level into __OTHER__.

    astype(str) would turn NaN into 'nan', pushing cardinality over 25 and
    merging the rarest real level with missing. External rows of that level would
    then get all-zero dummies under handle_unknown='ignore'.
    """
    from shared.data.categorical_preprocessing import _one_hot_column

    levels = [f'L{i:02d}' for i in range(25)]
    # Most levels appear often; L24 is rare so it would be the one folded with 'nan'.
    values = levels[:-1] * 4 + ['L24', 'L24'] + [None, None]
    train = pd.DataFrame({'cat': values, 'y': [0, 1] * (len(values) // 2)})
    assert train['cat'].nunique(dropna=True) == 25

    out, encoder = _one_hot_column(train.copy(), 'cat', max_categories=25)
    cats = [str(c) for c in encoder.categories_[0]]
    assert '__MISSING__' in cats
    assert 'L24' in cats
    assert 'nan' not in cats
    # No collapse needed: 25 observed + missing fits without merging.
    assert '__OTHER__' not in cats
    miss_col = next(c for c in out.columns if c.startswith('cat_') and 'MISSING' in c)
    assert out.loc[train['cat'].isna(), miss_col].eq(1).all()

    # Reuse: L24 and missing still encode correctly (not all-zero / not OTHER).
    _, report = prepare_dataframe_for_ml(
        train, protected_columns=['y'], drop_identifiers=False,
    )
    external = pd.DataFrame({
        'cat': ['L00', 'L24', None, 'L99'],
        'y': [0, 1, 0, 1],
    })
    out_ext, reuse_report = prepare_dataframe_for_ml(
        external, protected_columns=['y'], drop_identifiers=False,
        reuse_encoding_spec=report['encoding_spec'],
    )
    cat_cols = [c for c in out_ext.columns if c.startswith('cat_')]
    l24_col = next(c for c in cat_cols if c.endswith('_L24'))
    assert float(out_ext.loc[1, l24_col]) == 1.0
    assert out_ext.loc[1, cat_cols].sum() == 1.0
    # Novel L99: no OTHER in this fit, so the row is all-zero and counted unseen.
    assert (out_ext.loc[3, cat_cols] == 0).all()
    assert reuse_report.get('unseen_categories', {}).get('cat', 0) == 1


def test_one_hot_reuse_maps_collapsed_level_to_other():
    """When fit collapses rares into __OTHER__, reuse must remap those levels too.

    prepare_dataframe_for_ml factorizes when n_unique > max_onehot, so this
    exercises ``_one_hot_column`` / ``_apply_fitted_one_hot_column`` directly.
    """
    from shared.data.categorical_preprocessing import (
        _apply_fitted_one_hot_column,
        _one_hot_column,
    )

    values = (
        ['A'] * 20 + ['B'] * 15 + ['C'] * 10 + ['D'] * 8
        + ['E'] * 2 + ['F'] * 1 + [None] * 3
    )
    train = pd.DataFrame({'cat': values})
    _, encoder = _one_hot_column(train.copy(), 'cat', max_categories=5)
    cats = set(str(c) for c in encoder.categories_[0])
    assert '__OTHER__' in cats
    assert '__MISSING__' in cats
    assert 'F' not in cats  # rare, so OTHER at fit

    external = pd.DataFrame({'cat': ['F', 'A', None]})
    out_ext = _apply_fitted_one_hot_column(external, 'cat', encoder)
    other_col = next(c for c in out_ext.columns if 'OTHER' in c)
    miss_col = next(c for c in out_ext.columns if 'MISSING' in c)
    assert float(out_ext.loc[0, other_col]) == 1.0
    assert float(out_ext.loc[2, miss_col]) == 1.0


def test_factorized_column_reuses_training_code_map_not_its_own():
    train = pd.DataFrame({
        'diagnosis_code': [f'DX{i % 30}' for i in range(40)],  # >25 uniques, so factorize
        'age': list(range(40)),
        'target': [0, 1] * 20,
    })
    external = pd.DataFrame({
        # Same codes as train, but in a different order of first appearance,
        # plus one code training never saw.
        'diagnosis_code': ['DX5', 'DX1', 'DX99', 'DX2', 'DX0'],
        'age': [1, 2, 3, 4, 5],
        'target': [0, 1, 0, 1, 0],
    })

    out_train, report = prepare_dataframe_for_ml(
        train, protected_columns=['target'], drop_identifiers=False,
    )
    spec = report['encoding_spec']
    code_map = spec['high_cardinality_factorize']['diagnosis_code']

    out_ext, _ = prepare_dataframe_for_ml(
        external, protected_columns=['target'], drop_identifiers=False,
        reuse_encoding_spec=spec,
    )

    # Same code as training assigned to DX5/DX1/DX2/DX0, not a fresh
    # order-of-appearance code local to the external file.
    assert out_ext.loc[0, 'diagnosis_code'] == code_map['DX5']
    assert out_ext.loc[1, 'diagnosis_code'] == code_map['DX1']
    assert out_ext.loc[3, 'diagnosis_code'] == code_map['DX2']
    assert out_ext.loc[4, 'diagnosis_code'] == code_map['DX0']
    # A code training never saw becomes missing, not a colliding wrong number.
    assert pd.isna(out_ext.loc[2, 'diagnosis_code'])


def test_binary_and_identifier_drop_are_reused_for_external():
    train = pd.DataFrame({
        'patient_id': [f'P{i:04d}' for i in range(30)],
        'sex': ['M', 'F'] * 15,
        'age': list(range(30)),
        'target': [0, 1] * 15,
    })
    external = pd.DataFrame({
        'patient_id': [f'Q{i:04d}' for i in range(4)],
        'sex': ['M', 'F', 'F', 'M'],
        'age': [1, 2, 3, 4],
        'target': [0, 1, 0, 1],
    })

    out_train, report = prepare_dataframe_for_ml(
        train, protected_columns=['target'], drop_identifiers=True,
        record_id_column='patient_id',
    )
    spec = report['encoding_spec']
    out_ext, _ = prepare_dataframe_for_ml(
        external, protected_columns=['target'], drop_identifiers=True,
        record_id_column='patient_id', reuse_encoding_spec=spec,
    )

    assert 'patient_id' not in out_ext.columns
    assert list(out_train.columns) == list(out_ext.columns)
    assert list(out_ext['sex']) == [1, 0, 0, 1]  # M=1, F=0 (BINARY_VALUE_MAP)


def test_without_reuse_spec_external_still_encodes_independently():
    """Sanity check: omitting reuse_encoding_spec keeps the old (independent
    per-file fit) behavior; this is an opt-in change, not a forced one."""
    train = pd.DataFrame({
        'color': ['red', 'blue', 'red'],
        'target': [0, 1, 0],
    })
    # Three levels so it stays one-hot (two-level columns are encoded as binary).
    external = pd.DataFrame({
        'color': ['green', 'yellow', 'purple'],
        'target': [1, 0, 1],
    })
    out_ext, report_ext = prepare_dataframe_for_ml(
        external, protected_columns=['target'], drop_identifiers=False,
    )
    assert 'encoding_spec' in report_ext  # still a fit, own vocabulary
    assert any(c.startswith('color_green') for c in out_ext.columns)


def test_binary_label_outside_dictionary_reuses_training_code_map():
    """A binary label like 'Group A'/'Group B' isn't in BINARY_VALUE_MAP and
    has no downstream multiclass-style remap, so unlike multiclass labels,
    it must get this reuse treatment or its code can silently flip per file."""
    train = pd.DataFrame({
        'age': [10, 20, 30, 40, 50, 60],
        'status': ['Group A', 'Group B', 'Group A', 'Group B', 'Group A', 'Group B'],
    })
    # External sees the two values in the opposite order of first appearance,
    # which is exactly what flips the codes under independent factorize.
    external = pd.DataFrame({
        'age': [1, 2, 3],
        'status': ['Group B', 'Group A', 'Group B'],
    })

    _out_train, report = prepare_dataframe_for_ml(
        train, protected_columns=['status'], drop_identifiers=False,
    )
    spec = report['encoding_spec']
    code_map = spec['protected_binary_factorize']['status']
    # Alphabetical two-level encoding (normalized tokens), not first-seen order.
    assert code_map == {'group a': 0, 'group b': 1}

    out_ext, _ = prepare_dataframe_for_ml(
        external, protected_columns=['status'], drop_identifiers=False,
        reuse_encoding_spec=spec,
    )
    assert list(out_ext['status']) == [1, 0, 1]  # Group B=1, Group A=0, Group B=1


def test_binary_label_positive_class_ignores_row_order():
    """Disease/Healthy must not flip positive class when the first row changes."""
    disease_first = pd.DataFrame({
        'age': [1, 2, 3, 4],
        'label': ['Disease', 'Healthy', 'Disease', 'Healthy'],
    })
    healthy_first = pd.DataFrame({
        'age': [1, 2, 3, 4],
        'label': ['Healthy', 'Disease', 'Healthy', 'Disease'],
    })
    out_a, report_a = prepare_dataframe_for_ml(
        disease_first, protected_columns=['label'], drop_identifiers=False,
    )
    out_b, report_b = prepare_dataframe_for_ml(
        healthy_first, protected_columns=['label'], drop_identifiers=False,
    )
    assert report_a['encoding_spec']['protected_binary_factorize']['label'] == {
        'disease': 0, 'healthy': 1,
    }
    assert report_b['encoding_spec']['protected_binary_factorize']['label'] == {
        'disease': 0, 'healthy': 1,
    }
    # Row 0 differs in text but codes stay Disease=0, Healthy=1.
    assert list(out_a['label']) == [0, 1, 0, 1]
    assert list(out_b['label']) == [1, 0, 1, 0]


def test_multiclass_label_reuses_training_codes_not_binary_spec():
    """Multiclass labels persist in protected_multiclass_factorize (not binary)
    and reuse training codes so a single-class external file stays correct."""
    train = pd.DataFrame({
        'age': [1, 2, 3, 4, 5, 6],
        'stage': ['I', 'II', 'III', 'I', 'II', 'III'],
    })
    out_train, report = prepare_dataframe_for_ml(
        train, protected_columns=['stage'], drop_identifiers=False,
    )
    spec = report['encoding_spec']
    assert 'stage' not in spec['protected_binary_factorize']
    assert 'stage' in spec['protected_multiclass_factorize']
    train_map = spec['protected_multiclass_factorize']['stage']
    assert set(train_map) >= {'I', 'II', 'III'}

    # Single-class external cohort: must get training's code for III, not 0.
    external = pd.DataFrame({
        'age': [10, 11, 12],
        'stage': ['III', 'III', 'III'],
    })
    out_ext, report_ext = prepare_dataframe_for_ml(
        external, protected_columns=['stage'], drop_identifiers=False,
        reuse_encoding_spec=spec,
    )
    expected = int(train_map['III'])
    assert list(out_ext['stage']) == [expected, expected, expected]
    # Independent re-factorize would have assigned III to 0; reuse must not
    # when training gave III a different code.
    assert expected == int(out_train.loc[2, 'stage'])
    if expected != 0:
        assert set(out_ext['stage']) != {0}
    assert encoding_map_from_report(report_ext, 'stage') == train_map


def test_persist_class_label_map_writes_single_class_encoding(tmp_path):
    """Single-class protected encodings must still write class_label_map.json."""
    import json

    from shared.data.data_identifier import _persist_class_label_map

    save_path = tmp_path / 'final_file.csv'
    save_path.write_text('x\n1\n', encoding='utf-8')
    report = {
        'protected_encoded': [{'stage': {'C': 0}}],
    }
    _persist_class_label_map(str(save_path), ['stage'], report)
    map_path = tmp_path / 'class_label_map.json'
    assert map_path.is_file()
    payload = json.loads(map_path.read_text(encoding='utf-8'))
    assert payload['encoding'] == {'C': 0}
    assert payload['labels_by_code'] == ['C']


def test_unseen_categories_are_counted_per_column():
    """An unseen category is handled gracefully (no crash) AND reported, so
    the caller can warn the user instead of it passing silently."""
    train = pd.DataFrame({
        'color': (['red', 'blue', 'green'] * 14)[:40],
        'status': (['Group A', 'Group B'] * 20)[:40],  # non-dictionary binary feature
        'diagnosis_code': [f'DX{i % 30}' for i in range(40)],
        'age': list(range(40)),
    })
    external = pd.DataFrame({
        'color': ['red', 'purple', 'blue'],  # 1 unseen (purple)
        'status': ['Group A', 'Group C', 'Group B'],  # 1 unseen (Group C)
        'diagnosis_code': ['DX5', 'DX1', 'DX99'],  # 1 unseen (DX99)
        'age': [1, 2, 3],
    })

    _out_train, report = prepare_dataframe_for_ml(
        train, drop_identifiers=False,
    )
    spec = report['encoding_spec']
    _out_ext, report_ext = prepare_dataframe_for_ml(
        external, drop_identifiers=False, reuse_encoding_spec=spec,
    )

    assert report_ext['unseen_categories'] == {
        'color': 1, 'status': 1, 'diagnosis_code': 1,
    }


def test_unseen_categories_report_is_empty_when_nothing_is_unseen():
    train = pd.DataFrame({'color': ['red', 'blue', 'red', 'green']})
    external = pd.DataFrame({'color': ['red', 'blue']})

    _out_train, report = prepare_dataframe_for_ml(train, drop_identifiers=False)
    spec = report['encoding_spec']
    _out_ext, report_ext = prepare_dataframe_for_ml(
        external, drop_identifiers=False, reuse_encoding_spec=spec,
    )
    assert report_ext['unseen_categories'] == {}


def test_missing_values_are_not_counted_as_unseen_categories():
    """Genuine missingness in a reused column is ordinary missing data, not
    an unrecognized category; it must not inflate the unseen count."""
    train = pd.DataFrame({'color': ['red', 'blue', 'red', 'green', None]})
    external = pd.DataFrame({'color': ['red', None, 'blue']})

    _out_train, report = prepare_dataframe_for_ml(train, drop_identifiers=False)
    spec = report['encoding_spec']
    _out_ext, report_ext = prepare_dataframe_for_ml(
        external, drop_identifiers=False, reuse_encoding_spec=spec,
    )
    assert report_ext['unseen_categories'] == {}
