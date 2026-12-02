# -*- coding: utf-8 -*-
"""Whitespace/tab noise in categoricals must not crash encoding."""
from __future__ import annotations

import pandas as pd

from shared.data.categorical_preprocessing import (
    _safe_feature_name,
    _unique_feature_names,
    prepare_dataframe_for_ml,
)


def test_safe_feature_name_collides_on_tab_prefix():
    assert _safe_feature_name('\tno') == _safe_feature_name('no') == 'no'
    assert _safe_feature_name('ckd\t') == _safe_feature_name('ckd') == 'ckd'


def test_unique_feature_names_disambiguates():
    assert _unique_feature_names(['dm_no', 'dm_no', 'dm_yes']) == [
        'dm_no', 'dm_no_1', 'dm_yes',
    ]


def test_prepare_dataframe_strips_tabs_and_encodes_ckd_like():
    df = pd.DataFrame({
        'dm': ['yes', 'no', '\tno', 'yes'],
        'class': ['ckd', 'ckd\t', 'notckd', 'notckd'],
        'age': [40, 50, 60, 70],
    })
    out, report = prepare_dataframe_for_ml(df, protected_columns=['class'])
    assert isinstance(out, pd.DataFrame)
    assert not out.columns.duplicated().any()
    assert set(out['class'].unique()) <= {0, 1}
    assert 'dm' in out.columns or any(c.startswith('dm_') for c in out.columns)
    # After strip, dm is binary yes/no, so an integer column is preferred
    if 'dm' in out.columns:
        assert set(out['dm'].dropna().unique()).issubset({0, 1})
    assert any('class' in entry for entry in report.get('protected_encoded', []))


def test_binary_encode_allows_nan_in_yes_no():
    from shared.data.categorical_preprocessing import encode_binary_text_series

    ser = pd.Series(['yes', 'no', None, 'yes'])
    encoded, ok, mapping = encode_binary_text_series(ser)
    assert ok
    assert list(encoded.iloc[:2].astype(int)) == [1, 0]
    assert pd.isna(encoded.iloc[2])
    assert mapping.get('yes') == 1 and mapping.get('no') == 0


def test_bool_binary_map_uses_lowercase_keys():
    from shared.data.categorical_preprocessing import encode_binary_text_series

    encoded, ok, mapping = encode_binary_text_series(
        pd.Series([True, False, True]),
    )
    assert ok
    assert list(encoded) == [1, 0, 1]
    assert mapping == {'true': 1, 'false': 0}


def test_reuse_binary_decodes_legacy_capitalized_true_false_keys():
    """Object-typed external values must match bool-fit maps (incl. legacy keys)."""
    train = pd.DataFrame({'flag': [True, False, True, False], 'y': [0, 1, 0, 1]})
    _, report = prepare_dataframe_for_ml(train, protected_columns=['y'])
    spec = report['encoding_spec']
    assert 'flag' in spec.get('binary', {})
    assert set(spec['binary']['flag']) == {'true', 'false'}

    # Legacy capitalized keys from older encoding specs must still decode.
    legacy_spec = dict(spec)
    legacy_spec['binary'] = {'flag': {'True': 1, 'False': 0}}
    external = pd.DataFrame({
        'flag': ['True', 'False', 'true', '?', 'False'],
        'y': [0, 1, 0, 1, 0],
    })
    out, reuse_report = prepare_dataframe_for_ml(
        external, protected_columns=['y'], reuse_encoding_spec=legacy_spec,
    )
    assert list(out['flag'].iloc[:3].astype(float)) == [1.0, 0.0, 1.0]
    assert pd.isna(out['flag'].iloc[3])
    assert float(out['flag'].iloc[4]) == 0.0
    assert reuse_report.get('unseen_categories', {}).get('flag', 0) == 1


def test_one_hot_without_strip_safety_net_still_unique_names():
    """If colliding sanitized names somehow remain, columns stay unique."""
    from shared.data.categorical_preprocessing import _one_hot_column

    df = pd.DataFrame({'dm': ['no', '\tno', 'yes']})
    # Bypass strip: call one-hot on raw colliding categories
    result, _encoder = _one_hot_column(df.copy(), 'dm', max_categories=25)
    assert not result.columns.duplicated().any()
    assert result.shape[0] == 3
