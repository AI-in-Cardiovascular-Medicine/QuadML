# -*- coding: utf-8 -*-
"""DataLoader must keep real target/feature names (e.g. median_house_value)."""
from __future__ import annotations

import os
import sys
import tempfile

import pandas as pd

_CODE_DIR = __file__.replace('\\', '/').rsplit('/tests/', 1)[0]
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


def test_is_unwanted_keeps_median_house_value():
    from shared.data.data_reading import DataLoader

    loader = DataLoader('dummy.csv', clean_unwanted_columns=True)
    assert loader._is_unwanted_column('median_house_value') is False
    assert loader._is_unwanted_column('mean_radius') is False
    assert loader._is_unwanted_column('total_bedrooms') is False
    assert loader._is_unwanted_column('SalePrice') is False
    assert loader._is_unwanted_column('value') is False
    assert loader._is_unwanted_column('Unnamed: 0') is True
    assert loader._is_unwanted_column('unnamed') is True
    assert loader._is_unwanted_column('index') is True
    # Numeric header alone is not junk; content decides at cleanup time.
    assert loader._is_unwanted_column('0') is False
    assert loader._is_unwanted_column('550') is False


def test_dataloader_preserves_california_housing_target(tmp_path):
    from shared.data.data_reading import DataLoader

    path = tmp_path / 'housing.csv'
    df = pd.DataFrame({
        'longitude': [-117.0, -118.0],
        'medianIncome': [3.2, 4.1],
        'median_house_value': [103000, 382100],
        'Unnamed: 0': [0, 1],
    })
    df.to_csv(path, index=False)

    loaded = DataLoader(str(path), clean_unwanted_columns=True)()
    assert 'median_house_value' in loaded.columns
    assert 'Unnamed: 0' not in loaded.columns


def test_numeric_header_index_like_values_are_dropped():
    from shared.data.data_reading import DataLoader

    df = pd.DataFrame({
        '0': [0, 1, 2],
        'age': [10, 20, 30],
        'label': ['a', 'b', 'a'],
    })
    loaded = DataLoader(df, clean_unwanted_columns=True)()
    assert list(loaded.columns) == ['age', 'label']


def test_numeric_feature_headers_are_kept():
    from shared.data.data_reading import DataLoader

    # Spectra / gene-ID style headers with real feature values (not 0..n-1).
    df = pd.DataFrame({
        '400': [0.12, 0.18, 0.11],
        '500': [0.44, 0.41, 0.47],
        '600': [0.09, 0.10, 0.08],
        'label': [0, 1, 0],
    })
    loaded = DataLoader(df, clean_unwanted_columns=True)()
    assert list(loaded.columns) == ['400', '500', '600', 'label']


def test_numeric_year_header_with_feature_values_is_kept():
    from shared.data.data_reading import DataLoader

    df = pd.DataFrame({
        '2020': [1.5, 2.0, 1.0],
        'outcome': [0, 1, 0],
    })
    loaded = DataLoader(df, clean_unwanted_columns=True)()
    assert '2020' in loaded.columns
    assert 'outcome' in loaded.columns


def test_suggest_target_prefers_median_house_value():
    from shared.data.data_clean import score_column_as_target_name, suggest_target_column_name

    df = pd.DataFrame({
        'longitude': [-117.0, -118.0, -119.0, -120.0] * 5,
        'latitude': [32.0, 33.0, 34.0, 35.0] * 5,
        'medianIncome': [3.2, 4.1, 5.0, 2.5] * 5,
        'median_house_value': list(range(100000, 100020)),
    })
    assert score_column_as_target_name('median_house_value') >= 12
    assert suggest_target_column_name(df, mode='regression') == 'median_house_value'


def test_saleprice_camelcase_tokens_score():
    from shared.data.data_clean import score_column_as_target_name

    assert score_column_as_target_name('SalePrice') >= 12


def test_regression_ignores_text_type_prefers_saleprice():
    """Mode dtype filter before name: text 'type' must not win in regression."""
    from shared.data.data_clean import suggest_target_column_name

    n = 30
    df = pd.DataFrame({
        'type': ['A', 'B'] * (n // 2),
        'age': list(range(n)),
        'SalePrice': [100000 + i * 1000 for i in range(n)],
    })
    assert suggest_target_column_name(df, mode='regression') == 'SalePrice'


def test_classification_ignores_continuous_score_prefers_disease():
    """Continuous risk_score must not beat a binary disease label."""
    from shared.data.data_clean import suggest_target_column_name

    n = 40
    df = pd.DataFrame({
        'risk_score': [float(i) for i in range(n)],
        'disease': ['yes', 'no'] * (n // 2),
        'age': list(range(20, 20 + n)),
    })
    assert suggest_target_column_name(df, mode='classification') == 'disease'


def test_regression_allows_nearly_unique_continuous_target():
    """A fully unique continuous y is suggested; no nunique <= 0.9n cap skips it."""
    from shared.data.data_clean import suggest_target_column_name

    n = 20
    df = pd.DataFrame({
        'age': list(range(30, 30 + n)),  # also continuous, weaker name
        'sale_price': [float(i) for i in range(n)],  # nunique == n (> 0.9n)
    })
    assert suggest_target_column_name(df, mode='regression') == 'sale_price'


def test_real_california_housing_file_if_present():
    path = r'l:\Giovani DataSets\regression\california_housing\california_housing_train.xlsx'
    if not os.path.isfile(path):
        return
    from shared.data.data_reading import DataLoader
    from shared.data.data_clean import suggest_target_column_name

    loaded = DataLoader(path, clean_unwanted_columns=True)()
    assert 'median_house_value' in list(loaded.columns)
    assert suggest_target_column_name(loaded, mode='regression') == 'median_house_value'
