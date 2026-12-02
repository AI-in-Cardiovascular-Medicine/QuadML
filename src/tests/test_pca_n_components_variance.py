"""Tests for PCA fixed-count vs variance-retained n_components (all task modes)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from shared.pipeline.feature_selector import (
    FeatureSelector,
    FEATURE_SELECTION_UI_STRIP_KEYS,
    PCA_N_COMPONENTS_MODE_COUNT,
    PCA_N_COMPONENTS_MODE_VARIANCE,
    format_pca_n_components_summary,
    is_pca_variance_n_components,
    merge_feature_selection_params,
    parse_pca_n_components_value,
    parse_pca_variance_value,
    resolve_pca_n_components_from_params,
)


def test_parse_pca_variance_accepts_percent_and_fraction():
    assert parse_pca_variance_value(0.95) == pytest.approx(0.95)
    assert parse_pca_variance_value(95) == pytest.approx(0.95)
    assert parse_pca_variance_value('95%') == pytest.approx(0.95)


def test_parse_pca_variance_rejects_out_of_range():
    with pytest.raises(ValueError):
        parse_pca_variance_value(1.0)
    with pytest.raises(ValueError):
        parse_pca_variance_value(0.4)


def test_merge_feature_selection_params_pca_variance_mode():
    merged = merge_feature_selection_params(
        'Principal Component Analysis',
        {
            'pca_n_components_mode': PCA_N_COMPONENTS_MODE_VARIANCE,
            'n_components': 95,
        },
    )
    assert merged['n_features'] == pytest.approx(0.95)
    assert 'pca_n_components_mode' in merged


def test_merge_feature_selection_params_pca_count_mode():
    merged = merge_feature_selection_params(
        'Principal Component Analysis',
        {
            'pca_n_components_mode': PCA_N_COMPONENTS_MODE_COUNT,
            'n_components': '7',
        },
    )
    assert merged['n_features'] == 7


def test_strip_keys_include_pca_mode():
    assert 'pca_n_components_mode' in FEATURE_SELECTION_UI_STRIP_KEYS


def test_format_pca_summary():
    assert format_pca_n_components_summary({
        'pca_n_components_mode': PCA_N_COMPONENTS_MODE_VARIANCE,
        'n_components': 0.95,
    }) == '95% variance'
    assert format_pca_n_components_summary({
        'pca_n_components_mode': PCA_N_COMPONENTS_MODE_COUNT,
        'n_components': 5,
    }) == '5 components'


def test_feature_selector_pca_variance_fit():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        rng.normal(size=(40, 8)),
        columns=[f'f{i}' for i in range(8)],
    )
    selector = FeatureSelector(
        'Principal Component Analysis',
        n_features=0.95,
        task_type='regression',
    )
    assert is_pca_variance_n_components(selector.n_features)
    selector.fit(X, y=rng.normal(size=40))
    assert isinstance(selector.selector, PCA)
    assert selector.selector.n_components_ <= 8
    assert selector.selector.n_components_ >= 1
    selected = selector.get_selected_features(X)
    assert len(selected) == selector.selector.n_components_
    assert all(name in X.columns for name in selected)


def test_resolve_pca_n_components_from_params():
    assert resolve_pca_n_components_from_params({
        'pca_n_components_mode': PCA_N_COMPONENTS_MODE_COUNT,
        'n_components': 'max',
    }) == 'max'
    assert parse_pca_n_components_value(5, PCA_N_COMPONENTS_MODE_COUNT) == 5
