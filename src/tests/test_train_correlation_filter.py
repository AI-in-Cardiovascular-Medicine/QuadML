# -*- coding: utf-8 -*-
"""Correlation filter: a pipeline step fitted inside CV (training rows only)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
_CLASS_DIR = os.path.join(_CODE_DIR, 'classification')
for _path in (_CODE_DIR, _SURVIVAL_DIR, _CLASS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.data.correlation_methods import (  # noqa: E402
    CorrelationAnalyzer,
    CorrelationFilterTransformer,
    correlation_min_periods,
    correlation_target,
    feature_correlation_matrix,
)
from shared.gui.feature_selection_gui import FeatureSelectionGUI  # noqa: E402
from survival_config import DEFAULT_SURVIVAL_CONFIG  # noqa: E402


def _make_redundant_frames(n_train=40, n_test=20, n_ext=15, seed=0):
    """Train/test/external with one near-duplicate column and a clear outcome link."""
    rng = np.random.default_rng(seed)
    good = rng.normal(size=n_train)
    noise = rng.normal(scale=0.01, size=n_train)
    junk = rng.normal(size=n_train)
    # good predicts y; dup is nearly identical to good (redundant); junk unrelated
    y = good + rng.normal(scale=0.05, size=n_train)
    X_train = pd.DataFrame({
        'good': good,
        'dup': good + noise,
        'junk': junk,
    })
    y_train = pd.Series(y, name='y')

    def _holdout(n, offset):
        g = rng.normal(size=n) + offset
        return pd.DataFrame({
            'good': g,
            'dup': g + rng.normal(scale=0.01, size=n),
            'junk': rng.normal(size=n),
        })

    X_test = _holdout(n_test, 0.1)
    X_external = _holdout(n_ext, -0.1)
    return X_train, X_test, X_external, y_train


def _fit_filter(X, y, method='pearson', threshold=0.95, report_folder=None):
    return CorrelationFilterTransformer(method, threshold, report_folder).fit(X, y)


def test_filter_drops_same_columns_on_test_and_external(tmp_path):
    X_train, X_test, X_external, y_train = _make_redundant_frames()
    out = tmp_path / 'correlation_analysis'
    filt = _fit_filter(X_train, y_train, report_folder=str(out))

    # Keep-rule prefers the feature closer to y (= good)
    assert filt.removed_features_ == ['dup']
    X_tr2, X_te2, X_ex2 = (filt.transform(X) for X in (X_train, X_test, X_external))
    assert list(X_tr2.columns) == list(X_te2.columns) == list(X_ex2.columns) == ['good', 'junk']
    assert list(filt.get_feature_names_out()) == ['good', 'junk']
    np.testing.assert_array_equal(filt.transform(X_test.to_numpy()), X_te2.to_numpy())
    assert (out / 'pearson_removed_features.txt').is_file()
    assert (out / 'pearson_correlation_matrix.csv').is_file()


def test_no_report_files_without_report_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X_train, _, _, y_train = _make_redundant_frames()
    _fit_filter(X_train, y_train)
    assert not any(tmp_path.iterdir())


def test_high_threshold_removes_nothing():
    X_train, _, _, y_train = _make_redundant_frames()
    X_train = X_train.copy()
    X_train['dup'] = X_train['good'] * 0.2 + np.random.default_rng(1).normal(size=len(X_train))
    assert _fit_filter(X_train, y_train, threshold=0.999).removed_features_ == []


def test_spearman_method_writes_spearman_artifacts(tmp_path):
    X_train, _, _, y_train = _make_redundant_frames()
    out = tmp_path / 'corr_spearman'
    assert _fit_filter(X_train, y_train, method='spearman', report_folder=str(out)).removed_features_
    assert (out / 'spearman_removed_features.txt').is_file()
    assert (out / 'spearman_correlation_matrix.csv').is_file()
    assert not (out / 'pearson_removed_features.txt').exists()


def test_target_correlation_uses_pairwise_complete_rows():
    # A missing value in the feature or the outcome must not make the
    # association undefined (which would fall back to variance).
    X_train, _, _, y_train = _make_redundant_frames()
    X_train = X_train.copy()
    X_train.loc[0, 'good'] = np.nan
    y_train = y_train.copy()
    y_train.iloc[1] = np.nan
    X_train['dup'] = X_train['dup'] * 10  # higher variance: variance fallback would keep dup
    corrs = CorrelationAnalyzer()._calculate_target_correlations(X_train, y_train, method='pearson')
    assert np.isfinite(corrs['good']['correlation'])
    assert corrs['good']['correlation'] > 0.9
    assert _fit_filter(X_train, y_train).removed_features_ == ['dup']


def test_undefined_association_falls_back_to_variance():
    X = pd.DataFrame({'a': np.r_[np.zeros(20), np.ones(20)], 'b': np.r_[np.zeros(20), np.ones(20) * 3]})
    y = pd.Series(np.ones(40))  # constant outcome: association undefined for both
    assert _fit_filter(X, y).removed_features_ == ['a']


def test_survival_outcome_keeps_duration_and_event():
    y = pd.DataFrame({'event': [1, 0, 1], 'duration': [5.0, 7.0, 9.0]})
    target = correlation_target(y)
    np.testing.assert_array_equal(target['duration'].to_numpy(), [5.0, 7.0, 9.0])
    np.testing.assert_array_equal(target['event'].to_numpy(), [1.0, 0.0, 1.0])
    structured = np.array([(True, 5.0), (False, 7.0)], dtype=[('event', '?'), ('duration', '<f8')])
    np.testing.assert_array_equal(correlation_target(structured)['event'].to_numpy(), [1.0, 0.0])
    np.testing.assert_array_equal(correlation_target(pd.Series(['x', 'y', 'x'])).to_numpy(), [0, 1, 0])


def test_survival_association_depends_on_event_status():
    # Feature orders event times perfectly; censored rows get unrelated values.
    rng = np.random.default_rng(1)
    n = 80
    duration = rng.uniform(1, 100, size=n)
    event = rng.random(n) < 0.5
    risk = np.where(event, -duration, rng.normal(scale=50, size=n))
    X = pd.DataFrame({'risk': risk})
    analyzer = CorrelationAnalyzer()
    with_status = analyzer._calculate_target_correlations(
        X, pd.DataFrame({'duration': duration, 'event': event.astype(int)}), method='pearson',
    )['risk']
    all_events = analyzer._calculate_target_correlations(
        X, pd.DataFrame({'duration': duration, 'event': np.ones(n, dtype=int)}), method='pearson',
    )['risk']
    assert with_status['correlation'] < 0  # higher value, shorter survival
    assert not np.isclose(with_status['correlation'], all_events['correlation'])
    assert with_status['measure'].startswith("Somers' D")


def test_survival_filter_keeps_member_associated_with_events():
    rng = np.random.default_rng(2)
    n = 60
    duration = rng.uniform(1, 100, size=n)
    event = np.ones(n, dtype=int)
    strong = -duration
    weak = strong + rng.normal(scale=4.0, size=n)  # r is about 0.99 with strong, lower C
    X = pd.DataFrame({'weak': weak * 10, 'strong': strong})  # weak has the higher variance
    y = pd.DataFrame({'duration': duration, 'event': event})
    assert _fit_filter(X, y).removed_features_ == ['weak']
    # No events: association undefined, so the higher-variance member is kept.
    assert _fit_filter(X, y.assign(event=0)).removed_features_ == ['strong']


def test_filter_is_fitted_per_fold_inside_cv():
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_validate
    from sklearn.pipeline import Pipeline

    X_train, _, _, y_train = _make_redundant_frames(n_train=60)
    X_train = X_train.copy()
    # dup is redundant with good only in rows 0-39: only the third fold trains on just those.
    X_train.loc[40:, 'dup'] = np.random.default_rng(3).normal(size=20)
    pipe = Pipeline([('correlation_filter', CorrelationFilterTransformer('pearson', 0.9)), ('model', LinearRegression())])
    res = cross_validate(pipe, X_train, y_train, cv=KFold(3), return_estimator=True)
    removed = [est.named_steps['correlation_filter'].removed_features_ for est in res['estimator']]
    assert removed[:2] == [[], []]
    assert len(removed[2]) == 1 and removed[2][0] in ('good', 'dup')


def test_report_matches_final_pipeline_fit(tmp_path):
    from shared.data.data_clean import build_pre_imputation_steps, write_correlation_filter_report

    X_train, _, _, y_train = _make_redundant_frames()
    settings = {'method': 'pearson', 'threshold': 0.95}
    removed = write_correlation_filter_report(
        X_train, y_train, settings, str(tmp_path), method='Interquartile Range',
    )
    steps, _ = build_pre_imputation_steps(method='Interquartile Range', correlation=settings)
    assert [n for n, _ in steps] == ['outlier_feature', 'correlation_filter']
    from sklearn.pipeline import Pipeline

    fitted = Pipeline(steps).fit(X_train, y_train)
    assert removed == fitted.named_steps['correlation_filter'].removed_features_ == ['dup']
    assert (tmp_path / 'pearson_removed_features.txt').is_file()


def test_no_correlation_step_when_disabled():
    from shared.data.data_clean import build_pre_imputation_steps

    assert build_pre_imputation_steps(correlation=None) == ([], False)


def test_survival_default_correlation_off():
    assert DEFAULT_SURVIVAL_CONFIG.get('correlation_analysis') is False


def test_fs_guides_point_to_data_cleaning_train_only():
    clf = FeatureSelectionGUI.get_classification_decision_guide()
    reg = FeatureSelectionGUI.get_regression_decision_guide()
    surv = FeatureSelectionGUI.get_survival_decision_guide()
    for text in (clf, reg):
        assert 'below the method list' not in text
        assert 'Data Cleaning' in text
        assert 'train' in text.lower()
        assert 'Correlation Analysis — Spearman' not in text
        assert 'OPTIONAL PRE-FILTER' in text
    assert 'Data Cleaning' in surv
    assert 'train' in surv.lower()


def test_correlation_min_periods_floor():
    assert correlation_min_periods(0) == 10
    assert correlation_min_periods(40) == 10
    assert correlation_min_periods(100) == 10
    assert correlation_min_periods(200) == 20


def test_sparse_two_row_overlap_not_dropped_as_perfect_corr():
    """Labs measured on disjoint subgroups can share 2 rows with |r|=1."""
    n = 100
    rng = np.random.default_rng(0)
    lab_a = np.full(n, np.nan)
    lab_b = np.full(n, np.nan)
    # Disjoint blocks + exactly two shared rows (perfect line gives |r|=1 if min_periods=1).
    lab_a[:40] = rng.normal(size=40)
    lab_b[60:] = rng.normal(size=40)
    lab_a[0], lab_a[1] = 1.0, 2.0
    lab_b[0], lab_b[1] = 10.0, 20.0
    X = pd.DataFrame({
        'labA': lab_a,
        'labB': lab_b,
        'dense': rng.normal(size=n),
    })
    y = pd.Series(rng.normal(size=n))

    corr, n_pair = feature_correlation_matrix(X, method='pearson')
    assert correlation_min_periods(n) == 10
    assert int(n_pair.loc['labA', 'labB']) == 2
    assert pd.isna(corr.loc['labA', 'labB'])

    _, removed = CorrelationAnalyzer().remove_highly_correlated_features(
        X, threshold=0.95, method='pearson', y=y,
    )
    assert 'labA' not in removed and 'labB' not in removed
    assert _fit_filter(X, y, threshold=0.95).removed_features_ == []


def test_high_corr_pairs_include_n_pairwise(tmp_path):
    X_train, _, _, y_train = _make_redundant_frames()
    out = tmp_path / 'corr_npair'
    results = CorrelationAnalyzer(str(out)).pearson_correlation(
        X_train, y_train, threshold=0.95, save_results=True,
    )
    assert results['high_correlation_pairs']
    for pair in results['high_correlation_pairs']:
        assert 'n_pairwise' in pair
        assert pair['n_pairwise'] >= correlation_min_periods(len(X_train))
    csv_path = out / 'pearson_high_correlations.csv'
    assert csv_path.is_file()
    assert 'n_pairwise' in pd.read_csv(csv_path).columns

