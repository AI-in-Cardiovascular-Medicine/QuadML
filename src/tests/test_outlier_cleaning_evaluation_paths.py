# -*- coding: utf-8 -*-
"""With in-CV outlier cleaning and correlation filter, every evaluation / export path
gives the same predictions as the fitted pipeline (masking applied, column drops
honoured, row samplers skipped at prediction)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402

from shared.data.data_clean import SampleOutlierSampler  # noqa: E402

CLEANING = {
    'feature-level (IQR)': dict(cleaning_feature_level_method='Interquartile Range'),
    'column missing threshold': dict(
        cleaning_feature_level_method='Interquartile Range',
        cleaning_run_kwargs={'col_missing_pct_enabled': True, 'col_missing_pct': 10.0},
    ),
    'sample-level (Isolation Forest)': dict(cleaning_feature_level_method='Isolation Forest'),
    'correlation filter': dict(correlation={'method': 'pearson', 'threshold': 0.95}),
    'outliers + correlation filter': dict(
        cleaning_feature_level_method='Isolation Forest',
        cleaning_run_kwargs={'col_missing_pct_enabled': True, 'col_missing_pct': 10.0},
        correlation={'method': 'spearman', 'threshold': 0.95},
    ),
}


def _data(n=300, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=['a', 'b', 'c'])
    X['a2'] = X['a'] + rng.normal(scale=0.01, size=n)  # redundant: dropped by the correlation filter
    X.loc[:60, 'c'] = np.nan  # 20% missing: dropped by the column threshold
    X_test = pd.DataFrame(rng.normal(size=(60, 3)), columns=['a', 'b', 'c'])
    X_test['a2'] = X_test['a'] + rng.normal(scale=0.01, size=60)
    X_test.iloc[:10, 0] = 40.0  # gross outliers, masked by the feature-level rule
    return X, X_test, rng


def _pipeline_class(module):
    return next(c for c in vars(module).values() if isinstance(c, type) and hasattr(c, 'get_pipeline'))


@pytest.mark.parametrize('cleaning', list(CLEANING))
def test_classification_evaluation_matches_pipeline(cleaning):
    import classification.search_classification as sc

    X, X_test, _ = _data()
    y = pd.Series((X['a'] + X['b'] > 0).astype(int))
    pipe = _pipeline_class(sc).get_pipeline(
        'median', 'Simple Imputation', {}, 'Standard Scaler', {}, 'None', {},
        LogisticRegression(), 3, **CLEANING[cleaning],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        imputed = sc.impute_feature_frame(pipe, X_test, X_test.columns)
        _, proba = sc.predict_labels_and_proba_from_imputed(pipe, imputed)
        np.testing.assert_allclose(proba, pipe.predict_proba(X_test))


@pytest.mark.parametrize('cleaning', list(CLEANING))
def test_regression_feature_export_follows_pipeline(cleaning):
    import regression.search_regression as sr

    X, X_test, rng = _data()
    y = X['a'] * 2 + rng.normal(size=len(X))
    pipe = _pipeline_class(sr).get_pipeline(
        'median', 'Simple Imputation', {}, 'Standard Scaler', {}, 'None', {},
        LinearRegression(), 3, **CLEANING[cleaning],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        imputed = sr.impute_feature_frame(pipe, X_test)
    expected = X_test
    for name in ('outlier_feature', 'correlation_filter'):
        if name in pipe.named_steps:
            expected = pipe.named_steps[name].transform(expected)
    np.testing.assert_allclose(imputed.to_numpy(), np.asarray(pipe.named_steps['imputation_method'].transform(expected)))
    if 'col_missing_pct_enabled' in str(CLEANING[cleaning]):
        assert 'c' not in imputed.columns
    if 'correlation' in CLEANING[cleaning]:
        assert len({'a', 'a2'} & set(imputed.columns)) == 1


@pytest.mark.parametrize('cleaning', list(CLEANING))
def test_survival_curves_and_risk_follow_pipeline(cleaning):
    from survival_estimator import SurvivalMainPipeline, build_survival_estimator
    from survival_metrics import predict_risk_and_survival_curves

    X, X_test, rng = _data()
    y = pd.DataFrame({'duration': rng.exponential(100, len(X)) + 1, 'event': rng.randint(0, 2, len(X))})
    pipe = SurvivalMainPipeline.get_pipeline(
        'median', 'Simple Imputation', {}, 'Standard Scaler', {}, 'None', {},
        build_survival_estimator('Cox Proportional Hazards'), 3, 'duration', 'event',
        **CLEANING[cleaning],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        risk, surv = predict_risk_and_survival_curves(pipe, X_test, [50.0, 100.0])
        assert surv is not None and np.shape(surv) == (len(X_test), 2)
        np.testing.assert_allclose(risk, pipe.predict(X_test))


@pytest.mark.parametrize('cleaning', list(CLEANING))
def test_interpretability_model_input_follows_pipeline(cleaning):
    import classification.search_classification as sc
    from shared.interpretability.interpretability_pipeline import transform_to_model_input

    X, X_test, _ = _data()
    y = pd.Series((X['a'] + X['b'] > 0).astype(int))
    pipe = _pipeline_class(sc).get_pipeline(
        'median', 'Simple Imputation', {}, 'Standard Scaler', {}, 'None', {},
        LogisticRegression(), 3, **CLEANING[cleaning],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        X_model = transform_to_model_input(pipe, X_test)
        np.testing.assert_allclose(
            pipe.named_steps['classifier'].predict_proba(X_model.to_numpy()),
            pipe.predict_proba(X_test),
        )


def test_sample_sampler_keeps_settings_through_clone():
    sampler = clone(SampleOutlierSampler(sample_level_method='Isolation Forest', contamination=0.2))
    assert sampler.method_kwargs == {'contamination': 0.2}


def test_normalizer_export_with_column_threshold_explains_model_inputs():
    # Normalizer exports every pre-scale column; a column dropped by the outlier
    # step is not expected back, so the Normalizer padding check does not refuse.
    import classification.search_classification as sc
    from shared.interpretability.interpretability_pipeline import transform_to_model_input

    X, _, _ = _data()
    X['d'] = np.random.RandomState(1).normal(size=len(X))
    y = pd.Series((X['a'] + X['b'] > 0).astype(int))
    pipe = _pipeline_class(sc).get_pipeline(
        'median', 'Simple Imputation', {}, 'Normalizer', {}, 'Select K Best', {},
        LogisticRegression(), 2, **CLEANING['column missing threshold'],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        imputed = sc.impute_feature_frame(pipe, X)
        export, _ = sc.build_selected_features_export(pipe, imputed, y)
        X_export = export[[c for c in export.columns if c in imputed.columns]]
        assert 'c' not in X_export.columns
        X_model = transform_to_model_input(pipe, X_export)
        np.testing.assert_allclose(
            pipe.named_steps['classifier'].predict_proba(X_model.to_numpy()),
            pipe.predict_proba(X),
        )


@pytest.mark.parametrize('cleaning', list(CLEANING))
def test_survival_interpretability_model_input_follows_pipeline(cleaning):
    from survival_estimator import SurvivalMainPipeline, build_survival_estimator
    from survival_interpretability_pipeline import transform_survival_to_model_input

    X, X_test, rng = _data()
    y = pd.DataFrame({'duration': rng.exponential(100, len(X)) + 1, 'event': rng.randint(0, 2, len(X))})
    pipe = SurvivalMainPipeline.get_pipeline(
        'median', 'Simple Imputation', {}, 'Standard Scaler', {}, 'None', {},
        build_survival_estimator('Cox Proportional Hazards'), 3, 'duration', 'event',
        **CLEANING[cleaning],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        X_model = transform_survival_to_model_input(pipe, X_test)
        np.testing.assert_allclose(
            pipe.named_steps['survival_model'].predict(X_model.to_numpy()), pipe.predict(X_test),
        )


def test_normalizer_export_with_correlation_filter_explains_model_inputs():
    import classification.search_classification as sc
    from shared.interpretability.interpretability_pipeline import transform_to_model_input

    X, _, _ = _data()
    y = pd.Series((X['a'] + X['b'] > 0).astype(int))
    pipe = _pipeline_class(sc).get_pipeline(
        'median', 'Simple Imputation', {}, 'Normalizer', {}, 'Select K Best', {},
        LogisticRegression(), 2, **CLEANING['correlation filter'],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        imputed = sc.impute_feature_frame(pipe, X)
        export, _ = sc.build_selected_features_export(pipe, imputed, y)
        X_export = export[[c for c in export.columns if c in imputed.columns]]
        assert len({'a', 'a2'} & set(X_export.columns)) == 1
        X_model = transform_to_model_input(pipe, X_export)
        np.testing.assert_allclose(
            pipe.named_steps['classifier'].predict_proba(X_model.to_numpy()),
            pipe.predict_proba(X),
        )


def _exported_iqr_pipeline():
    import classification.search_classification as sc

    X, X_test, _ = _data()
    y = pd.Series((X['a'] + X['b'] > 0).astype(int))
    pipe = _pipeline_class(sc).get_pipeline(
        'median', 'Simple Imputation', {}, 'Standard Scaler', {}, 'None', {},
        LogisticRegression(), 3, **CLEANING['feature-level (IQR)'],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pipe.fit(X, y)
        exported = sc.impute_feature_frame(pipe, X_test)
    return pipe, X_test, exported


def test_exported_table_reproduces_pipeline_predictions():
    # The exported table, turned into explainer input, reproduces the pipeline's predictions.
    from shared.interpretability.interpretability_pipeline import transform_to_model_input

    pipe, X_test, exported = _exported_iqr_pipeline()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        X_model = transform_to_model_input(pipe, exported, imputed_input=True)
        np.testing.assert_allclose(
            pipe.named_steps['classifier'].predict_proba(X_model.to_numpy()),
            pipe.predict_proba(X_test),
        )


def test_exported_value_outside_fences_is_not_masked_again():
    # Iterative Imputation can export values beyond the IQR fences; the model saw
    # them, so the explainer input must keep them instead of re-masking and re-imputing.
    from shared.interpretability.interpretability_pipeline import transform_to_model_input

    pipe, _, exported = _exported_iqr_pipeline()
    exported = exported.copy()
    exported.iloc[20, exported.columns.get_loc('b')] = 25.0  # far outside the fences
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        kept = transform_to_model_input(pipe, exported, imputed_input=True)
        replayed = transform_to_model_input(pipe, exported)
        scaler = pipe.named_steps['scaling_method']
        expected = scaler.transform(exported[list(kept.columns)])
    np.testing.assert_allclose(kept.to_numpy(), np.asarray(expected))
    assert not np.isclose(kept.iloc[20]['b'], replayed.iloc[20]['b'])
