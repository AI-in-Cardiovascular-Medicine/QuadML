# -*- coding: utf-8 -*-
"""Matrix Completion imputes new rows from the training low-rank structure (ridge
fold-in), so a row's imputation does not depend on the other rows in its batch
and a single external row is imputed from its own observed values."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.pipeline.imputation import imputation  # noqa: E402


def _data(seed=0, n=300, p=10):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 3)) @ rng.normal(size=(3, p)) + 0.2 * rng.normal(size=(n, p))
    X = pd.DataFrame(X, columns=[f'x{i}' for i in range(p)])
    train, test = X.iloc[:200].copy(), X.iloc[200:].copy()
    train = train.mask(rng.rand(*train.shape) < 0.15)
    return train, test, rng


def _fit(train):
    return imputation(method='Matrix Completion').fit(train)


def test_row_imputation_independent_of_batch():
    train, test, _ = _data()
    imp = _fit(train)
    batch = test.copy()
    batch.iloc[0, 2] = np.nan
    alone = imp.transform(batch.iloc[[0]])[0, 2]
    assert imp.transform(batch)[0, 2] == alone
    assert imp.transform(batch.iloc[:5])[0, 2] == alone


def test_single_row_uses_its_observed_values():
    train, test, rng = _data()
    imp = _fit(train)
    hidden = test.mask(rng.rand(*test.shape) < 0.2)
    mask = hidden.isna().to_numpy()
    rows = np.vstack([imp.transform(hidden.iloc[[i]]) for i in range(len(hidden))])
    err_fold_in = np.abs(rows - test.to_numpy())[mask].mean()
    err_mean = np.abs(np.broadcast_to(train.mean().to_numpy(), test.shape) - test.to_numpy())[mask].mean()
    assert err_fold_in < 0.5 * err_mean


def test_observed_values_kept_and_empty_rows_get_training_means():
    train, test, _ = _data()
    imp = _fit(train)
    batch = test.iloc[:3].copy()
    batch.iloc[0, 1] = np.nan
    out = imp.transform(batch)
    np.testing.assert_allclose(out[0, [0, 2, 3]], batch.iloc[0, [0, 2, 3]])
    empty = imp.transform(test.iloc[:2] * np.nan)
    np.testing.assert_allclose(empty, np.broadcast_to(train.mean().to_numpy(), (2, test.shape[1])))


def test_fully_observed_training_and_pickling():
    train, test, _ = _data()
    imp = _fit(train.fillna(train.mean()))
    restored = pickle.loads(pickle.dumps(imp))
    batch = test.iloc[:4].copy()
    batch.iloc[1, 3] = np.nan
    np.testing.assert_allclose(restored.transform(batch), imp.transform(batch))
    assert not np.isnan(imp.transform(batch)).any()


def test_interpretability_model_input_with_matrix_completion():
    # Interpretability must not call fit_transform on the fitted imputer's settings dict
    # ("'dict' object has no attribute 'fit_transform'") for classification/regression.
    import warnings

    from sklearn.linear_model import LogisticRegression, Ridge

    import classification.search_classification as sc
    import regression.search_regression as sr
    from shared.interpretability.interpretability_pipeline import transform_to_model_input

    train, _, _ = _data()
    y_cls = (train['x0'].fillna(0) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cls = sc.MainPipeline.get_pipeline(
            'median', 'Matrix Completion', {}, 'Standard Scaler', {}, 'None', {}, LogisticRegression(), 5,
        ).fit(train, y_cls)
        np.testing.assert_allclose(
            cls.named_steps['classifier'].predict_proba(transform_to_model_input(cls, train).to_numpy()),
            cls.predict_proba(train),
        )
        reg = sr.MainPipeline.get_pipeline(
            'median', 'Matrix Completion', {}, 'Standard Scaler', {}, 'None', {}, Ridge(), 5,
        ).fit(train, train['x1'].fillna(0))
        np.testing.assert_allclose(
            reg.named_steps['regressor'].predict(transform_to_model_input(reg, train).to_numpy()),
            reg.predict(train),
        )
