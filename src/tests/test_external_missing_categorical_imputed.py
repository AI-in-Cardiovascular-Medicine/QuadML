# -*- coding: utf-8 -*-
"""A missing external value in a one-hot categorical is imputed (dummies
missing) when training had no missing values, and uses training's own missing
category when it had; missing values are not counted as unseen categories."""
import numpy as np
import pandas as pd

from shared.data.categorical_preprocessing import prepare_dataframe_for_ml


def _encode(train_has_missing):
    rng = np.random.RandomState(0)
    n = 60
    train = pd.DataFrame({
        'x': rng.randn(n),
        'site': rng.choice(['A', 'B', 'C'], n),
        'y': rng.randint(0, 2, n),
    })
    if train_has_missing:
        train.loc[:4, 'site'] = np.nan
    external = pd.DataFrame({'x': [0.1, 0.2, 0.3], 'site': ['A', np.nan, 'Z'], 'y': [0, 1, 0]})
    _, report = prepare_dataframe_for_ml(train, ['y'], max_onehot_categories=5, drop_identifiers=False)
    ext, ext_report = prepare_dataframe_for_ml(
        external, ['y'], max_onehot_categories=5, drop_identifiers=False,
        reuse_encoding_spec=report['encoding_spec'],
    )
    return ext.filter(like='site_'), ext_report


def test_missing_imputed_when_training_had_no_missing():
    dummies, report = _encode(train_has_missing=False)
    assert dummies.iloc[1].isna().all()                  # missing, imputed later
    assert dummies.iloc[0].tolist() == [1.0, 0.0, 0.0]   # known category
    assert dummies.iloc[2].tolist() == [0.0, 0.0, 0.0]   # unseen 'Z' gives all zero
    assert report['unseen_categories'] == {'site': 1}    # only 'Z', not the missing value


def test_missing_uses_training_missing_category():
    dummies, _ = _encode(train_has_missing=True)
    assert 'site_nan' in dummies.columns
    assert dummies.iloc[1]['site_nan'] == 1.0
    assert not dummies.iloc[1].isna().any()
