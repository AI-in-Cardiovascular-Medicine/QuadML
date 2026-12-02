# -*- coding: utf-8 -*-
"""Unit tests for FeatureOutlierTransformer / SampleOutlierSampler."""
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from shared.data.data_clean import (
    FeatureOutlierTransformer,
    SampleOutlierSampler,
    build_outlier_cleaning_pipeline_steps,
    make_outlier_cleaning_estimators,
)


def _frame(values, columns=('f0', 'f1'), index=None):
    return pd.DataFrame(values, columns=list(columns), index=index)


class TestFeatureOutlierTransformer(unittest.TestCase):
    def test_iqr_bounds_fit_on_train_only_mask_holdout(self):
        rng = np.random.RandomState(0)
        train = _frame(rng.randn(200, 2))
        test = _frame([[0.0, 0.0], [50.0, 0.0]])
        tr = FeatureOutlierTransformer(method='Interquartile Range')
        tr.fit(train)
        out = tr.transform(test)
        self.assertTrue(np.isnan(out.loc[1, 'f0']))
        self.assertFalse(np.isnan(out.loc[0, 'f0']))

    def test_fold_isolation_extreme_val_row_does_not_widen_bounds(self):
        rng = np.random.RandomState(1)
        clean = _frame(rng.normal(0.0, 1.0, size=(80, 2)))
        with_extreme = pd.concat(
            [clean, _frame([[100.0, 100.0], [100.0, -100.0], [-100.0, 100.0]])],
            ignore_index=True,
        )

        tr_fold = FeatureOutlierTransformer(method='Z-Score', threshold=3)
        tr_fold.fit(clean)
        tr_leaky = FeatureOutlierTransformer(method='Z-Score', threshold=3)
        tr_leaky.fit(with_extreme)

        # Z-score std fitted without extremes must be tighter than the leaky fit.
        _, std_fold = tr_fold.bounds_['f0']
        _, std_leaky = tr_leaky.bounds_['f0']
        self.assertLess(std_fold, std_leaky)

        probe = _frame([[6.0, 0.0]])
        self.assertTrue(np.isnan(tr_fold.transform(probe).loc[0, 'f0']))

    def test_inactive_when_none(self):
        tr = FeatureOutlierTransformer(method='None')
        self.assertFalse(tr.is_active())

    def test_clone_roundtrip(self):
        tr = FeatureOutlierTransformer(method='Z-Score', threshold=3)
        cloned = clone(tr)
        self.assertEqual(cloned.method, 'Z-Score')
        self.assertEqual(cloned.threshold, 3)


class TestSampleOutlierSampler(unittest.TestCase):
    def _frame_with_row_outliers(self, n=60, p=4, seed=0):
        rng = np.random.RandomState(seed)
        X = rng.randn(n, p)
        X[0] = 30.0
        X[1] = -30.0
        return _frame(X, columns=[f'f{i}' for i in range(p)])

    def test_fit_resample_drops_rows_transform_absent(self):
        X = self._frame_with_row_outliers()
        y = pd.Series(np.zeros(len(X), dtype=int), index=X.index)
        samp = SampleOutlierSampler(sample_level_method='Isolation Forest', contamination=0.05)
        self.assertTrue(samp.is_active())
        self.assertFalse(hasattr(samp, 'transform') and callable(getattr(type(samp), 'transform', None)))
        X_res, y_res = samp.fit_resample(X, y)
        self.assertLess(len(X_res), len(X))
        self.assertEqual(len(X_res), len(y_res))

    def test_apply_row_missing_independent(self):
        X = _frame([[1.0, np.nan], [2.0, 3.0], [np.nan, np.nan]])
        samp = SampleOutlierSampler(
            row_missing_pct_enabled=True,
            row_missing_pct=50.0,
        )
        out = samp.apply_row_missing(X)
        self.assertEqual(len(out), 2)
        self.assertNotIn(2, out.index)


class TestBuildPipelineSteps(unittest.TestCase):
    def test_feature_only_sklearn_pipeline(self):
        steps, needs_imb = build_outlier_cleaning_pipeline_steps(method='Interquartile Range')
        self.assertFalse(needs_imb)
        self.assertEqual([n for n, _ in steps], ['outlier_feature'])
        pipe = Pipeline(steps + [('identity', FeatureOutlierTransformer(method='None'))])
        # Identity inactive step still constructs; just ensure feature step works alone.
        X = _frame(np.random.RandomState(0).randn(30, 2))
        y = np.zeros(len(X))
        feat = steps[0][1]
        feat.fit(X, y)
        out = feat.transform(X)
        self.assertEqual(out.shape[1], 2)

    def test_sample_requires_imblearn(self):
        steps, needs_imb = build_outlier_cleaning_pipeline_steps(
            method='Isolation Forest', contamination=0.05,
        )
        self.assertTrue(needs_imb)
        self.assertEqual([n for n, _ in steps], ['outlier_sampler'])

    def test_both_feature_and_sample(self):
        steps, needs_imb = build_outlier_cleaning_pipeline_steps(
            method='Interquartile Range',
            sample_level_method='Isolation Forest',
            contamination=0.05,
        )
        self.assertTrue(needs_imb)
        self.assertEqual([n for n, _ in steps], ['outlier_feature', 'outlier_sampler'])

    def test_imblearn_pipeline_fit_resample_order(self):
        pytest = __import__('pytest')
        pytest.importorskip('imblearn')
        from imblearn.pipeline import Pipeline as ImbPipeline
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression

        X = self._frame_with_noise()
        y = pd.Series((X['f0'] > 0).astype(int).values, index=X.index)
        clean_steps, needs_imb = build_outlier_cleaning_pipeline_steps(
            method='Interquartile Range',
            sample_level_method='Isolation Forest',
            contamination=0.1,
        )
        self.assertTrue(needs_imb)
        pipe = ImbPipeline(
            clean_steps
            + [
                ('impute', SimpleImputer()),
                ('clf', LogisticRegression(max_iter=200)),
            ]
        )
        pipe.fit(X, y)
        preds = pipe.predict(X)
        self.assertEqual(len(preds), len(X))  # predict does not drop held-out rows

    def _frame_with_noise(self):
        rng = np.random.RandomState(0)
        X = rng.randn(80, 3)
        X[0] = 25.0
        return _frame(X, columns=('f0', 'f1', 'f2'))


class TestMakeEstimators(unittest.TestCase):
    def test_sample_primary_method_does_not_activate_feature(self):
        feat, samp = make_outlier_cleaning_estimators(method='Isolation Forest')
        self.assertIsNone(feat)
        self.assertIsNotNone(samp)


if __name__ == '__main__':
    unittest.main()
