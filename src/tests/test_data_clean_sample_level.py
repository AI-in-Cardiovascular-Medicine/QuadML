# -*- coding: utf-8 -*-
"""Sample-level vs feature-level outlier cleaning (apply_train_fitted_outlier_cleaning)."""
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from shared.data.data_clean import (
    DataCleaner,
    apply_train_fitted_outlier_cleaning,
    select_sample_level_cleaning_params,
    SAMPLE_LEVEL_CLEANING_PARAM_GRIDS,
    sample_level_kwargs_are_complete,
)
from shared.results.procedure_report import (
    _cleaning_behavior_note,
    format_procedure_report_text,
)


def _make_frame(n=80, p=5, seed=0, inject_row_outliers=True, inject_cell_outlier=False):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    if inject_row_outliers:
        X[0] = 25.0
        X[1] = -25.0
    if inject_cell_outlier:
        X[5, 0] = 40.0
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(p)])
    df['class'] = ([0] * (n // 2)) + ([1] * (n - n // 2))
    df['id'] = [f's{i}' for i in range(n)]
    return df


def _features(df):
    return df.drop(columns=[c for c in ('class', 'id', 'patient_id') if c in df.columns])


def _clean(X, X_test=None, **kwargs):
    return apply_train_fitted_outlier_cleaning(X, X_test, None, **kwargs)


class TestSampleLevelCleaning(unittest.TestCase):
    def test_isolation_forest_drops_outlier_rows_keeps_inliers(self):
        X = _features(_make_frame())
        X_out, _, _, report = _clean(X, method='Isolation Forest', contamination=0.05)
        self.assertLess(len(X_out), len(X))
        self.assertNotIn(0, X_out.index)
        self.assertEqual(report['sample_level']['rows_dropped'], len(X) - len(X_out))

    def test_kept_rows_keep_original_units(self):
        df = _make_frame(inject_row_outliers=False)
        df['f0'] = df['f0'] * 1000.0
        X_out, _, _, _ = _clean(_features(df), method='Isolation Forest', contamination=0.05)
        self.assertGreater(X_out['f0'].abs().median(), 100.0)

    def test_labels_and_ids_excluded_from_scoring_matrix(self):
        df = _make_frame()
        cleaner = DataCleaner(df=df)
        cleaner.protected_label_columns = ['class']
        cleaner._sample_id_source_column = 'id'
        X, cols = cleaner._prepare_sample_level_scoring_matrix(df, columns=list(df.columns))
        self.assertIsNotNone(X)
        self.assertNotIn('class', cols)
        self.assertNotIn('id', cols)
        self.assertTrue(all(c.startswith('f') for c in cols))

    def test_nan_before_fit_does_not_crash(self):
        df = _make_frame()
        df.loc[10, 'f0'] = np.nan
        df.loc[11, 'f1'] = np.nan
        X_out, _, _, _ = _clean(
            _features(df), method='Local Outlier Factor', n_neighbors=10, contamination=0.05,
        )
        self.assertGreater(len(X_out), 0)

    def test_test_rows_never_removed_by_sample_level(self):
        X = _features(_make_frame())
        X_test = _features(_make_frame(seed=1))
        _, X_test_out, _, _ = _clean(X, X_test, method='Isolation Forest', contamination=0.05)
        self.assertEqual(len(X_test_out), len(X_test))


class TestFeatureLevelAndNone(unittest.TestCase):
    def test_none_skips_outlier_detection(self):
        X = _features(_make_frame())
        X_out, _, _, report = _clean(X, method='None')
        pd.testing.assert_frame_equal(X_out, X)
        self.assertNotIn('feature_level', report)

    def test_iqr_flags_cells_without_row_drop_when_disabled(self):
        X = _features(_make_frame(n=40, p=6, inject_row_outliers=False, inject_cell_outlier=True))
        X_out, _, _, _ = _clean(X, method='Interquartile Range', constant_value=1.5)
        self.assertEqual(len(X_out), len(X))
        self.assertTrue(np.isnan(X_out.loc[5, 'f0']))


class TestProcedureReportCleaningNote(unittest.TestCase):
    def test_sample_level_note(self):
        meta = _cleaning_behavior_note('Isolation Forest')
        self.assertEqual(meta['detection_level'], 'sample-level')
        self.assertIn('whole rows', meta['note'])

    def test_feature_level_note(self):
        meta = _cleaning_behavior_note('Z-Score')
        self.assertEqual(meta['detection_level'], 'feature-level')
        self.assertIn('NaN', meta['note'])

    def test_report_text_includes_detection_level(self):
        text = format_procedure_report_text({
            'generated_at_display': '2026-01-01 00:00:00',
            'mode_title': 'Classification',
            'mode': 'classification',
            'input_file_path': 'x.csv',
            'external_test_file_path': '',
            'output_base_dir': '',
            'output_dir': '',
            'label_column': 'class',
            'record_id_column': '',
            'columns_to_remove': [],
            'cleaning': {
                'method': 'Isolation Forest',
                'method_label': 'Isolation Forest',
                'params': {'contamination': 0.05},
                **_cleaning_behavior_note('Isolation Forest'),
            },
            'correlation': {'enabled': False, 'available': True},
            'imputation': [],
            'scaling': [],
            'feature_selection': [],
            'models_title': 'Classifiers',
            'models': [],
            'data_splitting': {'train_pct': 80, 'test_pct': 20},
            'parameter_tuning': {
                'search_method': 'Random Search',
                'cv_method': 'K-Fold',
                'cv_splits': 5,
                'show_cv': True,
                'show_imbalance': False,
            },
            'run_summary': {'completed': False, 'output_dir': ''},
        })
        self.assertIn('Detection level: Sample-level', text)
        self.assertIn('outlier samples are dropped', text.lower())


class TestClinicalLikeValidation(unittest.TestCase):
    """Mixed-scale clinical-like table sanity checks."""

    def _clinical_features(self, n=100, seed=7):
        rng = np.random.RandomState(seed)
        df = pd.DataFrame({
            'age': rng.normal(62, 12, n).clip(18, 95),
            'bmi': rng.normal(27, 5, n).clip(15, 50),
            'sbp': rng.normal(130, 18, n).clip(90, 220),
            'ldl': rng.normal(120, 35, n).clip(40, 300),
            'glucose': rng.normal(110, 25, n).clip(60, 400),
            'egfr': rng.normal(75, 20, n).clip(5, 120),
            'crp': rng.lognormal(mean=0.5, sigma=0.8, size=n).clip(0.1, 80),
        })
        df.loc[0] = [95, 48, 210, 280, 380, 8, 75]
        df.loc[1] = [22, 16, 95, 45, 65, 118, 0.2]
        df.loc[10, 'ldl'] = np.nan
        df.loc[11, 'crp'] = np.nan
        return df

    def test_sample_level_reduces_rows_keeps_units(self):
        X = self._clinical_features()
        X_out, _, _, _ = _clean(X, method='Isolation Forest', contamination=0.05)
        self.assertLess(len(X_out), len(X))
        self.assertGreater(len(X_out), len(X) * 0.7)
        self.assertTrue(X_out['age'].between(15, 100).all())
        self.assertTrue(X_out['sbp'].between(80, 230).all())

    def test_feature_level_vs_sample_level_behavior_differs(self):
        X = self._clinical_features()
        feat, _, _, _ = _clean(X, method='Interquartile Range', constant_value=1.5)
        samp, _, _, _ = _clean(X, method='One-Class SVM', nu=0.1)
        self.assertEqual(len(feat), len(X))
        self.assertGreater(int(feat.isna().sum().sum()), int(X.isna().sum().sum()))
        self.assertLess(len(samp), len(X))

    def test_zscore_keeps_all_rows_by_default(self):
        X = self._clinical_features(n=50)
        X_out, _, _, _ = _clean(X, method='Z-Score', threshold=3.0)
        self.assertEqual(len(X_out), len(X))


class TestSampleLevelAutoTune(unittest.TestCase):
    def test_auto_tunes_without_user_params(self):
        X = _features(_make_frame(n=100))
        X_out, _, _, report = _clean(X, method='Isolation Forest')
        self.assertLess(len(X_out), len(X))
        sample = report['sample_level']
        self.assertEqual(sample['method'], 'Isolation Forest')
        self.assertEqual(sample['parameter_selection'], 'auto')
        self.assertIn(
            sample['parameters']['contamination'],
            SAMPLE_LEVEL_CLEANING_PARAM_GRIDS['Isolation Forest']['contamination'],
        )

    def test_kwargs_complete_helper(self):
        self.assertFalse(sample_level_kwargs_are_complete('Isolation Forest', {}))
        self.assertTrue(
            sample_level_kwargs_are_complete('Isolation Forest', {'contamination': 0.05})
        )
        self.assertFalse(
            sample_level_kwargs_are_complete('Local Outlier Factor', {'contamination': 0.05})
        )
        self.assertTrue(
            sample_level_kwargs_are_complete(
                'DBSCAN', {'eps': 0.5, 'min_samples': 5},
            )
        )

    def test_auto_select_contamination_from_grid(self):
        rng = np.random.RandomState(0)
        X = rng.randn(120, 4)
        X[0] = 12.0
        X[1] = -12.0
        params = select_sample_level_cleaning_params('Isolation Forest', X)
        self.assertIn(
            params['contamination'],
            SAMPLE_LEVEL_CLEANING_PARAM_GRIDS['Isolation Forest']['contamination'],
        )

    def test_dbscan_and_ocsvm_auto_tune(self):
        rng = np.random.RandomState(1)
        X = rng.randn(80, 3)
        X[0] = 15.0
        db = select_sample_level_cleaning_params('DBSCAN', X)
        self.assertIn('eps', db)
        self.assertIn('min_samples', db)
        svm = select_sample_level_cleaning_params('One-Class SVM', X)
        self.assertIn(
            svm['nu'],
            SAMPLE_LEVEL_CLEANING_PARAM_GRIDS['One-Class SVM']['nu'],
        )


class TestCombinedFeatureAndSampleLevelCleaning(unittest.TestCase):
    """A feature-level method (cell to NaN) and a sample-level method
    (whole-row drop) can both run in the same pass (sample_level_method)."""

    def _frame_with_both_anomaly_types(self, n=60, seed=3):
        rng = np.random.RandomState(seed)
        df = pd.DataFrame(rng.randn(n, 6), columns=[f'f{i}' for i in range(6)])
        df.loc[5, 'f0'] = 1000.0
        df.loc[10] = [50, -50, 50, -50, 50, -50]
        return df

    def test_feature_level_masks_while_sample_level_drops_rows(self):
        X = self._frame_with_both_anomaly_types()
        X_out, _, _, report = _clean(
            X, method='Interquartile Range', constant_value=1.5,
            sample_level_method='Isolation Forest',
        )
        self.assertIn(5, X_out.index)
        self.assertTrue(np.isnan(X_out.loc[5, 'f0']))
        self.assertLess(len(X_out), len(X))
        self.assertEqual(report['feature_level']['method'], 'Interquartile Range')
        self.assertEqual(report['sample_level']['method'], 'Isolation Forest')

    def test_no_sample_level_method_runs_feature_level_only(self):
        X = self._frame_with_both_anomaly_types()
        X_out, _, _, report = _clean(X, method='Interquartile Range', constant_value=1.5)
        self.assertEqual(len(X_out), len(X))
        self.assertNotIn('sample_level', report)


if __name__ == '__main__':
    unittest.main()
