# -*- coding: utf-8 -*-
"""PDP / ICE feature pickers must hide outcome columns, including custom labels."""
import json
import os
import tempfile
import unittest

import pandas as pd

from shared.interpretability.interpretability_pipeline import (
    align_pipeline_input,
    filter_feature_picker_names,
    infer_selected_features_target_column,
    load_outcome_names_from_run_config,
    split_features_and_outcomes,
)


class TestFilterFeaturePickerNames(unittest.TestCase):
    def test_classification_hides_target(self):
        names = filter_feature_picker_names(
            ['age', 'bmi', 'target', 'sample_id'],
        )
        self.assertEqual(names, ['age', 'bmi'])

    def test_regression_hides_label_aliases(self):
        names = filter_feature_picker_names(
            ['x1', 'Class', 'y', 'outcome'],
        )
        self.assertEqual(names, ['x1'])

    def test_survival_hides_time_and_event(self):
        names = filter_feature_picker_names(
            ['age', 'time', 'event', 'stage'],
        )
        self.assertEqual(names, ['age', 'stage'])

    def test_survival_hides_duration_alias(self):
        names = filter_feature_picker_names(
            ['age', 'duration', 'event'],
        )
        self.assertEqual(names, ['age'])

    def test_extra_exclude_custom_roles(self):
        names = filter_feature_picker_names(
            ['age', 'OS_months', 'death', 'stage'],
            extra_exclude=['OS_months', 'death'],
        )
        self.assertEqual(names, ['age', 'stage'])

    def test_extra_exclude_custom_regression_target(self):
        names = filter_feature_picker_names(
            ['age', 'bmi', 'disease_percent', 'sample_id'],
            extra_exclude=['disease_percent'],
        )
        self.assertEqual(names, ['age', 'bmi'])


class TestResolveCustomTarget(unittest.TestCase):
    def test_infer_appended_target_from_export_layout(self):
        cols = ['sample_id', 'age', 'bmi', 'disease_percent']
        self.assertEqual(
            infer_selected_features_target_column(cols),
            'disease_percent',
        )

    def test_infer_ignores_prediction_metadata(self):
        cols = ['sample_id', 'age', 'bmi', 'disease_percent', 'prediction']
        self.assertEqual(
            infer_selected_features_target_column(cols),
            'disease_percent',
        )

    def test_load_target_from_regression_run_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = os.path.join(tmp, 'LinearRegression')
            os.makedirs(model_dir)
            with open(os.path.join(tmp, 'regression_run_config.json'), 'w', encoding='utf-8') as fh:
                json.dump({'mode': 'regression', 'target_column': 'disease_percent'}, fh)
            csv_path = os.path.join(model_dir, 'pipe selected features train.csv')
            names = load_outcome_names_from_run_config([csv_path], mode='regression')
            self.assertEqual(names, ['disease_percent'])

    def test_split_prefers_file_selection_target(self):
        train = pd.DataFrame({
            'sample_id': [1, 2],
            'age': [40, 50],
            'disease_percent': [12.5, 18.0],
            'bmi': [22.0, 24.0],
        })
        test = train.copy()
        X_tr, y_tr, X_te, y_te, target = split_features_and_outcomes(
            train, test, preferred_target='disease_percent',
        )
        self.assertEqual(target, 'disease_percent')
        self.assertNotIn('disease_percent', X_tr.columns)
        self.assertNotIn('disease_percent', X_te.columns)
        self.assertListEqual(list(y_tr), [12.5, 18.0])

    def test_split_keeps_alias_named_predictors_when_target_is_elsewhere(self):
        # status/time/y are predictors here, not the target.
        train = pd.DataFrame({
            'sample_id': [1, 2],
            'age': [40, 50],
            'status': [0.1, 0.9],
            'time': [1.5, 2.5],
            'y': [3.0, 4.0],
            'disease_percent': [12.5, 18.0],
        })
        test = train.copy()
        X_tr, y_tr, X_te, y_te, target = split_features_and_outcomes(
            train, test, preferred_target='disease_percent',
        )
        self.assertEqual(target, 'disease_percent')
        self.assertNotIn('disease_percent', X_tr.columns)
        self.assertIn('status', X_tr.columns)
        self.assertIn('time', X_tr.columns)
        self.assertIn('y', X_tr.columns)
        self.assertListEqual(list(X_tr['status']), [0.1, 0.9])
        self.assertListEqual(list(y_tr), [12.5, 18.0])

    def test_split_still_drops_resolved_class_target(self):
        train = pd.DataFrame({
            'age': [40, 50],
            'bmi': [22.0, 24.0],
            'class': [0, 1],
        })
        test = train.copy()
        X_tr, _, _, _, target = split_features_and_outcomes(train, test)
        self.assertEqual(target, 'class')
        self.assertNotIn('class', X_tr.columns)
        self.assertIn('age', X_tr.columns)

    def test_split_survival_still_drops_duration_and_event(self):
        train = pd.DataFrame({
            'age': [40, 50],
            'duration': [10.0, 20.0],
            'event': [1, 0],
        })
        test = train.copy()
        X_tr, y_tr, _, _, target = split_features_and_outcomes(train, test)
        self.assertEqual(target, 'event')
        self.assertNotIn('duration', X_tr.columns)
        self.assertNotIn('event', X_tr.columns)
        self.assertIn('age', X_tr.columns)
        self.assertListEqual(list(y_tr), [1, 0])


class TestAlignPipelineInputPadding(unittest.TestCase):
    def test_nan_pads_missing_expected_column(self):
        X = pd.DataFrame({'age': [1.0, 2.0]})
        with self.assertLogs('shared.interpretability.interpretability_pipeline', level='WARNING') as logs:
            out = align_pipeline_input(X, ['age', 'status'])
        self.assertIn('status', out.columns)
        self.assertTrue(out['status'].isna().all())
        self.assertTrue(any('NaN-padding' in line for line in logs.output))


if __name__ == '__main__':
    unittest.main()


class TestAliasNamedPredictorsKept(unittest.TestCase):
    def test_classification_target_event_keeps_time_predictor(self):
        frame = pd.DataFrame({'age': [40, 50, 60], 'time': [5.0, 9.0, 2.0], 'event': [1, 0, 1]})
        X_tr, _, _, _, target = split_features_and_outcomes(frame, frame, preferred_target='event')
        self.assertEqual(target, 'event')
        self.assertEqual(list(X_tr.columns), ['age', 'time'])

    def test_external_split_uses_training_target(self):
        import tempfile

        from shared.interpretability.interpretability_session import DataLoader

        frame = pd.DataFrame({'age': [40, 50, 60, 70], 'y': [1.0, 2.0, 3.0, 4.0], 'disease': [0, 1, 0, 1]})
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name in ('train', 'test', 'external'):
                paths[name] = os.path.join(tmp, f'{name}.csv')
                frame.to_csv(paths[name], index=False)
            loader = DataLoader(paths['train'], paths['test'], external_path=paths['external'],
                                preferred_target='disease')
            loader.load()
            loader._load_external_split()
        self.assertEqual(loader.target_column, 'disease')
        self.assertEqual(list(loader.X_external.columns), ['age', 'y'])
        self.assertEqual(list(loader.y_external), [0, 1, 0, 1])

    def test_split_picks_true_label_not_alias_predictor(self):
        frame = pd.DataFrame({
            'time': [1.5, 2.5],
            'y': [9.0, 8.0],
            'true_label': [0, 1],
        })
        reversed_cols = frame[['true_label', 'y', 'time']]
        for data in (frame, reversed_cols):
            X_tr, y_tr, _, _, target = split_features_and_outcomes(data, data)
            self.assertEqual(target, 'true_label')
            self.assertEqual(list(y_tr), [0, 1])
            self.assertIn('time', X_tr.columns)
            self.assertIn('y', X_tr.columns)

    def test_external_true_label_beats_alias_predictor(self):
        import tempfile

        from shared.interpretability.interpretability_session import DataLoader

        train = pd.DataFrame({
            'age': [40, 50, 60, 70],
            'time': [1.0, 2.0, 3.0, 4.0],
            'y': [3.0, 4.0, 5.0, 6.0],
            'disease': [0, 1, 0, 1],
        })
        external = pd.DataFrame({
            'age': [41, 51],
            'time': [5.0, 6.0],
            'y': [9.0, 8.0],
            'true_label': [1, 0],
        })
        with tempfile.TemporaryDirectory() as tmp:
            train_path = os.path.join(tmp, 'train.csv')
            test_path = os.path.join(tmp, 'test.csv')
            external_path = os.path.join(tmp, 'external.csv')
            train.to_csv(train_path, index=False)
            train.to_csv(test_path, index=False)
            external.to_csv(external_path, index=False)
            loader = DataLoader(
                train_path, test_path, external_path=external_path,
                preferred_target='disease',
            )
            loader.load()
        self.assertEqual(loader.target_column, 'disease')
        self.assertEqual(list(loader.y_external), [1, 0])
        self.assertEqual(list(loader.X_external.columns), ['age', 'time', 'y'])
