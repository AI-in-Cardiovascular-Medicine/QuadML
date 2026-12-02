# -*- coding: utf-8 -*-
"""The full run config is written once; combo JSON keeps only specific_combination."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestClassificationRunConfigOnce(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def _probe(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.cleaning_method = 'IQR'
        probe.method = 'RandomSearchCV'
        probe.output_folder = tempfile.mkdtemp()
        probe.train_pct = 70
        probe.test_pct = 30
        probe.target_column = 'class'
        probe.cv_splits = 5
        probe.cv_method = 'Stratified K Fold'
        probe.user_cv_method = 'Stratified K Fold'
        probe.problem_type = 'binary'
        probe.imbalance_mode = 'auto'
        probe.balance_strategy = 'none'
        probe.imbalance_handling_active = False
        probe.search_scoring = 'f1'
        probe.correlation_analysis = False
        probe.correlation_method = 'pearson'
        probe.correlation_threshold = 0.99
        probe.selected_plots = []
        probe.n_jobs_outer = 1
        probe.n_jobs_inner = 1
        probe.imputation_methods = [('median', 'Simple Imputation', {})]
        probe.scaling_methods = [('Standard Scaler', {})]
        probe.feature_selection_algorithms = [('Select K Best', {'k': '8'})]
        probe.classifiers_to_use = {'Logistic Regression': {'C': [1.0]}}
        probe.classifier_obj = None
        probe.cleaning_detail = {
            'method': 'One-Class SVM',
            'parameters': {'nu': 0.05},
            'parameter_selection': 'auto',
            'notes': 'Hyperparameters auto-selected from backend ranges (target outlier rate ≈ 5%).',
        }
        return probe

    def test_write_run_config_contains_pipeline_sections(self):
        probe = self._probe()
        payload = self.mod.build_classification_run_config(probe)
        path = self.mod.write_classification_run_config(probe.output_folder, payload)
        self.assertIsNotNone(path)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(
            os.path.basename(path),
            self.mod.CLASSIFICATION_RUN_CONFIG_FILENAME,
        )
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        self.assertEqual(data['schema_version'], 3)
        self.assertIn('environment', data)
        env = data['environment']
        self.assertEqual(env['quadml_version'], '1.0')
        self.assertIn('python_version', env)
        self.assertIn('platform', env)
        self.assertIsInstance(env['packages'], dict)
        self.assertNotIn('all_imputation_methods', data)
        self.assertNotIn('all_scaling_methods', data)
        self.assertNotIn('all_feature_selection_algorithms', data)
        self.assertNotIn('all_classifiers_to_use', data)

        self.assertEqual(len(data['imputation']), 1)
        self.assertEqual(data['imputation'][0]['method'], 'Simple Imputation')
        self.assertEqual(data['imputation'][0]['strategy'], 'median')
        self.assertIn('parameter_selection', data['imputation'][0])

        self.assertEqual(data['scaling'][0]['method'], 'Standard Scaler')
        self.assertEqual(data['scaling'][0]['parameter_selection'], 'fixed')

        self.assertEqual(data['feature_selection'][0]['method'], 'Select K Best')
        self.assertEqual(data['feature_selection'][0]['parameters']['k'], '8')
        self.assertEqual(data['feature_selection'][0]['parameter_selection'], 'user')

        self.assertEqual(data['classifiers'][0]['name'], 'Logistic Regression')
        self.assertEqual(data['classifiers'][0]['hyperparameter_grid']['C'], [1.0])
        self.assertEqual(data['classifiers'][0]['parameter_selection'], 'user')

        self.assertEqual(data['correlation_analysis'], 'Not Activated')
        self.assertNotIn('correlation_method', data)
        self.assertNotIn('correlation_threshold', data)
        self.assertEqual(data['data_cleaning']['method'], 'One-Class SVM')
        self.assertEqual(data['data_cleaning']['parameters']['nu'], 0.05)
        self.assertEqual(data['data_cleaning']['parameter_selection'], 'auto')
        self.assertEqual(data['cleaning_method'], 'One-Class SVM')
        self.assertIn('bootstrap_ci', data)
        self.assertFalse(data['bootstrap_ci'])
        from shared.results.bootstrap_ci import DEFAULT_BOOTSTRAP_ITERATIONS
        self.assertEqual(data['bootstrap_iterations'], DEFAULT_BOOTSTRAP_ITERATIONS)

    def test_run_config_persists_enabled_bootstrap_ci(self):
        probe = self._probe()
        probe.bootstrap_ci = True
        probe.bootstrap_iterations = 80
        data = self.mod.build_classification_run_config(probe)
        self.assertTrue(data['bootstrap_ci'])
        self.assertEqual(data['bootstrap_iterations'], 80)

    def test_scaling_with_backend_grid(self):
        probe = self._probe()
        probe.scaling_methods = [('Quantile Transformer', {})]
        data = self.mod.build_classification_run_config(probe)
        row = data['scaling'][0]
        self.assertEqual(row['method'], 'Quantile Transformer')
        self.assertEqual(row['parameter_selection'], 'auto')
        self.assertIn('output_distribution', row['hyperparameter_grid'])

    def test_power_transformer_has_no_tunable_grid(self):
        """Power Transformer always uses Yeo-Johnson (never Box-Cox, which
        can fail on a held-out/external fold containing a non-positive value
        even when the training fold was strictly positive). Nothing is left to
        search, so no hyperparameter_grid is reported, same as the other
        parameter-free scalers (Standard/Min-Max/Robust/Max Absolute)."""
        probe = self._probe()
        probe.scaling_methods = [('Power Transformer', {})]
        data = self.mod.build_classification_run_config(probe)
        row = data['scaling'][0]
        self.assertEqual(row['method'], 'Power Transformer')
        self.assertNotIn('hyperparameter_grid', row)

    def test_imputation_with_backend_grid(self):
        probe = self._probe()
        probe.imputation_methods = [
            (None, 'K-Nearest Neighbors Imputation', {}),
        ]
        data = self.mod.build_classification_run_config(probe)
        row = data['imputation'][0]
        self.assertEqual(row['method'], 'K-Nearest Neighbors Imputation')
        self.assertEqual(row['parameter_selection'], 'auto')
        self.assertIn('n_neighbors', row['hyperparameter_grid'])

    def test_correlation_activated_includes_method_and_threshold(self):
        probe = self._probe()
        probe.correlation_analysis = True
        probe.correlation_method = 'spearman'
        probe.correlation_threshold = 0.95
        data = self.mod.build_classification_run_config(probe)
        self.assertEqual(
            data['correlation_analysis'],
            {
                'status': 'Activated',
                'method': 'spearman',
                'threshold': 0.95,
                'fitted_inside_cv': True,
            },
        )

    def test_combo_json_omits_full_catalogs(self):
        probe = self._probe()
        clf_dir = os.path.join(probe.output_folder, 'LogisticRegression')
        os.makedirs(clf_dir, exist_ok=True)
        with mock.patch(
            'classification.search_classification.pipeline_row_from_search_combo',
            return_value={
                'Classifier': 'LogisticRegression',
                'Feature Selection': 'Lasso',
                'Scaling Method': 'StandardScaler',
                'Imputation Algorithm': 'median_SimpleImputer',
            },
        ), mock.patch(
            'classification.search_classification.safe_pipeline_filename_stem',
            return_value='lr_lasso_std_med',
        ):
            probe.save_result_to_json(
                'LogisticRegression',
                clf_dir,
                'Lasso',
                'StandardScaler',
                'SimpleImputer',
                'median',
                {'Accuracy Train': 0.9, 'TPR Train': [0.0, 1.0]},
                {'Accuracy Test': 0.8, 'TPR Test': [0.0, 1.0]},
                external_result={'Accuracy External': 0.7},
            )
        out = os.path.join(clf_dir, 'lr_lasso_std_med_results.json')
        self.assertTrue(os.path.isfile(out))
        with open(out, encoding='utf-8') as handle:
            data = json.load(handle)
        config = data['configuration']
        self.assertIn('specific_combination', config)
        self.assertEqual(
            config['run_config_file'],
            self.mod.CLASSIFICATION_RUN_CONFIG_FILENAME,
        )
        self.assertNotIn('all_imputation_methods', config)
        self.assertNotIn('all_scaling_methods', config)
        self.assertNotIn('all_feature_selection_algorithms', config)
        self.assertNotIn('all_classifiers_to_use', config)
        self.assertEqual(
            config['specific_combination']['classifier'],
            'LogisticRegression',
        )
        self.assertEqual(data['training_results']['Accuracy Train'], 0.9)
        self.assertNotIn('TPR Train', data['training_results'])
        self.assertIn('external_results', data)

    def test_search_algorithm_writes_run_config_once(self):
        path = Path(self.mod.__file__).resolve()
        src = path.read_text(encoding='utf-8')
        self.assertIn('def search_algorithm(self):', src)
        self.assertIn('write_classification_run_config(', src)
        self.assertIn('build_classification_run_config(self)', src)
        search_idx = src.index('def search_algorithm(self):')
        write_idx = src.index('write_classification_run_config(', search_idx)
        parallel_idx = src.index(
            'run_combinations_with_adaptive_throttle(', search_idx
        )
        self.assertLess(write_idx, parallel_idx)


class TestRegressionRunConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from regression import search_regression as mod

        cls.mod = mod

    def test_build_includes_pipeline_sections(self):
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.cleaning_method = 'None'
        probe.method = 'GridSearchCV'
        probe.output_folder = tempfile.mkdtemp()
        probe.train_pct = 80
        probe.test_pct = 20
        probe.target_column = 'y'
        probe.cv_splits = 3
        probe.cv_method = 'K Fold'
        probe.user_cv_method = 'K Fold'
        probe.selected_plots = []
        probe.n_jobs_outer = 1
        probe.n_jobs_inner = 1
        probe.imputation_methods = [('mean', 'Simple Imputation', {})]
        probe.scaling_methods = [('Min-Max Scaler', {})]
        probe.feature_selection_algorithms = [('Lasso', {})]
        probe.regressors_to_use = {'Linear Regression': {}}
        probe.regressor_obj = None
        probe.correlation_analysis = False
        probe.cleaning_detail = {
            'method': 'None',
            'parameters': {},
            'parameter_selection': 'none',
        }
        data = self.mod.build_regression_run_config(probe)
        self.assertEqual(data['schema_version'], 3)
        self.assertIn('environment', data)
        self.assertEqual(data['environment']['quadml_version'], '1.0')
        self.assertEqual(data['mode'], 'regression')
        self.assertEqual(data['imputation'][0]['strategy'], 'mean')
        self.assertEqual(data['scaling'][0]['method'], 'Min-Max Scaler')
        self.assertIn('feature_selection', data)
        self.assertEqual(data['regressors'][0]['name'], 'Linear Regression')
        self.assertFalse(data['bootstrap_ci'])
        from shared.results.bootstrap_ci import DEFAULT_BOOTSTRAP_ITERATIONS
        self.assertEqual(data['bootstrap_iterations'], DEFAULT_BOOTSTRAP_ITERATIONS)
        probe.bootstrap_ci = True
        probe.bootstrap_iterations = 50
        data = self.mod.build_regression_run_config(probe)
        self.assertTrue(data['bootstrap_ci'])
        self.assertEqual(data['bootstrap_iterations'], 50)
        path = self.mod.write_regression_run_config(probe.output_folder, data)
        self.assertTrue(os.path.isfile(path))


if __name__ == '__main__':
    unittest.main()
