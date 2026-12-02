# -*- coding: utf-8 -*-
"""Regression interpretability: pre-scale display vs model-scale matrices."""
import os
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


class _SelectAB:
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X)
        return arr[:, :2]

    def get_selected_features(self, X):
        cols = list(X.columns) if hasattr(X, 'columns') else ['f0', 'f1']
        return cols[:2]


class _FeatureSelectionStep:
    def __init__(self):
        self.selector = _SelectAB()

    def fit(self, X, y=None):
        self.selector.fit(X, y)
        return self

    def transform(self, X):
        return self.selector.transform(X)

    def get_selected_features(self, X):
        return self.selector.get_selected_features(X)


def _regression_pipeline():
    return Pipeline([
        ('scaling_method', StandardScaler()),
        ('feature_selection', _FeatureSelectionStep()),
        ('regressor', LinearRegression()),
    ])


class TestRegressionInterpretabilityDisplay(unittest.TestCase):
    def test_transform_builds_pre_scale_display_matrix(self):
        from shared.interpretability.interpretability_pipeline import (
            transform_regression_to_model_and_display_input,
        )

        pipe = _regression_pipeline()
        X_raw = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        pipe.fit(X_raw, [100.0, 200.0])

        X_model, X_display = transform_regression_to_model_and_display_input(pipe, X_raw)
        self.assertEqual(list(X_model.columns), ['age', 'bmi'])
        self.assertEqual(list(X_display.columns), ['age', 'bmi'])
        self.assertFalse(np.allclose(X_model.values, X_display.values))
        np.testing.assert_allclose(X_display['age'].values, X_raw['age'].values)
        np.testing.assert_allclose(X_display['bmi'].values, X_raw['bmi'].values)

    def test_prepare_returns_six_matrices(self):
        from shared.interpretability.interpretability_pipeline import (
            prepare_regression_interpretability_data,
        )

        pipe = _regression_pipeline()
        X_train = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        X_test = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        pipe.fit(X_train, [100.0, 200.0])

        out = prepare_regression_interpretability_data(pipe, X_train, X_test)
        self.assertEqual(len(out), 6)
        pipe_tr, pipe_te, shap_tr, shap_te, disp_tr, disp_te = out
        self.assertEqual(list(pipe_tr.columns), ['age', 'bmi'])
        self.assertEqual(len(pipe_te), 1)
        self.assertFalse(np.allclose(shap_tr.values, disp_tr.values))
        np.testing.assert_allclose(disp_te['age'].values, X_test['age'].values)

    def test_no_scaler_display_matches_model(self):
        from shared.interpretability.interpretability_pipeline import (
            transform_regression_to_model_and_display_input,
        )

        pipe = Pipeline([
            ('feature_selection', _FeatureSelectionStep()),
            ('regressor', LinearRegression()),
        ])
        X_raw = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        pipe.fit(X_raw, [100.0, 200.0])

        X_model, X_display = transform_regression_to_model_and_display_input(pipe, X_raw)
        np.testing.assert_allclose(X_model.values, X_display.values)

    def test_plot_feature_matrix_prefers_display(self):
        from shared.interpretability.interpretability_session import regression_plot_feature_matrix

        class _Interpret:
            gui_mode = 'regression'
            explain_split = 'test'

        X_model = pd.DataFrame({'age': [0.0], 'bmi': [1.0]})
        X_display = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display
        out = regression_plot_feature_matrix(interpret, X_model, split='test')
        np.testing.assert_allclose(out.values, X_display.values)

    def test_resolve_regression_pipeline_unwraps_search(self):
        from shared.interpretability.interpretability_pipeline import resolve_regression_pipeline

        pipe = _regression_pipeline()
        X_raw = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        pipe.fit(X_raw, [100.0, 200.0])

        class _SearchWrapper:
            best_estimator_ = pipe

        self.assertIs(resolve_regression_pipeline(_SearchWrapper()), pipe)

    def test_regression_pdp_estimator_uses_display_matrix(self):
        from shared.interpretability.interpretability_pipeline import (
            transform_regression_to_model_and_display_input,
        )
        from shared.interpretability.interpretability_session import (
            RegressionPdpDisplayEstimator,
            regression_pdp_estimator_and_data,
        )

        pipe = _regression_pipeline()
        X_train = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        X_test = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        pipe.fit(X_train, [100.0, 200.0])

        class _Interpret:
            gui_mode = 'regression'
            pipeline_model = pipe
            model = type('Wrap', (), {'model': pipe.named_steps['regressor']})()

        X_model, X_display = transform_regression_to_model_and_display_input(
            pipe, X_test,
        )
        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display

        est, X_pdp = regression_pdp_estimator_and_data(interpret)
        self.assertIsInstance(est, RegressionPdpDisplayEstimator)
        np.testing.assert_allclose(X_pdp.values, X_display.values)
        preds = est.predict(X_pdp)
        self.assertEqual(preds.shape[0], 1)

    def test_regression_explanation_with_display_sets_display_data(self):
        import shap
        from shared.interpretability.interpretability_session import regression_explanation_with_display

        X_model = pd.DataFrame({'age': [0.1], 'bmi': [1.0]})
        X_display = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        shap_row = shap.Explanation(
            values=np.array([0.3, -0.1]),
            base_values=0.4,
            data=X_model.values[0],
            feature_names=['age', 'bmi'],
        )

        class _Interpret:
            gui_mode = 'regression'
            explain_split = 'test'

            def regression_display_row(self, instance_index, split=None):
                return X_display.iloc[int(instance_index)]

        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display

        out = regression_explanation_with_display(shap_row, interpret, instance_index=0)
        np.testing.assert_allclose(out.data, X_display.values[0])
        np.testing.assert_allclose(out.display_data, X_display.values[0])

    def test_regression_decision_plot_inputs_single_instance(self):
        import shap
        from shared.interpretability.interpretability_session import regression_decision_plot_inputs

        X_model = pd.DataFrame({'age': [0.1, 0.2], 'bmi': [1.0, 1.1]})
        X_display = pd.DataFrame({'age': [30.0, 40.0], 'bmi': [25.0, 28.0]})
        shap_values = shap.Explanation(
            values=np.array([[0.3, -0.1], [0.2, 0.05]]),
            base_values=np.array([0.4, 0.35]),
            data=X_model.values,
            feature_names=['age', 'bmi'],
        )

        class _Interpret:
            gui_mode = 'regression'
            explain_split = 'test'
            expected_value = 0.4

            def regression_display_row(self, instance_index, split=None):
                return X_display.iloc[int(instance_index)]

        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display

        base, shap_arr, features_df, names = regression_decision_plot_inputs(
            shap_values, X_model, interpret, instance_index=1,
        )
        self.assertAlmostEqual(base, 0.35)
        self.assertEqual(shap_arr.shape, (1, 2))
        np.testing.assert_allclose(shap_arr[0], [0.2, 0.05])
        self.assertEqual(list(features_df.columns), ['age', 'bmi'])
        np.testing.assert_allclose(features_df.iloc[0].values, X_display.iloc[1].values)
        self.assertEqual(names, ['age', 'bmi'])


if __name__ == '__main__':
    unittest.main()
