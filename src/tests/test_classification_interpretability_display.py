# -*- coding: utf-8 -*-
"""Classification interpretability: pre-scale display vs model-scale matrices."""
import os
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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


def _classification_pipeline():
    return Pipeline([
        ('scaling_method', StandardScaler()),
        ('feature_selection', _FeatureSelectionStep()),
        ('classifier', LogisticRegression()),
    ])


class TestClassificationInterpretabilityDisplay(unittest.TestCase):
    def test_transform_builds_pre_scale_display_matrix(self):
        from shared.interpretability.interpretability_pipeline import (
            transform_classification_to_model_and_display_input,
        )

        pipe = _classification_pipeline()
        X_raw = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        pipe.fit(X_raw, [0, 1])

        X_model, X_display = transform_classification_to_model_and_display_input(pipe, X_raw)
        self.assertEqual(list(X_model.columns), ['age', 'bmi'])
        self.assertEqual(list(X_display.columns), ['age', 'bmi'])
        self.assertFalse(np.allclose(X_model.values, X_display.values))
        np.testing.assert_allclose(X_display['age'].values, X_raw['age'].values)
        np.testing.assert_allclose(X_display['bmi'].values, X_raw['bmi'].values)

    def test_prepare_returns_six_matrices(self):
        from shared.interpretability.interpretability_pipeline import (
            prepare_classification_interpretability_data,
        )

        pipe = _classification_pipeline()
        X_train = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        X_test = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        pipe.fit(X_train, [0, 1])

        out = prepare_classification_interpretability_data(pipe, X_train, X_test)
        self.assertEqual(len(out), 6)
        pipe_tr, pipe_te, shap_tr, shap_te, disp_tr, disp_te = out
        self.assertEqual(list(pipe_tr.columns), ['age', 'bmi'])
        self.assertEqual(len(pipe_te), 1)
        self.assertFalse(np.allclose(shap_tr.values, disp_tr.values))
        np.testing.assert_allclose(disp_te['age'].values, X_test['age'].values)

    def test_no_scaler_display_matches_model(self):
        from shared.interpretability.interpretability_pipeline import (
            transform_classification_to_model_and_display_input,
        )

        pipe = Pipeline([
            ('feature_selection', _FeatureSelectionStep()),
            ('classifier', LogisticRegression()),
        ])
        X_raw = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        pipe.fit(X_raw, [0, 1])

        X_model, X_display = transform_classification_to_model_and_display_input(pipe, X_raw)
        np.testing.assert_allclose(X_model.values, X_display.values)

    def test_plot_feature_matrix_prefers_display(self):
        from shared.interpretability.interpretability_session import classification_plot_feature_matrix

        class _Interpret:
            gui_mode = 'classification'
            explain_split = 'test'

        X_model = pd.DataFrame({'age': [0.0], 'bmi': [1.0]})
        X_display = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display
        out = classification_plot_feature_matrix(interpret, X_model, split='test')
        np.testing.assert_allclose(out.values, X_display.values)

    def test_align_display_never_falls_back_to_scaled_model(self):
        from shared.interpretability.interpretability_session import align_display_to_model_frame

        X_model = pd.DataFrame({'age': [0.1, 0.2]}, index=[10, 20])
        X_display = pd.DataFrame({'age': [30.0, 40.0]}, index=[0, 1])
        out = align_display_to_model_frame(X_model, X_display)
        np.testing.assert_allclose(out['age'].values, [30.0, 40.0])

    def test_resolve_classification_pipeline_unwraps_search(self):
        from shared.interpretability.interpretability_pipeline import resolve_classification_pipeline

        pipe = _classification_pipeline()
        X_raw = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        pipe.fit(X_raw, [0, 1])

        class _SearchWrapper:
            best_estimator_ = pipe

        self.assertIs(resolve_classification_pipeline(_SearchWrapper()), pipe)

    def test_classification_lime_bar_labels_use_display_values(self):
        from lime.lime_tabular import LimeTabularExplainer
        from shared.interpretability.interpretability_session import classification_lime_bar_labels

        X = np.random.rand(20, 2)
        explainer = LimeTabularExplainer(
            X,
            feature_names=['age', 'bmi'],
            class_names=['0', '1'],
            mode='classification',
        )
        explanation = explainer.explain_instance(
            X[0],
            lambda arr: np.column_stack([1 - arr.sum(axis=1), arr.sum(axis=1)]),
            labels=(1,),
        )
        display_row = pd.Series({'age': 65.0, 'bmi': 24.5})
        labels = classification_lime_bar_labels(explanation, display_row, label=1)
        self.assertTrue(labels)
        self.assertTrue(all('=' in text for text in labels))
        self.assertTrue(any('65' in text for text in labels))

    def test_lime_feature_name_from_condition(self):
        from shared.interpretability.interpretability_session import lime_feature_name_from_condition

        names = ['Alkphos', 'TB', 'Age']
        self.assertEqual(
            lime_feature_name_from_condition('0.14 < Alkphos <= 0.23', names),
            'Alkphos',
        )
        self.assertEqual(lime_feature_name_from_condition('Age > 0.66', names), 'Age')

    def test_display_values_to_model_frame(self):
        from shared.interpretability.interpretability_pipeline import (
            classification_display_values_to_model_frame,
        )

        pipe = _classification_pipeline()
        X_raw = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        pipe.fit(X_raw, [0, 1])
        scale_step = pipe.named_steps['scaling_method']
        display = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        model = classification_display_values_to_model_frame(
            display, scale_step, ['age', 'bmi'],
        )
        self.assertFalse(np.allclose(model.values, display.values))

    def test_classification_pdp_estimator_uses_display_matrix(self):
        from shared.interpretability.interpretability_pipeline import (
            transform_classification_to_model_and_display_input,
        )
        from shared.interpretability.interpretability_session import (
            ClassificationPdpDisplayEstimator,
            classification_pdp_estimator_and_data,
        )

        pipe = _classification_pipeline()
        X_train = pd.DataFrame({'age': [20.0, 40.0], 'bmi': [22.0, 28.0]})
        X_test = pd.DataFrame({'age': [30.0], 'bmi': [25.0]})
        pipe.fit(X_train, [0, 1])

        class _Interpret:
            gui_mode = 'classification'
            pipeline_model = pipe
            model = type('Wrap', (), {'model': pipe.named_steps['classifier']})()

        X_model, X_display = transform_classification_to_model_and_display_input(
            pipe, X_test,
        )
        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display

        est, X_pdp = classification_pdp_estimator_and_data(interpret)
        self.assertIsInstance(est, ClassificationPdpDisplayEstimator)
        np.testing.assert_allclose(X_pdp.values, X_display.values)
        proba = est.predict_proba(X_pdp)
        self.assertEqual(proba.shape[0], 1)

    def test_classification_decision_plot_inputs_single_instance(self):
        import shap
        from shared.interpretability.interpretability_session import classification_decision_plot_inputs

        X_model = pd.DataFrame({'age': [0.1, 0.2], 'bmi': [1.0, 1.1]})
        X_display = pd.DataFrame({'age': [30.0, 40.0], 'bmi': [25.0, 28.0]})
        shap_values = shap.Explanation(
            values=np.array([[0.3, -0.1], [0.2, 0.05]]),
            base_values=np.array([0.4, 0.35]),
            data=X_model.values,
            feature_names=['age', 'bmi'],
        )

        class _Interpret:
            gui_mode = 'classification'
            explain_split = 'test'
            expected_value = 0.4

            def classification_display_row(self, instance_index, split=None):
                return X_display.iloc[int(instance_index)]

        interpret = _Interpret()
        interpret.X_test = X_model
        interpret.X_display_test = X_display

        base, shap_arr, features_df, names = classification_decision_plot_inputs(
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
