# -*- coding: utf-8 -*-
"""Tests for selectable regression permutation-importance scoring."""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


class TestRegressionPermutationScoringHelpers(unittest.TestCase):
    def test_scorer_choices_include_core_metrics(self):
        from shared.interpretability.interpretability_session import regression_permutation_scorer_choices

        choices = regression_permutation_scorer_choices()
        labels = [label for label, _scorer in choices]
        scorers = [scorer for _label, scorer in choices]
        self.assertIn('R²', labels)
        self.assertIn('MAE', labels)
        self.assertIn('RMSE', labels)
        self.assertIn('r2', scorers)
        self.assertIn('neg_mean_absolute_error', scorers)
        self.assertIn('neg_root_mean_squared_error', scorers)

    def test_resolve_default_and_aliases(self):
        from shared.interpretability.interpretability_session import resolve_regression_permutation_scoring

        self.assertEqual(resolve_regression_permutation_scoring(None), ('r2', 'R²'))
        self.assertEqual(resolve_regression_permutation_scoring('MAE'), ('neg_mean_absolute_error', 'MAE'))
        self.assertEqual(
            resolve_regression_permutation_scoring('neg_root_mean_squared_error'),
            ('neg_root_mean_squared_error', 'RMSE'),
        )

    def test_metric_label_by_mode(self):
        from shared.interpretability.interpretability_session import permutation_importance_metric_label

        self.assertEqual(
            permutation_importance_metric_label(is_survival=True),
            'C-index',
        )
        self.assertEqual(
            permutation_importance_metric_label(gui_mode='regression', scoring='MAE'),
            'MAE',
        )
        self.assertEqual(
            permutation_importance_metric_label(gui_mode='classification'),
            '',
        )

    def test_compute_permutation_importance_passes_scoring(self):
        from shared.interpretability.interpretability_session import compute_permutation_importance

        X = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
        y = pd.Series([1.0, 2.0, 3.0])
        model = MagicMock()
        fake_result = MagicMock()
        fake_result.importances_mean = np.array([0.2, 0.1])

        with patch(
            'sklearn.inspection.permutation_importance',
            return_value=fake_result,
        ) as mocked:
            importances, names = compute_permutation_importance(
                model,
                X,
                y,
                gui_mode='regression',
                scoring='MAE',
            )

        self.assertEqual(list(importances), [0.2, 0.1])
        self.assertEqual(names, ['a', 'b'])
        self.assertEqual(mocked.call_args.kwargs['scoring'], 'neg_mean_absolute_error')


class TestPermutationExternalSplitSession(unittest.TestCase):
    def _make_gui(self, *, method='Permutation Importance', perm_split='External', external_path=''):
        from shared.gui.interpretability_gui import InterpretabilityGUI

        gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
        gui.method_combo = types.SimpleNamespace(currentText=lambda: method)
        gui.interpret_perm_split_combo = types.SimpleNamespace(currentText=lambda: perm_split)
        gui.interpret_explain_split_combo = types.SimpleNamespace(currentText=lambda: 'Test')
        gui.interpret_lime_split_combo = types.SimpleNamespace(currentText=lambda: 'Test')
        gui.interpret_survlime_split_combo = types.SimpleNamespace(currentText=lambda: 'Test')
        gui.external_features_display = types.SimpleNamespace(text=lambda: external_path)
        return gui

    def test_on_demand_split_uses_perm_combo(self):
        gui = self._make_gui(perm_split='External')
        self.assertEqual(gui._interpret_on_demand_explain_split(), 'external')
        gui.interpret_perm_split_combo = types.SimpleNamespace(currentText=lambda: 'Train')
        self.assertEqual(gui._interpret_on_demand_explain_split(), 'train')

    def test_cached_session_dropped_when_external_matrix_missing(self):
        gui = self._make_gui()
        interpret = types.SimpleNamespace(X_train=pd.DataFrame({'a': [1]}), X_test=pd.DataFrame({'a': [2]}))
        interpret.X_external = None
        interpret.y_train = None
        interpret.y_test = None
        interpret.y_external = None
        cached = {'interpret': interpret}
        self.assertIsNone(gui._cached_session_if_split_loaded(cached, 'external'))
        interpret.X_external = pd.DataFrame({'a': [3.0]})
        self.assertIs(gui._cached_session_if_split_loaded(cached, 'external'), cached)


if __name__ == '__main__':
    unittest.main()
