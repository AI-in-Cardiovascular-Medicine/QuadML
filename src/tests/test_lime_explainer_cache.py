# -*- coding: utf-8 -*-
"""Tests for LIME explainer prepare/cache reuse."""
from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


class TestLimeExplainerCache(unittest.TestCase):
    def _make_interpret(self):
        from shared.interpretability.interpretability_session import Interpret

        X_train = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
        X_test = pd.DataFrame({'a': [1.5, 2.5], 'b': [4.5, 5.5]})
        y_train = pd.Series([10.0, 20.0, 30.0])
        y_test = pd.Series([15.0, 25.0])
        model = MagicMock()
        model.predict = MagicMock(return_value=[15.0, 25.0])
        interpret = Interpret(model, X_train, X_test, y_train, y_test, method='lime')
        interpret.gui_mode = 'regression'
        interpret.is_survival = False
        return interpret

    def test_run_lime_prepares_explainer_without_explain_instance(self):
        interpret = self._make_interpret()
        fake_explainer = MagicMock()

        with patch(
            'shared.interpretability.interpretability_session.lime_tabular.LimeTabularExplainer',
            return_value=fake_explainer,
        ) as ctor:
            interpret._run_lime()

        self.assertIs(interpret.lime_explainer, fake_explainer)
        self.assertEqual(interpret.lime_mode, 'regression')
        self.assertIsNone(interpret.lime_explanation)
        fake_explainer.explain_instance.assert_not_called()
        self.assertEqual(ctor.call_count, 1)

    def test_ensure_lime_explainer_reuses_prepared_instance(self):
        interpret = self._make_interpret()
        fake_explainer = MagicMock()

        with patch(
            'shared.interpretability.interpretability_session.lime_tabular.LimeTabularExplainer',
            return_value=fake_explainer,
        ) as ctor:
            interpret._run_lime()
            again, predict_fn = interpret.ensure_lime_explainer()

        self.assertIs(again, fake_explainer)
        self.assertTrue(callable(predict_fn))
        self.assertEqual(ctor.call_count, 1)

    def test_ensure_lime_explainer_rebuilds_when_class_names_change(self):
        interpret = self._make_interpret()
        first = MagicMock(name='first')
        second = MagicMock(name='second')

        with patch(
            'shared.interpretability.interpretability_session.lime_tabular.LimeTabularExplainer',
            side_effect=[first, second],
        ) as ctor:
            interpret._run_lime()
            reused, _ = interpret.ensure_lime_explainer()
            rebuilt, _ = interpret.ensure_lime_explainer(class_names=['neg', 'pos'])

        self.assertIs(reused, first)
        self.assertIs(rebuilt, second)
        self.assertEqual(ctor.call_count, 2)

    def test_explain_lime_instance_caches_by_instance(self):
        interpret = self._make_interpret()
        fake_explainer = MagicMock()
        explanation_a = MagicMock(name='exp_a')
        explanation_b = MagicMock(name='exp_b')
        fake_explainer.explain_instance.side_effect = [explanation_a, explanation_b]

        with patch(
            'shared.interpretability.interpretability_session.lime_tabular.LimeTabularExplainer',
            return_value=fake_explainer,
        ):
            interpret._run_lime()

        first = interpret.explain_lime_instance(0, num_features=2)
        second = interpret.explain_lime_instance(0, num_features=2)
        third = interpret.explain_lime_instance(1, num_features=2)

        self.assertIs(first, explanation_a)
        self.assertIs(second, explanation_a)
        self.assertIs(third, explanation_b)
        self.assertEqual(fake_explainer.explain_instance.call_count, 2)
        self.assertIs(interpret.lime_explanation, explanation_b)


if __name__ == '__main__':
    unittest.main()
