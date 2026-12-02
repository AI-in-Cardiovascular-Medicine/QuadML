# -*- coding: utf-8 -*-
"""Train/Test SHAP prepare-once cache for interpretability."""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import numpy as np
import pandas as pd


class TestShapExplainSplitCache(unittest.TestCase):
    def _make_interpret(self):
        from shared.interpretability.interpretability_session import Interpret

        X_train = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
        X_test = pd.DataFrame({'a': [1.5, 2.5], 'b': [4.5, 5.5]})
        y_train = pd.Series([0.0, 1.0, 2.0])
        y_test = pd.Series([0.5, 1.5])
        model = MagicMock()
        model.predict = MagicMock(side_effect=lambda X: np.zeros(len(X)))
        interpret = Interpret(model, X_train, X_test, y_train, y_test, method='shap')
        interpret.gui_mode = 'regression'
        return interpret

    def _make_shap_like(self, n_rows: int = 2, n_features: int = 2):
        values = np.zeros((n_rows, n_features), dtype=float)
        obj = types.SimpleNamespace(
            values=values,
            shape=values.shape,
            base_values=np.zeros(n_rows),
        )
        return obj

    def test_finalize_stores_per_split_without_clobbering(self):
        interpret = self._make_interpret()
        train_vals = self._make_shap_like(3, 2)
        test_vals = self._make_shap_like(2, 2)

        interpret.explain_split = 'test'
        interpret._finalize_shap_values(test_vals)
        self.assertIs(interpret.shap_values_by_split['test'], test_vals)
        self.assertIs(interpret.shap_values, test_vals)

        interpret.explain_split = 'train'
        interpret._finalize_shap_values(train_vals)
        self.assertIs(interpret.shap_values_by_split['train'], train_vals)
        self.assertIs(interpret.shap_values_by_split['test'], test_vals)
        self.assertIs(interpret.shap_values, train_vals)
        self.assertTrue(interpret.has_shap_values_for_split('train'))
        self.assertTrue(interpret.has_shap_values_for_split('test'))

    def test_get_shap_values_for_split_legacy_fallback(self):
        interpret = self._make_interpret()
        legacy = object()
        interpret.shap_values = legacy
        interpret.explain_split = 'test'
        interpret.shap_values_by_split = {}
        self.assertIs(interpret.get_shap_values_for_split('test'), legacy)
        self.assertIsNone(interpret.get_shap_values_for_split('train'))

    def test_resolve_uses_cache_not_explainer_call(self):
        from shared.gui.interpretability_gui import InterpretabilityGUI

        interpret = self._make_interpret()
        train_vals = object()
        test_vals = object()
        interpret.shap_values_by_split = {'train': train_vals, 'test': test_vals}
        interpret.explainer = MagicMock(side_effect=AssertionError('must not recompute'))

        gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
        gui.interpret_explain_split_combo = types.SimpleNamespace(currentText=lambda: 'Train')
        shap_values, X_plot = gui._resolve_shap_values_and_X(interpret)
        self.assertIs(shap_values, train_vals)
        self.assertIs(X_plot, interpret.X_train)
        interpret.explainer.assert_not_called()

        gui.interpret_explain_split_combo = types.SimpleNamespace(currentText=lambda: 'Test')
        shap_values, X_plot = gui._resolve_shap_values_and_X(interpret)
        self.assertIs(shap_values, test_vals)
        self.assertIs(X_plot, interpret.X_test)

    def test_resolve_raises_when_split_not_prepared(self):
        from shared.gui.interpretability_gui import InterpretabilityGUI

        interpret = self._make_interpret()
        interpret.shap_values_by_split = {'test': object()}
        gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
        gui.interpret_explain_split_combo = types.SimpleNamespace(currentText=lambda: 'Train')
        with self.assertRaises(ValueError) as ctx:
            gui._resolve_shap_values_and_X(interpret)
        self.assertIn('train', str(ctx.exception).lower())

    def test_merge_preserves_other_split(self):
        from shared.gui.interpretability_gui import InterpretabilityGUI

        old = self._make_interpret()
        new = self._make_interpret()
        old.shap_values_by_split = {'test': object()}
        new.explain_split = 'train'
        new.shap_values_by_split = {'train': object()}
        InterpretabilityGUI._merge_shap_split_cache(old, new)
        self.assertIn('test', new.shap_values_by_split)
        self.assertIn('train', new.shap_values_by_split)

    def test_merge_skips_split_explained_for_another_class(self):
        # Test(class 0) to Train(class 2) must not bring class-0 Test values along.
        from shared.gui.interpretability_gui import InterpretabilityGUI

        old = self._make_interpret()
        new = self._make_interpret()
        old.shap_values_by_split = {'test': object()}
        old.shap_class_index_by_split = {'test': 0}
        old.shap_values_class_index = 0
        new.shap_values_by_split = {'train': object()}
        new.shap_class_index_by_split = {'train': 2}
        new.shap_values_class_index = 2
        InterpretabilityGUI._merge_shap_split_cache(old, new)
        self.assertNotIn('test', new.shap_values_by_split)

        old.shap_class_index_by_split = {'test': 2}
        InterpretabilityGUI._merge_shap_split_cache(old, new)
        self.assertIn('test', new.shap_values_by_split)
        self.assertEqual(new.shap_class_index_by_split['test'], 2)

    def test_resolve_uses_subsampled_shap_X_by_split(self):
        """Survival Kernel SHAP may explain fewer rows than full Test/Train."""
        from shared.gui.interpretability_gui import InterpretabilityGUI

        interpret = self._make_interpret()
        subsample = interpret.X_test.iloc[[0]].copy()
        test_vals = self._make_shap_like(1, 2)
        interpret.shap_values_by_split = {'test': test_vals}
        interpret.shap_X_by_split = {'test': subsample}
        interpret.explain_split = 'test'

        gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
        gui.interpret_explain_split_combo = types.SimpleNamespace(currentText=lambda: 'Test')
        shap_values, X_plot = gui._resolve_shap_values_and_X(interpret)
        self.assertIs(shap_values, test_vals)
        self.assertIs(X_plot, subsample)
        self.assertEqual(len(X_plot), test_vals.shape[0])
        self.assertNotEqual(len(X_plot), len(interpret.X_test))

    def test_merge_preserves_shap_X_by_split(self):
        from shared.gui.interpretability_gui import InterpretabilityGUI

        old = self._make_interpret()
        new = self._make_interpret()
        old_x = old.X_test.iloc[[0]].copy()
        old.shap_values_by_split = {'test': object()}
        old.shap_X_by_split = {'test': old_x}
        new.explain_split = 'train'
        new.shap_values_by_split = {'train': object()}
        new.shap_X_by_split = {'train': new.X_train}
        InterpretabilityGUI._merge_shap_split_cache(old, new)
        self.assertIs(new.shap_X_by_split['test'], old_x)
        self.assertIn('train', new.shap_X_by_split)

    def test_normalize_explain_split_includes_external(self):
        from shared.interpretability.interpretability_session import Interpret

        self.assertEqual(Interpret.normalize_explain_split('External'), 'external')
        self.assertEqual(Interpret.normalize_explain_split('external set'), 'external')
        self.assertEqual(Interpret.normalize_explain_split('Train'), 'train')
        self.assertEqual(Interpret.normalize_explain_split(None), 'test')

    def test_resolve_uses_external_matrix(self):
        from shared.gui.interpretability_gui import InterpretabilityGUI

        interpret = self._make_interpret()
        interpret.X_external = pd.DataFrame({'a': [9.0], 'b': [8.0]})
        ext_vals = object()
        interpret.shap_values_by_split = {'external': ext_vals}
        gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
        gui.interpret_explain_split_combo = types.SimpleNamespace(currentText=lambda: 'External')
        shap_values, X_plot = gui._resolve_shap_values_and_X(interpret)
        self.assertIs(shap_values, ext_vals)
        self.assertIs(X_plot, interpret.X_external)


def test_shap_algorithm_key_from_explainer_classes():
    from shared.interpretability.interpretability_session import (
        shap_algorithm_display_name,
        shap_algorithm_key_from_explainer,
    )

    class PermutationExplainer:
        pass

    class ExactExplainer:
        pass

    class KernelExplainer:
        pass

    assert shap_algorithm_key_from_explainer(PermutationExplainer()) == 'permutation'
    assert shap_algorithm_key_from_explainer(ExactExplainer()) == 'exact'
    assert shap_algorithm_key_from_explainer(KernelExplainer()) == 'kernel'
    assert shap_algorithm_display_name('permutation') == 'Permutation SHAP'
    assert shap_algorithm_display_name('exact') == 'Exact SHAP'
    assert shap_algorithm_display_name('kernel') == 'Kernel SHAP'


def test_record_shap_algorithm_stores_label():
    interpret = TestShapExplainSplitCache()._make_interpret()

    class PermutationExplainer:
        pass

    interpret.record_shap_algorithm(PermutationExplainer())
    assert interpret.shap_algorithm == 'permutation'
    assert interpret.shap_algorithm_label == 'Permutation SHAP'


def test_shap_plot_title_appends_auto_algorithm():
    from shared.interpretability.interpretability_plot_style import shap_plot_title

    interpret = TestShapExplainSplitCache()._make_interpret()
    interpret.method = 'shap'
    interpret.shap_algorithm_label = 'Permutation SHAP'
    title = shap_plot_title('SHAP Summary', interpret)
    assert title.endswith('[Permutation SHAP]')
    interpret.method = 'shap_kernel'
    kernel_title = shap_plot_title('SHAP Summary', interpret)
    assert '[Permutation SHAP]' not in kernel_title


if __name__ == '__main__':
    unittest.main()
