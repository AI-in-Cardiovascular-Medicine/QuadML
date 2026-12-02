# -*- coding: utf-8 -*-
"""Pre-prepare Class label visibility for multi-class interpretability."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)


class TestMulticlassClassLabelBeforePrepare(unittest.TestCase):
    def _gui(self, **kwargs):
        from shared.gui.interpretability_gui import InterpretabilityGUI

        gui = InterpretabilityGUI.__new__(InterpretabilityGUI)
        gui.parent = SimpleNamespace(
            current_mode='classification',
            is_multiclass_classification_task=lambda: True,
            results_gui=None,
            df=None,
            get_selected_label_column=lambda: None,
        )
        gui._current_gui_mode = lambda: 'classification'
        gui._is_multiclass_classification_task = lambda: True
        gui._interpret_obj_from_cache = lambda: None
        gui._file_selection_outcome_names = lambda: []
        gui._interpret_combo_pipeline_stem = lambda _c: None
        gui._interpret_pipeline_stem_from_data = lambda _d: 'pipe'
        gui.interpret_pipeline_combo = None
        gui.train_features_display = SimpleNamespace(text=lambda: '')
        gui.test_features_display = SimpleNamespace(text=lambda: '')
        for key, value in kwargs.items():
            setattr(gui, key, value)
        return gui

    def test_labels_from_results_class_names_before_session(self):
        gui = self._gui()
        gui.parent.results_gui = SimpleNamespace(
            load_pipeline_results=lambda **_k: [
                {
                    'type': 'csv',
                    'data': {
                        'Classifier': 'LogisticRegression',
                        'Class Names': [0, 1, 2],
                        'Problem Type': 'multiclass',
                    },
                },
            ],
        )
        labels = gui._classification_class_labels(None)
        self.assertEqual(labels, [0, 1, 2])

    def test_labels_from_train_csv_before_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'train_features.csv')
            pd.DataFrame(
                {
                    'f0': [1, 2, 3, 4],
                    'target': [0, 1, 2, 1],
                },
            ).to_csv(path, index=False)
            gui = self._gui()
            gui.train_features_display = SimpleNamespace(text=lambda: path)
            labels = gui._classification_class_labels(None)
        self.assertEqual(labels, [0, 1, 2])

    def test_populate_shap_class_combo_visible_without_interpret(self):
        from PyQt5.QtWidgets import QApplication, QComboBox, QLabel

        app = QApplication.instance() or QApplication([])
        gui = self._gui()
        gui.parent.results_gui = SimpleNamespace(
            load_pipeline_results=lambda **_k: [
                {
                    'type': 'csv',
                    'data': {
                        'Classifier': 'RF',
                        'Class Names': [0, 1, 2],
                    },
                },
            ],
        )
        combo = QComboBox()
        label = QLabel('Class label:')
        gui.interpret_shap_class_combo = combo
        gui.interpret_shap_class_label = label
        gui._populate_shap_class_combo(None)
        self.assertTrue(combo.isVisible())
        self.assertTrue(label.isVisible())
        self.assertEqual([combo.itemText(i) for i in range(combo.count())], ['0', '1', '2'])
        self.assertEqual(combo.currentIndex(), 0)

    def test_prepare_thread_accepts_shap_class_index(self):
        from shared.gui.interpretability_gui import InterpretabilityAnalysisThread

        thread = InterpretabilityAnalysisThread(
            None,
            'SHAP',
            'model.pkl',
            'train.csv',
            'test.csv',
            MagicMock(),
            prepare_only=True,
            shap_class_index=2,
        )
        self.assertEqual(thread.shap_class_index, 2)


if __name__ == '__main__':
    unittest.main()
