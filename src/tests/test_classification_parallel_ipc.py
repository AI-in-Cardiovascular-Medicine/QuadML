# -*- coding: utf-8 -*-
"""Unit tests for Parallel IPC payload slimming."""
from __future__ import annotations

import unittest

from classification.search_classification import (
    build_slim_plot_ipc_payload,
    is_parallel_heavy_result_key,
    slim_classification_result_for_ipc,
)


class TestClassificationParallelIpcSlimming(unittest.TestCase):
    def test_heavy_key_detection(self):
        self.assertTrue(is_parallel_heavy_result_key('TPR Train'))
        self.assertTrue(is_parallel_heavy_result_key('FPR Test'))
        self.assertTrue(is_parallel_heavy_result_key('Confusion_matrix Train'))
        self.assertTrue(is_parallel_heavy_result_key('Precision Values Test'))
        self.assertTrue(is_parallel_heavy_result_key('FPR OVR Train'))
        self.assertTrue(is_parallel_heavy_result_key('Decision Curve Train'))
        self.assertFalse(is_parallel_heavy_result_key('Accuracy Train'))
        self.assertFalse(is_parallel_heavy_result_key('ROC-AUC Test'))
        self.assertFalse(is_parallel_heavy_result_key('True Positive Test'))
        self.assertFalse(is_parallel_heavy_result_key('Precision Test'))

    def test_slim_result_keeps_scalars(self):
        raw = {
            'Accuracy Train': 0.9,
            'TPR Train': [0.0, 0.5, 1.0],
            'FPR Train': [0.0, 0.2, 1.0],
            'Confusion_matrix Train': [[1, 0], [0, 1]],
            'ROC-AUC Train': 0.85,
            'True Positive Train': 10,
        }
        slim = slim_classification_result_for_ipc(raw)
        self.assertEqual(slim['Accuracy Train'], 0.9)
        self.assertEqual(slim['ROC-AUC Train'], 0.85)
        self.assertEqual(slim['True Positive Train'], 10)
        self.assertNotIn('TPR Train', slim)
        self.assertNotIn('FPR Train', slim)
        self.assertNotIn('Confusion_matrix Train', slim)

    def test_slim_none_passthrough(self):
        self.assertIsNone(slim_classification_result_for_ipc(None))
        self.assertEqual(slim_classification_result_for_ipc({}), {})

    def test_slim_plot_payload_has_no_curve_fields(self):
        payload = build_slim_plot_ipc_payload(
            clf_key='stem',
            clf_name='Random Forest',
            output_folder='/tmp/out',
            problem_type='binary',
            plots_written=True,
            external_csv_res={'Accuracy External': 0.8, 'TPR External': [0, 1]},
            external_res={'Accuracy External': 0.8, 'FPR External': [0, 1]},
        )
        self.assertEqual(payload['clf_key'], 'stem')
        self.assertTrue(payload['plots_written'])
        self.assertNotIn('roc_train_data', payload)
        self.assertNotIn('cm_train', payload)
        self.assertNotIn('gains_test_data', payload)
        self.assertEqual(payload['external_csv_res']['Accuracy External'], 0.8)
        self.assertNotIn('TPR External', payload['external_csv_res'])
        self.assertNotIn('FPR External', payload['external_res'])


if __name__ == '__main__':
    unittest.main()
