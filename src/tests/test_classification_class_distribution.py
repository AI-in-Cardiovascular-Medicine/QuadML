# -*- coding: utf-8 -*-
"""Class distribution payload helpers for classification Visualization charts."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

_MODULE_PATH = _CODE_DIR / 'classification' / 'classification_imbalance.py'
_spec = importlib.util.spec_from_file_location('classification_imbalance_cd_test', _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
_ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ci)

class_distribution_from_cm = _ci.class_distribution_from_cm
class_distribution_payload = _ci.class_distribution_payload
write_imbalance_run_config = _ci.write_imbalance_run_config
load_class_balance_report = _ci.load_class_balance_report


class TestClassDistributionPayload(unittest.TestCase):
    def test_payload_aligned_to_class_codes(self):
        y = [0, 0, 1, 1, 1]
        payload = class_distribution_payload(
            y, class_codes=[0, 1], display_labels=['Neg', 'Pos'],
        )
        self.assertIsNotNone(payload)
        self.assertEqual(payload['labels'], ['Neg', 'Pos'])
        self.assertEqual(payload['counts'], [2, 3])
        self.assertEqual(payload['n_samples'], 5)
        self.assertAlmostEqual(sum(payload['proportions']), 1.0, places=12)

    def test_payload_includes_zero_count_class(self):
        y = [0, 0, 0]
        payload = class_distribution_payload(
            y, class_codes=[0, 1], display_labels=['A', 'B'],
        )
        self.assertEqual(payload['counts'], [3, 0])
        self.assertEqual(payload['n_classes'], 2)

    def test_from_cm_row_sums(self):
        cm = np.array([[10, 2], [1, 7]], dtype=float)
        payload = class_distribution_from_cm(cm, display_labels=['No', 'Yes'])
        self.assertEqual(payload['labels'], ['No', 'Yes'])
        self.assertEqual(payload['counts'], [12, 8])
        self.assertEqual(payload['n_samples'], 20)

    def test_balance_report_persists_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            splits = {
                'train': class_distribution_payload([0, 1, 1], class_codes=[0, 1]),
                'test': class_distribution_payload([0, 0, 1], class_codes=[0, 1]),
            }
            path = write_imbalance_run_config(
                tmp,
                {
                    'class_balance': {'n_samples': 3},
                    'class_distribution_splits': splits,
                },
            )
            self.assertTrue(path)
            loaded = load_class_balance_report(tmp)
            self.assertIn('class_distribution_splits', loaded)
            self.assertEqual(
                loaded['class_distribution_splits']['train']['counts'], [1, 2],
            )


class TestClassDistributionExtract(unittest.TestCase):
    def test_normalize_handles_numpy_arrays(self):
        from classification.classification_visualization import (
            _normalize_class_distribution_payload,
        )

        payload = _normalize_class_distribution_payload({
            'labels': np.array(['a', 'b'], dtype=object),
            'counts': np.array([4.0, 6.0]),
            'proportions': np.array([0.4, 0.6]),
            'n_samples': np.array([10.0]),
        })
        self.assertEqual(payload['labels'], ['a', 'b'])
        self.assertEqual(int(payload['n_samples']), 10)
        np.testing.assert_array_equal(payload['counts'], [4.0, 6.0])

    def test_extract_from_balance_report(self):
        from classification.classification_visualization import (
            extract_class_distribution_payload,
        )

        with tempfile.TemporaryDirectory() as tmp:
            write_imbalance_run_config(
                tmp,
                {
                    'class_distribution_splits': {
                        'test': {
                            'labels': ['A', 'B'],
                            'counts': [3, 7],
                            'proportions': [0.3, 0.7],
                            'n_samples': 10,
                        },
                    },
                },
            )
            payload = extract_class_distribution_payload({}, 'test', results_root=tmp)
            self.assertIsNotNone(payload)
            self.assertEqual(payload['labels'], ['A', 'B'])
            self.assertEqual(list(payload['counts']), [3.0, 7.0])

    def test_extract_from_cm_fallback(self):
        from classification.classification_visualization import (
            extract_class_distribution_payload,
        )

        data = {
            'Confusion_matrix Test': [[5, 1], [2, 4]],
            'Class Labels': ['X', 'Y'],
            'Class Names': [0, 1],
        }
        payload = extract_class_distribution_payload(data, 'test', results_root=None)
        self.assertIsNotNone(payload)
        self.assertEqual(list(payload['counts']), [6.0, 6.0])


if __name__ == '__main__':
    unittest.main()
