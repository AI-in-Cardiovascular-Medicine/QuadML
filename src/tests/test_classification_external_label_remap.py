# -*- coding: utf-8 -*-
"""Multiclass external label remapping must hard-fail when unsafe."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestExternalLabelRemap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import classification_visualization as viz

        cls.viz = viz

    def _write_maps(self, train_payload, ext_payload):
        root = tempfile.mkdtemp()
        train_path = Path(root) / 'train' / 'class_label_map.json'
        ext_path = Path(root) / 'external' / 'class_label_map.json'
        train_path.parent.mkdir(parents=True)
        ext_path.parent.mkdir(parents=True)
        train_path.write_text(json.dumps(train_payload), encoding='utf-8')
        ext_path.write_text(json.dumps(ext_payload), encoding='utf-8')
        return str(train_path), str(ext_path)

    def test_code_map_swapped_labels(self):
        train_enc = {'A': 0, 'B': 1, 'C': 2}
        # External factorization ordered differently.
        ext_labels = ['B', 'C', 'A']
        mapping = self.viz.build_external_to_train_code_map(train_enc, ext_labels)
        self.assertEqual(mapping, {0: 1, 1: 2, 2: 0})

    def test_nested_payload_extraction(self):
        payload = {
            'columns': {
                'Target': {
                    'encoding': {'A': 0, 'B': 1},
                    'labels_by_code': ['A', 'B'],
                }
            }
        }
        encoding, labels = self.viz.encoding_and_labels_from_map_payload(payload, 'Target')
        self.assertEqual(encoding, {'A': 0, 'B': 1})
        self.assertEqual(labels, ['A', 'B'])

    def test_remap_success(self):
        train_path, ext_path = self._write_maps(
            {'encoding': {'A': 0, 'B': 1, 'C': 2}, 'labels_by_code': ['A', 'B', 'C']},
            {'encoding': {'B': 0, 'C': 1, 'A': 2}, 'labels_by_code': ['B', 'C', 'A']},
        )
        y_ext = pd.Series([0, 1, 2, 0])
        mapped, valid, stats = self.viz.remap_external_multiclass_labels(
            y_ext, train_path, ext_path,
        )
        self.assertTrue(bool(valid.all()))
        self.assertEqual(list(mapped), [1, 2, 0, 1])
        self.assertEqual(stats['n_dropped'], 0)

    def test_missing_external_map_raises(self):
        root = tempfile.mkdtemp()
        train_path = Path(root) / 'class_label_map.json'
        train_path.write_text(
            json.dumps({'encoding': {'A': 0, 'B': 1}, 'labels_by_code': ['A', 'B']}),
            encoding='utf-8',
        )
        with self.assertRaises(self.viz.ExternalLabelRemapError):
            self.viz.remap_external_multiclass_labels(
                pd.Series([0, 1]),
                str(train_path),
                str(Path(root) / 'missing.json'),
            )

    def test_no_overlap_raises(self):
        train_path, ext_path = self._write_maps(
            {'encoding': {'A': 0, 'B': 1}, 'labels_by_code': ['A', 'B']},
            {'encoding': {'X': 0, 'Y': 1}, 'labels_by_code': ['X', 'Y']},
        )
        with self.assertRaises(self.viz.ExternalLabelRemapError):
            self.viz.remap_external_multiclass_labels(
                pd.Series([0, 1]), train_path, ext_path,
            )

    def test_zero_mapped_rows_raises(self):
        train_path, ext_path = self._write_maps(
            {'encoding': {'A': 0, 'B': 1}, 'labels_by_code': ['A', 'B']},
            {'encoding': {'A': 0, 'B': 1}, 'labels_by_code': ['A', 'B']},
        )
        # Codes 5/6 are not in the external map, so nothing remaps.
        with self.assertRaises(self.viz.ExternalLabelRemapError):
            self.viz.remap_external_multiclass_labels(
                pd.Series([5, 6]), train_path, ext_path,
            )

    def test_partial_unknown_codes_dropped(self):
        train_path, ext_path = self._write_maps(
            {'encoding': {'A': 0, 'B': 1}, 'labels_by_code': ['A', 'B']},
            {'encoding': {'A': 0, 'B': 1}, 'labels_by_code': ['A', 'B']},
        )
        mapped, valid, stats = self.viz.remap_external_multiclass_labels(
            pd.Series([0, 9, 1]), train_path, ext_path,
        )
        self.assertEqual(list(mapped), [0, 1])
        self.assertEqual(stats['n_dropped'], 1)
        self.assertEqual(int(valid.sum()), 2)

    def test_single_class_external_map_remaps_to_training_code(self):
        """External cohort with only class C factorizes to 0; map must remap to train's C."""
        train_path, ext_path = self._write_maps(
            {
                'encoding': {'A': 0, 'B': 1, 'C': 2},
                'labels_by_code': ['A', 'B', 'C'],
            },
            {
                'encoding': {'C': 0},
                'labels_by_code': ['C'],
            },
        )
        mapped, valid, stats = self.viz.remap_external_multiclass_labels(
            pd.Series([0, 0, 0]), train_path, ext_path,
        )
        self.assertTrue(bool(valid.all()))
        self.assertEqual(list(mapped), [2, 2, 2])
        self.assertEqual(stats['n_dropped'], 0)


if __name__ == '__main__':
    unittest.main()
