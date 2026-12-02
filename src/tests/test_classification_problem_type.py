# -*- coding: utf-8 -*-
"""Forced task type must match the label column's class count."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestResolveClassificationProblemType(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification.classification_imbalance import (
            count_target_classes,
            normalize_problem_type,
            resolve_classification_problem_type,
        )

        cls.count_target_classes = staticmethod(count_target_classes)
        cls.normalize_problem_type = staticmethod(normalize_problem_type)
        cls.resolve = staticmethod(resolve_classification_problem_type)

    def test_normalize(self):
        self.assertIsNone(self.normalize_problem_type(None))
        self.assertIsNone(self.normalize_problem_type('Auto-detect'))
        self.assertEqual(self.normalize_problem_type('Binary'), 'binary')
        self.assertEqual(self.normalize_problem_type('multi-class'), 'multiclass')

    def test_count_classes(self):
        self.assertEqual(self.count_target_classes([0, 1, 0, 1]), 2)
        self.assertEqual(self.count_target_classes(['a', 'b', 'c', 'a']), 3)
        self.assertEqual(self.count_target_classes([]), 0)

    def test_auto_binary(self):
        out = self.resolve(None, 2)
        self.assertEqual(out['problem_type'], 'binary')
        self.assertFalse(out['overridden'])

    def test_auto_multiclass(self):
        out = self.resolve(None, 4)
        self.assertEqual(out['problem_type'], 'multiclass')
        self.assertFalse(out['overridden'])

    def test_forced_binary_matches(self):
        out = self.resolve('binary', 2)
        self.assertEqual(out['problem_type'], 'binary')
        self.assertFalse(out['overridden'])

    def test_forced_binary_on_multiclass_overrides(self):
        out = self.resolve('binary', 3)
        self.assertEqual(out['problem_type'], 'multiclass')
        self.assertTrue(out['overridden'])
        self.assertEqual(out['requested'], 'binary')
        self.assertIn('User selected binary', out['message'])

    def test_forced_multiclass_on_binary_overrides(self):
        out = self.resolve('multiclass', 2)
        self.assertEqual(out['problem_type'], 'binary')
        self.assertTrue(out['overridden'])
        self.assertEqual(out['requested'], 'multiclass')

    def test_forced_multiclass_matches(self):
        out = self.resolve('multiclass', 5)
        self.assertEqual(out['problem_type'], 'multiclass')
        self.assertFalse(out['overridden'])

    def test_too_few_classes(self):
        with self.assertRaises(ValueError):
            self.resolve('binary', 1)
        with self.assertRaises(ValueError):
            self.resolve(None, 0)


if __name__ == '__main__':
    unittest.main()
