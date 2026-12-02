# -*- coding: utf-8 -*-
"""save_result_to_json takes external_result, so external metrics go in the combo *_results.json (no twin external JSON)."""
from __future__ import annotations

import inspect
import unittest

from classification import search_classification as mod


class TestExternalJsonOnce(unittest.TestCase):
    def test_save_result_to_json_accepts_external_result(self):
        sig = inspect.signature(mod.SearchMethod.save_result_to_json)
        self.assertIn('external_result', sig.parameters)

if __name__ == '__main__':
    unittest.main()
