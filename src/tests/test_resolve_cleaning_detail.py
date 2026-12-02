# -*- coding: utf-8 -*-
"""resolve_cleaning_detail must not keep baseline-only None over the user method."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestResolveCleaningDetail(unittest.TestCase):
    def test_prefers_cleaning_method_when_detail_is_baseline_none(self):
        from shared.results.run_config_report import resolve_cleaning_detail

        search = SimpleNamespace(
            cleaning_method='Z-Score',
            cleaning_detail={
                'method': 'None',
                'parameters': {'row_missing_pct': 50},
                'parameter_selection': 'none',
                'notes': 'Baseline hygiene only',
            },
        )
        detail = resolve_cleaning_detail(search)
        self.assertEqual(detail['method'], 'Z-Score')
        self.assertEqual(detail['parameters']['row_missing_pct'], 50)

    def test_keeps_explicit_detail_method(self):
        from shared.results.run_config_report import resolve_cleaning_detail

        search = SimpleNamespace(
            cleaning_method='Z-Score',
            cleaning_detail={
                'method': 'Interquartile Range',
                'parameters': {'constant_value': 1.5},
                'parameter_selection': 'user',
            },
        )
        detail = resolve_cleaning_detail(search)
        self.assertEqual(detail['method'], 'Interquartile Range')


if __name__ == '__main__':
    unittest.main()
