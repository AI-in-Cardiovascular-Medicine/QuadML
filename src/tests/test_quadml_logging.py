# -*- coding: utf-8 -*-
"""Unit tests for shared.app.quadml_logging."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestQuadMLLogging(unittest.TestCase):
    def setUp(self):
        import shared.app.quadml_logging as ql

        self.ql = ql
        self.ql.reset_quadml_logging_for_tests()
        for key in (
            ql.QUADML_SEARCH_RUN_ID_ENV,
            ql.QUADML_CONFIG_ID_ENV,
            ql.QUADML_LOG_PATH_ENV,
        ):
            os.environ.pop(key, None)

    def tearDown(self):
        self.ql.reset_quadml_logging_for_tests()
        for key in (
            self.ql.QUADML_SEARCH_RUN_ID_ENV,
            self.ql.QUADML_CONFIG_ID_ENV,
            self.ql.QUADML_LOG_PATH_ENV,
        ):
            os.environ.pop(key, None)

    def test_make_config_id_stable(self):
        a = self.ql.make_config_id(r'L:\runs\demo', mode='classification')
        b = self.ql.make_config_id(r'L:\runs\demo', mode='classification')
        c = self.ql.make_config_id(r'L:\runs\other', mode='classification')
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 12)

    def test_configure_idempotent_and_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(self.ql, '_logs_dir', return_value=tmp):
                path1 = self.ql.configure_quadml_logging(role='search', enqueue=False)
                path2 = self.ql.configure_quadml_logging(role='search', enqueue=False)
            self.assertEqual(path1, path2)
            self.assertTrue(os.path.isfile(path1))
            self.ql.set_logging_context(run_id='runABC', config_id='cfg123')
            from loguru import logger
            logger.info('audit probe message')
            logger.complete()
            with open(path1, encoding='utf-8') as fh:
                text = fh.read()
            self.assertIn('audit probe message', text)
            self.assertIn('run=runABC', text)
            self.assertIn('config=cfg123', text)
            self.ql.reset_quadml_logging_for_tests()

    def test_copy_run_log_to_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = os.path.join(tmp, 'logs')
            out_dir = os.path.join(tmp, 'out')
            os.makedirs(log_dir)
            with mock.patch.object(self.ql, '_logs_dir', return_value=log_dir):
                path = self.ql.configure_quadml_logging(role='search', enqueue=False)
            from loguru import logger
            logger.info('copy-me')
            logger.complete()
            dest = self.ql.copy_run_log_to_output(out_dir)
            self.assertIsNotNone(dest)
            self.assertTrue(os.path.isfile(dest))
            self.assertEqual(os.path.basename(dest), self.ql.RUN_LOG_FILENAME)
            with open(dest, encoding='utf-8') as fh:
                text = fh.read()
            self.assertIn('copy-me', text)
            self.assertIn('--- QuadML log locations ---', text)
            self.assertIn('process_log:', text)
            self.assertIn('logs_dir:', text)
            self.assertTrue(os.path.isfile(path))
            self.ql.reset_quadml_logging_for_tests()


if __name__ == '__main__':
    unittest.main()
