# -*- coding: utf-8 -*-
"""Environment manifest for run-config reproducibility."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestEnvironmentManifest(unittest.TestCase):
    def test_build_environment_manifest_keys(self):
        from shared.results.environment_manifest import (
            QUADML_VERSION,
            build_environment_manifest,
        )

        env = build_environment_manifest()
        self.assertEqual(env['quadml_version'], QUADML_VERSION)
        self.assertIn('python_version', env)
        self.assertIn('python_executable', env)
        self.assertIn('platform', env)
        self.assertIsInstance(env['packages'], dict)
        self.assertIn('git_commit', env)
        # git_commit is str when run from a checkout, else None
        self.assertTrue(env['git_commit'] is None or isinstance(env['git_commit'], str))
        if env['packages']:
            name, version = next(iter(env['packages'].items()))
            self.assertTrue(name)
            self.assertTrue(version)


if __name__ == '__main__':
    unittest.main()
