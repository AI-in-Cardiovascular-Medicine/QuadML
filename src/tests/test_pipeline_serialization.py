# -*- coding: utf-8 -*-
"""Pipeline .pkl sidecar versions and load checks."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestPipelineSerialization(unittest.TestCase):
    def test_save_writes_meta_sidecar(self):
        from sklearn.linear_model import LogisticRegression

        from shared.pipeline.pipeline_serialization import (
            pipeline_meta_path,
            read_pipeline_meta,
            save_pipeline_joblib,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'model.pkl')
            clf = LogisticRegression(max_iter=50)
            clf.fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
            save_pipeline_joblib(path, clf)
            self.assertTrue(os.path.isfile(path))
            meta_path = pipeline_meta_path(path)
            self.assertTrue(os.path.isfile(meta_path))
            meta = read_pipeline_meta(path)
            self.assertIsInstance(meta, dict)
            self.assertEqual(meta.get('format'), 'joblib')
            self.assertIn('packages', meta)
            self.assertIn('scikit-learn', meta['packages'])

    def test_load_reports_missing_sidecar(self):
        from joblib import dump
        from sklearn.linear_model import LogisticRegression

        from shared.pipeline.pipeline_serialization import load_pipeline_pkl

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'legacy.pkl')
            clf = LogisticRegression(max_iter=50)
            clf.fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
            dump(clf, path)
            model, warnings = load_pipeline_pkl(path)
            self.assertIsNotNone(model)
            self.assertTrue(any('No version sidecar' in w for w in warnings))

    def test_compare_detects_package_mismatch(self):
        from shared.pipeline.pipeline_serialization import compare_pipeline_versions

        meta = {
            'schema_version': 1,
            'quadml_version': '1.0',
            'packages': {'scikit-learn': '0.0.0-not-installed'},
        }
        warnings = compare_pipeline_versions(meta)
        self.assertTrue(any('scikit-learn' in w for w in warnings))

    def test_pickle_or_joblib_writes_meta(self):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LinearRegression

        from shared.pipeline.pipeline_serialization import (
            pipeline_meta_path,
            save_pipeline_pickle_or_joblib,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'surv_like.pkl')
            pipe = Pipeline([
                ('scaler', StandardScaler()),
                ('model', LinearRegression()),
            ])
            pipe.fit([[0.0], [1.0], [2.0]], [0.0, 1.0, 2.0])
            save_pipeline_pickle_or_joblib(path, pipe)
            self.assertTrue(os.path.isfile(path))
            self.assertTrue(os.path.isfile(pipeline_meta_path(path)))
            with open(pipeline_meta_path(path), encoding='utf-8') as fh:
                meta = json.load(fh)
            self.assertIn(meta.get('format'), ('pickle', 'joblib'))


if __name__ == '__main__':
    unittest.main()
