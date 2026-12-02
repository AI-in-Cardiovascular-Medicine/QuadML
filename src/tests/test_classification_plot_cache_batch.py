# -*- coding: utf-8 -*-
"""Batched classification plot-cache NPZ writes."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.plots.plotting import Plotting


class TestClassificationPlotCacheBatch(unittest.TestCase):
    def test_batch_buffers_then_writes_once_per_path(self):
        plotting = Plotting()
        write_calls = []

        def _counting_write(path, arrays):
            write_calls.append((path, dict(arrays)))
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            np.savez(path, **arrays)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(plotting, '_write_classification_plot_cache', side_effect=_counting_write):
                plotting.begin_classification_plot_cache_batch()
                plotting._save_classification_plot_arrays(
                    tmp, 'separation_plot', 'rf_stem', 'train',
                    y_true=np.array([0, 1]), y_scores=np.array([0.1, 0.9]),
                )
                plotting._save_classification_plot_arrays(
                    tmp, 'cumulative_gains_lift', 'rf_stem', 'train',
                    y_true=np.array([0, 1]), y_scores=np.array([0.1, 0.9]),
                )
                plotting._save_classification_plot_arrays(
                    tmp, 'separation_plot', 'rf_stem', 'test',
                    y_true=np.array([0, 1]), y_scores=np.array([0.2, 0.8]),
                )
                # Still buffered, no disk write yet
                self.assertEqual(write_calls, [])
                self.assertTrue(plotting._plot_cache_batch_active)

                plotting.flush_classification_plot_cache_batch()

            self.assertFalse(plotting._plot_cache_batch_active)
            self.assertEqual(len(write_calls), 1)
            path, arrays = write_calls[0]
            self.assertTrue(path.endswith('_plot_cache.npz'))
            self.assertIn('train::separation_plot::y_true', arrays)
            self.assertIn('train::cumulative_gains_lift::y_scores', arrays)
            self.assertIn('test::separation_plot::y_true', arrays)

            with np.load(path, allow_pickle=True) as loaded:
                self.assertIn('train::separation_plot::y_true', loaded.files)
                self.assertIn('test::separation_plot::y_scores', loaded.files)

    def test_immediate_write_when_batch_inactive(self):
        plotting = Plotting()
        write_calls = []

        def _counting_write(path, arrays):
            write_calls.append(path)
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            np.savez(path, **arrays)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(plotting, '_write_classification_plot_cache', side_effect=_counting_write):
                plotting._save_classification_plot_arrays(
                    tmp, 'roc_curve', 'stem', 'train',
                    fpr=np.array([0.0, 1.0]), tpr=np.array([0.0, 1.0]),
                    auc=np.array([0.9]),
                )
                plotting._save_classification_plot_arrays(
                    tmp, 'roc_curve', 'stem', 'test',
                    fpr=np.array([0.0, 1.0]), tpr=np.array([0.0, 1.0]),
                    auc=np.array([0.8]),
                )
            self.assertEqual(len(write_calls), 2)

    def test_context_manager_flushes(self):
        plotting = Plotting()
        with tempfile.TemporaryDirectory() as tmp:
            with plotting.classification_plot_cache_batch():
                plotting._save_classification_plot_arrays(
                    tmp, 'confusion_matrix', 'stem', 'train',
                    cm=np.array([[1, 0], [0, 1]]),
                )
                self.assertTrue(plotting._plot_cache_batch_active)
            self.assertFalse(plotting._plot_cache_batch_active)
            cache = Plotting._classification_plot_cache_path(tmp, 'stem')
            self.assertTrue(os.path.isfile(cache))


if __name__ == '__main__':
    unittest.main()
