# -*- coding: utf-8 -*-
"""Unit tests for Clustering Parallel IPC slimming (no label arrays in gather)."""
from __future__ import annotations

import unittest

import numpy as np

from clustering.search_clustering import (
    _CLUSTERING_COMBO_STATUS_FAILED,
    _CLUSTERING_COMBO_STATUS_KEY,
    _CLUSTERING_FAILURE_REASON_KEY,
    build_failed_combination_result,
    slim_clustering_result_for_ipc,
)


class TestClusteringParallelIpcSlimming(unittest.TestCase):
    def test_slim_result_drops_labels(self):
        raw = {
            'Clustering Model': 'K-Means',
            'Silhouette Score': 0.42,
            'assignments_path': '/tmp/assignments.csv',
            'profiles_path': '/tmp/profiles.csv',
            'storage_id': 'kmeans_pca_std_mean',
            'labels': np.arange(10_000),
            'Davies-Bouldin Index': 0.87,
        }
        slim = slim_clustering_result_for_ipc(raw)
        self.assertEqual(slim['Clustering Model'], 'K-Means')
        self.assertEqual(slim['Silhouette Score'], 0.42)
        self.assertEqual(slim['assignments_path'], '/tmp/assignments.csv')
        self.assertEqual(slim['profiles_path'], '/tmp/profiles.csv')
        self.assertEqual(slim['storage_id'], 'kmeans_pca_std_mean')
        self.assertEqual(slim['Davies-Bouldin Index'], 0.87)
        self.assertNotIn('labels', slim)

    def test_slim_none_passthrough(self):
        self.assertIsNone(slim_clustering_result_for_ipc(None))
        self.assertEqual(slim_clustering_result_for_ipc({}), {})

    def test_build_failed_combination_result(self):
        failed = build_failed_combination_result(
            model_name='Birch',
            feature_selection='Variance Threshold',
            scaling_method='Standard Scaler',
            imputation_algorithm='Simple Imputation (median)',
            reason='Convergence error',
            cleaning_method='IQR',
        )
        self.assertEqual(failed[_CLUSTERING_COMBO_STATUS_KEY], _CLUSTERING_COMBO_STATUS_FAILED)
        self.assertEqual(failed['Clustering Model'], 'Birch')
        self.assertEqual(failed['Feature Selection'], 'Variance Threshold')
        self.assertEqual(failed['Dimensionality Reduction'], 'None')
        self.assertIn('Feature Pipeline', failed)
        self.assertEqual(failed['Imputation Algorithm'], 'Simple Imputation (median)')
        self.assertEqual(failed['Scaling Method'], 'Standard Scaler')
        self.assertEqual(failed['Cleaning Method'], 'IQR')
        self.assertEqual(failed[_CLUSTERING_FAILURE_REASON_KEY], 'Convergence error')


if __name__ == '__main__':
    unittest.main()
