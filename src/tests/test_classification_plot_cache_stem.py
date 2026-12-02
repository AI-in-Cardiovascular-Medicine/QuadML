# -*- coding: utf-8 -*-
"""Plot-cache stem: CSV pipeline id may include cleaning; NPZ may omit it."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


class TestPlotCacheStemMismatch(unittest.TestCase):
    def test_extract_roc_ovr_finds_cache_without_cleaning_prefix(self):
        from classification.classification_visualization import (
            extract_roc_ovr_payload,
            classification_live_available,
            plot_cache_field_key,
        )

        with tempfile.TemporaryDirectory() as tmp:
            clf_dir = os.path.join(tmp, 'Extra Trees')
            os.makedirs(clf_dir)
            # Results saved before the cleaning method was part of the stem.
            npz_path = os.path.join(
                clf_dir, 'SimpImp_med_RobSc_SelPct_None_ExTr_plot_cache.npz',
            )
            fpr = [
                np.array([0.0, 0.2, 1.0]),
                np.array([0.0, 0.3, 1.0]),
                np.array([0.0, 0.1, 1.0]),
            ]
            tpr = [
                np.array([0.0, 0.8, 1.0]),
                np.array([0.0, 0.7, 1.0]),
                np.array([0.0, 0.9, 1.0]),
            ]
            arrays = {
                plot_cache_field_key('train', 'roc_curve_ovr', 'fpr_ovr'): np.array(
                    fpr, dtype=object,
                ),
                plot_cache_field_key('train', 'roc_curve_ovr', 'tpr_ovr'): np.array(
                    tpr, dtype=object,
                ),
                plot_cache_field_key('train', 'roc_curve_ovr', 'auc_ovr'): np.array(
                    [0.9, 0.8, 0.85],
                ),
                plot_cache_field_key('train', 'roc_curve_ovr', 'macro_auc'): np.array(
                    [0.85],
                ),
                plot_cache_field_key('train', 'roc_curve_ovr', 'class_names'): np.array(
                    ['a', 'b', 'c'], dtype=object,
                ),
            }
            np.savez(npz_path, **arrays)

            row = {
                'Problem Type': 'multiclass',
                'Classifier': 'Extra Trees',
                'Cleaning Method': 'Interquartile Range',
                'Feature Selection': 'Select Percentile',
                'Scaling Method': 'Robust Scaler',
                'Imputation Algorithm': 'Simple Imputation_median',
                'Class Names': [0, 1, 2],
                'ROC-AUC Train': 0.85,
            }
            payload = extract_roc_ovr_payload(row, 'train', results_root=tmp)
            self.assertIsNotNone(payload)
            self.assertTrue(payload.get('multiclass'))
            self.assertEqual(len(payload['fpr_ovr']), 3)
            self.assertTrue(
                classification_live_available(
                    row, 'roc_curve', 'train', results_root=tmp,
                ),
            )

    def test_pipeline_row_from_search_combo_includes_cleaning(self):
        from shared.results.abbreviations import (
            pipeline_row_from_search_combo,
            safe_pipeline_filename_stem,
        )

        row = pipeline_row_from_search_combo(
            'classification',
            'Extra Trees',
            'Select Percentile',
            'Robust Scaler',
            'Simple Imputation',
            'median',
            cleaning_method='Interquartile Range',
        )
        self.assertEqual(row.get('Cleaning Method'), 'Interquartile Range')
        stem = safe_pipeline_filename_stem(row, 'classification')
        self.assertTrue(stem.startswith('IQR_'), msg=stem)


if __name__ == '__main__':
    unittest.main()
