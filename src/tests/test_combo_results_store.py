# -*- coding: utf-8 -*-
"""Durable per-combo JSON results + Final_Results.csv rebuild."""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from shared.search import combo_results_store as store  # noqa: E402


class TestComboResultsStore(unittest.TestCase):
    def test_sanitize_combo_id(self):
        self.assertEqual(store.sanitize_combo_id('DT | SKB | Std'), 'DT_SKB_Std')
        self.assertEqual(store.sanitize_combo_id(''), 'pipeline')

    def test_merge_combo_metric_dicts_keeps_shared_from_train(self):
        train = {
            'Classifier': 'DT',
            'Feature Selection': 'Lasso',
            'Imputation Algorithm': 'med',
            'Scaling Method': 'Std',
            'Cleaning Method': 'IQR',
            'Accuracy Train': 0.9,
            'Problem Type': 'binary',
            'Class Names': [0, 1],
        }
        test = {
            'Classifier': 'DT',
            'Feature Selection': 'Lasso',
            'Imputation Algorithm': 'med',
            'Scaling Method': 'Std',
            'Cleaning Method': 'IQR',
            'Accuracy Test': 0.8,
            'Problem Type': 'binary',
            'Class Names': [0, 1],
        }
        external = {
            'Classifier': 'DT',
            'Feature Selection': 'Lasso',
            'Imputation Algorithm': 'med',
            'Scaling Method': 'Std',
            'Cleaning Method': 'IQR',
            'Accuracy External': 0.7,
            'Problem Type': 'binary',
        }
        keys = [
            'Classifier', 'Cleaning Method', 'Feature Selection',
            'Imputation Algorithm', 'Scaling Method',
        ]
        row = store.merge_combo_metric_dicts(
            train, test, external,
            common_keys=keys,
            shared_keep_from_first=('Problem Type', 'Class Names'),
        )
        self.assertEqual(row['Accuracy Train'], 0.9)
        self.assertEqual(row['Accuracy Test'], 0.8)
        self.assertEqual(row['Accuracy External'], 0.7)
        self.assertEqual(row['Problem Type'], 'binary')
        self.assertEqual(row['Class Names'], [0, 1])

    def test_write_and_rebuild_final_results_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            store.write_combo_result(
                tmp,
                'DT_Lasso_med_Std',
                {
                    'Classifier': 'DT',
                    'Cleaning Method': 'IQR',
                    'Feature Selection': 'Lasso',
                    'Imputation Algorithm': 'med',
                    'Scaling Method': 'Std',
                    'Accuracy Train': 0.91,
                    'Accuracy Test': 0.82,
                },
                mode='classification',
            )
            store.write_combo_result(
                tmp,
                'RF_Lasso_med_Std',
                {
                    'Classifier': 'RF',
                    'Cleaning Method': 'IQR',
                    'Feature Selection': 'Lasso',
                    'Imputation Algorithm': 'med',
                    'Scaling Method': 'Std',
                    'Accuracy Train': 0.95,
                    'Accuracy Test': 0.88,
                },
                mode='classification',
            )
            self.assertEqual(store.combo_results_count(tmp), 2)
            path = store.rebuild_final_results_csv(tmp)
            self.assertIsNotNone(path)
            self.assertTrue(os.path.isfile(path))
            df = pd.read_csv(path)
            self.assertEqual(len(df), 2)
            self.assertIn('Accuracy Train', df.columns)
            self.assertIn('Accuracy Test', df.columns)
            classifiers = set(df['Classifier'].tolist())
            self.assertEqual(classifiers, {'DT', 'RF'})

    def test_atomic_write_leaves_valid_json_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = store.write_combo_result(
                tmp,
                'combo_a',
                {'Classifier': 'DT', 'Accuracy Test': 0.5},
                mode='classification',
            )
            self.assertTrue(path.endswith('.json'))
            with open(path, 'r', encoding='utf-8') as fh:
                payload = json.load(fh)
            self.assertEqual(payload['combo_id'], 'combo_a')
            self.assertEqual(payload['metrics']['Classifier'], 'DT')
            # No leftover temp files
            names = os.listdir(store.combo_results_dir(tmp))
            self.assertEqual(names, ['combo_a.json'])

    def test_skips_corrupt_and_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = store.combo_results_dir(tmp)
            os.makedirs(directory, exist_ok=True)
            good = os.path.join(directory, 'good.json')
            with open(good, 'w', encoding='utf-8') as fh:
                json.dump({
                    'mode': 'classification',
                    'combo_id': 'good',
                    'metrics': {'Classifier': 'DT', 'Accuracy Test': 1.0},
                }, fh)
            bad = os.path.join(directory, 'bad.json')
            with open(bad, 'w', encoding='utf-8') as fh:
                fh.write('{not-json')
            temp = os.path.join(directory, '.partial.tmp.json')
            with open(temp, 'w', encoding='utf-8') as fh:
                fh.write('{"metrics": {"Classifier": "X"}}')
            rows = store.load_combo_result_rows(tmp)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['Classifier'], 'DT')

    def test_rebuild_returns_none_when_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(store.rebuild_final_results_csv(tmp))

    def test_classification_merge_prefers_combo_results_on_disk(self):
        from classification import search_classification as mod

        probe = mod.SearchMethod.__new__(mod.SearchMethod)
        probe.problem_type = 'binary'
        probe.selected_plots = []
        probe.imbalance_mode = 'auto'
        probe.imbalance_handling_active = False
        probe.search_scoring = 'f1'
        probe.cv_method = 'Stratified K Fold'
        probe.has_internal_test_split = True
        probe.train_on_all_data = False
        probe.balance_strategy = 'none'
        probe.class_balance_report = None
        probe.should_generate_plot = lambda _name: False
        probe.output_folder = tempfile.mkdtemp()
        # In-memory lists intentionally empty / wrong; disk should win.
        probe.train_results_csv_list = []
        probe.test_results_csv_list = []
        probe.external_results_csv_list = []
        store.write_combo_result(
            probe.output_folder,
            'DT_IQR_Lasso_med_Std',
            {
                'Classifier': 'DT',
                'Cleaning Method': 'IQR',
                'Feature Selection': 'Lasso',
                'Dimensionality Reduction': 'None',
                'Feature Pipeline': 'Lasso',
                'Imputation Algorithm': 'med',
                'Scaling Method': 'Std',
                'Accuracy Train': 0.9,
                'Accuracy Test': 0.8,
                'Problem Type': 'binary',
                'Class Names': [0, 1],
                'Class Labels': ['a', 'b'],
            },
            mode='classification',
        )
        probe.merge_and_save_to_csv()
        out = os.path.join(probe.output_folder, 'Final_Results.csv')
        self.assertTrue(os.path.isfile(out))
        df = pd.read_csv(out)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]['Accuracy Test'], 0.8)

    def test_final_results_csv_quotes_semicolon_fields(self):
        """LibreOffice on Linux must not split Best parameters / metrics on ';'."""
        df = pd.DataFrame([{
            'Survival Model': 'Cox Proportional Hazards',
            'Applicable Metrics': (
                'Harrell C-index | Uno C-index | Time-dependent AUC (1y–5y) | '
                'Integrated Brier Score'
            ),
            'Feature Selection': 'SelectKBest',
            'Imputation Algorithm': 'median',
            'Scaling Method': 'Standard',
            'Best parameters': 'penalizer=0.1; l1_ratio=0.5',
            'Eval horizons (days)': '365; 730; 1095',
            'Harrell C-index | Train': 0.72,
            'N subjects | Train': 1370,
        }])
        with tempfile.TemporaryDirectory() as tmp:
            path = store.write_final_results_csv(df, tmp)
            raw = Path(path).read_bytes()
            self.assertTrue(raw.startswith(b'\xef\xbb\xbf'))
            text = raw.decode('utf-8-sig')
            self.assertIn('"penalizer=0.1; l1_ratio=0.5"', text)
            self.assertIn('"365; 730; 1095"', text)

            loaded = pd.read_csv(path)
            row = loaded.iloc[0]
            self.assertEqual(row['Feature Selection'], 'SelectKBest')
            self.assertEqual(row['Scaling Method'], 'Standard')
            self.assertAlmostEqual(float(row['Harrell C-index | Train']), 0.72)
            self.assertEqual(int(row['N subjects | Train']), 1370)
            self.assertIn('Uno C-index', str(row['Applicable Metrics']))
            self.assertNotEqual(str(row['Feature Selection']), 'Uno C-index')

            with open(path, encoding='utf-8-sig', newline='') as handle:
                parsed = list(csv.reader(handle))
            self.assertEqual(len(parsed[0]), len(parsed[1]))
            headers = parsed[0]
            values = parsed[1]
            self.assertEqual(values[headers.index('Feature Selection')], 'SelectKBest')
            self.assertAlmostEqual(
                float(values[headers.index('Harrell C-index | Train')]),
                0.72,
            )

    def test_final_results_csv_flattens_list_cells(self):
        df = pd.DataFrame([{
            'Survival Model': 'Cox',
            'Applicable Metrics': ['Harrell C-index', 'Uno C-index'],
            'Feature Selection': 'SKB',
            'C-index | Train': 0.8,
        }])
        with tempfile.TemporaryDirectory() as tmp:
            path = store.write_final_results_csv(df, tmp)
            loaded = pd.read_csv(path)
            self.assertEqual(loaded.iloc[0]['Feature Selection'], 'SKB')
            self.assertEqual(
                loaded.iloc[0]['Applicable Metrics'],
                'Harrell C-index | Uno C-index',
            )
            self.assertAlmostEqual(float(loaded.iloc[0]['C-index | Train']), 0.8)


if __name__ == '__main__':
    unittest.main()
