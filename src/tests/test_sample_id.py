# -*- coding: utf-8 -*-
"""Unit tests for sample ID detection and export helpers."""
import os
import tempfile
import unittest

import pandas as pd

from shared.data.sample_id import (
    DETECTION_SYNTHETIC,
    SAMPLE_ID_EXPORT_COLUMN,
    attach_sample_id_column,
    choose_primary_identifier_column,
    detect_record_id_columns,
    extract_sample_id_series_from_dataframe,
    feature_columns_excluding_metadata,
    load_sample_id_sidecar,
    load_sample_ids_from_export_csv,
    make_synthetic_sample_id_series,
    persist_sample_ids_for_ml_output,
    resolve_record_id_column,
    save_sample_id_artifacts,
)


class TestSampleIdDetection(unittest.TestCase):
    def test_extract_patient_code_column(self):
        df = pd.DataFrame({
            'patient code': [f'P{i:03d}' for i in range(1, 51)],
            'age': range(20, 70),
            'target': [0, 1] * 25,
        })
        series = extract_sample_id_series_from_dataframe(df, exclude=['target'])
        self.assertIsNotNone(series)
        self.assertEqual(series.iloc[0], 'P001')
        self.assertEqual(len(series), 50)

    def test_choose_primary_among_multiple(self):
        df = pd.DataFrame({
            'patient_id': [f'pat_{i}' for i in range(30)],
            'visit_id': [f'v_{i}' for i in range(30)],
            'feature': range(30),
        })
        primary = choose_primary_identifier_column(['visit_id', 'patient_id'], df)
        self.assertEqual(primary, 'patient_id')

    def test_feature_columns_exclude_sample_id(self):
        df = pd.DataFrame({
            SAMPLE_ID_EXPORT_COLUMN: ['a', 'b'],
            'age': [1, 2],
            'target': [0, 1],
        })
        cols = feature_columns_excluding_metadata(df, outcome_columns=['target'])
        self.assertEqual(cols, ['age'])

    def test_filter_model_feature_names_drops_sample_id(self):
        from shared.data.sample_id import filter_model_feature_names, is_export_sample_id_column

        self.assertTrue(is_export_sample_id_column('sample_id'))
        self.assertTrue(is_export_sample_id_column('Sample_ID'))
        self.assertFalse(is_export_sample_id_column('abdomen'))
        self.assertEqual(
            filter_model_feature_names(['sample_id', 'Abdomen', 'Weight', 'Sample ID']),
            ['Abdomen', 'Weight'],
        )

    def test_detect_image_filename_column(self):
        df = pd.DataFrame({
            'image_name': [f'img_{i}.png' for i in range(40)],
            'feature': range(40),
            'target': [0, 1] * 20,
        })
        detected = detect_record_id_columns(df, exclude=['target'])
        self.assertIn('image_name', detected)
        resolved = resolve_record_id_column(df, exclude=['target'])
        self.assertEqual(resolved, 'image_name')

    def test_user_column_overrides_auto(self):
        df = pd.DataFrame({
            'patient_id': [f'p{i}' for i in range(20)],
            'scan_id': [f's{i}' for i in range(20)],
            'target': [0, 1] * 10,
        })
        resolved = resolve_record_id_column(df, exclude=['target'], user_column='scan_id')
        self.assertEqual(resolved, 'scan_id')

    def test_synthesize_sample_ids_when_no_id_column(self):
        df = pd.DataFrame({
            'age': [40, 50, 60],
            'bmi': [22.0, 25.0, 28.0],
            'target': [0, 1, 0],
        })
        series = extract_sample_id_series_from_dataframe(df, exclude=['target'])
        self.assertEqual(series.tolist(), ['sample_1', 'sample_2', 'sample_3'])
        self.assertIsNone(resolve_record_id_column(df, exclude=['target']))

    def test_no_id_column_option_skips_auto_detect(self):
        """Explicit No ID Column must synthesize even when an ID-like column exists."""
        from shared.data.sample_id import NO_ID_COLUMN_OPTION, sample_id_detection_mode

        df = pd.DataFrame({
            'patient_id': [f'P{i}' for i in range(20)],
            'age': range(20),
            'target': [0, 1] * 10,
        })
        self.assertEqual(
            resolve_record_id_column(df, exclude=['target']),
            'patient_id',
        )
        self.assertIsNone(
            resolve_record_id_column(
                df, exclude=['target'], user_column=NO_ID_COLUMN_OPTION,
            )
        )
        series = extract_sample_id_series_from_dataframe(
            df, exclude=['target'], id_column=NO_ID_COLUMN_OPTION,
        )
        self.assertEqual(
            series.tolist(),
            [f'sample_{i}' for i in range(1, 21)],
        )
        self.assertEqual(
            sample_id_detection_mode(user_column=NO_ID_COLUMN_OPTION),
            DETECTION_SYNTHETIC,
        )

    def test_make_synthetic_sample_id_series_names(self):
        series = make_synthetic_sample_id_series(4)
        self.assertEqual(series.tolist(), ['sample_1', 'sample_2', 'sample_3', 'sample_4'])


class TestSampleIdArtifacts(unittest.TestCase):
    def test_save_load_and_attach(self):
        with tempfile.TemporaryDirectory() as root:
            ids = pd.Series(['P1', 'P2', 'P3'], name=SAMPLE_ID_EXPORT_COLUMN)
            save_sample_id_artifacts(root, ids, source_column='patient_ID')
            loaded, manifest = load_sample_id_sidecar(root)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.tolist(), ['P1', 'P2', 'P3'])
            self.assertEqual(manifest.get('source_column'), 'patient_ID')

            table = pd.DataFrame({'age': [1, 2, 3], 'target': [0, 1, 0]})
            exported = attach_sample_id_column(table, loaded)
            self.assertEqual(list(exported.columns)[0], SAMPLE_ID_EXPORT_COLUMN)
            self.assertEqual(len(exported), 3)

    def test_load_sample_ids_from_export_csv(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'test.csv')
            pd.DataFrame({
                SAMPLE_ID_EXPORT_COLUMN: ['P-101', 'P-102'],
                'age': [40, 50],
                'target': [0, 1],
            }).to_csv(path, index=False)
            loaded = load_sample_ids_from_export_csv(path)
            self.assertEqual(loaded, ['P-101', 'P-102'])
            self.assertIsNone(load_sample_ids_from_export_csv(os.path.join(root, 'missing.csv')))

    def test_persist_from_encoding_report(self):
        with tempfile.TemporaryDirectory() as root:
            final_path = os.path.join(root, 'final_file.csv')
            df = pd.DataFrame({'age': [1, 2], 'target': [0, 1]})
            df.to_csv(final_path, index=False)
            report = {
                'sample_id_source_column': 'user_id',
                'sample_id_values': ['U1', 'U2'],
            }
            path = persist_sample_ids_for_ml_output(
                output_path=final_path,
                dataframe=df,
                encoding_report=report,
            )
            self.assertTrue(os.path.isfile(path))
            loaded, _ = load_sample_id_sidecar(root)
            self.assertEqual(loaded.tolist(), ['U1', 'U2'])

    def test_persist_synthesizes_when_no_id_anywhere(self):
        with tempfile.TemporaryDirectory() as root:
            final_path = os.path.join(root, 'final_file.csv')
            df = pd.DataFrame({'age': [1, 2, 3], 'target': [0, 1, 0]})
            df.to_csv(final_path, index=False)
            path = persist_sample_ids_for_ml_output(
                output_path=final_path,
                dataframe=df,
                encoding_report={},
            )
            self.assertTrue(os.path.isfile(path))
            loaded, manifest = load_sample_id_sidecar(root)
            self.assertEqual(loaded.tolist(), ['sample_1', 'sample_2', 'sample_3'])
            self.assertEqual(manifest.get('detection'), DETECTION_SYNTHETIC)

    def test_attach_synthesizes_when_ids_missing(self):
        table = pd.DataFrame({'age': [1, 2], 'target': [0, 1]})
        exported = attach_sample_id_column(table, None)
        self.assertEqual(list(exported.columns)[0], SAMPLE_ID_EXPORT_COLUMN)
        self.assertEqual(exported[SAMPLE_ID_EXPORT_COLUMN].tolist(), ['sample_1', 'sample_2'])


if __name__ == '__main__':
    unittest.main()
