# -*- coding: utf-8 -*-
"""Identifier detection matches whole tokens and keeps continuous predictors."""
import unittest

import numpy as np
import pandas as pd

from shared.data.categorical_preprocessing import is_likely_identifier_column


class TestIdentifierNameHints(unittest.TestCase):
    def test_width_with_thirty_distinct_values_is_kept(self):
        series = pd.Series(np.linspace(0.1, 3.0, 30))
        self.assertFalse(is_likely_identifier_column('width', series, len(series)))

    def test_zip_code_and_case_severity_floats_are_kept(self):
        zip_code = pd.Series(np.linspace(10000, 10029, 30))
        severity = pd.Series(np.linspace(0.0, 5.0, 30))
        self.assertFalse(is_likely_identifier_column('zip_code', zip_code, 80))
        self.assertFalse(is_likely_identifier_column('case_severity', severity, 80))

    def test_zip_code_as_integer_is_kept(self):
        # Real zip codes repeat across rows and span a far wider range than
        # their count of distinct values (the opposite of a dense,
        # auto-increment-style ID), even though they are stored as int.
        pool = [10001, 20002, 30003, 40004, 50005]
        zip_code = pd.Series((pool * 20)[:90], dtype='int64')
        self.assertFalse(is_likely_identifier_column('zip_code', zip_code, len(zip_code)))

    def test_scattered_wide_range_integer_is_kept(self):
        # Near-unique but scattered across a much wider range than its
        # cardinality, unlike a real record key, which densely fills a
        # contiguous range.
        n = 60
        values = [(i * 9973) % 90000 + 10000 for i in range(n)]
        series = pd.Series(values, dtype='int64')
        self.assertFalse(is_likely_identifier_column('zip_code', series, n))

    def test_sparse_sequential_integer_id_is_still_detected(self):
        # A couple of missing rows shouldn't stop a real auto-increment ID
        # from being recognized.
        values = [i for i in range(30) if i not in (5, 17)]
        series = pd.Series(values, dtype='int64')
        self.assertTrue(is_likely_identifier_column('patient_id', series, len(series)))

    def test_text_width_is_not_flagged_by_the_id_substring(self):
        labels = [
            'narrow', 'medium', 'wide', 'slim', 'broad', 'thin', 'thick', 'compact',
            'open', 'closed', 'short', 'long', 'deep', 'shallow', 'flat', 'round',
        ]
        series = pd.Series(labels * 2)
        self.assertFalse(is_likely_identifier_column('width', series, len(series)))

    def test_patient_id_is_still_detected(self):
        integer_ids = pd.Series(range(30))
        self.assertTrue(is_likely_identifier_column('patient_id', integer_ids, len(integer_ids)))
        self.assertTrue(is_likely_identifier_column('PatientID', integer_ids, len(integer_ids)))

    def test_patientid_float_and_sparse_int_are_detected(self):
        """Excel-style float IDs and sparse int keys with ID names."""
        n = 80
        float_ids = pd.Series([float(i) for i in range(n)])
        self.assertTrue(is_likely_identifier_column('PatientID', float_ids, n))
        self.assertTrue(is_likely_identifier_column('patientid', float_ids, n))
        rng = np.random.RandomState(0)
        sparse = pd.Series(rng.choice(range(100000, 200000), size=n, replace=False))
        self.assertTrue(is_likely_identifier_column('PatientID', sparse, n))
        self.assertTrue(is_likely_identifier_column('MRN_number', sparse, n))

    def test_alphanumeric_id_values_are_still_detected(self):
        series = pd.Series([f'p{i:04d}' for i in range(12)])
        self.assertTrue(is_likely_identifier_column('barcode', series, len(series)))
