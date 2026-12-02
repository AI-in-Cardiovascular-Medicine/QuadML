# -*- coding: utf-8 -*-
"""DBSCAN/OPTICS min_samples candidates are capped by the row count on wide data,
with 5 as a fallback; unchanged when the cap does not bind."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'clustering')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from search_clustering import dimensionality_scaled_min_samples  # noqa: E402


def test_wide_data_capped():
    assert dimensionality_scaled_min_samples(60, n_rows=150) == [5, 15]


def test_unchanged_when_cap_not_binding():
    assert dimensionality_scaled_min_samples(4, n_rows=1000) == dimensionality_scaled_min_samples(4) == [5, 8, 9]


def test_tiny_data_floor():
    assert min(dimensionality_scaled_min_samples(60, n_rows=20)) >= 3
