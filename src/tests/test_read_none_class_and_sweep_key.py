# -*- coding: utf-8 -*-
"""A value 'None' is not erased at read time; the t-SNE/UMAP sweep cache key is
the same for a matrix read back from CSV as at search time."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'clustering'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from shared.data.missing_values import READ_NA_KWARGS  # noqa: E402


def test_none_kept_other_markers_missing_csv():
    df = pd.read_csv(io.StringIO('y,x\nNone,1\nMild,\nNA,3\nN/A,#N/A\nnull,<NA>\n'), **READ_NA_KWARGS)
    assert df['y'].tolist()[:2] == ['None', 'Mild']
    assert df['y'].iloc[2:].isna().all()
    assert df['x'].isna().tolist() == [False, True, False, True, True]


def test_none_kept_excel(tmp_path):
    path = tmp_path / 't.xlsx'
    pd.DataFrame({'y': ['None', 'Mild', None], 'x': [1.0, np.nan, 3.0]}).to_excel(path, index=False)
    df = pd.read_excel(path, engine='openpyxl', **READ_NA_KWARGS)
    assert df['y'].tolist()[:2] == ['None', 'Mild'] and pd.isna(df['y'].iloc[2])
    assert pd.isna(df['x'].iloc[1])


def test_dataloader_keeps_none_class(tmp_path):
    from shared.data.data_reading import DataLoader

    path = tmp_path / 'd.csv'
    path.write_text('dx,age\nNone,50\nMild,61\nSevere,70\n')
    loaded = DataLoader(str(path), clean_unwanted_columns=True)()
    assert loaded['dx'].tolist() == ['None', 'Mild', 'Severe']


def test_sweep_key_survives_csv_round_trip():
    from clustering.clustering_visualization import preprocessing_cache_key

    for seed in range(30):
        X = np.random.RandomState(seed).normal(size=(120, 3)) * np.array([1.0, 30.0, 0.5])
        buf = io.StringIO()
        pd.DataFrame(X).to_csv(buf)
        buf.seek(0)
        X_back = pd.read_csv(buf, index_col=0).to_numpy()
        key = lambda M: preprocessing_cache_key('None', 'Standard Scaler', 'KNN', dimensionality_reduction='None', X_transformed=M)
        assert key(X) == key(X_back)
    assert key(X) != key(X * 1.01)
