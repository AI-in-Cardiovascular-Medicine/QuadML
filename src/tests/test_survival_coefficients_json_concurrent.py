# -*- coding: utf-8 -*-
"""Parallel workers updating one coefficient JSON keep every pipeline entry."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from survival_model_export import _update_pipelines_json  # noqa: E402


def _write(args):
    path, i = args
    _update_pipelines_json(path, 'Cox Proportional Hazards', f'pipe_{i}', {'coef': list(range(200))})


def test_parallel_updates_keep_all_entries(tmp_path):
    path = str(tmp_path / 'Cox_Coefficients.json')
    with mp.get_context('spawn').Pool(8) as pool:
        pool.map(_write, [(path, i) for i in range(48)])
    with open(path, encoding='utf-8') as f:
        doc = json.load(f)
    assert len(doc['pipelines']) == 48


def test_unreadable_file_is_kept_aside(tmp_path):
    path = str(tmp_path / 'Cox_Coefficients.json')
    with open(path, 'w') as f:
        f.write('{"pipelines": {"old": 1')  # truncated
    _update_pipelines_json(path, 'Cox Proportional Hazards', 'new', {'coef': [1]})
    assert os.path.isfile(path + '.unreadable')
    with open(path, encoding='utf-8') as f:
        assert list(json.load(f)['pipelines']) == ['new']
