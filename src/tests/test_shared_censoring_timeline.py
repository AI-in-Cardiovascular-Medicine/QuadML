# -*- coding: utf-8 -*-
"""Shared cohort-level right-censoring timeline (one per search split)."""
from __future__ import annotations

import os
import sys

import numpy as np

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_write_shared_censoring_is_idempotent(tmp_path):
    from survival_plots import SurvivalPlots

    duration = np.array([10.0, 20.0, 30.0, 40.0], dtype=float)
    event = np.array([1, 0, 1, 0], dtype=int)
    plots = SurvivalPlots()
    path1 = plots.write_shared_censoring_timeline(
        str(tmp_path), duration, event, subset='test',
        subject_labels=['a', 'b', 'c', 'd'],
    )
    assert path1 is not None
    assert os.path.basename(path1) == 'right_censoring_timeline_test.png'
    assert os.path.isfile(path1)
    mtime1 = os.path.getmtime(path1)

    path2 = plots.write_shared_censoring_timeline(
        str(tmp_path), duration, event, subset='test',
    )
    assert path2 == path1
    assert os.path.getmtime(path2) == mtime1

    cache = SurvivalPlots.load_shared_censoring_cache(str(tmp_path), subset='test')
    assert cache is not None
    assert len(cache['duration']) == 4


def test_viz_prefers_shared_png_over_legacy(tmp_path):
    from survival_visualization import resolve_censoring_timeline_png

    root = tmp_path / 'out'
    root.mkdir()
    model_dir = root / 'Cox Proportional Hazards'
    model_dir.mkdir()
    shared = root / 'right_censoring_timeline_test.png'
    shared.write_bytes(b'shared')
    legacy = model_dir / 'right_censoring_timeline_test_CoxPH_SKB_StdSc.png'
    legacy.write_bytes(b'legacy')

    data = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_mean',
    }
    path = resolve_censoring_timeline_png(str(root), 'test', data)
    assert path == str(shared)


def test_viz_falls_back_to_legacy_combo_png(tmp_path):
    from survival_visualization import resolve_censoring_timeline_png, storage_id_from_row

    root = tmp_path / 'out'
    root.mkdir()
    model_dir = root / 'Cox Proportional Hazards'
    model_dir.mkdir()
    data = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_mean',
    }
    sid = storage_id_from_row(data)
    legacy = model_dir / f'right_censoring_timeline_test_{sid}.png'
    legacy.write_bytes(b'legacy')

    path = resolve_censoring_timeline_png(str(root), 'test', data)
    assert path == str(legacy)


def test_gallery_dedupes_shared_censoring_across_combos(tmp_path):
    from survival_visualization import collect_gallery_entries

    root = tmp_path / 'out'
    root.mkdir()
    shared = root / 'right_censoring_timeline_test.png'
    shared.write_bytes(b'shared')

    rows = [
        {
            'type': 'csv',
            'data': {
                'Survival Model': 'Cox Proportional Hazards',
                'Feature Selection': 'Select K Best',
                'Scaling Method': 'Standard Scaler',
                'Imputation Algorithm': 'Simple Imputation_mean',
            },
        },
        {
            'type': 'csv',
            'data': {
                'Survival Model': 'Cox Proportional Hazards',
                'Feature Selection': 'Select K Best',
                'Scaling Method': 'Min-Max Scaler',
                'Imputation Algorithm': 'Simple Imputation_mean',
            },
        },
    ]
    entries = collect_gallery_entries(rows, str(root), 'censoring_timeline', subset_key='test')
    assert len(entries) == 1
    assert entries[0][1] == str(shared)


def test_write_shared_censoring_train_subset(tmp_path):
    from survival_plots import SurvivalPlots
    from survival_visualization import (
        _censoring_subsets_for_display,
        resolve_censoring_timeline_png,
    )

    duration = np.array([5.0, 15.0, 25.0], dtype=float)
    event = np.array([1, 0, 1], dtype=int)
    path = SurvivalPlots().write_shared_censoring_timeline(
        str(tmp_path), duration, event, subset='train',
    )
    assert path is not None
    assert os.path.basename(path) == 'right_censoring_timeline_train.png'
    cache = SurvivalPlots.load_shared_censoring_cache(str(tmp_path), subset='train')
    assert cache is not None
    assert len(cache['duration']) == 3
    resolved = resolve_censoring_timeline_png(str(tmp_path), 'train', None)
    assert resolved == path
    assert _censoring_subsets_for_display('train_test') == ('train', 'test')


def test_censoring_cache_falls_back_to_outcome_train(tmp_path):
    from survival_plots import SurvivalPlots
    from survival_visualization import load_viz_censoring_cache

    SurvivalPlots.persist_outcome_cache(
        str(tmp_path),
        np.array([4.0, 8.0, 12.0], dtype=float),
        np.array([1, 0, 1], dtype=int),
        np.array([3.0, 6.0], dtype=float),
        np.array([0, 1], dtype=int),
    )
    cache = load_viz_censoring_cache(str(tmp_path), 'train', None)
    assert cache is not None
    assert list(cache['duration']) == [4.0, 8.0, 12.0]
    assert list(cache['event']) == [1, 0, 1]
