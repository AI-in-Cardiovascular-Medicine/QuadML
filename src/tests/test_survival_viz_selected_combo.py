# -*- coding: utf-8 -*-
"""Survival Visualization must show only the selected pipeline combination."""
from __future__ import annotations

import os
import sys

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_SURVIVAL_DIR = os.path.join(_CODE_DIR, 'survival_analysis')
for _path in (_CODE_DIR, _SURVIVAL_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def test_png_match_tags_exclude_lone_stage_tokens():
    from survival_visualization import _png_match_tags

    data = {
        'Survival Model': 'Cox Proportional Hazards',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_mean',
    }
    tags = _png_match_tags(data)
    assert tags
    # Must not include lone stage names that would match other combos.
    assert 'Select_K_Best' not in tags and 'Select K Best' not in tags
    joined = ' '.join(tags)
    assert 'Select' in joined or 'SKB' in joined or len(tags) >= 1


def test_resolve_png_does_not_pick_unrelated_combo(tmp_path):
    from survival_visualization import _resolve_png, sanitize_plot_title

    model_dir = tmp_path / 'Kaplan-Meier'
    model_dir.mkdir()
    combo_a = sanitize_plot_title('Select K Best Standard Scaler Simple Imputation_mean')
    combo_b = sanitize_plot_title('PCA Robust Scaler Simple Imputation_median')
    (model_dir / f'KM_test_{combo_a}.png').write_bytes(b'a')
    (model_dir / f'KM_test_{combo_b}.png').write_bytes(b'b')

    path = _resolve_png(
        str(model_dir),
        f'KM_test_{combo_a}.png',
        'KM_test_',
        [combo_a],
    )
    assert path is not None
    assert combo_a in path
    assert combo_b not in path

    # Wrong/missing tags must not fall back to an arbitrary other combo.
    assert _resolve_png(
        str(model_dir),
        'KM_test_missing.png',
        'KM_test_',
        ['TotallyUnrelatedTagXYZ'],
    ) is None
