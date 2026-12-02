# -*- coding: utf-8 -*-
"""Procedure report uses the finished run's config, separates DR, shows threshold/horizons."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.results.procedure_report import collect_procedure_report_data, format_procedure_report_text  # noqa: E402


class _Box:
    def __init__(self, checked=True):
        self._checked = checked

    def isChecked(self):
        return self._checked


def _section(text, title):
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.endswith(title))
    out = []
    for ln in lines[start + 2:]:
        if not ln.strip():
            break
        out.append(ln)
    return '\n'.join(out)


def test_gui_report_puts_dr_in_its_own_section():
    parent = SimpleNamespace(
        current_mode='classification',
        feature_method_checkboxes={
            'Select K Best': _Box(), 'Principal Component Analysis': _Box(),
            'Linear Discriminant Analysis': _Box(False),
        },
        get_classification_decision_threshold_settings=lambda: {
            'decision_threshold_mode': 'youden_train', 'decision_threshold_manual': 0.5,
        },
    )
    text = format_procedure_report_text(collect_procedure_report_data(parent))
    assert 'current interface settings' in text
    fs, dr = _section(text, '6. Feature Selection'), _section(text, '7. Dimensionality Reduction')
    assert 'Select' in fs and 'Principal' not in fs and 'PCA' not in fs
    assert 'Principal' in dr or 'PCA' in dr
    assert 'Linear Discriminant' not in dr and 'LDA' not in dr
    assert 'Decision threshold (binary): Youden' in text


def test_report_uses_finished_run_config(tmp_path):
    cfg = {
        'mode': 'classification', 'target_column': 'outcome', 'problem_type': 'binary',
        'search_method': 'Grid Search', 'cv_method': 'Stratified K Fold', 'cv_splits': 7,
        'train_pct': 70.0, 'test_pct': 30.0, 'train_on_all_data': False,
        'decision_threshold_mode': 'manual', 'decision_threshold_manual': 0.3,
        'imputation': [{'method': 'K-Nearest Neighbors Imputation', 'parameters': {}}],
        'scaling': [{'method': 'Robust Scaler', 'parameters': {}}],
        'feature_selection': [{'method': 'Boruta', 'parameters': {}}],
        'dimensionality_reduction': [{'method': 'Independent Component Analysis', 'parameters': {'n_components': 4}}],
        'classifiers': [{'name': 'XGBoost', 'parameters': {}}],
        'data_cleaning': {'method': 'Isolation Forest', 'parameters': {}, 'notes': 'In CV folds.'},
        'correlation_analysis': {'status': 'Activated', 'method': 'spearman', 'threshold': 0.9},
    }
    (tmp_path / 'classification_run_config.json').write_text(json.dumps(cfg))
    # The interface now shows other settings than the run used.
    parent = SimpleNamespace(
        current_mode='classification', output_dir=str(tmp_path),
        feature_method_checkboxes={'Select K Best': _Box()},
        cv_splits_spin=SimpleNamespace(value=lambda: 3),
    )
    text = format_procedure_report_text(collect_procedure_report_data(parent))
    assert 'Settings source: run configuration file' in text
    assert 'Boruta' in _section(text, '6. Feature Selection')
    assert 'Select K' not in text
    assert 'Independent' in _section(text, '7. Dimensionality Reduction') or 'ICA' in text
    assert 'CV splits: 7' in text and 'Train: 70.0%' in text
    assert 'Label / target column: outcome' in text
    assert 'Decision threshold (binary): ' in text and '0.30' in text
    assert 'Isolation Forest' in text and 'Spearman' in text
    assert 'CPU usage' not in text


def test_survival_report_shows_horizons(tmp_path):
    cfg = {
        'mode': 'survival', 'duration_column': 'time', 'event_column': 'status', 'event_positive': 1,
        'eval_times': [30.0, 90.0, 365.0], 'survival_models': [{'name': 'Cox Proportional Hazards'}],
    }
    (tmp_path / 'survival_run_config.json').write_text(json.dumps(cfg))
    parent = SimpleNamespace(current_mode='survival', output_dir=str(tmp_path))
    text = format_procedure_report_text(collect_procedure_report_data(parent))
    assert 'Evaluation horizons: 30, 90, 365 days' in text
    assert 'Duration column: time' in text


def test_gui_survival_auto_horizons():
    parent = SimpleNamespace(
        current_mode='survival',
        get_survival_eval_horizon_settings=lambda: {'eval_horizon_mode': 'auto', 'eval_times': None},
    )
    text = format_procedure_report_text(collect_procedure_report_data(parent))
    assert 'Evaluation horizons: Auto' in text
