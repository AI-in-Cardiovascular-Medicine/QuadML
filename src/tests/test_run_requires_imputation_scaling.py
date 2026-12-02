# -*- coding: utf-8 -*-
"""Starting a search with no Imputation/Scaling method selected must
raise a clear error for every mode, not silently run zero combinations.

_prepare_ml_search_kwargs already validates Feature Selection and each mode's
model list this way (ValueError becomes QMessageBox.critical in start_procedure);
imputation/scaling must use the same path, checked once for all four modes
(not just inside the clustering branch) so it fires before any branch diverges.
"""
from __future__ import annotations

import os

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _prepare_ml_search_kwargs_source() -> str:
    source = open(os.path.join(_CODE_DIR, 'main_window.py'), encoding='utf-8').read()
    return source.split('def _prepare_ml_search_kwargs(self):')[1].split(
        'def _run_ml_search_with_live_ui',
    )[0]


def test_imputation_and_scaling_checks_run_before_any_mode_branch():
    fn = _prepare_ml_search_kwargs_source()
    shared_block = fn.split('fs_ok, fs_msg')[1].split("if self.current_mode == 'survival':")[0]
    assert 'Please select at least one imputation method.' in shared_block
    assert 'Please select at least one scaling method.' in shared_block


def test_clustering_branch_no_longer_duplicates_the_checks():
    fn = _prepare_ml_search_kwargs_source()
    clustering_block = fn.split("if self.current_mode == 'clustering':")[1].split(
        "label_column = self.get_selected_label_column()",
    )[0]
    assert 'Please select at least one imputation method.' not in clustering_block
    assert 'Please select at least one scaling method.' not in clustering_block
