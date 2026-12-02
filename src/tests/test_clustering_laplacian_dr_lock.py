# -*- coding: utf-8 -*-
"""Laplacian Score should only force DR=None when it's the sole FS choice."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLUSTERING_DIR = os.path.join(_CODE_DIR, 'clustering')
for _path in (_CODE_DIR, _CLUSTERING_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared.gui.feature_selection_gui import FeatureSelectionGUI  # noqa: E402


class _Toggle:
    def __init__(self, checked=False, enabled=True):
        self._checked = bool(checked)
        self._enabled = bool(enabled)

    def isChecked(self):
        return self._checked

    def setChecked(self, checked):
        self._checked = bool(checked)

    def isEnabled(self):
        return self._enabled

    def setEnabled(self, enabled):
        self._enabled = bool(enabled)

    def blockSignals(self, *_args, **_kwargs):
        return None


class _Label:
    def __init__(self):
        self._visible = False
        self._text = ''

    def setVisible(self, visible):
        self._visible = bool(visible)

    def isVisible(self):
        return self._visible

    def setText(self, text):
        self._text = text

    def text(self):
        return self._text


def _gui(checked=()):
    parent = SimpleNamespace(current_mode='clustering')
    gui = FeatureSelectionGUI(parent)
    names = (
        'None', 'Laplacian Score', 'Variance Threshold', 'Correlation Thresholding',
        'Feature Agglomeration', 'Principal Component Analysis',
        'Independent Component Analysis', 'Kernel Principal Component Analysis',
    )
    parent.feature_method_checkboxes = {
        name: _Toggle(name in checked) for name in names
    }
    gui.feature_method_row_widgets = {name: _Toggle(True) for name in names}
    gui.clustering_dr_none_checkbox = _Toggle(True)
    gui.clustering_dr_lock_hint = _Label()
    return gui


def _dr_enabled(gui):
    return {
        name: gui.feature_method_checkboxes[name].isEnabled()
        for name in (
            'Principal Component Analysis', 'Independent Component Analysis',
            'Kernel Principal Component Analysis',
        )
    }


def test_laplacian_alone_locks_dr_to_none():
    gui = _gui(checked=('Laplacian Score', 'Principal Component Analysis'))
    gui._sync_clustering_laplacian_dr_lock()
    assert all(enabled is False for enabled in _dr_enabled(gui).values())
    assert gui.feature_method_checkboxes['Principal Component Analysis'].isChecked() is False
    assert gui.clustering_dr_none_checkbox.isChecked() is True
    assert gui.clustering_dr_lock_hint.isVisible() is True


def test_laplacian_with_other_fs_leaves_dr_selectable():
    gui = _gui(checked=('Laplacian Score', 'Variance Threshold', 'Principal Component Analysis'))
    gui._sync_clustering_laplacian_dr_lock()
    assert all(enabled is True for enabled in _dr_enabled(gui).values())
    # DR choice made for the other FS methods must survive.
    assert gui.feature_method_checkboxes['Principal Component Analysis'].isChecked() is True
    # Still surfaced, but as a non-blocking note rather than a lock.
    assert gui.clustering_dr_lock_hint.isVisible() is True


def test_laplacian_with_none_fs_leaves_dr_selectable():
    # 'None' runs as its own combo (pairs freely with any DR) alongside the
    # separate Laplacian combo (forced to DR=None); DR must stay enabled.
    gui = _gui(checked=('Laplacian Score', 'None', 'Principal Component Analysis'))
    gui._sync_clustering_laplacian_dr_lock()
    assert all(enabled is True for enabled in _dr_enabled(gui).values())
    assert gui.feature_method_checkboxes['Principal Component Analysis'].isChecked() is True


def test_no_laplacian_hides_hint_and_enables_dr():
    gui = _gui(checked=('Variance Threshold', 'Principal Component Analysis'))
    gui._sync_clustering_laplacian_dr_lock()
    assert all(enabled is True for enabled in _dr_enabled(gui).values())
    assert gui.clustering_dr_lock_hint.isVisible() is False


def test_laplacian_combined_with_other_fs_keeps_full_dr_list():
    """get_dimensionality_reduction_config() must not collapse the whole run
    to DR=None just because Laplacian Score is checked: only the Laplacian x
    projection combo itself is invalid (filtered later by is_valid_fs_dr_pair
    / filter_clustering_fs_dr_pairs), other FS methods must still get every
    checked DR method. FS = {Variance Threshold, Laplacian Score},
    DR = {None, PCA} must yield exactly 3 valid pairs."""
    gui = _gui(checked=(
        'Variance Threshold', 'Laplacian Score', 'Principal Component Analysis',
    ))
    fs = gui.get_feature_selection_config()
    dr = gui.get_dimensionality_reduction_config()
    assert {name for name, _ in fs} == {'Variance Threshold', 'Laplacian Score'}
    assert {name for name, _ in dr} == {'None', 'Principal Component Analysis'}

    from clustering_config import filter_clustering_fs_dr_pairs
    pairs = filter_clustering_fs_dr_pairs(fs, dr)
    rendered = {(fs_name, dr_name) for (fs_name, _), (dr_name, _) in pairs}
    assert rendered == {
        ('Variance Threshold', 'None'),
        ('Variance Threshold', 'Principal Component Analysis'),
        ('Laplacian Score', 'None'),
    }
    assert len(pairs) == 3
