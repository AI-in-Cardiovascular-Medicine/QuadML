# -*- coding: utf-8 -*-
"""Combo popup must stay fully visible (especially bottom chart toolbars)."""
from __future__ import annotations

from PyQt5.QtCore import QPoint, QRect

from shared.gui.gui_theme import compute_combo_popup_geometry


def test_combo_popup_opens_below_when_space_allows():
    geo = compute_combo_popup_geometry(
        combo_top_left=QPoint(100, 100),
        combo_height=26,
        popup_width=96,
        desired_height=160,
        available=QRect(0, 0, 800, 600),
    )
    assert geo.top() == 126
    assert geo.height() == 160
    assert geo.width() == 96


def test_combo_popup_opens_above_when_clipped_below():
    # Combo near bottom of screen: full list must flip upward.
    geo = compute_combo_popup_geometry(
        combo_top_left=QPoint(40, 540),
        combo_height=26,
        popup_width=96,
        desired_height=180,
        available=QRect(0, 0, 800, 600),
    )
    assert geo.bottom() <= 539
    assert geo.height() == 180
    assert geo.top() == 540 - 180


def test_combo_popup_shrinks_when_neither_side_fits():
    geo = compute_combo_popup_geometry(
        combo_top_left=QPoint(10, 40),
        combo_height=26,
        popup_width=80,
        desired_height=400,
        available=QRect(0, 0, 200, 120),
    )
    assert geo.top() >= 0
    assert geo.bottom() <= 119
    assert geo.height() <= 120
    # More room below (120-66=54) than above (40), so open below and shrink.
    assert geo.top() == 66
    assert geo.height() == 54

