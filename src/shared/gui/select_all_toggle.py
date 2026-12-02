# -*- coding: utf-8 -*-
"""
Select All / Unselect All bar for method-toggle pages.

create_select_all_bar builds the button; callers wire the click to
apply_select_all_toggle and keep the label in sync with
sync_select_all_button. Only enabled, non-hidden toggles are included
(iter_selectable_toggles uses isHidden so unshown cards stay selectable).
If every visible method is on, the next click unselects all.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QHBoxLayout, QPushButton, QWidget


def create_select_all_bar(on_clicked, *, tooltip: Optional[str] = None):
    """
    Build a Select All button row.

    Returns ``(bar_widget, button)``. Callers own label sync via
    ``sync_select_all_button`` / ``apply_select_all_toggle``.
    """
    bar = QWidget()
    layout = QHBoxLayout(bar)
    layout.setContentsMargins(0, 4, 0, 6)
    layout.setSpacing(8)

    btn = QPushButton('Select All')
    btn.setObjectName('SecondaryButton')
    btn.setCursor(Qt.PointingHandCursor)
    btn.setToolTip(
        tooltip
        or (
            'Select all available methods on this page. '
            'Click again to unselect all.'
        ),
    )
    btn.clicked.connect(on_clicked)
    layout.addWidget(btn, 0, Qt.AlignLeft)
    layout.addStretch(1)
    return bar, btn


def iter_selectable_toggles(
    checkboxes: Dict,
    names: Optional[Sequence[str]] = None,
    *,
    row_widgets: Optional[Dict] = None,
) -> Iterable[Tuple[str, object]]:
    """Yield ``(name, toggle)`` for enabled toggles that are not mode-hidden."""
    if names is None:
        names = list(checkboxes.keys())
    for name in names:
        toggle = checkboxes.get(name)
        if toggle is None or not toggle.isEnabled():
            continue
        if row_widgets is not None:
            row = row_widgets.get(name)
            # Prefer isHidden() over isVisible(): a widget that has not been shown
            # yet reports isVisible()=False even when it should be selectable.
            if row is not None and hasattr(row, 'isHidden') and row.isHidden():
                continue
        yield name, toggle


def all_selectable_checked(
    checkboxes: Dict,
    names: Optional[Sequence[str]] = None,
    *,
    row_widgets: Optional[Dict] = None,
) -> bool:
    toggles = [
        t for _, t in iter_selectable_toggles(
            checkboxes, names, row_widgets=row_widgets,
        )
    ]
    return bool(toggles) and all(t.isChecked() for t in toggles)


def sync_select_all_button(
    btn,
    checkboxes: Dict,
    names: Optional[Sequence[str]] = None,
    *,
    row_widgets: Optional[Dict] = None,
) -> None:
    if btn is None:
        return
    if all_selectable_checked(checkboxes, names, row_widgets=row_widgets):
        btn.setText('Unselect All')
    else:
        btn.setText('Select All')


def apply_select_all_toggle(
    checkboxes: Dict,
    names: Optional[Sequence[str]] = None,
    *,
    row_widgets: Optional[Dict] = None,
) -> bool:
    """
    Select or unselect all selectable toggles.

    Returns True when the action selected all (False when it unselected).
    """
    select_all = not all_selectable_checked(
        checkboxes, names, row_widgets=row_widgets,
    )
    for _, toggle in iter_selectable_toggles(
        checkboxes, names, row_widgets=row_widgets,
    ):
        if toggle.isChecked() != select_all:
            toggle.setChecked(select_all)
    return select_all
