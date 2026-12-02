# -*- coding: utf-8 -*-
"""
PyQt clustering-algorithm picker, same layout as SurvivalGUI / RegressorsGUI.
Wired from main_window; checkboxes, labels and configs live on the parent.

Two panels: cluster-count models (shared Auto / Fixed number of clusters) and
density-based models (HDBSCAN / DBSCAN / OPTICS, no k control, since the count
comes from density parameters). Cards for missing optional packages (e.g.
genieclust) are disabled, and Select All only touches enabled toggles. The
checkboxes, not the configs dict, are the source of truth for
get_selected_clustering_models(). validate_before_run() requires at least one
available model.

The info dialog shows catalog metadata, a description, the live Grid / Random
Search spaces and a docs link. update_for_mode() is a no-op kept for parity.
"""
import os
import sys

_CLUSTERING_DIR = os.path.dirname(os.path.abspath(__file__))
if _CLUSTERING_DIR not in sys.path:
    sys.path.insert(0, _CLUSTERING_DIR)

from clustering_models import (
    ClusteringModels,
    count_param_grid_combinations,
    summarize_param_distributions,
)
from shared.results.abbreviations import format_gui_method_label

try:
    from clustering_config import (
        CLUSTERING_GUI_SECTION_ORDER,
        CLUSTER_COUNT_MODE_AUTO,
        CLUSTER_COUNT_MODE_FIXED,
        GLOBAL_CLUSTER_COUNT_MODELS,
        cluster_count_grid_param,
        default_global_cluster_count_range,
        format_global_cluster_count_summary,
        normalize_global_cluster_count_config,
        validate_global_cluster_count,
    )
except ImportError:
    from .clustering_config import (
        CLUSTERING_GUI_SECTION_ORDER,
        CLUSTER_COUNT_MODE_AUTO,
        CLUSTER_COUNT_MODE_FIXED,
        GLOBAL_CLUSTER_COUNT_MODELS,
        cluster_count_grid_param,
        default_global_cluster_count_range,
        format_global_cluster_count_summary,
        normalize_global_cluster_count_config,
        validate_global_cluster_count,
    )

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QScrollArea, QGroupBox,
    QPushButton, QDialog, QLabel, QTextEdit, QSizePolicy, QRadioButton,
    QSpinBox, QButtonGroup,
)

from shared.gui.gui_theme import ToggleSwitch, create_info_button
from PyQt5.QtCore import Qt, QUrl, QSize
from PyQt5.QtGui import QFont, QDesktopServices

_DENSITY_SECTION_TITLE = 'Density-Based'
_DENSITY_MODEL_NAMES = frozenset({'DBSCAN', 'OPTICS', 'HDBSCAN'})
_DENSITY_CLUSTER_COUNT_NOTICE = (
    "Density-based models find the number of clusters from the data's density "
    'and ignore the setting above'
)


class _WrappingNoticeLabel(QLabel):
    """Word-wrapped note whose height follows width (avoids phantom scroll space)."""

    def __init__(self, text: str):
        super().__init__(text)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return super().heightForWidth(max(int(width), 1))

    def sizeHint(self) -> QSize:
        width = self.width() if self.width() > 1 else 420
        return QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self) -> QSize:
        return QSize(0, 0)


CLUSTERING_METHOD_SUMMARIES = {
    'K-Means': 'Centroid-based partitioning into K spherical clusters.',
    'Agglomerative Clustering': 'Bottom-up hierarchical merging of clusters.',
    'Genie': 'Fast hierarchical clustering with cluster-size imbalance control.',
    'DBSCAN': 'Density-based clustering with noise detection.',
    'OPTICS': 'Density-based ordering for variable-density clustering.',
    'HDBSCAN': 'Hierarchical density-based clustering; no eps to tune.',
    'Gaussian Mixture Model': 'Probabilistic mixture of Gaussian components.',
    'Spectral Clustering': 'Graph-based clustering for non-convex shapes.',
    'Birch': 'Memory-efficient hierarchical clustering for large data.',
}

_CLUSTERING_CARD_HEIGHT_COMPACT = 42


class _ClusterCountBar(QWidget):
    """QWidget with a showEvent hook, used to refresh the Auto range default
    (depends on dataset size, unknown until the page is actually shown)."""

    def __init__(self, on_show):
        super().__init__()
        self._on_show = on_show

    def showEvent(self, event):
        super().showEvent(event)
        self._on_show()


class _BlankableSpinBox(QSpinBox):
    """QSpinBox that shows no number while inactive (disabled/unused value)."""

    def __init__(self):
        super().__init__()
        self._blank = False

    def set_blank(self, blank: bool) -> None:
        self._blank = blank
        self.lineEdit().setText('' if blank else self.textFromValue(self.value()))

    def textFromValue(self, value):
        return '' if self._blank else super().textFromValue(value)


class ClusteringGUI:
    """GUI for clustering algorithm selection."""

    def __init__(self, parent_gui):
        self.parent = parent_gui
        self.parent.global_cluster_count_config = {}
        self.clustering_info_buttons = {}
        self.clustering_method_row_widgets = {}
        self.clustering_scroll_area = None
        self.global_cluster_count_bar = None
        self._global_cluster_count_widgets = None
        self._global_cluster_count_user_edited = False
        self._density_cluster_count_notice_label = None
        self._models = ClusteringModels()
        self._sync_clustering_feature_selection_allowlist()

    def _sync_clustering_feature_selection_allowlist(self) -> None:
        """
        Align main_window allowlists with clustering_config (includes ``None``).

        Sets the combined FS and DR list (fallback and Results filter defaults)
        plus the selection-only, DR-only and scaling lists that main_window
        and search filter against.
        """
        try:
            from clustering_config import (
                CLUSTERING_DIM_REDUCTION_METHODS,
                CLUSTERING_FEATURE_PIPELINE_METHODS,
                CLUSTERING_FEATURE_SELECTION_METHODS,
                CLUSTERING_SCALING_METHODS,
            )
        except ImportError:
            from .clustering_config import (
                CLUSTERING_DIM_REDUCTION_METHODS,
                CLUSTERING_FEATURE_PIPELINE_METHODS,
                CLUSTERING_FEATURE_SELECTION_METHODS,
                CLUSTERING_SCALING_METHODS,
            )
        # main_window's combined fallback allowlist: FS and DR names.
        self.parent.CLUSTERING_FEATURE_SELECTION_METHODS = CLUSTERING_FEATURE_PIPELINE_METHODS
        self.parent.CLUSTERING_FEATURE_SELECTION_ONLY_METHODS = (
            CLUSTERING_FEATURE_SELECTION_METHODS
        )
        self.parent.CLUSTERING_DIM_REDUCTION_METHODS = CLUSTERING_DIM_REDUCTION_METHODS
        self.parent.CLUSTERING_SCALING_METHODS = CLUSTERING_SCALING_METHODS

    @property
    def clustering_name_labels(self):
        if not hasattr(self.parent, 'clustering_name_labels'):
            self.parent.clustering_name_labels = {}
        return self.parent.clustering_name_labels

    @property
    def clustering_checkboxes(self):
        if not hasattr(self.parent, 'clustering_checkboxes'):
            self.parent.clustering_checkboxes = {}
        return self.parent.clustering_checkboxes

    @property
    def clustering_configs(self):
        if not hasattr(self.parent, 'clustering_configs'):
            self.parent.clustering_configs = {}
        return self.parent.clustering_configs

    @clustering_configs.setter
    def clustering_configs(self, value):
        self.parent.clustering_configs = value

    def validate_before_run(self):
        selected = [
            n for n, cb in self.clustering_checkboxes.items()
            if cb.isChecked() and cb.isEnabled()
        ]
        if not selected:
            return False, 'Please select at least one clustering algorithm.'
        unknown = [n for n in selected if n not in self._models.models]
        if unknown:
            return False, f'Unknown clustering model(s): {", ".join(unknown)}'
        ok_count, count_msg = validate_global_cluster_count(
            self.get_global_cluster_count_config(),
            n_samples=self._current_n_samples(),
        )
        if not ok_count:
            return False, count_msg
        for name in selected:
            ok, hint = self._models.is_available(name)
            if not ok:
                return False, hint or f'{name} is not available.'
        return True, ''

    def _current_n_samples(self):
        df = getattr(self.parent, 'df', None)
        try:
            return int(len(df)) if df is not None else None
        except TypeError:
            return None

    def _create_clustering_method_card(self, model_name: str) -> QWidget:
        """Compact card: toggle, title, optional inline cluster count, info button."""
        card = QWidget()
        card.setObjectName('ClusteringMethodCard')
        card.setMinimumHeight(_CLUSTERING_CARD_HEIGHT_COMPACT)
        card.setMaximumHeight(_CLUSTERING_CARD_HEIGHT_COMPACT)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(8, 4, 8, 4)
        card_layout.setSpacing(0)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        toggle = ToggleSwitch()
        self.clustering_checkboxes[model_name] = toggle
        header_layout.addWidget(toggle, 0, Qt.AlignVCenter)

        summary = CLUSTERING_METHOD_SUMMARIES.get(
            model_name,
            'Unsupervised grouping of similar rows in feature space.',
        )
        available, avail_hint = self._models.is_available(model_name)
        if not available:
            toggle.setEnabled(False)
            toggle.setChecked(False)
            summary = avail_hint or f'{model_name} is not available in this install.'
        name_label = QLabel(format_gui_method_label(model_name, 'clustering_model'))
        name_label.setObjectName('ClusteringMethodName')
        name_label.setWordWrap(False)
        name_label.setToolTip(f'{model_name}\n{summary}')
        if not available:
            name_label.setEnabled(False)
        self.clustering_name_labels[model_name] = name_label
        header_layout.addWidget(name_label, 0, Qt.AlignVCenter)

        header_layout.addStretch(1)

        info_btn = create_info_button(
            on_click=lambda checked, m=model_name: self.show_clustering_method_info(m),
        )
        info_tip = f'{model_name}\n{summary}'
        if model_name in GLOBAL_CLUSTER_COUNT_MODELS:
            info_tip += (
                '\n\nNumber of clusters is set once, for all models, at the top '
                'of this page.'
            )
        elif model_name in ('DBSCAN', 'OPTICS', 'HDBSCAN'):
            info_tip += (
                '\n\nCluster count is automatic (density-based). '
                'Click (i) for details.'
            )
        info_btn.setToolTip(info_tip)
        self.clustering_info_buttons[model_name] = info_btn
        header_layout.addWidget(info_btn, 0, Qt.AlignVCenter)

        card_layout.addWidget(header_widget)
        toggle.toggled.connect(
            lambda checked, n=model_name: self.toggle_clustering_method_visibility(n, checked),
        )
        self.clustering_method_row_widgets[model_name] = card
        return card

    def _create_model_section_group(self, section_title, model_names) -> QGroupBox:
        """Build one titled CompactSectionGroup filled with model cards."""
        section = QGroupBox(section_title)
        section.setObjectName('CompactSectionGroup')
        section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        section_grid = QGridLayout()
        section_grid.setHorizontalSpacing(8)
        section_grid.setVerticalSpacing(2)
        section_grid.setContentsMargins(0, 0, 0, 0)

        for idx, model_name in enumerate(model_names):
            section_grid.addWidget(
                self._create_clustering_method_card(model_name),
                idx,
                0,
            )

        section_grid.setColumnStretch(0, 1)
        section.setLayout(section_grid)
        return section

    def _prepare_models_panel(self, panel: QGroupBox) -> QVBoxLayout:
        """Shared chrome so the two clustering panels share the same width/frame."""
        panel.setObjectName('ClusteringModelsPanel')
        # Ignored horizontal: width comes only from the parent layout (equal for both).
        panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Maximum)
        panel.setMinimumWidth(0)
        # Untitled panels: drop the theme title-band margin so content sits closer
        # to Select All / the panel above (avoids needless scrolling).
        panel.setStyleSheet(
            'QGroupBox#ClusteringModelsPanel {'
            '  margin-top: 2px;'
            '  padding-top: 6px;'
            '  padding-bottom: 6px;'
            '  padding-left: 8px;'
            '  padding-right: 8px;'
            '}'
        )
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(8, 2, 8, 4)
        panel_layout.setSpacing(2)
        return panel_layout

    def _create_cluster_count_models_panel(self, by_section) -> QGroupBox:
        """
        Top panel: Number of clusters control + every non-density section.
        Density-Based models live in a separate panel below.
        """
        # Untitled group so the frame matches Density-Based without a legend.
        panel = QGroupBox()
        panel_layout = self._prepare_models_panel(panel)

        panel_layout.addWidget(self._create_global_cluster_count_bar())

        for section_title in CLUSTERING_GUI_SECTION_ORDER:
            if section_title == _DENSITY_SECTION_TITLE:
                continue
            names = by_section.get(section_title) or []
            if not names:
                continue
            panel_layout.addWidget(
                self._create_model_section_group(section_title, names),
            )
        return panel

    def _create_density_cluster_count_notice(self) -> QLabel:
        """Red inline note in the free space under Density-Based model cards."""
        notice = _WrappingNoticeLabel(_DENSITY_CLUSTER_COUNT_NOTICE)
        notice.setObjectName('DensityClusterCountNotice')
        notice.setStyleSheet(
            'QLabel#DensityClusterCountNotice {'
            '  color: #6b7280;'
            '  font-size: 11px;'
            '  font-weight: bold;'
            '  padding: 6px 2px 2px 2px;'
            '}'
        )
        notice.setVisible(False)
        self._density_cluster_count_notice_label = notice
        return notice

    def _create_density_based_models_panel(self, by_section) -> QGroupBox:
        """
        Bottom panel: Density-Based models only (no Number of clusters control).

        Nest the section group the same way as the top panel so toggles share
        one vertical line with Partitioning / Hierarchical / etc.
        """
        names = by_section.get(_DENSITY_SECTION_TITLE) or []
        # Untitled outer frame (same chrome as the cluster-count panel).
        panel = QGroupBox()
        panel_layout = self._prepare_models_panel(panel)
        section = self._create_model_section_group(_DENSITY_SECTION_TITLE, names)
        # Place the notice in the empty space below the model cards.
        section_layout = section.layout()
        section_layout.addWidget(
            self._create_density_cluster_count_notice(),
            section_layout.rowCount(),
            0,
        )
        panel_layout.addWidget(section)
        return panel

    def create_clustering_models_widget(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setAlignment(Qt.AlignTop)

        scroll_content = QWidget()
        # Maximum vertical: content height follows children only (no phantom scroll).
        scroll_content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(6, 0, 6, 4)
        scroll_layout.setSpacing(4)
        scroll_layout.setSizeConstraint(scroll_layout.SetMinimumSize)
        # Do not set layout-wide AlignTop: it keeps children at sizeHint width
        # instead of stretching both panels to the same full row width.

        self.parent.clustering_checkboxes = {}
        self.parent.clustering_name_labels = {}
        self.parent.clustering_configs = {}

        model_names = self._models.list_model_names()
        scroll_layout.addWidget(self._create_select_all_bar(model_names))

        by_section = {title: [] for title in CLUSTERING_GUI_SECTION_ORDER}
        for model_name in model_names:
            meta = self._models.get_model_metadata(model_name)
            section = meta.get('model_type', 'Other')
            by_section.setdefault(section, []).append(model_name)

        scroll_layout.addWidget(self._create_cluster_count_models_panel(by_section))
        density_names = by_section.get(_DENSITY_SECTION_TITLE) or []
        if density_names:
            scroll_layout.addWidget(
                self._create_density_based_models_panel(by_section),
            )
        # Leftover viewport height goes here, not to the Select All row.
        scroll_layout.addStretch(1)

        scroll_area.setWidget(scroll_content)
        layout.addWidget(scroll_area)
        self.clustering_scroll_area = scroll_area
        self.parent.stacked_widget.addWidget(widget)

        for default_name in ('K-Means', 'Agglomerative Clustering', 'DBSCAN'):
            cb = self.clustering_checkboxes.get(default_name)
            if cb is not None:
                cb.setChecked(True)
                # Ensure configs match even if toggled was suppressed.
                self.toggle_clustering_method_visibility(default_name, True)
        self._sync_select_all_button(model_names)
        self._update_density_cluster_count_notice()
        return widget

    def _create_select_all_bar(self, model_names) -> QWidget:
        """Select All / Unselect All toggle for clustering models."""
        bar = QWidget()
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(0, 2, 0, 0)
        bar_layout.setSpacing(8)

        btn = QPushButton('Select All')
        btn.setObjectName('SecondaryButton')
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(
            'Select all available clustering models. '
            'Click again to unselect all.'
        )
        names = list(model_names)
        btn.clicked.connect(lambda _checked=False: self._on_select_all_clicked(names))
        self.clustering_select_all_button = btn
        self.clustering_select_all_model_names = names
        bar_layout.addWidget(btn, 0, Qt.AlignLeft)
        bar_layout.addStretch(1)
        return bar

    def _create_global_cluster_count_bar(self) -> QWidget:
        """
        Page-level "Number of clusters" control (Auto range or Fixed value),
        applied to every model in GLOBAL_CLUSTER_COUNT_MODELS. DBSCAN / OPTICS /
        HDBSCAN are density-based and infer cluster count on their own, so this
        control does not apply to them.
        """
        bar = _ClusterCountBar(self._refresh_global_cluster_count_defaults)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 2)
        layout.setSpacing(8)

        label = QLabel('Number of clusters:')
        layout.addWidget(label, 0, Qt.AlignVCenter)

        auto_rb = QRadioButton('Auto')
        fixed_rb = QRadioButton('Fixed')
        group = QButtonGroup(bar)
        group.addButton(auto_rb)
        group.addButton(fixed_rb)
        auto_rb.setChecked(True)

        default_lo, default_hi = default_global_cluster_count_range(self._current_n_samples())
        min_spin, max_spin, fixed_spin = (
            _BlankableSpinBox(), _BlankableSpinBox(), _BlankableSpinBox(),
        )
        for spin in (min_spin, max_spin, fixed_spin):
            spin.setRange(2, 100000)
            spin.setFixedWidth(64)
        min_spin.setValue(default_lo)
        max_spin.setValue(default_hi)
        fixed_spin.setValue(default_lo)
        fixed_spin.setEnabled(False)
        fixed_spin.set_blank(True)

        def _mark_user_edited(*_args):
            self._global_cluster_count_user_edited = True

        def _on_change(*_args):
            auto_selected = auto_rb.isChecked()
            for spin, active in ((min_spin, auto_selected), (max_spin, auto_selected), (fixed_spin, not auto_selected)):
                spin.setEnabled(active)
                spin.set_blank(not active)
            self._sync_global_cluster_count_config()
            self._update_density_cluster_count_notice()

        min_spin.valueChanged.connect(_mark_user_edited)
        max_spin.valueChanged.connect(_mark_user_edited)
        for widget in (auto_rb, fixed_rb, min_spin, max_spin, fixed_spin):
            signal = widget.toggled if isinstance(widget, QRadioButton) else widget.valueChanged
            signal.connect(_on_change)

        layout.addWidget(auto_rb, 0, Qt.AlignVCenter)
        layout.addWidget(min_spin, 0, Qt.AlignVCenter)
        layout.addWidget(QLabel('to'), 0, Qt.AlignVCenter)
        layout.addWidget(max_spin, 0, Qt.AlignVCenter)
        layout.addWidget(fixed_rb, 0, Qt.AlignVCenter)
        layout.addWidget(fixed_spin, 0, Qt.AlignVCenter)

        info_btn = create_info_button(on_click=lambda checked: self.show_global_cluster_count_info())
        applies_to = ', '.join(GLOBAL_CLUSTER_COUNT_MODELS)
        info_btn.setToolTip(
            f'Applies to: {applies_to}.\n\n'
            'DBSCAN, OPTICS, and HDBSCAN are density-based and choose their own '
            'cluster count, so this control does not affect them.\n\n'
            'Click (i) for details.'
        )
        layout.addWidget(info_btn, 0, Qt.AlignVCenter)
        layout.addStretch(1)

        self._global_cluster_count_widgets = {
            'auto_rb': auto_rb, 'fixed_rb': fixed_rb,
            'min_spin': min_spin, 'max_spin': max_spin, 'fixed_spin': fixed_spin,
        }
        self.global_cluster_count_bar = bar
        return bar

    def _refresh_global_cluster_count_defaults(self) -> None:
        """Update the Auto range default from dataset size (once, until the user edits it)."""
        if self._global_cluster_count_user_edited or not self._global_cluster_count_widgets:
            return
        lo, hi = default_global_cluster_count_range(self._current_n_samples())
        widgets = self._global_cluster_count_widgets
        for spin, value in (
            (widgets['min_spin'], lo), (widgets['max_spin'], hi), (widgets['fixed_spin'], lo),
        ):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _sync_global_cluster_count_config(self) -> None:
        widgets = self._global_cluster_count_widgets
        if not widgets:
            return
        mode = CLUSTER_COUNT_MODE_FIXED if widgets['fixed_rb'].isChecked() else CLUSTER_COUNT_MODE_AUTO
        self.parent.global_cluster_count_config = {
            'mode': mode,
            'auto_min': int(widgets['min_spin'].value()),
            'auto_max': int(widgets['max_spin'].value()),
            'fixed_value': int(widgets['fixed_spin'].value()),
        }
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def get_global_cluster_count_config(self) -> dict:
        return dict(getattr(self.parent, 'global_cluster_count_config', {}) or {})

    def _enabled_toggles_for_models(self, model_names):
        toggles = []
        for name in model_names:
            toggle = self.clustering_checkboxes.get(name)
            if toggle is not None and toggle.isEnabled():
                toggles.append(toggle)
        return toggles

    def _all_enabled_models_selected(self, model_names) -> bool:
        toggles = self._enabled_toggles_for_models(model_names)
        return bool(toggles) and all(t.isChecked() for t in toggles)

    def _sync_select_all_button(self, model_names=None) -> None:
        btn = getattr(self, 'clustering_select_all_button', None)
        if btn is None:
            return
        names = model_names
        if names is None:
            names = getattr(self, 'clustering_select_all_model_names', None) or []
        if self._all_enabled_models_selected(names):
            btn.setText('Unselect All')
        else:
            btn.setText('Select All')

    def _on_select_all_clicked(self, model_names) -> None:
        names = list(model_names)
        select_all = not self._all_enabled_models_selected(names)
        for toggle in self._enabled_toggles_for_models(names):
            if toggle.isChecked() != select_all:
                toggle.setChecked(select_all)
        # Force configs to match the checkboxes (toggled may be blocked / already matched).
        for name in names:
            cb = self.clustering_checkboxes.get(name)
            if cb is None or not cb.isEnabled():
                continue
            self.toggle_clustering_method_visibility(name, cb.isChecked())
        self._sync_select_all_button(names)
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def toggle_clustering_method_visibility(self, model_name, checked):
        if checked:
            if model_name not in self.clustering_configs:
                self.clustering_configs[model_name] = {}
        else:
            self.clustering_configs.pop(model_name, None)
        self._sync_select_all_button()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()
        if model_name in _DENSITY_MODEL_NAMES:
            self._update_density_cluster_count_notice()

    def _any_density_model_selected(self) -> bool:
        for name in _DENSITY_MODEL_NAMES:
            cb = self.clustering_checkboxes.get(name)
            if cb is not None and cb.isEnabled() and cb.isChecked():
                return True
        return False

    def _update_density_cluster_count_notice(self) -> None:
        """Show the red inline note when any density-based model is selected."""
        label = self._density_cluster_count_notice_label
        if label is None:
            return
        label.setVisible(self._any_density_model_selected())
        label.updateGeometry()

    def get_selected_clustering_models(self):
        """Return checked models for SEARCH (checkboxes are the source of truth).

        Selected Configuration / validate_before_run also read checkboxes. Iterating
        ``clustering_configs`` alone can drop a checked model (e.g. Birch) when the
        config dict is stale after mode restore or Select All, so search never
        schedules it even though the UI shows it selected.
        """
        result = {}
        for name in self._models.list_model_names():
            cb = self.clustering_checkboxes.get(name)
            if cb is None or not cb.isChecked() or not cb.isEnabled():
                continue
            if name not in self.clustering_configs:
                self.clustering_configs[name] = {}
            result[name] = dict(self.clustering_configs.get(name) or {})
        return result

    def _format_model_panel_options_help(self, model_name: str) -> str:
        """Info-dialog block for Models-panel option controls (cluster count / DBSCAN density)."""
        parts = []
        if model_name in GLOBAL_CLUSTER_COUNT_MODELS:
            summary = format_global_cluster_count_summary(
                self.get_global_cluster_count_config(), self._current_n_samples(),
            )
            parts.append(
                'Number of clusters is set once, for all models, at the top of '
                f'this page.\n\nCurrent selection: {summary}'
            )
        elif model_name in ('DBSCAN', 'OPTICS', 'HDBSCAN'):
            parts.append(
                'Cluster count is automatic (density-based): eps / threshold are '
                'derived from the data (k-distance graph knee) and min_samples '
                'scales with feature count. Not user-adjustable.'
            )
        return '\n\n'.join(parts)

    def _format_cluster_count_options_help(self, model_name: str) -> str:
        """Backward-compatible alias for info-dialog option help."""
        return self._format_model_panel_options_help(model_name)

    @staticmethod
    def _format_catalog_items(items) -> str:
        """Format catalog list fields for the info dialog."""
        if not items:
            return '  —'
        if isinstance(items, str):
            return f'  {items}'
        lines = [str(x) for x in items]
        if len(lines) == 1:
            return f'  {lines[0]}'
        return '\n'.join(f'  • {line}' for line in lines)

    @staticmethod
    def _format_matrix_info(model_name: str, meta: dict) -> str:
        """Format catalog fields shown above the long-form description."""
        libs = ', '.join(meta.get('libraries', ()))
        metrics = ClusteringGUI._format_catalog_items(meta.get('measurable_metrics', ()))
        outputs = ClusteringGUI._format_catalog_items(meta.get('core_outputs', ()))
        xai = ClusteringGUI._format_catalog_items(meta.get('interpretability', ()))
        return (
            f'Model type: {meta.get("model_type", "—")}\n'
            f'Libraries: {libs or "—"}\n\n'
            f'Measurable metrics (Final_Results.csv):\n{metrics}\n\n'
            f'Core outputs:\n{outputs}\n\n'
            f'Interpretability:\n{xai}'
        )

    def _format_search_values_block(self, model_name: str) -> str:
        """List live QuadML search space and search policy."""
        grid = self._models.model_only_grid(model_name)
        is_count_model = model_name in GLOBAL_CLUSTER_COUNT_MODELS
        global_cfg = normalize_global_cluster_count_config(
            self.get_global_cluster_count_config(), self._current_n_samples(),
        )
        cluster_summary = (
            format_global_cluster_count_summary(global_cfg) if is_count_model else ''
        )
        fixed_count = (
            global_cfg['fixed_value']
            if is_count_model and global_cfg['mode'] == CLUSTER_COUNT_MODE_FIXED
            else None
        )
        if not grid:
            lines = [
                'Search values (QuadML):',
                '• No hyperparameter grid (descriptive / non-searchable model).',
            ]
            if cluster_summary:
                lines.append(f'• {cluster_summary}')
            return '\n'.join(lines)
        lines = ['Search values (QuadML):']
        if cluster_summary:
            lines.append(f'• {cluster_summary}')
        for key, values in grid.items():
            short = key.replace('clustering_model__', '')
            if fixed_count is not None and key == cluster_count_grid_param(model_name):
                pretty = str(fixed_count)
            else:
                pretty = ', '.join(str(v) for v in values)
            lines.append(f'• {short}: {pretty}')
        combos = count_param_grid_combinations(grid)
        lines.append(f'• Discrete grid combos: {combos}')

        dist_space = self._models.get_param_distributions(model_name)
        if dist_space:
            lines.append('')
            lines.append('Continuous parameters (sampled per grid point):')
            for key, pretty in summarize_param_distributions(dist_space).items():
                short = key.replace('clustering_model__', '')
                if fixed_count is not None and key == cluster_count_grid_param(model_name):
                    pretty = str(fixed_count)
                lines.append(f'• {short}: {pretty}')

        lines.append('')
        lines.append('Search policy:')
        lines.append(
            '• Every discrete combination above is tried; any continuous parameter '
            'is sampled per combination instead of listed as a fixed grid.'
        )
        lines.append(
            '• Search Budget (Fast / Balanced / Thorough) scales discrete grid '
            'richness and how many continuous samples are drawn, under a total '
            'per-model fit budget.'
        )
        lines.append(
            '• Each grid includes typical library defaults, so at Balanced and Thorough the default '
            'setting is a candidate; Fast keeps only the first and last value of each list.'
        )
        return '\n'.join(lines)

    def get_clustering_method_description(self, model_name: str) -> str:
        descriptions = {
            'K-Means': (
                'Overview\n'
                'K-Means is a centroid-based partitioning algorithm that divides the dataset '
                'into K disjoint clusters by minimizing within-cluster variance. It is one of the '
                'most widely used clustering methods because it is fast, scalable, and works well '
                'when clusters are roughly spherical and of similar size.\n\n'
                'How it works\n'
                'The algorithm alternates between two steps:\n'
                '  1. Assignment — each point is assigned to the nearest centroid (usually '
                'Euclidean distance).\n'
                '  2. Update — each centroid is moved to the mean of its assigned points.\n'
                'This repeats until assignments stop changing or a maximum iteration count is '
                'reached. The result is K cluster centroids and a label for every row.\n\n'
                'You must specify K (number of clusters) in advance — there is no automatic '
                'discovery of the “right” number of groups without trying several values.\n\n'
                'Data required\n'
                '  • Numeric feature columns (after imputation, scaling, and optional reduction)\n'
                '  • No target/label column — clustering is fully unsupervised\n'
                'Distance-based methods are sensitive to feature scale; scaling (e.g. Standard '
                'Scaler) is strongly recommended.\n\n'
                'In this pipeline\n'
                'K-Means participates in the full imputation × scaling × feature-selection × '
                'model search. Grid/Random Search tunes n_clusters (2–10), init (k-means++ or '
                'random), with 10 restarts (n_init=10) and max_iter 300. Candidates are compared by '
                'the mean rank of Silhouette, Calinski–Harabasz and Davies–Bouldin (ties: Silhouette). '
                'Outputs per combination: cluster labels (assignments CSV), '
                'cluster profiles (per-cluster feature means), and transformed features CSV. '
                'Diagnostic charts (PCA/t-SNE, elbow, silhouette, cluster sizes, etc.) are '
                'generated in the Visualization section from those CSVs.\n\n'
                'Interpretability\n'
                '  • Cluster centroids show the “typical” feature profile of each group\n'
                '  • Cluster profiles CSV compares each cluster’s mean features to the global average\n'
                '  • Visualizations (PCA, heatmaps, parallel coordinates) help name segments\n\n'
                'Advantages\n'
                '  • Very fast and scales well to large tabular datasets\n'
                '  • Simple to explain: each cluster has a center (mean profile)\n'
                '  • Good baseline for customer/patient/sample segmentation\n'
                '  • Works reliably when clusters are compact and ball-shaped\n\n'
                'Limitations\n'
                '  • Requires K to be chosen (use elbow plot in Visualization step)\n'
                '  • Assumes roughly spherical clusters of similar variance\n'
                '  • Sensitive to outliers and initial centroid placement (mitigated by k-means++ '
                'and multiple n_init restarts)\n'
                '  • Poor on elongated, nested, or irregularly shaped clusters (try DBSCAN or '
                'Spectral Clustering instead)'
            ),
            'Agglomerative Clustering': (
                'Overview\n'
                'Agglomerative (hierarchical) clustering builds a tree of nested clusters by '
                'repeatedly merging the two closest groups, starting from each point as its own '
                'cluster. It is useful when you want a structured view of how groups relate at '
                'different levels of granularity — for example, broad segments that subdivide '
                'into finer sub-segments.\n\n'
                'How it works\n'
                'Bottom-up (agglomerative) procedure:\n'
                '  1. Begin with N clusters (one per row).\n'
                '  2. Merge the pair with smallest inter-cluster distance.\n'
                '  3. Repeat until one cluster remains (full dendrogram).\n'
                'For prediction, you cut the tree at a chosen height to obtain exactly K clusters '
                '(n_clusters parameter).\n\n'
                'Linkage controls how distance between groups is defined:\n'
                '  • ward — minimizes variance increase (default; requires Euclidean distance)\n'
                '  • complete — maximum distance between any two points in the groups\n'
                '  • average — mean distance between all pairs across groups\n\n'
                'Data required\n'
                '  • Numeric features after preprocessing\n'
                '  • No label column\n'
                'Scaling is important because linkage distances depend on feature magnitudes.\n\n'
                'In this pipeline\n'
                'Agglomerative Clustering enters the full combinatorial search. Hyperparameters '
                'tuned: n_clusters (2–10) and linkage (ward, complete, average). Ranking uses '
                'Silhouette, Calinski–Harabasz, and Davies–Bouldin internal metrics. Exports '
                'match other models (assignments, profiles, transformed features CSVs). '
                'Diagnostic plots are opened in Visualization. An optional dendrogram '
                'can help choose K visually, though the search already tries several K values.\n\n'
                'Interpretability\n'
                '  • Hierarchical structure reveals nested relationships between segments\n'
                '  • Cluster profiles summarize distinguishing features per group\n'
                '  • Dendrogram (when plotted) shows merge order and suggested cut heights\n\n'
                'Advantages\n'
                '  • No random initialization — deterministic given fixed data order\n'
                '  • Produces a full hierarchy, not just one flat partition\n'
                '  • Ward linkage often works well on compact, variance-based clusters\n'
                '  • Does not assume clusters are spherical like K-Means\n\n'
                'Limitations\n'
                '  • O(N²) memory/time for large N — slow on very big datasets\n'
                '  • Once a merge happens it cannot be undone (greedy)\n'
                '  • Still requires choosing K (or cutting the dendrogram)\n'
                '  • Sensitive to noise and outliers affecting linkage distances'
            ),
            'DBSCAN': (
                'Overview\n'
                'DBSCAN (Density-Based Spatial Clustering of Applications with Noise) groups '
                'points that lie close together in high-density regions and labels sparse points '
                'as noise (cluster label −1). Unlike K-Means, it does not require specifying '
                'the number of clusters in advance and can find arbitrarily shaped groups.\n\n'
                'How it works\n'
                'Two key parameters:\n'
                '  • eps (ε) — neighborhood radius: how close points must be to be considered '
                'neighbors\n'
                '  • min_samples — minimum neighbors within ε for a point to be a “core” point\n\n'
                'Point types:\n'
                '  • Core — at least min_samples neighbors within ε\n'
                '  • Border — within ε of a core point but not core itself\n'
                '  • Noise — neither core nor border (label = −1)\n\n'
                'Clusters grow by connecting core points that are mutually reachable through a '
                'chain of ε-neighbors. Border points attach to a nearby core cluster; noise stays '
                'unassigned.\n\n'
                'Choosing eps is critical. Too small → many tiny clusters and much noise. Too large '
                '→ everything merges into one cluster. Use the k-distance graph (available in '
                'the Visualization step) to find an “elbow” in sorted distances to the k-th '
                'nearest neighbor.\n\n'
                'Data required\n'
                '  • Numeric features (scaled strongly recommended — ε is in feature units)\n'
                '  • No label column\n'
                'Works best when clusters are separated by lower-density gaps.\n\n'
                'In this pipeline\n'
                'DBSCAN is searched over eps (0.3, 0.5, 0.7, 1.0) and min_samples (5, 10) '
                'combined with imputation, scaling, and feature-selection pipelines. Silhouette '
                'is computed on non-noise points only; the pipeline also reports number of '
                'clusters and noise fraction. If all points become noise or only one cluster '
                'forms, internal metrics may be NaN and that combination ranks poorly.\n\n'
                'Interpretability\n'
                '  • Noise rows are explicitly flagged — useful for outlier detection\n'
                '  • Cluster profiles describe dense segments; compare noise profile separately\n'
                '  • k-distance and PCA plots help validate ε choice\n\n'
                'Advantages\n'
                '  • Discovers number of clusters automatically\n'
                '  • Finds non-spherical and irregular cluster shapes\n'
                '  • Robust identification of outliers as noise\n'
                '  • Only two main parameters (eps, min_samples)\n\n'
                'Limitations\n'
                '  • Very sensitive to eps and feature scaling\n'
                '  • Struggles when clusters have very different densities\n'
                '  • Border points may be assigned arbitrarily between adjacent clusters\n'
                '  • Silhouette and other metrics exclude noise — compare noise fraction too\n'
                '  • High-dimensional data can make distance less meaningful (“curse of dimensionality”)'
            ),
            'OPTICS': (
                'Overview\n'
                'OPTICS (Ordering Points To Identify the Clustering Structure) is a density-based '
                'algorithm related to DBSCAN, but better suited when clusters have different '
                'densities. Instead of fixing a single global eps threshold, OPTICS builds an '
                'ordering and reachability structure from which clusters are extracted.\n\n'
                'How it works\n'
                '  1. Visits points and records reachability distances based on local density.\n'
                '  2. Produces an ordering that reveals dense regions and boundaries.\n'
                '  3. Extracts clusters using a method such as xi (default here).\n\n'
                'Key parameters in this pipeline:\n'
                '  • min_samples — neighborhood size for core density\n'
                '  • xi — steepness threshold for extracting clusters from reachability structure\n'
                '  • min_cluster_size — minimum relative cluster size\n\n'
                'Data required\n'
                '  • Numeric features (scaling recommended)\n'
                '  • No target/label column\n\n'
                'In this pipeline\n'
                'OPTICS is searched with a production-safe grid: min_samples (10, 20), '
                'xi (0.05, 0.1), min_cluster_size (0.1, 0.15, 0.2), metric (euclidean), and '
                'cluster_method (xi). Larger min_samples / min_cluster_size values reduce '
                'micro-cluster fragmentation. It is evaluated with the same internal metrics '
                'as other models, with silhouette computed on non-noise points only.\n\n'
                'Advantages\n'
                '  • Handles variable-density clusters better than DBSCAN\n'
                '  • Finds noise/outliers explicitly (label −1)\n'
                '  • No need to lock to one global eps value\n\n'
                'Limitations\n'
                '  • Heavier than DBSCAN/K-Means on large datasets\n'
                '  • Parameter interactions (min_samples, xi, min_cluster_size) still matter\n'
                '  • Internal metrics can be NaN for all-noise or single-cluster outcomes'
            ),
            'Gaussian Mixture Model': (
                'Overview\n'
                'A Gaussian Mixture Model (GMM) assumes the data were generated from a mixture of '
                'several Gaussian (normal) distributions. Each cluster is a component with its '
                'own mean and covariance; every row receives a soft probability of belonging to '
                'each component, not just a hard label.\n\n'
                'How it works\n'
                'The model estimates:\n'
                '  • Mixing weights — relative size of each component\n'
                '  • Means — center of each Gaussian in feature space\n'
                '  • Covariances — shape and orientation of each cluster\n\n'
                'Training uses Expectation–Maximization (EM): alternate between assigning '
                'responsibilities (E-step) and updating parameters (M-step) until convergence.\n\n'
                'covariance_type controls flexibility:\n'
                '  • full — each component has its own full covariance matrix (most flexible)\n'
                '  • tied — all components share one covariance matrix\n'
                '  • diag — axis-aligned ellipses (independent feature variances)\n'
                '  • spherical — shared spherical covariance per component (single variance)\n\n'
                'Data required\n'
                '  • Numeric features after preprocessing\n'
                '  • No label column\n'
                'Scaling helps when feature ranges differ widely.\n\n'
                'In this pipeline\n'
                'GMM is searched over n_components (2–10) and covariance_type (full, tied, diag, spherical). '
                'Hard cluster labels come from the highest-probability component. Internal metrics '
                '(Silhouette, Calinski–Harabasz, Davies–Bouldin, Dunn) use these hard assignments. '
                'BIC, AIC, and Log-Likelihood are also written from the fitted mixture for '
                'likelihood-based comparison; ranking still uses Silhouette as the primary score. '
                'Outputs include assignments, profiles, '
                'and standard clustering plots.\n\n'
                'Interpretability\n'
                '  • Soft assignments show uncertainty (e.g. “60% cluster A, 40% cluster B”)\n'
                '  • Component means act like probabilistic centroids\n'
                '  • Useful when patient/customer segments overlap rather than separate cleanly\n\n'
                'Advantages\n'
                '  • Probabilistic membership — captures overlap between segments\n'
                '  • Flexible elliptical clusters (with full covariance)\n'
                '  • Well-founded statistical framework (likelihood, BIC/AIC)\n'
                '  • Can approximate complex densities with enough components\n\n'
                'Limitations\n'
                '  • Assumes (mixture of) Gaussian structure — may miss sharp non-linear boundaries\n'
                '  • EM can converge to local optima — random_state fixes reproducibility\n'
                '  • More parameters than K-Means — needs sufficient sample size per component\n'
                '  • full covariance is costly in high dimensions (many parameters to estimate)'
            ),
            'Spectral Clustering': (
                'Overview\n'
                'Spectral clustering uses the eigenvectors of a similarity (affinity) matrix '
                'between points to find clusters — especially effective when groups are '
                'non-convex, intertwined, or lie on manifolds that K-Means cannot separate. '
                'It converts a clustering problem into a graph partitioning problem.\n\n'
                'How it works\n'
                '  1. Build an affinity matrix — how similar each pair of points is (e.g. RBF '
                'kernel or k-nearest-neighbor graph).\n'
                '  2. Compute the first K eigenvectors of the graph Laplacian.\n'
                '  3. Embed points into K-dimensional spectral space and run K-Means on that '
                'embedding to obtain final labels.\n\n'
                'affinity options in this pipeline:\n'
                '  • rbf — Gaussian similarity; points close in feature space link strongly\n'
                '  • nearest_neighbors — sparser graph; connects each point to its k nearest '
                'neighbors\n\n'
                'You still specify n_clusters (K), but the spectral embedding helps separate '
                'structures that are not linearly separable in the original feature space.\n\n'
                'Data required\n'
                '  • Numeric features (scaling recommended)\n'
                '  • No label column\n'
                'Works on moderate sample sizes; affinity matrix cost grows with N.\n\n'
                'In this pipeline\n'
                'Spectral Clustering is searched over n_clusters (2–10) and affinity (rbf, '
                'nearest_neighbors). Combined with preprocessing pipelines; candidates are compared by '
                'the mean rank of Silhouette, Calinski–Harabasz and Davies–Bouldin. Useful when PCA scatter plots show '
                'curved or ring-shaped groups that K-Means mislabels.\n\n'
                'Interpretability\n'
                '  • Harder to interpret than centroid models — clusters are graph-based\n'
                '  • Cluster profiles and 2D projections (PCA/t-SNE) remain the main tools\n'
                '  • Best explained visually rather than by a single “center” per group\n\n'
                'Advantages\n'
                '  • Handles non-convex and connected structures K-Means misses\n'
                '  • Theoretically grounded graph partitioning view\n'
                '  • Only needs K, not eps like DBSCAN\n'
                '  • Complements density-based and centroid methods in model comparison\n\n'
                'Limitations\n'
                '  • Computationally heavier than K-Means (eigen-decomposition)\n'
                '  • Still requires choosing K\n'
                '  • Sensitive to affinity parameters and scaling\n'
                '  • Less stable on very large N or very high-dimensional sparse data\n'
                '  • Results can vary with random_state in the embedding step'
            ),
            'Genie': (
                'Overview\n'
                'Genie is a fast, robust hierarchical clustering algorithm based on Euclidean '
                'minimal spanning trees. Like classic agglomerative methods it merges nearest '
                'clusters, but it also applies a Gini-based size correction so tiny clusters are '
                'not left behind while one large cluster absorbs everything.\n\n'
                'How it works\n'
                '  1. Start with each point as its own cluster.\n'
                '  2. Merge closest clusters (MST / single-linkage style).\n'
                '  3. When cluster sizes become too unequal (Gini index above gini_threshold), '
                'prefer merging the smallest cluster with its nearest neighbor.\n'
                '  4. Cut the hierarchy at n_clusters to obtain a flat partition.\n\n'
                'Key parameters:\n'
                '  • n_clusters — number of final clusters (K)\n'
                '  • gini_threshold — imbalance tolerance in [0, 1]; lower = stronger '
                'size balancing; 1.0 disables the Genie correction (closer to single linkage)\n\n'
                'Data required\n'
                '  • Numeric features after imputation / scaling / feature selection\n'
                '  • No label column\n'
                'Distance-based: scaling is important.\n\n'
                'In this pipeline\n'
                'Genie is searched over n_clusters (2–10) and gini_threshold '
                '(0.1, 0.3, 0.5, 0.7). The package default gini_threshold=0.3 is included.\n\n'
                'It participates in the same imputation × scaling × feature-selection '
                'combinatorial search as other algorithms. Candidates are compared by '
                'the mean rank of Silhouette, Calinski–Harabasz and Davies–Bouldin; exports assignments, profiles, and Visualization plots.\n\n'
                'Requires the genieclust package (pip install genieclust).\n\n'
                'Interpretability\n'
                '  • Flat labels cut from a hierarchy — stable nested partitions as K grows\n'
                '  • Cluster profiles summarize mean feature patterns per group\n'
                '  • Often stronger than average/complete/Ward linkage on imbalanced sizes\n\n'
                'Advantages\n'
                '  • Fast on large N via MST / quitefastmst\n'
                '  • Robust to cluster-size imbalance\n'
                '  • Competitive with K-Means / BIRCH / classic linkages on many benchmarks\n'
                '  • Only needs K and one interpretable threshold\n\n'
                'Limitations\n'
                '  • Still requires choosing K\n'
                '  • Sensitive to scaling and feature engineering (distance-based)\n'
                '  • Extra dependency (genieclust) beyond scikit-learn\n'
                '  • Transductive in this pipeline (labels from the fitted sample)'
            ),
            'Birch': (
                'Overview\n'
                'BIRCH (Balanced Iterative Reducing and Clustering using Hierarchies) is a '
                'memory-efficient clustering algorithm designed for large datasets. It '
                'summarizes data incrementally in a CF-tree (Clustering Feature tree) and can '
                'optionally refine clusters with a final pass (e.g. global K-Means on subcluster '
                'centroids).\n\n'
                'How it works\n'
                '  1. Scan data once (or in mini-batches) and build a compact CF-tree summary.\n'
                '  2. Each tree node stores sufficient statistics (count, linear sum, squared '
                'sum) for subclusters — not every raw point.\n'
                '  3. If n_clusters is set, a final clustering step assigns global cluster labels '
                'from subcluster centroids; if None, subclusters become final labels.\n\n'
                'Key parameters:\n'
                '  • threshold — radius limit for new subclusters (smaller → more, finer '
                'subclusters)\n'
                '  • n_clusters — optional final number of global clusters (None uses tree leaves)\n\n'
                'Data required\n'
                '  • Numeric features after preprocessing\n'
                '  • No label column\n'
                'Particularly suited to large tabular datasets where full hierarchical or '
                'spectral methods are too slow.\n\n'
                'In this pipeline\n'
                'Birch is searched over threshold (0.5, 1.0) and n_clusters (3–10). '
                'The scikit-learn default is 3; setting n_clusters=None is omitted because '
                'it skips final clustering and can return thousands of CF subclusters.\n\n'
                'It participates in the same imputation × scaling × feature-selection combinatorial '
                'search as other algorithms. Candidates are compared by the mean rank of Silhouette, Calinski–Harabasz and Davies–Bouldin; exports '
                'assignments, profiles, and visualization plots.\n\n'
                'Interpretability\n'
                '  • Global clusters summarize many fine subclusters — good for high-level segments\n'
                '  • Cluster profiles show mean feature patterns per final group\n'
                '  • CF-tree structure is mainly for efficiency, not end-user interpretation\n\n'
                'Advantages\n'
                '  • Single-pass, low memory — scales to larger N than agglomerative clustering\n'
                '  • Fast baseline when K-Means on full data is too slow\n'
                '  • Can discover many micro-clusters then merge to K global groups\n'
                '  • Works well on streaming or batch-updated data in principle\n\n'
                'Limitations\n'
                '  • Quality depends on threshold and data order for the CF-tree\n'
                '  • Less flexible than DBSCAN for arbitrary shapes and noise\n'
                '  • Final global clustering still assumes roughly K separable groups when '
                'n_clusters is set\n'
                '  • Not ideal for very low-dimensional or tiny datasets where simpler methods suffice'
            ),
        }
        body = descriptions.get(
            model_name,
            f'{model_name}: unsupervised grouping of similar rows in feature space.',
        )
        cluster_help = self._format_cluster_count_options_help(model_name)
        parts = [body]
        if cluster_help:
            parts.append(cluster_help)
        parts.append(self._format_search_values_block(model_name))
        return '\n\n'.join(parts)

    def get_clustering_method_link(self, model_name: str) -> str:
        links = {
            'K-Means': 'https://scikit-learn.org/stable/modules/clustering.html#k-means',
            'Agglomerative Clustering': 'https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering',
            'Genie': 'https://genieclust.gagolewski.com/',
            'DBSCAN': 'https://scikit-learn.org/stable/modules/clustering.html#dbscan',
            'OPTICS': 'https://scikit-learn.org/stable/modules/clustering.html#optics',
            'Gaussian Mixture Model': 'https://scikit-learn.org/stable/modules/mixture.html',
            'Spectral Clustering': 'https://scikit-learn.org/stable/modules/clustering.html#spectral-clustering',
            'Birch': 'https://scikit-learn.org/stable/modules/clustering.html#birch',
        }
        return links.get(model_name, 'https://scikit-learn.org/stable/modules/clustering.html')

    def show_global_cluster_count_info(self) -> None:
        applies_to = ', '.join(GLOBAL_CLUSTER_COUNT_MODELS)
        text = (
            'Number of clusters\n\n'
            f'Applies to: {applies_to}.\n\n'
            'DBSCAN, OPTICS, and HDBSCAN are density-based and choose their own '
            'cluster count from the data, so this control does not affect them.\n\n'
            'Auto: search tries every cluster count in the given range and keeps '
            'the best one by internal validity score (Silhouette Score, or BIC for '
            'Gaussian Mixture Model). Default range: 2 - ceil(sqrt(rows / 2)).\n\n'
            'Fixed: search uses exactly the one cluster count you set, for every '
            'applicable model, instead of searching a range.'
        )
        dialog = QDialog(self.parent)
        dialog.setWindowTitle('Number of Clusters')
        dialog.setModal(False)
        dialog.setFixedSize(480, 360)
        layout = QVBoxLayout(dialog)
        box = QTextEdit()
        box.setReadOnly(True)
        box.setFont(QFont('Arial', 9))
        box.setPlainText(text)
        layout.addWidget(box)
        ok_btn = QPushButton('OK')
        ok_btn.clicked.connect(dialog.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)
        dialog.show()

    def show_clustering_method_info(self, model_name):
        description = self.get_clustering_method_description(model_name)
        link = self.get_clustering_method_link(model_name)
        meta = self._models.get_model_metadata(model_name)
        matrix_block = self._format_matrix_info(model_name, meta)

        dialog = QDialog(self.parent)
        dialog.setWindowTitle(f'Clustering Method: {model_name}')
        dialog.setModal(False)
        dialog.setFixedSize(640, 580)
        layout = QVBoxLayout(dialog)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setAlignment(Qt.AlignLeft)
        text.setFont(QFont('Arial', 9))
        text.setObjectName('InfoDialogText')
        text.setPlainText(f'{model_name}\n\n{matrix_block}\n\n{description}')
        layout.addWidget(text)

        link_layout = QHBoxLayout()
        link_label = QLabel('For more Information:')
        link_label.setFont(QFont('Arial', 10))
        link_layout.addWidget(link_label)

        link_button = QPushButton('link')
        link_button.setStyleSheet("""
            QPushButton {
                color: #0066cc;
                text-decoration: underline;
                border: none;
                background: transparent;
                font-size: 20px;
            }
            QPushButton:hover {
                color: #003366;
            }
        """)
        link_button.setCursor(Qt.PointingHandCursor)
        link_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(link)))
        link_layout.addWidget(link_button)
        link_layout.addStretch()
        layout.addLayout(link_layout)

        ok_btn = QPushButton('OK')
        ok_btn.clicked.connect(dialog.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)
        dialog.show()

    def update_for_mode(self):
        """No-op hook for mode switching parity with other GUIs."""
        return
