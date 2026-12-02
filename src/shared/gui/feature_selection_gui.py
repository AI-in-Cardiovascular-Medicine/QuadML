# -*- coding: utf-8 -*-
"""
PyQt5 widget for choosing feature-selection methods and their hyperparameters.

``FeatureSelectionGUI`` shows a decision guide, one card per method, Select All
and an SFS/SBS runtime warning; methods depend on the analysis mode. Survival
keeps only its allowed methods; other modes add a Dimensionality Reduction page
after Feature Selection (LDA only in Classification). In Clustering, Laplacian
Score with a non-None DR is skipped at search time; the GUI forces DR to None
only when Laplacian Score is the sole FS choice.
"""
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QScrollArea, QGroupBox, QPushButton, 
                             QFormLayout, QComboBox, QSpinBox, 
                             QDoubleSpinBox, QLineEdit, QTextEdit, QDialog, 
                             QLabel, QSizePolicy, QStackedWidget, QRadioButton,
                             QButtonGroup)
from shared.app.mac_modifications import (
    detach_from_layout,
    park_widget,
    prepare_park_holder,
    set_visible_when_parented,
    show_when_parented,
)
from shared.gui.gui_theme import ToggleSwitch, create_info_button, reparent_widget
from shared.gui.select_all_toggle import (
    apply_select_all_toggle,
    create_select_all_bar,
    sync_select_all_button,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QDesktopServices, QFontMetrics
from PyQt5.QtCore import QUrl
from shared.pipeline.feature_selector import (
    FEATURE_COUNT_DEFAULT,
    FEATURE_COUNT_PARAM_KEY,
    FEATURE_SELECTION_METHOD_NONE,
    FEATURE_SELECTION_PARAM_GRIDS,
    PCA_N_COMPONENTS_MODE_COUNT,
    PCA_N_COMPONENTS_MODE_VARIANCE,
    PCA_DEFAULT_VARIANCE_RETAINED,
    SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS,
    get_default_params_for_method,
    merge_feature_selection_params,
    normalize_pca_n_components_mode,
    parse_feature_count_value,
    parse_pca_variance_value,
    resolve_pca_n_components_from_params,
    survival_feature_selection_display_name,
)
from shared.results.abbreviations import format_gui_method_label
from shared.data.sample_id import NO_ID_COLUMN_OPTION
from typing import Dict, Sequence, Tuple

try:
    from clustering.clustering_config import (
        CLUSTERING_DIM_REDUCTION_METHODS,
        CLUSTERING_ONLY_DIM_REDUCTION_METHODS,
        CLUSTERING_EXCLUDED_FEATURE_SELECTION_METHODS,
        CLUSTERING_FEATURE_SELECTION_METHODS,
        CLUSTERING_GENERAL_FEATURE_METHODS,
        CLUSTERING_ONLY_FEATURE_SELECTION_METHODS,
        CLUSTERING_SPECIALIZED_FEATURE_METHODS,
        CLUSTERING_SPECIALIZED_FS_TITLE_SUFFIX,
        FEATURE_PIPELINE_METHOD_NONE,
        is_laplacian_feature_selection,
    )
except ImportError:
    try:
        from clustering_config import (
            CLUSTERING_DIM_REDUCTION_METHODS,
            CLUSTERING_ONLY_DIM_REDUCTION_METHODS,
            CLUSTERING_EXCLUDED_FEATURE_SELECTION_METHODS,
            CLUSTERING_FEATURE_SELECTION_METHODS,
            CLUSTERING_GENERAL_FEATURE_METHODS,
            CLUSTERING_ONLY_FEATURE_SELECTION_METHODS,
            CLUSTERING_SPECIALIZED_FEATURE_METHODS,
            CLUSTERING_SPECIALIZED_FS_TITLE_SUFFIX,
            FEATURE_PIPELINE_METHOD_NONE,
            is_laplacian_feature_selection,
        )
    except ImportError:
        CLUSTERING_EXCLUDED_FEATURE_SELECTION_METHODS = frozenset({
            'Linear Discriminant Analysis',
            'Select K Best',
            'Recursive Feature Elimination',
            'Select Percentile',
            'Select from Model',
            'Boruta',
            'Mutual Information',
            'Lasso',
            'Sequential Forward Selection',
            'Sequential Backward Selection',
            'Tree Based Feature Selection',
        })
        CLUSTERING_GENERAL_FEATURE_METHODS = (
            FEATURE_SELECTION_METHOD_NONE,
            'Variance Threshold',
            'Correlation Thresholding',
            'Feature Agglomeration',
        )
        CLUSTERING_SPECIALIZED_FEATURE_METHODS = ('Laplacian Score',)
        CLUSTERING_SPECIALIZED_FS_TITLE_SUFFIX = {
            'Laplacian Score': 'Specific for DBSCAN / OPTICS / Spectral',
        }
        CLUSTERING_ONLY_FEATURE_SELECTION_METHODS = frozenset({
            'Correlation Thresholding',
            'Feature Agglomeration',
            'Laplacian Score',
        })
        CLUSTERING_FEATURE_SELECTION_METHODS = CLUSTERING_GENERAL_FEATURE_METHODS + (
            'Laplacian Score',
        )
        CLUSTERING_DIM_REDUCTION_METHODS = (
            FEATURE_SELECTION_METHOD_NONE,
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Kernel Principal Component Analysis',
        )
        CLUSTERING_ONLY_DIM_REDUCTION_METHODS = frozenset({
            'Kernel Principal Component Analysis',
        })
        FEATURE_PIPELINE_METHOD_NONE = FEATURE_SELECTION_METHOD_NONE

        def is_laplacian_feature_selection(method):
            return str(method or '').strip() == 'Laplacian Score'

try:
    from regression.regression_config import (
        REGRESSION_FEATURE_SELECTION_METHODS as _REGRESSION_FEATURE_SELECTION_METHODS,
    )
except ImportError:
    try:
        from regression_config import (
            REGRESSION_FEATURE_SELECTION_METHODS as _REGRESSION_FEATURE_SELECTION_METHODS,
        )
    except ImportError:
        _REGRESSION_FEATURE_SELECTION_METHODS = (
            FEATURE_SELECTION_METHOD_NONE,
            'Select K Best',
            'Recursive Feature Elimination',
            'Select Percentile',
            'Select from Model',
            'Boruta',
            'Mutual Information',
            'Lasso',
            'Variance Threshold',
            'Sequential Forward Selection',
            'Sequential Backward Selection',
            'Tree Based Feature Selection',
        )

REGRESSION_FEATURE_SELECTION_METHODS = _REGRESSION_FEATURE_SELECTION_METHODS

try:
    from classification.classification_config import (
        CLASSIFICATION_DIM_REDUCTION_METHODS,
        CLASSIFICATION_FEATURE_SELECTION_METHODS,
    )
except ImportError:
    try:
        from classification_config import (
            CLASSIFICATION_DIM_REDUCTION_METHODS,
            CLASSIFICATION_FEATURE_SELECTION_METHODS,
        )
    except ImportError:
        CLASSIFICATION_FEATURE_SELECTION_METHODS = REGRESSION_FEATURE_SELECTION_METHODS
        CLASSIFICATION_DIM_REDUCTION_METHODS = (
            FEATURE_SELECTION_METHOD_NONE,
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Kernel Principal Component Analysis',
            'Linear Discriminant Analysis',
        )

SEQUENTIAL_FS_DR_MODES = ('clustering', 'regression', 'classification', 'survival')

_CLUSTERING_DR_METHOD_NAMES = (
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
)

REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS = frozenset({
    'Linear Discriminant Analysis',
})

# Derived from the single allowlist in FeatureSelector (avoid drift).
SURVIVAL_EXCLUDED_FEATURE_SELECTION_METHODS = frozenset(
    method for method in FEATURE_SELECTION_PARAM_GRIDS.keys()
    if method not in SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
)


FEATURE_METHOD_SUMMARIES = {
    'None': 'Keep every feature after imputation and scaling (no reduction).',
    'Select K Best': 'Selects the top k features by univariate statistical score.',
    'Recursive Feature Elimination': 'Recursively removes the weakest features using a model.',
    'Select Percentile': 'Keeps features above a score percentile threshold.',
    'Select from Model': 'Selects features from model importance or coefficients.',
    'Boruta': 'All-relevant selection using shadow feature comparisons.',
    'Principal Component Analysis': 'Projects data onto orthogonal principal components.',
    'Independent Component Analysis': 'Separates mixed signals into independent components.',
    'Kernel Principal Component Analysis': (
        'Non-linear PCA via kernels (rbf/poly/sigmoid/cosine); '
        'Classification, Clustering, and Regression DR.'
    ),
    'Linear Discriminant Analysis': 'Supervised reduction that maximizes class separation.',
    'Mutual Information': 'Ranks features by mutual information with the target.',
    'Lasso': 'L1 regularization drives weak feature coefficients to zero.',
    'Variance Threshold': 'Removes near-constant features (variance ≤ 0.01); fast unsupervised clean-up.',
    'Correlation Thresholding': 'Drops one feature from highly collinear pairs; usable with all clustering models.',
    'Feature Agglomeration': 'Merges similar features into fewer groups; usable with all clustering models.',
    'Laplacian Score': 'Keeps locality-preserving features — Specific for DBSCAN / OPTICS / Spectral.',
    'Sequential Forward Selection': (
        'Greedy forward search — can be very slow on wide data (linear estimator, cv=2).'
    ),
    'Sequential Backward Selection': (
        'Greedy backward search — can be very slow on wide data (linear estimator, cv=2).'
    ),
    'Tree Based Feature Selection': (
        'Tree importance selection (fast RF: 50 trees, depth≤10, 50% samples).'
    ),
}

SURVIVAL_METHOD_SUMMARIES = {
    'None': 'Keep every feature after imputation and scaling (no reduction).',
    'Select K Best': 'Univariate CoxPH scoring (Harrell C-index) to rank features.',
    'Recursive Feature Elimination': 'CoxPH recursive elimination ranked by coefficient magnitude (not C-index).',
    'Lasso': 'Cox-LASSO (Coxnet L1 path); alpha via event-stratified CV when possible.',
    'Sequential Forward Selection': (
        'Greedy forward search with CoxPH + C-index (slow on small cohorts).'
    ),
    'Sequential Backward Selection': (
        'Greedy backward pruning with CoxPH + C-index (slow on small cohorts).'
    ),
}

SLOW_SEQUENTIAL_FS_METHODS = frozenset({
    'Sequential Forward Selection',
    'Sequential Backward Selection',
})

# 2-column Classification/Regression grid: SFS | SBS, then TreeFS | VarThr.
# VarThr fills the cell beside TreeFS so adding ``None`` does not leave a hole.
FEATURE_SELECTION_GRID_TAIL = (
    'Sequential Forward Selection',
    'Sequential Backward Selection',
    'Tree Based Feature Selection',
    'Variance Threshold',
)


def classification_regression_feature_methods(methods: Sequence[str]) -> list:
    """FS methods shown in the Classification/Regression 2-column grid.

    Clustering-only methods are omitted so they do not leave hidden-cell gaps.
    """
    return [
        method for method in methods
        if method not in CLUSTERING_ONLY_FEATURE_SELECTION_METHODS
    ]


def compute_feature_selection_grid_positions(
    methods: Sequence[str],
) -> Dict[str, Tuple[int, int]]:
    """Row/column slots for the Classification/Regression 2-column FS grid."""
    grid_methods = classification_regression_feature_methods(methods)
    method_set = set(grid_methods)
    tail_set = set(FEATURE_SELECTION_GRID_TAIL)
    main_methods = [m for m in grid_methods if m not in tail_set]
    tail_methods = [m for m in FEATURE_SELECTION_GRID_TAIL if m in method_set]

    positions: Dict[str, Tuple[int, int]] = {}
    idx = 0
    for method in main_methods:
        positions[method] = (idx // 2, idx % 2)
        idx += 1

    # Keep SFS|SBS on a full row even if main methods left a half-filled row.
    if idx % 2 != 0:
        idx += 1
    base_row = idx // 2
    tail_slots = (
        (base_row, 0),
        (base_row, 1),
        (base_row + 1, 0),
        (base_row + 1, 1),
    )
    for method, slot in zip(tail_methods, tail_slots):
        positions[method] = slot
    return positions

FEATURE_PARAM_DISPLAY_LABELS = {
    'n_components': 'Num of Components',
    'k': 'K',
    'percentile': 'Percentile',
    'max_features': 'Max Features',
    'n_features_to_select': 'Num of Features',
    'n_clusters': 'Num of Clusters',
    'threshold': 'Threshold',
    'kernel': 'Kernel',
}


def format_feature_param_label(param_name: str) -> str:
    """User-facing label for a feature-selection hyperparameter."""
    display = FEATURE_PARAM_DISPLAY_LABELS.get(param_name, param_name)
    return f'{display}:'


def _compute_feature_row_column_widths():
    """Pixel widths for method-name and param-label columns.

    Shared by all cards so labels and spin boxes align. Longest method name and
    param label (FEATURE_SELECTION_PARAM_GRIDS) via QFontMetrics, plus padding.
    Returns (method_col_width, param_label_col_width).
    """
    method_font = QFont('Arial', 10, QFont.Bold)
    label_font = QFont()
    label_font.setPointSize(11)
    label_font.setBold(True)
    mfm = QFontMetrics(method_font)
    lfm = QFontMetrics(label_font)
    methods = list(FEATURE_SELECTION_PARAM_GRIDS.keys())
    method_w = max((mfm.horizontalAdvance(m) for m in methods), default=160) + 20
    param_labels = [
        format_feature_param_label(param_name)
        for grid in FEATURE_SELECTION_PARAM_GRIDS.values()
        for param_name in grid
    ]
    label_w = max((lfm.horizontalAdvance(text) for text in param_labels), default=120) + 12
    return method_w, label_w


_FEATURE_METHOD_COL_WIDTH = None
_FEATURE_PARAM_LABEL_COL_WIDTH = None
# Safe fallbacks if metrics run before QApplication exists
_FEATURE_METHOD_COL_WIDTH_FALLBACK = 220
_FEATURE_PARAM_LABEL_COL_WIDTH_FALLBACK = 188


def _feature_row_column_widths():
    """Lazy column widths (QFontMetrics requires a running QApplication).

    The widget is not visible until main_window.update_for_mode() shows it, so
    we can't measure the fonts until the application is running. The first call
    to this function creates a QApplication if needed, then caches the results.
    Subsequent calls return the cached values.
    """
    global _FEATURE_METHOD_COL_WIDTH, _FEATURE_PARAM_LABEL_COL_WIDTH
    if _FEATURE_METHOD_COL_WIDTH is None or _FEATURE_PARAM_LABEL_COL_WIDTH is None:
        from PyQt5.QtWidgets import QApplication
        if QApplication.instance() is not None:
            _FEATURE_METHOD_COL_WIDTH, _FEATURE_PARAM_LABEL_COL_WIDTH = (
                _compute_feature_row_column_widths()
            )
        else:
            _FEATURE_METHOD_COL_WIDTH = _FEATURE_METHOD_COL_WIDTH_FALLBACK
            _FEATURE_PARAM_LABEL_COL_WIDTH = _FEATURE_PARAM_LABEL_COL_WIDTH_FALLBACK
    return _FEATURE_METHOD_COL_WIDTH, _FEATURE_PARAM_LABEL_COL_WIDTH


class FeatureSelectionGUI:
    """Class containing all feature selection-related GUI functions.

    Maintains a dict of feature-method row widgets keyed by method name, and
    a 2-column grid layout for classification and clustering modes. Also hosts
    correlation analysis toggle, decision-guide bar, and select-all button.
    """
    
    def __init__(self, parent_gui):
        """
        Initialize FeatureSelectionGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        self.feature_method_row_widgets = {}
        self.feature_selection_grid = None
        self.feature_selection_grid_host = None
        self.feature_selection_single_host = None
        self.feature_selection_single_layout = None
        self.correlation_analysis_group = None
        self.classification_decision_guide_bar = None
        self.decision_guide_label = None
        self.decision_guide_btn = None
        self._feature_selection_method_order = []
        self._feature_selection_grid_positions = {}
        self.feature_selection_mode_stack = None
        self._fs_card_park = None

    def _inline_param_label(self, param_name):
        """Show a readable hyperparameter label in the feature-selection rows.

        Returns a string like ``K:`` or ``Num of Features:`` for labels from
        FEATURE_SELECTION_PARAM_GRIDS.
        """
        return format_feature_param_label(param_name)

    def _detach_widget_from_layout(self, widget):
        """Hide and remove a widget from its layout without a top-level flash."""
        detach_from_layout(widget)

    def _place_method_card(self, widget, host, layout, *add_args):
        """Reparent a method card onto ``host``/``layout`` while it is hidden."""
        if widget is None:
            return
        reparent_widget(widget, host)
        widget.setMinimumWidth(0)
        widget.setMaximumWidth(16777215)
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        if layout is not None:
            layout.addWidget(widget, *add_args)
            # Any non-zero alignment (e.g. AlignLeft) keeps the card at sizeHint
            # width instead of stretching with the window.
            layout.setAlignment(widget, Qt.Alignment())

    def _park_method_card(self, widget) -> None:
        """Park an unused FS card off-layout so it cannot shrink sibling hosts."""
        park = getattr(self, '_fs_card_park', None)
        park_widget(widget, park)

    def _update_feature_selection_layout_for_mode(self):
        """Show feature methods in one column for clustering and survival; two columns otherwise.

        When switching modes, we need to remove the current methods from their
        layout and add them to the new layout. This function handles the logic
        for both the 2-column grid and the single column layout.
        """
        grid = self.feature_selection_grid
        single = self.feature_selection_single_layout
        grid_host = self.feature_selection_grid_host
        single_host = self.feature_selection_single_host
        if grid is None or single is None or grid_host is None or single_host is None:
            return

        mode = getattr(self.parent, 'current_mode', 'classification')
        is_clustering = mode == 'clustering'
        is_survival = mode == 'survival'
        sections_host = getattr(self, 'clustering_fs_sections_host', None)

        if is_clustering or is_survival:
            if is_clustering:
                excluded = CLUSTERING_EXCLUDED_FEATURE_SELECTION_METHODS
            else:
                excluded = SURVIVAL_EXCLUDED_FEATURE_SELECTION_METHODS
            visible = [
                method for method in self._feature_selection_method_order
                if method in self.feature_method_row_widgets
                and method not in excluded
            ]

            while single.count():
                item = single.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.hide()

            if is_clustering and sections_host is not None:
                self._populate_clustering_fs_sections(visible)
                reparent_widget(sections_host, single_host)
                sections_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
                sections_host.setMinimumWidth(0)
                single.addWidget(sections_host)
                single.setAlignment(sections_host, Qt.Alignment())
                set_visible_when_parented(sections_host, True)
            else:
                if sections_host is not None:
                    set_visible_when_parented(sections_host, False)
                for method in visible:
                    widget = self.feature_method_row_widgets[method]
                    self._place_method_card(widget, single_host, single)

            stack = getattr(self, 'feature_selection_mode_stack', None)
            if stack is not None:
                stack.setCurrentWidget(single_host)
            else:
                set_visible_when_parented(grid_host, False)
                set_visible_when_parented(single_host, True)
            self._refresh_feature_method_name_labels()
            self._refresh_feature_selection_scroll_content()
            return

        if sections_host is not None:
            set_visible_when_parented(sections_host, False)

        while single.count():
            item = single.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()

        for method in self._feature_selection_method_order:
            widget = self.feature_method_row_widgets.get(method)
            if widget is None:
                continue
            slot = self._feature_selection_grid_positions.get(method)
            if slot is None:
                # Clustering-only cards stay off the 2-column class/reg grid.
                self._park_method_card(widget)
                continue
            row, col = slot
            self._place_method_card(widget, grid_host, grid, row, col)

        stack = getattr(self, 'feature_selection_mode_stack', None)
        if stack is not None:
            stack.setCurrentWidget(grid_host)
        else:
            set_visible_when_parented(single_host, False)
            set_visible_when_parented(grid_host, True)
        self._refresh_feature_method_name_labels()
        self._refresh_feature_selection_scroll_content()

    def _populate_clustering_fs_sections(self, visible_methods) -> None:
        """Fill General / Specialized hosts for Clustering Feature Selection Algorithms.

        Clustering modes have a two-column grid with General and Specialized sections.
        This function adds the visible methods to the appropriate section layout.
        """
        general_layout = getattr(self, 'clustering_fs_general_layout', None)
        specialized_layout = getattr(self, 'clustering_fs_specialized_layout', None)
        specialized_group = getattr(self, 'clustering_fs_specialized_group', None)
        if general_layout is None or specialized_layout is None:
            return

        while general_layout.count():
            item = general_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                self._detach_widget_from_layout(widget)
        while specialized_layout.count():
            item = specialized_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                self._detach_widget_from_layout(widget)

        visible_set = set(visible_methods)
        general_methods = [
            m for m in CLUSTERING_GENERAL_FEATURE_METHODS if m in visible_set
        ]
        specialized_methods = [
            m for m in CLUSTERING_SPECIALIZED_FEATURE_METHODS if m in visible_set
        ]
        # Any other clustering-visible FS method not listed goes under General.
        known = set(CLUSTERING_GENERAL_FEATURE_METHODS) | set(CLUSTERING_SPECIALIZED_FEATURE_METHODS)
        for method in visible_methods:
            if method not in known and method not in general_methods:
                general_methods.append(method)

        for method in general_methods:
            widget = self.feature_method_row_widgets[method]
            self._place_method_card(
                widget, self.clustering_fs_general_host, general_layout,
            )

        for method in specialized_methods:
            widget = self.feature_method_row_widgets[method]
            self._place_method_card(
                widget, self.clustering_fs_specialized_host, specialized_layout,
            )

        if specialized_group is not None:
            set_visible_when_parented(specialized_group, bool(specialized_methods))

    def _refresh_feature_method_name_labels(self) -> None:
        labels = getattr(self.parent, 'feature_method_name_labels', None) or {}
        for method, label in labels.items():
            try:
                label.setText(self._feature_method_display_label(method))
                summary = self._summary_for_current_mode(method)
                tip_name = self._feature_method_display_label(method)
                label.setToolTip(f'{tip_name}\n{summary}')
            except Exception:
                pass

    def update_for_mode(self):
        """Hide mode-incompatible feature-selection methods.

        When switching modes, we need to hide methods that are not compatible
        with the new mode. This function handles the logic for both the 2-column
        grid and the single column layout.
        """
        mode = getattr(self.parent, 'current_mode', 'classification')
        is_clustering = mode == 'clustering'
        is_regression = mode == 'regression'
        is_survival = mode == 'survival'
        is_sequential_dr = mode in SEQUENTIAL_FS_DR_MODES
        dim_group = getattr(self, 'dim_reduction_group', None)
        if dim_group is not None:
            if is_sequential_dr:
                # DR lives on its own sidebar page (Classification, Clustering, Regression, Survival).
                dim_group.setMaximumHeight(16777215)
                dim_group.setTitle('Dimensionality Reduction Algorithms')
            else:
                set_visible_when_parented(dim_group, True)
                dim_group.setMaximumHeight(16777215)
                dim_group.setTitle('Dimensionality Reduction')
        for row in self.feature_method_row_widgets.values():
            if row is not None:
                row.hide()
        self._update_feature_selection_layout_for_mode()
        # Parent DR cards (e.g. KernelPCA) before setVisible; otherwise a
        # parentless MethodCardCompact opens as a brief top-level window.
        self._place_clustering_dr_widgets(is_sequential_dr)
        self._apply_dim_reduction_host_layout(is_sequential_dr)
        for method, cb in self.feature_method_checkboxes.items():
            excluded = (
                (is_clustering and method in CLUSTERING_EXCLUDED_FEATURE_SELECTION_METHODS)
                or (is_regression and method in REGRESSION_EXCLUDED_FEATURE_SELECTION_METHODS)
                or (
                    is_survival
                    and method in SURVIVAL_EXCLUDED_FEATURE_SELECTION_METHODS
                    and method not in _CLUSTERING_DR_METHOD_NAMES
                )
                or (
                    (not is_clustering)
                    and method in CLUSTERING_ONLY_FEATURE_SELECTION_METHODS
                )
            )
            # Clustering / Regression: LDA stays hidden; PCA/ICA/KernelPCA stay on the DR page.
            # Classification sequential DR shows LDA on the DR page.
            if is_clustering and method == 'Linear Discriminant Analysis':
                excluded = True
            if (not is_sequential_dr) and method in CLUSTERING_ONLY_DIM_REDUCTION_METHODS:
                excluded = True
            row = self.feature_method_row_widgets.get(method)
            if row is not None:
                if excluded:
                    row.hide()
                else:
                    set_visible_when_parented(row, True)
            if excluded and cb.isChecked():
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)
                self.toggle_feature_method_visibility(method, False)
        fs_group = getattr(self, 'feature_selection_algorithms_group', None)
        if fs_group is not None:
            fs_group.setTitle('Feature Selection Algorithms')
        self._sync_clustering_laplacian_dr_lock()
        self.feature_select_all_method_names = self._feature_select_all_names_for_mode()
        self._refresh_decision_guide_for_mode()
        self.refresh_dataset_size_hint()
        self.refresh_sequential_fs_warning()
        self._refresh_feature_selection_scroll_content()
        self._sync_feature_select_all_button()

    def _apply_dim_reduction_host_layout(self, is_clustering: bool) -> None:
        """Sequential DR page: one column (None, PCA, ICA, KernelPCA and, in Classification, LDA)."""
        grid_host = getattr(self, 'dim_reduction_grid_host', None)
        column_host = getattr(self, 'clustering_dr_column_host', None)
        column_layout = getattr(self, 'clustering_dr_column_layout', None)
        grid = getattr(self, 'dim_reduction_grid', None)
        none_row = getattr(self, 'clustering_dr_none_row', None)
        if grid_host is None or column_host is None or column_layout is None or grid is None:
            return

        pca = self.feature_method_row_widgets.get('Principal Component Analysis')
        ica = self.feature_method_row_widgets.get('Independent Component Analysis')
        kpca = self.feature_method_row_widgets.get('Kernel Principal Component Analysis')
        lda = self.feature_method_row_widgets.get('Linear Discriminant Analysis')
        mode = getattr(self.parent, 'current_mode', '')

        if is_clustering:
            grid_host.hide()
            show_when_parented(column_host)
            if none_row is not None:
                if none_row.parentWidget() is not column_host:
                    reparent_widget(none_row, column_host)
                    column_layout.insertWidget(0, none_row)
                set_visible_when_parented(none_row, True)
                show_when_parented(none_row)
            if mode == 'classification':
                ordered_cards = [
                    self.feature_method_row_widgets.get(method)
                    for method in CLASSIFICATION_DIM_REDUCTION_METHODS
                    if method != FEATURE_PIPELINE_METHOD_NONE
                ]
            else:
                ordered_cards = [pca, ica, kpca]
            for card in ordered_cards:
                if card is None:
                    continue
                if card.parentWidget() is not column_host:
                    reparent_widget(card, column_host)
                    column_layout.addWidget(card)
                show_when_parented(card)
            if mode != 'classification' and lda is not None:
                lda.hide()
            return

        column_host.hide()
        if none_row is not None:
            set_visible_when_parented(none_row, False)
        if kpca is not None:
            kpca.hide()
        show_when_parented(grid_host)
        ordered = [
            ('Principal Component Analysis', pca),
            ('Independent Component Analysis', ica),
            ('Linear Discriminant Analysis', lda),
        ]
        for idx, (_name, card) in enumerate(ordered):
            if card is None:
                continue
            if card.parentWidget() is not grid_host:
                reparent_widget(card, grid_host)
                grid.addWidget(card, idx // 2, idx % 2)
            # Visibility for LDA / mode exclusions is handled by update_for_mode.

    def _place_clustering_dr_widgets(self, is_clustering: bool) -> None:
        """Move DR algorithms between the FS page and the sequential DR page.

        ``is_clustering`` is True for Classification, Clustering, and Regression
        (sequential DR).
        """
        dim_group = getattr(self, 'dim_reduction_group', None)
        if dim_group is None:
            return
        dr_content = getattr(self, 'clustering_dr_content', None)
        dr_layout = getattr(self, 'clustering_dr_page_layout', None)
        fs_content = getattr(self, 'feature_selection_scroll_content', None)
        fs_layout = getattr(self, 'feature_selection_scroll_layout', None)

        if is_clustering and dr_content is not None and dr_layout is not None:
            if dim_group.parentWidget() is not dr_content:
                reparent_widget(dim_group, dr_content)
                insert_at = max(0, dr_layout.count() - 1)
                dr_layout.insertWidget(insert_at, dim_group)
            show_when_parented(dim_group)
            return

        if fs_content is None or fs_layout is None:
            return
        if dim_group.parentWidget() is not fs_content:
            reparent_widget(dim_group, fs_content)
            insert_at = 1 if fs_layout.count() > 1 else 0
            fs_layout.insertWidget(insert_at, dim_group)
        if getattr(self.parent, 'current_mode', '') != 'survival':
            show_when_parented(dim_group)
        else:
            dim_group.hide()

    def _refresh_feature_selection_scroll_content(self) -> None:
        """Recalculate scroll content height so the vertical scrollbar appears when needed."""
        scroll_area = getattr(self.parent, 'feature_selection_scroll_area', None)
        if scroll_area is None:
            return
        content = scroll_area.widget()
        if content is None:
            return
        content.setMinimumWidth(0)
        content.setMaximumWidth(16777215)
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        content.updateGeometry()
        # Avoid adjustSize(): it shrinks width to sizeHint and makes Class/Reg
        # two-column FS cards look fixed instead of Expanding with the window.
        hint_h = max(content.minimumSizeHint().height(), content.sizeHint().height())
        content.setMinimumHeight(hint_h)
        scroll_area.updateGeometry()

    @property
    def feature_method_checkboxes(self):
        """Access parent's feature_method_checkboxes"""
        if not hasattr(self.parent, 'feature_method_checkboxes'):
            self.parent.feature_method_checkboxes = {}
        return self.parent.feature_method_checkboxes
    
    @property
    def feature_selection_configs(self):
        """Access parent's feature_selection_configs"""
        if not hasattr(self.parent, 'feature_selection_configs'):
            self.parent.feature_selection_configs = {}
        return self.parent.feature_selection_configs
    
    @property
    def feature_method_info_buttons(self):
        """Access parent's feature_method_info_buttons"""
        if not hasattr(self.parent, 'feature_method_info_buttons'):
            self.parent.feature_method_info_buttons = {}
        return self.parent.feature_method_info_buttons

    @property
    def feature_method_param_widgets(self):
        """Access parent's inline parameter widgets keyed by method then param name."""
        if not hasattr(self.parent, 'feature_method_param_widgets'):
            self.parent.feature_method_param_widgets = {}
        return self.parent.feature_method_param_widgets

    @property
    def feature_method_config_widgets(self):
        """Deprecated: kept for compatibility with older GUI restore helpers."""
        if not hasattr(self.parent, 'feature_method_config_widgets'):
            self.parent.feature_method_config_widgets = {}
        return self.parent.feature_method_config_widgets

    @property
    def feature_method_config_buttons(self):
        """Deprecated: inline params replaced More Configs buttons."""
        if not hasattr(self.parent, 'feature_method_config_buttons'):
            self.parent.feature_method_config_buttons = {}
        return self.parent.feature_method_config_buttons

    def _create_info_button(self, method):
        info_btn = create_info_button(
            on_click=lambda checked, m=method: self.show_feature_method_info(m),
        )
        self.feature_method_info_buttons[method] = info_btn
        return info_btn

    def _create_param_widget(self, method, param_name, param_info, compact=False):
        param_type = param_info.get('type', 'entry')
        default_value = param_info.get('default', '')
        initial_value = self._initial_param_value(method, param_name, default_value)
        input_h = 32 if compact else 38

        if param_type == 'feature_count':
            widget = QLineEdit()
            widget.setText(str(initial_value))
            widget.setPlaceholderText('5 or max')
            widget.setToolTip('Enter a positive integer, or type max for all available features.')
            widget.setFixedSize(72 if compact else 78, input_h)
        elif param_type == 'entry':
            if isinstance(default_value, int):
                widget = QSpinBox()
                widget.setRange(1, 100)
                widget.setValue(int(initial_value))
                widget.setFixedSize(72 if compact else 78, input_h)
            elif isinstance(default_value, float):
                widget = QDoubleSpinBox()
                widget.setRange(0.0, 1000.0)
                widget.setDecimals(3)
                widget.setValue(float(initial_value))
                widget.setFixedSize(80 if compact else 88, input_h)
            else:
                widget = QLineEdit()
                widget.setText(str(initial_value))
                widget.setFixedSize(80 if compact else 88, input_h)
        elif param_type == 'combo':
            widget = QComboBox()
            widget.addItems([str(v) for v in param_info.get('values', [])])
            widget.setCurrentText(str(initial_value))
            widget.setFixedSize(100 if compact else 110, input_h)
        else:
            widget = QLineEdit()
            widget.setText(str(initial_value))
            widget.setFixedSize(72 if compact else 78, input_h)

        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.valueChanged.connect(
                lambda _v, m=method, pn=param_name, w=widget: self._update_feature_config_entry(m, pn, w)
            )
        elif isinstance(widget, QComboBox):
            widget.currentTextChanged.connect(
                lambda _t, m=method, pn=param_name, c=widget: self._update_feature_config_combo(m, pn, c)
            )
        else:
            widget.textChanged.connect(
                lambda _t, m=method, pn=param_name, w=widget: self._update_feature_config_entry(m, pn, w)
            )
        return widget

    def _create_pca_n_components_inline(self, method, compact=False):
        """PCA row: Num_Components / Explained Variance, each with its own input."""
        row = QWidget()
        row.setObjectName('PcaNComponentsRow')
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6 if compact else 8)
        input_h = 32 if compact else 38

        count_rb = QRadioButton()
        count_rb.setToolTip('Keep a fixed number of principal components (integer or max).')
        count_label = QLabel('Num_Components:')
        count_label.setObjectName('InlineParamLabel')
        count_label.setToolTip(count_rb.toolTip())

        variance_rb = QRadioButton()
        variance_rb.setToolTip(
            'Keep enough components to retain the chosen share of explained variance '
            '(sklearn PCA n_components as a fraction).'
        )
        variance_label = QLabel('Explained Variance:')
        variance_label.setObjectName('InlineParamLabel')
        variance_label.setToolTip(variance_rb.toolTip())

        count_rb.setChecked(True)
        group = QButtonGroup(row)
        group.addButton(count_rb)
        group.addButton(variance_rb)

        count_input = QLineEdit()
        count_input.setText(str(FEATURE_COUNT_DEFAULT))
        count_input.setPlaceholderText('5 or max')
        count_input.setFixedSize(72 if compact else 78, input_h)

        variance_spin = QDoubleSpinBox()
        variance_spin.setRange(50.0, 99.9)
        variance_spin.setDecimals(1)
        variance_spin.setSuffix('%')
        variance_spin.setValue(PCA_DEFAULT_VARIANCE_RETAINED * 100.0)
        variance_spin.setEnabled(False)
        variance_spin.setFixedSize(88 if compact else 96, input_h)
        variance_spin.setToolTip('Percent of explained variance to retain (50–99.9%).')

        widgets = self.feature_method_param_widgets.setdefault(method, {})
        widgets['pca_count_rb'] = count_rb
        widgets['pca_variance_rb'] = variance_rb
        widgets['count_input'] = count_input
        widgets['variance_spin'] = variance_spin

        def _on_mode_or_value_changed(*_args):
            is_variance = variance_rb.isChecked()
            count_input.setEnabled(not is_variance)
            variance_spin.setEnabled(is_variance)
            self._sync_pca_n_components_widgets(method)

        count_rb.toggled.connect(_on_mode_or_value_changed)
        variance_rb.toggled.connect(_on_mode_or_value_changed)
        count_input.textChanged.connect(_on_mode_or_value_changed)
        variance_spin.valueChanged.connect(_on_mode_or_value_changed)

        layout.addWidget(count_rb, 0, Qt.AlignVCenter)
        layout.addWidget(count_label, 0, Qt.AlignVCenter)
        layout.addWidget(count_input, 0, Qt.AlignVCenter)
        layout.addWidget(variance_rb, 0, Qt.AlignVCenter)
        layout.addWidget(variance_label, 0, Qt.AlignVCenter)
        layout.addWidget(variance_spin, 0, Qt.AlignVCenter)
        return row

    def _create_kpca_inline(self, method, compact=False):
        """KernelPCA row: Kernel and Num of Components packed side by side."""
        row = QWidget()
        row.setObjectName('KpcaInlineParams')
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6 if compact else 8)
        input_h = 32 if compact else 38

        defaults = get_default_params_for_method(method)
        cfg = self.feature_selection_configs.get(method, {})

        kernel_label = QLabel('Kernel:')
        kernel_label.setObjectName('InlineParamLabel')
        kernel_combo = QComboBox()
        kernel_combo.addItems(['rbf', 'poly', 'sigmoid', 'cosine'])
        kernel_combo.setCurrentText(str(cfg.get('kernel', defaults.get('kernel', 'rbf'))))
        kernel_combo.setFixedSize(92 if compact else 100, input_h)
        kernel_combo.setToolTip('Kernel for KernelPCA (default rbf).')

        count_label = QLabel('Num of Components:')
        count_label.setObjectName('InlineParamLabel')
        count_input = QLineEdit()
        count_input.setText(str(cfg.get('n_components', defaults.get('n_components', FEATURE_COUNT_DEFAULT))))
        count_input.setPlaceholderText('5 or max')
        count_input.setFixedSize(72 if compact else 78, input_h)
        count_input.setToolTip('Number of kernel principal components (integer or max).')

        widgets = self.feature_method_param_widgets.setdefault(method, {})
        widgets['kernel'] = kernel_combo
        widgets['n_components'] = count_input

        kernel_combo.currentTextChanged.connect(
            lambda _t, m=method, pn='kernel', c=kernel_combo: self._update_feature_config_combo(m, pn, c)
        )
        count_input.textChanged.connect(
            lambda _t, m=method, pn='n_components', w=count_input: self._update_feature_config_entry(m, pn, w)
        )

        layout.addWidget(kernel_label, 0, Qt.AlignVCenter)
        layout.addWidget(kernel_combo, 0, Qt.AlignVCenter)
        layout.addWidget(count_label, 0, Qt.AlignVCenter)
        layout.addWidget(count_input, 0, Qt.AlignVCenter)
        return row

    def _sync_pca_n_components_widgets(self, method, refresh=True):
        """Write PCA inline widgets into feature_selection_configs."""
        cb = self.feature_method_checkboxes.get(method)
        if cb is not None and not cb.isChecked():
            return
        widgets = self.feature_method_param_widgets.get(method, {})
        count_rb = widgets.get('pca_count_rb')
        variance_rb = widgets.get('pca_variance_rb')
        count_input = widgets.get('count_input')
        variance_spin = widgets.get('variance_spin')
        if not all([count_rb, variance_rb, count_input, variance_spin]):
            return

        cfg = self.feature_selection_configs.setdefault(method, {'method': method})
        cfg['method'] = method
        if variance_rb.isChecked():
            cfg['pca_n_components_mode'] = PCA_N_COMPONENTS_MODE_VARIANCE
            cfg['n_components'] = variance_spin.value() / 100.0
        else:
            cfg['pca_n_components_mode'] = PCA_N_COMPONENTS_MODE_COUNT
            cfg['n_components'] = count_input.text().strip()

        if refresh and hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def _restore_pca_n_components_widgets(self, method):
        """Push saved PCA config into inline widgets."""
        widgets = self.feature_method_param_widgets.get(method, {})
        count_rb = widgets.get('pca_count_rb')
        variance_rb = widgets.get('pca_variance_rb')
        count_input = widgets.get('count_input')
        variance_spin = widgets.get('variance_spin')
        if not all([count_rb, variance_rb, count_input, variance_spin]):
            return

        defaults = get_default_params_for_method(method)
        cfg = self.feature_selection_configs.get(method, {})
        mode = normalize_pca_n_components_mode(
            cfg.get('pca_n_components_mode', defaults.get('pca_n_components_mode'))
        )
        raw = cfg.get('n_components', defaults.get('n_components', FEATURE_COUNT_DEFAULT))

        for widget in (count_rb, variance_rb, count_input, variance_spin):
            widget.blockSignals(True)
        try:
            if mode == PCA_N_COMPONENTS_MODE_VARIANCE:
                variance_rb.setChecked(True)
                try:
                    frac = parse_pca_variance_value(raw)
                    variance_spin.setValue(frac * 100.0)
                except (TypeError, ValueError):
                    variance_spin.setValue(PCA_DEFAULT_VARIANCE_RETAINED * 100.0)
                count_input.setText(str(defaults.get('n_components', FEATURE_COUNT_DEFAULT)))
            else:
                count_rb.setChecked(True)
                count_input.setText(str(raw))
                try:
                    frac = parse_pca_variance_value(
                        defaults.get('n_components', PCA_DEFAULT_VARIANCE_RETAINED)
                    )
                    variance_spin.setValue(frac * 100.0)
                except (TypeError, ValueError):
                    variance_spin.setValue(PCA_DEFAULT_VARIANCE_RETAINED * 100.0)
            is_variance = variance_rb.isChecked()
            count_input.setEnabled(not is_variance)
            variance_spin.setEnabled(is_variance)
        finally:
            for widget in (count_rb, variance_rb, count_input, variance_spin):
                widget.blockSignals(False)
        self._sync_pca_n_components_widgets(method, refresh=False)

    def _add_inline_params_to_layout(self, layout, method, compact=False):
        """Add right-aligned hyperparameter labels and inputs to a horizontal layout.

        Each method card has inline parameter inputs (spin boxes, combo boxes,
        line edits) that are aligned to the right of the method name. This
        function adds the labels and widgets to the layout.
        """
        if method == 'Principal Component Analysis':
            layout.addWidget(self._create_pca_n_components_inline(method, compact=compact), 0)
            return
        if method == 'Kernel Principal Component Analysis':
            layout.addWidget(self._create_kpca_inline(method, compact=compact), 0)
            return

        param_grid = FEATURE_SELECTION_PARAM_GRIDS.get(method, {})
        if not param_grid:
            return

        widgets_for_method = self.feature_method_param_widgets.setdefault(method, {})
        _, param_label_width = _feature_row_column_widths()
        if compact:
            param_label_width = max(100, param_label_width - 24)

        for param_name, param_info in param_grid.items():
            label = QLabel(self._inline_param_label(param_name))
            label.setObjectName('InlineParamLabel')
            label.setFixedWidth(param_label_width)
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
            widget = self._create_param_widget(method, param_name, param_info, compact=compact)
            widgets_for_method[param_name] = widget
            layout.addWidget(label, 0)
            layout.addWidget(widget, 0)

    def _create_feature_method_card(self, method, name_font_pt=11, compact=False):
        """Card row: toggle, title, optional summary, inline params, info button.

        This function creates a card for a single feature-selection method.
        It includes a toggle switch, a method name label, a summary label,
        inline parameter widgets, and an info button. The layout and content
        vary based on the compact flag.
        """
        param_grid = FEATURE_SELECTION_PARAM_GRIDS.get(method, {})
        card = QWidget()
        card.setObjectName('MethodCardCompact' if compact else 'MethodCard')
        if compact:
            card.setMinimumHeight(54)
        elif not compact:
            card.setMinimumHeight(88 if param_grid else 76)
        # Expanding + Fixed matches Scaling / Imputation / Classifiers rows so
        # cards grow with the window width.
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        card_layout = QVBoxLayout(card)
        if compact:
            card_layout.setContentsMargins(8, 6, 8, 6)
            card_layout.setSpacing(0)
        else:
            card_layout.setContentsMargins(12, 10, 12, 10)
            card_layout.setSpacing(6)

        header_widget = QWidget()
        header_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(6 if compact else 10)

        toggle = ToggleSwitch()
        toggle.setChecked(False)
        self.feature_method_checkboxes[method] = toggle
        header_layout.addWidget(toggle, 0)

        summary = self._summary_for_current_mode(method)

        if compact:
            name_label = QLabel(self._feature_method_display_label(method))
            name_label.setObjectName('MethodNameFeatureCompact')
            name_label.setWordWrap(False)
            # Ignored (not Expanding): sizeHint text width must not force a
            # horizontal scrollbar; stretch still fills and pushes info right.
            name_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            name_label.setMinimumWidth(40)
            tip_name = survival_feature_selection_display_name(method) if getattr(self.parent, 'current_mode', '') == 'survival' else method
            name_label.setToolTip(f'{tip_name}\n{summary}')
            if not hasattr(self.parent, 'feature_method_name_labels'):
                self.parent.feature_method_name_labels = {}
            self.parent.feature_method_name_labels[method] = name_label
            header_layout.addWidget(name_label, 1)
        else:
            text_column = QVBoxLayout()
            text_column.setContentsMargins(0, 0, 0, 0)
            text_column.setSpacing(2)

            name_label = QLabel(self._feature_method_display_label(method))
            name_label.setObjectName('MethodName')
            name_label.setFont(QFont('Arial', name_font_pt, QFont.Bold))
            name_label.setWordWrap(True)
            if not hasattr(self.parent, 'feature_method_name_labels'):
                self.parent.feature_method_name_labels = {}
            self.parent.feature_method_name_labels[method] = name_label
            text_column.addWidget(name_label)

            summary_label = QLabel(summary)
            summary_label.setObjectName('MethodCardSummary')
            summary_label.setWordWrap(True)
            text_column.addWidget(summary_label)

            text_host = QWidget()
            text_host.setLayout(text_column)
            text_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            header_layout.addWidget(text_host, 1)

        if param_grid:
            self._add_inline_params_to_layout(header_layout, method, compact=compact)

        info_btn = self._create_info_button(method)
        header_layout.addWidget(info_btn, 0)

        card_layout.addWidget(header_widget)
        toggle.toggled.connect(lambda checked, m=method: self.toggle_feature_method_visibility(m, checked))
        self.feature_method_row_widgets[method] = card
        return card

    def _feature_method_display_label(self, method: str) -> str:
        """GUI label; survival shows Cox-LASSO for the Lasso method key."""
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode == 'survival':
            shown = survival_feature_selection_display_name(method)
            return format_gui_method_label(shown, 'feature_selection')
        base = format_gui_method_label(method, 'feature_selection')
        if mode == 'clustering':
            suffix = CLUSTERING_SPECIALIZED_FS_TITLE_SUFFIX.get(method)
            if suffix:
                return f'{base} — {suffix}'
        return base

    def _summary_for_current_mode(self, method):
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode == 'survival' and method in SURVIVAL_METHOD_SUMMARIES:
            return SURVIVAL_METHOD_SUMMARIES[method]
        return FEATURE_METHOD_SUMMARIES.get(
            method,
            'Feature selection or dimensionality reduction method.',
        )

    def sync_inline_param_widgets_from_configs(self):
        """Push saved feature_selection_configs values into inline input widgets.

        When switching modes or restoring a saved configuration, we need to
        update the inline parameter widgets with the saved values. This function
        iterates over all method parameter widgets and updates them with the
        corresponding values from feature_selection_configs.
        """
        for method, param_widgets in self.feature_method_param_widgets.items():
            if method == 'Principal Component Analysis':
                self._restore_pca_n_components_widgets(method)
                continue
            saved = self.feature_selection_configs.get(method, {})
            param_grid = FEATURE_SELECTION_PARAM_GRIDS.get(method, {})
            for param_name, widget in param_widgets.items():
                default_value = param_grid.get(param_name, {}).get('default', '')
                value = saved.get(param_name, default_value)
                widget.blockSignals(True)
                try:
                    if isinstance(widget, QSpinBox):
                        widget.setValue(int(value))
                    elif isinstance(widget, QDoubleSpinBox):
                        widget.setValue(float(value))
                    elif isinstance(widget, QComboBox):
                        widget.setCurrentText(str(value))
                    else:
                        widget.setText(str(value))
                except (TypeError, ValueError):
                    if not isinstance(widget, (QSpinBox, QDoubleSpinBox, QComboBox)):
                        widget.setText(str(default_value))
                widget.blockSignals(False)
                if isinstance(widget, QComboBox):
                    self._update_feature_config_combo(method, param_name, widget)
                else:
                    self._update_feature_config_entry(method, param_name, widget)

    def set_inline_param_widgets_enabled(self, method, enabled):
        """Enable or disable inline parameter inputs for one method."""
        for widget in self.feature_method_param_widgets.get(method, {}).values():
            widget.setEnabled(enabled)

    def validate_before_run(self):
        selected = [n for n, cb in self.feature_method_checkboxes.items() if cb.isChecked()]
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode in SEQUENTIAL_FS_DR_MODES:
            if mode == 'clustering':
                fs_selected = [
                    m for m in selected if m in set(CLUSTERING_FEATURE_SELECTION_METHODS)
                ]
                fs_missing = (
                    'Please select at least one Feature Selection method '
                    '(None, Variance Threshold, Correlation Thresholding, …).'
                )
                dr_missing = (
                    'Please select at least one Dimensionality Reduction method '
                    '(None, PCA, or ICA).'
                )
            elif mode == 'survival':
                fs_selected = [
                    m for m in selected if m in SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
                ]
                fs_missing = 'Please select at least one feature selection method.'
                dr_missing = (
                    'Please select at least one Dimensionality Reduction method '
                    '(None, PCA, ICA, or Kernel PCA).'
                )
            elif mode == 'regression':
                fs_selected = [
                    m for m in selected if m in set(REGRESSION_FEATURE_SELECTION_METHODS)
                ]
                fs_missing = (
                    'Please select at least one Feature Selection method '
                    '(None, Select K Best, Lasso, …).'
                )
                dr_missing = (
                    'Please select at least one Dimensionality Reduction method '
                    '(None, PCA, ICA, or Kernel PCA).'
                )
            else:
                fs_selected = [
                    m for m in selected if m in set(CLASSIFICATION_FEATURE_SELECTION_METHODS)
                ]
                fs_missing = (
                    'Please select at least one Feature Selection method '
                    '(None, Select K Best, Lasso, …).'
                )
                dr_missing = (
                    'Please select at least one Dimensionality Reduction method '
                    '(None, PCA, ICA, Kernel PCA, or LDA).'
                )
            dr_selected = self.get_dimensionality_reduction_config()
            if not fs_selected:
                return (False, fs_missing)
            if not dr_selected:
                return (False, dr_missing)
            # Continue with param validation on selected methods only.
            selected = list(dict.fromkeys(
                fs_selected + [m for m, _ in dr_selected if m != FEATURE_PIPELINE_METHOD_NONE]
            ))
        elif not selected:
            return False, "Please select at least one feature selection method."
        if mode == 'survival':
            invalid = [
                method for method in selected
                if method not in SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
                and method not in _CLUSTERING_DR_METHOD_NAMES
            ]
            if invalid:
                invalid_text = ", ".join(sorted(invalid))
                allowed_text = ", ".join(sorted(SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS))
                return (
                    False,
                    f"Unsupported survival feature-selection method(s): {invalid_text}. "
                    f"Allowed: {allowed_text}.",
                )
        for method in selected:
            if method == FEATURE_SELECTION_METHOD_NONE:
                continue
            if method == 'Principal Component Analysis':
                user = {
                    k: v for k, v in self.feature_selection_configs.get(method, {}).items()
                    if k != 'method'
                }
                try:
                    resolve_pca_n_components_from_params(
                        merge_feature_selection_params(method, user)
                    )
                except (TypeError, ValueError) as exc:
                    return (
                        False,
                        f"Invalid PCA settings: {exc}",
                    )
                continue
            params = merge_feature_selection_params(
                method,
                {
                    k: v for k, v in self.feature_selection_configs.get(method, {}).items()
                    if k != 'method'
                },
            )
            count_key = FEATURE_COUNT_PARAM_KEY.get(method)
            if count_key and count_key in params:
                try:
                    parsed = parse_feature_count_value(params[count_key])
                    if parsed != 'max' and int(parsed) < 1:
                        raise ValueError('must be >= 1')
                except (TypeError, ValueError):
                    return (
                        False,
                        f"Invalid feature count for '{method}'. "
                        "Enter a positive integer or 'max'.",
                    )
        return True, ""

    def create_feature_selection_widget(self):
        """Create the feature selection configuration widget"""
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        guide_bar = QWidget()
        guide_bar.setObjectName('GuideBanner')
        guide_bar.setFixedHeight(32)
        guide_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        guide_layout = QHBoxLayout(guide_bar)
        guide_layout.setContentsMargins(10, 0, 10, 0)
        guide_layout.setSpacing(8)
        guide_label = QLabel()
        self.decision_guide_label = guide_label
        guide_label.setFont(QFont('Arial', 9))
        guide_layout.addWidget(guide_label)
        guide_layout.addStretch()
        guide_btn = QPushButton('Open decision guide')
        guide_btn.setObjectName('GuideActionButton')
        self.decision_guide_btn = guide_btn
        guide_btn.setFixedSize(152, 26)
        guide_layout.addWidget(guide_btn)
        layout.addWidget(guide_bar)
        self.classification_decision_guide_bar = guide_bar
        self._refresh_decision_guide_for_mode()
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Top-only: including AlignLeft prevents the content from expanding horizontally.
        scroll_area.setAlignment(Qt.AlignTop)
        
        scroll_content = QWidget()
        scroll_content.setMinimumWidth(0)
        scroll_content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(6, 0, 6, 4)
        scroll_layout.setSpacing(4)
        # Pack rows to the top so unused viewport height does not inflate the
        # Select All bar. AlignTop only, because AlignLeft would pin
        # method cards to sizeHint width and stop them filling the window.
        scroll_layout.setAlignment(Qt.AlignTop)
        self.feature_selection_scroll_layout = scroll_layout
        self.feature_selection_scroll_content = scroll_content

        # Part 1: Dimensionality Reduction
        dim_reduction_group = QGroupBox('Dimensionality Reduction')
        self.dim_reduction_group = dim_reduction_group
        dim_reduction_layout = QVBoxLayout()
        dim_reduction_layout.setSpacing(6)
        dim_reduction_layout.setContentsMargins(4, 4, 4, 4)

        self.parent.feature_method_param_widgets = {}

        # Class/Reg grid: PCA | ICA, then LDA. KernelPCA is created here and
        # shown on the sequential DR page for Clustering and Regression.
        class_reg_dr_methods = [
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Linear Discriminant Analysis',
        ]
        sequential_dr_methods = [
            'Kernel Principal Component Analysis',
        ]
        self._dim_reduction_method_cards = {}
        for dim_method in class_reg_dr_methods + sequential_dr_methods:
            if dim_method not in FEATURE_SELECTION_PARAM_GRIDS:
                continue
            card = self._create_feature_method_card(dim_method, compact=True)
            self._dim_reduction_method_cards[dim_method] = card

        # Classification / Regression: 2-column grid (PCA | ICA, then LDA).
        dim_reduction_grid_host = QWidget()
        self.dim_reduction_grid_host = dim_reduction_grid_host
        dim_reduction_grid_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        dim_reduction_grid = QGridLayout(dim_reduction_grid_host)
        dim_reduction_grid.setHorizontalSpacing(8)
        dim_reduction_grid.setVerticalSpacing(4)
        dim_reduction_grid.setContentsMargins(2, 2, 2, 2)
        self.dim_reduction_grid = dim_reduction_grid
        for idx, dim_method in enumerate(class_reg_dr_methods):
            card = self._dim_reduction_method_cards.get(dim_method)
            if card is None:
                continue
            dim_reduction_grid.addWidget(card, idx // 2, idx % 2)
        dim_reduction_grid.setColumnStretch(0, 1)
        dim_reduction_grid.setColumnStretch(1, 1)

        # Sequential DR page: one column with None, PCA, ICA, KernelPCA (and LDA in Classification).
        clustering_dr_column_host = QWidget()
        self.clustering_dr_column_host = clustering_dr_column_host
        clustering_dr_column_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        clustering_dr_column_layout = QVBoxLayout(clustering_dr_column_host)
        clustering_dr_column_layout.setContentsMargins(2, 2, 2, 2)
        clustering_dr_column_layout.setSpacing(6)
        self.clustering_dr_column_layout = clustering_dr_column_layout

        self.clustering_dr_none_row = QWidget()
        self.clustering_dr_none_row.setObjectName('MethodCardCompact')
        self.clustering_dr_none_row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.clustering_dr_none_row.setMinimumHeight(54)
        clustering_dr_none_layout = QHBoxLayout(self.clustering_dr_none_row)
        clustering_dr_none_layout.setContentsMargins(8, 6, 8, 6)
        clustering_dr_none_layout.setSpacing(8)
        self.clustering_dr_none_checkbox = ToggleSwitch()
        self.clustering_dr_none_checkbox.setChecked(True)
        self.clustering_dr_none_checkbox.toggled.connect(self._on_clustering_dr_none_toggled)
        clustering_dr_none_layout.addWidget(self.clustering_dr_none_checkbox, 0)
        clustering_dr_none_label = QLabel('None')
        clustering_dr_none_label.setObjectName('MethodNameFeatureCompact')
        clustering_dr_none_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        clustering_dr_none_layout.addWidget(clustering_dr_none_label, 1)
        self.clustering_dr_none_row.setVisible(False)

        clustering_dr_column_layout.addWidget(self.clustering_dr_none_row)
        clustering_dr_column_host.setVisible(False)

        self.clustering_dr_lock_hint = QLabel(
            'Laplacian Score selected → Dimensionality Reduction forced to None '
            '(keeps local neighbourhood structure).'
        )
        self.clustering_dr_lock_hint.setWordWrap(True)
        self.clustering_dr_lock_hint.setStyleSheet('color: #6c757d; font-size: 11px;')
        self.clustering_dr_lock_hint.setVisible(False)

        dim_reduction_layout.addWidget(self._create_dr_select_all_bar())
        dim_reduction_layout.addWidget(dim_reduction_grid_host)
        dim_reduction_layout.addWidget(clustering_dr_column_host)
        dim_reduction_layout.addWidget(self.clustering_dr_lock_hint)

        dim_reduction_group.setLayout(dim_reduction_layout)
        dim_reduction_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        scroll_layout.addWidget(dim_reduction_group)

        
        # Part 2: Feature Selection Algorithms (all except PCA)
        feature_selection_group = QGroupBox('Feature Selection Algorithms')
        self.feature_selection_algorithms_group = feature_selection_group
        feature_selection_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        feature_selection_outer = QVBoxLayout()
        feature_selection_outer.setContentsMargins(2, 2, 2, 6)
        feature_selection_outer.setSpacing(4)
        all_method_names = list(FEATURE_SELECTION_PARAM_GRIDS.keys())
        feature_selection_outer.addWidget(self._create_feature_select_all_bar(all_method_names))

        self.feature_selection_grid_host = QWidget()
        self.feature_selection_grid_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.feature_selection_grid_host.setMinimumWidth(0)
        feature_grid = QGridLayout(self.feature_selection_grid_host)
        feature_grid.setHorizontalSpacing(8)
        feature_grid.setVerticalSpacing(4)
        feature_grid.setContentsMargins(2, 2, 2, 2)

        self.feature_selection_single_host = QWidget()
        self.feature_selection_single_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.feature_selection_single_host.setMinimumWidth(0)
        self.feature_selection_single_layout = QVBoxLayout(self.feature_selection_single_host)
        self.feature_selection_single_layout.setSpacing(8)
        self.feature_selection_single_layout.setContentsMargins(2, 2, 2, 2)

        # Hidden park for cards not shown in the active mode (avoids layout-less
        # children affecting host sizeHint / width). Parent immediately so the
        # park itself never flashes as a top-level window.
        self._fs_card_park = QWidget(widget)
        prepare_park_holder(self._fs_card_park)

        # Only one of grid / single-column is active; a stack keeps the hidden
        # host from forcing a large horizontal sizeHint (H-scrollbar).
        self.feature_selection_mode_stack = QStackedWidget()
        self.feature_selection_mode_stack.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Maximum,
        )
        self.feature_selection_mode_stack.setMinimumWidth(0)
        self.feature_selection_mode_stack.addWidget(self.feature_selection_grid_host)
        self.feature_selection_mode_stack.addWidget(self.feature_selection_single_host)

        # Clustering-only General / Specialized subsections (Dimensionality Reduction untouched).
        self.clustering_fs_sections_host = QWidget()
        clustering_sections_layout = QVBoxLayout(self.clustering_fs_sections_host)
        clustering_sections_layout.setContentsMargins(0, 0, 0, 0)
        clustering_sections_layout.setSpacing(8)

        general_group = QGroupBox('General (usable with all clustering models)')
        general_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        general_group.setMinimumWidth(0)
        self.clustering_fs_general_layout = QVBoxLayout(general_group)
        self.clustering_fs_general_layout.setContentsMargins(6, 6, 6, 6)
        self.clustering_fs_general_layout.setSpacing(6)
        self.clustering_fs_general_host = general_group
        clustering_sections_layout.addWidget(general_group)

        specialized_group = QGroupBox('Specialized (best with specific clustering models)')
        specialized_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        specialized_group.setMinimumWidth(0)
        self.clustering_fs_specialized_group = specialized_group
        self.clustering_fs_specialized_layout = QVBoxLayout(specialized_group)
        self.clustering_fs_specialized_layout.setContentsMargins(6, 6, 6, 6)
        self.clustering_fs_specialized_layout.setSpacing(6)
        self.clustering_fs_specialized_host = specialized_group
        clustering_sections_layout.addWidget(specialized_group)
        self.clustering_fs_sections_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.clustering_fs_sections_host.setMinimumWidth(0)
        self.clustering_fs_sections_host.setVisible(False)
        
        # All FS method cards (incl. clustering-only); grid uses class/reg only.
        feature_methods = [
            method for method in FEATURE_SELECTION_PARAM_GRIDS.keys()
            if method not in [
                'Principal Component Analysis',
                'Independent Component Analysis',
                'Kernel Principal Component Analysis',
                'Linear Discriminant Analysis',
            ]
        ]
        grid_methods = classification_regression_feature_methods(feature_methods)
        main_methods = [m for m in grid_methods if m not in set(FEATURE_SELECTION_GRID_TAIL)]
        # Keep SFS, SBS, TreeFS, VarThr together at the end (single column and grid).
        self._feature_selection_method_order = (
            main_methods
            + [m for m in FEATURE_SELECTION_GRID_TAIL if m in grid_methods]
            + [m for m in feature_methods if m in CLUSTERING_ONLY_FEATURE_SELECTION_METHODS]
        )
        self._feature_selection_grid_positions = compute_feature_selection_grid_positions(
            feature_methods,
        )

        self.feature_selection_grid = feature_grid
        feature_grid.setColumnStretch(0, 1)
        feature_grid.setColumnStretch(1, 1)

        for method in self._feature_selection_method_order:
            method_card = self._create_feature_method_card(method, compact=True)
            slot = self._feature_selection_grid_positions.get(method)
            if slot is not None:
                feature_grid.addWidget(method_card, slot[0], slot[1])
                feature_grid.setAlignment(method_card, Qt.Alignment())
            else:
                # Clustering-only: park until Clustering mode parents the card.
                self._park_method_card(method_card)
        
        # Stack switches grid vs single-column without leaving a hidden host in
        # the layout (hidden siblings still inflate horizontal sizeHint).
        feature_selection_outer.addWidget(self.feature_selection_mode_stack)

        self.dataset_size_hint_label = QLabel(
            'Load a dataset to see the number of instances and features.'
        )
        self.dataset_size_hint_label.setObjectName('MutedLabel')
        self.dataset_size_hint_label.setAlignment(Qt.AlignCenter)
        self.dataset_size_hint_label.setWordWrap(True)
        self.dataset_size_hint_label.setToolTip(
            'Use these counts when setting K, Max Features, or Num of Features. '
            'Requested values larger than the feature count are capped automatically at fit time.'
        )
        feature_selection_outer.addWidget(self.dataset_size_hint_label)

        self.sequential_fs_warning_label = QLabel('')
        self.sequential_fs_warning_label.setObjectName('SequentialFsWarningLabel')
        self.sequential_fs_warning_label.setAlignment(Qt.AlignCenter)
        self.sequential_fs_warning_label.setWordWrap(True)
        self.sequential_fs_warning_label.setStyleSheet(
            'QLabel#SequentialFsWarningLabel {'
            ' color: #e65100;'
            ' font-weight: 600;'
            ' padding: 8px 12px;'
            '}'
        )
        self.sequential_fs_warning_label.setVisible(False)
        feature_selection_outer.addWidget(self.sequential_fs_warning_label)

        feature_selection_group.setLayout(feature_selection_outer)
        scroll_layout.addWidget(feature_selection_group)
        # Absorb leftover viewport height below the last group (not between rows).
        scroll_layout.addStretch(1)

        # Correlation Analysis UI lives on Data Cleaning (main_window); fitted inside CV
        # as a pipeline step during SEARCH (not as a Feature Selection method).

        scroll_area.setWidget(scroll_content)
        layout.addWidget(scroll_area, 1)
        
        self.parent.feature_selection_scroll_area = scroll_area
        self.feature_selection_scroll_content = scroll_content

        self.parent.stacked_widget.addWidget(widget)
        self.update_for_mode()
        self._refresh_feature_selection_scroll_content()
        self._sync_feature_select_all_button()

    def create_clustering_dimensionality_reduction_widget(self):
        """Separate Clustering sidebar page for Dimensionality Reduction algorithms."""
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        hint_bar = QWidget()
        hint_bar.setObjectName('GuideBanner')
        hint_bar.setFixedHeight(32)
        hint_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        hint_layout = QHBoxLayout(hint_bar)
        hint_layout.setContentsMargins(10, 0, 10, 0)
        hint_label = QLabel(
            'Dimensionality Reduction runs after Feature Selection '
            '(Raw → Feature Selection → Dimensionality Reduction → model).'
        )
        hint_label.setFont(QFont('Arial', 9))
        hint_layout.addWidget(hint_label)
        hint_layout.addStretch()
        layout.addWidget(hint_bar)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        scroll_area.setAlignment(Qt.AlignTop)

        content = QWidget()
        content.setMinimumWidth(0)
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        page_layout = QVBoxLayout(content)
        page_layout.setContentsMargins(6, 8, 6, 4)
        page_layout.setSpacing(8)
        page_layout.setAlignment(Qt.AlignTop)
        page_layout.addStretch(1)

        self.clustering_dr_page = widget
        self.clustering_dr_scroll_area = scroll_area
        self.clustering_dr_content = content
        self.clustering_dr_page_layout = page_layout
        self.parent.dimensionality_reduction_scroll_area = scroll_area

        scroll_area.setWidget(content)
        layout.addWidget(scroll_area, 1)
        self.parent.stacked_widget.addWidget(widget)
        # Place DR widgets if a sequential FS/DR mode is already active.
        if getattr(self.parent, 'current_mode', '') in SEQUENTIAL_FS_DR_MODES:
            self._place_clustering_dr_widgets(True)
            self._apply_dim_reduction_host_layout(True)
        return widget

    def _dataset_instance_feature_counts(self):
        """Return (n_instances, n_features) for the loaded frame, or (None, None)."""
        df = getattr(self.parent, 'df', None)
        if df is None:
            return None, None
        try:
            if getattr(df, 'empty', False):
                return 0, 0
            n_instances = int(df.shape[0])
        except Exception:
            return None, None

        exclude = set()
        for col in getattr(self.parent, 'selected_columns_to_remove', []) or []:
            if col:
                exclude.add(col)

        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode == 'survival':
            get_roles = getattr(self.parent, 'get_survival_column_roles', None)
            if callable(get_roles):
                roles = get_roles()
                duration = getattr(roles, 'duration_column', '') or ''
                event = getattr(roles, 'event_column', '') or ''
                if duration:
                    exclude.add(duration)
                if event:
                    exclude.add(event)
        elif mode != 'clustering':
            get_label = getattr(self.parent, 'get_selected_label_column', None)
            if callable(get_label):
                label = get_label()
                if label:
                    exclude.add(label)

        rid_combo = getattr(self.parent, 'record_id_column_combo', None)
        if rid_combo is not None:
            rid = (rid_combo.currentText() or '').strip()
            if rid and rid != NO_ID_COLUMN_OPTION:
                exclude.add(rid)

        n_features = sum(1 for col in df.columns if col not in exclude)
        return n_instances, max(0, int(n_features))

    def refresh_dataset_size_hint(self, *_args):
        """Update the instances/features hint under Feature Selection Algorithms."""
        label = getattr(self, 'dataset_size_hint_label', None)
        if label is None:
            return
        n_instances, n_features = self._dataset_instance_feature_counts()
        if n_instances is None:
            label.setText('Load a dataset to see the number of instances and features.')
            return
        label.setText(
            f'The number of instances is {n_instances}, '
            f'and the number of features is {n_features}.'
        )

    def _selected_slow_sequential_fs_methods(self):
        """Return visible, checked SFS/SBS method names."""
        selected = []
        for method in SLOW_SEQUENTIAL_FS_METHODS:
            cb = self.feature_method_checkboxes.get(method)
            row = self.feature_method_row_widgets.get(method)
            if cb is None or row is None:
                continue
            if cb.isChecked() and row.isVisible():
                selected.append(method)
        return sorted(selected)

    def refresh_sequential_fs_warning(self, *_args):
        """Show/hide the red runtime warning under the dataset-size hint."""
        label = getattr(self, 'sequential_fs_warning_label', None)
        if label is None:
            return
        selected = self._selected_slow_sequential_fs_methods()
        if not selected:
            label.clear()
            label.setVisible(False)
            return

        names = ' and '.join(selected)
        label.setText(f'Warning: {names} can be very slow on wide datasets.')
        label.setVisible(True)

    def _feature_select_all_names_for_mode(self):
        """Names Select All should toggle. Sequential FS pages must not tick DR cards."""
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode == 'regression':
            allowed = REGRESSION_FEATURE_SELECTION_METHODS
        elif mode == 'classification':
            allowed = CLASSIFICATION_FEATURE_SELECTION_METHODS
        elif mode == 'survival':
            allowed = sorted(SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS)
        elif mode == 'clustering':
            # FS-only allowlist. Do not use parent.CLUSTERING_FEATURE_SELECTION_METHODS
            # / FEATURE_SELECTION_PARAM_GRIDS: those still include PCA/ICA/KPCA DR cards
            # that share this checkbox dict.
            only = getattr(
                self.parent, 'CLUSTERING_FEATURE_SELECTION_ONLY_METHODS', None,
            )
            allowed = tuple(only) if only else CLUSTERING_FEATURE_SELECTION_METHODS
        else:
            return list(FEATURE_SELECTION_PARAM_GRIDS.keys())
        return list(allowed)

    def _create_feature_select_all_bar(self, method_names):
        names = list(method_names)
        self.feature_select_all_method_names = names
        bar, btn = create_select_all_bar(
            lambda _checked=False: self._on_feature_select_all_clicked(),
            tooltip=(
                'Select all visible feature-selection methods for the current mode. '
                'Click again to unselect all.'
            ),
        )
        # Keep the bar button-height only; Expanding/Preferred vertical growth
        # left a large empty band under Select All when the viewport was tall.
        bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        bar_layout = bar.layout()
        if bar_layout is not None:
            bar_layout.setContentsMargins(0, 2, 0, 2)
        hint_h = max(bar.sizeHint().height(), btn.sizeHint().height() + 4)
        bar.setFixedHeight(hint_h)
        self.feature_select_all_button = btn
        return bar

    def _sync_feature_select_all_button(self):
        sync_select_all_button(
            getattr(self, 'feature_select_all_button', None),
            self.feature_method_checkboxes,
            getattr(self, 'feature_select_all_method_names', None),
            row_widgets=self.feature_method_row_widgets,
        )
        self._sync_dr_select_all_button()

    def _dr_select_all_toggles(self):
        """(toggles, row_widgets) for the DR page, None included."""
        if getattr(self.parent, 'current_mode', '') == 'classification':
            dr_names = tuple(
                method for method in CLASSIFICATION_DIM_REDUCTION_METHODS
                if method != FEATURE_PIPELINE_METHOD_NONE
            )
        else:
            dr_names = _CLUSTERING_DR_METHOD_NAMES
        toggles, rows = {}, {}
        none_cb = getattr(self, 'clustering_dr_none_checkbox', None)
        if none_cb is not None:
            toggles[FEATURE_PIPELINE_METHOD_NONE] = none_cb
        for method in dr_names:
            cb = self.feature_method_checkboxes.get(method)
            if cb is not None:
                toggles[method] = cb
                row = self.feature_method_row_widgets.get(method)
                if row is not None:
                    rows[method] = row
        return toggles, rows

    def _create_dr_select_all_bar(self):
        bar, btn = create_select_all_bar(
            lambda _checked=False: self._on_dr_select_all_clicked(),
            tooltip=(
                'Select all dimensionality reduction methods for the current mode. '
                'Click again to unselect all.'
            ),
        )
        bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.dr_select_all_button = btn
        return bar

    def _sync_dr_select_all_button(self):
        toggles, rows = self._dr_select_all_toggles()
        sync_select_all_button(
            getattr(self, 'dr_select_all_button', None), toggles, row_widgets=rows,
        )

    def _on_dr_select_all_clicked(self):
        toggles, rows = self._dr_select_all_toggles()
        apply_select_all_toggle(toggles, row_widgets=rows)
        self._sync_dr_select_all_button()

    def _on_feature_select_all_clicked(self):
        apply_select_all_toggle(
            self.feature_method_checkboxes,
            getattr(self, 'feature_select_all_method_names', None),
            row_widgets=self.feature_method_row_widgets,
        )
        self._sync_feature_select_all_button()
        self.refresh_sequential_fs_warning()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    """Create the hyperparameter tuning configuration widget"""

    @staticmethod
    def get_classification_decision_guide():
        """Plain-language guide for binary and multi-class classification feature selection."""
        return """CLASSIFICATION FEATURE SELECTION & DIMENSIONALITY REDUCTION — DECISION GUIDE
For binary and multi-class classification tasks

────────────────────────────────────────────────────────────
WHAT ARE THESE STEPS?
────────────────────────────────────────────────────────────
These are **two sequential pipeline steps** (not alternatives):

  ① Feature Selection — keep original columns that best predict the class
  ② Dimensionality Reduction — compress remaining columns
     (None, PCA, ICA, Kernel PCA, LDA)

  • Optional Correlation Analysis (Data Cleaning step) — remove nearly
    duplicate columns, fitted on the training folds inside CV, before selection

You may select several methods in each panel — search tests the Cartesian
product of Feature Selection × Dimensionality Reduction.

A good choice depends on:
  • How many features you have
  • Whether relationships are linear or non-linear
  • Whether you need to keep original column names (interpretability)
  • How much computation time you can afford

────────────────────────────────────────────────────────────
START HERE — MATCH YOUR SITUATION
────────────────────────────────────────────────────────────

"I want the best method for separating multiple classes"
  → Linear Discriminant Analysis (LDA) on the Dimensionality Reduction page
    Uses your class labels directly and finds combinations of features
    that best separate the classes. Especially strong when classes can
    be separated by linear boundaries. Works for binary and multi-class.
    Note: you can keep at most (number of classes − 1) components.
    Pair with Feature Selection None, or a supervised filter first.

"I have many features and want a reliable, powerful selection"
  → Tree Based Feature Selection, Boruta, Recursive Feature Elimination,
    or Select from Model
    These methods train a Random Forest model and rank features by how
    much they help prediction. They handle non-linear patterns and
    interactions between features. Good default choices for complex data.

"I need a fast first pass on a large dataset"
  → Select K Best or Mutual Information
    Quick statistical scoring of each feature against the class label.
    Select K Best uses ANOVA-style tests (good for general use).
    Mutual Information also captures non-linear relationships.
    Both keep original feature names.

"My features are highly correlated / almost duplicates"
  → On the Data Cleaning step, enable Correlation Analysis (optional),
    then also pick a supervised Feature Selection method above
    Correlation Analysis removes redundant columns; it is fitted on the
    training folds inside CV (same drops applied to test/external).
    It does NOT rank features by class relevance on its own — always
    combine it with a supervised method such as Select K Best or
    Tree Based Feature Selection.

"I want the most thorough search, and runtime is not a problem"
  → Sequential Forward Selection or Sequential Backward Selection
    Step-by-step subset search with 2-fold CV and a fast linear estimator
    (binary: LogisticRegression/liblinear; multiclass: LogisticRegression/lbfgs).
    Still can be very slow on wide data — prefer SFS over SBS; keep Num of
    Features small; consider a fast filter first (Select K Best).

────────────────────────────────────────────────────────────
FULL RANKING — FEATURE SELECTION (highest → lowest)
────────────────────────────────────────────────────────────
(Higher rank = generally better aligned with predicting class labels)

TIER 1 — RECOMMENDED FOR MOST CLASSIFICATION TASKS
──────────────────────────────────────────────────
1. Tree Based Feature Selection
   What it does: Trains a Random Forest and keeps the most important
   original features (fast profile: 50 trees, max_depth=10, max_samples=0.5).
   Best when: You want a robust, non-linear method that keeps feature names.
   Limitation: Slower than simple filters; shallower/faster RF may be less
   stable than a full RF(100) on very noisy data.

2. Boruta
   What it does: Compares each feature against random "shadow" features to
   find all features that are genuinely relevant — not just the top few.
   Best when: You want a thorough, conservative selection and can wait longer.
   Limitation: Computationally expensive; may retain more features than needed.

3. Recursive Feature Elimination (RFE)
   What it does: Repeatedly trains a model, drops the weakest features, and
   rebuilds until the target count is reached.
   Best when: You want model-based selection with iterative refinement.
   Limitation: Expensive; results can vary with small datasets.

4. Select from Model
   What it does: Similar to Tree Based — uses Random Forest importance, but
   selects features above an average importance threshold.
   Best when: You want RF-based selection with flexible cut-off behaviour.
   Limitation: Similar cost to other tree-based wrapper methods.

TIER 2 — STRONG AND PRACTICAL ALTERNATIVES
──────────────────────────────────────────
5. Mutual Information
   What it does: Measures how much each feature tells you about the class
   label, including non-linear relationships.
   Best when: You suspect non-linear effects but need a faster method than
   tree-based wrappers.
   Limitation: Slower than Select K Best; sensitive to how data is binned.

6. Select K Best
   What it does: Scores each feature with a statistical test (ANOVA F-test
   by default) and keeps the top k features.
   Best when: You need speed, simplicity, and interpretable feature names.
   Limitation: Treats features independently; may miss feature interactions.

7. Sequential Forward Selection
   What it does: Starts with no features and adds one at a time using a
   linear estimator and 2-fold CV (binary: liblinear; multiclass: lbfgs).
   Best when: Moderate feature counts and you want a careful wrapper search.
   Limitation: Still very slow as the number of features grows; linear model
   may miss strong non-linear interactions.

8. Sequential Backward Selection
   What it does: Starts with all features and removes one at a time (same
   linear estimator and cv=2 as SFS).
   Best when: Moderate feature counts and backward elimination is preferred.
   Limitation: Usually slower than SFS on wide data; impractical for hundreds
   of features.

TIER 3 — USEFUL BUT MORE LIMITED
────────────────────────────────
9. Select Percentile
    What it does: Like Select K Best, but keeps a percentage of top-scoring
    features (e.g. top 20%) instead of a fixed number.
    Best when: You want proportional selection that adapts to dataset size.
    Limitation: Less precise control than Select K Best.

TIER 4 — USE WITH CAUTION FOR CLASSIFICATION
────────────────────────────────────────────
10. Variance Threshold
    What it does: Removes features that barely change across samples (near-
    constant columns). Does not look at the class label.
    Best when: Cleaning obviously uninformative columns before another method.
    Limitation: Cannot identify which features predict the class on its own.

11. Lasso
    What it does: Uses L1-regularised regression to shrink coefficients.
    Best when: Primarily suited to regression tasks in this pipeline.
    Limitation: Treats class labels as numeric scores, which is a poor fit
    for nominal multi-class labels. Prefer LDA (Dimensionality Reduction) or
    tree-based Feature Selection instead.

────────────────────────────────────────────────────────────
DIMENSIONALITY REDUCTION — RANKED FOR CLASSIFICATION
────────────────────────────────────────────────────────────

1. Linear Discriminant Analysis (LDA) — RECOMMENDED
   What it does: Supervised reduction that maximises separation between
   classes. Purpose-built for classification.
   Best when: Multi-class problems where you want strong class separation.
   Limitation: At most (n_classes − 1) components; assumes roughly linear,
   Gaussian-like class distributions.

2. Principal Component Analysis (PCA)
   What it does: Combines features into new components that capture the
   most overall variance. Does not use class labels.
   Best when: Many correlated inputs after a supervised filter, or you need
   fewer dimensions before a linear classifier.
   Limitation: Components are harder to interpret; not optimised for class
   separation.

3. Kernel Principal Component Analysis (Kernel PCA) — NON-LINEAR
   What it does: PCA in a kernel-induced feature space (rbf, poly, sigmoid,
   cosine).
   Best when: Non-linear structure that linear PCA would miss.
   Limitation: Components are not original feature names; slower than PCA
   on large samples.

4. Independent Component Analysis (ICA) — SPECIALISED
   What it does: Unsupervised separation of mixed signals into independent
   components. Does not use class labels.
   Best when: Specialised signal-separation problems.
   Limitation: Rarely the best choice for standard tabular classification.

────────────────────────────────────────────────────────────
OPTIONAL PRE-FILTER (Data Cleaning step — not a Feature Selection method)
────────────────────────────────────────────────────────────
Correlation Analysis (Pearson / Spearman)
  What it does: Removes nearly duplicate feature columns using feature–feature
  correlation. Configured on the Data Cleaning step; fitted on the training
  folds inside CV (same drops on test/external).
  Best when: Features have linear (Pearson) or monotone (Spearman) redundancy.
  Limitation: Not a standalone classifier selector — pair with a supervised
  Feature Selection method. Target association for the keep-rule is weak for
  nominal multi-class labels.

────────────────────────────────────────────────────────────
RECOMMENDED WORKFLOWS
────────────────────────────────────────────────────────────

Workflow A — General purpose (good starting point)
  1. Data Cleaning → enable Correlation Analysis if you suspect duplicate features
     (runs on train after split)
  2. Feature Selection: Tree Based Feature Selection or Select K Best
  3. Dimensionality Reduction: None (keep names) or LDA / PCA to compare
  4. Compare results across pipeline runs

Workflow B — Multi-class with clear class structure
  1. Feature Selection: None or a fast supervised filter
  2. Dimensionality Reduction: Linear Discriminant Analysis
  3. Optionally compare with a tree-based Feature Selection + DR None

Workflow C — Large feature set, limited time
  1. Feature Selection: Variance Threshold (optional) then Select K Best
     or Mutual Information
  2. Dimensionality Reduction: None or PCA
  3. Only add RFE / Boruta if you need higher accuracy and can wait

Workflow D — Maximum thoroughness
  1. Data Cleaning → Correlation Analysis (optional; fitted on training folds inside CV)
  2. Feature Selection: Boruta or Sequential Forward Selection
  3. Dimensionality Reduction: compare LDA, Kernel PCA, and None
  4. Compare with Tree Based Feature Selection

────────────────────────────────────────────────────────────
KEY REMINDERS
────────────────────────────────────────────────────────────
• These are two sequential steps: Feature Selection then Dimensionality
  Reduction. Search tests every selected FS × DR pair.
• Supervised Feature Selection (Select K Best, tree-based methods, etc.) and
  LDA (Dimensionality Reduction) use your class labels and are preferred.
• Unsupervised DR (PCA, ICA, Kernel PCA) and Variance Threshold ignore labels
  — use them when you understand their purpose.
• Correlation Analysis (Data Cleaning) is an optional pre-filter fitted on the
  training folds inside CV,
  not a replacement for supervised Feature Selection.
• You can select multiple methods in each GUI panel — the search will test
  each combination and help you find what works best on your data.
• All methods listed here support multi-class classification in this
  application unless noted otherwise."""

    def _refresh_decision_guide_for_mode(self):
        """Show task-specific decision guide banner for all analysis modes."""
        bar = self.classification_decision_guide_bar
        label = self.decision_guide_label
        btn = self.decision_guide_btn
        if bar is None or label is None or btn is None:
            return

        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode not in ('classification', 'regression', 'survival', 'clustering'):
            bar.setVisible(False)
            return

        if mode == 'classification':
            label.setText(
                'Need help choosing feature selection or dimensionality reduction for classification?'
            )
            guide_handler = self.show_classification_decision_guide
        elif mode == 'regression':
            label.setText(
                'Need help choosing feature selection or dimensionality reduction for regression?'
            )
            guide_handler = self.show_regression_decision_guide
        elif mode == 'survival':
            label.setText(
                'Need help choosing a feature selection method for survival analysis?'
            )
            guide_handler = self.show_survival_decision_guide
        else:
            label.setText(
                'Need help choosing feature reduction for clustering?'
            )
            guide_handler = self.show_clustering_decision_guide

        try:
            btn.clicked.disconnect()
        except TypeError:
            pass
        btn.clicked.connect(guide_handler)
        bar.setVisible(True)

    @staticmethod
    def get_survival_decision_guide():
        """Plain-language guide for survival feature selection."""
        return """SURVIVAL ANALYSIS — FEATURE SELECTION GUIDE
For time-to-event data (duration + event / censoring)

────────────────────────────────────────────────────────────
ACTIVE METHODS IN SURVIVAL MODE
────────────────────────────────────────────────────────────
Recommended methods for survival tasks:

  1) Select K Best
  2) Recursive Feature Elimination (RFE)
  3) Cox-LASSO  (UI label; pipeline key remains Lasso / Coxnet path)
  4) Sequential Forward Selection
  5) Sequential Backward Selection

Pick one or more methods below based on speed vs. thoroughness.
On small cohorts, prefer Cox-LASSO or Select K Best — SFS/SBS with Cox can be very slow.

────────────────────────────────────────────────────────────
HOW EACH METHOD WORKS HERE
────────────────────────────────────────────────────────────
• Select K Best
  Uses a univariate CoxPH score (Harrell C-index) per feature.
  Survival labels include BOTH event and duration.

• Cox-LASSO (shown as Cox-LASSO; stored as Lasso)
  Uses a Cox-LASSO selector (Coxnet L1 path), with event-stratified CV alpha selection.
  Keeps top non-zero coefficient features.

• RFE
  Uses CoxPH as the estimator; features are ranked/eliminated by coefficient
  magnitude (|coef_|), not by C-index. Censoring is still used when fitting CoxPH.

• Sequential Forward / Sequential Backward
  Use CoxPH with survival C-index scoring to add/remove features.
  Costly on small n (nested CV); folds are reduced automatically with a warning.

────────────────────────────────────────────────────────────
RECOMMENDED ORDER
────────────────────────────────────────────────────────────
Tier 1 (start here):
  • Cox-LASSO
  • Select K Best

Tier 2 (refinement):
  • RFE
  • Sequential Forward Selection
  • Sequential Backward Selection

────────────────────────────────────────────────────────────
PRACTICAL WORKFLOWS
────────────────────────────────────────────────────────────
Workflow A — Fast baseline
  1) Select K Best
  2) Train survival models
  3) Compare against Cox-LASSO

Workflow B — Sparse robust baseline
  1) Cox-LASSO
  2) Train survival models
  3) Refine with RFE if needed

Workflow C — Thorough subset search
  1) Cox-LASSO or Select K Best for initial reduction
  2) Sequential Forward/Backward for fine tuning (avoid if n is small)

────────────────────────────────────────────────────────────
KEY REMINDERS
────────────────────────────────────────────────────────────
• Judge final quality by survival model metrics (C-index, calibration, Brier),
  not by selector score alone.
• Scaling is pipeline-dependent: test with and without scaling where possible.
• Keep feature-selection choices interpretable for clinical reporting.
• Optional Correlation Analysis is configured on the Data Cleaning step and
  is fitted on the training folds inside CV (not as a Feature Selection method)."""

    def show_survival_decision_guide(self):
        """Show the survival feature-selection decision guide."""
        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Survival Analysis — Feature Selection Guide')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(self.get_survival_decision_guide())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    @staticmethod
    def get_clustering_decision_guide():
        """Plain-language guide for clustering feature selection and dimensionality reduction."""
        return """CLUSTERING — FEATURE SELECTION & DIMENSIONALITY REDUCTION GUIDE
For unsupervised grouping (no label column)

────────────────────────────────────────────────────────────
WHAT IS DIFFERENT IN CLUSTERING MODE?
────────────────────────────────────────────────────────────
Clustering discovers groups of similar rows without using a target
column. Therefore only **unsupervised** preprocessing is allowed here.

Supervised selectors (Select K Best, RFE, Boruta, Lasso, Sequential
Forward/Backward, tree-based methods, etc.) are not suitable, because they need
class or outcome labels.

In Clustering these are **two sequential pipeline steps** (not alternatives):

  ① Feature Selection — remove noisy / redundant *original* features
    General (usable with all clustering models):
      1) None (keep all features after scale)
      2) Variance Threshold
      3) Correlation Thresholding
      4) Feature Agglomeration
    Specialized:
      5) Laplacian Score — Specific for DBSCAN / OPTICS / Spectral
         (forces Dimensionality Reduction = None)

  ② Dimensionality Reduction — compress remaining features
      1) None (skip)
      2) Principal Component Analysis
      3) Independent Component Analysis
      4) Kernel Principal Component Analysis (non-linear; rbf/poly/…)

Example order shown in the GUI:
  Raw → Correlation Thresholding(0.95) → Principal Component Analysis(5)

You may select several methods in each panel — search tests the Cartesian
product of Feature Selection × Dimensionality Reduction (illegal Laplacian×DR
pairs are skipped).

────────────────────────────────────────────────────────────
HOW EACH METHOD WORKS HERE
────────────────────────────────────────────────────────────
• Variance Threshold
  Removes near-constant columns (variance ≤ 0.01 in QuadML).
  Keeps original feature names; fast pre-filter before any clustering model.
  Does not look at cluster structure — only drops uninformative flat columns.
  Tip: runs after scaling in the Clustering pipeline, so constant columns are
  the main removals; it is still a good baseline method.

• Correlation Thresholding
  For each pair of features with |Pearson r| ≥ threshold (default 0.95),
  drops the less unique feature (higher average correlation with others).
  Keeps original names; reduces redundancy before distance/covariance models.
  Suitable for all clustering algorithms; especially helpful for K-Means, GMM,
  Agglomerative, Genie, and Birch. Still fine with DBSCAN/OPTICS/Spectral as
  clean-up, though Laplacian Score is more specialized for those.

• Feature Agglomeration
  Hierarchically clusters features and averages each group into one column
  (sklearn FeatureAgglomeration). Output names are AggFeat_1, AggFeat_2, …
  Use when many columns measure overlapping concepts and you want fewer inputs.
  Usable with all clustering models; choose Num of Clusters (number of groups).

• Laplacian Score (Specialized — Specific for DBSCAN / OPTICS / Spectral)
  Builds a k-NN affinity graph on samples, then ranks features by how smoothly
  they vary on that graph (lower score = better locality preservation).
  Keeps the top k original features. Prefer with density/spectral models;
  allowed with other models but not the first choice for K-Means/GMM alone.
  Important: when Laplacian Score is selected, Dimensionality Reduction is
  forced to None so neighbourhood structure is not recompressed by PCA/ICA.

• Principal Component Analysis (PCA) — Dimensionality Reduction step
  Builds orthogonal components that capture the most overall variance.
  Reduces dimensionality and collinearity — often helpful before K-Means,
  Agglomerative, or Spectral clustering on correlated clinical/lab data.
  Components are not directly interpretable as original variables.
  Typically run *after* Variance / Correlation selection.

• Independent Component Analysis (ICA) — Dimensionality Reduction step
  Separates mixed signals into statistically independent components
  (unsupervised). Useful when you suspect latent, non-Gaussian structure.
  Less common as a default than PCA for tabular clustering, but worth
  comparing when PCA clusters look poor.

• Kernel Principal Component Analysis (KernelPCA) — Dimensionality Reduction
  Non-linear PCA via kernels (default rbf; also poly / sigmoid / cosine).
  Use when clusters sit on a curved manifold that linear PCA/ICA miss.
  Cost grows with sample size (kernel matrix); keep Num of Components modest.
  Clustering-only — not shown in Classification / Regression.

────────────────────────────────────────────────────────────
START HERE — MATCH YOUR SITUATION
────────────────────────────────────────────────────────────

"I want a simple first pass on many columns"
  → Feature Selection: Variance Threshold
  → Dimensionality Reduction: None or PCA

"I have many near-duplicate / highly correlated columns"
  → Feature Selection: Correlation Thresholding
  → then optionally PCA if you accept component space

"I want fewer grouped features, not just dropped columns"
  → Feature Selection: Feature Agglomeration
  → Dimensionality Reduction: None (or PCA for further compression)

"Linear PCA looks weak; structure may be non-linear"
  → Feature Selection: Variance or Correlation first
  → Dimensionality Reduction: KernelPCA (rbf)

"I mainly care about DBSCAN, OPTICS, or Spectral structure"
  → Feature Selection: Laplacian Score (DR locked to None)

"I have many correlated features / multicollinearity"
  → Feature Selection: None or Correlation Thresholding
  → Dimensionality Reduction: PCA

"I suspect independent latent sources, not just variance"
  → Dimensionality Reduction: ICA (compare against PCA)

"I am not sure — want a fair comparison"
  → Select several FS and DR options; search ranks FS×DR×model by Silhouette

────────────────────────────────────────────────────────────
RECOMMENDED ORDER (MOST TO LEAST COMMON FOR CLUSTERING)
────────────────────────────────────────────────────────────
Tier 1 — start here:
  • Correlation / Variance (FS) then PCA (DR) when feature count is high
  • Variance Threshold or Correlation alone when you need original features

Tier 2 — compare when refining:
  • Feature Agglomeration (grouped features)
  • Laplacian Score (DBSCAN / OPTICS / Spectral shortlists)
  • ICA (specialised latent-structure experiments)
  • PCA with different n_components values via More Configs

────────────────────────────────────────────────────────────
PRACTICAL WORKFLOWS
────────────────────────────────────────────────────────────
Workflow A — Fast baseline
  1) Variance Threshold (or Correlation Thresholding)
  2) Standard Scaler (or Robust Scaler if outliers remain)
  3) K-Means or Agglomerative Clustering

Workflow B — High-dimensional / correlated data
  1) PCA (try several n_components in More Configs)
     or Correlation Thresholding if you must keep original columns
  2) Scaling (often Standard or Min-Max after PCA)
  3) Compare K-Means vs Spectral vs Agglomerative

Workflow C — Density / spectral focus
  1) Laplacian Score (Specialized)
  2) Robust or Standard Scaler
  3) DBSCAN, OPTICS, or Spectral Clustering

Workflow D — Thorough unsupervised search
  1) Enable General FS methods + PCA (and ICA if desired)
  2) Run Grid or Random search across clustering models
  3) Shortlist by Silhouette; confirm with Davies–Bouldin and plots
     (PCA/t-SNE scatter, silhouette chart)

────────────────────────────────────────────────────────────
PAIRING WITH SCALING & CLUSTERING MODELS
────────────────────────────────────────────────────────────
• Distance-based models (K-Means, Agglomerative, Spectral) are sensitive
  to feature scale — scaling is usually recommended unless you already
  reduced dimension with PCA on scaled data.
• DBSCAN / HDBSCAN use density in transformed space — try Robust Scaler
  or Standard Scaler with PCA when noise and outliers are present.
• After PCA or ICA, cluster in component space; interpret profiles using
  exported cluster-mean CSVs in Results / Visualization.

────────────────────────────────────────────────────────────
KEY REMINDERS
────────────────────────────────────────────────────────────
• There is no train/test split for clustering in this app — metrics are
  internal (Silhouette, Calinski–Harabasz, Davies–Bouldin).
• Judge pipelines by multiple metrics and visualization plots, not one
  score alone.
• LDA and all label-based selectors are intentionally unavailable here.
• Selecting multiple methods multiplies the search grid — use Random
  Search for large grids."""

    def show_clustering_decision_guide(self):
        """Show the clustering feature-selection decision guide."""
        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Clustering — Feature Selection Guide')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(self.get_clustering_decision_guide())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    @staticmethod
    def get_regression_decision_guide():
        """Plain-language guide for regression feature selection and dimensionality reduction."""
        return """REGRESSION FEATURE SELECTION & DIMENSIONALITY REDUCTION — DECISION GUIDE
For continuous numeric target (regression) tasks

────────────────────────────────────────────────────────────
WHAT ARE THESE STEPS?
────────────────────────────────────────────────────────────
Regression predicts a continuous outcome (e.g. age, dose, biomarker level).
These are **two sequential pipeline steps** (not alternatives):

  ① Feature Selection — keep original columns that best predict the target
  ② Dimensionality Reduction — combine or compress remaining columns
     (None, PCA, ICA, Kernel PCA)

  • Optional Correlation Analysis (Data Cleaning step) — remove nearly
    duplicate columns, fitted on the training folds inside CV, before selection

Your pipeline uses regression-specific scoring automatically (e.g. f_regression,
Random Forest Regressor, LassoCV, mutual_info_regression). You may select
several methods in each panel — search tests the Cartesian product of
Feature Selection × Dimensionality Reduction.

────────────────────────────────────────────────────────────
START HERE — MATCH YOUR SITUATION
────────────────────────────────────────────────────────────

"I want sparse linear feature selection for regression"
  → Lasso
    Uses L1-regularised regression (LassoCV) — the natural choice when you
    expect a linear relationship and want a small, interpretable feature set.

"I want a strong general-purpose method for complex data"
  → Tree Based Feature Selection, Boruta, RFE, or Select from Model
    These train a Random Forest Regressor and rank features by predictive
    importance. They handle non-linear patterns and feature interactions.

"I need a quick first pass on many features"
  → Select K Best or Mutual Information
    Fast statistical scoring against your continuous target. Select K Best
    uses correlation-style F-tests; Mutual Information also captures
    non-linear relationships.

"I have multicollinearity or duplicate columns"
  → On the Data Cleaning step, enable Correlation Analysis, then add a
    supervised Feature Selection method
    Removes redundant features; fitted on the training folds inside CV
    (same drops on test/external). Pearson suits linear redundancy;
    Spearman suits monotone relationships. Always pair with Lasso, Select K
    Best, or a tree-based method — correlation alone does not rank features
    by predictive power.

"I mainly want dimensionality reduction, not feature picking"
  → Principal Component Analysis (PCA)
    Creates variance-based components. Common before linear regression when
    you have many correlated inputs. Does not use the target directly.

"I want the most thorough search and can wait longer"
  → Sequential Forward Selection or Sequential Backward Selection
    Greedy subset search with Ridge + 2-fold CV. Still slow on large feature
    sets — prefer SFS, keep Num of Features small, or pre-filter first.

────────────────────────────────────────────────────────────
DIMENSIONALITY REDUCTION — RANKED FOR REGRESSION
────────────────────────────────────────────────────────────

1. Principal Component Analysis (PCA) — RECOMMENDED
   What it does: Builds orthogonal components that capture the most variance.
   Best when: Many correlated features, multicollinearity, or you need fewer
   dimensions before linear regression.
   Limitation: Components are not optimised for predicting y; interpretability
   of original feature names is reduced.

2. Independent Component Analysis (ICA) — SPECIALISED
   What it does: Separates independent non-Gaussian sources (unsupervised).
   Best when: Signal-mixing or blind source separation style problems.
   Limitation: Uncommon as a first choice for standard tabular regression.

3. Kernel Principal Component Analysis (Kernel PCA) — NON-LINEAR
   What it does: PCA in a kernel-induced feature space (rbf, poly, …).
   Best when: Non-linear structure that linear PCA would miss.
   Limitation: Components are not original feature names; kernel/hyperparameters
   matter. Use after scaling.

4. Linear Discriminant Analysis (LDA) — DO NOT USE FOR REGRESSION
   What it does: Supervised class separation (classification only).
   Best when: Not applicable — your target must be categorical classes.
   Limitation: This application blocks LDA for regression. Selecting it will
   cause an error. Use Lasso, PCA, or tree-based methods instead.

────────────────────────────────────────────────────────────
FEATURE SELECTION — RANKED FOR REGRESSION (highest → lowest)
────────────────────────────────────────────────────────────

TIER 1 — STRONGLY RECOMMENDED
──────────────────────────────
1. Lasso
   What it does: L1-penalised regression (LassoCV) — coefficients shrink to
   zero, giving automatic feature selection.
   Best when: Linear or approximately linear relationships; you want sparsity
   and interpretable original features.
   Limitation: Assumes linear structure; scale your features (scaling step).

2. Tree Based Feature Selection
   What it does: Random Forest Regressor importance → keeps top features
   (fast profile: 50 trees, max_depth=10, max_samples=0.5).
   Best when: Non-linear effects, interactions, robust default for regression.
   Limitation: Slower than filter methods; shallower/faster RF may be less
   stable than a full RF(100) on very noisy data.

3. Boruta
   What it does: Finds all features more important than random shadow features.
   Best when: Thorough, conservative selection with Random Forest Regressor.
   Limitation: Computationally expensive; may retain many features.

4. Recursive Feature Elimination (RFE)
   What it does: Iteratively drops weakest features using a regressor model.
   Best when: Wrapper-style refinement with Random Forest Regressor.
   Limitation: Expensive; can be unstable on small datasets.

5. Select from Model
   What it does: Random Forest Regressor importance with mean threshold.
   Best when: Similar to Tree Based with flexible cut-off behaviour.
   Limitation: Same general cost as other tree-based wrappers.

TIER 2 — STRONG PRACTICAL CHOICES
─────────────────────────────────
6. Mutual Information
   What it does: Scores non-linear dependence between each feature and y.
   Best when: Suspected non-linear target relationships; keeps feature names.
   Limitation: Slower than Select K Best.

7. Select K Best
   What it does: ANOVA F-test (f_regression) — fast linear association filter.
   Best when: Quick baseline, large p, interpretable features.
   Limitation: Treats features independently; misses interactions.

8. Sequential Forward Selection / Sequential Backward Selection
   What it does: Greedy subset search with Ridge and 2-fold CV.
   Best when: Moderate feature count and maximum subset quality.
   Limitation: Very slow as dimensionality grows; prefer SFS over SBS on
   wide data; linear Ridge may miss strong non-linear effects.

TIER 3 — USEFUL BUT MORE LIMITED
────────────────────────────────
9. Select Percentile
   What it does: Keeps top X% by f_regression score.
   Best when: Proportional selection without fixing k.
   Limitation: Less precise than setting k directly.

10. Variance Threshold
    What it does: Drops near-constant columns only (ignores target).
    Best when: Obvious clean-up before Lasso or Select K Best.
    Limitation: Cannot rank predictive features alone.

────────────────────────────────────────────────────────────
OPTIONAL PRE-FILTER (Data Cleaning step — not a Feature Selection method)
────────────────────────────────────────────────────────────
Correlation Analysis (Pearson / Spearman)
  What it does: Pre-filter to drop redundant columns using feature–feature
  correlation. Configured on Data Cleaning; fitted on the training folds
  inside CV (same drops on test/external).
  Best when: Pairs of features are almost duplicates.
  Limitation: Use with a supervised method; not a standalone selector.

────────────────────────────────────────────────────────────
RECOMMENDED WORKFLOWS
────────────────────────────────────────────────────────────

Workflow A — General regression (good starting point)
  1. Data Cleaning → Correlation Analysis (optional, if redundant columns
     suspected; train only after split)
  2. Lasso or Tree Based Feature Selection
  3. Compare pipeline runs

Workflow B — Linear model focus (e.g. with linear regression)
  1. Scaling step (important for Lasso)
  2. Lasso or Select K Best
  3. Optionally PCA if severe multicollinearity remains

Workflow C — Large feature set, limited time
  1. Variance Threshold (optional)
  2. Select K Best or Mutual Information
  3. Add RFE / Boruta only if you need higher accuracy

Workflow D — Maximum thoroughness
  1. Data Cleaning → Correlation Analysis (optional; fitted on training folds inside CV)
  2. Boruta or Sequential Forward Selection
  3. Compare with Lasso and Tree Based Feature Selection

────────────────────────────────────────────────────────────
KEY REMINDERS
────────────────────────────────────────────────────────────
• Lasso is a top choice for regression in this pipeline — unlike classification,
  where tree-based methods often rank higher.
• LDA is for classification only — do not select it for regression.
• PCA and ICA are dimensionality reduction, not target-driven selection.
• Correlation Analysis (Data Cleaning) is an optional pre-filter fitted on the
  training folds inside CV —
  pair it with Lasso, Select K Best, or tree-based methods.
• Feature scaling strongly affects Lasso and PCA — configure the Scaling step.
• You can select multiple methods — the search tests combinations and reports
  what works best on your data."""

    def show_regression_decision_guide(self):
        """Show the regression feature-selection decision guide."""
        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle(
            'Regression Feature Selection & Dimensionality Reduction — Decision Guide'
        )
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(self.get_regression_decision_guide())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def show_classification_decision_guide(self):
        """Show the classification feature-selection decision guide."""
        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Classification Feature Selection — Decision Guide')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(self.get_classification_decision_guide())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def show_feature_method_info(self, method):
        """Show information dialog for feature selection method"""
        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle(f"Feature Selection Method: {method}")
        info_dialog.setModal(False)
        info_dialog.setFixedSize(600, 500)
        
        layout = QVBoxLayout(info_dialog)
        
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont("Arial", 9))
        text_display.setObjectName('InfoDialogText')
        
        # Method-specific information
        method_info = self.get_feature_method_description(method)
        text_display.setPlainText(method_info)
        
        layout.addWidget(text_display)
        
        # Create link section
        link_layout = QHBoxLayout()
        link_label = QLabel("For more information:")
        link_label.setFont(QFont("Arial", 10))
        link_layout.addWidget(link_label)
        
        link_button = QPushButton("link")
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
        
        link = self.get_feature_method_link(method)
        
        def open_link():
            QDesktopServices.openUrl(QUrl(link))
        
        link_button.clicked.connect(open_link)
        link_layout.addWidget(link_button)
        link_layout.addStretch()

        layout.addLayout(link_layout)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton("OK")
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)
        
        info_dialog.show()

    def get_feature_method_description(self, method):
        """Get detailed description for feature selection method"""
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode == 'survival':
            survival_descriptions = {
                'None': """None (Survival): keep every feature after imputation and scaling.

Key Points:
- No reduction — the survival model uses all remaining columns
- Duration and event columns are never treated as features
- Use this when the table is already curated (or you want a keep-all baseline)

Parameters:
- None

Advantages:
- Simple, reproducible keep-all baseline
- Interpretability explains every modeled feature

Disadvantages:
- Wide tables make Kernel SHAP / SurvSHAP slower
- No automatic removal of weak or collinear predictors""",
                'Select K Best': """Select K Best (Survival): ranks features by a univariate CoxPH score.

Key Points:
- Each feature is evaluated with a one-feature CoxPH model
- Ranking score is Harrell C-index (survival-aware)
- Uses both event and duration labels

Parameters:
- k: Number of top-ranked features to keep

Default Values:
- k = 5 (default) or max (all available features)

Advantages:
- Fast baseline filter for survival tasks
- Keeps original feature names
- Much better aligned than generic f_regression for time-to-event data

Disadvantages:
- Univariate (does not model feature interactions)
- Should be validated by downstream survival model metrics""",
                'Lasso': """Cox-LASSO (Survival): sparse Coxnet L1 feature selection.

Key Points:
- UI label: Cox-LASSO (pipeline method key remains \"Lasso\")
- Uses Coxnet L1 path (Cox proportional hazards with LASSO penalty)
- Cross-validates alpha with event-stratified folds when events allow
  (falls back to plain K-Fold with a warning if stratification is impossible)
- Selects sparse non-zero coefficient features (refuses fake top-k if all coefs are zero)
- Survival-aware objective for time-to-event modeling

Parameters:
- max_features: Upper cap on selected features

Default Values:
- max_features = 5 (default) or max (all available features)

Advantages:
- Sparse, clinically interpretable feature sets
- Strong default for Cox-style survival pipelines

Disadvantages:
- More expensive than simple filters
- Performance depends on scaling/regularization path""",
                'Recursive Feature Elimination': """Recursive Feature Elimination (Survival): wrapper selection using a CoxPH estimator.

Key Points:
- Iteratively removes the weakest features
- Ranking uses CoxPH coefficient magnitude (|coef_|), not C-index
- CoxPH is still fit with censored survival labels (event + duration)

Parameters:
- n_features_to_select: Number of features to keep

Default Values:
- n_features_to_select = 5 (default) or max (all available features)

Advantages:
- Produces refined subsets for survival models
- More interaction-aware than pure univariate filters

Disadvantages:
- Computationally heavier than Select K Best
- Greedy elimination may miss a globally optimal subset
- Does not directly optimize Harrell C-index (use SFS/SBS for that)""",
                'Sequential Forward Selection': """Sequential Forward Selection (Survival): greedy subset construction with CoxPH + survival C-index scorer.

Key Points:
- Starts from empty set, adds features one-by-one
- Selection criterion is survival C-index

Parameters:
- n_features_to_select: Number of features to keep

Default Values:
- n_features_to_select = 5 (default) or max (all available features)

Advantages:
- Interpretable subset search
- Survival-aware scoring

Disadvantages:
- Can be slow on wide datasets
- Especially costly on small cohorts (nested CV + Cox); folds auto-reduced with a warning
- Greedy search may miss better combinations""",
                'Sequential Backward Selection': """Sequential Backward Selection (Survival): greedy subset pruning with CoxPH + survival C-index scorer.

Key Points:
- Starts from full set, removes features one-by-one
- Selection criterion is survival C-index
- Especially costly on small cohorts (nested CV + Cox); folds auto-reduced with a warning

Parameters:
- n_features_to_select: Number of features to keep

Default Values:
- n_features_to_select = 5 (default) or max (all available features)

Advantages:
- Can preserve stronger initial context than forward selection
- Survival-aware scoring

Disadvantages:
- Often slower than forward selection
- Greedy search may miss globally optimal subset""",
            }
            if method in survival_descriptions:
                return survival_descriptions[method]
        descriptions = {
            'None': """None: keep every feature after imputation and scaling.

Key Points:
- Identity step — no ranking, no k, no components
- The model sees the same columns that left Scaling
- Use when the dataset is already curated, or as a keep-all baseline next to SKB/RFE

Parameters:
- None

Advantages:
- Simple keep-all pipelines
- Interpretability CSVs contain all modeled features

Disadvantages:
- Does not drop weak or redundant predictors
- SHAP / LIME runtime grows with column count""",
            'Principal Component Analysis': """Principal Component Analysis (PCA) is a dimensionality reduction technique that transforms the original features into new principal components.

Key Points:
- Creates new features (principal components) that are linear combinations of original features
- Reduces dimensionality while preserving maximum variance
- Useful for visualization and noise reduction
- Components are ordered by explained variance (PC1 captures the most variance, then PC2, and so on)

Component selection (inline on the method card):

Num_Components (fixed count):
- You choose exactly how many principal components to keep (e.g. 5, or max for all available).
- sklearn uses PCA(n_components=5) or PCA(n_components=max).
- Best when you want a fixed output size for downstream models.

Explained Variance:
- You choose a target percentage of total variance to retain (e.g. 98%).
- PCA keeps the smallest number of components whose cumulative explained variance reaches that target.
- Example: with 98%, if the first 7 components together explain 98% of the variance in the training data, PCA keeps 7 components (not necessarily 98 components).
- sklearn receives this as a fraction: 98% → n_components=0.98.
- The actual component count is decided from the data at fit time, so it can differ between datasets.
- Best when you want dimensionality to adapt automatically while controlling how much information is preserved.

What is explained variance?
- Each principal component accounts for a share of the total spread (variance) in the scaled feature matrix.
- Explained variance for one component = (variance along that component) / (total variance across all components).
- Cumulative explained variance = sum of explained variance for PC1 + PC2 + … up to the last kept component.
- A higher target (e.g. 98%) keeps more components and preserves more information; a lower target (e.g. 90%) is more aggressive compression.

Default Values:
- Num_Components: 5 (or max)
- Explained Variance: 95%

Advantages:
- Reduces dimensionality effectively
- Explained Variance mode adapts the component count to the data
- Helps with visualization and noise reduction
- Removes multicollinearity

Disadvantages:
- Loses interpretability of original features
- May lose important information if variance is not the right criterion
- Sensitive to feature scaling (use scaling before PCA)""",
            
            'Select K Best': """SelectKBest selects the k best features based on statistical tests.

Key Points:
- k: Number of features to select (user-configurable)
- score_func: f_classif, chi2, mutual_info_classif (auto-optimized by search loop)
- Uses statistical tests to rank features
- Selects top k features based on scores
- Multiple scoring functions available

Parameters:
- k: Number of features to select (user-configurable)
- score_func: Statistical test to use (f_classif, chi2, mutual_info_classif)

Default Values:
- k = 5 (default) or max (all available features)
- score_func = f_classif

Note: The score_func parameter is automatically optimized by the search algorithms to find the best statistical test for optimal performance. Users can configure the number of features (k) to select, while the system tests all available score functions to find the best one.

Advantages:
- Simple and interpretable
- Fast computation
- Multiple statistical tests available
- Preserves original features
- Auto-optimized score function selection

Disadvantages:
- Assumes features are independent
- May miss important feature interactions
- Sensitive to choice of k""",
            
            'Recursive Feature Elimination': """Recursive Feature Elimination (RFE) recursively removes features and builds a model on those features that remain.

Key Points:
- Uses RandomForestClassifier for optimal performance
- Recursively removes least important features
- Requires an estimator with feature_importances_ or coef_
- Automatically uses RandomForestClassifier (n_estimators=100)

Parameters:
- n_features_to_select: Number of features to select

Default Values:
- n_features_to_select = 5 (default) or max (all available features)
- estimator = RandomForestClassifier (n_estimators=100, auto)

Note: The estimator parameter is automatically set to RandomForestClassifier (n_estimators=100) for optimal feature selection performance and reliability.

Advantages:
- Uses model performance for feature selection
- Can capture feature interactions
- Model-specific feature importance
- More sophisticated than filter methods

Disadvantages:
- Computationally expensive
- Depends on choice of estimator
- May be unstable with small datasets""",
            
            'Select Percentile': """SelectPercentile selects features based on percentile of the highest scores.

Key Points:
- Similar to SelectKBest but uses percentile
- Selects features above a certain percentile threshold
- Useful when you want to select a proportion of features

Parameters:
- percentile: Percentile threshold for feature selection
- score_func: Statistical test to use

Default Values:
- percentile = 20 (selects top 20% of features)
- score_func = f_classif

Advantages:
- Adaptive to dataset size
- Proportion-based selection
- Multiple statistical tests available
- Simple to understand

Disadvantages:
- May select too many or too few features
- Depends on data distribution
- Assumes features are independent""",
            
            'Select from Model': """SelectFromModel selects features based on importance weights from a fitted model.

Key Points:
- Uses RandomForestClassifier for optimal feature importance
- Automatically uses threshold='mean' for balanced selection
- More flexible than RFE
- Automatically uses RandomForestClassifier (n_estimators=100)

Parameters:
- max_features: Maximum number of features to select

Default Values:
- max_features = 5 (default) or max (all available features)
- threshold = mean (auto)
- estimator = RandomForestClassifier (n_estimators=100, auto)

Note: The threshold parameter is automatically set to 'mean' and the estimator is automatically set to RandomForestClassifier (n_estimators=100) for optimal feature selection performance and reliability.

Advantages:
- Model-specific feature selection
- Uses RandomForest for robust feature importance
- More flexible than RFE
- Can capture feature interactions

Disadvantages:
- Requires pre-fitted model
- Depends on model choice
- May be computationally expensive""",
            
            'Boruta': """Boruta is an all-relevant feature selection algorithm that finds all features that are relevant to the target variable.

Key Points:
- Creates shadow features by permuting original features (re-shuffled each iteration)
- Each iteration, a feature scores a "hit" when its Random Forest importance beats the best shadow feature
- Binomial tests on the hit counts mark each feature confirmed, tentative or rejected
- Only confirmed features are kept
- If none is confirmed but some are tentative, Boruta re-runs with 200 iterations and no
  early stopping to resolve them
- If still none is confirmed, the pipeline is skipped (re-run with Feature Selection
  "None" or another method)
- Implemented with BorutaPy

Parameters (fixed in QuadML):
- Random Forest with depth 7 (BorutaPy recommends depth 3-7); number of trees set automatically
- max_iter: maximum number of iterations
- Early stopping: stops when no feature changes status for 20 iterations

Default Values:
- max_iter = 100, max_depth = 7, early stopping after 20 unchanged iterations

Advantages:
- Finds all relevant features
- Robust to noise
- Handles feature interactions
- Less prone to overfitting

Disadvantages:
- Computationally expensive
- May select too many features
- Requires careful parameter tuning""",
            
            'Mutual Information': """Mutual Information measures the mutual dependence between features and target variable.

Key Points:
- Measures how much information one variable provides about another
- Captures both linear and non-linear relationships
- Based on information theory

Parameters:
- k: Number of features to select (e.g., k=20 means select the top 20 features with highest mutual information scores)

Default Values:
- k = 5 (default) or max (all available features)

Advantages:
- Captures non-linear relationships
- Model-agnostic
- Robust to outliers
- Information-theoretic approach

Disadvantages:
- Computationally expensive
- Requires discretization for continuous variables
- May be sensitive to binning strategy""",
            
            'Lasso': """Lasso (Least Absolute Shrinkage and Selection Operator) uses L1 regularization for feature selection.

Key Points:
- Uses L1 penalty to encourage sparsity
- Automatically performs feature selection
- Linear model with regularization

Parameters:
- max_features: Maximum number of features to select

Default Values:
- max_features = 5 (default) or max (all available features)

Advantages:
- Automatic feature selection
- Handles multicollinearity
- Sparse solutions
- Well-understood regularization

Disadvantages:
- Assumes linear relationships
- Sensitive to feature scaling
- May not capture non-linear relationships""",
            
            'Variance Threshold': """Variance Threshold removes features with very low variance.

Overview:
In QuadML, this filter keeps columns whose variance is strictly greater than 0.01 and
drops near-constant features. It is unsupervised and does not use cluster labels or a
target column. In Clustering it appears under Feature Selection → General.

How it works here:
1. After imputation and scaling, each feature’s variance is computed.
2. Features with variance ≤ 0.01 are removed.
3. Surviving columns keep their original names.

Key Points:
- Simple filter method (not a ranker of “important” cluster features)
- Removes constant or near-constant noise columns
- Threshold is fixed in code (not user-configurable)
- Safe with every clustering model

Parameters:
- No user-configurable parameters

Default Values:
- threshold = 0.01 (automatic)

When to use:
- First clean-up when you have many flat or almost-constant columns
- Baseline pipelines before K-Means, Agglomerative, GMM, DBSCAN, etc.

When not to rely on it alone:
- It does not remove collinear duplicates (use Correlation Thresholding or PCA)
- It does not optimize for density/manifold structure (see Laplacian Score)

Advantages:
- Fast and easy to understand
- Preserves interpretability of remaining original features
- Reduces noise before distance-based clustering

Disadvantages:
- May remove weakly varying but still useful features
- Sensitive to the scale of features (pipeline order matters)
- Not sufficient when the main problem is redundancy or high dimension""",

            'Correlation Thresholding': """Correlation Thresholding removes redundant / collinear features.

Overview:
This unsupervised filter finds pairs of features with high absolute Pearson correlation
and drops one feature from each pair so the remaining set is less redundant. In Clustering
it is listed under Feature Selection → General (usable with all clustering models).

How it works here:
1. Compute the pairwise correlation matrix on the (imputed/scaled) feature matrix.
2. For every pair with |r| ≥ threshold, drop the feature that is on average more
   correlated with all other features (keeps the more “unique” column).
3. Repeat until no remaining pair exceeds the threshold.
4. Original feature names are kept for survivors.

Key Points:
- Filter method — selects a subset of original columns
- Unsupervised (no labels required)
- Default cutoff is strict (0.95) so mainly near-duplicates are removed
- Suitable for all clustering algorithms; most helpful for distance / covariance models

Parameters:
- threshold: Absolute correlation cutoff (typical range 0.8–0.99)

Default Values:
- threshold = 0.95

When to use:
- Many lab/clinical columns that measure almost the same thing
- Before K-Means, GMM, Agglomerative, Genie, or Birch when multicollinearity is high
- When you must keep interpretable original features (unlike PCA)

Clustering pairing:
- Good general pair with every model
- Especially useful for K-Means / GMM / hierarchical methods
- Still OK with DBSCAN / OPTICS / Spectral as clean-up; for local structure prefer
  Laplacian Score

Advantages:
- Reduces redundancy without leaving original-feature space
- Fast on moderate feature counts
- Easy to explain in reports (“dropped collinear duplicates”)

Disadvantages:
- Only pairwise (does not model multi-feature linear combinations like PCA)
- Threshold choice is dataset-dependent
- Very correlated but complementary features may still be dropped""",

            'Feature Agglomeration': """Feature Agglomeration groups similar features into a smaller set of aggregated columns.

Overview:
Instead of dropping features, this method clusters features that behave alike and replaces
each group with a single aggregated feature (sklearn FeatureAgglomeration). In Clustering
it is listed under Feature Selection → General (usable with all clustering models).

How it works here:
1. Treat each column as a vector across samples.
2. Hierarchically cluster features by similarity.
3. Reduce to Num of Clusters aggregated outputs (typically means within each feature group).
4. Output columns are named AggFeat_1, AggFeat_2, … (not original names).

Key Points:
- Unsupervised feature grouping / reduction
- Keeps information from correlated blocks instead of discarding one side of a pair
- Num of Clusters controls how compact the representation is
- Works with all clustering models in the search grid

Parameters:
- Num of Clusters: Number of aggregated feature groups to keep
  (enter a positive integer or max; capped by available columns at fit time)

Default Values:
- Num of Clusters = 5 (or your More Configs / inline value)

When to use:
- Many overlapping measurements of the same underlying concept
- You want fewer inputs but still a structured grouping of variables
- Complementary alternative to Correlation Thresholding (merge vs drop)

When to prefer something else:
- You need original column names for clinical interpretation → Variance / Correlation
- You want variance-maximizing orthogonal axes → PCA

Advantages:
- Handles groups of related variables cleanly
- Often more stable than keeping all collinear originals
- Usable as a general pre-step for any clustering algorithm

Disadvantages:
- Aggregates are less directly interpretable than raw features
- Requires choosing Num of Clusters
- Hierarchical feature clustering can be slower with very wide matrices""",

            'Laplacian Score': """Laplacian Score keeps features that preserve local neighbourhood structure.

Overview:
Laplacian Score is an unsupervised filter that prefers features varying smoothly among
nearby samples (on a nearest-neighbour graph). Features that jump randomly between
neighbours score worse. In Clustering it appears under Feature Selection → Specialized
with the title: Specific for DBSCAN / OPTICS / Spectral.

How it works here:
1. Build a k-nearest-neighbour graph on the samples (after impute/scale).
2. Form a heat-kernel affinity matrix and the graph Laplacian.
3. For each feature, compute the Laplacian score (lower is better locality preservation).
4. Keep the k best (lowest-scoring) original features.

Key Points:
- Filter method — returns a subset of original columns
- Designed for manifold / density structure, not just global variance
- Clustering-only method in QuadML (hidden in Classification / Regression / Survival)
- Specialized pairing is shown in the checkbox title

Parameters:
- k: Number of features to keep (positive integer or max)

Default Values:
- k = 5 (or your More Configs / inline value)
- n_neighbors = 5 (internal graph construction)

When to use:
- Shortlisting DBSCAN, OPTICS, or Spectral Clustering pipelines
- Data where local neighbourhoods matter more than global variance
- After scaling, when you want interpretable original features (not PCA axes)

When not to use as first choice:
- Pure centroid / mixture workflows (K-Means, GMM) where Variance, Correlation,
  Feature Agglomeration, or PCA are usually clearer baselines

Advantages:
- Aligns feature choice with density / spectral clustering goals
- Keeps original feature names
- Complements (does not replace) Variance and Correlation filters

Disadvantages:
- More computationally expensive than simple filters
- Graph quality depends on scaling, sample size, and neighbour count
- Not a substitute for tuning DBSCAN eps / OPTICS xi""",
            
            'Sequential Forward Selection': """Sequential Forward Selection adds features one by one to find the best subset.

Key Points:
- Starts with an empty set and greedily adds features
- Evaluates candidates with cross-validation (cv = 2 for classification/regression)
- Uses a fast linear estimator (not Random Forest):
    if binary classification → LogisticRegression(solver=liblinear)
    if multiclass classification → LogisticRegression(solver=lbfgs)
    if regression → Ridge
- Survival mode is separate: CoxPH + C-index (not changed by the class/reg speed path)

WARNING — RUNTIME:
This is a wrapper method. Runtime grows with the number of input features ×
steps × CV folds. Prefer a small "Num of Features", prefer SFS over SBS on
wide data, and consider a fast filter (Select K Best / Mutual Information)
before sequential search. A red warning appears under the Feature Selection
Algorithms section when this method is enabled.

Parameters:
- n_features_to_select: Number of features to select

Default Values:
- n_features_to_select = 5 (default) or max (all available features)
- cv = 2 (classification / regression)
- estimator chosen at fit time from the binary / multiclass / regression rules above

Advantages:
- Interpretable greedy subset search
- Uses model performance (not only univariate scores)
- Much faster than the old RF-based sequential search

Disadvantages:
- Still much slower than filter methods (Select K Best, etc.)
- Greedy search may miss a globally optimal subset
- Linear estimator may miss strong non-linear interactions""",
            
            'Sequential Backward Selection': """Sequential Backward Selection removes features one by one to find the best subset.

Key Points:
- Starts with all features and greedily removes them
- Evaluates candidates with cross-validation (cv = 2 for classification/regression)
- Uses a fast linear estimator (not Random Forest):
    if binary classification → LogisticRegression(solver=liblinear)
    if multiclass classification → LogisticRegression(solver=lbfgs)
    if regression → Ridge
- Survival mode is separate: CoxPH + C-index (not changed by the class/reg speed path)

WARNING — RUNTIME:
Usually slower than Sequential Forward Selection on wide datasets because it
starts from the full feature set. Prefer SFS when possible; keep "Num of
Features" small; avoid selecting many pipeline combinations that all include
SBS. A red warning appears under the Feature Selection Algorithms section
when this method is enabled.

Parameters:
- n_features_to_select: Number of features to select

Default Values:
- n_features_to_select = 5 (default) or max (all available features)
- cv = 2 (classification / regression)
- estimator chosen at fit time from the binary / multiclass / regression rules above

Advantages:
- Interpretable greedy subset pruning
- Uses model performance (not only univariate scores)
- Much faster than the old RF-based sequential search

Disadvantages:
- Often slower than SFS when the feature count is large
- Greedy search may miss a globally optimal subset
- Linear estimator may miss strong non-linear interactions""",
            
            'Tree Based Feature Selection': """Tree-based feature selection uses tree model importance via SelectFromModel.

Key Points:
- Fits a Random Forest once, then keeps the top features by importance
- Classification → RandomForestClassifier; regression → RandomForestRegressor
- Uses a fast RF profile (not the heavier RF(100) defaults):
    n_estimators = 50
    max_depth = 10
    max_samples = 0.5
    n_jobs = 1  (respects QuadML CPU/RAM budget)
- Keeps original feature names

Parameters:
- max_features: Maximum number of features to select

Default Values:
- max_features = 5 (default) or max (all available features)
- estimator = RandomForest with the fast profile above

Note: Select from Model and Boruta keep their own estimator settings.
TreeFS is not available in Survival mode.

Advantages:
- Captures non-linear relationships and interactions
- Much faster than sequential wrappers (SFS/SBS)
- Faster than a full RF(100) TreeFS while remaining useful for ranking
- Interpretable original feature names

Disadvantages:
- Still slower than simple filters (Select K Best, Mutual Information)
- Shallower/faster forest may be less stable on very noisy data
- Not available for Survival Analysis""",
            
            'Independent Component Analysis': """Independent Component Analysis (ICA) is a dimensionality reduction technique that separates independent sources from mixed signals.

Key Points:
- Separates independent, non-Gaussian sources
- Useful for signal processing and blind source separation
- Creates independent components rather than orthogonal ones
- Good for finding hidden factors in data

Parameters:
- n_components: Number of independent components to extract

Default Values:
- n_components = 5 (default) or max (all available features)
- random_state = 42 (for reproducibility)
- max_iter = 1000 (maximum iterations)

Advantages:
- Finds independent sources
- Good for non-Gaussian data
- Useful for signal separation
- Can reveal hidden patterns

Disadvantages:
- Assumes non-Gaussian sources
- May not converge with poor initialization
- Sensitive to scaling
- Computationally expensive""",

            'Kernel Principal Component Analysis': """Kernel Principal Component Analysis (KernelPCA) is a non-linear dimensionality reduction method (Classification, Clustering, and Regression).

Key Points:
- Extends PCA with kernels so curved structure can be captured
- Default kernel is rbf; also poly, sigmoid, and cosine
- Classification / Regression: component columns are labeled like age(KPCA1) — original feature plus kernel component index
- Clustering output columns stay KPC1, KPC2, …
- Cost scales with the number of samples (kernel matrix)

Parameters:
- n_components: Number of kernel principal components
- kernel: Kernel type (rbf, poly, sigmoid, cosine)

Default Values:
- n_components = 5 (default) or max
- kernel = rbf

Advantages:
- Finds non-linear patterns that linear PCA/ICA miss
- Same sklearn Pipeline fit/transform pattern as PCA

Disadvantages:
- Slower and more memory-heavy than PCA on large samples
- Components are less interpretable than original features
""",
            
            'Linear Discriminant Analysis': """Linear Discriminant Analysis (LDA) is a supervised dimensionality reduction technique that maximizes class separation.

Key Points:
- Supervised method that uses class labels
- Maximizes between-class variance while minimizing within-class variance
- Creates linear combinations of features for optimal class separation
- Number of components limited by number of classes

Parameters:
- n_components: Number of discriminant components (max = n_classes - 1)

Default Values:
- n_components = 5 (default) or max (all available features, capped by n_classes - 1)

Advantages:
- Supervised approach uses class information
- Maximizes class separability
- Good for classification tasks
- Preserves class structure

Disadvantages:
- Requires labeled data
- Limited to n_classes - 1 components
- Assumes Gaussian distributions
- Sensitive to outliers"""
        }
        
        return descriptions.get(method, f"No detailed information available for {method}")
        

    def get_feature_method_link(self, method):
        """Get external link for feature selection method"""
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode == 'survival':
            survival_links = {
                # Survival Lasso is implemented via Coxnet, not sklearn Lasso
                'Lasso': 'https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.linear_model.CoxnetSurvivalAnalysis.html',
                # Survival Select K Best uses univariate CoxPH scoring
                'Select K Best': 'https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.linear_model.CoxPHSurvivalAnalysis.html',
                'Recursive Feature Elimination': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html',
                'Sequential Forward Selection': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html',
                'Sequential Backward Selection': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html',
            }
            if method in survival_links:
                return survival_links[method]
        links = {
            'Principal Component Analysis': 'https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html',
            'Select K Best': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html',
            'Recursive Feature Elimination': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html',
            'Select Percentile': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectPercentile.html',
            'Select from Model': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html',
            'Boruta': 'https://github.com/scikit-learn-contrib/boruta_py',
            'Mutual Information': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html',
            'Lasso': 'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html',
            'Variance Threshold': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.VarianceThreshold.html',
            'Correlation Thresholding': 'https://scikit-learn.org/stable/modules/feature_selection.html',
            'Feature Agglomeration': 'https://scikit-learn.org/stable/modules/generated/sklearn.cluster.FeatureAgglomeration.html',
            'Laplacian Score': 'https://scikit-learn.org/stable/modules/feature_selection.html',
            'Sequential Forward Selection': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html',
            'Sequential Backward Selection': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html',
            'Tree Based Feature Selection': 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html',
            'Independent Component Analysis': 'https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FastICA.html',
            'Kernel Principal Component Analysis': 'https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.KernelPCA.html',
            'Linear Discriminant Analysis': 'https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html'
        }
        
        return links.get(method, 'https://scikit-learn.org/stable/modules/feature_selection.html')
        

    def _initial_param_value(self, method, param_name, default_value):
        """Restore a saved inline parameter value when rebuilding or loading state."""
        saved = self.feature_selection_configs.get(method, {}).get(param_name)
        if saved is not None and str(saved).strip() != '':
            return saved
        return default_value

    def _update_feature_config_entry(self, method, pname, widget):
        """Update feature config entry"""
        cb = self.feature_method_checkboxes.get(method)
        if cb is not None and not cb.isChecked():
            return
        if method not in self.feature_selection_configs:
            self.feature_selection_configs[method] = {'method': method}
        self.feature_selection_configs[method]['method'] = method
        if isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
            self.feature_selection_configs[method][pname] = widget.value()
        else:
            self.feature_selection_configs[method][pname] = widget.text().strip()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def _update_feature_config_combo(self, method, pname, combo):
        """Update feature config combo"""
        cb = self.feature_method_checkboxes.get(method)
        if cb is not None and not cb.isChecked():
            return
        if method not in self.feature_selection_configs:
            self.feature_selection_configs[method] = {'method': method}
        self.feature_selection_configs[method]['method'] = method
        self.feature_selection_configs[method][pname] = combo.currentText()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def toggle_feature_method_visibility(self, method, checked):
        """Toggle feature selection method visibility"""
        if checked:
            cfg = self.feature_selection_configs.setdefault(method, {'method': method})
            cfg['method'] = method
            for pname, default in get_default_params_for_method(method).items():
                cfg.setdefault(pname, default)
            if method == 'Principal Component Analysis':
                self._restore_pca_n_components_widgets(method)
        else:
            self.feature_selection_configs.pop(method, None)
        self._sync_feature_select_all_button()
        if method in SLOW_SEQUENTIAL_FS_METHODS:
            self.refresh_sequential_fs_warning()
        if getattr(self.parent, 'current_mode', '') in SEQUENTIAL_FS_DR_MODES:
            self._sync_clustering_laplacian_dr_lock()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def _on_clustering_dr_none_toggled(self, checked: bool) -> None:
        self._sync_dr_select_all_button()
        if getattr(self.parent, 'current_mode', '') not in SEQUENTIAL_FS_DR_MODES:
            return
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def _laplacian_selected_for_clustering(self) -> bool:
        cb = self.feature_method_checkboxes.get('Laplacian Score')
        return bool(cb is not None and cb.isChecked())

    def _other_clustering_fs_selected(self) -> bool:
        """True when a non-Laplacian clustering FS method is also checked.

        'None' counts too: its combo pairs freely with any DR, so it must not
        be treated like Laplacian just because it shares the same checkbox.
        """
        for method in CLUSTERING_FEATURE_SELECTION_METHODS:
            if method == 'Laplacian Score':
                continue
            cb = self.feature_method_checkboxes.get(method)
            if cb is not None and cb.isChecked():
                return True
        return False

    def _sync_clustering_laplacian_dr_lock(self) -> None:
        """
        Force DR=None only when Laplacian Score is the *sole* Feature Selection
        choice. Combined with other FS methods, DR stays selectable; the
        Laplacian plus DR pairing itself is excluded at the search/combo level
        (see clustering_config.is_valid_fs_dr_pair), not by disabling DR here.
        """
        if getattr(self.parent, 'current_mode', '') != 'clustering':
            hint = getattr(self, 'clustering_dr_lock_hint', None)
            if hint is not None:
                hint.setVisible(False)
            return
        laplacian_selected = self._laplacian_selected_for_clustering()
        combined = laplacian_selected and self._other_clustering_fs_selected()
        lock = laplacian_selected and not combined
        hint = getattr(self, 'clustering_dr_lock_hint', None)
        if hint is not None:
            if combined:
                hint.setText(
                    'Laplacian Score combinations will use Dimensionality Reduction = None; '
                    'other selected Feature Selection methods can still pair with it.'
                )
            else:
                hint.setText(
                    'Laplacian Score selected → Dimensionality Reduction forced to None '
                    '(keeps local neighbourhood structure).'
                )
            hint.setVisible(lock or combined)
        none_cb = getattr(self, 'clustering_dr_none_checkbox', None)
        if none_cb is not None:
            none_cb.setEnabled(not lock)
            if lock:
                none_cb.blockSignals(True)
                none_cb.setChecked(True)
                none_cb.blockSignals(False)
        for method in _CLUSTERING_DR_METHOD_NAMES:
            cb = self.feature_method_checkboxes.get(method)
            row = self.feature_method_row_widgets.get(method)
            if cb is None:
                continue
            cb.setEnabled(not lock)
            if row is not None:
                row.setEnabled(not lock)
            if lock and cb.isChecked():
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)
                self.toggle_feature_method_visibility(method, False)

    def get_dimensionality_reduction_config(self):
        """Selected sequential DR methods (includes None), returned unchanged.

        Clustering Laplacian Score x PCA/ICA/Kernel PCA is excluded per pair by
        ``clustering_config.is_valid_fs_dr_pair`` at search time, so other FS
        methods can still use those reductions.
        """
        mode = getattr(self.parent, 'current_mode', '')
        if mode not in SEQUENTIAL_FS_DR_MODES:
            return []
        result = []
        none_cb = getattr(self, 'clustering_dr_none_checkbox', None)
        if none_cb is not None and none_cb.isChecked():
            result.append((FEATURE_PIPELINE_METHOD_NONE, {}))
        if mode == 'classification':
            dr_names = tuple(
                method for method in CLASSIFICATION_DIM_REDUCTION_METHODS
                if method != FEATURE_PIPELINE_METHOD_NONE
            )
        else:
            dr_names = _CLUSTERING_DR_METHOD_NAMES
        for method in dr_names:
            cb = self.feature_method_checkboxes.get(method)
            if cb is None or not cb.isChecked():
                continue
            user = {
                k: v for k, v in self.feature_selection_configs.get(method, {}).items()
                if k != 'method'
            }
            params = merge_feature_selection_params(method, user)
            result.append((method, params))
        return result

    def reset_step_to_defaults(self):
        """Uncheck all feature methods, reset correlation controls, reset inline params."""
        for method, cb in list(self.feature_method_checkboxes.items()):
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            self.toggle_feature_method_visibility(method, False)

        self.feature_selection_configs.clear()
        none_cb = getattr(self, 'clustering_dr_none_checkbox', None)
        if none_cb is not None:
            none_cb.blockSignals(True)
            none_cb.setChecked(True)
            none_cb.blockSignals(False)
        self._sync_feature_select_all_button()
        self.refresh_sequential_fs_warning()
        for method, param_widgets in self.feature_method_param_widgets.items():
            if method == 'Principal Component Analysis':
                self._restore_pca_n_components_widgets(method)
                continue
            param_grid = FEATURE_SELECTION_PARAM_GRIDS.get(method, {})
            for param_name, widget in param_widgets.items():
                default_value = param_grid.get(param_name, {}).get('default', '')
                widget.blockSignals(True)
                try:
                    if isinstance(widget, QSpinBox):
                        widget.setValue(int(default_value))
                    elif isinstance(widget, QDoubleSpinBox):
                        widget.setValue(float(default_value))
                    elif isinstance(widget, QComboBox):
                        widget.setCurrentText(str(default_value))
                    else:
                        widget.setText(str(default_value))
                except (TypeError, ValueError):
                    if not isinstance(widget, (QSpinBox, QDoubleSpinBox, QComboBox)):
                        widget.setText(str(default_value))
                widget.blockSignals(False)
                if isinstance(widget, QComboBox):
                    self._update_feature_config_combo(method, param_name, widget)
                else:
                    self._update_feature_config_entry(method, param_name, widget)

        if getattr(self.parent, 'current_mode', '') in SEQUENTIAL_FS_DR_MODES:
            self._sync_clustering_laplacian_dr_lock()

        combo = getattr(self.parent, 'correlation_method_combo', None)
        if combo is not None:
            combo.setEnabled(False)
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)

        spin = getattr(self.parent, 'correlation_threshold_spin', None)
        if spin is not None:
            spin.setEnabled(False)
            spin.blockSignals(True)
            spin.setValue(0.99)
            spin.blockSignals(False)

        corr_cb = getattr(self.parent, 'correlation_analysis_checkbox', None)
        if corr_cb is not None:
            corr_cb.blockSignals(True)
            corr_cb.setChecked(False)
            corr_cb.blockSignals(False)
        if hasattr(self.parent, '_toggle_correlation_controls_enabled'):
            self.parent._toggle_correlation_controls_enabled(False)

    def get_feature_selection_config(self):
        """Feature selection config: grid defaults merged with inline parameter values.

        Classification / Clustering / Regression return selection-only methods
        (PCA/ICA/Kernel PCA/LDA collected via ``get_dimensionality_reduction_config``).
        """
        result = []
        mode = getattr(self.parent, 'current_mode', '')
        if mode == 'clustering':
            allowed_fs = set(CLUSTERING_FEATURE_SELECTION_METHODS)
        elif mode == 'regression':
            allowed_fs = set(REGRESSION_FEATURE_SELECTION_METHODS)
        elif mode == 'classification':
            allowed_fs = set(CLASSIFICATION_FEATURE_SELECTION_METHODS)
        elif mode == 'survival':
            allowed_fs = set(SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS)
        else:
            allowed_fs = None
        for m, cb in self.feature_method_checkboxes.items():
            if not cb.isChecked():
                continue
            if allowed_fs is not None and m not in allowed_fs:
                continue
            user = {
                k: v for k, v in self.feature_selection_configs.get(m, {}).items()
                if k != 'method'
            }
            params = merge_feature_selection_params(m, user)
            result.append((m, params))
        return result
