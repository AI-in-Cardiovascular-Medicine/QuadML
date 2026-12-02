# -*- coding: utf-8 -*-
"""
PyQt5 widget for choosing imputation methods for the search pipeline.

Each IMPUTATION_PARAM_GRIDS method is a card with a toggle, summary and info
dialog. Only Simple Imputation has More Configs (strategy, and fill_value for
constant); the others have no user parameters and are tuned by the search via
IMPUTATION_OPTIMIZATION_GRIDS.

Selections live on parent.imputation_configs (Simple defaults to median).
get_imputation_config() returns [(strategy, method, params), ...] for checked
methods only; opening More Configs does not select a method.
"""
from __future__ import annotations

from typing import Any, Dict

from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                             QGroupBox, QPushButton,
                             QFormLayout, QComboBox, QSpinBox, 
                             QDoubleSpinBox, QLineEdit, QTextEdit, QDialog, 
                             QLabel, QMessageBox, QSizePolicy)
from shared.gui.gui_theme import ToggleSwitch, create_config_button, create_info_button
from shared.gui.select_all_toggle import (
    apply_select_all_toggle,
    create_select_all_bar,
    sync_select_all_button,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QDesktopServices
from PyQt5.QtCore import QUrl
from shared.pipeline.imputation import IMPUTATION_PARAM_GRIDS
from shared.results.abbreviations import format_gui_method_label

IMPUTATION_METHOD_SUMMARIES = {
    'Simple Imputation': 'Fills missing values with mean, median, mode, or a constant.',
    'K-Nearest Neighbors Imputation': 'Imputes using values from the k nearest neighbors.',
    'Matrix Completion': (
        'SoftImpute matrix recovery (search: softimpute only, max_iters 50/100). '
        'Can still be slow in very large combo searches.'
    ),
    'Iterative Imputation': 'Models each feature with missing values iteratively.',
    'MissForest Imputation': 'Iteratively imputes missing values with a lightweight Random Forest.',
}


class ImputationGUI:
    """Class containing all imputation-related GUI functions"""
    
    def __init__(self, parent_gui):
        """
        Initialize ImputationGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        self.imp_method_checkboxes = {}
        self.imp_method_name_labels = {}
        self.imp_method_config_widgets = {}
        # imputation_configs lives on the parent (set up in parent.__init__).
        self.imp_method_info_buttons = {}
        self.imp_method_config_buttons = {}
        self.imp_method_row_widgets = {}
    
    @property
    def imputation_configs(self):
        """Access parent's imputation_configs"""
        return self.parent.imputation_configs
    
    @imputation_configs.setter
    def imputation_configs(self, value):
        """Set parent's imputation_configs"""
        self.parent.imputation_configs = value

    def _create_imputation_method_card(self, method, param_grid):
        """Card row: toggle, title + summary, optional config, info button."""
        card = QWidget()
        card.setObjectName('MethodCard')
        card.setMinimumHeight(76)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(6)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)

        toggle = ToggleSwitch()
        self.imp_method_checkboxes[method] = toggle
        header_layout.addWidget(toggle, 0, Qt.AlignVCenter)

        text_column = QVBoxLayout()
        text_column.setContentsMargins(0, 0, 0, 0)
        text_column.setSpacing(2)

        name_label = QLabel(format_gui_method_label(method, 'imputation'))
        name_label.setObjectName('MethodNameFeatureCompact')
        name_label.setWordWrap(True)
        self.imp_method_name_labels[method] = name_label
        text_column.addWidget(name_label)

        summary = IMPUTATION_METHOD_SUMMARIES.get(
            method,
            'Missing value imputation method.',
        )
        summary_label = QLabel(summary)
        summary_label.setObjectName('MethodCardSummary')
        summary_label.setWordWrap(True)
        text_column.addWidget(summary_label)

        text_host = QWidget()
        text_host.setLayout(text_column)
        header_layout.addWidget(text_host, 1, Qt.AlignVCenter)

        if not param_grid.get('auto_optimized', False):
            config_btn = create_config_button(
                on_click=lambda checked, m=method: self.toggle_imputation_advanced_config(m),
            )
            self.imp_method_config_buttons[method] = config_btn
            header_layout.addWidget(config_btn, 0, Qt.AlignVCenter)

        info_btn = create_info_button(
            on_click=lambda checked, m=method: self.show_imputation_method_info(m),
        )
        self.imp_method_info_buttons[method] = info_btn
        header_layout.addWidget(info_btn, 0, Qt.AlignVCenter)

        card_layout.addWidget(header_widget)

        advanced_config_widget = QWidget()
        advanced_config_widget.setObjectName('AdvancedConfigPanel')
        advanced_config_widget.setVisible(False)
        advanced_layout = QVBoxLayout(advanced_config_widget)
        advanced_layout.setSpacing(4)
        advanced_layout.setContentsMargins(3, 3, 3, 3)
        config_form = QFormLayout()
        config_form.setLabelAlignment(Qt.AlignLeft)
        config_form.setFormAlignment(Qt.AlignLeft)
        config_form.setSpacing(4)
        config_form.setContentsMargins(3, 3, 3, 3)
        advanced_layout.addLayout(config_form)
        self.imp_method_config_widgets[method] = (advanced_config_widget, config_form)
        card_layout.addWidget(advanced_config_widget)

        toggle.toggled.connect(lambda checked, m=method: self.toggle_imp_method_visibility(m, checked))
        return card
    
    def create_imputation_widget(self):
        """Create the imputation panel (select-all toggle and one card per method) and add it to the parent's stacked widget."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignTop)

        # All methods fit without a scroll area (fixed short list).
        imputation_group = QGroupBox('Imputation Methods')
        imputation_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        group_layout = QVBoxLayout()
        group_layout.setContentsMargins(8, 10, 8, 8)
        group_layout.setSpacing(10)

        imputation_methods = list(IMPUTATION_PARAM_GRIDS.keys())
        group_layout.addWidget(self._create_imputation_select_all_bar(imputation_methods))

        methods_host = QWidget()
        methods_layout = QVBoxLayout(methods_host)
        methods_layout.setSpacing(12)
        methods_layout.setContentsMargins(0, 0, 0, 0)

        for method in imputation_methods:
            param_grid = IMPUTATION_PARAM_GRIDS.get(method, {})
            method_card = self._create_imputation_method_card(method, param_grid)
            methods_layout.addWidget(method_card)
            self.imp_method_row_widgets[method] = method_card

        methods_layout.addStretch(1)
        group_layout.addWidget(methods_host, 1)
        imputation_group.setLayout(group_layout)
        layout.addWidget(imputation_group, 1)

        self.parent.stacked_widget.addWidget(widget)
        self._sync_imputation_select_all_button()

    def _create_imputation_select_all_bar(self, method_names):
        names = list(method_names)
        self.imputation_select_all_method_names = names
        bar, btn = create_select_all_bar(
            lambda _checked=False: self._on_imputation_select_all_clicked(),
            tooltip=(
                'Select all imputation methods. '
                'Click again to unselect all.'
            ),
        )
        self.imputation_select_all_button = btn
        return bar

    def _sync_imputation_select_all_button(self):
        sync_select_all_button(
            getattr(self, 'imputation_select_all_button', None),
            self.imp_method_checkboxes,
            getattr(self, 'imputation_select_all_method_names', None),
            row_widgets=self.imp_method_row_widgets,
        )

    def _on_imputation_select_all_clicked(self):
        apply_select_all_toggle(
            self.imp_method_checkboxes,
            getattr(self, 'imputation_select_all_method_names', None),
            row_widgets=self.imp_method_row_widgets,
        )
        self._sync_imputation_select_all_button()
        self._refresh_parent_selected_configuration()
    
    def show_imputation_method_info(self, method):
        """Show the information dialog for an imputation method, with a documentation link."""
        
        # Note: keys must match the method names in IMPUTATION_PARAM_GRIDS exactly
        method_info = {
            'Simple Imputation': {
                'title': 'Simple Imputation',
                'description': (
                    'How it works:\n'
                    'For each feature independently, missing cells are replaced with a single '
                    'summary value computed from the observed values in that feature '
                    '(or with a user-chosen constant).\n\n'
                    'It does not use other features to estimate a missing value.'
                ),
                'parameters': (
                    'strategy:\n'
                    '  Which summary value to use for missing cells.\n'
                    '  • mean — average of observed values (sensitive to outliers).\n'
                    '  • median — middle value (more robust; QuadML default).\n'
                    '  • most_frequent — mode / most common value.\n'
                    '  • constant — fill every missing cell with fill_value.\n\n'
                    'fill_value:\n'
                    '  Used only when strategy = constant.\n'
                    '  The exact number written into missing cells (default: 0).\n\n'
                    'Note: strategy / fill_value are set in More Configs (not auto-searched).'
                ),
                'default_values': (
                    'Default Values:\n'
                    '• strategy = median\n'
                    '• fill_value = 0 (only for constant)'
                ),
                'advantages': (
                    '• Fast and simple\n'
                    '• Easy to understand\n'
                    '• Stable baseline for many pipelines'
                ),
                'disadvantages': (
                    '• Ignores relationships between features\n'
                    '• Can distort distributions / variance\n'
                    '• Mean/most_frequent can be biased by outliers or imbalance'
                ),
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html'
            },
            'K-Nearest Neighbors Imputation': {
                'title': 'K-Nearest Neighbors Imputation (Auto-Optimized)',
                'description': (
                    'How it works:\n'
                    'For a sample with missing feature(s), QuadML finds the k most similar '
                    'complete (or partially overlapping) neighbors in feature space, then fills '
                    'each missing value from those neighbors (average, optionally distance-weighted).\n\n'
                    'Similarity uses sklearn’s nan_euclidean distance, which can compare samples '
                    'even when some coordinates are missing.'
                ),
                'parameters': (
                    'n_neighbors (auto-optimized):\n'
                    '  How many neighbors contribute to each imputed value.\n'
                    '  Search grid: 3, 5, 7, 10, 15, 20, 25, 30.\n'
                    '  Smaller k → more local / sensitive.\n'
                    '  Larger k → smoother / more global average.\n\n'
                    'weights (auto-optimized):\n'
                    '  • uniform — all neighbors contribute equally.\n'
                    '  • distance — closer neighbors count more.\n'
                    '  Search grid: uniform, distance.\n\n'
                    'metric (fixed in QuadML):\n'
                    '  nan_euclidean — Euclidean distance that tolerates missing coordinates.\n'
                    '  Not exposed in More Configs; set automatically for consistency.'
                ),
                'default_values': (
                    'Default / search values:\n'
                    '• n_neighbors ∈ {3, 5, 7, 10, 15, 20, 25, 30}\n'
                    '• weights ∈ {uniform, distance}\n'
                    '• metric = nan_euclidean'
                ),
                'advantages': (
                    '• Uses local structure across features\n'
                    '• Often more accurate than mean/median\n'
                    '• Hyperparameters are searched automatically'
                ),
                'disadvantages': (
                    '• Slower on large datasets\n'
                    '• Can struggle in very high dimensions\n'
                    '• Quality depends on meaningful neighbor distances'
                ),
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.impute.KNNImputer.html'
            },
            'Matrix Completion': {
                'title': 'Matrix Completion Methods (Auto-Optimized)',
                'description': (
                    'How it works:\n'
                    'Treats the feature table as a matrix with holes and reconstructs missing '
                    'entries by assuming the matrix is approximately low-rank (shared latent '
                    'structure across features/samples).\n\n'
                    'Features are standardized with the training mean and SD before completion '
                    '(missing entries start at the column mean) and transformed back afterwards.\n\n'
                    'QuadML search uses fancyimpute SoftImpute only (Nuclear Norm Minimization '
                    'was removed from the auto-search grid because it is too heavy and often '
                    'caused worker failures in large combination runs).'
                ),
                'parameters': (
                    'method_matrix (auto-optimized):\n'
                    '  Search grid: softimpute only.\n'
                    '  Nuclear remains available only if set explicitly in code, not searched.\n\n'
                    'max_iters (auto-optimized):\n'
                    '  Search grid: 50, 100 (capped at 100 at fit time for stability).\n'
                    '  Larger iteration budgets were dropped to reduce combo-search cost.\n\n'
                    'shrinkage_value (SoftImpute only; fixed rule in QuadML):\n'
                    '  Soft-threshold / shrinkage strength for SoftImpute singular values.\n'
                    '  Default: 1/50 of the largest singular value of the standardized data\n'
                    '  (not exposed in More Configs).\n'
                    '  Larger shrinkage → stronger low-rank bias / more smoothing.'
                ),
                'default_values': (
                    'Default / search values:\n'
                    '• method_matrix ∈ {softimpute}\n'
                    '• max_iters ∈ {50, 100}\n'
                    '• shrinkage_value = largest singular value / 50 (SoftImpute)'
                ),
                'advantages': (
                    '• Can recover structure when many features are correlated\n'
                    '• Handles complex missing patterns better than univariate fills\n'
                    '• SoftImpute-only search is much lighter than softimpute+nuclear'
                ),
                'disadvantages': (
                    '• Still computationally heavier than Simple/KNN imputation\n'
                    '• Re-runs fit_transform on transform (fancyimpute limitation)\n'
                    '• In very large searches, consider excluding Matrix Completion\n'
                    '• Less interpretable than mean/median/KNN'
                ),
                'link': 'https://github.com/iskandr/fancyimpute'
            },
            'Iterative Imputation': {
                'title': 'Iterative Imputation (Auto-Optimized)',
                'description': (
                    'How it works:\n'
                    'Uses sklearn IterativeImputer: each feature with missing values is modeled '
                    'as a function of the other features. The procedure rounds through features '
                    'repeatedly, updating imputed values until convergence or max_iter.\n\n'
                    'Estimator used in QuadML:\n'
                    'BayesianRidge() — sklearn’s default estimator for IterativeImputer.\n'
                    'It is a regularized linear regressor (Bayesian ridge) that predicts each '
                    'incomplete feature from the others. QuadML does not currently expose a '
                    'custom estimator; BayesianRidge remains the default.'
                ),
                'parameters': (
                    'estimator (fixed default):\n'
                    '  BayesianRidge() from sklearn.linear_model.\n'
                    '  This is the official sklearn IterativeImputer default.\n'
                    '  Not changed / not searched in QuadML More Configs.\n\n'
                    'max_iter (auto-optimized):\n'
                    '  Maximum number of imputation rounds over the features.\n'
                    '  Search grid: 5, 10 (sklearn default is 10).\n'
                    '  Larger max_iter → more refinement, more compute; may still stop early '
                    'if estimates stabilize.\n\n'
                    'random_state (fixed):\n'
                    '  Controls randomness for reproducibility of the iterative procedure.\n'
                    '  Fixed at 42 (not searched).'
                ),
                'default_values': (
                    'Default / search values:\n'
                    '• estimator = BayesianRidge() (sklearn default)\n'
                    '• max_iter ∈ {5, 10}\n'
                    '• random_state = 42'
                ),
                'advantages': (
                    '• Uses multivariate relationships between features\n'
                    '• Often more accurate than univariate simple fills\n'
                    '• max_iter is searched automatically; random_state is fixed for speed'
                ),
                'disadvantages': (
                    '• Slower than Simple / sometimes KNN\n'
                    '• Linear BayesianRidge may miss strong non-linear structure\n'
                    '• Can be less stable with very high missingness'
                ),
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html'
            },
            'MissForest Imputation': {
                'title': 'MissForest Imputation (lightweight RF)',
                'description': (
                    'How it works:\n'
                    'MissForest-style imputation in QuadML uses sklearn’s IterativeImputer with '
                    'a RandomForestRegressor as the per-feature estimator. Each incomplete '
                    'feature is predicted from the other features; the process iterates until '
                    'convergence or max_iter.\n\n'
                    'This is the non-linear counterpart of Iterative Imputation '
                    '(which uses BayesianRidge).'
                ),
                'parameters': (
                    'estimator (fixed; lightweight RF for combo runtime):\n'
                    '  RandomForestRegressor settings aligned with sklearn’s MissForest-style example:\n'
                    '  • n_estimators = 5\n'
                    '  • max_depth = 10\n'
                    '  • bootstrap = True\n'
                    '  • max_samples = 0.5\n'
                    '  • random_state = 42\n\n'
                    'IterativeImputer settings (fixed):\n'
                    '  • max_iter = 10\n'
                    '  • tol = 0.001\n'
                    '  • initial_strategy = mean\n'
                    '  • n_nearest_features = None (use all features)\n'
                    '  • random_state = 42\n\n'
                    'Note: These values are not searched; they are fixed for practical runtime.'
                ),
                'default_values': (
                    'Default Values:\n'
                    '• estimator = RandomForestRegressor(n_estimators=5, max_depth=10, '
                    'max_samples=0.5, random_state=42)\n'
                    '• max_iter = 10\n'
                    '• tol = 0.001\n'
                    '• initial_strategy = mean\n'
                    '• random_state = 42'
                ),
                'advantages': (
                    '• Captures non-linear feature relationships and interactions\n'
                    '• Often strong on complex tabular / clinical-like data\n'
                    '• Lightweight RF keeps combo search more practical'
                ),
                'disadvantages': (
                    '• Still slower than Simple / BayesianRidge iterative imputation\n'
                    '• Fewer trees than a full 100-estimator forest\n'
                    '• Heavier compute on wide or highly missing tables'
                ),
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html'
            }
        }
        
        if method in method_info:
            info = method_info[method]
            
            # Format the text without the link
            formatted_text = f"""
{info['title']}

Description:
{info['description']}

Parameters / hyperparameters:
{info['parameters']}

{info['default_values']}

Advantages:
{info['advantages']}

Disadvantages:
{info['disadvantages']}
            """
            
            # Show information in a custom dialog with clickable link
            dialog = QDialog(self.parent)
            dialog.setWindowTitle(f"Information: {info['title']}")
            dialog.setFixedSize(680, 620)
            
            layout = QVBoxLayout(dialog)
            
            text_display = QTextEdit()
            text_display.setReadOnly(True)
            text_display.setFont(QFont("Arial", 9))
            text_display.setAlignment(Qt.AlignLeft)
            text_display.setPlainText(formatted_text)
            text_display.setObjectName('InfoDialogText')
            layout.addWidget(text_display)
            
            # Create link section
            link_layout = QHBoxLayout()
            link_label = QLabel("For more information:")
            link_label.setFont(QFont("Arial", 12))
            link_layout.addWidget(link_label)
            
            link_button = QPushButton("link")
            link_button.setStyleSheet("""
                QPushButton {
                    color: #0066cc;
                    text-decoration: underline;
                    font-weight: bold;
                    border: none;
                    background: transparent;
                    font-size: 20px;
                }
                QPushButton:hover {
                    color: #003366;
                }
            """)
            link_button.setCursor(Qt.PointingHandCursor)
            
            def open_link():
                QDesktopServices.openUrl(QUrl(info['link']))
            
            link_button.clicked.connect(open_link)
            link_layout.addWidget(link_button)
            link_layout.addStretch()
            
            layout.addLayout(link_layout)
            
            button_layout = QHBoxLayout()
            button_layout.addStretch()
            ok_button = QPushButton("OK")
            ok_button.clicked.connect(dialog.accept)
            button_layout.addWidget(ok_button)
            layout.addLayout(button_layout)
            
            dialog.show()
        else:
            QMessageBox.warning(self.parent, "Method Not Found", f"No information available for method: {method}")
    
    def _collapse_imputation_advanced_config(self, method: str) -> None:
        """Hide More Configs and remove its widgets, so their slots cannot raise KeyError after uncheck."""
        pair = self.imp_method_config_widgets.get(method)
        if pair is None:
            return
        config_widget, form = pair
        try:
            config_widget.setVisible(False)
            while form.rowCount():
                form.removeRow(0)
        except RuntimeError:
            # Widget already deleted (e.g. parent card torn down).
            pass
        config_btn = self.imp_method_config_buttons.get(method)
        if config_btn is not None:
            try:
                config_btn.setText("More Configs...")
            except RuntimeError:
                pass

    def toggle_imputation_advanced_config(self, method):
        """Show or hide the More Configs panel of an imputation method and update its button text."""
        config_widget, form = self.imp_method_config_widgets[method]
        config_btn = self.imp_method_config_buttons[method]
        
        is_visible = not config_widget.isVisible()
        if is_visible:
            config_widget.setVisible(True)
            config_btn.setText("Hide Config")
            self.show_imputation_method_config(method, form)
        else:
            self._collapse_imputation_advanced_config(method)
    
    def _imputation_method_selected(self, method: str) -> bool:
        cb = self.imp_method_checkboxes.get(method)
        return cb is not None and bool(cb.isChecked())

    def _ensure_imputation_config(self, method: str) -> Dict[str, Any]:
        """Create a default config entry only when the method is (or will be) selected."""
        if method not in self.imputation_configs:
            if method == 'Simple Imputation':
                self.imputation_configs[method] = {'method': method, 'strategy': 'median'}
            else:
                self.imputation_configs[method] = {'method': method}
        else:
            self.imputation_configs[method]['method'] = method
        return self.imputation_configs[method]

    def _imputation_display_config(self, method: str) -> Dict[str, Any]:
        """Values for the More Configs widgets, without selecting an unchecked method."""
        if method in self.imputation_configs:
            return self.imputation_configs[method]
        if method == 'Simple Imputation':
            return {'method': method, 'strategy': 'median'}
        return {'method': method}

    def show_imputation_method_config(self, method, form):
        """Show configuration options for the selected imputation method"""
        param_grid = IMPUTATION_PARAM_GRIDS.get(method, {})
        
        while form.rowCount():
            form.removeRow(0)
        
        # Opening More Configs must not add an unchecked method to the run.
        if self._imputation_method_selected(method):
            self._ensure_imputation_config(method)
        display_cfg = self._imputation_display_config(method)
        
        widget_refs = {}
        
        for pname, pinfo in param_grid.items():
            if pname == 'auto_optimized' or not isinstance(pinfo, dict):
                continue
            if pinfo['type'] == 'combo':
                combo = QComboBox()
                combo.setFont(QFont('Arial', 9))
                combo.addItems([str(v) for v in pinfo['values']])
                combo.setFixedWidth(150)
                saved_value = display_cfg.get(pname, None)
                if saved_value is not None and combo.findText(str(saved_value)) >= 0:
                    combo.setCurrentText(str(saved_value))
                else:
                    combo.setCurrentText(str(pinfo.get('default', pinfo['values'][0])))
                form.addRow(f'{pname}:', combo)
                widget_refs[pname] = combo
                def make_update_fn(pn, c):
                    return lambda: self._update_imp_config_combo(method, pn, c)
                combo.currentTextChanged.connect(make_update_fn(pname, combo))
                self._update_imp_config_combo(method, pname, combo)
            elif pinfo['type'] == 'entry':
                default = pinfo.get('default', 0)
                saved_value = display_cfg.get(pname, default)
                if isinstance(default, int):
                    widget = QSpinBox()
                    widget.setFont(QFont('Arial', 9))
                    if pname == 'fill_value':
                        # Constant-imputation fill_value should allow 0 and negatives.
                        widget.setRange(-1000000, 1000000)
                    else:
                        widget.setRange(1, 10000)
                    try:
                        widget.setValue(int(saved_value))
                    except (TypeError, ValueError):
                        widget.setValue(default)
                    widget.setFixedWidth(100)
                elif isinstance(default, float):
                    widget = QDoubleSpinBox()
                    widget.setFont(QFont('Arial', 9))
                    widget.setDecimals(3)
                    widget.setRange(-1e6, 1e6)
                    try:
                        widget.setValue(float(saved_value))
                    except (TypeError, ValueError):
                        widget.setValue(default)
                    widget.setFixedWidth(100)
                else:
                    widget = QLineEdit(str(saved_value))
                    widget.setFont(QFont('Arial', 9))
                    widget.setFixedWidth(100)
                form.addRow(f'{pname}:', widget)
                widget_refs[pname] = widget
                def make_update_fn(pn, w):
                    return lambda: self._update_imp_config_entry(method, pn, w)
                if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                    widget.valueChanged.connect(make_update_fn(pname, widget))
                else:
                    widget.textChanged.connect(make_update_fn(pname, widget))
                self._update_imp_config_entry(method, pname, widget)
        
        # For 'Simple Imputation', only show fill_value if strategy == 'constant'
        if method == 'Simple Imputation' and 'strategy' in widget_refs and 'fill_value' in widget_refs:
            fill_value_widget = widget_refs['fill_value']
            fill_value_label = form.labelForField(fill_value_widget)
            def update_fill_value_visibility():
                strat = widget_refs['strategy'].currentText()
                if strat == 'constant':
                    fill_value_widget.show()
                    if fill_value_label:
                        fill_value_label.show()
                else:
                    fill_value_widget.hide()
                    if fill_value_label:
                        fill_value_label.hide()
            widget_refs['strategy'].currentTextChanged.connect(lambda _: update_fill_value_visibility())
            update_fill_value_visibility()
    
    def _uncheck_imputation_method(self, method: str):
        """Uncheck an imputation method without emitting the checkbox signal, then drop its config."""
        cb = self.imp_method_checkboxes.get(method)
        if cb is None:
            return
        cb.blockSignals(True)
        cb.setChecked(False)
        cb.blockSignals(False)
        self.toggle_imp_method_visibility(method, False)

    def toggle_imp_method_visibility(self, method, checked):
        """Add or remove an imputation method's config when its checkbox changes."""
        if checked:
            # Keep the user's existing choices if present.
            if method not in self.imputation_configs:
                if method == 'Simple Imputation':
                    # Default strategy matches IMPUTATION_PARAM_GRIDS.
                    self.imputation_configs[method] = {'method': method, 'strategy': 'median'}
                else:
                    self.imputation_configs[method] = {'method': method}
            else:
                self.imputation_configs[method]['method'] = method
            # Edits made while unchecked were ignored, so take what the panel shows.
            self._read_open_imputation_panel(method)
        else:
            self.imputation_configs.pop(method, None)
            # Close an open More Configs panel so its slots cannot raise KeyError.
            self._collapse_imputation_advanced_config(method)
        self._sync_imputation_select_all_button()
        self._refresh_parent_selected_configuration()
            
    def _read_open_imputation_panel(self, method: str) -> None:
        """Copy the values of an open More Configs panel into the method's config."""
        pair = self.imp_method_config_widgets.get(method)
        if pair is None:
            return
        config_widget, form = pair
        try:
            if config_widget.isHidden():
                return
            for row in range(form.rowCount()):
                label = form.itemAt(row, QFormLayout.LabelRole)
                field = form.itemAt(row, QFormLayout.FieldRole)
                if label is None or field is None or field.widget() is None:
                    continue
                pname = label.widget().text().rstrip(':')
                widget = field.widget()
                if isinstance(widget, QComboBox):
                    self._update_imp_config_combo(method, pname, widget)
                else:
                    self._update_imp_config_entry(method, pname, widget)
        except RuntimeError:
            # Panel widgets already deleted.
            pass

    def _update_imp_config_entry(self, method, pname, widget):
        """Update imputation config entry (checked + key present)."""
        if not self._imputation_method_selected(method):
            return
        if method not in self.imputation_configs:
            return
        cfg = self.imputation_configs[method]
        if isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
            cfg[pname] = widget.value()
        else:
            cfg[pname] = widget.text()
        self._refresh_parent_selected_configuration()
            
    def _update_imp_config_combo(self, method, pname, combo):
        """Update imputation config combo (checked + key present)."""
        if not self._imputation_method_selected(method):
            return
        if method not in self.imputation_configs:
            return
        self.imputation_configs[method][pname] = combo.currentText()
        self._refresh_parent_selected_configuration()

    def _refresh_parent_selected_configuration(self):
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()
        
    def get_imputation_config(self):
        """Return ``[(strategy, method, params), ...]`` for checked methods only."""
        result = []
        for m, cfg in self.imputation_configs.items():
            checkbox = self.imp_method_checkboxes.get(m)
            # Skip methods that are not checked in the UI.
            if checkbox is not None and not checkbox.isChecked():
                continue
            param_grid = IMPUTATION_PARAM_GRIDS.get(m, {})
            
            if param_grid.get('auto_optimized', False):
                # Auto-optimized methods get no parameters here; the search tunes them (MissForest uses fixed settings).
                strategy = m
                params = {}
            else:
                # Methods with user parameters (Simple Imputation)
                params = {k: v for k, v in cfg.items() if k != 'method'}
                if m == 'Simple Imputation':
                    strategy = params.get('strategy', 'median')
                else:
                    strategy = m
            
            result.append((strategy, m, params))
        
        return result

