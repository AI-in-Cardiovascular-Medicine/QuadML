"""
Regressor selection UI for QuadML regression pipelines.

``RegressorsGUI`` builds the page of method cards (toggle, label, info).
Selections are stored in the parent's ``regressor_configs`` and drive the
search. Models and grids come from ``Regressors``; this module only handles
presentation, Select All, docs dialogs and optional advanced hyperparameter widgets.
"""
import sys
import os
# Add parent directory to path to import Regressors
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from regression.regressors import Regressors, summarize_param_distributions
from shared.results.abbreviations import format_gui_method_label

from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QScrollArea, QGroupBox, QPushButton, 
                             QFormLayout, QComboBox, QSpinBox, 
                             QDoubleSpinBox, QLineEdit, QTextEdit, QDialog, 
                             QLabel, QMessageBox, QSizePolicy)
from shared.gui.gui_theme import ToggleSwitch, create_info_button
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QDesktopServices
from PyQt5.QtCore import QUrl


REGRESSOR_METHOD_SUMMARIES = {
    'Linear Regression': 'Fits a linear relationship; search grid centered on sklearn defaults.',
    'Ridge Regression': 'Linear regression with L2 regularization; curated Grid / Random space.',
    'Lasso Regression': 'Linear regression with L1 regularization for sparse models.',
    'Elastic Net': 'Combines L1 and L2 penalties for balanced regularization.',
    'Decision Tree': 'Tree of split rules for nonlinear regression; curated search space.',
    'K-Nearest Neighbors': 'Predicts from the average of k nearest neighbors.',
    'Support Vector Regressor': 'Finds a regression function with maximum-margin support vectors.',
    'Random Forest': 'Ensemble of decision trees; large-but-safe search around defaults.',
    'AdaBoost': 'Sequential boosting that weights hard-to-fit samples.',
    'Extra Trees': 'Extremely randomized trees for lower variance.',
    'Bagging': 'Bootstrap aggregation over multiple base models.',
    'Gradient Boosting': 'Sequential trees that correct prior errors.',
    'XGBoost': 'Optimized gradient boosting; search includes XGB defaults.',
    'Multi-Layer Perceptron': 'Feed-forward neural network for nonlinear patterns.',
    'Stacking': 'Meta-learner combines predictions from base models.',
}


class RegressorsGUI:
    """
    Build the PyQt page where users enable/disable regression algorithms.

    Contains all regressor-related GUI functions: checkbox toggles, name labels,
    info buttons, config widgets, and scroll area management. Syncs with the
    parent GUI's ``regressor_configs`` dict and drives hyperparameter search.
    """
    
    def __init__(self, parent_gui):
        """
        Initialize RegressorsGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        # Initialize regressor-related attributes
        self.regressor_checkboxes = {}
        self.regressor_name_labels = {}
        self.regressor_config_widgets = {}
        # Use parent's regressor_configs to keep them in sync
        # Note: parent.regressor_configs is initialized in parent.__init__
        self.regressor_info_buttons = {}
        self.regressor_config_buttons = {}
        self.regressor_method_row_widgets = {}
        self.regressors_scroll_area = None
    
    @property
    def regressor_configs(self):
        """
        Access parent's regressor_configs

        Proxy so this module always reads/writes ``parent.regressor_configs``
        (enabled models and optional hyperparameter overrides) instead of
        keeping a separate copy that could drift out of sync.
        """
        return self.parent.regressor_configs
    
    @regressor_configs.setter
    def regressor_configs(self, value):
        """Set parent's regressor_configs"""
        self.parent.regressor_configs = value

    def _create_regressor_method_card(self, reg_name):
        """Compact card: toggle, title, info button (summary in tooltip)."""
        card = QWidget()
        card.setObjectName('MethodCard')
        card.setMinimumHeight(55)
        card.setMaximumHeight(55)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(8, 4, 8, 4)
        card_layout.setSpacing(0)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        toggle = ToggleSwitch()
        self.regressor_checkboxes[reg_name] = toggle
        header_layout.addWidget(toggle, 0, Qt.AlignVCenter)

        summary = REGRESSOR_METHOD_SUMMARIES.get(
            reg_name,
            'Machine learning regression algorithm.',
        )
        name_label = QLabel(format_gui_method_label(reg_name, 'regressor'))
        name_label.setObjectName('MethodName')
        name_label.setFont(QFont('Arial', 10, QFont.Bold))
        name_label.setWordWrap(False)
        name_label.setToolTip(f'{reg_name}\n{summary}')
        self.regressor_name_labels[reg_name] = name_label
        header_layout.addWidget(name_label, 1, Qt.AlignVCenter)

        info_btn = create_info_button(
            on_click=lambda checked, m=reg_name: self.show_regressor_method_info(m),
        )
        self.regressor_info_buttons[reg_name] = info_btn
        header_layout.addWidget(info_btn, 0, Qt.AlignVCenter)

        card_layout.addWidget(header_widget)

        # Keep a hidden advanced-config host for existing config helpers.
        advanced_config_widget = QWidget()
        advanced_config_widget.setObjectName('AdvancedConfigPanel')
        advanced_config_widget.setVisible(False)
        advanced_config_layout = QVBoxLayout(advanced_config_widget)
        advanced_config_layout.setSpacing(4)
        advanced_config_layout.setContentsMargins(3, 3, 3, 3)
        config_form = QFormLayout()
        config_form.setLabelAlignment(Qt.AlignLeft)
        config_form.setFormAlignment(Qt.AlignLeft)
        config_form.setSpacing(4)
        config_form.setContentsMargins(3, 3, 3, 3)
        advanced_config_layout.addLayout(config_form)
        self.regressor_config_widgets[reg_name] = (advanced_config_widget, config_form)
        card_layout.addWidget(advanced_config_widget)

        toggle.toggled.connect(
            lambda checked, n=reg_name: self.toggle_regressor_method_visibility(n, checked),
        )
        return card

    def create_regressors_widget(self):
        """
        Build the regressors page (Select All bar and method card grid).

        Adds it to the parent's stacked_widget and syncs Select All with the
        regressor names.
        """
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(6, 2, 6, 4)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignTop)

        reg_obj = Regressors()
        regressor_names = list(reg_obj.param_grids.keys())

        regressors_group = QGroupBox('Regression Algorithms')
        regressors_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        regressors_grid = QGridLayout()
        regressors_grid.setHorizontalSpacing(8)
        regressors_grid.setVerticalSpacing(4)
        regressors_grid.setContentsMargins(4, 6, 4, 6)

        for idx, reg_name in enumerate(regressor_names):
            row = idx // 2
            col = idx % 2
            method_card = self._create_regressor_method_card(reg_name)
            regressors_grid.addWidget(method_card, row, col)
            self.regressor_method_row_widgets[reg_name] = method_card

        regressors_grid.setColumnStretch(0, 1)
        regressors_grid.setColumnStretch(1, 1)

        regressors_outer = QVBoxLayout()
        regressors_outer.setContentsMargins(0, 0, 0, 0)
        regressors_outer.setSpacing(2)
        regressors_outer.addWidget(self._create_select_all_bar(regressor_names))
        regressors_outer.addLayout(regressors_grid)
        regressors_group.setLayout(regressors_outer)
        layout.addWidget(regressors_group)
        layout.addStretch(1)

        self.regressors_scroll_area = None
        self._sync_select_all_button(regressor_names)
        self.parent.stacked_widget.addWidget(widget)

    def _create_select_all_bar(self, model_names) -> QWidget:
        """Select All / Unselect All toggle for regression models."""
        bar = QWidget()
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(0, 4, 0, 6)
        bar_layout.setSpacing(8)

        btn = QPushButton('Select All')
        btn.setObjectName('SecondaryButton')
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(
            'Select all available regression models. '
            'Click again to unselect all.'
        )
        names = list(model_names)
        btn.clicked.connect(lambda _checked=False: self._on_select_all_clicked(names))
        self.regressor_select_all_button = btn
        self.regressor_select_all_model_names = names
        bar_layout.addWidget(btn, 0, Qt.AlignLeft)
        bar_layout.addStretch(1)
        return bar

    def _enabled_toggles_for_models(self, model_names):
        toggles = []
        for name in model_names:
            toggle = self.regressor_checkboxes.get(name)
            if toggle is not None and toggle.isEnabled():
                toggles.append(toggle)
        return toggles

    def _all_enabled_models_selected(self, model_names) -> bool:
        toggles = self._enabled_toggles_for_models(model_names)
        return bool(toggles) and all(t.isChecked() for t in toggles)

    def _sync_select_all_button(self, model_names=None) -> None:
        btn = getattr(self, 'regressor_select_all_button', None)
        if btn is None:
            return
        names = model_names
        if names is None:
            names = getattr(self, 'regressor_select_all_model_names', None) or []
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
        self._sync_select_all_button(names)
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def show_regressor_method_info(self, reg_name):
        """Show information about the regressor method.

        Builds a custom dialog with the regressor name, description, and link.
        The dialog is modal and has a fixed size. The text is displayed in a
        QTextEdit and the link is displayed in a QPushButton. The dialog is
        shown using the parent's show() method.
        """
        description = self.get_regressor_method_description(reg_name)
        link = self.get_regressor_method_link(reg_name)
        
        dialog = QDialog(self.parent)
        dialog.setWindowTitle(f"Regressor Method: {reg_name}")
        dialog.setModal(False)
        dialog.setFixedSize(640, 560)
        
        layout = QVBoxLayout(dialog)
        
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont("Arial", 9))
        text_display.setObjectName('InfoDialogText')
        
        formatted_text = f"""
{reg_name}

Description:
{description}
        """
        
        text_display.setPlainText(formatted_text)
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
        
        # Connect the link button to open the URL
        def open_link():
            QDesktopServices.openUrl(QUrl(link))
        
        link_button.clicked.connect(open_link)
        link_layout.addWidget(link_button)
        link_layout.addStretch()

        layout.addLayout(link_layout)

        # Add OK button
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton("OK")
        ok_button.clicked.connect(dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)
        
        dialog.show()
    
    def _random_search_bounds_section(self, reg_name: str) -> str:
        """Append live Random Search distribution bounds for one regressor."""
        try:
            space = Regressors().param_distributions.get(reg_name)
        except Exception:
            space = None
        if space is None:
            return ''
        summary = summarize_param_distributions(space)
        if not summary:
            return ''
        lines = ['\n\nRandom Search distributions (QuadML Balanced bounds):']
        for key, text in summary.items():
            short = key.replace('regressor__', '')
            lines.append(f'• {short}: {text}')
        return '\n'.join(lines)

    def get_regressor_method_description(self, reg_name):
        """Get description for regressor method (algorithm + QuadML search grids)."""
        shared_search_note = (
            'Search policy:\n'
            '• Grid Search tries every listed combination (curated large-but-safe grid); '
            'Search Budget narrows or widens each list.\n'
            '• Random Search samples scipy distributions (and categorical lists) with '
            'n_iter from the Iterations control (Search Budget sets it to 10/100/1000 '
            'for Fast/Balanced/Thorough; not capped by grid size when distributions are used).\n'
            '• Distribution bounds match Grid Search endpoints and stay fixed at every '
            'Search Budget — only the Iterations count changes.\n'
            '• Each Grid Search list includes typical library defaults, so at Balanced and '
            'Thorough the default setting is a candidate; Fast keeps only the first and '
            'last value of each list.'
        )
        descriptions = {
            'Linear Regression': (
                'Overview\n'
                'Ordinary least squares (OLS) fits a straight hyperplane: predicted target = '
                'weighted sum of features (+ optional intercept). It is the classic linear baseline.\n\n'
                'How it works\n'
                '• Estimates coefficients that minimize the sum of squared residuals (y − ŷ)².\n'
                '• Closed-form solution (or equivalent solver) — no iterative boosting/trees.\n'
                '• Assumes roughly linear feature–target relationships and independent errors.\n\n'
                'Key points\n'
                '• sklearn default: fit_intercept=True\n'
                '• Fast and highly interpretable (one coefficient per feature)\n'
                '• Sensitive to outliers and multicollinearity\n\n'
                'Grid Search values (QuadML):\n'
                '• fit_intercept: True, False\n'
                '• Grid combos: 2\n\n'
                f'{shared_search_note}'
            ),
            'Ridge Regression': (
                'Overview\n'
                'Ridge is linear regression with an L2 penalty on coefficients. It shrinks weights '
                'toward zero to reduce overfitting while keeping all features in the model.\n\n'
                'How it works\n'
                '• Minimizes squared error + α · Σ(coefficient²).\n'
                '• Larger α → stronger shrinkage → simpler, more stable coefficients.\n'
                '• Especially helpful when features are correlated (multicollinearity).\n\n'
                'Key points\n'
                '• sklearn defaults: alpha=1.0, fit_intercept=True, solver=auto\n'
                '• Does not zero coefficients (unlike Lasso)\n\n'
                'Grid Search values (QuadML):\n'
                '• alpha: 0.01, 0.1, 1.0, 10.0, 100.0\n'
                '• fit_intercept: True, False\n'
                '• solver: auto\n'
                '• Grid combos: 10\n\n'
                f'{shared_search_note}'
            ),
            'Lasso Regression': (
                'Overview\n'
                'Lasso is linear regression with an L1 penalty. It can drive some coefficients '
                'exactly to zero, acting as built-in feature selection.\n\n'
                'How it works\n'
                '• Minimizes squared error + α · Σ|coefficient|.\n'
                '• The L1 geometry favors sparse solutions: irrelevant features drop out.\n'
                '• Useful when you expect only a few features to matter.\n\n'
                'Key points\n'
                '• sklearn defaults: alpha=1.0, fit_intercept=True, selection=cyclic\n'
                '• Can be unstable with highly correlated predictors (prefer Elastic Net then)\n\n'
                'Grid Search values (QuadML):\n'
                '• alpha: 0.01, 0.1, 1.0, 10.0, 100.0\n'
                '• fit_intercept: True, False\n'
                '• selection: cyclic\n'
                '• Grid combos: 10\n\n'
                f'{shared_search_note}'
            ),
            'Elastic Net': (
                'Overview\n'
                'Elastic Net mixes L1 and L2 penalties, combining Lasso-style sparsity with '
                'Ridge-style stability for correlated features.\n\n'
                'How it works\n'
                '• Minimizes squared error + α · (l1_ratio·L1 + (1−l1_ratio)·L2).\n'
                '• l1_ratio near 1 → more Lasso-like; near 0 → more Ridge-like.\n'
                '• Groups of correlated features tend to be selected or shrunk together.\n\n'
                'Key points\n'
                '• sklearn defaults: alpha=1.0, l1_ratio=0.5, fit_intercept=True\n'
                '• Strong default when predictors are correlated and sparsity is desired\n\n'
                'Grid Search values (QuadML):\n'
                '• alpha: 0.01, 0.1, 1.0, 10.0, 100.0\n'
                '• l1_ratio: 0.15, 0.5, 0.85\n'
                '• fit_intercept: True\n'
                '• Grid combos: 15\n\n'
                f'{shared_search_note}'
            ),
            'Decision Tree': (
                'Overview\n'
                'A Decision Tree Regressor partitions the feature space with if/else splits and '
                'predicts a constant value (usually the mean target) in each leaf.\n\n'
                'How it works\n'
                '• Greedily chooses splits that most reduce prediction error (e.g. squared error).\n'
                '• Recursively grows until depth / leaf-size limits stop further splits.\n'
                '• Captures non-linear interactions without needing feature scaling.\n\n'
                'Key points\n'
                '• sklearn defaults: max_depth=None, criterion=squared_error, '
                'min_samples_split=2, min_samples_leaf=1\n'
                '• Highly interpretable; deep trees overfit easily\n\n'
                'Grid Search values (QuadML):\n'
                '• max_depth: None, 5, 10, 20\n'
                '• criterion: squared_error, friedman_mse\n'
                '• min_samples_split: 2, 10\n'
                '• min_samples_leaf: 1, 4\n'
                '• Grid combos: 32\n\n'
                f'{shared_search_note}'
            ),
            'K-Nearest Neighbors': (
                'Overview\n'
                'KNN Regressor predicts by averaging the target values of the k closest training '
                'samples in feature space (optionally distance-weighted).\n\n'
                'How it works\n'
                '• Stores the training set (lazy / instance-based learner).\n'
                '• At prediction time, finds the k nearest neighbors under a chosen metric.\n'
                '• Returns the mean (or weighted mean) of those neighbors’ targets.\n\n'
                'Key points\n'
                '• sklearn defaults: n_neighbors=5, weights=uniform, metric=minkowski\n'
                '• Sensitive to feature scaling and irrelevant dimensions\n'
                '• Can be slow on large datasets (distance search per query)\n\n'
                'Grid Search values (QuadML):\n'
                '• n_neighbors: 3, 5, 7, 11, 15, 20, 25, 30, 35, 40\n'
                '• weights: uniform, distance\n'
                '• metric: minkowski, euclidean, manhattan\n'
                '• Grid combos: 60\n\n'
                f'{shared_search_note}'
            ),
            'Support Vector Regressor': (
                'Overview\n'
                'SVR fits a regression function inside an ε-tube: errors smaller than epsilon are '
                'ignored; only points outside the tube (support vectors) drive the fit.\n\n'
                'How it works\n'
                '• Maximizes margin while keeping residuals within ±epsilon when possible.\n'
                '• Kernel trick (RBF/linear here) maps features so non-linear trends can be fit.\n'
                '• C controls the trade-off between flatness and fitting training points.\n\n'
                'Key points\n'
                '• sklearn defaults: C=1.0, gamma=scale, kernel=rbf, epsilon=0.1\n'
                '• Effective in high dimensions; poly/sigmoid omitted for a safer Grid\n'
                '• Benefits from scaled features\n\n'
                'Grid Search values (QuadML):\n'
                '• C: 0.1, 1.0, 10.0\n'
                '• gamma: scale, auto, 0.01, 0.1\n'
                '• kernel: rbf (linear omitted: libsvm is very slow on it; use Linear Regression)\n'
                '• epsilon: 0.01, 0.1\n'
                '• Grid combos: 24\n\n'
                f'{shared_search_note}'
            ),
            'Random Forest': (
                'Overview\n'
                'Random Forest builds many randomized regression trees on bootstrap samples and '
                'averages their predictions for a strong, low-variance ensemble.\n\n'
                'How it works\n'
                '• Each tree sees a bootstrap draw of rows and a random subset of features at splits.\n'
                '• Trees grow independently (bagging), then predictions are averaged.\n'
                '• Randomness reduces correlation between trees → better generalization than one tree.\n\n'
                'Key points\n'
                '• sklearn defaults: n_estimators=100, max_features=1.0, max_depth=None, '
                'criterion=squared_error, min_samples_split=2, min_samples_leaf=1\n'
                '• Strong tabular baseline; less interpretable than a single tree\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 50, 100, 200\n'
                '• max_features: 1.0, sqrt, log2\n'
                '• min_samples_split: 2, 10\n'
                '• min_samples_leaf: 1, 4\n'
                '• max_depth: None, 10, 20\n'
                '• criterion: squared_error\n'
                '• Grid combos: 108\n\n'
                f'{shared_search_note}'
            ),
            'AdaBoost': (
                'Overview\n'
                'AdaBoost Regressor trains weak learners (shallow trees) sequentially, giving more '
                'weight to samples that previous learners predicted poorly.\n\n'
                'How it works\n'
                '• Fit a weak regressor on the current sample weights.\n'
                '• Increase weights on hard (high-error) samples; decrease on easy ones.\n'
                '• Combine learners with weights based on their accuracy into a final ensemble.\n\n'
                'Key points\n'
                '• sklearn defaults: n_estimators=50, learning_rate=1.0, loss=linear, '
                'estimator=DecisionTreeRegressor(max_depth=3)\n'
                '• Learning rate shrinks each learner’s contribution\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 50, 100, 200\n'
                '• learning_rate: 0.1, 0.5, 1.0\n'
                '• loss: linear, square\n'
                '• estimator: DecisionTree max_depth 1 or 3\n'
                '• Grid combos: 36\n\n'
                f'{shared_search_note}'
            ),
            'Extra Trees': (
                'Overview\n'
                'Extremely Randomized Trees are like Random Forest but choose split thresholds '
                'more randomly, often reducing variance further at a small bias cost.\n\n'
                'How it works\n'
                '• Ensemble of trees; at each split, candidate thresholds are drawn at random '
                '(not exhaustively optimized).\n'
                '• Predictions are averaged across trees.\n'
                '• Extra randomness decorrelates trees → often strong out-of-sample performance.\n\n'
                'Key points\n'
                '• Same default family as Random Forest (n_estimators=100, max_features=1.0, '
                'max_depth=None, min_samples_split=2)\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 50, 100, 200\n'
                '• max_features: 1.0, sqrt, log2\n'
                '• max_depth: None, 10, 20\n'
                '• min_samples_split: 2, 10\n'
                '• criterion: squared_error\n'
                '• Grid combos: 54\n\n'
                f'{shared_search_note}'
            ),
            'Bagging': (
                'Overview\n'
                'Bagging (bootstrap aggregating) trains the same base regressor on many bootstrap '
                'resamples of the data and averages predictions to reduce variance.\n\n'
                'How it works\n'
                '• Draw bootstrap samples of rows (and optionally feature subsets).\n'
                '• Fit one base estimator per sample.\n'
                '• Average continuous predictions at inference time.\n\n'
                'Key points\n'
                '• sklearn defaults: n_estimators=10, max_samples=1.0, max_features=1.0\n'
                '• Helps unstable base models (e.g. deep trees)\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 10, 50, 100\n'
                '• max_samples: 0.5, 0.8, 1.0\n'
                '• max_features: 0.5, 0.8, 1.0\n'
                '• Grid combos: 27\n\n'
                f'{shared_search_note}'
            ),
            'Gradient Boosting': (
                'Overview\n'
                'Gradient Boosting builds trees sequentially; each new tree fits the residual '
                'errors of the current ensemble (functional gradient descent).\n\n'
                'How it works\n'
                '• Start with a simple initial prediction (e.g. mean target).\n'
                '• Fit a shallow tree to the current residuals / negative gradient.\n'
                '• Add the tree with a learning-rate shrink; repeat for n_estimators rounds.\n\n'
                'Key points\n'
                '• sklearn defaults: n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0\n'
                '• Often excellent on tabular data; can overfit if trees are too deep / too many\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 100, 200\n'
                '• learning_rate: 0.05, 0.1, 0.2\n'
                '• max_depth: 2, 3, 5\n'
                '• subsample: 0.8, 1.0\n'
                '• Grid combos: 36\n\n'
                f'{shared_search_note}'
            ),
            'XGBoost': (
                'Overview\n'
                'XGBoost is an optimized gradient-boosting framework with regularization, '
                'efficient tree construction, and strong defaults for structured/tabular data.\n\n'
                'How it works\n'
                '• Same boosting idea as GBM: additive trees correcting residuals.\n'
                '• Adds regularization on leaf weights and smarter split finding.\n'
                '• Column/row subsampling (colsample_bytree / subsample) reduces overfitting.\n\n'
                'Key points\n'
                '• XGBRegressor defaults: n_estimators=100, learning_rate=0.3, max_depth=6, '
                'subsample=1.0, colsample_bytree=1.0\n'
                '• Often among the strongest tabular regressors\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 100, 200\n'
                '• learning_rate: 0.1, 0.3\n'
                '• max_depth: 3, 6\n'
                '• subsample: 0.8, 1.0\n'
                '• colsample_bytree: 0.8, 1.0\n'
                '• Grid combos: 32\n\n'
                f'{shared_search_note}'
            ),
            'Multi-Layer Perceptron': (
                'Overview\n'
                'MLP Regressor is a feed-forward neural network: stacked dense layers with '
                'non-linear activations that map features to a continuous target.\n\n'
                'How it works\n'
                '• Forward pass computes layer activations; final layer outputs ŷ.\n'
                '• Backpropagation + optimizer (Adam here) minimize squared loss (+ L2 α).\n'
                '• Hidden-layer sizes and activation control capacity / non-linearity.\n\n'
                'Key points\n'
                '• sklearn defaults: hidden_layer_sizes=(100,), activation=relu, alpha=0.0001, '
                'learning_rate=constant, solver=adam\n'
                '• Needs scaled features; can capture complex non-linear patterns\n\n'
                'Grid Search values (QuadML):\n'
                '• hidden_layer_sizes: (100,), (50, 50), (100, 50)\n'
                '• activation: relu, tanh\n'
                '• alpha: 0.0001, 0.001\n'
                '• learning_rate: constant, adaptive\n'
                '• solver: adam\n'
                '• Grid combos: 24\n\n'
                f'{shared_search_note}'
            ),
            'Stacking': (
                'Overview\n'
                'Stacking trains several base regressors, then a meta-learner combines their '
                'predictions into a final estimate.\n\n'
                'How it works\n'
                '• Base models in QuadML: Random Forest, Gradient Boosting, and SVR.\n'
                '• Their out-of-fold / stacked predictions become features for the meta-model.\n'
                '• Final estimator is LinearRegression, which learns how to blend the bases.\n\n'
                'Key points\n'
                '• Can outperform any single base model when bases make complementary errors\n'
                '• More expensive to train; harder to interpret than one model\n\n'
                'Grid Search values (QuadML):\n'
                '• final_estimator__fit_intercept: True, False\n'
                '• Grid combos: 2\n\n'
                f'{shared_search_note}'
            ),
        }
        base = descriptions.get(
            reg_name,
            f'{reg_name} is a machine learning regression algorithm.\n\n{shared_search_note}',
        )
        return base + self._random_search_bounds_section(reg_name)

    def get_regressor_method_link(self, reg_name):
        """Get external link for regressor method"""
        links = {
            'Linear Regression': 'https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares',
            'Ridge Regression': 'https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression',
            'Lasso Regression': 'https://scikit-learn.org/stable/modules/linear_model.html#lasso',
            'Elastic Net': 'https://scikit-learn.org/stable/modules/linear_model.html#elastic-net',
            'Decision Tree': 'https://scikit-learn.org/stable/modules/tree.html',
            'K-Nearest Neighbors': 'https://scikit-learn.org/stable/modules/neighbors.html',
            'Support Vector Regressor': 'https://scikit-learn.org/stable/modules/svm.html#regression',
            'Random Forest': 'https://scikit-learn.org/stable/modules/ensemble.html#random-forests',
            'AdaBoost': 'https://scikit-learn.org/stable/modules/ensemble.html#adaboost',
            'Extra Trees': 'https://scikit-learn.org/stable/modules/ensemble.html#extremely-randomized-trees',
            'Bagging': 'https://scikit-learn.org/stable/modules/ensemble.html#bagging',
            'Gradient Boosting': 'https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting',
            'XGBoost': 'https://xgboost.readthedocs.io/',
            'Multi-Layer Perceptron': 'https://scikit-learn.org/stable/modules/neural_network.html',
            'Stacking': 'https://scikit-learn.org/stable/modules/ensemble.html#stacking'
        }
        return links.get(reg_name, 'https://scikit-learn.org/stable/')
    
    def toggle_regressor_advanced_config(self, reg_name):
        """Toggle advanced configuration for regressor.

        Shows/hides the advanced configuration widget for a given regressor.
        When showing, populates the form with the regressor's parameter grid
        and ensures it is visible by scrolling to it. Also updates the button
        text to reflect the new visibility state.
        """
        config_widget, form = self.regressor_config_widgets[reg_name]
        config_btn = self.regressor_config_buttons[reg_name]
        is_visible = config_widget.isVisible()
        config_widget.setVisible(not is_visible)
        
        # Update button text
        if is_visible:
            config_btn.setText('More Configs...')
        else:
            config_btn.setText('Hide Configs...')
            # Populate the form when showing
            self.show_regressor_method_config(reg_name, form)
            
            # Ensure the newly opened configuration is visible by scrolling to it
            # Find the scroll area and scroll to the config widget
            self.ensure_config_visibility(config_widget)
            
            # Force layout update to ensure proper sizing
            # Use a timer to ensure the update happens after the UI processes the visibility change
            QTimer.singleShot(100, self.update_scroll_area_layout)
    
    def show_regressor_method_config(self, reg_name, form):
        """Show configuration form for regressor method"""
        reg_obj = Regressors()
        param_grid = reg_obj.param_grids.get(reg_name, {})
        
        # Clear existing form
        while form.rowCount():
            form.removeRow(0)
        
        # Initialize config
        if reg_name not in self.regressor_configs:
            self.regressor_configs[reg_name] = {'regressor': reg_name}
        
        for pname, values in param_grid.items():
            # Special case for KNN: only show n_neighbors parameter
            if reg_name == 'K-Nearest Neighbors' and pname != 'regressor__n_neighbors':
                continue
            
            if isinstance(values, (list, tuple)) or hasattr(values, '__iter__'):
                if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
                    widget = QSpinBox()
                    widget.setRange(min(values), max(values))
                    widget.setValue(values[0])
                    widget.setFixedWidth(180)
                    widget.setFixedHeight(40)
                    widget.setFont(QFont('Arial', 8))
                elif all(isinstance(v, float) for v in values):
                    widget = QDoubleSpinBox()
                    widget.setDecimals(4)
                    widget.setRange(float(min(values)), float(max(values)))
                    widget.setValue(float(values[0]))
                    widget.setFixedWidth(180)
                    widget.setFixedHeight(40)
                    widget.setFont(QFont('Arial', 8))
                else:
                    widget = QComboBox()
                    widget.addItems([str(v) for v in values])
                    # Store the grid value itself, not its text.
                    widget._grid_values = list(values)
                    widget.setFixedWidth(200)
                    widget.setFixedHeight(40)
                    widget.setCurrentText(str(values[0]))
                    widget.setFont(QFont('Arial', 8))
            else:
                widget = QLineEdit(str(values))
                widget.setFixedWidth(180)
                widget.setFixedHeight(40)
                widget.setFont(QFont('Arial', 8))
            
            # Add the widget to the form (simple approach like Scaling)
            form.addRow(f'{pname}:', widget)
            
            # Connect widget to update function
            def make_update_fn(pn, w):
                def update_fn():
                    self._update_regressor_config_entry(reg_name, pn, w)
                return update_fn
            
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.valueChanged.connect(make_update_fn(pname, widget))
            elif isinstance(widget, QComboBox):
                widget.currentTextChanged.connect(make_update_fn(pname, widget))
            else:
                widget.textChanged.connect(make_update_fn(pname, widget))
            # Do not store the prefilled default. A key is pinned only
            # after the user changes this control.
    
    def toggle_regressor_method_visibility(self, reg_name, checked):
        """Toggle regressor method visibility.

        When checked, ensures ``regressor_configs[reg_name]`` exists (at least
        ``{'regressor': reg_name}``) so the model is included in the run.
        When unchecked, removes that entry. Then refreshes the Select All button
        label and the parent's selected-configuration summary.
        """
        if checked:
            if reg_name not in self.regressor_configs:
                self.regressor_configs[reg_name] = {'regressor': reg_name}
        else:
            self.regressor_configs.pop(reg_name, None)
        self._sync_select_all_button()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()
    
    def _update_regressor_config_entry(self, reg_name, pname, widget):
        """Update regressor config entry.

        When the user changes a value in the advanced configuration widget,
        this function is called to update the ``regressor_configs`` dict.
        """
        if isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
            self.regressor_configs[reg_name][pname] = widget.value()
        elif isinstance(widget, QComboBox):
            grid_values = getattr(widget, '_grid_values', None)
            idx = widget.currentIndex()
            self.regressor_configs[reg_name][pname] = (
                grid_values[idx] if grid_values and 0 <= idx < len(grid_values)
                else widget.currentText()
            )
        else:
            self.regressor_configs[reg_name][pname] = widget.text()
    
    def ensure_config_visibility(self, config_widget):
        """Ensure that the configuration widget is visible in the scroll area"""
        try:
            # Find the scroll area that contains this widget
            scroll_area = None
            current_widget = config_widget
            
            # Walk up the widget hierarchy to find the scroll area
            while current_widget and not isinstance(current_widget, QScrollArea):
                current_widget = current_widget.parent()
                if current_widget is None:
                    break
            
            if current_widget and isinstance(current_widget, QScrollArea):
                scroll_area = current_widget
                
                # Calculate the position of the config widget relative to the scroll area
                config_pos = config_widget.mapTo(scroll_area.viewport(), config_widget.rect().topLeft())
                
                scroll_area.ensureVisible(config_pos.x(), config_pos.y(), 0, 0)
                
                # Force a layout update to ensure proper sizing
                scroll_area.viewport().update()
                
        except Exception as e:
            # If scrolling fails, just continue - it's not critical
            pass
    
    def update_scroll_area_layout(self):
        """Force a layout update of the scroll area to ensure proper sizing.

        When the advanced configuration widget is shown, it may need to be
        resized to fit the new content. This function is called to force a
        layout update of the scroll area to ensure proper sizing.
        """
        try:
            # Use the stored reference to the regressors scroll area
            if hasattr(self, 'regressors_scroll_area') and self.regressors_scroll_area:
                scroll_area = self.regressors_scroll_area
                
                scroll_area.viewport().update()
                scroll_area.updateGeometry()
                
                # Update the scroll content widget
                scroll_content = scroll_area.widget()
                if scroll_content:
                    scroll_content.updateGeometry()
                    scroll_content.update()
                    
                # Also update the parent widget's layout
                parent_layout = scroll_area.parent().layout()
                if parent_layout:
                    parent_layout.update()
                    
        except Exception as e:
            # If update fails, just continue - it's not critical
            pass

