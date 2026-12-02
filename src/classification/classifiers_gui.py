"""
Classifier selection page for classification pipelines.

``ClassifiersGUI`` shows method cards (toggle, name, info button for the docs
dialog), Select All / Unselect All and optional advanced hyperparameter widgets
seeded from the grids. Selections go to ``classifier_configs`` on the parent
GUI and drive the search. Models and param grids come from ``Classifiers``;
this module is presentation only.
"""
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QScrollArea, QGroupBox, QPushButton, 
                             QFormLayout, QFrame, QComboBox, QSpinBox, 
                             QDoubleSpinBox, QLineEdit, QTextEdit, QDialog, 
                             QLabel, QMessageBox, QSizePolicy)
from shared.gui.gui_theme import ToggleSwitch, create_info_button
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QDesktopServices
from PyQt5.QtCore import QUrl
try:
    from .classifiers import Classifiers, summarize_param_distributions
except ImportError:  # pragma: no cover - flat test imports
    from classifiers import Classifiers, summarize_param_distributions
from shared.results.abbreviations import format_gui_method_label

CLASSIFIER_METHOD_SUMMARIES = {
    'Logistic Regression': 'Linear model for class probabilities; search grid centered on sklearn defaults.',
    'Lasso Regression': 'Logistic model with L1 penalty; promotes sparse feature selection.',
    'Elastic Net': 'Logistic model with mixed L1/L2 regularization for correlated features.',
    'Decision Tree': 'Tree of split rules; interpretable; curated Grid / Random search space.',
    'K-Nearest Neighbors': 'Classifies by majority vote among k nearest neighbors.',
    'Support Vector Classifier': 'Finds the maximum-margin separating hyperplane.',
    'Random Forest': 'Ensemble of decision trees; large-but-safe search around defaults.',
    'AdaBoost': 'Sequential boosting that weights misclassified samples.',
    'Extra Trees': 'Extremely randomized trees for lower variance.',
    'Bagging': 'Bootstrap aggregation over multiple base models.',
    'Gradient Boosting': 'Sequential trees that correct prior errors.',
    'XGBoost': 'Optimized gradient boosting; search includes XGB defaults.',
    'Naive Bayes': 'Probabilistic classifier assuming feature independence.',
    'Multi-Layer Perceptron': 'Feed-forward neural network for nonlinear patterns.',
    'Stacking': 'Meta-learner combines predictions from base models.',
}


class ClassifiersGUI:
    """Class containing all classifier-related GUI functions"""
    
    def __init__(self, parent_gui):
        """
        Initialize ClassifiersGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        # Initialize classifier-related attributes
        self.classifier_checkboxes = {}
        self.classifier_name_labels = {}
        self.classifier_config_widgets = {}
        # Use parent's classifier_configs to keep them in sync
        # Note: parent.classifier_configs is initialized in parent.__init__
        self.classifier_info_buttons = {}
        self.classifier_config_buttons = {}
        self.classifier_method_row_widgets = {}
        self.classifiers_scroll_area = None
    
    @property
    def classifier_configs(self):
        """
        Selected classifier configs dict, stored on the parent GUI.

        Proxy so this module always reads/writes ``parent.classifier_configs``
        (enabled models and optional hyperparameter overrides) instead of
        keeping a separate copy that could drift out of sync.
        """
        return self.parent.classifier_configs
    
    @classifier_configs.setter
    def classifier_configs(self, value):
        """Replace the parent's ``classifier_configs`` dict (same shared store)."""
        self.parent.classifier_configs = value

    def _create_classifier_method_card(self, clf_name):
        """
        Build one method card: ``ToggleSwitch``, method name (summary in tooltip)
        and an info button for the docs dialog. Also attaches a hidden
        advanced-config panel used by legacy ``show_classifier_method_config``.
        Toggling calls ``toggle_classifier_method_visibility``.
        """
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
        self.classifier_checkboxes[clf_name] = toggle
        header_layout.addWidget(toggle, 0, Qt.AlignVCenter)

        summary = CLASSIFIER_METHOD_SUMMARIES.get(
            clf_name,
            'Machine learning classification algorithm.',
        )
        name_label = QLabel(format_gui_method_label(clf_name, 'classifier'))
        name_label.setObjectName('MethodNameFeatureCompact')
        name_label.setWordWrap(False)
        name_label.setToolTip(f'{clf_name}\n{summary}')
        self.classifier_name_labels[clf_name] = name_label
        header_layout.addWidget(name_label, 1, Qt.AlignVCenter)

        info_btn = create_info_button(
            on_click=lambda checked, m=clf_name: self.show_classifier_method_info(m),
        )
        self.classifier_info_buttons[clf_name] = info_btn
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
        self.classifier_config_widgets[clf_name] = (advanced_config_widget, config_form)
        card_layout.addWidget(advanced_config_widget)

        toggle.toggled.connect(
            lambda checked, n=clf_name: self.toggle_classifier_method_visibility(n, checked),
        )
        return card

    def create_classifiers_widget(self):
        """Create the classifiers configuration widget"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(6, 2, 6, 4)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignTop)

        clf_obj = Classifiers()
        classifier_names = list(clf_obj.param_grids.keys())

        classifiers_group = QGroupBox('Classification Algorithms')
        classifiers_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        classifiers_grid = QGridLayout()
        classifiers_grid.setHorizontalSpacing(8)
        classifiers_grid.setVerticalSpacing(4)
        classifiers_grid.setContentsMargins(4, 6, 4, 6)

        for idx, clf_name in enumerate(classifier_names):
            row = idx // 2
            col = idx % 2
            method_card = self._create_classifier_method_card(clf_name)
            classifiers_grid.addWidget(method_card, row, col)
            self.classifier_method_row_widgets[clf_name] = method_card

        classifiers_grid.setColumnStretch(0, 1)
        classifiers_grid.setColumnStretch(1, 1)

        classifiers_outer = QVBoxLayout()
        classifiers_outer.setContentsMargins(0, 0, 0, 0)
        classifiers_outer.setSpacing(2)
        classifiers_outer.addWidget(self._create_select_all_bar(classifier_names))
        classifiers_outer.addLayout(classifiers_grid)
        classifiers_group.setLayout(classifiers_outer)
        layout.addWidget(classifiers_group)
        layout.addStretch(1)

        self.classifiers_scroll_area = None
        self._sync_select_all_button(classifier_names)
        self.parent.stacked_widget.addWidget(widget)

    def _create_select_all_bar(self, model_names) -> QWidget:
        """Select All / Unselect All toggle for classification models."""
        bar = QWidget()
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(0, 4, 0, 6)
        bar_layout.setSpacing(8)

        btn = QPushButton('Select All')
        btn.setObjectName('SecondaryButton')
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(
            'Select all available classification models. '
            'Click again to unselect all.'
        )
        names = list(model_names)
        btn.clicked.connect(lambda _checked=False: self._on_select_all_clicked(names))
        self.classifier_select_all_button = btn
        self.classifier_select_all_model_names = names
        bar_layout.addWidget(btn, 0, Qt.AlignLeft)
        bar_layout.addStretch(1)
        return bar

    def _enabled_toggles_for_models(self, model_names):
        toggles = []
        for name in model_names:
            toggle = self.classifier_checkboxes.get(name)
            if toggle is not None and toggle.isEnabled():
                toggles.append(toggle)
        return toggles

    def _all_enabled_models_selected(self, model_names) -> bool:
        toggles = self._enabled_toggles_for_models(model_names)
        return bool(toggles) and all(t.isChecked() for t in toggles)

    def _sync_select_all_button(self, model_names=None) -> None:
        btn = getattr(self, 'classifier_select_all_button', None)
        if btn is None:
            return
        names = model_names
        if names is None:
            names = getattr(self, 'classifier_select_all_model_names', None) or []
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

    def show_classifier_method_info(self, clf_name):
        """Show information about the classifier method"""
        description = self.get_classifier_method_description(clf_name)
        link = self.get_classifier_method_link(clf_name)
        
        dialog = QDialog(self.parent)
        dialog.setWindowTitle(f"Classifier Method: {clf_name}")
        dialog.setModal(False)
        dialog.setFixedSize(600, 500)
        
        layout = QVBoxLayout(dialog)
        
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont("Arial", 9))
        text_display.setObjectName('InfoDialogText')
        
        formatted_text = f"""
{clf_name}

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
    
    def _random_search_bounds_section(self, clf_name: str) -> str:
        """Append live Random Search distribution bounds for one classifier."""
        try:
            space = Classifiers().param_distributions.get(clf_name)
        except Exception:
            space = None
        if space is None:
            return ''
        summary = summarize_param_distributions(space)
        if not summary:
            return ''
        lines = ['\n\nRandom Search distributions (QuadML Balanced bounds):']
        for key, text in summary.items():
            short = key.replace('classifier__', '')
            lines.append(f'• {short}: {text}')
        return '\n'.join(lines)

    def get_classifier_method_description(self, clf_name):
        """Get description for classifier method (matches classifiers.py search grids)."""
        shared_search_note = (
            'Search policy:\n'
            '• Grid Search tries every listed combination (curated large-but-safe grid); '
            'Search Budget narrows or widens each list.\n'
            '• Random Search samples scipy distributions (and categorical lists) with '
            'n_iter from the Iterations control (Search Budget sets it to 10/100/1000 '
            'for Fast/Balanced/Thorough; not capped by grid size).\n'
            '• Distribution bounds match Grid Search endpoints and stay fixed at every '
            'Search Budget — only the Iterations count changes.\n'
            '• Each Grid Search list includes typical library defaults, so at Balanced and '
            'Thorough the default setting is a candidate; Fast keeps only the first and '
            'last value of each list.'
        )
        descriptions = {
            'Logistic Regression': (
                'Logistic Regression: linear model of class probabilities via the logistic function.\n\n'
                'Key Points:\n'
                '• sklearn defaults: C=1.0, penalty=l2, solver=lbfgs\n'
                '• Good baseline for linearly separable problems\n'
                '• Outputs class probabilities for ROC/PR analysis\n\n'
                'Grid Search values (QuadML):\n'
                '• C: 0.01, 0.1, 1.0, 10.0, 100.0\n'
                '• penalty: l2 (fixed; matches lbfgs)\n'
                '• solver: lbfgs\n'
                '• Grid combos: 5\n\n'
                f'{shared_search_note}'
            ),
            'Lasso Regression': (
                "Lasso Regression (Classification): Logistic Regression with L1 penalty "
                "(not sklearn's regression-only Lasso).\n\n"
                'Key Points:\n'
                '• L1 encourages sparse coefficients (feature selection effect)\n'
                '• Uses saga solver (required for L1 logistic)\n'
                '• Supports binary and multiclass classification\n\n'
                'Grid Search values (QuadML):\n'
                '• C: 0.01, 0.1, 1.0, 10.0, 100.0 (default 1.0 included)\n'
                '• solver: saga\n'
                '• penalty: l1 (fixed for this classifier)\n'
                '• Grid combos: 5\n\n'
                f'{shared_search_note}'
            ),
            'Elastic Net': (
                'Elastic Net (Classification): Logistic Regression with elastic-net regularization.\n\n'
                'Key Points:\n'
                '• Mixes L1 sparsity with L2 stability for correlated features\n'
                '• sklearn-style defaults: C=1.0, l1_ratio=0.5, solver=saga\n\n'
                'Grid Search values (QuadML):\n'
                '• C: 0.01, 0.1, 1.0, 10.0, 100.0\n'
                '• l1_ratio: 0.15, 0.5, 0.85\n'
                '• solver: saga\n'
                '• Grid combos: 15\n\n'
                f'{shared_search_note}'
            ),
            'Decision Tree': (
                'Decision Tree: interpretable tree of feature splits.\n\n'
                'Key Points:\n'
                '• sklearn defaults: max_depth=None, criterion=gini, min_samples_split=2, '
                'min_samples_leaf=1\n'
                '• Can capture non-linear patterns; prone to overfitting without depth limits\n\n'
                'Grid Search values (QuadML):\n'
                '• max_depth: None, 5, 10, 20\n'
                '• criterion: gini, entropy\n'
                '• min_samples_split: 2, 10\n'
                '• min_samples_leaf: 1, 4\n'
                '• Grid combos: 32\n\n'
                f'{shared_search_note}'
            ),
            'K-Nearest Neighbors': (
                'K-Nearest Neighbors: majority vote among the k closest training samples.\n\n'
                'Key Points:\n'
                '• sklearn defaults: n_neighbors=5, weights=uniform, metric=minkowski\n'
                '• Sensitive to feature scaling; can be slow on large datasets\n\n'
                'Grid Search values (QuadML):\n'
                '• n_neighbors: 3, 5, 7, 11, 15, 20, 25, 30, 35, 40\n'
                '• weights: uniform, distance\n'
                '• metric: minkowski, euclidean, manhattan\n'
                '• Grid combos: 60\n\n'
                f'{shared_search_note}'
            ),
            'Support Vector Classifier': (
                'Support Vector Classifier: maximum-margin separating hyperplane.\n\n'
                'Key Points:\n'
                '• sklearn defaults: C=1.0, gamma=scale, kernel=rbf\n'
                '• Effective in high dimensions; kernel trick for non-linear boundaries\n\n'
                'Grid Search values (QuadML):\n'
                '• C: 0.1, 1.0, 10.0\n'
                '• gamma: scale, auto, 0.01, 0.1\n'
                '• kernel: rbf (linear omitted: libsvm is very slow on it; use Logistic Regression)\n'
                '• Grid combos: 12\n\n'
                f'{shared_search_note}'
            ),
            'Random Forest': (
                'Random Forest: ensemble of randomized decision trees with majority vote.\n\n'
                'Key Points:\n'
                '• sklearn defaults: n_estimators=100, max_features=sqrt, max_depth=None, '
                'criterion=gini, min_samples_split=2, min_samples_leaf=1\n'
                '• Strong baseline for tabular classification\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 50, 100, 200\n'
                '• max_features: sqrt, log2\n'
                '• min_samples_split: 2, 10\n'
                '• min_samples_leaf: 1, 4\n'
                '• max_depth: None, 10, 20\n'
                '• criterion: gini, entropy\n'
                '• Grid combos: 144\n\n'
                f'{shared_search_note}'
            ),
            'AdaBoost': (
                'AdaBoost: sequential boosting that reweights misclassified samples.\n\n'
                'Key Points:\n'
                '• sklearn defaults: n_estimators=50, learning_rate=1.0, '
                'estimator=DecisionTree(max_depth=1)\n'
                '• Can be sensitive to label noise\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 50, 100, 200\n'
                '• learning_rate: 0.1, 0.5, 1.0\n'
                '• estimator: DecisionTree max_depth 1 or 2\n'
                '• Grid combos: 18\n\n'
                f'{shared_search_note}'
            ),
            'Extra Trees': (
                'Extra Trees: extremely randomized trees for lower variance.\n\n'
                'Key Points:\n'
                '• Same default family as Random Forest (n_estimators=100, max_features=sqrt, '
                'max_depth=None, min_samples_split=2)\n'
                '• More randomization than Random Forest\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 50, 100, 200\n'
                '• max_features: sqrt, log2\n'
                '• max_depth: None, 10, 20\n'
                '• min_samples_split: 2, 10\n'
                '• Grid combos: 36\n\n'
                f'{shared_search_note}'
            ),
            'Bagging': (
                'Bagging: bootstrap aggregation of base estimators.\n\n'
                'Key Points:\n'
                '• sklearn defaults: n_estimators=10, max_samples=1.0, max_features=1.0\n'
                '• Reduces variance; trains base models on bootstrap subsets\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 10, 50, 100\n'
                '• max_samples: 0.5, 0.8, 1.0\n'
                '• max_features: 0.5, 0.8, 1.0\n'
                '• Grid combos: 27\n\n'
                f'{shared_search_note}'
            ),
            'Gradient Boosting': (
                'Gradient Boosting: sequential trees that correct previous residuals.\n\n'
                'Key Points:\n'
                '• sklearn defaults: n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0\n'
                '• Strong accuracy on tabular data; deeper trees are costly\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 100, 200\n'
                '• learning_rate: 0.05, 0.1, 0.2\n'
                '• max_depth: 2, 3, 5 (around the default of 3)\n'
                '• subsample: 0.8, 1.0\n'
                '• Grid combos: 36\n\n'
                f'{shared_search_note}'
            ),
            'XGBoost': (
                'XGBoost: optimized gradient boosting with regularization.\n\n'
                'Key Points:\n'
                '• XGBClassifier defaults: n_estimators=100, learning_rate=0.3, max_depth=6, '
                'subsample=1.0, colsample_bytree=1.0, gamma=0\n'
                '• Handles missing values; strong structured-data performance\n\n'
                'Grid Search values (QuadML):\n'
                '• n_estimators: 100, 200\n'
                '• learning_rate: 0.1, 0.3\n'
                '• max_depth: 3, 6\n'
                '• subsample: 0.8, 1.0\n'
                '• colsample_bytree: 0.8, 1.0\n'
                '• Grid combos: 32\n\n'
                f'{shared_search_note}'
            ),
            'Naive Bayes': (
                'Gaussian Naive Bayes: probabilistic classifier assuming feature independence.\n\n'
                'Key Points:\n'
                '• sklearn default: var_smoothing=1e-9\n'
                '• Fast baseline; continuous features modeled as Gaussian\n\n'
                'Grid Search values (QuadML):\n'
                '• var_smoothing: 1e-9, 1e-8, 1e-7, 1e-6\n'
                '• Grid combos: 4\n\n'
                f'{shared_search_note}'
            ),
            'Multi-Layer Perceptron': (
                'Multi-Layer Perceptron: feed-forward neural net for non-linear patterns.\n\n'
                'Key Points:\n'
                '• sklearn defaults: hidden_layer_sizes=(100,), activation=relu, alpha=0.0001, '
                'learning_rate=constant\n'
                '• Sensitive to feature scaling; benefits from more data\n\n'
                'Grid Search values (QuadML):\n'
                '• hidden_layer_sizes: (100,), (50, 50), (100, 50)\n'
                '• activation: relu, tanh\n'
                '• alpha: 0.0001, 0.001\n'
                '• learning_rate: constant, adaptive\n'
                '• Grid combos: 12\n\n'
                f'{shared_search_note}'
            ),
            'Stacking': (
                'Stacking: meta-learner combines RandomForest, GradientBoosting, and SVC base models.\n\n'
                'Key Points:\n'
                '• Meta-learner is LogisticRegression (lbfgs) → penalty fixed to l2\n'
                '• sklearn-style default for meta C: 1.0\n\n'
                'Grid Search values (QuadML):\n'
                '• final_estimator__C: 0.1, 1.0, 10.0\n'
                '• final_estimator__penalty: l2\n'
                '• Grid combos: 3\n\n'
                f'{shared_search_note}'
            ),
        }
        base = descriptions.get(
            clf_name,
            f'{clf_name} is a machine learning classification algorithm.\n\n{shared_search_note}',
        )
        return base + self._random_search_bounds_section(clf_name)

    def get_classifier_method_link(self, clf_name):
        """Get external link for classifier method"""
        links = {
            'Logistic Regression': 'https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression',
            'Lasso Regression': 'https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression',
            'Elastic Net': 'https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression',
            'Decision Tree': 'https://scikit-learn.org/stable/modules/tree.html',
            'K-Nearest Neighbors': 'https://scikit-learn.org/stable/modules/neighbors.html',
            'Support Vector Classifier': 'https://scikit-learn.org/stable/modules/svm.html',
            'Random Forest': 'https://scikit-learn.org/stable/modules/ensemble.html#random-forests',
            'AdaBoost': 'https://scikit-learn.org/stable/modules/ensemble.html#adaboost',
            'Extra Trees': 'https://scikit-learn.org/stable/modules/ensemble.html#extremely-randomized-trees',
            'Bagging': 'https://scikit-learn.org/stable/modules/ensemble.html#bagging',
            'Gradient Boosting': 'https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting',
            'XGBoost': 'https://xgboost.readthedocs.io/',
            'Naive Bayes': 'https://scikit-learn.org/stable/modules/naive_bayes.html',
            'Multi-Layer Perceptron': 'https://scikit-learn.org/stable/modules/neural_network.html',
            'Stacking': 'https://scikit-learn.org/stable/modules/ensemble.html#stacking'
        }
        return links.get(clf_name, 'https://scikit-learn.org/stable/')
    
    def toggle_classifier_advanced_config(self, clf_name):
        """Toggle advanced configuration for classifier"""
        config_widget, form = self.classifier_config_widgets[clf_name]
        config_btn = self.classifier_config_buttons[clf_name]
        is_visible = config_widget.isVisible()
        config_widget.setVisible(not is_visible)
        
        # Update button text
        if is_visible:
            config_btn.setText('More Configs...')
        else:
            config_btn.setText('Hide Configs...')
            # Populate the form when showing
            self.show_classifier_method_config(clf_name, form)
            
            # Ensure the newly opened configuration is visible by scrolling to it
            # Find the scroll area and scroll to the config widget
            self.ensure_config_visibility(config_widget)
            
            # Force layout update to ensure proper sizing
            # Use a timer to ensure the update happens after the UI processes the visibility change
            QTimer.singleShot(100, self.update_scroll_area_layout)
    
    def show_classifier_method_config(self, clf_name, form):
        """
        Rebuild the advanced-config ``QFormLayout`` for one classifier from
        ``Classifiers.param_grids`` (spin boxes for int/float lists, combo box
        otherwise; KNN shows only ``classifier__n_neighbors``). Ensures a
        ``classifier_configs`` entry; edits call ``_update_classifier_config_entry``.
        """
        clf_obj = Classifiers()
        param_grid = clf_obj.param_grids.get(clf_name, {})
        
        # Clear existing form
        while form.rowCount():
            form.removeRow(0)
        
        # Initialize config
        if clf_name not in self.classifier_configs:
            self.classifier_configs[clf_name] = {'classifier': clf_name}
        
        for pname, values in param_grid.items():
            # Special case for KNN: only show n_neighbors parameter
            if clf_name == 'K-Nearest Neighbors' and pname != 'classifier__n_neighbors':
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
                    self._update_classifier_config_entry(clf_name, pn, w)
                return update_fn
            
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.valueChanged.connect(make_update_fn(pname, widget))
            elif isinstance(widget, QComboBox):
                widget.currentTextChanged.connect(make_update_fn(pname, widget))
            else:
                widget.textChanged.connect(make_update_fn(pname, widget))
            # Do not store the prefilled default. A key is pinned only
            # after the user changes this control.
    
    def toggle_classifier_method_visibility(self, clf_name, checked):
        """
        Handle enabling or disabling a classifier from its method-card toggle.

        When checked, ensures ``classifier_configs[clf_name]`` exists (at least
        ``{'classifier': clf_name}``) so the model is included in the run.
        When unchecked, removes that entry. Then refreshes the Select All button
        label and the parent's selected-configuration summary.
        """
        if checked:
            if clf_name not in self.classifier_configs:
                self.classifier_configs[clf_name] = {'classifier': clf_name}
        else:
            self.classifier_configs.pop(clf_name, None)
        self._sync_select_all_button()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()
    
    def _update_classifier_config_entry(self, clf_name, pname, widget):
        """Update classifier config entry"""
        if isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
            self.classifier_configs[clf_name][pname] = widget.value()
        elif isinstance(widget, QComboBox):
            grid_values = getattr(widget, '_grid_values', None)
            idx = widget.currentIndex()
            self.classifier_configs[clf_name][pname] = (
                grid_values[idx] if grid_values and 0 <= idx < len(grid_values)
                else widget.currentText()
            )
        else:
            self.classifier_configs[clf_name][pname] = widget.text()
    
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
        """Force a layout update of the scroll area to ensure proper sizing"""
        try:
            # Use the stored reference to the classifiers scroll area
            if hasattr(self, 'classifiers_scroll_area') and self.classifiers_scroll_area:
                scroll_area = self.classifiers_scroll_area
                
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
