# -*- coding: utf-8 -*-
"""
PyQt5 widget for choosing scaling methods for the search pipeline.

Each SCALING_PARAM_GRIDS method is a card (toggle, summary, info). No GUI
hyperparameters: Power, Quantile and Normalizer are tuned via
SCALING_OPTIMIZATION_GRIDS. Clustering hides Quantile and Normalizer; ``None``
is always offered. Selections go to parent.scaling_configs, and
get_scaling_config() returns [(method, params), ...].
"""
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QScrollArea, QGroupBox, QPushButton, 
                             QFormLayout, QFrame, QComboBox, QSpinBox, 
                             QDoubleSpinBox, QLineEdit, QTextEdit, QDialog, 
                             QLabel, QMessageBox, QSizePolicy)
from shared.app.mac_modifications import set_visible_when_parented, show_when_parented
from shared.gui.gui_theme import ToggleSwitch, create_config_button, create_info_button, reparent_widget
from shared.gui.select_all_toggle import (
    apply_select_all_toggle,
    create_select_all_bar,
    sync_select_all_button,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QDesktopServices
from PyQt5.QtCore import QUrl
from shared.pipeline.scaling import SCALING_PARAM_GRIDS
from shared.results.abbreviations import format_gui_method_label

try:
    from clustering.clustering_config import (
        CLUSTERING_EXCLUDED_SCALING_METHODS,
        CLUSTERING_ONLY_SCALING_METHODS,
    )
except ImportError:
    try:
        from clustering_config import (
            CLUSTERING_EXCLUDED_SCALING_METHODS,
            CLUSTERING_ONLY_SCALING_METHODS,
        )
    except ImportError:
        CLUSTERING_EXCLUDED_SCALING_METHODS = frozenset({
            'Quantile Transformer',
            'Normalizer',
        })
        CLUSTERING_ONLY_SCALING_METHODS = frozenset({'None'})

# Hyperparameter keys tuned by the search (not shown in the GUI)
_SCALING_TUNED_PARAM_KEYS = {
    'Power Transformer': frozenset({'method', 'power_method'}),
    'Quantile Transformer': frozenset({'output_distribution'}),
    'Normalizer': frozenset({'norm'}),
}

SCALING_METHOD_SUMMARIES = {
    'None': 'Skip scaling — keep imputed feature values as-is.',
    'Standard Scaler': 'Subtracts mean, divides by standard deviation.',
    'Min-Max Scaler': 'Scales to a fixed range (0-1).',
    'Robust Scaler': 'Uses median and IQR; robust to outliers.',
    'Max Absolute Scaler': 'Scales by each feature\'s maximum absolute value.',
    'Power Transformer': 'Stabilizes variance toward a Gaussian distribution.',
    'Quantile Transformer': 'Maps values to a normal or uniform distribution.',
    'Normalizer': 'Scales each sample to unit norm.',
}


class ScalingGUI:
    """Class containing all scaling-related GUI functions"""
    
    def __init__(self, parent_gui):
        """
        Initialize ScalingGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        self.scaling_method_checkboxes = {}
        self.scaling_method_name_labels = {}
        self.scaling_method_config_widgets = {}
        # scaling_configs lives on the parent (set up in parent.__init__).
        self.scaling_method_info_buttons = {}
        self.scaling_method_config_buttons = {}
        self.scaling_method_row_widgets = {}
    
    @property
    def scaling_configs(self):
        """Access parent's scaling_configs"""
        return self.parent.scaling_configs
    
    @scaling_configs.setter
    def scaling_configs(self, value):
        """Set parent's scaling_configs"""
        self.parent.scaling_configs = value

    def _create_scaling_method_card(self, method, param_grid):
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
        self.scaling_method_checkboxes[method] = toggle
        header_layout.addWidget(toggle, 0, Qt.AlignVCenter)

        text_column = QVBoxLayout()
        text_column.setContentsMargins(0, 0, 0, 0)
        text_column.setSpacing(2)

        name_label = QLabel(format_gui_method_label(method, 'scaling'))
        name_label.setObjectName('MethodNameFeatureCompact')
        name_label.setWordWrap(True)
        self.scaling_method_name_labels[method] = name_label
        text_column.addWidget(name_label)

        summary = SCALING_METHOD_SUMMARIES.get(
            method,
            'Feature scaling method for preprocessing.',
        )
        summary_label = QLabel(summary)
        summary_label.setObjectName('MethodCardSummary')
        summary_label.setWordWrap(True)
        text_column.addWidget(summary_label)

        text_host = QWidget()
        text_host.setLayout(text_column)
        header_layout.addWidget(text_host, 1, Qt.AlignVCenter)

        if param_grid:
            config_btn = create_config_button(
                on_click=lambda checked, m=method: self.toggle_scaling_advanced_config(m),
            )
            self.scaling_method_config_buttons[method] = config_btn
            header_layout.addWidget(config_btn, 0, Qt.AlignVCenter)

        info_btn = create_info_button(
            on_click=lambda checked, m=method: self.show_scaling_method_info(m),
        )
        self.scaling_method_info_buttons[method] = info_btn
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
        self.scaling_method_config_widgets[method] = (advanced_config_widget, config_form)
        card_layout.addWidget(advanced_config_widget)

        toggle.toggled.connect(lambda checked, m=method: self.toggle_scaling_method_visibility(m, checked))
        return card
    
    def create_scaling_widget(self):
        """Create the scaling configuration widget"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setMinimumHeight(600)
        scroll_area.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(6, 4, 6, 4)
        scroll_layout.setSpacing(4)
        scroll_layout.setAlignment(Qt.AlignTop)
        
        # Scaling methods group, with Select All at the top
        scaling_group = QGroupBox('Scaling Methods')
        group_layout = QVBoxLayout()
        group_layout.setContentsMargins(8, 10, 8, 8)
        group_layout.setSpacing(8)
        group_layout.addWidget(self._create_scaling_select_all_bar(list(SCALING_PARAM_GRIDS.keys())))

        # Create a 2-column card grid
        grid_host = QWidget()
        grid_layout = QGridLayout(grid_host)
        grid_layout.setHorizontalSpacing(12)
        grid_layout.setVerticalSpacing(12)
        grid_layout.setContentsMargins(0, 0, 0, 0)
        self.scaling_methods_grid_host = grid_host
        self.scaling_methods_grid = grid_layout
        
        scaling_methods = list(SCALING_PARAM_GRIDS.keys())
        
        for idx, method in enumerate(scaling_methods):
            param_grid = SCALING_PARAM_GRIDS.get(method, {})
            row = idx // 2
            col = idx % 2
            method_card = self._create_scaling_method_card(method, param_grid)
            grid_layout.addWidget(method_card, row, col)
            self.scaling_method_row_widgets[method] = method_card

        grid_layout.setColumnStretch(0, 1)
        grid_layout.setColumnStretch(1, 1)
        group_layout.addWidget(grid_host)
        
        scaling_group.setLayout(group_layout)
        scroll_layout.addWidget(scaling_group)
        scroll_layout.addStretch(1)
        
        scroll_area.setWidget(scroll_content)
        
        layout.addWidget(scroll_area)
        self.parent.stacked_widget.addWidget(widget)
        self._sync_scaling_select_all_button()

    def _create_scaling_select_all_bar(self, method_names):
        names = list(method_names)
        self.scaling_select_all_method_names = names
        bar, btn = create_select_all_bar(
            lambda _checked=False: self._on_scaling_select_all_clicked(),
            tooltip=(
                'Select all visible scaling methods. '
                'Click again to unselect all.'
            ),
        )
        self.scaling_select_all_button = btn
        return bar

    def _sync_scaling_select_all_button(self):
        sync_select_all_button(
            getattr(self, 'scaling_select_all_button', None),
            self.scaling_method_checkboxes,
            getattr(self, 'scaling_select_all_method_names', None),
            row_widgets=self.scaling_method_row_widgets,
        )

    def _on_scaling_select_all_clicked(self):
        apply_select_all_toggle(
            self.scaling_method_checkboxes,
            getattr(self, 'scaling_select_all_method_names', None),
            row_widgets=self.scaling_method_row_widgets,
        )
        self._sync_scaling_select_all_button()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def _scaling_method_excluded_for_mode(self, method: str) -> bool:
        mode = str(getattr(self.parent, 'current_mode', 'classification') or '').strip().lower()
        is_clustering = mode == 'clustering'
        # Scaling None is available in every task mode.
        if method == 'None':
            return False
        return (
            (is_clustering and method in CLUSTERING_EXCLUDED_SCALING_METHODS)
            or ((not is_clustering) and method in CLUSTERING_ONLY_SCALING_METHODS)
        )

    def update_for_mode(self):
        """Hide scaling methods that are not suitable for the active mode."""
        for method, cb in self.scaling_method_checkboxes.items():
            excluded = self._scaling_method_excluded_for_mode(method)
            row = self.scaling_method_row_widgets.get(method)
            if row is not None:
                set_visible_when_parented(row, not excluded)
            if excluded and cb.isChecked():
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)
                self.toggle_scaling_method_visibility(method, False)
        self._reflow_scaling_grid()
        self._sync_scaling_select_all_button()

    def _reflow_scaling_grid(self):
        """Pack mode-allowed scaling cards into a tight 2-column grid.

        Do not use ``isVisible()``: cards on a hidden QStackedWidget page (and
        widgets just taken out of a layout) report not visible, which would
        drop every card and leave only Select All.
        """
        grid = getattr(self, 'scaling_methods_grid', None)
        host = getattr(self, 'scaling_methods_grid_host', None)
        if grid is None or host is None:
            return
        while grid.count():
            item = grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                reparent_widget(widget, host)
        keep = [
            method
            for method in SCALING_PARAM_GRIDS.keys()
            if method in self.scaling_method_row_widgets
            and not self._scaling_method_excluded_for_mode(method)
        ]
        for idx, method in enumerate(keep):
            card = self.scaling_method_row_widgets[method]
            card.hide()
            if card.parentWidget() is not host:
                reparent_widget(card, host)
            grid.addWidget(card, idx // 2, idx % 2)
            show_when_parented(card)
        for method, card in self.scaling_method_row_widgets.items():
            if self._scaling_method_excluded_for_mode(method):
                card.hide()
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

    def show_scaling_method_info(self, method):
        """Show information about the selected scaling method."""
        
        # Note: keys must match the method names in SCALING_PARAM_GRIDS exactly
        method_info = {
            'None': {
                'title': 'None (No Scaling)',
                'description': (
                    'Identity / passthrough step. Feature values after imputation '
                    'are left unchanged. Useful when features are already on a '
                    'comparable scale, or when you want an unscaled baseline next '
                    'to Standard / Robust / Power transforms.'
                ),
                'parameters': 'No parameters',
                'default_values': 'Default Values:\n• No parameters',
                'advantages': (
                    '• Preserves original feature magnitudes\n'
                    '• Useful baseline after imputation\n'
                    '• Avoids distorting already-scaled data\n'
                    '• Simple and reproducible'
                ),
                'disadvantages': (
                    '• Distance- and margin-based models may be dominated by large-scale features\n'
                    '• Not a substitute for careful feature engineering\n'
                    '• Many ML methods still prefer standardized inputs'
                ),
                'link': 'https://scikit-learn.org/stable/modules/preprocessing.html'
            },
            'Standard Scaler': {
                'title': 'Standard Scaler',
                'description': 'Standardizes features by removing the mean and scaling to unit variance. The standard score of a sample x is calculated as: z = (x - μ) / σ where μ is the mean and σ is the standard deviation.',
                'parameters': 'No parameters (uses default sklearn settings)',
                'default_values': 'Default Values:\n• No parameters (uses sklearn defaults)',
                'advantages': '• Centers data around zero\n• Scales to unit variance\n• Works well with many algorithms\n• Handles outliers better than MinMax',
                'disadvantages': '• Sensitive to outliers\n• Assumes normal distribution\n• May not work well with sparse data',
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html'
            },
            'Min-Max Scaler': {
                'title': 'Min-Max Scaler',
                'description': 'Transforms features by scaling each feature to a given range, typically [0, 1]. The transformation is given by: X_scaled = (X - X_min) / (X_max - X_min)',
                'parameters': 'No parameters (uses default sklearn settings)',
                'default_values': 'Default Values:\n• No parameters (uses sklearn defaults)',
                'advantages': '• Bounds data to [0,1] range\n• Preserves zero entries in sparse data\n• Easy to interpret\n• Good for algorithms that expect bounded input',
                'disadvantages': '• Very sensitive to outliers\n• May not work well with algorithms that assume zero-centered data\n• Can compress data if outliers are present',
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html'
            },
            'Robust Scaler': {
                'title': 'Robust Scaler',
                'description': 'Scales features using statistics that are robust to outliers. This scaler removes the median and scales the data according to the quantile range (IQR).',
                'parameters': 'No parameters (uses default sklearn settings)',
                'default_values': 'Default Values:\n• No parameters (uses sklearn defaults)',
                'advantages': '• Robust to outliers\n• Uses median and IQR\n• Good for data with outliers\n• More robust than StandardScaler',
                'disadvantages': '• May not center data exactly at zero\n• IQR can be zero for some features\n• Less interpretable than other methods',
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html'
            },
            'Max Absolute Scaler': {
                'title': 'Max Absolute Scaler',
                'description': 'Scales each feature by its maximum absolute value. This estimator scales and translates each feature individually such that the maximal absolute value of each feature in the training set will be 1.0.',
                'parameters': 'No parameters (uses default sklearn settings)',
                'default_values': 'Default Values:\n• No parameters (uses sklearn defaults)',
                'advantages': '• Preserves sparsity\n• Works well with sparse data\n• Scales to [-1, 1] range\n• Robust to outliers',
                'disadvantages': '• May not center data\n• Less commonly used\n• May not work well with algorithms expecting zero-centered data',
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MaxAbsScaler.html'
            },
            'Power Transformer': {
                'title': 'Power Transformer',
                'description': 'Applies a power transformation to make data more Gaussian-like, using Yeo-Johnson (sklearn\'s default).',
                'parameters': 'method: yeo-johnson (fixed; not tuned)',
                'default_values': 'method: yeo-johnson',
                'advantages': '• Makes data more Gaussian-like\n• Handles skewness\n• Works with zero/negative values\n• Good for algorithms assuming normality',
                'disadvantages': '• More complex than simple scaling\n• May not always improve performance\n• Can be computationally expensive',
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html'
            },
            'Quantile Transformer': {
                'title': 'Quantile Transformer',
                'description': 'Transforms features to follow a normal or uniform distribution using quantile information. This method transforms the features to follow a uniform or a normal distribution.',
                'parameters': 'output_distribution: normal or uniform (tuned automatically during search)',
                'default_values': 'Search space:\n• output_distribution: normal, uniform',
                'advantages': '• Robust to outliers\n• Can map to any distribution\n• Handles non-linear relationships\n• Good for algorithms sensitive to data distribution',
                'disadvantages': '• Computationally expensive\n• May distort relationships\n• Less interpretable\n• Can be unstable with small datasets',
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing/QuantileTransformer.html'
            },
            'Normalizer': {
                'title': 'Normalizer',
                'description': 'Normalize samples individually to unit norm. Each sample (i.e., each row of the data matrix) with at least one non zero component is rescaled independently of other samples.',
                'parameters': 'norm: l1, l2, or max (tuned automatically during search)',
                'default_values': 'Search space:\n• norm: l1, l2, max',
                'advantages': '• Scales samples to unit norm\n• Good for text classification\n• Works well with cosine similarity\n• Preserves sparsity',
                'disadvantages': '• Not suitable for all algorithms\n• May not work well with distance-based methods\n• Can distort feature relationships\n• Less commonly used',
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.Normalizer.html'
            }
        }
        
        if method in method_info:
            info = method_info[method]
            # Format the text without the link
            formatted_text = f"""
{info['title']}

Description:
{info['description']}

Parameters:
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
            dialog.setFixedSize(600, 500)
            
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
            QMessageBox.information(self.parent, "Information", f"No information available for {method}")
    
    def toggle_scaling_advanced_config(self, method):
        """Toggle visibility of the advanced configuration widget for a specific scaling method."""
        config_widget, form = self.scaling_method_config_widgets[method]
        
        # Check if this method has a config button (i.e., has parameters)
        if method in self.scaling_method_config_buttons:
            config_btn = self.scaling_method_config_buttons[method]
            
            is_visible = not config_widget.isVisible()
            config_widget.setVisible(is_visible)
            
            if is_visible:
                config_btn.setText("Hide Config")
                self.show_scaling_method_config(method, form)
            else:
                config_btn.setText("More Configs...")
                while form.rowCount():
                    form.removeRow(0)
        else:
            # Method has no parameters, so no config button exists
            # Just toggle the visibility of the config widget
            is_visible = not config_widget.isVisible()
            config_widget.setVisible(is_visible)
    
    def show_scaling_method_config(self, method, form):
        """Show configuration options for the selected scaling method"""
        param_grid = SCALING_PARAM_GRIDS.get(method, {})
        
        while form.rowCount():
            form.removeRow(0)
        
        # Opening the config does not select the method; keep any existing config.
        if method not in self.scaling_configs:
            self.scaling_configs[method] = {'method': method}
        else:
            self.scaling_configs[method]['method'] = method
        widget_refs = {}
        
        for pname, pinfo in param_grid.items():
            if pinfo['type'] == 'combo':
                combo = QComboBox()
                combo.setFont(QFont('Arial', 10))
                combo.addItems([str(v) for v in pinfo['values']])
                combo.setFixedWidth(150)
                combo.setCurrentText(str(pinfo.get('default', pinfo['values'][0])))
                form.addRow(f'{pname}:', combo)
                widget_refs[pname] = combo
                def make_update_fn(pn, c):
                    return lambda: self._update_scaling_config_combo(method, pn, c)
                combo.currentTextChanged.connect(make_update_fn(pname, combo))
                self._update_scaling_config_combo(method, pname, combo)
            elif pinfo['type'] == 'entry':
                default = pinfo.get('default', 0)
                if isinstance(default, int):
                    widget = QSpinBox()
                    widget.setFont(QFont('Arial', 10))
                    widget.setRange(1, 10000)
                    widget.setValue(default)
                    widget.setFixedWidth(100)
                elif isinstance(default, float):
                    widget = QDoubleSpinBox()
                    widget.setFont(QFont('Arial', 10))
                    widget.setDecimals(3)
                    widget.setRange(-1e6, 1e6)
                    widget.setValue(default)
                    widget.setFixedWidth(100)
                else:
                    widget = QLineEdit(str(default))
                    widget.setFont(QFont('Arial', 10))
                    widget.setFixedWidth(100)
                form.addRow(f'{pname}:', widget)
                widget_refs[pname] = widget
                def make_update_fn(pn, w):
                    return lambda: self._update_scaling_config_entry(method, pn, w)
                if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                    widget.valueChanged.connect(make_update_fn(pname, widget))
                else:
                    widget.textChanged.connect(make_update_fn(pname, widget))
                self._update_scaling_config_entry(method, pname, widget)
    
    def toggle_scaling_method_visibility(self, method, checked):
        """Toggle scaling method selection"""
        if checked:
            # Keep the user's previous parameter choices if present.
            if method not in self.scaling_configs:
                self.scaling_configs[method] = {'method': method}
            else:
                self.scaling_configs[method]['method'] = method
        else:
            self.scaling_configs.pop(method, None)
        self._sync_scaling_select_all_button()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()
            
    def _update_scaling_config_entry(self, method, pname, widget):
        """Update scaling config entry"""
        if isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
            self.scaling_configs[method][pname] = widget.value()
        else:
            self.scaling_configs[method][pname] = widget.text()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()
            
    def _update_scaling_config_combo(self, method, pname, combo):
        """Update scaling config combo"""
        self.scaling_configs[method][pname] = combo.currentText()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()
        
    def get_scaling_config(self):
        """Get scaling configuration (method selection only; tuned params excluded)."""
        configs = []
        for method, cfg in self.scaling_configs.items():
            checkbox = self.scaling_method_checkboxes.get(method)
            # Skip methods that are not checked in the UI.
            if checkbox is not None and not checkbox.isChecked():
                continue
            params = {k: v for k, v in cfg.items() if k != 'method'}
            tuned_keys = _SCALING_TUNED_PARAM_KEYS.get(method, frozenset())
            params = {k: v for k, v in params.items() if k not in tuned_keys}
            configs.append((method, params))
        return configs

