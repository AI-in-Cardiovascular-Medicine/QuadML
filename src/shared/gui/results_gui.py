# -*- coding: utf-8 -*-
"""
PyQt5 Results step: load Final_Results.csv, filter combos, show metric cards.

Four panels: file selection, all-pipelines overview, method filters, and
results cards for the selected pipelines. Rows are normalized per mode
(classification, regression, survival, clustering). Cards show train/test (and
external) metrics and best parameters, with View Details, export, performance
comparison and metric-explanation dialogs. Switching mode restores the filters
and redisplays the results.
"""
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QApplication,
                             QLabel, QGroupBox, QComboBox, QLineEdit, QScrollArea,
                             QTextEdit, QTextBrowser, QDialog, QSizePolicy, QMessageBox, QFileDialog,
                             QTabWidget, QListWidget, QListWidgetItem,
                             QGridLayout, QTableWidget, QTableWidgetItem, QHeaderView)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from datetime import datetime
import os
import json
import pandas as pd
import numpy as np
from typing import Optional

from shared.app.mac_modifications import set_visible_when_parented
from shared.gui.gui_theme import (
    brand_compact_button_qss,
    brand_muted_button_qss,
    brand_primary_button_qss,
    brand_secondary_button_qss,
    brand_small_button_qss,
    install_combo_popup_theme,
    is_dark_mode,
    DARK_TOKENS,
    LIGHT_TOKENS,
)

from shared.results.results_format import format_metric_for_display, format_metric_for_results_table

from shared.results.abbreviations import (
    abbreviate_results_metric_label,
    canonical_imputation_filter_value,
    canonical_method_from_gui_label,
    combine_imputation_method_strategy,
    format_configuration_param_display,
    format_json_pipeline_header,
    format_results_metric_label_full,
    format_results_pipeline_header,
    gui_combo_canonical_value,
    model_gui_category_for_mode,
    normalize_results_mode,
    populate_gui_method_combo,
    restore_feature_selection_method_name,
    restore_dimensionality_reduction_method_name,
    restore_cleaning_method_name,
    restore_scaling_method_name,
    is_unused_pipeline_stage_value,
)
from shared.gui.feature_selection_gui import SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
from regression.regression_config import REGRESSION_FEATURE_SELECTION_METHODS
from classification.classification_config import CLASSIFICATION_FEATURE_SELECTION_METHODS

from regression.regression_results_format import (
    format_regression_csv_details_text,
    looks_like_regression_results,
    normalize_regression_result_row,
    normalize_regression_results_dataframe,
    regression_config_value,
    regression_metrics_card_rows,
    regression_split_metrics_for_row,
    regression_external_metrics_for_row,
)
from regression.regression_results_format import _filter_present_metrics as _regression_filter_present_metrics
from shared.app.survival_loader import (
    format_survival_csv_details_text,
    get_survival_results_metric_explanations,
    looks_like_survival_results,
    model_dir_has_survival_exports,
    normalize_survival_result_row,
    normalize_survival_results_dataframe,
    survival_export_metric_sections,
    survival_metrics_card_rows,
    is_descriptive_survival_result_row,
)
try:
    import sys, os as _os
    _sa_path = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), 'survival_analysis')
    if _sa_path not in sys.path:
        sys.path.insert(0, _sa_path)
    from survival_results_format import (
        survival_split_summary_metrics_for_split,
        survival_discrimination_metrics_for_row,
        survival_descriptive_metrics_for_row,
        survival_calibration_horizon_metrics_for_row,
        survival_td_auc_metrics_for_row,
        survival_fit_metrics_for_row,
    )
    from survival_results_format import _filter_present_metrics as _survival_filter_present_metrics
    _SURVIVAL_TABLE_HELPERS_AVAILABLE = True
except ImportError:
    _SURVIVAL_TABLE_HELPERS_AVAILABLE = False
try:
    from shared.app.clustering_loader import (
        clustering_metrics_card_rows,
        clustering_metrics_layout_for_row,
        format_clustering_csv_details_text,
        looks_like_clustering_results,
        model_dir_has_clustering_exports,
        normalize_clustering_result_row,
        normalize_clustering_results_dataframe,
    )
    CLUSTERING_RESULTS_FORMAT_AVAILABLE = True
except ImportError:
    CLUSTERING_RESULTS_FORMAT_AVAILABLE = False
try:
    from shared.results.results_format import (
        classification_split_metrics_for_row,
        classification_decision_threshold_card_line,
        format_classification_csv_details_text,
        normalize_classification_result_row,
        normalize_classification_results_dataframe,
        _filter_present_metrics as _classification_filter_present_metrics,
    )
    CLASSIFICATION_RESULTS_FORMAT_AVAILABLE = True
except ImportError:
    CLASSIFICATION_RESULTS_FORMAT_AVAILABLE = False
try:
    from classification.classification_explanations import (
        get_classification_results_metric_explanations,
    )
    CLASSIFICATION_EXPLANATIONS_AVAILABLE = True
except ImportError:
    CLASSIFICATION_EXPLANATIONS_AVAILABLE = False

    def get_classification_results_metric_explanations() -> str:
        return ''
try:
    from regression.regression_explanations import (
        get_regression_results_metric_explanations,
    )
    REGRESSION_EXPLANATIONS_AVAILABLE = True
except ImportError:
    REGRESSION_EXPLANATIONS_AVAILABLE = False

    def get_regression_results_metric_explanations() -> str:
        return ''
try:
    from shared.app.survival_loader import SURVIVAL_EXPLANATIONS_AVAILABLE
except ImportError:
    SURVIVAL_EXPLANATIONS_AVAILABLE = False

    def get_survival_results_metric_explanations() -> str:
        return ''
try:
    from shared.app.clustering_loader import (
        CLUSTERING_EXPLANATIONS_AVAILABLE,
        get_clustering_results_metric_explanations,
    )
except ImportError:
    CLUSTERING_EXPLANATIONS_AVAILABLE = False

    def get_clustering_results_metric_explanations() -> str:
        return ''

_EXPORT_OPTIONAL_CONFIG_COLUMNS = (
    'Problem Type', 'Class Labels', 'Decision Threshold', 'Decision Threshold Rule',
    'Decision Threshold Source', 'Search Candidates', 'CV Score', 'CV Score SD',
    'Harrell C-index | CV', 'Harrell C-index | CV SD', 'Harrell C-index | CV undefined folds',
    'Effective CV method', 'Search scoring', 'Imbalance mode', 'Class balance strategy',
)


class ResultsGUI:
    """Class containing all results-related GUI functions"""

    DEFAULT_CLEANING_FILTER_ITEMS = [
        'None', 'Interquartile Range', 'Z-Score', 'Modified Z-Score', 'Isolation Forest',
        'Local Outlier Factor', 'DBSCAN', 'One-Class SVM',
    ]
    DEFAULT_IMPUTATION_FILTER_ITEMS = [
        'simple_mean', 'simple_median', 'simple_most_frequent', 'simple_constant',
        'knn_imputer', 'matrix completion', 'iterative', 'missforest',
    ]
    DEFAULT_SCALING_FILTER_ITEMS = [
        'StandardScaler',
        'MinMaxScaler',
        'RobustScaler',
        'MaxAbsScaler',
        'PowerTransformer',
        'QuantileTransformer',
        'Normalizer',
    ]
    DEFAULT_FEATURE_FILTER_ITEMS = [
        'None', 'Select K Best', 'Recursive Feature Elimination',
        'Select Percentile', 'Select from Model', 'Boruta', 'Mutual Information', 'Lasso',
        'Variance Threshold', 'Sequential Forward Selection',
        'Sequential Backward Selection', 'Tree Based Feature Selection',
    ]
    
    def __init__(self, parent_gui):
        """
        Initialize ResultsGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        
        # References to widgets that need to be accessible from parent
        self.parent.results_file_display = QLineEdit()
        self.parent.current_file_label = QLabel("Current: No file selected")
        self.parent.cleaning_results_combo = QComboBox()
        self.parent.imputation_results_combo = QComboBox()
        self.parent.scaling_results_combo = QComboBox()
        self.parent.feature_results_combo = QComboBox()
        self.parent.classifier_results_combo = QComboBox()
        self.parent.results_content = QWidget()
        self.parent.results_content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.parent.results_layout = QVBoxLayout(self.parent.results_content)
        self.parent.results_layout.setSizeConstraint(QVBoxLayout.SetMinAndMaxSize)
        self._results_display_mode = None
        # Keeps the currently displayed pipeline results so we can re-render them in a pop-up.
        self._last_displayed_pipeline_results = None

        # Cached Final_Results load (path+mtime+mode) to avoid re-reading/normalizing on every tab visit.
        self._results_df_cache = None
        self._results_df_cache_key = None
        self._pipeline_results_cache = None
        self._pipeline_results_cache_key = None
        self._displayed_results_cache_key = None
        self._displayed_results_mode = None
        self._results_cards_stale = True

        # Performance comparison data storage
        self.performance_data = []
        self._current_sort_order = {}
        self._current_sort_column = None
        self.metric_explanations_bar = None
        self.metric_explanations_label = None
        self.metric_explanations_btn = None

    def _results_load_cache_key(self):
        """Return (path, mtime, mode) for the active results CSV, or None."""
        path = self._resolve_results_csv_path()
        if not path:
            return None
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        mode = getattr(self.parent, 'current_mode', 'classification')
        return (os.path.normcase(os.path.abspath(path)), mtime, mode)

    def _invalidate_results_load_cache(self) -> None:
        """Drop cached dataframe / pipeline rows; force card rebuild on next display."""
        self._results_df_cache = None
        self._results_df_cache_key = None
        self._pipeline_results_cache = None
        self._pipeline_results_cache_key = None
        self._displayed_results_cache_key = None
        self._displayed_results_mode = None
        self._results_cards_stale = True

    def _mark_results_cards_fresh(self) -> None:
        """Record that the current cards match the active CSV/mode."""
        self._displayed_results_cache_key = self._results_load_cache_key()
        self._displayed_results_mode = getattr(self.parent, 'current_mode', 'classification')
        self._results_cards_stale = False

    def _can_skip_results_redisplay(self, mode) -> bool:
        """True when Results cards are already shown for this file/mode/display mode."""
        if self._results_cards_stale:
            return False
        if mode not in ('all', 'filtered'):
            return False
        if getattr(self, '_results_display_mode', None) != mode:
            return False
        cache_key = self._results_load_cache_key()
        if not cache_key or cache_key != self._displayed_results_cache_key:
            return False
        if getattr(self.parent, 'current_mode', 'classification') != self._displayed_results_mode:
            return False
        if not self._last_displayed_pipeline_results:
            return False
        layout = getattr(self.parent, 'results_layout', None)
        return bool(layout is not None and layout.count() > 0)

    @staticmethod
    def _restore_pipeline_none_cells(data: dict) -> dict:
        """Restore pandas-NA Feature Selection / DR / Scaling / Cleaning cells to ``None``."""
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if 'Feature Selection' in out:
            out['Feature Selection'] = restore_feature_selection_method_name(
                out.get('Feature Selection'),
            )
        if 'Dimensionality Reduction' in out:
            out['Dimensionality Reduction'] = restore_dimensionality_reduction_method_name(
                out.get('Dimensionality Reduction'),
            )
        if 'Scaling Method' in out:
            out['Scaling Method'] = restore_scaling_method_name(out.get('Scaling Method'))
        if 'Cleaning Method' in out or 'cleaning_method' in out:
            raw = out.get('Cleaning Method', out.get('cleaning_method'))
            out['Cleaning Method'] = restore_cleaning_method_name(raw)
        return out

    @staticmethod
    def _row_dict_from_normalized_frame(row) -> dict:
        """Build a result row dict from an already frame-normalized CSV row."""
        data = row.to_dict() if hasattr(row, 'to_dict') else dict(row)
        return ResultsGUI._restore_pipeline_none_cells(data)

    def _csv_result_display_data(self, result: dict) -> dict:
        """Normalize CSV row data unless it already came from a frame-normalized load."""
        data = result.get('data') or {}
        if result.get('frame_normalized'):
            if isinstance(data, dict):
                data = ResultsGUI._restore_pipeline_none_cells(data)
            return data
        return self._normalize_results_row(data)

    def _refresh_metric_explanations_bar_for_mode(self) -> None:
        """Show metric-explanations help banner in classification, regression, survival, or clustering Results."""
        bar = self.metric_explanations_bar
        if bar is None:
            return
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        is_classification = current_mode == 'classification'
        is_regression = current_mode == 'regression'
        is_survival = current_mode == 'survival'
        is_clustering = current_mode == 'clustering'
        want_visible = (
            (is_classification and CLASSIFICATION_EXPLANATIONS_AVAILABLE)
            or (is_regression and REGRESSION_EXPLANATIONS_AVAILABLE)
            or (is_survival and SURVIVAL_EXPLANATIONS_AVAILABLE)
            or (is_clustering and CLUSTERING_EXPLANATIONS_AVAILABLE)
        )
        set_visible_when_parented(bar, want_visible)
        if self.metric_explanations_label is not None:
            if is_clustering:
                self.metric_explanations_label.setText(
                    'Need help understanding Silhouette score, Calinski–Harabasz, '
                    'Davies–Bouldin, and other metrics?',
                )
            elif is_survival:
                self.metric_explanations_label.setText(
                    'Need help choosing a pipeline? Don’t rank by C-index alone — '
                    'also use Mean Calibration, Slope, and ICI (open guide).',
                )
            elif is_regression:
                self.metric_explanations_label.setText(
                    'Need help understanding MAE, RMSE, R², MAPE, and other metrics?',
                )
            else:
                self.metric_explanations_label.setText(
                    'Need help understanding Accuracy, ROC-AUC, Precision, Recall, and other metrics?',
                )

    def show_results_metric_explanations(self) -> None:
        """Open metric-explanations dialog for the active Results mode."""
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        if current_mode == 'regression':
            self.show_regression_metric_explanations()
        elif current_mode == 'survival':
            self.show_survival_metric_explanations()
        elif current_mode == 'clustering':
            self.show_clustering_metric_explanations()
        else:
            self.show_classification_metric_explanations()

    def show_classification_metric_explanations(self) -> None:
        """Open dialog explaining classification metrics shown in Results."""
        if not CLASSIFICATION_EXPLANATIONS_AVAILABLE:
            QMessageBox.information(
                self.parent,
                'Metric Explanations',
                'Classification metric explanations are not available.',
            )
            return

        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Classification Results — Metric Explanations')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(get_classification_results_metric_explanations())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def show_regression_metric_explanations(self) -> None:
        """Open dialog explaining regression metrics shown in Results."""
        if not REGRESSION_EXPLANATIONS_AVAILABLE:
            QMessageBox.information(
                self.parent,
                'Metric Explanations',
                'Regression metric explanations are not available.',
            )
            return

        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Regression Results — Metric Explanations')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(get_regression_results_metric_explanations())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def show_survival_metric_explanations(self) -> None:
        """Open dialog explaining survival metrics shown in Results."""
        if not SURVIVAL_EXPLANATIONS_AVAILABLE:
            QMessageBox.information(
                self.parent,
                'Metric Explanations',
                'Survival metric explanations are not available.',
            )
            return

        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Survival Results — Metric Explanations')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(get_survival_results_metric_explanations())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def show_clustering_metric_explanations(self) -> None:
        """Open dialog explaining clustering metrics shown in Results."""
        if not CLUSTERING_EXPLANATIONS_AVAILABLE:
            QMessageBox.information(
                self.parent,
                'Metric Explanations',
                'Clustering metric explanations are not available.',
            )
            return

        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Clustering Results — Metric Explanations')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(get_clustering_results_metric_explanations())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    @staticmethod
    def _scaling_filter_base_name(name: str) -> str:
        """Map backend/CSV scaling ids to the Results filter dropdown label."""
        n = (name or '').strip()
        if not n:
            return ''
        if n.startswith('PowerTransformer'):
            return 'PowerTransformer'
        if n.startswith('QuantileTransformer'):
            return 'QuantileTransformer'
        if n.startswith('Normalizer'):
            return 'Normalizer'
        return n

    def _normalize_scaling_filter_items(self, items) -> list:
        """Collapse parameter variants (e.g. Normalizer_l2) to base algorithm names."""
        normalized = []
        for item in items or []:
            base = self._scaling_filter_base_name(str(item))
            if base and base not in normalized:
                normalized.append(base)
        return normalized or list(self.DEFAULT_SCALING_FILTER_ITEMS)

    def _theme_tokens(self) -> dict:
        return DARK_TOKENS if is_dark_mode() else LIGHT_TOKENS

    def _result_card_style(self) -> str:
        t = self._theme_tokens()
        hover_bg = t.get('scroll_track', t['card_bg'])
        return f"""
            QWidget#PipelineResultCard {{
                background-color: {t['card_bg']};
                border: 2px solid {t['card_border']};
                border-radius: 6px;
                padding: 8px;
                margin: 5px 0;
            }}
            QWidget#PipelineResultCard:hover {{
                border-color: {t['accent']};
                background-color: {hover_bg};
            }}
        """

    def _result_header_style(self) -> str:
        t = self._theme_tokens()
        return (
            f"font-size: 14px; font-weight: bold; color: {t['label_text']}; "
            "padding: 3px; background: transparent;"
        )

    def _metric_label_style(self) -> str:
        t = self._theme_tokens()
        return (
            f"font-weight: bold; color: {t['label_text']}; "
            "font-size: 12px; background: transparent;"
        )

    def _metric_value_style(self, value_color: str) -> str:
        return f"color: {value_color}; font-weight: bold; font-size: 12px; background: transparent;"

    def _results_scroll_style(self) -> str:
        t = self._theme_tokens()
        return f"""
            QScrollArea {{
                border: 1px solid {t['group_border']};
                border-radius: 6px;
                background: {t['content_panel_bg']};
            }}
        """

    def _best_parameters_box_style(self) -> str:
        t = self._theme_tokens()
        return f"""
            font-size: 11px;
            color: {t['label_text']};
            background-color: {t['scroll_track']};
            border: 1px solid {t['group_border']};
            border-radius: 4px;
            padding: 8px 10px;
            margin-top: 6px;
        """

    def _imbalance_summary_banner_style(self, *, active: bool = False) -> str:
        t = self._theme_tokens()
        border = t.get('warning_border', '#e67e22') if active else t['group_border']
        bg = t.get('warning_bg', '#fff8f0') if active else t['scroll_track']
        color = t.get('warning_text', '#c0392b') if active else t['label_text']
        return f"""
            font-size: 11px;
            color: {color};
            background-color: {bg};
            border: 1px solid {border};
            border-radius: 4px;
            padding: 3px 10px;
            margin-bottom: 4px;
        """

    def _status_message_style(self, *, error: bool = False, muted: bool = False) -> str:
        t = self._theme_tokens()
        if error:
            color = t.get('danger_text', '#dc3545')
        elif muted:
            color = t['muted_text']
        else:
            color = t.get('success_text', '#28a745')
        return f"font-size: 16px; color: {color}; text-align: center; padding: 40px; background: transparent;"

    def _summary_label_style(self, *, success: bool = False, accent: bool = False) -> str:
        t = self._theme_tokens()
        if accent:
            color = t['accent']
        elif success:
            color = t.get('success_text', '#28a745')
        else:
            color = t['muted_text']
        return (
            f"font-size: 14px; color: {color}; font-weight: bold; "
            "text-align: center; padding: 10px; margin-top: 10px; background: transparent;"
        )

    def _json_info_style(self) -> str:
        t = self._theme_tokens()
        return f"""
            font-size: 11px;
            color: {t['muted_text']};
            font-style: italic;
            padding: 8px;
            background-color: {t['scroll_track']};
            border: 1px solid {t['group_border']};
            border-radius: 4px;
            text-align: center;
        """

    def _results_placeholder_widget_style(self) -> str:
        t = self._theme_tokens()
        return f"""
            QWidget {{
                background-color: {t['scroll_track']};
                border: 2px dashed {t['group_border']};
                border-radius: 8px;
                margin: 20px;
            }}
        """

    def _placeholder_title_style(self) -> str:
        t = self._theme_tokens()
        return (
            f"font-size: 18px; color: {t['muted_text']}; font-weight: bold; "
            "text-align: center; margin-bottom: 10px; background: transparent;"
        )

    def _placeholder_instruction_style(self) -> str:
        t = self._theme_tokens()
        return (
            f"font-size: 14px; color: {t['muted_text']}; text-align: center; "
            "font-style: italic; background: transparent;"
        )

    def _metric_train_color(self) -> str:
        return self._theme_tokens().get('success_text', '#28a745')

    def _metric_test_color(self) -> str:
        return self._theme_tokens().get('accent', '#6c5ce7')

    def _apply_results_scroll_theme(self) -> None:
        scroll = getattr(self.parent, 'results_scroll_area', None)
        if scroll is not None:
            scroll.setStyleSheet(self._results_scroll_style())

    def _results_filter_combos(self):
        """Filter combo boxes in Select Methods to View Results."""
        return [
            self.parent.cleaning_results_combo,
            self.parent.imputation_results_combo,
            self.parent.scaling_results_combo,
            self.parent.feature_results_combo,
            self.parent.classifier_results_combo,
        ]

    def _install_results_combo_themes(self) -> None:
        for combo in self._results_filter_combos():
            if combo is not None:
                install_combo_popup_theme(combo)

    def refresh_theme_styles(self) -> None:
        """Re-apply theme-dependent combo popup styles and result card colors."""
        self._install_results_combo_themes()
        self._apply_results_scroll_theme()
        mode = getattr(self, '_results_display_mode', None)
        if mode == 'all':
            self.display_pipeline_combinations()
        elif mode == 'filtered':
            self.show_selected_results()
        elif mode == 'placeholder':
            self.clear_results(show_placeholder=True, preserve_file=True)

    @staticmethod
    def _descriptive_survival_model_names() -> frozenset:
        """KM / Nelson-Aalen names hidden from Results pipeline pickers (still in CSV / Viz)."""
        try:
            from survival_config import SURVIVAL_MODELS_DESCRIPTIVE_ONLY
            return frozenset(SURVIVAL_MODELS_DESCRIPTIVE_ONLY)
        except Exception:
            try:
                import os
                import sys
                _sa = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    'survival_analysis',
                )
                if _sa not in sys.path:
                    sys.path.insert(0, _sa)
                from survival_config import SURVIVAL_MODELS_DESCRIPTIVE_ONLY
                return frozenset(SURVIVAL_MODELS_DESCRIPTIVE_ONLY)
            except Exception:
                return frozenset({'Kaplan-Meier', 'Nelson-Aalen'})

    @classmethod
    def _is_descriptive_survival_model_name(cls, model_name) -> bool:
        name = str(model_name or '').strip()
        return bool(name) and name in cls._descriptive_survival_model_names()

    @classmethod
    def _filter_descriptive_survival_model_items(cls, items) -> list:
        """Drop descriptive-only models from Results Survival Model dropdown items."""
        return [
            item for item in (items or [])
            if not cls._is_descriptive_survival_model_name(item)
        ]

    @classmethod
    def _is_descriptive_survival_pipeline_result(cls, result) -> bool:
        data = (result or {}).get('data') if isinstance(result, dict) else None
        if not isinstance(data, dict):
            return False
        try:
            return bool(is_descriptive_survival_result_row(data))
        except Exception:
            return cls._is_descriptive_survival_model_name(data.get('Survival Model'))

    @classmethod
    def _filter_descriptive_survival_from_results_display(cls, pipeline_results) -> list:
        """Hide KM/NA cards in Results; leave CSV / Visualization loaders unchanged."""
        return [
            result for result in (pipeline_results or [])
            if not cls._is_descriptive_survival_pipeline_result(result)
        ]

    @staticmethod
    def _model_ui_for_mode(parent) -> tuple:
        """Return (label_text, combo_items, csv_column_key, debug_key) for the active pipeline mode."""
        mode = getattr(parent, 'current_mode', 'classification')
        if mode == 'survival':
            items = None
            survival_gui = getattr(parent, 'survival_gui', None)
            models = getattr(survival_gui, '_models', None) if survival_gui is not None else None
            if models is not None and hasattr(models, 'list_searchable_models'):
                try:
                    items = list(models.list_searchable_models())
                except Exception:
                    items = None
            if not items and models is not None and hasattr(models, 'list_model_names'):
                try:
                    items = ResultsGUI._filter_descriptive_survival_model_items(
                        models.list_model_names(),
                    )
                except Exception:
                    items = None
            if not items:
                try:
                    from shared.app.survival_loader import SurvivalModels
                    sm = SurvivalModels()
                    if hasattr(sm, 'list_searchable_models'):
                        items = list(sm.list_searchable_models())
                    else:
                        items = ResultsGUI._filter_descriptive_survival_model_items(
                            sm.list_model_names(),
                        )
                except Exception:
                    items = [
                        'Cox Proportional Hazards',
                        'Weibull AFT', 'Log-Normal AFT', 'Log-Logistic AFT',
                        'Random Survival Forest (RSF)', 'Extra Survival Trees',
                        'Survival Gradient Boosting Machine (SGBM)',
                        'Survival Support Vector Machine (SSVM)', 'DeepSurv',
                    ]
            items = ResultsGUI._filter_descriptive_survival_model_items(items)
            return 'Survival Model:', items, 'Survival Model', 'survival_model'
        if mode == 'regression':
            try:
                from regression.regressors import Regressors
                items = list(Regressors().regressors.keys())
            except Exception:
                items = [
                    'Linear Regression', 'Ridge Regression', 'Lasso Regression', 'Elastic Net',
                    'Decision Tree', 'K-Nearest Neighbors', 'Support Vector Regressor',
                    'Random Forest', 'AdaBoost', 'Extra Trees', 'Bagging', 'Gradient Boosting',
                    'XGBoost', 'Multi-Layer Perceptron', 'Stacking',
                ]
            return 'Regression Method:', items, 'Regressor', 'regressor'
        if mode == 'clustering':
            try:
                from shared.app.clustering_loader import ClusteringModels
                items = ClusteringModels().list_model_names()
            except Exception:
                items = [
                    'K-Means', 'Agglomerative Clustering', 'Genie', 'DBSCAN',
                    'OPTICS', 'HDBSCAN', 'Gaussian Mixture Model', 'Spectral Clustering', 'Birch',
                ]
            return 'Clustering Model:', items, 'Clustering Model', 'clustering_model'
        items = [
            'Logistic Regression', 'Decision Tree', 'K-Nearest Neighbors', 'Support Vector Classifier',
            'Random Forest', 'AdaBoost', 'Extra Trees', 'Bagging', 'Gradient Boosting', 'XGBoost',
            'Naive Bayes', 'Multi-Layer Perceptron', 'Stacking',
        ]
        return 'Classification Method:', items, 'Classifier', 'classifier'

    def _set_cleaning_filter_visible(self, visible: bool = True):
        """Ensure the cleaning filter row is shown (used by all pipeline modes)."""
        if hasattr(self, 'cleaning_results_label'):
            set_visible_when_parented(self.cleaning_results_label, visible)
        if hasattr(self.parent, 'cleaning_results_combo'):
            combo = self.parent.cleaning_results_combo
            set_visible_when_parented(combo, visible)
            if combo.parent() is not None:
                combo.setEnabled(visible)

    def _preferred_cleaning_filter_value(self):
        if hasattr(self.parent, 'clean_combo'):
            text = self.parent.clean_combo.currentText().strip()
            if text:
                return text
        return None

    def _sync_cleaning_filter_combo(self, preferred=None):
        preferred = preferred or self._preferred_cleaning_filter_value()
        self._set_combo_items(
            self.parent.cleaning_results_combo,
            self.DEFAULT_CLEANING_FILTER_ITEMS,
            preferred=preferred,
            category='cleaning',
        )
        self._set_cleaning_filter_visible(True)

    def _set_combo_items(self, combo, items, preferred=None, *, category=None):
        """Replace combo items; keep ``preferred`` selection when possible."""
        if category:
            populate_gui_method_combo(
                combo,
                items,
                category,
                preferred=preferred,
                canonicalize=(
                    canonical_imputation_filter_value
                    if category == 'imputation'
                    else None
                ),
            )
            return

        cleaned = []
        seen = set()
        for item in items:
            text = str(item).strip()
            if not text or text.lower() == 'nan' or text in seen:
                continue
            seen.add(text)
            cleaned.append(text)
        if not cleaned:
            return
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(cleaned)
        pick = preferred if preferred in cleaned else (
            current if current in cleaned else cleaned[0]
        )
        combo.setCurrentIndex(cleaned.index(pick))
        combo.blockSignals(False)

    def _maybe_normalize_results_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        if (
            CLUSTERING_RESULTS_FORMAT_AVAILABLE
            and (current_mode == 'clustering' or looks_like_clustering_results(df))
        ):
            df = normalize_clustering_results_dataframe(df)
        elif current_mode == 'regression' or looks_like_regression_results(df):
            df = normalize_regression_results_dataframe(df)
        elif current_mode == 'classification' and CLASSIFICATION_RESULTS_FORMAT_AVAILABLE:
            df = normalize_classification_results_dataframe(df)
        elif current_mode == 'survival' or looks_like_survival_results(df):
            df = normalize_survival_results_dataframe(df)
        return self._restore_literal_none_pipeline_methods(df)

    @staticmethod
    def _restore_literal_none_pipeline_methods(df: pd.DataFrame) -> pd.DataFrame:
        """pandas.read_csv treats method name None as NA; restore Cleaning / FS / Scaling."""
        if df is None or df.empty:
            return df
        needs_fs = 'Feature Selection' in df.columns
        needs_dr = 'Dimensionality Reduction' in df.columns
        needs_scaling = 'Scaling Method' in df.columns
        needs_cleaning = (
            'Cleaning Method' in df.columns or 'cleaning_method' in df.columns
        )
        if not needs_fs and not needs_dr and not needs_scaling and not needs_cleaning:
            return df
        out = df.copy()
        if needs_fs:
            out['Feature Selection'] = [
                restore_feature_selection_method_name(v)
                for v in out['Feature Selection']
            ]
        if needs_dr:
            out['Dimensionality Reduction'] = [
                restore_dimensionality_reduction_method_name(v)
                for v in out['Dimensionality Reduction']
            ]
        if needs_scaling:
            out['Scaling Method'] = [
                restore_scaling_method_name(v)
                for v in out['Scaling Method']
            ]
        if needs_cleaning:
            col = 'Cleaning Method' if 'Cleaning Method' in out.columns else 'cleaning_method'
            restored = [restore_cleaning_method_name(v) for v in out[col]]
            out['Cleaning Method'] = restored
            if col == 'cleaning_method' and 'Cleaning Method' not in df.columns:
                # Keep legacy alias column in sync when that was the only header.
                out['cleaning_method'] = restored
        return out

    @staticmethod
    def _restore_feature_selection_none(df: pd.DataFrame) -> pd.DataFrame:
        """Backward-compatible alias for literal-None pipeline cell restore."""
        return ResultsGUI._restore_literal_none_pipeline_methods(df)

    def _maybe_normalize_regression_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Backward-compatible alias for results dataframe normalization."""
        return self._maybe_normalize_results_dataframe(df)

    def _normalize_results_row(self, row: dict) -> dict:
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        if current_mode == 'clustering' and CLUSTERING_RESULTS_FORMAT_AVAILABLE:
            row = normalize_clustering_result_row(row)
        elif current_mode == 'classification' and CLASSIFICATION_RESULTS_FORMAT_AVAILABLE:
            row = normalize_classification_result_row(row)
        elif current_mode == 'regression':
            row = normalize_regression_result_row(row)
        elif current_mode == 'survival':
            row = normalize_survival_result_row(row)
        if isinstance(row, dict):
            row = ResultsGUI._restore_pipeline_none_cells(row)
        return row

    def _load_results_dataframe(self):
        """Load the active Final_Results CSV (selected file or default output folder)."""
        path = self._resolve_results_csv_path()
        if not path:
            return None
        cache_key = self._results_load_cache_key()
        if (
            cache_key is not None
            and cache_key == self._results_df_cache_key
            and self._results_df_cache is not None
        ):
            return self._results_df_cache
        try:
            df = pd.read_csv(path)
            df = self._maybe_normalize_results_dataframe(df)
            self._results_df_cache = df
            self._results_df_cache_key = cache_key
            # Frame content changed, so the pipeline row list is stale.
            self._pipeline_results_cache = None
            self._pipeline_results_cache_key = None
            return df
        except Exception as exc:
            print(f'[RESULTS] Could not read results file: {exc}')
            return None

    @staticmethod
    def _unique_column_values(df, *column_names):
        for col in column_names:
            if col in df.columns:
                series = df[col].dropna()
                values = sorted({str(v).strip() for v in series if str(v).strip() and str(v).lower() != 'nan'})
                if values:
                    return values
        return []

    @classmethod
    def _filter_unused_pipeline_stage_items(cls, items, column: str) -> list:
        """Drop N/A / descriptive placeholders (e.g. KM/NA rows) from Results filter lists."""
        filtered = []
        seen = set()
        for item in items or []:
            raw = str(item).strip()
            if not raw or is_unused_pipeline_stage_value(raw, column=column):
                continue
            if raw in seen:
                continue
            seen.add(raw)
            filtered.append(raw)
        return filtered

    def _first_row_filter_preferences(self, df):
        """Prefer the first pipeline row when syncing filter combos from a CSV."""
        if df is None or df.empty:
            return {}
        _, _, model_col, _ = self._model_ui_for_mode(self.parent)
        pref_row = None
        if getattr(self.parent, 'current_mode', 'classification') == 'survival' and model_col in df.columns:
            for _, candidate in df.iterrows():
                model_name = candidate.get(model_col)
                if self._is_descriptive_survival_model_name(model_name):
                    continue
                pref_row = candidate
                break
        if pref_row is None:
            pref_row = df.iloc[0]
        row = pref_row
        prefs = {}
        if model_col in df.columns and pd.notna(row.get(model_col)):
            prefs['model'] = str(row[model_col]).strip()
        for key, columns in (
            ('cleaning', ('Cleaning Method', 'cleaning_method')),
            ('imputation', ('Imputation Algorithm', 'Imputation')),
            ('scaling', ('Scaling Method', 'Scaling')),
            ('feature', ('Feature Selection',)),
        ):
            for col in columns:
                if col in df.columns and pd.notna(row.get(col)):
                    prefs[key] = str(row[col]).strip()
                    break
        return prefs

    def _default_feature_filter_items_for_mode(self):
        """Feature-selection filter defaults for the active pipeline mode."""
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        if current_mode == 'clustering':
            _, _, feature_items = self._clustering_default_filter_items()
            return feature_items
        if current_mode == 'classification':
            return list(CLASSIFICATION_FEATURE_SELECTION_METHODS)
        if current_mode == 'regression':
            return list(REGRESSION_FEATURE_SELECTION_METHODS)
        if current_mode == 'survival':
            return sorted(SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS)
        return list(self.DEFAULT_FEATURE_FILTER_ITEMS)

    def _filter_feature_items_for_mode(self, items):
        """Drop feature-selection methods that are disabled for survival tasks."""
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        if current_mode not in ('survival', 'regression', 'classification'):
            return list(items)

        if current_mode == 'survival':
            allowed = set(SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS)
        elif current_mode == 'classification':
            allowed = set(CLASSIFICATION_FEATURE_SELECTION_METHODS)
        else:
            allowed = set(REGRESSION_FEATURE_SELECTION_METHODS)
        filtered = []
        seen = set()
        for item in items:
            raw = str(item).strip()
            if not raw or raw.lower() == 'nan':
                continue
            canonical = (
                canonical_method_from_gui_label(raw, 'feature_selection') or raw
            )
            if canonical not in allowed:
                continue
            if canonical in seen:
                continue
            seen.add(canonical)
            filtered.append(canonical)
        if filtered:
            return filtered
        if current_mode == 'regression':
            return list(REGRESSION_FEATURE_SELECTION_METHODS)
        if current_mode == 'classification':
            return list(CLASSIFICATION_FEATURE_SELECTION_METHODS)
        return sorted(SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS)

    def _clustering_default_filter_items(self):
        """Clustering-specific filter dropdown defaults from the main GUI."""
        parent = self.parent
        cleaning = list(getattr(parent, 'CLUSTERING_CLEANING_METHODS', self.DEFAULT_CLEANING_FILTER_ITEMS[:3]))
        scaling = list(getattr(parent, 'CLUSTERING_SCALING_METHODS', self.DEFAULT_SCALING_FILTER_ITEMS))
        feature = list(
            getattr(parent, 'CLUSTERING_FEATURE_SELECTION_METHODS', self.DEFAULT_FEATURE_FILTER_ITEMS),
        )
        return cleaning, scaling, feature

    def _restore_default_filter_combos(self):
        """Reset filter dropdowns to static defaults for the active mode."""
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        _, model_items, _, _ = self._model_ui_for_mode(self.parent)
        self._set_combo_items(self.parent.classifier_results_combo, model_items, category=model_gui_category_for_mode(current_mode))
        if current_mode == 'clustering':
            cleaning_items, scaling_items, feature_items = self._clustering_default_filter_items()
            self._set_combo_items(self.parent.cleaning_results_combo, cleaning_items, category='cleaning')
            self._set_combo_items(
                self.parent.imputation_results_combo,
                self.DEFAULT_IMPUTATION_FILTER_ITEMS,
                category='imputation',
            )
            self._set_combo_items(self.parent.scaling_results_combo, scaling_items, category='scaling')
            self._set_combo_items(self.parent.feature_results_combo, feature_items, category='feature_selection')
            self._sync_cleaning_filter_combo()
            return
        self._set_combo_items(
            self.parent.imputation_results_combo,
            self.DEFAULT_IMPUTATION_FILTER_ITEMS,
            category='imputation',
        )
        self._set_combo_items(
            self.parent.scaling_results_combo,
            self.DEFAULT_SCALING_FILTER_ITEMS,
            category='scaling',
        )
        self._set_combo_items(
            self.parent.feature_results_combo,
            self._default_feature_filter_items_for_mode(),
            category='feature_selection',
        )
        self._sync_cleaning_filter_combo()

    def sync_filter_combos_from_results(self, df=None):
        """Populate filter dropdowns from Final_Results.csv column values."""
        if df is None:
            df = self._load_results_dataframe()
        if df is None or df.empty:
            self._sync_cleaning_filter_combo()
            self._restore_default_filter_combos()
            return

        prefs = self._first_row_filter_preferences(df)

        cleaning_items = self._unique_column_values(df, 'Cleaning Method', 'cleaning_method')
        if cleaning_items:
            self._set_combo_items(
                self.parent.cleaning_results_combo,
                cleaning_items,
                preferred=prefs.get('cleaning') or self._preferred_cleaning_filter_value(),
                category='cleaning',
            )
            self._set_cleaning_filter_visible(True)
        else:
            self._sync_cleaning_filter_combo()

        _, default_model_items, model_col, _ = self._model_ui_for_mode(self.parent)

        model_items = self._unique_column_values(df, model_col)
        if not model_items:
            model_items = list(default_model_items)
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        if current_mode == 'survival':
            model_items = self._filter_descriptive_survival_model_items(model_items)
            if not model_items:
                model_items = list(default_model_items)
        model_category = model_gui_category_for_mode(current_mode)
        self._set_combo_items(
            self.parent.classifier_results_combo,
            model_items,
            preferred=prefs.get('model'),
            category=model_category,
        )

        imputation_items = self._unique_column_values(df, 'Imputation Algorithm', 'Imputation')
        imputation_items = self._filter_unused_pipeline_stage_items(
            imputation_items, 'Imputation Algorithm',
        )
        if not imputation_items:
            imputation_items = self.DEFAULT_IMPUTATION_FILTER_ITEMS
        self._set_combo_items(
            self.parent.imputation_results_combo,
            imputation_items,
            preferred=prefs.get('imputation'),
            category='imputation',
        )

        scaling_items = self._unique_column_values(df, 'Scaling Method', 'Scaling')
        scaling_items = self._filter_unused_pipeline_stage_items(
            scaling_items, 'Scaling Method',
        )
        if not scaling_items:
            scaling_items = self.DEFAULT_SCALING_FILTER_ITEMS
        else:
            scaling_items = self._normalize_scaling_filter_items(scaling_items)
        scaling_pref = self._scaling_filter_base_name(prefs.get('scaling', ''))
        self._set_combo_items(
            self.parent.scaling_results_combo,
            scaling_items,
            preferred=scaling_pref or None,
            category='scaling',
        )

        feature_items = self._unique_column_values(df, 'Feature Selection')
        if not feature_items:
            feature_items = self._default_feature_filter_items_for_mode()
        else:
            feature_items = self._filter_feature_items_for_mode(feature_items)
        self._set_combo_items(
            self.parent.feature_results_combo,
            feature_items,
            preferred=prefs.get('feature'),
            category='feature_selection',
        )

        print(
            f'[RESULTS] Synced filter combos from CSV '
            f'({len(df)} rows, mode={getattr(self.parent, "current_mode", "classification")})',
        )

    def restore_results_file_state(self, state: dict):
        """Restore the Results file selection for the active pipeline mode."""
        path = (state.get('results_file_path') or '').strip()
        if path and not os.path.exists(path):
            path = ''

        self.parent.results_file_path = path or None

        if hasattr(self.parent, 'results_file_display'):
            if path:
                display = (state.get('results_file_display') or '').strip()
                self.parent.results_file_display.setText(display or path)
            else:
                self.parent.results_file_display.clear()

        if hasattr(self.parent, 'current_file_label'):
            if path:
                label = (state.get('current_file_label') or '').strip()
                self.parent.current_file_label.setText(
                    label or f'Current: {os.path.basename(path)}',
                )
                self.parent.current_file_label.setStyleSheet("""
                    font-size: 10px;
                    color: #28a745;
                    font-weight: bold;
                """)
            else:
                self.parent.current_file_label.setText('Current: No file selected')
                self.parent.current_file_label.setStyleSheet(
                    f"font-size: 10px; color: {self._theme_tokens()['muted_text']}; font-style: italic;"
                )

        saved_mode = state.get('results_display_mode')
        if saved_mode in ('all', 'filtered', 'placeholder'):
            self._results_display_mode = saved_mode
        self.update_results_widget_for_mode()
        # Redisplay on task switch so the panel is not left blank until Show Results.
        self.redisplay_results_if_available()

    def redisplay_results_if_available(self, preferred_mode: str = None, *, force: bool = False) -> None:
        """Rebuild Pipeline Combinations Results from the active results file."""
        mode = preferred_mode or getattr(self, '_results_display_mode', None)
        has_csv = bool(self._resolve_results_csv_path())
        if not has_csv:
            self.clear_results(show_placeholder=True, preserve_file=True)
            return
        if not force and self._can_skip_results_redisplay(mode):
            return
        if mode == 'filtered':
            self.show_selected_results()
        elif mode == 'placeholder':
            self.clear_results(show_placeholder=True, preserve_file=True)
        else:
            # Prefer full table when returning to a task that already has results.
            self.display_pipeline_combinations()
    
    def update_results_widget_for_mode(self):
        """Update the Results widget label and combo box items based on current mode"""
        try:
            if not hasattr(self.parent, 'model_results_label') or not hasattr(self.parent, 'classifier_results_combo'):
                return
            
            current_mode = getattr(self.parent, 'current_mode', 'classification')
            model_label_text, model_items, _, _ = self._model_ui_for_mode(self.parent)
            
            self.parent.model_results_label.setText(model_label_text)

            self._sync_cleaning_filter_combo()

            df = self._load_results_dataframe()
            if df is not None and not df.empty:
                self.sync_filter_combos_from_results(df)
            else:
                self._restore_default_filter_combos()
            
            print(f"[RESULTS] Updated Results widget for {current_mode} mode")
            self._refresh_metric_explanations_bar_for_mode()
            
        except Exception as e:
            print(f"[RESULTS] Error updating Results widget for mode: {e}")

    def create_results_widget(self):
        """Create the results display widget"""
        widget = QWidget()
        # Set size policy to make the widget stretchable
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(6)

        # Help / metric explanations bar (top of Results page)
        guide_bar = QWidget()
        guide_bar.setObjectName('GuideBanner')
        guide_bar.setFixedHeight(32)
        guide_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        guide_layout = QHBoxLayout(guide_bar)
        guide_layout.setContentsMargins(10, 0, 10, 0)
        guide_layout.setSpacing(8)
        guide_label = QLabel()
        guide_label.setObjectName('GuideLabel')
        guide_label.setFont(QFont('Arial', 9))
        self.metric_explanations_label = guide_label
        guide_layout.addWidget(guide_label)
        guide_layout.addStretch()
        guide_btn = QPushButton('Metric Explanations')
        guide_btn.setObjectName('GuideActionButton')
        guide_btn.setFixedSize(152, 26)
        guide_btn.clicked.connect(self.show_results_metric_explanations)
        self.metric_explanations_btn = guide_btn
        guide_layout.addWidget(guide_btn)
        self.metric_explanations_bar = guide_bar
        layout.addWidget(guide_bar)
        self._refresh_metric_explanations_bar_for_mode()

        _file_btn_h = 30
        _overview_btn_h = 30
        _overview_btn_qss = dict(font_size='12px', padding='4px 10px', radius='6px')

        # Results File Selection Group
        results_file_group = QGroupBox('Select Results File')
        results_file_group.setObjectName('CompactSectionGroup')
        results_file_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        main_layout = QHBoxLayout()
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(5, 2, 5, 4)

        results_file_label = QLabel("Results File:")
        results_file_label.setObjectName('FieldLabel')
        main_layout.addWidget(results_file_label)

        self.parent.results_file_display.setReadOnly(True)
        self.parent.results_file_display.setPlaceholderText("Select any CSV file with results data...")
        self.parent.results_file_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.parent.results_file_display.setFixedHeight(_file_btn_h)
        self.parent.results_file_display.setMinimumWidth(380)
        main_layout.addWidget(self.parent.results_file_display, 1)

        self.parent.browse_results_file_btn = QPushButton("Browse")
        self.parent.browse_results_file_btn.setFixedSize(72, _file_btn_h)
        self.parent.browse_results_file_btn.setStyleSheet(
            brand_compact_button_qss('secondary', radius='6px', font_size='11px', padding='4px'),
        )
        self.parent.browse_results_file_btn.clicked.connect(self.select_results_file)
        main_layout.addWidget(self.parent.browse_results_file_btn)

        self.parent.clear_file_btn = QPushButton("Clear")
        self.parent.clear_file_btn.setFixedSize(72, _file_btn_h)
        self.parent.clear_file_btn.setStyleSheet(
            brand_compact_button_qss('muted', radius='6px', font_size='11px', padding='4px'),
        )
        self.parent.clear_file_btn.clicked.connect(self.clear_results_file)
        main_layout.addWidget(self.parent.clear_file_btn)

        self.parent.current_file_label.setObjectName('MutedLabel')
        main_layout.addWidget(self.parent.current_file_label)

        results_file_group.setLayout(main_layout)
        layout.addWidget(results_file_group)

        # All Pipelines overview
        overview_group = QGroupBox('All Pipelines — Overview')
        overview_group.setObjectName('CompactSectionGroup')
        overview_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        overview_layout = QHBoxLayout()
        overview_layout.setSpacing(6)
        overview_layout.setContentsMargins(5, 2, 5, 4)

        self.parent.performance_comparison_btn = QPushButton('Compare All Pipelines (table)')
        self.parent.performance_comparison_btn.setFixedSize(220, _overview_btn_h)
        self.parent.performance_comparison_btn.setStyleSheet(
            brand_primary_button_qss(**_overview_btn_qss),
        )
        self.parent.performance_comparison_btn.clicked.connect(self.show_performance_comparison)

        self.parent.show_csv_file_btn = QPushButton('Detailed Report')
        self.parent.show_csv_file_btn.setFixedSize(175, _overview_btn_h)
        self.parent.show_csv_file_btn.setStyleSheet(brand_secondary_button_qss(**_overview_btn_qss))
        self.parent.show_csv_file_btn.clicked.connect(self.show_full_csv_file)

        # Center the Overview action buttons in the card (all tasks).
        overview_layout.addStretch(1)
        overview_layout.addWidget(self.parent.performance_comparison_btn)
        overview_layout.addWidget(self.parent.show_csv_file_btn)
        overview_layout.addStretch(1)
        overview_group.setLayout(overview_layout)
        layout.addWidget(overview_group)
        
        # Method Selection Group (filters only)
        method_selection_group = QGroupBox('Select Methods to View Results')
        method_selection_group.setObjectName('CompactSectionGroup')
        method_selection_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        method_selection_layout = QGridLayout()
        method_selection_layout.setHorizontalSpacing(8)
        method_selection_layout.setVerticalSpacing(4)
        method_selection_layout.setContentsMargins(5, 2, 5, 4)
        method_selection_layout.setRowStretch(0, 0)
        method_selection_layout.setRowStretch(1, 0)
        method_selection_layout.setRowStretch(2, 0)

        
        # Data Cleaning Methods Combo Box
        self.cleaning_results_label = QLabel("Data Cleaning Method:")
        self.cleaning_results_label.setObjectName('FieldLabel')
        self.parent.cleaning_results_combo.clear()
        populate_gui_method_combo(
            self.parent.cleaning_results_combo,
            self.DEFAULT_CLEANING_FILTER_ITEMS,
            'cleaning',
        )
        self.parent.cleaning_results_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        method_selection_layout.addWidget(self.cleaning_results_label, 0, 0)
        method_selection_layout.addWidget(self.parent.cleaning_results_combo, 0, 1)
        
        # Imputation Methods Combo Box
        imputation_label = QLabel("Imputation Method:")
        imputation_label.setObjectName('FieldLabel')
        self.parent.imputation_results_combo.clear()
        populate_gui_method_combo(
            self.parent.imputation_results_combo,
            self.DEFAULT_IMPUTATION_FILTER_ITEMS,
            'imputation',
            canonicalize=canonical_imputation_filter_value,
        )
        self.parent.imputation_results_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        method_selection_layout.addWidget(imputation_label, 0, 2)
        method_selection_layout.addWidget(self.parent.imputation_results_combo, 0, 3)
        
        # Scaling Methods Combo Box
        scaling_label = QLabel("Scaling Method:")
        scaling_label.setObjectName('FieldLabel')
        self.parent.scaling_results_combo.clear()
        populate_gui_method_combo(
            self.parent.scaling_results_combo,
            self.DEFAULT_SCALING_FILTER_ITEMS,
            'scaling',
        )
        self.parent.scaling_results_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        method_selection_layout.addWidget(scaling_label, 1, 0)
        method_selection_layout.addWidget(self.parent.scaling_results_combo, 1, 1)
        
        # Feature Selection Methods Combo Box
        feature_label = QLabel("Feature Selection Method:")
        feature_label.setObjectName('FieldLabel')
        self.parent.feature_results_combo.clear()
        populate_gui_method_combo(
            self.parent.feature_results_combo,
            self._default_feature_filter_items_for_mode(),
            'feature_selection',
        )
        self.parent.feature_results_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        method_selection_layout.addWidget(feature_label, 1, 2)
        method_selection_layout.addWidget(self.parent.feature_results_combo, 1, 3)
        
        # Classification/Regression Methods Combo Box (conditional based on mode)
        model_label_text, model_items, _, _ = self._model_ui_for_mode(self.parent)
        self.parent.model_results_label = QLabel(model_label_text)
        self.parent.model_results_label.setObjectName('FieldLabel')
        self.parent.classifier_results_combo.clear()
        populate_gui_method_combo(
            self.parent.classifier_results_combo,
            model_items,
            model_gui_category_for_mode(getattr(self.parent, 'current_mode', 'classification')),
        )
        self.parent.classifier_results_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        method_selection_layout.addWidget(self.parent.model_results_label, 2, 0)
        method_selection_layout.addWidget(self.parent.classifier_results_combo, 2, 1)

        pipeline_actions_layout = QHBoxLayout()
        pipeline_actions_layout.setSpacing(6)
        pipeline_actions_layout.setContentsMargins(0, 2, 0, 0)

        self.parent.show_results_btn = QPushButton('Show Selected')
        self.parent.show_results_btn.setFixedSize(130, _overview_btn_h)
        self.parent.show_results_btn.setStyleSheet(brand_primary_button_qss(**_overview_btn_qss))
        self.parent.show_results_btn.clicked.connect(self.show_selected_results)
        pipeline_actions_layout.addWidget(self.parent.show_results_btn)

        self.parent.show_all_results_btn = QPushButton('Show All Pipelines')
        self.parent.show_all_results_btn.setFixedSize(155, _overview_btn_h)
        self.parent.show_all_results_btn.setStyleSheet(brand_secondary_button_qss(**_overview_btn_qss))
        self.parent.show_all_results_btn.clicked.connect(self.display_pipeline_combinations)
        pipeline_actions_layout.addWidget(self.parent.show_all_results_btn)

        self.parent.open_results_popup_btn = QPushButton('Open in New Window')
        self.parent.open_results_popup_btn.setFixedSize(165, _overview_btn_h)
        self.parent.open_results_popup_btn.setStyleSheet(brand_secondary_button_qss(**_overview_btn_qss))
        self.parent.open_results_popup_btn.clicked.connect(self.open_results_popup)
        pipeline_actions_layout.addWidget(self.parent.open_results_popup_btn)

        self.parent.clear_results_btn = QPushButton('Clear Results')
        self.parent.clear_results_btn.setFixedSize(120, _overview_btn_h)
        self.parent.clear_results_btn.setStyleSheet(
            brand_muted_button_qss(font_size='12px', padding='4px 10px'),
        )
        self.parent.clear_results_btn.clicked.connect(self.clear_results_with_placeholder)
        pipeline_actions_layout.addWidget(self.parent.clear_results_btn)

        pipeline_actions_layout.addStretch()
        method_selection_layout.addLayout(pipeline_actions_layout, 2, 2, 1, 2)

        method_selection_group.setLayout(method_selection_layout)
        self.update_results_widget_for_mode()
        self._install_results_combo_themes()

        method_selection_layout.setColumnStretch(0, 1)
        method_selection_layout.setColumnStretch(1, 2)
        method_selection_layout.setColumnStretch(2, 1)
        method_selection_layout.setColumnStretch(3, 2)
        
        layout.addWidget(method_selection_group)
        
        # Results for selected pipeline
        results_group = QGroupBox('Results for Selected Pipeline')
        
        # Set size policy to make the group box stretchable
        results_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        results_layout = QVBoxLayout()
        results_layout.setSpacing(8)
        results_layout.setContentsMargins(0, 0, 0, 0)
        
        # Scroll area for results
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumHeight(500)
        scroll_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.parent.results_scroll_area = scroll_area
        scroll_area.setStyleSheet(self._results_scroll_style())
        
        # Content widget for results
        self.parent.results_layout.setSpacing(5)
        self.parent.results_layout.setContentsMargins(5, 5, 5, 5)
        
        scroll_area.setWidget(self.parent.results_content)
        results_layout.addWidget(scroll_area)
        
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)
        layout.setStretch(0, 0)  # Help / metric explanations bar
        layout.setStretch(1, 0)  # Select Results File
        layout.setStretch(2, 0)  # All Pipelines overview
        layout.setStretch(3, 0)  # Select Methods to View Results
        layout.setStretch(4, 1)  # Results for Selected Pipeline
        
        self.parent.stacked_widget.addWidget(widget)
        
        # Set initial state with placeholder
        self.clear_results(show_placeholder=True)
        
        return widget
    
    def display_pipeline_combinations(self):
        """Display all pipeline results in the results widget"""
        try:
            # Clear existing results using the proper method (don't show placeholder, preserve file)
            self.clear_results(show_placeholder=False, preserve_file=True)
            
            # Check if we have a results file or directory available
            if not self._resolve_results_csv_path() and not self._resolve_results_output_directory():
                no_results = QLabel("No results file selected. Please select a CSV file from 'Select Results File' section first.")
                no_results.setStyleSheet(self._status_message_style(error=True))
                no_results.setAlignment(Qt.AlignCenter)
                self.parent.results_layout.addWidget(no_results)
                return
            
            # Always load CSV files, never load JSON files to prevent them from appearing below results
            pipeline_results = self.load_pipeline_results(show_csv=True, show_json=False)
            pipeline_results = self._filter_descriptive_survival_from_results_display(
                pipeline_results,
            )
            
            if not pipeline_results:
                no_results = QLabel("No pipeline results found. Please run the pipeline first to generate results.")
                no_results.setStyleSheet(self._status_message_style(error=True))
                no_results.setAlignment(Qt.AlignCenter)
                self.parent.results_layout.addWidget(no_results)
                return
            
            self._add_classification_imbalance_summary(pipeline_results)

            display_results = self._sort_results_for_display(pipeline_results)
            self._last_displayed_pipeline_results = display_results

            for result in display_results:
                result_widget = self.create_result_widget(result)
                self.parent.results_layout.addWidget(result_widget)
            
            total_summary = QLabel(f"Showing all {len(display_results)} pipeline results")
            total_summary.setStyleSheet(self._summary_label_style(accent=True))
            total_summary.setAlignment(Qt.AlignCenter)
            self.parent.results_layout.addWidget(total_summary)
            self._results_display_mode = 'all'
            self._mark_results_cards_fresh()
            self._refresh_results_scroll_area()
            
        except Exception as e:
            error_label = QLabel(f"Error displaying results: {str(e)}")
            error_label.setStyleSheet(self._status_message_style(error=True))
            error_label.setAlignment(Qt.AlignCenter)
            self.parent.results_layout.addWidget(error_label)
    
    def show_selected_results(self):
        """Show results based on user's selected configuration and file preferences"""
        try:
            print(f"[DEBUG] show_selected_results called")
            # Clear existing results (don't show placeholder, preserve file)
            self.clear_results(show_placeholder=False, preserve_file=True)
            
            selected_cleaning = gui_combo_canonical_value(self.parent.cleaning_results_combo)
            selected_imputation = gui_combo_canonical_value(self.parent.imputation_results_combo)
            selected_scaling = gui_combo_canonical_value(self.parent.scaling_results_combo)
            selected_feature = gui_combo_canonical_value(self.parent.feature_results_combo)
            selected_model = gui_combo_canonical_value(self.parent.classifier_results_combo)
            
            current_mode = getattr(self.parent, 'current_mode', 'classification')
            _, _, _, model_type = self._model_ui_for_mode(self.parent)
            
            print(f"[DEBUG] Selected methods: cleaning={selected_cleaning}, imputation={selected_imputation}, scaling={selected_scaling}, feature={selected_feature}, {model_type}={selected_model}")
            
            # Check if we have a results file or directory available
            print(f"[DEBUG] Checking file availability. hasattr results_file_path: {hasattr(self.parent, 'results_file_path')}")
            if hasattr(self.parent, 'results_file_path'):
                print(f"[DEBUG] results_file_path value: {self.parent.results_file_path}")
            print(f"[DEBUG] hasattr output_dir: {hasattr(self.parent, 'output_dir')}")
            if hasattr(self.parent, 'output_dir'):
                print(f"[DEBUG] output_dir value: {self.parent.output_dir}")
            
            if not self._resolve_results_csv_path() and not self._resolve_results_output_directory():
                print(f"[DEBUG] No file available, showing error message")
                no_results = QLabel("No results file selected. Please select a CSV file from 'Select Results File' section first.")
                no_results.setStyleSheet(self._status_message_style(error=True))
                no_results.setAlignment(Qt.AlignCenter)
                self.parent.results_layout.addWidget(no_results)
                return
            
            # Always load CSV files, never load JSON files to prevent them from appearing below results
            pipeline_results = self.load_pipeline_results(show_csv=True, show_json=False)
            pipeline_results = self._filter_descriptive_survival_from_results_display(
                pipeline_results,
            )
            
            # Debug: Print what we found
            print(f"[DEBUG] Found {len(pipeline_results)} pipeline results")
            for i, result in enumerate(pipeline_results):
                print(f"[DEBUG] Result {i}: type={result['type']}, data keys={list(result['data'].keys()) if 'data' in result else 'No data'}")
            
            if not pipeline_results:
                no_results = QLabel("No pipeline results found. Please run the pipeline first to generate results.")
                no_results.setStyleSheet(self._status_message_style(error=True))
                no_results.setAlignment(Qt.AlignCenter)
                self.parent.results_layout.addWidget(no_results)
                return
            
            # Filter results based on selections
            filtered_results = []
            print(f"[DEBUG] Filtering for: cleaning={selected_cleaning}, imputation={selected_imputation}, scaling={selected_scaling}, feature={selected_feature}, {model_type}={selected_model}")
            
            for result in pipeline_results:
                # Check if result matches the selected configuration
                matches = self.matches_selected_config(result, selected_cleaning, selected_imputation, 
                                              selected_scaling, selected_feature, selected_model, current_mode)
                print(f"[DEBUG] Result matches: {matches}")
                if matches:
                    filtered_results.append(result)
            
            if not filtered_results:
                no_filtered = QLabel("No pipeline results match the selected configuration.")
                no_filtered.setStyleSheet(self._status_message_style(muted=True))
                no_filtered.setAlignment(Qt.AlignCenter)
                self.parent.results_layout.addWidget(no_filtered)
                return
            
            self._add_classification_imbalance_summary(filtered_results)

            display_results = self._sort_results_for_display(filtered_results)
            self._last_displayed_pipeline_results = display_results

            # Display filtered results with actual metrics
            for result in display_results:
                result_widget = self.create_result_widget(result)
                self.parent.results_layout.addWidget(result_widget)
            
            filter_summary = QLabel(f"Showing {len(filtered_results)} pipeline result(s) for the selected configuration")
            filter_summary.setStyleSheet(self._summary_label_style(success=True))
            filter_summary.setAlignment(Qt.AlignCenter)
            self.parent.results_layout.addWidget(filter_summary)
            self._results_display_mode = 'filtered'
            self._mark_results_cards_fresh()
            self._refresh_results_scroll_area()
            
        except Exception as e:
            error_label = QLabel(f"Error showing results: {str(e)}")
            error_label.setStyleSheet(self._status_message_style(error=True))
            error_label.setAlignment(Qt.AlignCenter)
            self.parent.results_layout.addWidget(error_label)
    
    def clear_results(self, show_placeholder=True, preserve_file=False):
        """Clear all displayed results"""
        try:
            print(f"[DEBUG] clear_results called with show_placeholder={show_placeholder}, preserve_file={preserve_file}")
            if show_placeholder:
                self._last_displayed_pipeline_results = None
                self._results_cards_stale = True
            while self.parent.results_layout.count():
                child = self.parent.results_layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()

            self.parent.results_content.setMinimumHeight(0)
            self.parent.results_content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
            
            # Reset results file when clearing results (only if show_placeholder is True AND preserve_file is False)
            if show_placeholder and not preserve_file and hasattr(self.parent, 'results_file_path'):
                print(f"[DEBUG] Resetting file path because show_placeholder=True and preserve_file=False")
                self.parent.results_file_path = None
                self.parent.results_file_display.clear()
                self.parent.current_file_label.setText("Current: No file selected")
                self.parent.current_file_label.setStyleSheet(
                    f"font-size: 10px; color: {self._theme_tokens()['muted_text']}; font-style: italic;"
                )
                self._invalidate_results_load_cache()
            else:
                print(f"[DEBUG] Not resetting file path. show_placeholder={show_placeholder}, preserve_file={preserve_file}")
            
            # Only show placeholder if explicitly requested
            if show_placeholder:
                # Create a proper placeholder widget that fills the space
                placeholder_widget = QWidget()
                placeholder_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
                placeholder_widget.setStyleSheet(self._results_placeholder_widget_style())
                
                placeholder_layout = QVBoxLayout(placeholder_widget)
                placeholder_layout.setContentsMargins(40, 40, 40, 40)
                
                # Add placeholder text
                placeholder = QLabel("No Results Displayed")
                placeholder.setStyleSheet(self._placeholder_title_style())
                placeholder.setAlignment(Qt.AlignCenter)
                placeholder_layout.addWidget(placeholder)
                
                # Add instruction text
                instruction = QLabel(
                    "Select configuration and click 'Show Selected' to view specific pipeline results",
                )
                instruction.setStyleSheet(self._placeholder_instruction_style())
                instruction.setAlignment(Qt.AlignCenter)
                instruction.setWordWrap(True)
                placeholder_layout.addWidget(instruction)
                
                # Add stretch to center the content
                placeholder_layout.addStretch()
                
                self.parent.results_layout.addWidget(placeholder_widget)
                self._results_display_mode = 'placeholder'
            
        except Exception as e:
            print(f"Error clearing results: {e}")
    
    def clear_results_with_placeholder(self):
        """Clear results and show placeholder - used when user manually clicks Clear Results"""
        # Clear results but preserve the selected file
        self.clear_results(show_placeholder=True, preserve_file=True)

    def open_results_popup(self):
        """Open a mid-size centered pop-up showing the current pipeline results."""
        try:
            results = getattr(self, '_last_displayed_pipeline_results', None)
            if not results:
                QMessageBox.warning(
                    self.parent,
                    "No Results",
                    "No results are currently displayed. Please click 'Show Selected' first.",
                )
                return

            dialog = QDialog(self.parent)
            dialog.setWindowTitle("Results for Selected Pipeline (Popup)")
            dialog.setModal(False)
            dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowMinMaxButtonsHint)
            dialog.resize(1050, 720)

            outer = QVBoxLayout(dialog)
            outer.setContentsMargins(10, 10, 10, 10)
            outer.setSpacing(8)

            title = QLabel("Results for Selected Pipeline")
            title.setAlignment(Qt.AlignCenter)
            title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2d3436;")
            outer.addWidget(title)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

            content = QWidget()
            v = QVBoxLayout(content)
            v.setContentsMargins(5, 5, 5, 5)
            v.setSpacing(10)

            for result in results:
                v.addWidget(self.create_result_widget(result))

            v.addStretch(1)
            scroll.setWidget(content)
            outer.addWidget(scroll, 1)

            close_btn = QPushButton("Close")
            close_btn.setFixedSize(120, 35)
            close_btn.setStyleSheet(
                brand_compact_button_qss('muted', radius='6px', font_size='12px')
            )
            close_btn.clicked.connect(dialog.accept)

            btn_row = QHBoxLayout()
            btn_row.addStretch()
            btn_row.addWidget(close_btn)
            outer.addLayout(btn_row)

            # Center on the screen (middle-size, not maximized).
            screen = QApplication.primaryScreen().availableGeometry()
            dialog_x = screen.x() + (screen.width() - dialog.width()) // 2
            dialog_y = screen.y() + (screen.height() - dialog.height()) // 2
            dialog.move(dialog_x, dialog_y)
            dialog.show()
        except Exception as e:
            QMessageBox.critical(self.parent, "Popup Error", f"Failed to open results popup: {e}")
    
    def show_full_csv_file(self):
        """Show the complete CSV file content in a dialog"""
        try:
            # Priority: selected results file > resolved run folder
            csv_file_path = self._resolve_results_csv_path()
            if csv_file_path:
                file_title = f"Complete CSV Results - {os.path.basename(csv_file_path)}"
            else:
                QMessageBox.warning(
                    self.parent,
                    "No Results",
                    "No results file selected and Final_Results.csv not found in default directory.",
                )
                return
            
            try:
                df = pd.read_csv(csv_file_path)
            except Exception as e:
                QMessageBox.critical(self.parent, "Error", f"Failed to read CSV file: {str(e)}")
                return
            
            # Create dialog to display the full CSV content
            dialog = QDialog(self.parent)
            dialog.setWindowTitle(file_title)
            dialog.setModal(False)
            dialog.setFixedSize(1000, 700)
            
            layout = QVBoxLayout(dialog)
            
            # Title
            title = QLabel("Complete Pipeline Results from CSV File")
            title.setStyleSheet("""
                font-size: 20px;
                font-weight: bold;
                color: #2d3436;
                text-align: center;
                margin-bottom: 20px;
            """)
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)
            
            # File info
            file_info = QLabel(f"📄 File: {os.path.basename(csv_file_path)} | Total Results: {len(df)}")
            file_info.setStyleSheet("""
                font-size: 14px;
                color: #6c757d;
                text-align: center;
                margin-bottom: 15px;
            """)
            file_info.setAlignment(Qt.AlignCenter)
            layout.addWidget(file_info)
            
            # CSV content display
            csv_text = QTextEdit()
            csv_text.setReadOnly(True)
            csv_text.setStyleSheet("""
                QTextEdit {
                    border: 1px solid #dee2e6;
                    border-radius: 4px;
                    background-color: white;
                    font-family: monospace;
                    font-size: 11px;
                }
            """)
            
            # Format CSV data for display
            display_text = "Pipeline Configuration and Results:\n\n"
            for index, row in df.iterrows():
                display_text += f"--- Result {index + 1} ---\n"
                for column, value in row.items():
                    if pd.isna(value):
                        display_text += f"{column}: N/A\n"
                    elif isinstance(value, (int, float)):
                        display_text += f"{column}: {value:.6f}\n"
                    else:
                        display_text += f"{column}: {value}\n"
                display_text += "\n"
            
            csv_text.setPlainText(display_text)
            layout.addWidget(csv_text)

            def _export_detailed_report():
                default_stem = os.path.splitext(os.path.basename(csv_file_path))[0] or 'Detailed_Report'
                default_name = f'{default_stem}.csv'
                save_path, selected_filter = QFileDialog.getSaveFileName(
                    dialog,
                    'Export Detailed Report',
                    default_name,
                    'CSV Files (*.csv);;Text Files (*.txt)',
                )
                if not save_path:
                    return
                try:
                    filter_text = (selected_filter or '').lower()
                    path_lower = save_path.lower()
                    as_text = (
                        path_lower.endswith('.txt')
                        or 'text' in filter_text
                        or '*.txt' in filter_text
                    )
                    if as_text:
                        if not path_lower.endswith('.txt'):
                            save_path = f'{save_path}.txt'
                        with open(save_path, 'w', encoding='utf-8') as handle:
                            handle.write(display_text)
                        saved_kind = 'text report'
                    else:
                        if not path_lower.endswith('.csv'):
                            save_path = f'{save_path}.csv'
                        df.to_csv(save_path, index=False)
                        saved_kind = 'CSV'
                    QMessageBox.information(
                        dialog,
                        'Export Successful',
                        f'Detailed {saved_kind} saved to:\n{save_path}',
                    )
                except Exception as export_error:
                    QMessageBox.critical(
                        dialog,
                        'Export Error',
                        f'Failed to save report:\n{export_error}',
                    )

            button_layout = QHBoxLayout()
            button_layout.addStretch()

            export_btn = QPushButton('Export')
            export_btn.setFixedSize(100, 35)
            export_btn.setStyleSheet(brand_primary_button_qss(font_size='12px', padding='6px 12px', radius='6px'))
            export_btn.setToolTip('Save this report as CSV or as a long text (.txt) file.')
            export_btn.clicked.connect(_export_detailed_report)
            button_layout.addWidget(export_btn)

            close_btn = QPushButton('Close')
            close_btn.setFixedSize(100, 35)
            close_btn.setStyleSheet(brand_compact_button_qss('muted', radius='6px', font_size='12px'))
            close_btn.clicked.connect(dialog.accept)
            button_layout.addWidget(close_btn)
            
            layout.addLayout(button_layout)
            dialog.show()
            
        except Exception as e:
            QMessageBox.critical(self.parent, "Error", f"Failed to show CSV file: {str(e)}")
    
    def select_results_file(self):
        """Select any CSV file with results data"""
        try:
            print(f"[DEBUG] select_results_file called")
            file_path, _ = QFileDialog.getOpenFileName(
                self.parent,
                "Select Results File",
                "",
                "CSV Files (*.csv);;Excel Files (*.xlsx);;All Files (*)"
            )
            
            print(f"[DEBUG] File dialog returned: {file_path}")
            
            if file_path:
                # Validate that it's a readable CSV file
                try:
                    print(f"[DEBUG] Attempting to read CSV file: {file_path}")
                    df = pd.read_csv(file_path)
                    print(f"[DEBUG] CSV loaded successfully. Columns: {len(df.columns)}, Rows: {len(df)}")
                    print(f"[DEBUG] Column names: {list(df.columns)}")
                    
                    if len(df.columns) > 0 and len(df) > 0:
                        print(f"[DEBUG] Setting file display and label")
                        self.parent.results_file_display.setText(file_path)
                        self.parent.current_file_label.setText(f"Current: {os.path.basename(file_path)}")
                        self.parent.current_file_label.setStyleSheet("""
                            font-size: 10px;
                            color: #28a745;
                            font-weight: bold;
                        """)
                        
                        print(f"[DEBUG] Setting results_file_path to: {file_path}")
                        self.parent.results_file_path = file_path
                        self._invalidate_results_load_cache()
                        
                        # Clear any existing results (but don't reset the file path)
                        print(f"[DEBUG] Clearing results with show_placeholder=False, preserve_file=True")
                        self.clear_results(show_placeholder=False, preserve_file=True)

                        df = self._load_results_dataframe()
                        if df is not None and not df.empty:
                            self.sync_filter_combos_from_results(df)
                        else:
                            self._restore_default_filter_combos()
                        
                        print(f"[DEBUG] File selection completed successfully")
                        QMessageBox.information(self.parent, "Success", f"Results file loaded: {os.path.basename(file_path)}")
                        
                        # Update pipeline combo in Visualization section if it exists
                        if hasattr(self.parent, 'visualization_gui'):
                            viz = self.parent.visualization_gui
                            if hasattr(viz, '_refresh_regression_pipeline_viz_combos'):
                                viz._refresh_regression_pipeline_viz_combos()
                            if hasattr(viz, '_refresh_classification_pipeline_viz_combos'):
                                viz._refresh_classification_pipeline_viz_combos()
                            if hasattr(viz, '_refresh_survival_model_viz_combos'):
                                viz._refresh_survival_model_viz_combos()
                            if hasattr(viz, '_refresh_clustering_pipeline_viz_combos'):
                                viz._refresh_clustering_pipeline_viz_combos()
                            if hasattr(self.parent.visualization_gui, '_populate_pipeline_combo'):
                                self.parent.visualization_gui._populate_pipeline_combo()
                            if hasattr(self.parent.visualization_gui, '_refresh_classification_curve_viz_combos'):
                                self.parent.visualization_gui._refresh_classification_curve_viz_combos()
                            if hasattr(viz, '_refresh_classification_binary_only_ui'):
                                viz._refresh_classification_binary_only_ui()
                        if hasattr(self.parent, 'interpretability_gui'):
                            ig = self.parent.interpretability_gui
                            if hasattr(ig, '_refresh_interpret_pipeline_picker'):
                                ig._refresh_interpret_pipeline_picker()
                    else:
                        print(f"[DEBUG] CSV file is empty or invalid")
                        QMessageBox.warning(self.parent, "Invalid CSV File", 
                                          "Selected file appears to be empty or invalid.\n"
                                          "Please select a valid CSV file with results data.")
                except Exception as e:
                    print(f"[DEBUG] Error reading CSV: {e}")
                    QMessageBox.warning(self.parent, "Invalid CSV File", 
                                      f"Could not read the selected file as CSV: {str(e)}\n"
                                      "Please select a valid CSV file.")
            else:
                print(f"[DEBUG] No file selected (user cancelled)")
        except Exception as e:
            print(f"[DEBUG] Exception in select_results_file: {e}")
            QMessageBox.critical(self.parent, "Error", f"Failed to select file: {str(e)}")
    
    def clear_results_file(self):
        """Clear the selected results file"""
        try:
            if hasattr(self.parent, 'results_file_path'):
                self.parent.results_file_path = None
                self.parent.results_file_display.clear()
                self.parent.current_file_label.setText("Current: No file selected")
                self.parent.current_file_label.setStyleSheet(
                    f"font-size: 10px; color: {self._theme_tokens()['muted_text']}; font-style: italic;"
                )
                self._invalidate_results_load_cache()
                
                self.clear_results(show_placeholder=False, preserve_file=True)
                self._restore_default_filter_combos()
                
                QMessageBox.information(self.parent, "Cleared", "Results file selection cleared.")
            else:
                QMessageBox.information(self.parent, "Info", "No results file is currently selected.")
        except Exception as e:
            QMessageBox.critical(self.parent, "Error", f"Failed to clear file selection: {str(e)}")
    
    def _validate_results_directory(self, directory):
        """Validate if the directory contains pipeline results"""
        try:
            csv_file = os.path.join(directory, "Final_Results.csv")
            if os.path.exists(csv_file):
                return True
            
            # Survival: AFT coefficient JSON, PKL exports, or selected-features CSVs
            for item in os.listdir(directory):
                item_path = os.path.join(directory, item)
                if os.path.isdir(item_path) and model_dir_has_survival_exports(item_path):
                    return True

            # Clustering: per-model folders with assignments / cluster profiles
            if CLUSTERING_RESULTS_FORMAT_AVAILABLE:
                for item in os.listdir(directory):
                    item_path = os.path.join(directory, item)
                    if os.path.isdir(item_path) and model_dir_has_clustering_exports(item_path):
                        return True

            return False
        except Exception as e:
            print(f"Error validating directory: {e}")
            return False
    
    def load_pipeline_results(self, show_csv=True, show_json=True):
        """Load actual pipeline results from CSV files based on user preferences"""
        try:
            results = []
            if not show_csv:
                return results

            cache_key = self._results_load_cache_key()
            if (
                cache_key is not None
                and cache_key == self._pipeline_results_cache_key
                and self._pipeline_results_cache is not None
            ):
                return list(self._pipeline_results_cache)

            df = self._load_results_dataframe()
            csv_path = self._resolve_results_csv_path()
            if df is None or df.empty or not csv_path:
                return results

            for _, row in df.iterrows():
                results.append({
                    'type': 'csv',
                    'data': self._row_dict_from_normalized_frame(row),
                    'frame_normalized': True,
                })
            self._merge_external_results(results, csv_path)

            # Survival runs do not write per-combo *_results.json.
            # Optional JSON loading is reserved for classification/regression outputs elsewhere.
            self._pipeline_results_cache = list(results)
            self._pipeline_results_cache_key = cache_key
            return results

        except Exception as e:
            print(f"Error loading pipeline results: {e}")
            return []

    # ------------------------------------------------------------------
    # External results merging
    # ------------------------------------------------------------------

    _PIPELINE_KEY_COLS = [
        'Classifier', 'Regressor',
        'Cleaning Method', 'cleaning_method',
        'Imputation Algorithm', 'Imputation',
        'Scaling Method', 'Scaling',
        'Feature Selection',
    ]

    @staticmethod
    def _pipeline_identity_key(data: dict) -> tuple:
        """Build a hashable key from pipeline configuration columns."""
        key_cols = [
            'Classifier', 'Regressor', 'Survival Model',
            'Cleaning Method', 'Imputation Algorithm', 'Imputation',
            'Scaling Method', 'Scaling', 'Feature Selection',
            'Dimensionality Reduction',
        ]
        parts = []
        for col in key_cols:
            val = data.get(col)
            if val is not None and str(val).strip().lower() not in ('', 'nan', 'n/a', 'none'):
                parts.append(str(val).strip())
        return tuple(parts)

    @staticmethod
    def _is_external_metric_column(column_name: str) -> bool:
        col = str(column_name)
        return col.endswith(' External') or col.endswith(' | External')

    @staticmethod
    def _external_results_csv_candidates(source_path: str) -> list:
        folder = os.path.dirname(os.path.abspath(source_path))
        return [
            os.path.join(folder, 'external_folder', 'Final_Results_External.csv'),
            os.path.join(folder, 'Final_Results_External.csv'),
        ]

    def _merge_external_results(self, results: list, source_path: str) -> None:
        """
        Merge ``Final_Results_External.csv`` metric columns into matching rows.

        Search writes the file under ``external_folder/``; older layouts may keep
        a copy beside ``Final_Results.csv``.
        """
        try:
            ext_path = None
            for candidate in self._external_results_csv_candidates(source_path):
                if os.path.exists(candidate):
                    ext_path = candidate
                    break
            if not ext_path:
                return
            ext_df = pd.read_csv(ext_path)
            if ext_df.empty:
                return
            ext_metric_cols = [
                c for c in ext_df.columns if self._is_external_metric_column(c)
            ]
            if not ext_metric_cols:
                return
            ext_lookup: dict = {}
            for _, ext_row in ext_df.iterrows():
                ext_data = ext_row.to_dict()
                key = self._pipeline_identity_key(ext_data)
                if key:
                    metrics = {c: ext_data[c] for c in ext_metric_cols if c in ext_data}
                    ext_lookup[key] = metrics
            if not ext_lookup:
                return
            for result in results:
                if result.get('type') != 'csv':
                    continue
                row_key = self._pipeline_identity_key(result['data'])
                if row_key in ext_lookup:
                    result['data'].update(ext_lookup[row_key])
        except Exception as exc:
            print(f"[RESULTS] Could not merge external results: {exc}")

    def matches_selected_config(self, result, selected_cleaning, selected_imputation, 
                               selected_scaling, selected_feature, selected_model, current_mode='classification'):
        """Check if a result matches the selected configuration"""
        try:
            if result['type'] == 'csv':
                data = self._csv_result_display_data(result)
                # Extract configuration from CSV row
                imputation_method = regression_config_value(data, 'Imputation Algorithm', '') if current_mode == 'regression' else data.get('Imputation Algorithm', data.get('Imputation', ''))
                scaling_method = regression_config_value(data, 'Scaling Method', '') if current_mode == 'regression' else data.get('Scaling Method', data.get('Scaling', ''))
                feature_selection = regression_config_value(data, 'Feature Selection', '') if current_mode == 'regression' else data.get('Feature Selection', '')
                cleaning_method = data.get('Cleaning Method', data.get('cleaning_method', ''))
                
                _, _, csv_model_key, model_type = self._model_ui_for_mode(self.parent)
                model = regression_config_value(data, 'Regressor', '') if current_mode == 'regression' else data.get(csv_model_key, '')
                print(f"[DEBUG] CSV data: cleaning={cleaning_method}, imputation={imputation_method}, scaling={scaling_method}, feature={feature_selection}, {model_type}={model}")
                
                imputation_match = self._check_imputation_match(imputation_method, selected_imputation)
                scaling_match = self._check_scaling_match(scaling_method, selected_scaling)
                feature_match = feature_selection == selected_feature
                model_match = model == selected_model
                cleaning_text = str(cleaning_method or '').strip()
                if cleaning_text and cleaning_text.lower() not in ('n/a', 'nan', 'none'):
                    cleaning_match = cleaning_text == selected_cleaning
                else:
                    cleaning_match = True
                
                print(f"[DEBUG] CSV matches: cleaning={cleaning_match}, imputation={imputation_match}, scaling={scaling_match}, feature={feature_match}, {model_type}={model_match}")
                
                return cleaning_match and imputation_match and scaling_match and feature_match and model_match
                
            elif result['type'] == 'json':
                data = result['data']
                # Extract configuration from JSON
                config = data.get('configuration', {})
                specific_config = config.get('specific_combination', {})
                
                # Check if this specific combination matches
                if specific_config:
                    feature_selection = specific_config.get('feature_selection', '')
                    scaling_method = specific_config.get('scaling_method', '')
                    imputation_method = specific_config.get('imputation_method', '')
                    imputation_strategy = specific_config.get('imputation_strategy', '')
                    cleaning_method = specific_config.get('cleaning_method', '')
                    if current_mode == 'survival':
                        model = specific_config.get('survival_model', '')
                    elif current_mode == 'regression':
                        model = specific_config.get('regressor', '')
                    elif current_mode == 'clustering':
                        model = specific_config.get('clustering_model', '')
                    else:
                        model = specific_config.get('classifier', '')
                    
                    print(f"[DEBUG] JSON specific config: cleaning={cleaning_method}, imputation={imputation_method}_{imputation_strategy}, scaling={scaling_method}, feature={feature_selection}, model={model}")
                    
                    # Check matches (including cleaning method if available)
                    cleaning_match = True  # Default to True if no cleaning method in config
                    if cleaning_method and current_mode != 'survival':
                        cleaning_match = cleaning_method == selected_cleaning
                    
                    imputation_match = self._check_imputation_match(f"{imputation_method}_{imputation_strategy}", selected_imputation)
                    scaling_match = self._check_scaling_match(scaling_method, selected_scaling)
                    feature_match = feature_selection == selected_feature
                    model_match = model == selected_model
                    
                    _, _, _, model_type = self._model_ui_for_mode(self.parent)
                    print(f"[DEBUG] JSON matches: cleaning={cleaning_match}, imputation={imputation_match}, scaling={scaling_match}, feature={feature_match}, {model_type}={model_match}")
                    
                    return cleaning_match and imputation_match and scaling_match and feature_match and model_match
                
                # Fallback to old format if specific_combination is not available
                imputation_methods = config.get('all_imputation_methods', [])
                scaling_methods = config.get('all_scaling_methods', [])
                feature_selection_algorithms = config.get('all_feature_selection_algorithms', [])
                
                if current_mode == 'survival':
                    models_to_use = config.get('all_survival_models_to_use', {})
                elif current_mode == 'regression':
                    models_to_use = config.get('all_regressors_to_use', config.get('all_classifiers_to_use', {}))
                elif current_mode == 'clustering':
                    models_to_use = config.get('all_clustering_models_to_use', config.get('clustering_configs', {}))
                else:
                    models_to_use = config.get('all_classifiers_to_use', {})
                
                # Check if any configuration matches
                for impute_strategy, impute_method, _ in imputation_methods:
                    if self._check_imputation_match(f"{impute_method}_{impute_strategy}", selected_imputation):
                        for scaling_method, _ in scaling_methods:
                            if self._check_scaling_match(scaling_method, selected_scaling):
                                for feature_method, _ in feature_selection_algorithms:
                                    if feature_method == selected_feature:
                                        for model_name in models_to_use.keys():
                                            if model_name == selected_model:
                                                return True
                
                return False
            
            return False
            
        except Exception as e:
            print(f"Error checking configuration match: {e}")
            return False
    
    def _canonical_imputation_label(self, name):
        """Normalize imputation labels across CSV, JSON, and Results dropdown formats."""
        return canonical_imputation_filter_value(name)

    def _imputation_labels_equivalent(self, actual_method, selected_method):
        actual = self._canonical_imputation_label(actual_method)
        selected = self._canonical_imputation_label(selected_method)
        if actual == selected:
            return True
        if actual.startswith('Simple Imputation_') and selected.startswith('Simple Imputation_'):
            return actual == selected
        for method_name in (
            'K-Nearest Neighbors Imputation',
            'Matrix Completion',
            'Iterative Imputation',
            'MissForest Imputation',
        ):
            if actual.startswith(f'{method_name}_') and selected == method_name:
                return True
            if selected.startswith(f'{method_name}_') and actual == method_name:
                return True
            if actual.startswith(f'{method_name}_') and selected.startswith(f'{method_name}_'):
                return True
        return False

    def _check_imputation_match(self, actual_method, selected_method):
        """Check if actual imputation method matches selected method"""
        if self._imputation_labels_equivalent(actual_method, selected_method):
            return True
        if selected_method.startswith('simple_'):
            strategy = selected_method.split('_', 1)[1]
            return actual_method == f"simple_{strategy}"
        return actual_method == selected_method

    def _canonical_scaling_label(self, name):
        """Normalize scaling labels across CSV (GUI names) and Results dropdown ids."""
        n = (name or '').strip()
        if not n:
            return ''
        compact_aliases = {
            'StandardScaler': 'Standard Scaler',
            'MinMaxScaler': 'Min-Max Scaler',
            'RobustScaler': 'Robust Scaler',
            'MaxAbsScaler': 'Max Absolute Scaler',
            'Min Max Scaler': 'Min-Max Scaler',
        }
        if n in compact_aliases:
            return compact_aliases[n]
        if n.replace(' ', '') in compact_aliases:
            return compact_aliases[n.replace(' ', '')]
        if n.startswith('PowerTransformer_'):
            return 'Power Transformer'
        if n.startswith('QuantileTransformer_'):
            return 'Quantile Transformer'
        if n.startswith('Normalizer_'):
            return 'Normalizer'
        if n in ('PowerTransformer', 'QuantileTransformer'):
            return n.replace('Transformer', ' Transformer')
        return n

    def _scaling_labels_equivalent(self, actual_method, selected_method):
        actual = self._canonical_scaling_label(actual_method)
        selected = self._canonical_scaling_label(selected_method)
        if actual == selected:
            return True
        if actual.replace(' ', '') == selected.replace(' ', ''):
            return True
        return False

    def _check_scaling_match(self, actual_method, selected_method):
        """Check if actual scaling method matches selected method."""
        if self._scaling_labels_equivalent(actual_method, selected_method):
            return True
        actual_base = self._scaling_filter_base_name(actual_method)
        selected_base = self._scaling_filter_base_name(selected_method)
        if actual_base and selected_base and actual_base == selected_base:
            return True
        return actual_method == selected_method
    
    def create_result_widget(self, result):
        """Create a widget for displaying pipeline results with actual metrics"""
        widget = QWidget()
        widget.setObjectName('PipelineResultCard')
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        widget.setStyleSheet(self._result_card_style())
        
        layout = QVBoxLayout(widget)
        layout.setSpacing(5)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # Header row with title and action buttons
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)
        
        # Result header
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        
        if result['type'] == 'csv':
            data = self._csv_result_display_data(result)
            header_text = format_results_pipeline_header(data, current_mode)
        else:
            data = result['data']
            config = data.get('configuration', {})
            specific_config = config.get('specific_combination', {})
            
            if specific_config:
                header_text = format_json_pipeline_header(specific_config, current_mode)
            else:
                header_text = "Pipeline Result (JSON)"
        
        header = QLabel(header_text)
        header.setStyleSheet(self._result_header_style())
        header_layout.addWidget(header)
        header_layout.addStretch()
        
        # View Details button
        details_btn = QPushButton("View Details")
        details_btn.setFixedSize(100, 35)
        details_btn.setStyleSheet(brand_small_button_qss('secondary'))
        details_btn.clicked.connect(lambda: self.show_result_details(result))
        header_layout.addWidget(details_btn)
        
        # Export Result button
        export_btn = QPushButton("Export Result")
        export_btn.setFixedSize(100, 35)
        export_btn.setStyleSheet(brand_small_button_qss('primary'))
        export_btn.clicked.connect(lambda: self.export_selected_result(result))
        header_layout.addWidget(export_btn)
        
        layout.addWidget(header_widget)
        
        # Metrics display
        if result['type'] == 'csv':
            self._add_csv_metrics(layout, data)
        else:
            json_info = QLabel("📋 JSON configuration available (click 'View Details' to see full content)")
            json_info.setStyleSheet(self._json_info_style())
            json_info.setAlignment(Qt.AlignCenter)
            layout.addWidget(json_info)
        
        return widget
    
    def _resolve_results_output_directory(self) -> Optional[str]:
        """Directory containing Final_Results.csv or class_balance_report.json."""
        if hasattr(self.parent, 'results_file_path') and self.parent.results_file_path:
            folder = os.path.dirname(os.path.abspath(self.parent.results_file_path))
            if folder and os.path.isdir(folder):
                return folder
        for attr in ('output_dir', '_run_output_session_dir', '_last_completed_output_dir'):
            raw = getattr(self.parent, attr, None) or ''
            if not raw:
                continue
            folder = os.path.abspath(str(raw).strip())
            if os.path.isdir(folder):
                return folder
        return None

    def _resolve_results_csv_path(self) -> Optional[str]:
        """Active Final_Results.csv path (explicit file or run-folder default)."""
        if hasattr(self.parent, 'results_file_path') and self.parent.results_file_path:
            path = self.parent.results_file_path
            if os.path.isfile(path):
                return path
        folder = self._resolve_results_output_directory()
        if not folder:
            return None
        path = os.path.join(folder, 'Final_Results.csv')
        return path if os.path.isfile(path) else None

    def _sort_results_for_display(self, pipeline_results: list) -> list:
        """Order supervised pipeline cards by full-precision CV score, then lower
        fold-to-fold SD (stable; never by Test/External)."""
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode not in ('classification', 'regression', 'survival') or not pipeline_results:
            return pipeline_results
        from shared.results.results_format import cv_rank_key

        def _key(result):
            if result.get('type') != 'csv':
                return (float('-inf'), float('-inf'))
            return cv_rank_key(result.get('data') or {}, mode)

        return sorted(pipeline_results, key=_key, reverse=True)

    def _load_class_balance_report(self) -> Optional[dict]:
        """Load run-level imbalance metadata for the active results folder."""
        folder = self._resolve_results_output_directory()
        if not folder:
            return None
        try:
            from classification.classification_imbalance import load_class_balance_report
            return load_class_balance_report(folder)
        except ImportError:
            return None

    def _imbalance_payload_from_results_row(self, pipeline_results: list) -> Optional[dict]:
        """Build imbalance summary from CSV columns when JSON sidecar is missing."""
        if not pipeline_results:
            return None
        first = pipeline_results[0]
        if first.get('type') != 'csv':
            return None
        row = first.get('data') or {}
        if not any(row.get(key) for key in ('Imbalance mode', 'Class distribution', 'Search scoring')):
            return None
        active_text = str(row.get('Imbalance handling active', '')).strip().lower()
        return {
            'imbalance_mode': row.get('Imbalance mode'),
            'imbalance_handling_active': active_text in ('yes', 'true', '1'),
            'search_scoring': row.get('Search scoring'),
            'effective_cv_method': row.get('Effective CV method'),
            'balance_strategy': row.get('Class balance strategy'),
            'class_balance': {
                'is_imbalanced': active_text == 'yes',
                'proportions': {},
            },
            'class_distribution_text': row.get('Class distribution'),
        }

    def _format_imbalance_results_banner(self, payload: Optional[dict]) -> Optional[str]:
        if not payload:
            return None
        try:
            from classification.classification_imbalance import format_imbalance_results_banner
            text = format_imbalance_results_banner(payload)
            if text and payload.get('class_distribution_text'):
                if payload.get('class_distribution_text') not in text:
                    text = f"{text} Classes: {payload['class_distribution_text']}."
            return text
        except ImportError:
            return None

    def _add_classification_imbalance_summary(self, pipeline_results: list) -> None:
        """Show run-level imbalance context above pipeline cards (classification only)."""
        if getattr(self.parent, 'current_mode', 'classification') != 'classification':
            return

        payload = self._load_class_balance_report()
        if payload is None:
            payload = self._imbalance_payload_from_results_row(pipeline_results)
        banner_text = self._format_imbalance_results_banner(payload)
        if not banner_text:
            return

        active = bool((payload or {}).get('imbalance_handling_active'))
        banner = QLabel(banner_text)
        banner.setWordWrap(False)
        banner.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        banner.setStyleSheet(self._imbalance_summary_banner_style(active=active))
        self.parent.results_layout.addWidget(banner)

    def _refresh_results_scroll_area(self):
        """Ensure the scroll area tall enough to show every pipeline card."""
        if not hasattr(self.parent, 'results_content'):
            return
        content = self.parent.results_content
        layout = self.parent.results_layout
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        layout.activate()
        margins = layout.contentsMargins()
        min_h = layout.sizeHint().height() + margins.top() + margins.bottom() + 8
        if min_h > 0:
            content.setMinimumHeight(min_h)
        content.adjustSize()
        content.updateGeometry()
        scroll = getattr(self.parent, 'results_scroll_area', None)
        if scroll is not None:
            scroll.updateGeometry()

    def _add_metric_pair_to_grid(self, grid, row, start_col, pair, value_color=None):
        """Place one label + value pair in a QGridLayout (cols start_col, start_col+1)."""
        if value_color is None:
            value_color = self._metric_train_color()
        label, value = pair
        label_widget = QLabel(format_results_metric_label_full(str(label)))
        label_widget.setStyleSheet(self._metric_label_style())
        value_str = format_metric_for_results_table(value)
        value_widget = QLabel(value_str)
        value_widget.setStyleSheet(self._metric_value_style(value_color))
        grid.addWidget(label_widget, row, start_col)
        grid.addWidget(value_widget, row, start_col + 1)

    def _append_best_parameters_box(self, layout, data) -> None:
        """Show tuned hyperparameters when present in the results row."""
        # ``data`` is expected to already be mode-normalized by the caller.
        best_text = data.get('Best parameters', '')
        best_str = str(best_text).strip() if best_text is not None else ''
        best_missing = (
            not best_str
            or best_str.lower() in ('n/a', 'nan', 'none')
            or (isinstance(best_text, float) and pd.isna(best_text))
        )
        if best_missing:
            return
        best_params_box = QLabel(f'Best parameters: {best_text}')
        best_params_box.setWordWrap(True)
        best_params_box.setStyleSheet(self._best_parameters_box_style())
        layout.addWidget(best_params_box)

    def _append_decision_threshold_box(self, layout, data) -> None:
        """Show the Train-locked probability cut on binary classification cards."""
        if not CLASSIFICATION_RESULTS_FORMAT_AVAILABLE:
            return
        line = classification_decision_threshold_card_line(data)
        if not line:
            return
        threshold_box = QLabel(line)
        threshold_box.setWordWrap(True)
        threshold_box.setStyleSheet(self._best_parameters_box_style())
        layout.addWidget(threshold_box)

    def _metric_external_color(self) -> str:
        return self._theme_tokens().get('warning_text', '#e67e22')

    def _build_metrics_table(self, splits: dict) -> QWidget:
        """Build a QTableWidget for classification / regression / clustering results.

        Parameters
        ----------
        splits : dict
            Column header ('Train', 'Test', 'External', or 'Value' for single-split
            modes like clustering) mapped to its present (label, value) pairs.
        """
        from PyQt5.QtGui import QColor
        import math

        t = self._theme_tokens()
        train_color = self._metric_train_color()
        test_color  = self._metric_test_color()
        ext_color   = self._metric_external_color()
        muted       = t.get('muted_text', '#888888')

        split_colors = {
            'Train':    train_color,
            'Test':     test_color,
            'External': ext_color,
            'Value':    train_color,
        }

        # Deduplicate metric names preserving order
        def _strip_split_suffix(label: str) -> str:
            for suffix in (' (train)', ' (test)', ' (external)', ' (value)'):
                if label.lower().endswith(suffix):
                    return label[:len(label) - len(suffix)]
            return label

        seen: dict = {}
        split_names = list(splits.keys())
        for split_name, pairs in splits.items():
            for label, value in pairs:
                key = _strip_split_suffix(label)
                if key not in seen:
                    seen[key] = {s: None for s in split_names}
                seen[key][split_name] = value

        col_labels = ['Metric'] + split_names
        n_rows = len(seen)
        n_cols = len(col_labels)
        _ROW_HEIGHT = 28

        table = QTableWidget(n_rows, n_cols)
        table.setHorizontalHeaderLabels(col_labels)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.NoSelection)
        table.setFocusPolicy(Qt.NoFocus)
        table.setAlternatingRowColors(True)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # Metric column fits content; value columns share remaining space equally.
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter | Qt.AlignVCenter)
        for c in range(1, n_cols):
            table.horizontalHeader().setSectionResizeMode(c, QHeaderView.Stretch)

        # Style
        header_bg    = t.get('card_bg', '#2d2d2d')
        header_text  = t.get('label_text', '#e0e0e0')
        cell_bg      = t.get('content_panel_bg', '#1e1e1e')
        alt_bg       = t.get('scroll_track', '#252525')
        border_color = t.get('group_border', '#444')
        table.setStyleSheet(f"""
            QTableWidget {{
                background-color: {cell_bg};
                alternate-background-color: {alt_bg};
                gridline-color: {border_color};
                border: 1px solid {border_color};
                border-radius: 6px;
                font-size: 12px;
                color: {header_text};
                outline: none;
            }}
            QHeaderView::section {{
                background-color: {header_bg};
                color: {header_text};
                font-weight: bold;
                font-size: 12px;
                padding: 6px 10px;
                border: none;
                border-bottom: 2px solid {border_color};
            }}
            QTableWidget::item {{
                padding: 5px 10px;
                border: none;
            }}
            QTableWidget::item:selected {{
                background: transparent;
                color: {header_text};
            }}
        """)

        # Populate rows
        for row_idx, (metric_key, values) in enumerate(seen.items()):
            table.setRowHeight(row_idx, _ROW_HEIGHT)

            name_item = QTableWidgetItem(format_results_metric_label_full(metric_key))
            name_item.setFont(QFont('Segoe UI', 10))
            name_item.setForeground(QColor(header_text))
            table.setItem(row_idx, 0, name_item)

            for col_idx, split_name in enumerate(split_names, start=1):
                raw = values.get(split_name)
                color = split_colors.get(split_name, train_color)
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    display = '—'
                    item_color = muted
                elif isinstance(raw, float) and math.isinf(raw):
                    display = '∞'
                    item_color = color
                else:
                    display = format_metric_for_results_table(raw)
                    item_color = muted if str(display).strip().upper() in ('N/A', 'NAN', '') else color
                val_item = QTableWidgetItem(display)
                val_item.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
                val_item.setFont(QFont('Segoe UI', 10, QFont.Bold))
                val_item.setForeground(QColor(item_color))
                table.setItem(row_idx, col_idx, val_item)

        # Fix height so no scrollbar is ever needed
        header_height = table.horizontalHeader().sizeHint().height()
        table.setFixedHeight(header_height + n_rows * _ROW_HEIGHT + 2)

        return table

    def _build_survival_metrics_table(self, data: dict) -> QWidget:
        """Build a QTableWidget (rows=metrics, cols=Train/Test/[External]) sized to
        show every row without any scrollbar.

        Falls back to the legacy 4-column QGridLayout if helpers are unavailable.
        """
        from PyQt5.QtGui import QColor
        import math

        if not _SURVIVAL_TABLE_HELPERS_AVAILABLE:
            metrics_widget = QWidget()
            metrics_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            grid = QGridLayout(metrics_widget)
            grid.setSpacing(5)
            grid.setContentsMargins(5, 5, 5, 5)
            for col in range(4):
                grid.setColumnStretch(col, 1)
            for row_idx, (left_pair, right_pair) in enumerate(survival_metrics_card_rows(data)):
                self._add_metric_pair_to_grid(grid, row_idx, 0, left_pair, self._metric_train_color())
                if right_pair is not None:
                    self._add_metric_pair_to_grid(grid, row_idx, 2, right_pair, self._metric_test_color())
            return metrics_widget

        t = self._theme_tokens()
        train_color = self._metric_train_color()
        test_color  = self._metric_test_color()
        ext_color   = self._metric_external_color()

        # Collect metrics per split --------------------------------------------------
        train_list, test_list, ext_list = [], [], []
        is_descriptive = is_descriptive_survival_result_row(data)

        for split, target in (('Train', train_list), ('Test', test_list), ('External', ext_list)):
            target.extend(survival_split_summary_metrics_for_split(data, split))
            if not is_descriptive:
                target.extend(survival_discrimination_metrics_for_row(data, split))
            target.extend(survival_descriptive_metrics_for_row(data, split))
            target.extend(survival_calibration_horizon_metrics_for_row(data, split))
            target.extend(survival_td_auc_metrics_for_row(data, split))

        train_list.extend(survival_fit_metrics_for_row(data))
        train_list = _survival_filter_present_metrics(train_list)
        test_list  = _survival_filter_present_metrics(test_list)
        ext_list   = _survival_filter_present_metrics(ext_list)
        has_external = bool(ext_list)

        # Deduplicate into ordered dict ----------------------------------------------
        def _strip_split(label: str) -> str:
            for suffix in (' (train)', ' (test)', ' (external)'):
                if label.lower().endswith(suffix):
                    return label[:len(label) - len(suffix)]
            return label

        seen: dict = {}
        for label, value in train_list:
            key = _strip_split(label)
            seen.setdefault(key, {'train': None, 'test': None, 'external': None})
            seen[key]['train'] = value
        for label, value in test_list:
            key = _strip_split(label)
            seen.setdefault(key, {'train': None, 'test': None, 'external': None})
            seen[key]['test'] = value
        for label, value in ext_list:
            key = _strip_split(label)
            seen.setdefault(key, {'train': None, 'test': None, 'external': None})
            seen[key]['external'] = value

        col_labels = ['Metric', 'Train', 'Test']
        if has_external:
            col_labels.append('External')
        n_rows = len(seen)
        n_cols = len(col_labels)

        # Build table ----------------------------------------------------------------

        table = QTableWidget(n_rows, n_cols)
        table.setHorizontalHeaderLabels(col_labels)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.NoSelection)
        table.setFocusPolicy(Qt.NoFocus)
        table.setAlternatingRowColors(True)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # No scrollbars: the table is always fully visible
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # Metric column fits its content; remaining space split equally among value columns.
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for c in range(1, n_cols):
            table.horizontalHeader().setSectionResizeMode(c, QHeaderView.Stretch)

        # Style ----------------------------------------------------------------------
        header_bg   = t.get('card_bg', '#2d2d2d')
        header_text = t.get('label_text', '#e0e0e0')
        cell_bg     = t.get('content_panel_bg', '#1e1e1e')
        alt_bg      = t.get('scroll_track', '#252525')
        border_color = t.get('group_border', '#444')
        table.setStyleSheet(f"""
            QTableWidget {{
                background-color: {cell_bg};
                alternate-background-color: {alt_bg};
                gridline-color: {border_color};
                border: 1px solid {border_color};
                border-radius: 6px;
                font-size: 12px;
                color: {header_text};
                outline: none;
            }}
            QHeaderView::section {{
                background-color: {header_bg};
                color: {header_text};
                font-weight: bold;
                font-size: 12px;
                padding: 6px 10px;
                border: none;
                border-bottom: 2px solid {border_color};
            }}
            QTableWidget::item {{
                padding: 5px 10px;
                border: none;
            }}
            QTableWidget::item:selected {{
                background: transparent;
                color: {header_text};
            }}
        """)

        # Populate rows --------------------------------------------------------------
        muted = t.get('muted_text', '#888888')
        _ROW_HEIGHT = 27

        for row_idx, (metric_key, values) in enumerate(seen.items()):
            table.setRowHeight(row_idx, _ROW_HEIGHT)

            name_item = QTableWidgetItem(format_results_metric_label_full(metric_key))
            name_item.setFont(QFont('Segoe UI', 10))
            name_item.setForeground(QColor(header_text))
            table.setItem(row_idx, 0, name_item)

            splits = [('train', train_color), ('test', test_color)]
            if has_external:
                splits.append(('external', ext_color))

            for col_idx, (split_key, color) in enumerate(splits, start=1):
                raw = values.get(split_key)
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    display = '—'
                    item_color = muted
                elif isinstance(raw, float) and math.isinf(raw):
                    display = '∞'
                    item_color = color
                else:
                    display = format_metric_for_results_table(raw)
                    item_color = muted if str(display).strip().upper() in ('N/A', 'NAN', '') else color
                val_item = QTableWidgetItem(display)
                val_item.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
                val_item.setFont(QFont('Segoe UI', 10, QFont.Bold))
                val_item.setForeground(QColor(item_color))
                table.setItem(row_idx, col_idx, val_item)

        # Set exact height so the table never scrolls --------------------------------
        header_height = table.horizontalHeader().sizeHint().height()
        total_height  = header_height + n_rows * _ROW_HEIGHT + 2
        table.setFixedHeight(total_height)

        return table

    def _add_csv_metrics(self, layout, data):
        """Add metrics from CSV data to the layout"""
        # ``data`` is expected to already be mode-normalized by create_result_widget.
        current_mode = getattr(self.parent, 'current_mode', 'classification')

        # Survival: render as a table (Metric | Train | Test | External)
        if current_mode == 'survival':
            table = self._build_survival_metrics_table(data)
            layout.addWidget(table)
            self._append_best_parameters_box(layout, data)
            return

        # Build splits dict for the table builder
        if current_mode == 'clustering' and CLUSTERING_RESULTS_FORMAT_AVAILABLE:
            # Clustering has no train/test split, so use a single Value column
            all_metrics = clustering_metrics_layout_for_row(data)
            splits = {'Value': all_metrics}
        elif current_mode == 'regression':
            train_list = _regression_filter_present_metrics(regression_split_metrics_for_row(data, 'Train'))
            test_list  = _regression_filter_present_metrics(regression_split_metrics_for_row(data, 'Test'))
            ext_list   = _regression_filter_present_metrics(regression_external_metrics_for_row(data))
            splits = {'Train': train_list, 'Test': test_list}
            if ext_list:
                splits['External'] = ext_list
        elif current_mode == 'classification' and CLASSIFICATION_RESULTS_FORMAT_AVAILABLE:
            train_list = _classification_filter_present_metrics(classification_split_metrics_for_row(data, 'Train'))
            test_list  = _classification_filter_present_metrics(classification_split_metrics_for_row(data, 'Test'))
            ext_list   = _classification_filter_present_metrics(classification_split_metrics_for_row(data, 'External'))
            splits = {'Train': train_list, 'Test': test_list}
            if ext_list:
                splits['External'] = ext_list
            self._append_decision_threshold_box(layout, data)
        else:
            # Legacy fallback: read raw columns
            train_list = [
                ("Accuracy (train)",          data.get('Accuracy Train', 'N/A')),
                ("Balanced Accuracy (train)",  data.get('Balanced Accuracy Train', 'N/A')),
                ("ROC-AUC (train)",            data.get('ROC-AUC Train', 'N/A')),
                ("Precision (PPV) (train)",    data.get('Precision Train', 'N/A')),
                ("Recall (Sensitivity) (train)", data.get('Recall Train', 'N/A')),
                ("F1-score (train)",           data.get('F1-score Train', 'N/A')),
                ("Log Loss (train)",           data.get('Log Loss Train', 'N/A')),
                ("MCC (train)",                data.get('MCC Train', 'N/A')),
                ("Cohen's Kappa (train)",      data.get("Cohen's Kappa Train", 'N/A')),
            ]
            test_list = [
                ("Accuracy (test)",           data.get('Accuracy Test', 'N/A')),
                ("Balanced Accuracy (test)",   data.get('Balanced Accuracy Test', 'N/A')),
                ("ROC-AUC (test)",             data.get('ROC-AUC Test', 'N/A')),
                ("Precision (PPV) (test)",     data.get('Precision Test', 'N/A')),
                ("Recall (Sensitivity) (test)", data.get('Recall Test', 'N/A')),
                ("F1-score (test)",            data.get('F1-score Test', 'N/A')),
                ("Log Loss (test)",            data.get('Log Loss Test', 'N/A')),
                ("MCC (test)",                 data.get('MCC Test', 'N/A')),
                ("Cohen's Kappa (test)",       data.get("Cohen's Kappa Test", 'N/A')),
            ]
            splits = {'Train': train_list, 'Test': test_list}

        table = self._build_metrics_table(splits)
        layout.addWidget(table)

        if current_mode in ('survival', 'regression', 'classification', 'clustering'):
            self._append_best_parameters_box(layout, data)
    
    def _add_json_metrics(self, layout, data):
        """Add metrics from JSON data to the layout"""
        metrics_text = QTextEdit()
        metrics_text.setReadOnly(True)
        metrics_text.setMaximumHeight(150)
        metrics_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #dee2e6;
                border-radius: 4px;
                background-color: #f8f9fa;
                padding: 8px;
                font-size: 12px;
            }
        """)
        
        config = data.get('configuration', {})
        specific_config = config.get('specific_combination', {})
        train_results = data.get('training_results', {})
        test_results = data.get('testing_results', {})
        
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        
        display_text = "Pipeline Configuration:\n"
        if specific_config:
            mode_key = normalize_results_mode(current_mode)
            if specific_config.get('cleaning_method'):
                display_text += (
                    f"Cleaning Method: "
                    f"{format_configuration_param_display('Cleaning Method', specific_config.get('cleaning_method'), mode_key)}\n"
                )
            if current_mode == 'survival':
                model_label = 'Survival Model'
                model_key = 'survival_model'
            elif current_mode == 'regression':
                model_label = 'Regressor'
                model_key = 'regressor'
            elif current_mode == 'clustering':
                model_label = 'Clustering Model'
                model_key = 'clustering_model'
            else:
                model_label = 'Classifier'
                model_key = 'classifier'

            model_name = specific_config.get(
                model_key,
                specific_config.get('classifier', specific_config.get('regressor', 'N/A')),
            )
            display_text += (
                f"{model_label}: "
                f"{format_configuration_param_display(model_label, model_name, mode_key)}\n"
            )
            display_text += (
                f"Feature Selection: "
                f"{format_configuration_param_display('Feature Selection', specific_config.get('feature_selection', 'N/A'), mode_key)}\n"
            )
            if current_mode in ('regression', 'classification', 'survival'):
                display_text += (
                    f"Dimensionality Reduction: "
                    f"{format_configuration_param_display('Dimensionality Reduction', specific_config.get('dimensionality_reduction', 'N/A'), mode_key)}\n"
                )
            display_text += (
                f"Scaling Method: "
                f"{format_configuration_param_display('Scaling Method', specific_config.get('scaling_method', 'N/A'), mode_key)}\n"
            )
            imputation_value = combine_imputation_method_strategy(
                specific_config.get('imputation_method', ''),
                specific_config.get('imputation_strategy', ''),
            )
            display_text += (
                f"Imputation Algorithm: "
                f"{format_configuration_param_display('Imputation Algorithm', imputation_value, mode_key)}\n"
            )
        
        display_text += "\nTraining Results:\n"
        for key, value in train_results.items():
            metric_label = abbreviate_results_metric_label(str(key))
            if isinstance(value, (int, float)):
                display_text += f"{metric_label}: {format_metric_for_display(value)}\n"
            else:
                display_text += f"{metric_label}: {value}\n"

        if test_results:
            display_text += "\nTesting Results:\n"
            for key, value in test_results.items():
                metric_label = abbreviate_results_metric_label(str(key))
                if isinstance(value, (int, float)):
                    display_text += f"{metric_label}: {format_metric_for_display(value)}\n"
                else:
                    display_text += f"{metric_label}: {value}\n"

        external_results = data.get('external_results', {}) or {}
        if external_results:
            display_text += "\nExternal Results:\n"
            for key, value in external_results.items():
                metric_label = abbreviate_results_metric_label(str(key))
                if isinstance(value, (int, float)):
                    display_text += f"{metric_label}: {format_metric_for_display(value)}\n"
                else:
                    display_text += f"{metric_label}: {value}\n"
        
        metrics_text.setPlainText(display_text)
        layout.addWidget(metrics_text)
        
        file_info = QLabel("📋 Results from JSON file")
        file_info.setStyleSheet("""
            font-size: 12px;
            color: #6c757d;
            font-style: italic;
            padding: 5px;
        """)
        layout.addWidget(file_info)
    
    def show_result_details(self, result):
        """Show configuration details of the selected pipeline combination"""
        dialog = QDialog(self.parent)
        dialog.setWindowTitle("Pipeline Configuration Details")
        dialog.setModal(False)
        dialog.setFixedSize(800, 600)
        
        layout = QVBoxLayout(dialog)
        
        title = QLabel("Pipeline Configuration Details")
        title.setStyleSheet("""
            font-size: 20px;
            font-weight: bold;
            color: #2d3436;
            text-align: center;
            margin-bottom: 20px;
        """)
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        if result['type'] == 'csv':
            self._show_csv_configuration(layout, result['data'])
        else:
            self._show_json_configuration(layout, result['data'])
        
        close_btn = QPushButton("Close")
        close_btn.setFixedSize(100, 35)
        close_btn.setStyleSheet(brand_compact_button_qss('muted', radius='6px', font_size='12px'))
        close_btn.clicked.connect(dialog.accept)
        
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)
        
        dialog.show()
    
    def _format_csv_details_value(self, value):
        """Format a metric value for the View Details dialog."""
        return format_metric_for_display(value)

    def _show_csv_configuration(self, layout, data):
        """Show configuration details from CSV data"""
        config_text = QTextEdit()
        config_text.setReadOnly(True)
        config_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #dee2e6;
                border-radius: 4px;
                background-color: white;
                padding: 15px;
                font-family: monospace;
                font-size: 12px;
            }
        """)

        current_mode = getattr(self.parent, 'current_mode', 'classification')

        if current_mode == 'survival':
            display_text = format_survival_csv_details_text(data)
        elif current_mode == 'regression':
            display_text = format_regression_csv_details_text(data)
        elif current_mode == 'clustering' and CLUSTERING_RESULTS_FORMAT_AVAILABLE:
            display_text = format_clustering_csv_details_text(data)
        elif current_mode == 'classification' and CLASSIFICATION_RESULTS_FORMAT_AVAILABLE:
            display_text = format_classification_csv_details_text(data)
        else:
            display_text = "Pipeline Configuration:\n\n"
            mode_key = normalize_results_mode(current_mode)
            config_params = [
                ("Classifier", data.get('Classifier', 'N/A')),
                ("Feature Selection", data.get('Feature Selection', 'N/A')),
                ("Imputation Algorithm", data.get('Imputation Algorithm', 'N/A')),
                ("Scaling Method", data.get('Scaling Method', 'N/A')),
                ("Data Splitting", data.get('Data Splitting', 'N/A')),
                ("Cross Validation", data.get('Cross Validation', 'N/A')),
            ]

            for param, value in config_params:
                display_text += (
                    f"{param}: {format_configuration_param_display(param, value, mode_key)}\n"
                )

            display_text += "\nPerformance Metrics:\n"
            display_text += "=" * 30 + "\n"

            metrics = [
                ("Train Accuracy", data.get('Accuracy Train', 'N/A')),
                ("Test Accuracy", data.get('Accuracy Test', 'N/A')),
                ("Train Balanced Accuracy", data.get('Balanced Accuracy Train', 'N/A')),
                ("Test Balanced Accuracy", data.get('Balanced Accuracy Test', 'N/A')),
                ("Train ROC-AUC", data.get('ROC-AUC Train', 'N/A')),
                ("Test ROC-AUC", data.get('ROC-AUC Test', 'N/A')),
                ("Train F1-Score", data.get('F1-score Train', 'N/A')),
                ("Test F1-Score", data.get('F1-score Test', 'N/A')),
            ]

            for metric, value in metrics:
                metric_label = abbreviate_results_metric_label(metric)
                display_text += f"{metric_label}: {self._format_csv_details_value(value)}\n"

        config_text.setPlainText(display_text)
        layout.addWidget(config_text)
    
    def _show_json_configuration(self, layout, data):
        """Show configuration details from JSON data"""
        config_text = QTextEdit()
        config_text.setReadOnly(True)
        config_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #dee2e6;
                border-radius: 4px;
                background-color: white;
                padding: 15px;
                font-family: monospace;
                font-size: 12px;
            }
        """)
        
        display_text = "Pipeline Configuration:\n\n"
        config = data.get('configuration', {})
        specific_config = config.get('specific_combination', {})
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        mode_key = normalize_results_mode(current_mode)
        
        if specific_config:
            if current_mode == 'survival':
                model_label = 'Survival Model'
                model_key = 'survival_model'
            elif current_mode == 'regression':
                model_label = 'Regressor'
                model_key = 'regressor'
            elif current_mode == 'clustering':
                model_label = 'Clustering Model'
                model_key = 'clustering_model'
            else:
                model_label = 'Classifier'
                model_key = 'classifier'

            imputation_value = combine_imputation_method_strategy(
                specific_config.get('imputation_method', ''),
                specific_config.get('imputation_strategy', ''),
            )
            config_params = [
                ("Cleaning Method", specific_config.get('cleaning_method', 'N/A')),
                ("Imputation Algorithm", imputation_value),
                ("Scaling Method", specific_config.get('scaling_method', 'N/A')),
                ("Feature Selection", specific_config.get('feature_selection', 'N/A')),
            ]
            if current_mode in ('regression', 'classification', 'survival'):
                config_params.append(
                    (
                        "Dimensionality Reduction",
                        specific_config.get('dimensionality_reduction', 'N/A'),
                    )
                )
            config_params.extend([
                (model_label, specific_config.get(model_key, specific_config.get('classifier', 'N/A'))),
                ("Data Splitting", config.get('data_splitting', 'N/A')),
                ("Cross Validation", config.get('cross_validation', 'N/A')),
            ])
            
            for param, value in config_params:
                if param == 'Cleaning Method' and value in ('N/A', '', None):
                    continue
                display_text += (
                    f"{param}: {format_configuration_param_display(param, value, mode_key)}\n"
                )
            
            display_text += "\nPerformance Metrics:\n"
            display_text += "=" * 30 + "\n"
            
            train_results = data.get('training_results', {})
            test_results = data.get('testing_results', {})
            
            if train_results:
                display_text += "\nTraining Results:\n"
                for key, value in train_results.items():
                    metric_label = abbreviate_results_metric_label(str(key))
                    if isinstance(value, (int, float)):
                        display_text += f"  {metric_label}: {format_metric_for_display(value)}\n"
                    else:
                        display_text += f"  {metric_label}: {value}\n"
            
            if test_results:
                display_text += "\nTesting Results:\n"
                for key, value in test_results.items():
                    metric_label = abbreviate_results_metric_label(str(key))
                    if isinstance(value, (int, float)):
                        display_text += f"  {metric_label}: {format_metric_for_display(value)}\n"
                    else:
                        display_text += f"  {metric_label}: {value}\n"
        else:
            display_text += "Configuration information not available in this result.\n"
        
        config_text.setPlainText(display_text)
        layout.addWidget(config_text)
    
    def _labeled_export_value(self, param_name: str, value, mode: str):
        """Format configuration values for export using abbreviation labels."""
        if param_name == 'Best parameters':
            return value
        return format_configuration_param_display(param_name, value, mode)

    def _export_rows(self, export_data, mode_key):
        """Tidy (Category, Parameter, Value) rows for Export Result."""
        rows = []
        for key, value in export_data['Configuration'].items():
            if key == 'Cleaning Method' and value in ('N/A', '', None):
                continue
            rows.append(['Configuration', key, self._labeled_export_value(key, value, mode_key)])
        for section in ('Metrics', 'Training Metrics', 'Testing Metrics', 'External Metrics'):
            for key, value in (export_data.get(section) or {}).items():
                metric_label = abbreviate_results_metric_label(str(key))
                shown = f'{value:.6f}' if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)
                rows.append([section, metric_label, shown])
        return rows

    def export_selected_result(self, result):
        """Export the selected result configuration and metrics to a CSV file"""
        try:
            file_path, _ = QFileDialog.getSaveFileName(
                self.parent,
                "Export Selected Result",
                f"Selected_Pipeline_Result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "CSV Files (*.csv)"
            )
            
            if not file_path:
                return
            
            export_data = {}
            current_mode = getattr(self.parent, 'current_mode', 'classification')
            mode_key = normalize_results_mode(current_mode)
            
            if result['type'] == 'csv':
                data = result['data']
                if current_mode == 'classification' and CLASSIFICATION_RESULTS_FORMAT_AVAILABLE:
                    data = normalize_classification_result_row(data)
                elif current_mode == 'regression':
                    data = normalize_regression_result_row(data)
                elif current_mode == 'survival':
                    data = normalize_survival_result_row(data)
                elif current_mode == 'clustering' and CLUSTERING_RESULTS_FORMAT_AVAILABLE:
                    data = normalize_clustering_result_row(data)

                model_param = {
                    'classification': 'Classifier',
                    'regression': 'Regressor',
                    'survival': 'Survival Model',
                    'clustering': 'Clustering Model',
                }.get(mode_key, 'Classifier')
                export_config = {
                    model_param: data.get(model_param, 'N/A'),
                    'Cleaning Method': data.get('Cleaning Method', 'N/A'),
                    'Feature Selection': data.get('Feature Selection', 'N/A'),
                    'Dimensionality Reduction': data.get('Dimensionality Reduction', 'N/A'),
                    'Feature Pipeline': data.get('Feature Pipeline', 'N/A'),
                    'Imputation Algorithm': data.get(
                        'Imputation Algorithm', data.get('Imputation', 'N/A'),
                    ),
                    'Scaling Method': data.get('Scaling Method', data.get('Scaling', 'N/A')),
                }
                # Run settings needed to document/reproduce the pipeline, when recorded.
                for key in _EXPORT_OPTIONAL_CONFIG_COLUMNS:
                    value = data.get(key)
                    if value is not None and not (isinstance(value, float) and np.isnan(value)) and value != '':
                        export_config[key] = value
                export_config['Best parameters'] = data.get('Best parameters', 'N/A')
                export_data = {
                    'Configuration': export_config,
                    'Training Metrics': {},
                    'Testing Metrics': {},
                    'External Metrics': {},
                }
                if current_mode == 'clustering':
                    # Clustering is fitted on all data: one Metrics section.
                    export_data['Metrics'] = {
                        k: v for k, v in data.items()
                        if k not in export_config and k not in _EXPORT_OPTIONAL_CONFIG_COLUMNS
                        and k not in ('Applicable Metrics',)
                    }
                elif current_mode == 'survival':
                    train_m, test_m, ext_m = survival_export_metric_sections(data)
                    export_data['Training Metrics'] = train_m
                    export_data['Testing Metrics'] = test_m
                    export_data['External Metrics'] = ext_m
                else:
                    for key, value in data.items():
                        if str(key).endswith(' Train'):
                            export_data['Training Metrics'][str(key)[:-6]] = value
                        elif str(key).endswith(' Test'):
                            export_data['Testing Metrics'][str(key)[:-5]] = value
                        elif str(key).endswith(' External'):
                            export_data['External Metrics'][str(key)[:-9]] = value
            else:
                data = result['data']
                config = data.get('configuration', {})
                specific_config = config.get('specific_combination', {})
                model_param = {
                    'classification': 'Classifier',
                    'regression': 'Regressor',
                    'survival': 'Survival Model',
                    'clustering': 'Clustering Model',
                }.get(mode_key, 'Classifier')
                model_json_key = {
                    'classification': 'classifier',
                    'regression': 'regressor',
                    'survival': 'survival_model',
                    'clustering': 'clustering_model',
                }.get(mode_key, 'classifier')
                
                export_data = {
                    'Configuration': {
                        'Cleaning Method': specific_config.get('cleaning_method', 'N/A'),
                        'Imputation Algorithm': combine_imputation_method_strategy(
                            specific_config.get('imputation_method', ''),
                            specific_config.get('imputation_strategy', ''),
                        ),
                        'Scaling Method': specific_config.get('scaling_method', 'N/A'),
                        'Feature Selection': specific_config.get('feature_selection', 'N/A'),
                    },
                    'Training Metrics': data.get('training_results', {}),
                    'Testing Metrics': data.get('testing_results', {}),
                }
                if current_mode in ('regression', 'classification', 'survival'):
                    export_data['Configuration']['Dimensionality Reduction'] = (
                        specific_config.get('dimensionality_reduction', 'N/A')
                    )
                export_data['Configuration'][model_param] = specific_config.get(
                    model_json_key, 'N/A',
                )
                export_data['Configuration']['Data Splitting'] = config.get(
                    'data_splitting', 'N/A',
                )
                export_data['Configuration']['Cross Validation'] = config.get(
                    'cross_validation', 'N/A',
                )
            
            df = pd.DataFrame(
                self._export_rows(export_data, mode_key), columns=['Category', 'Parameter', 'Value'],
            )
            df.to_csv(file_path, index=False)
            
            QMessageBox.information(
                self.parent, 
                "Export Successful", 
                f"Selected pipeline result has been exported to:\n{file_path}"
            )
            
        except Exception as e:
            QMessageBox.critical(
                self.parent, 
                "Export Error", 
                f"Failed to export result: {str(e)}"
            )
    
    def show_performance_comparison(self):
        """Show performance comparison metrics for all pipeline combinations"""
        try:
            if not self._resolve_results_csv_path() and not self._resolve_results_output_directory():
                QMessageBox.warning(self.parent, "No Results Available", 
                                  "Please select a results file first to view performance comparisons.")
                return
            
            pipeline_results = self.load_pipeline_results(show_csv=True, show_json=False)
            pipeline_results = self._filter_descriptive_survival_from_results_display(
                pipeline_results,
            )
            
            if not pipeline_results:
                QMessageBox.information(self.parent, "No Results Found", 
                                      "No pipeline results found. Please run the pipeline first to generate results.")
                return
            
            # Use the parent's comparison dialog when it exists, else show a short message
            if hasattr(self.parent, 'create_performance_comparison_dialog'):
                self.parent.create_performance_comparison_dialog(pipeline_results)
            else:
                QMessageBox.information(self.parent, "Performance Comparison", 
                                      f"Found {len(pipeline_results)} pipeline results.\n"
                                      "Performance comparison dialog functionality will be available in the main GUI.")
            
        except Exception as e:
            QMessageBox.critical(self.parent, "Error", f"Error showing performance comparison: {str(e)}")
            print(f"Error in show_performance_comparison: {e}")

