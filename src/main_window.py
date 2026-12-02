# -*- coding: utf-8 -*-
"""
QuadML main window: configure a pipeline, run search, view results.

MLPipelineGUI is the QMainWindow: a left nav and stacked pages from Welcome to
Interpretability. current_mode (classification, regression, survival,
clustering) keeps its own widget state. Step widgets live in shared/*_gui.py and
the mode packages; this file owns files, cleaning, correlation, splitting,
theme, logos, mode switching and wiring.

Start Procedure reads, cleans and encodes data, then MLSearchWorkerThread
launches the search child (QUADML_ROLE=search) so Stop can kill the process
tree. ResourceSamplerThread tracks CPU/RAM. main() builds QApplication (light by
default); frozen builds get a writable pycox dir before Survival imports. GUI
role only; workers use quadml_entry.
"""
import sys
import os
import re

if getattr(sys, "frozen", False):
    os.environ.setdefault("TQDM_DISABLE", "1")
    # pycox mkdir's datasets under its package unless PYCOX_DATA_DIR is set.
    # Must run before any Survival/pycox import (Program Files is read-only).
    try:
        _code_dir = os.path.dirname(os.path.abspath(__file__))
        if _code_dir not in sys.path:
            sys.path.insert(0, _code_dir)
        from shared.app.app_paths import ensure_pycox_writable_data_dir
        ensure_pycox_writable_data_dir()
    except Exception:
        try:
            from shared.app.mac_modifications import quadml_pycox_data_dir
            _fallback = quadml_pycox_data_dir()
            os.environ.setdefault('PYCOX_DATA_DIR', _fallback)
        except Exception:
            pass

from datetime import datetime
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QCheckBox, 
                             QSlider, QComboBox, QLineEdit, QGroupBox, 
                             QGridLayout, QFrame, QScrollArea, QStackedWidget,
                             QButtonGroup, QRadioButton, QSpinBox, QDoubleSpinBox,
                             QTextEdit, QTextBrowser, QMessageBox, QFileDialog, QProgressBar,
                             QFileDialog, QLineEdit, QTextEdit, QGroupBox, QGridLayout, QDialog,
                             QFormLayout, QStyledItemDelegate, QSizePolicy, QTableWidget, QTabWidget, QTableWidgetItem, QListWidget, QListWidgetItem,
                             QHeaderView)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QEventLoop, QEvent, QObject, QSize
from PyQt5.QtGui import QFont, QIcon, QPixmap, QPalette, QColor, QPainter
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import json
import logging
import copy
import time

try:
    from ctypes import windll
    windll.shell32.SetCurrentProcessExplicitAppUserModelID('quadml.gui.application.1')
except (ImportError, AttributeError, OSError):
    pass

# GUI process only: Qt must exist before matplotlib Qt5Agg, otherwise the
# backend can briefly open its own tiny window (source runs and frozen .exe).
# Worker/search children must never create a QApplication here.
_role = (os.environ.get('QUADML_ROLE') or '').strip().lower()
if _role not in ('worker', 'search'):
    if QApplication.instance() is None:
        QApplication(sys.argv)
    os.environ.setdefault('MPLBACKEND', 'Qt5Agg')

# Import matplotlib for charts (backend must be set before pyplot / QtAgg imports).
try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    import matplotlib.pyplot as plt
    plt.ioff()
    matplotlib.rcParams['interactive'] = False
    matplotlib.rcParams['figure.raise_window'] = False
    import matplotlib.patches as mpatches
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    from shared.gui.gui_theme import configure_matplotlib_theme
    configure_matplotlib_theme(False)
    DISPLAY_PLOT_DPI = 100
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from shared.data.sample_id import NO_ID_COLUMN_OPTION, resolve_record_id_column

# Import SHAP and interpretability modules
try:
    from shared.interpretability.interpretability_session import Interpret, DataLoader as InterpretDataLoader, ModelHandler
    SHAP_AVAILABLE = True
except ImportError as exc:
    SHAP_AVAILABLE = False
    print(f"Warning: interpretability modules not available: {exc}")

# Import backend modules with correct function names
from classification.search_classification import run_classification_search
from regression.search_regression import main_search as main_search_regression
from shared.data.data_reading import run_data_reading, DataLoader, load_removed_columns
from shared.data.external_columns import compare_external_columns, format_external_column_report
from shared.data.data_clean import (
    DUPLICATE_COLLAPSE_WARN_FRACTION,
    assess_exact_duplicate_collapse,
    run_data_cleaning,
)
from shared.data.data_identifier import run_data_identifier
from classification.classification_imbalance import (
    analyze_class_balance,
    count_target_classes,
    format_imbalance_status_message,
    imbalance_status_stylesheet,
    IMBALANCE_MODE_AUTO,
    format_classification_ranking_note,
    resolve_classification_problem_type,
)
from shared.data.categorical_preprocessing import format_binary_label_encoding_message
from classification.classification_threshold import (
    DECISION_THRESHOLD_MANUAL,
    DECISION_THRESHOLD_MODE_CHOICES,
    DECISION_THRESHOLD_MODE_DEFAULT,
    DEFAULT_MANUAL_DECISION_THRESHOLD,
    decision_threshold_mode_label,
    normalize_decision_threshold_mode,
    parse_manual_decision_threshold,
    validate_decision_threshold_settings,
    decision_threshold_info_text,
)
from classification.classification_split import (
    DEFAULT_TRAIN_PCT,
    MISSING_EXTERNAL_FOR_TRAIN_ON_ALL_MESSAGE,
    NORMAL_TRAIN_MAX_PCT,
    NORMAL_TRAIN_MIN_PCT,
    TRAIN_ON_ALL_DATA_CHECKBOX_LABEL,
    TRAIN_ON_ALL_DATA_HINT,
    resolve_split_percentages,
)
from shared.plots.plotting import Plotting
from shared.results.abbreviations import (
    format_configuration_param_display,
    format_gui_method_label,
    format_results_pipeline_header,
    gui_combo_canonical_value,
    normalize_results_mode,
    pipeline_pkl_candidate_stems,
    pipeline_pkl_save_path,
    pipeline_row_from_search_combo,
    populate_gui_method_combo,
    prepare_pipeline_row_data,
    safe_pipeline_filename_stem,
)

# Import GUI modules
from shared.gui.scaling_gui import ScalingGUI
from shared.gui.imputation_gui import ImputationGUI
from classification.classifiers_gui import ClassifiersGUI
from shared.gui.hyperparameter_tuning_gui import HyperparameterTuningGUI
from shared.gui.results_gui import ResultsGUI
from shared.gui.visualization_gui import VisualizationGUI
from shared.gui.interpretability_gui import InterpretabilityGUI
from shared.gui.feature_selection_gui import FeatureSelectionGUI
from shared.gui.gui_layout import (
    COMBO_FLOOR,
    CONTROL_ROW_HEIGHT,
    configure_flex_button,
    configure_flex_combo,
    configure_flex_label,
)
from shared.gui.gui_theme import (
    ToggleSwitch,
    apply_app_theme,
    brand_secondary_button_qss,
    create_info_button,
    create_method_row_with_info,
    create_method_toggle_row,
    get_startup_dark_mode,
    install_combo_popup_theme,
    performance_comparison_tabs_qss,
    performance_metrics_table_qss,
)
from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_METHOD_GRID,
    SEARCH_METHOD_RANDOM,
    DEFAULT_SEARCH_BUDGET_PROFILE,
    DEFAULT_RANDOM_SEARCH_N_ITER,
    coerce_random_search_n_iter,
    normalize_search_budget_profile,
    normalize_search_method,
    normalize_cv_method,
    default_cv_method_for_mode,
    BALANCE_STRATEGY_NONE,
    recommended_random_search_n_iter_for_budget,
    recommended_cv_splits_for_search_budget,
)
from shared.results.bootstrap_ci import DEFAULT_BOOTSTRAP_ITERATIONS
from shared.search.parallel_config import (
    DEFAULT_CPU_PERCENT,
    DEFAULT_RAM_PERCENT,
    compute_parallel_jobs,
)
from regression.regressors_gui import RegressorsGUI
from regression.regression_results_format import (
    normalize_regression_result_row,
    regression_config_value,
    regression_holdout_metrics,
    regression_metric_value,
)
from shared.search.resource_monitor import ResourceMonitor, PSUTIL_AVAILABLE
from shared.app.survival_loader import (
    load_survival_gui_class,
    load_survival_main_search,
    model_dir_has_survival_exports,
    SurvivalColumnRoles,
    event_column_coding_description,
    infer_event_positive_for_column,
    resolve_event_positive,
    suggest_event_column,
    suggest_time_column,
    validate_survival_dataframe,
)

SurvivalGUI = load_survival_gui_class()
main_search_survival = load_survival_main_search()

from shared.app.clustering_loader import (
    load_clustering_gui_class,
    load_clustering_main_search,
    normalize_clustering_result_row,
    CLUSTERING_BENCHMARK_NONE_OPTION,
    normalize_ground_truth_column,
)

ClusteringGUI = load_clustering_gui_class()
main_search_clustering = load_clustering_main_search()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ProcedureCancelledError(Exception):
    """Raised when the user stops the procedure via Stop."""


class ResourceSamplerThread(QThread):
    """Samples CPU/RAM in the background; UI updates via queued signal (main thread)."""

    usage_updated = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop_requested = False
        self._monitor = ResourceMonitor()
        self._planned_parallel = None

    def set_tracked_search_pid(self, pid: Optional[int]) -> None:
        """Include the ML search subprocess tree in CPU/RAM samples."""
        pids = [pid] if pid else []
        self._monitor.set_extra_root_pids(pids)

    def set_planned_parallel(self, n_jobs_outer: Optional[int]) -> None:
        """Resource Usage plan: simultaneous combinations (not the same as live procs)."""
        try:
            self._planned_parallel = int(n_jobs_outer) if n_jobs_outer is not None else None
        except (TypeError, ValueError):
            self._planned_parallel = None

    def run(self):
        monitor = self._monitor
        monitor.warmup()
        while not self._stop_requested:
            usage = monitor.get_usage()
            if self._planned_parallel is not None:
                usage['planned_parallel'] = self._planned_parallel
            self.usage_updated.emit(usage)
            for _ in range(8):
                if self._stop_requested:
                    return
                self.msleep(100)

    def stop(self):
        self._stop_requested = True


class MLSearchWorkerThread(QThread):
    """
    Runs pipeline search in a child OS process so Stop can kill the whole tree.

    A QThread alone cannot interrupt joblib/loky workers; killing the process can.
    """

    finished_ok = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, mode: str, search_kwargs: dict, result_path: str):
        super().__init__()
        self.mode = mode
        self.search_kwargs = search_kwargs
        self.result_path = result_path
        self._proc = None
        self._cancel_requested = False
        self.search_pid = None
        self.exitcode = None
        self.result_status = ''
        self._search_run_id = ''

    def request_cancel(self):
        """Called from the GUI thread: kill search process tree immediately."""
        self._cancel_requested = True
        self._kill_search_process_tree()

    def _kill_search_process_tree(self):
        proc = self._proc
        pid = self.search_pid
        if pid is None and proc is not None:
            pid = getattr(proc, 'pid', None)
        try:
            from shared.search.resource_monitor import ResourceMonitor, PSUTIL_AVAILABLE
            if PSUTIL_AVAILABLE and pid:
                ResourceMonitor.kill_process_tree(pid)
        except Exception:
            pass
        if proc is not None:
            try:
                if hasattr(proc, 'is_alive'):
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(0.3)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(0.3)
                else:
                    # subprocess.Popen-style handle
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=0.3)
                        except Exception:
                            pass
                    if proc.poll() is None:
                        proc.kill()
                        try:
                            proc.wait(timeout=0.3)
                        except Exception:
                            pass
            except Exception:
                pass

    def run(self):
        try:
            import secrets
            from shared.search.ml_search_subprocess import (
                classify_missing_or_bad_exit,
                format_user_crash_message,
                is_clean_search_success,
                read_ml_search_result,
            )

            if os.path.isfile(self.result_path):
                try:
                    os.remove(self.result_path)
                except OSError:
                    pass

            self._search_run_id = secrets.token_hex(8)
            search_kwargs = dict(self.search_kwargs or {})
            search_kwargs['_quadml_search_run_id'] = self._search_run_id

            use_explicit = False
            try:
                from shared.search.outer_pool import (
                    start_search_subprocess,
                    use_explicit_role_outer_pool,
                )
                use_explicit = use_explicit_role_outer_pool()
            except Exception:
                use_explicit = False

            if use_explicit:
                # Search child via QUADML_ROLE=search (no mp auto-spawn).
                proc = start_search_subprocess(
                    self.mode,
                    search_kwargs,
                    self.result_path,
                    run_id=self._search_run_id,
                )
                self._proc = proc
                self.search_pid = proc.pid
                try:
                    while proc.is_alive():
                        if self._cancel_requested:
                            self._kill_search_process_tree()
                            proc.join(1.0)
                            self.result_status = 'cancelled'
                            self.error_occurred.emit('Procedure stopped by user.')
                            return
                        proc.join(0.15)
                    self.exitcode = proc.exitcode
                finally:
                    # The kwargs pickle holds the prepared data; never leave it behind.
                    try:
                        if getattr(proc, 'kwargs_path', None) and os.path.isfile(proc.kwargs_path):
                            os.remove(proc.kwargs_path)
                    except OSError:
                        pass
            else:
                import multiprocessing as mp
                from shared.search.ml_search_subprocess import run_ml_search_in_subprocess

                # Must NOT be daemonic: Python forbids daemon processes from spawning
                # children, so joblib/loky cannot create combo workers.
                ctx = mp.get_context('spawn')
                proc = ctx.Process(
                    target=run_ml_search_in_subprocess,
                    args=(self.mode, search_kwargs, self.result_path),
                    daemon=False,
                )
                self._proc = proc
                proc.start()
                self.search_pid = proc.pid

                while proc.is_alive():
                    if self._cancel_requested:
                        self._kill_search_process_tree()
                        proc.join(1.0)
                        self.result_status = 'cancelled'
                        self.error_occurred.emit('Procedure stopped by user.')
                        return
                    proc.join(0.15)

                try:
                    self.exitcode = proc.exitcode
                except Exception:
                    self.exitcode = None

            if self._cancel_requested:
                self.result_status = 'cancelled'
                self.error_occurred.emit('Procedure stopped by user.')
                return

            result = read_ml_search_result(self.result_path)
            classified = classify_missing_or_bad_exit(
                exitcode=self.exitcode,
                result=result,
                expected_run_id=self._search_run_id,
            )
            status = str(classified.get('status', '') or '').lower()
            self.result_status = status

            if is_clean_search_success(
                exitcode=self.exitcode,
                result=result,
                expected_run_id=self._search_run_id,
            ):
                self.finished_ok.emit()
                return
            if status == 'cancelled':
                self.error_occurred.emit('Procedure stopped by user.')
                return

            message = format_user_crash_message(
                str(classified.get('message') or ''),
                reason_code=str(classified.get('reason_code') or ''),
                detail=str(classified.get('detail') or ''),
            )
            self.error_occurred.emit(message)
        except Exception as e:
            if self._cancel_requested:
                self.result_status = 'cancelled'
                self.error_occurred.emit('Procedure stopped by user.')
            else:
                from shared.search.ml_search_subprocess import format_user_crash_message
                self.result_status = 'crashed'
                self.error_occurred.emit(format_user_crash_message(str(e), reason_code='unknown'))
        finally:
            self._proc = None


def _resolve_brand_logo_path() -> str:
    """Resolve welcome-page / in-app brand logo (high-res QuadML_main)."""
    candidates = ('QuadML_main.png',)
    if getattr(sys, 'frozen', False):
        bundle_root = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(bundle_root, 'assets')
    else:
        assets_dir = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
        )
    for name in candidates:
        path = os.path.join(assets_dir, name)
        if os.path.isfile(path):
            return path
    return os.path.join(assets_dir, candidates[0])


_BRAND_LOGO_PATH = _resolve_brand_logo_path()


def _resolve_app_icon_path() -> str:
    """Resolve multi-size app/desktop icon (.ico preferred; source art is QuadML.png)."""
    names = ('QuadML.ico', 'QuadML.png', 'QuadML_main.png')
    folders = []
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        meipass = getattr(sys, '_MEIPASS', exe_dir)
        # Sibling .ico beside QuadML.exe matches desktop shortcuts; _internal is fallback.
        folders.extend([exe_dir, os.path.join(meipass, 'assets')])
    else:
        folders.append(os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
        ))
    for folder in folders:
        for name in names:
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    return os.path.join(folders[0], names[0])


def _resolve_team_logo_path() -> str:
    """Resolve AI-CVM team logo path for source runs and PyInstaller bundle."""
    if getattr(sys, 'frozen', False):
        bundle_root = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(bundle_root, 'assets', 'AI-CVM.png')
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'AI-CVM.png')
    )


_TEAM_LOGO_PATH = _resolve_team_logo_path()

SIDEBAR_WIDTH = 200


def _scale_pixmap_to_fit(source: QPixmap, target_width: int, target_height: int) -> QPixmap:
    """Scale a pixmap to fit the target area while preserving aspect ratio."""
    if source.isNull() or target_width < 1 or target_height < 1:
        return QPixmap()
    return source.scaled(target_width, target_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _scale_brand_logo_pixmap(target_width: int, target_height: int) -> QPixmap:
    """Scale the brand logo to fill the target area while preserving aspect ratio."""
    return _scale_pixmap_to_fit(QPixmap(_BRAND_LOGO_PATH), target_width, target_height)


_BRAND_ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def _brand_icon_pixmap(source: QPixmap, size: int) -> QPixmap:
    """Build a square icon that keeps the FULL QuadML logo visible (letterboxed)."""
    if source.isNull() or size < 1:
        return QPixmap()

    scaled = source.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    painter.drawPixmap((size - scaled.width()) // 2, (size - scaled.height()) // 2, scaled)
    painter.end()
    return pixmap


def _brand_window_icon() -> QIcon:
    """Same letterboxed QuadML artwork as desktop shortcuts (QuadML.ico)."""
    ico_path = _resolve_app_icon_path()
    icon = QIcon()
    if ico_path.lower().endswith('.ico') and os.path.isfile(ico_path):
        # Register each ICO size explicitly; bare QIcon(path) often loads only 256px
        # and Qt/taskbar then show a blank placeholder on Windows.
        for size in _BRAND_ICON_SIZES:
            icon.addFile(ico_path, QSize(size, size))
        if not icon.isNull():
            return icon
    source = QPixmap(_BRAND_LOGO_PATH)
    if source.isNull() and os.path.isfile(ico_path):
        source = QPixmap(ico_path)
    if source.isNull():
        return QIcon()
    for size in _BRAND_ICON_SIZES:
        icon.addPixmap(_brand_icon_pixmap(source, size))
    return icon


class WelcomePageWidget(QWidget):
    """Welcome page with a full-size responsive brand logo."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source_pixmap = QPixmap(_BRAND_LOGO_PATH)
        self.setObjectName('WelcomePage')
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._logo_label = QLabel()
        self._logo_label.setObjectName('WelcomeLogoFull')
        self._logo_label.setAlignment(Qt.AlignCenter)
        self._logo_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self._logo_label)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_logo()

    def showEvent(self, event):
        super().showEvent(event)
        self._update_logo()

    def _update_logo(self):
        if self._source_pixmap.isNull():
            return
        scaled = _scale_brand_logo_pixmap(self.width(), self.height())
        if not scaled.isNull():
            self._logo_label.setPixmap(scaled)


class SidebarTeamLogoWidget(QWidget):
    """Team logo strip at the bottom of the left navigation column."""

    MIN_HEIGHT = 110
    MAX_HEIGHT = 260
    HEIGHT_FRACTION = 0.17

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('SidebarTeamLogo')
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._source_pixmap = QPixmap(_TEAM_LOGO_PATH)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._logo_label = QLabel()
        self._logo_label.setObjectName('SidebarTeamLogoImage')
        self._logo_label.setAlignment(Qt.AlignCenter)
        self._logo_label.setScaledContents(False)
        self._logo_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout.addWidget(self._logo_label)

    def showEvent(self, event):
        super().showEvent(event)
        parent = self.parent()
        if parent is not None:
            parent.installEventFilter(self)
        self._sync_size_from_parent()
        self._update_logo()

    def eventFilter(self, watched, event):
        if watched is self.parent() and event.type() == QEvent.Resize:
            self._sync_size_from_parent()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_logo()

    def _full_width_height(self) -> int:
        if self._source_pixmap.isNull() or self._source_pixmap.width() < 1:
            return self.MIN_HEIGHT
        aspect = self._source_pixmap.height() / self._source_pixmap.width()
        return max(1, int(round(SIDEBAR_WIDTH * aspect)))

    def _sync_size_from_parent(self):
        parent = self.parent()
        responsive_h = self.MIN_HEIGHT
        if parent is not None and parent.height() > 0:
            responsive_h = int(parent.height() * self.HEIGHT_FRACTION)
        target_h = max(
            self._full_width_height(),
            self.MIN_HEIGHT,
            min(self.MAX_HEIGHT, responsive_h),
        )
        if self.width() != SIDEBAR_WIDTH or self.height() != target_h:
            self.setFixedSize(SIDEBAR_WIDTH, target_h)
        self._update_logo()

    def _update_logo(self):
        if self._source_pixmap.isNull() or self.width() < 1:
            return
        scaled = self._source_pixmap.scaledToWidth(SIDEBAR_WIDTH, Qt.SmoothTransformation)
        if not scaled.isNull():
            self._logo_label.setPixmap(scaled)


class MLPipelineGUI(QMainWindow):
    """Main GUI class for Machine Learning Pipeline Configuration - Connected to Backend"""

    # QStackedWidget page indices (order of create_content_area() calls)
    STACK_WELCOME = 0
    STACK_FILE_SELECTION = 1
    STACK_DATA_CLEANING = 2
    STACK_IMPUTATION = 3
    STACK_SCALING = 4
    STACK_FEATURE_SELECTION = 5
    STACK_CLASSIFIERS = 6
    STACK_REGRESSORS = 7
    STACK_SURVIVAL_DESCRIPTIVE = 8
    STACK_SURVIVAL_MODELS = 9
    STACK_CLUSTERING_MODELS = 10
    STACK_DATA_SPLITTING = 11
    STACK_HYPERPARAMETER = 12
    STACK_RESULTS = 13
    STACK_VISUALIZATION = 14
    STACK_INTERPRETABILITY = 15
    # Classification / Clustering / Regression DR page (appended so other modes keep existing stack indices).
    STACK_DIMENSIONALITY_REDUCTION = 16

    CLEANING_METHOD_NONE = 'None'
    FEATURE_LEVEL_CLEANING_METHODS = (
        'Interquartile Range',
        'Z-Score',
        'Modified Z-Score',
    )
    SAMPLE_LEVEL_CLEANING_METHODS = (
        'Isolation Forest',
        'Local Outlier Factor',
        'DBSCAN',
        'One-Class SVM',
    )
    # Survival-style separate groups, each built explicitly (not looped) so
    # the "More Configs" button can sit between them (see
    # create_data_cleaning_widget). No explicit "None" card: leaving a section
    # with nothing checked means skip that stage (baseline hygiene only, if
    # neither section has a selection). The two sections are independent: a
    # Feature-Level method (masks outlier cells to NaN) and a Sample-Level
    # method (drops whole outlier rows) are not mutually exclusive and can
    # both be active at once.
    CLEANING_GUI_SECTION_HINTS = {
        'Feature-Level Methods': (
            'Flags outlier cells per feature and masks them to NaN; filled '
            'later in Imputation. Fit on training data only: test/external '
            'data is masked with the same thresholds, never refit. Leave '
            'unchecked to skip.'
        ),
        'Sample-Level Methods': (
            'Scores each sample across all features and drops outlier rows '
            'entirely. Fit on training data only: test/external rows are '
            'never removed. Hyperparameters are chosen automatically, no '
            'tuning required. Leave unchecked to skip.'
        ),
    }
    ALL_CLEANING_METHODS = (
        CLEANING_METHOD_NONE,
        *FEATURE_LEVEL_CLEANING_METHODS,
        *SAMPLE_LEVEL_CLEANING_METHODS,
    )
    # Clustering offers Feature-Level methods only; Sample-Level detectors
    # (Isolation Forest, LOF, DBSCAN, One-Class SVM) are themselves clustering
    # techniques, which is confusing to offer as a "cleaning" step here.
    CLUSTERING_CLEANING_METHODS = (CLEANING_METHOD_NONE, *FEATURE_LEVEL_CLEANING_METHODS)
    # Defaults used when More Configs was never opened.
    CLEANING_DEFAULT_PARAMS = {
        'Interquartile Range': {
            'constant_value': 1.5,
        },
        'Z-Score': {
            'threshold': 3.0,
        },
        'Modified Z-Score': {
            'threshold': 3.5,
        },
        'Isolation Forest': {
            'contamination': 0.05,
        },
        'Local Outlier Factor': {
            'n_neighbors': 20,
            'contamination': 0.05,
        },
        'DBSCAN': {
            'eps': 0.5,
            'min_samples': 5,
        },
        'One-Class SVM': {
            'nu': 0.1,
        },
    }

    CLUSTERING_SCALING_METHODS = (
        'None',
        'Standard Scaler',
        'Min-Max Scaler',
        'Robust Scaler',
        'Max Absolute Scaler',
        'Power Transformer',
    )
    CLUSTERING_FEATURE_SELECTION_METHODS = (
        'Variance Threshold',
        'Correlation Thresholding',
        'Feature Agglomeration',
        'Laplacian Score',
        'Principal Component Analysis',
        'Independent Component Analysis',
    )

    CLEANING_METHOD_SUMMARIES = {
        CLEANING_METHOD_NONE: (
            'Skip outlier detection. Baseline hygiene still drops exact '
            'duplicate rows and rows with all features missing (plus any '
            'columns you excluded). No absolute-150 or all-zero row/column rule.'
        ),
        'Interquartile Range': (
            'Flags values outside Q1 − 1.5×IQR and Q3 + 1.5×IQR; '
            'those cells become NaN and are filled later in Imputation.'
        ),
        'Z-Score': (
            'Flags cells whose absolute Z-score exceeds a threshold; '
            'those cells become NaN and are filled later in Imputation.'
        ),
        'Modified Z-Score': (
            'Robust Z-score (median/MAD) flags extreme cells as NaN; '
            'Imputation fills them in the next step.'
        ),
        'Isolation Forest': (
            'Scores each sample across all features; '
            'whole outlier rows are dropped (not cell→NaN).'
        ),
        'Local Outlier Factor': (
            'Scores each sample vs local neighborhood density; '
            'whole outlier rows are dropped (not cell→NaN).'
        ),
        'DBSCAN': (
            'Scores samples in feature space; noise points (label −1) '
            'are dropped as whole rows (not cell→NaN).'
        ),
        'One-Class SVM': (
            'Scores each sample against a learned normal boundary; '
            'whole outlier rows are dropped (not cell→NaN).'
        ),
    }

    # Shared explanation shown in every outlier-method info dialog.
    CLEANING_DETECTION_LEVEL_TEXT = (
        'Detection level: Feature-level (column-wise).\n'
        'QuadML applies this method to each numeric feature separately. '
        'It does not score a whole sample (row) across all features at once.\n'
        'Optional cleanup can still drop a row or column later if too much of it '
        'is missing or outlier-flagged (Missing / Outlier Threshold, below).'
    )

    CLEANING_SAMPLE_DETECTION_LEVEL_TEXT = (
        'Detection level: Sample-level (row-wise / multivariate).\n'
        'QuadML scores each sample using all numeric features together '
        '(labels and IDs are excluded). '
        'Scoring uses a temporary median-filled, RobustScaler-transformed copy; '
        'saved data stays in original units.'
    )

    CLEANING_OUTLIER_ACTION_TEXT = (
        'When a value is flagged as an outlier, QuadML does not delete the whole sample by default. '
        'It clears only that cell and replaces it with NaN (missing). '
        'The sample stays in the dataset with other features intact.\n\n'
        'Why NaN?\n'
        '- Keeps the row available for modeling instead of discarding the entire sample.\n'
        '- Lets the next pipeline step (Imputation) fill those cells with a chosen strategy '
        '(mean, median, KNN, etc.).\n'
        '- Avoids inventing a fill value during cleaning before you pick an imputation method.\n\n'
        'Optional: in "Missing / Outlier Threshold" (below, applies to every '
        'cleaning method), a row or column with too much missing/outlier-flagged '
        'content can be dropped entirely. Otherwise only the outlier cells become NaN.'
    )

    CLEANING_SAMPLE_OUTLIER_ACTION_TEXT = (
        'When a sample is flagged as an outlier, QuadML drops the entire row.\n\n'
        'Why drop the row?\n'
        '- Sample-level methods judge the whole profile across features, not a single cell.\n'
        '- Keeping a flagged sample and blanking cells would not match that decision.\n'
        '- Remaining rows keep their original feature values (no cell→NaN from this step).\n\n'
        '"Missing / Outlier Threshold" can still drop a column based on missing '
        'values alone (no cell-level outlier flags exist for sample-level methods).'
    )

    def __init__(self):
        super().__init__()
        self.current_step = 0  # 0 = welcome page, 1+ = actual steps
        self.current_mode = 'classification'  # Track current mode: 'classification' or 'regression'
        self.config = {}
        
        # Data processing variables
        self.input_file_path = ""
        self.output_base_dir = ""
        self.output_dir = ""
        self._run_output_session_dir = None
        self._last_completed_output_dir = None
        self.external_test_file_path = ""
        self.data_loaded = False
        self.first_checked_path = None
        self.cleaned_file_path = None
        self.final_file_path = None
        # External data intermediate paths
        self.first_checked_external_path = None
        self.cleaned_file_external_path = None
        self.final_file_external_path = None
        self.external_df = None
        
        # Configuration storage
        self.data_splitting_config = {}
        self.imputation_config = {}
        self.scaling_config = {}
        self.feature_selection_config = {}
        self.hyperparameter_config = {}
        self.classifiers_config = {}
        self.regressors_config = {}  # For regression mode
        self.survival_configs = {}  # For survival mode
        self.survival_config = {}  # Collected roles + models for search_survival
        self.clustering_configs = {}  # For clustering mode
        self.clustering_config = {}  # Collected models for search_clustering
        self.plotting_config = []  # Empty: still save gains/separation NPZ/PNG; skip CSV-rebuildable plots
        self.correlation_config = {}  # Add correlation configuration
        
        # Data processing state
        self.df = None
        self.imputation_configs = {}
        self.scaling_configs = {}
        self.feature_selection_configs = {}
        self.classifier_configs = {}
        self.regressor_configs = {}
        
        # Initialize GUI modules
        self.scaling_gui = ScalingGUI(self)
        self.imputation_gui = ImputationGUI(self)
        self.classifiers_gui = ClassifiersGUI(self)
        self.hyperparameter_tuning_gui = HyperparameterTuningGUI(self)
        self.results_gui = ResultsGUI(self)
        self.visualization_gui = VisualizationGUI(self)
        self.interpretability_gui = InterpretabilityGUI(self)
        self.feature_selection_gui = FeatureSelectionGUI(self)
        self.regressors_gui = RegressorsGUI(self)
        self.survival_gui = SurvivalGUI(self)
        self.clustering_gui = ClusteringGUI(self)

        self._resource_sampler = None
        self._procedure_elapsed_timer = None
        self._procedure_start_time = None
        self._procedure_running = False
        self._procedure_running_mode = None
        self._procedure_cancel_requested = False
        self._ml_search_worker = None
        self._ml_search_loop = None
        self._ml_search_error = None
        self._ml_search_ok = False

        # Independent UI/config per Classification vs Regression (shared widgets, separate state)
        self._mode_states = {
            'classification': self._empty_mode_state('classification'),
            'regression': self._empty_mode_state('regression'),
            'survival': self._empty_mode_state('survival'),
            'clustering': self._empty_mode_state('clustering'),
        }
        self._restoring_mode_state = False

        self.multiclass_disabled_algorithms = {
            'imputation': [],  # All imputation methods work with multi-class (operate on features, not labels)
            'scaling': [],  # All scaling methods work with multi-class (operate on features, not labels)
            'feature_selection': [],  # All feature selection methods support multi-class
            'classifiers': []  # All sklearn classifiers support multi-class natively or via OvO/OvR
        }
        
        self.is_dark_mode = get_startup_dark_mode()
        
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("QuadML")
        brand_icon = _brand_window_icon()
        if not brand_icon.isNull():
            self.setWindowIcon(brand_icon)
# Readable on MacBooks and desktops; not so small that controls become unusable.
        self.setGeometry(100, 100, 1400, 960)
        self.setMinimumSize(1200, 840)
        
        # Set size policy to allow proper resizing
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Global theme is applied on QApplication in main(); see toggle_theme().
        # Create central widget
        central_widget = QWidget()
        # Set size policy to make the central widget stretchable
        central_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 10, 8, 10)
        main_layout.setSpacing(10)
        
        # Create content area with navigation and stacked widget
        content_layout = QHBoxLayout()
        # Set stretch factors to make content area stretchable
        content_layout.setStretch(0, 0)  # Navigation panel (fixed width)
        content_layout.setStretch(1, 1)  # Content area (stretches)
        
        self.create_navigation_panel(content_layout)
        
        self.create_content_area(content_layout)
        
        main_layout.addLayout(content_layout)
        
        # Create bottom navigation at the bottom of the page
        self.create_bottom_navigation(main_layout)
        
        # Set stretch factors after adding all components
        main_layout.setStretch(0, 1)  # Content area stretches
        main_layout.setStretch(1, 0)  # Bottom navigation (fixed size)
        
        self.update_step_content()
        

        
    """Navigation panel in the left side of the page"""
    def create_navigation_panel(self, content_layout):
        """Create the left navigation panel with a scrollable category/step list."""
        nav_widget = QWidget()
        nav_widget.setObjectName('Sidebar')
        # Preferred height from content; AlignTop + bottom stretch keep buttons under Overview.
        nav_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        
        nav_layout = QVBoxLayout(nav_widget)
        nav_layout.setContentsMargins(4, 8, 4, 8)
        nav_layout.setSpacing(5)
        nav_layout.setAlignment(Qt.AlignTop)
        
        """Add title"""
        title_label = QLabel('Overview')
        title_label.setObjectName('SidebarTitle')
        nav_layout.addWidget(title_label)
        
        """Create main category buttons"""
        self.category_buttons = {}
        self.step_buttons = {}
        self.classification_step_buttons = {}  # Separate dictionary for classification steps
        self.regression_step_buttons = {}  # Separate dictionary for regression steps
        
        # Classification category
        classification_btn = QPushButton("Classification")
        classification_btn.setObjectName('NavCategoryButton')
        classification_btn.setCheckable(True)
        classification_btn.setFixedHeight(38)
        classification_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        classification_btn.clicked.connect(lambda: self.toggle_category('classification'))
        self.category_buttons['classification'] = classification_btn
        nav_layout.addWidget(classification_btn)
        
        # Create nested step buttons for Classification
        self.classification_steps = [
            "File Selection", "Data Cleaning", "Imputation", "Scaling",
            "Feature Selection", "Dimensionality Reduction", "Classifiers",
            "Data Splitting", "Parameter Tuning", "Results", "Visualization",
            "Interpretability",
        ]
        
        self.classification_step_widget = QWidget()
        classification_step_layout = QVBoxLayout(self.classification_step_widget)
        classification_step_layout.setContentsMargins(1, 5, 1, 5)
        classification_step_layout.setSpacing(2)
        
        for i, step in enumerate(self.classification_steps):
            btn = QPushButton(step)
            btn.setObjectName('NavStepButton')
            btn.setCheckable(True)
            btn.setFixedHeight(34)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.clicked.connect(lambda checked, idx=i: self.switch_to_step(idx + 1))  # +1 because step 0 is welcome page
            self._style_nav_step_button(btn, False)
            self.step_buttons[step] = btn
            self.classification_step_buttons[step] = btn  # Store in classification-specific dictionary
            classification_step_layout.addWidget(btn)
        
        # Initially hide classification steps - they will show when Classification button is clicked
        self.classification_step_widget.setVisible(False)
        self.classification_step_widget.setMaximumHeight(0)  # Take no space when hidden
        nav_layout.addWidget(self.classification_step_widget)
        
        # Regression category
        regression_btn = QPushButton("Regression")
        regression_btn.setObjectName('NavCategoryButton')
        regression_btn.setCheckable(True)
        regression_btn.setFixedHeight(38)
        regression_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        regression_btn.clicked.connect(lambda: self.toggle_category('regression'))
        self.category_buttons['regression'] = regression_btn
        nav_layout.addWidget(regression_btn)
        
        # Create nested step buttons for Regression (after Regression button)
        self.regression_steps = [
            "File Selection", "Data Cleaning", "Imputation", "Scaling",
            "Feature Selection", "Dimensionality Reduction", "Regressors",
            "Data Splitting", "Parameter Tuning", "Results", "Visualization",
            "Interpretability",
        ]
        
        self.regression_step_widget = QWidget()
        regression_step_layout = QVBoxLayout(self.regression_step_widget)
        regression_step_layout.setContentsMargins(1, 5, 1, 5)
        regression_step_layout.setSpacing(2)
        
        for i, step in enumerate(self.regression_steps):
            btn = QPushButton(step)
            btn.setObjectName('NavStepButton')
            btn.setCheckable(True)
            btn.setFixedHeight(34)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.clicked.connect(lambda checked, idx=i: self.switch_to_step(idx + 1))  # +1 because step 0 is welcome page
            self._style_nav_step_button(btn, False)
            self.step_buttons[step] = btn
            self.regression_step_buttons[step] = btn  # Store in regression-specific dictionary
            regression_step_layout.addWidget(btn)
        
        # Initially hide regression steps - they will show when Regression button is clicked
        self.regression_step_widget.setVisible(False)
        self.regression_step_widget.setMaximumHeight(0)  # Take no space when hidden
        nav_layout.addWidget(self.regression_step_widget)
        
        # Nested steps for Survival Analysis
        self.survival_steps = [
            "File Selection", "Data Cleaning", "Imputation", "Scaling",
            "Feature Selection", "Dimensionality Reduction", "Descriptive Analysis", "Survival Models",
            "Data Splitting", "Parameter Tuning", "Results", "Visualization",
            "Interpretability",
        ]
        self.survival_step_widget = QWidget()
        survival_step_layout = QVBoxLayout(self.survival_step_widget)
        survival_step_layout.setContentsMargins(1, 5, 1, 5)
        survival_step_layout.setSpacing(2)
        self.survival_step_buttons = {}
        for i, step in enumerate(self.survival_steps):
            btn = QPushButton(step)
            btn.setObjectName('NavStepButton')
            btn.setCheckable(True)
            btn.setFixedHeight(34)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.clicked.connect(lambda checked, idx=i: self.switch_to_step(idx + 1))
            self._style_nav_step_button(btn, False)
            self.survival_step_buttons[step] = btn
            survival_step_layout.addWidget(btn)
        self.survival_step_widget.setVisible(False)
        self.survival_step_widget.setMaximumHeight(0)

        # Survival Analysis category (steps must appear directly under this button)
        other_plan_btn = QPushButton("Survival Analysis")
        other_plan_btn.setObjectName('NavCategoryButton')
        other_plan_btn.setCheckable(True)
        other_plan_btn.setFixedHeight(38)
        other_plan_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        other_plan_btn.clicked.connect(lambda: self.toggle_category('survival'))
        self.category_buttons['survival'] = other_plan_btn
        nav_layout.addWidget(other_plan_btn)

        nav_layout.addWidget(self.survival_step_widget)

        # Clustering category
        self.clustering_steps = [
            "File Selection", "Data Cleaning", "Imputation", "Scaling",
            "Feature Selection", "Dimensionality Reduction", "Clustering Models",
            "Search Settings", "Results", "Visualization",
        ]
        self.clustering_step_widget = QWidget()
        clustering_step_layout = QVBoxLayout(self.clustering_step_widget)
        clustering_step_layout.setContentsMargins(1, 5, 1, 5)
        clustering_step_layout.setSpacing(2)
        self.clustering_step_buttons = {}
        for i, step in enumerate(self.clustering_steps):
            btn = QPushButton(step)
            btn.setObjectName('NavStepButton')
            btn.setCheckable(True)
            btn.setFixedHeight(34)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.clicked.connect(lambda checked, idx=i: self.switch_to_step(idx + 1))
            self._style_nav_step_button(btn, False)
            self.clustering_step_buttons[step] = btn
            clustering_step_layout.addWidget(btn)
        self.clustering_step_widget.setVisible(False)
        self.clustering_step_widget.setMaximumHeight(0)

        clustering_btn = QPushButton("Clustering")
        clustering_btn.setObjectName('NavCategoryButton')
        clustering_btn.setCheckable(True)
        clustering_btn.setFixedHeight(38)
        clustering_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        clustering_btn.clicked.connect(lambda: self.toggle_category('clustering'))
        self.category_buttons['clustering'] = clustering_btn
        nav_layout.addWidget(clustering_btn)
        nav_layout.addWidget(self.clustering_step_widget)
        
        # No category pre-checked on startup: a pre-checked button here would leave
        # its internal state (steps hidden, no mode switched) out of sync
        # with the button's checked look, so the first click would just toggle
        # it off (a no-op) and require a second click to actually select.
        # Free space stays below the nav buttons (not above them).
        nav_layout.addStretch(1)

        self.sidebar_nav_scroll = QScrollArea()
        self.sidebar_nav_scroll.setObjectName('SidebarScroll')
        self.sidebar_nav_scroll.setWidgetResizable(True)
        self.sidebar_nav_scroll.setFrameShape(QFrame.NoFrame)
        self.sidebar_nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sidebar_nav_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.sidebar_nav_scroll.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.sidebar_nav_scroll.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.sidebar_nav_scroll.setFixedWidth(SIDEBAR_WIDTH)
        self.sidebar_nav_scroll.setWidget(nav_widget)

        left_column = QWidget()
        left_column.setObjectName('LeftNavColumn')
        left_column.setFixedWidth(SIDEBAR_WIDTH)
        left_column.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        left_layout = QVBoxLayout(left_column)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        left_layout.addWidget(self.sidebar_nav_scroll, 1)
        self.sidebar_team_logo = SidebarTeamLogoWidget(left_column)
        left_layout.addWidget(self.sidebar_team_logo, 0)
        content_layout.addWidget(left_column)

    @staticmethod
    def _empty_mode_state(mode: str = 'classification') -> dict:
        """Default snapshot for one pipeline mode (classification or regression)."""
        return {
            'current_step': 1,
            'input_file_path': '',
            'output_base_dir': '',
            'output_dir': '',
            'external_test_file_path': '',
            'label_column_text': '',
            'label_column_items': [],
            'clustering_ground_truth_column_text': '',
            'clustering_ground_truth_column_items': [],
            'record_id_column_text': '',
            'record_id_column_items': [],
            'duration_column_text': '',
            'event_column_text': '',
            'duration_column_items': [],
            'event_column_items': [],
            'survival_event_coding_index': 0,
            'duration_unit': 'auto',
            'eval_horizon_mode': 'auto',
            'eval_times_custom': '',
            'column_combo_text': 'N/A',
            'column_combo_items': [],
            'selected_columns_to_remove': [],
            'auto_save_status_text': '',
            'data_loaded': False,
            'first_checked_path': None,
            'cleaned_file_path': None,
            'final_file_path': None,
            'first_checked_external_path': None,
            'cleaned_file_external_path': None,
            'final_file_external_path': None,
            'cleaning_method': MLPipelineGUI.CLEANING_METHOD_NONE,
            'sample_level_cleaning_method': MLPipelineGUI.CLEANING_METHOD_NONE,
            'cleaning_params': {},
            'cleaning_panel_visible': False,
            'imp_checked': {},
            'imputation_configs': {},
            'scaling_checked': {},
            'scaling_configs': {},
            'feature_checked': {},
            'feature_selection_configs': {},
            'correlation_method_index': 0,
            'correlation_enabled': False,
            'correlation_threshold': 0.99,
            'remove_exact_duplicate_rows': True,
            'row_missing_drop_enabled': False,
            'row_missing_pct': 50.0,
            'col_missing_drop_enabled': False,
            'col_missing_pct': 50.0,
            'classifier_checked': {},
            'classifier_configs': {},
            'regressor_checked': {},
            'regressor_configs': {},
            'survival_checked': {},
            'survival_configs': {},
            'clustering_checked': {},
            'clustering_configs': {},
            'train_pct': 80.0,
            'test_pct': 20.0,
            'train_on_all_data': False,
            'saved_normal_train_pct': 80.0,
            'search_algorithm_choice': SEARCH_METHOD_RANDOM,
            'search_budget_profile': DEFAULT_SEARCH_BUDGET_PROFILE,
            'random_search_n_iter': recommended_random_search_n_iter_for_budget(
                DEFAULT_SEARCH_BUDGET_PROFILE
            ),
            'cpu_percent': DEFAULT_CPU_PERCENT,
            'ram_percent': DEFAULT_RAM_PERCENT,
            'cv_method': default_cv_method_for_mode(mode),
            'cv_splits': recommended_cv_splits_for_search_budget(DEFAULT_SEARCH_BUDGET_PROFILE),
            'bootstrap_ci': False,
            'bootstrap_iterations': DEFAULT_BOOTSTRAP_ITERATIONS,
            'imbalance_mode': IMBALANCE_MODE_AUTO,
            'balance_strategy': BALANCE_STRATEGY_NONE,
            'decision_threshold_mode': DECISION_THRESHOLD_MODE_DEFAULT,
            'decision_threshold_manual': DEFAULT_MANUAL_DECISION_THRESHOLD,
            'task_type_index': 0,
            'results_file_path': '',
            'results_file_display': '',
            'current_file_label': 'Current: No file selected',
            'results_display_mode': None,
        }

    @staticmethod
    def _checkbox_snapshot(checkbox_dict: dict) -> dict:
        return {name: cb.isChecked() for name, cb in checkbox_dict.items()}

    def _apply_checkbox_snapshot(self, checkbox_dict: dict, snapshot: dict, toggle_fn=None):
        for name, cb in checkbox_dict.items():
            want = snapshot.get(name, False)
            if cb.isChecked() == want:
                continue
            cb.blockSignals(True)
            cb.setChecked(want)
            cb.blockSignals(False)
            if toggle_fn is not None:
                toggle_fn(name, want)

    @staticmethod
    def _serialize_cleaning_widgets(config_widgets: dict) -> dict:
        params = {}
        for pname, widget in (config_widgets or {}).items():
            if widget is None:
                continue
            if isinstance(widget, QCheckBox):
                params[pname] = widget.isChecked()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                params[pname] = widget.value()
        return params

    def _apply_cleaning_params_to_widgets(self, params: dict):
        for pname, val in (params or {}).items():
            widget = getattr(self, 'config_widgets', {}).get(pname)
            if widget is None:
                continue
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(val))
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(val)

    def _save_mode_state(self, mode: str):
        """Persist the active UI into the snapshot for classification or regression."""
        if mode not in self._mode_states:
            return

        label_items = []
        if hasattr(self, 'label_column_combo'):
            label_items = [self.label_column_combo.itemText(i) for i in range(self.label_column_combo.count())]

        record_id_items = []
        if hasattr(self, 'record_id_column_combo'):
            record_id_items = [
                self.record_id_column_combo.itemText(i)
                for i in range(self.record_id_column_combo.count())
            ]

        column_items = []
        if hasattr(self, 'column_combo'):
            column_items = [self.column_combo.itemText(i) for i in range(self.column_combo.count())]

        cleaning_method = self._cleaning_combo_canonical()
        cleaning_panel_visible = (
            hasattr(self, 'advanced_config_widget')
            and self.advanced_config_widget.isVisible()
        )

        state = {
            'current_step': self.current_step,
            'input_file_path': self.input_file_path or '',
            'output_base_dir': self._output_base_directory() or '',
            'output_dir': (
                self.output_dir
                or getattr(self, '_last_completed_output_dir', None)
                or ''
            ),
            'external_test_file_path': self.external_test_file_path or '',
            'label_column_text': self.label_column_combo.currentText() if hasattr(self, 'label_column_combo') else '',
            'label_column_items': label_items,
            'clustering_ground_truth_column_text': (
                self.clustering_ground_truth_column_combo.currentText()
                if hasattr(self, 'clustering_ground_truth_column_combo') else ''
            ),
            'clustering_ground_truth_column_items': (
                [
                    self.clustering_ground_truth_column_combo.itemText(i)
                    for i in range(self.clustering_ground_truth_column_combo.count())
                ]
                if hasattr(self, 'clustering_ground_truth_column_combo') else []
            ),
            'record_id_column_text': (
                self.record_id_column_combo.currentText()
                if hasattr(self, 'record_id_column_combo') else ''
            ),
            'record_id_column_items': record_id_items,
            'duration_column_text': (
                self.duration_column_combo.currentText()
                if hasattr(self, 'duration_column_combo') else ''
            ),
            'event_column_text': (
                self.event_column_combo.currentText()
                if hasattr(self, 'event_column_combo') else ''
            ),
            'duration_column_items': (
                [self.duration_column_combo.itemText(i) for i in range(self.duration_column_combo.count())]
                if hasattr(self, 'duration_column_combo') else []
            ),
            'event_column_items': (
                [self.event_column_combo.itemText(i) for i in range(self.event_column_combo.count())]
                if hasattr(self, 'event_column_combo') else []
            ),
            'survival_event_coding_index': (
                self.survival_event_coding_combo.currentIndex()
                if hasattr(self, 'survival_event_coding_combo') else 0
            ),
            'duration_unit': (
                self.duration_unit_combo.currentData()
                if hasattr(self, 'duration_unit_combo')
                and self.duration_unit_combo.currentData() is not None
                else 'auto'
            ),
            'eval_horizon_mode': (
                self.eval_horizon_mode_combo.currentData()
                if hasattr(self, 'eval_horizon_mode_combo')
                and self.eval_horizon_mode_combo.currentData() is not None
                else 'auto'
            ),
            'eval_times_custom': (
                self.eval_horizon_custom_edit.text().strip()
                if hasattr(self, 'eval_horizon_custom_edit') else ''
            ),
            'column_combo_text': self.column_combo.currentText() if hasattr(self, 'column_combo') else 'N/A',
            'column_combo_items': column_items,
            'selected_columns_to_remove': list(getattr(self, 'selected_columns_to_remove', []) or []),
            'auto_save_status_text': (
                self.auto_save_status_label.text() if hasattr(self, 'auto_save_status_label') else ''
            ),
            'data_loaded': bool(getattr(self, 'data_loaded', False)),
            'first_checked_path': self.first_checked_path,
            'cleaned_file_path': self.cleaned_file_path,
            'final_file_path': self.final_file_path,
            'first_checked_external_path': self.first_checked_external_path,
            'cleaned_file_external_path': self.cleaned_file_external_path,
            'final_file_external_path': self.final_file_external_path,
            'cleaning_method': cleaning_method,
            'sample_level_cleaning_method': self._sample_level_combo_canonical(),
            'cleaning_params': self._serialize_cleaning_widgets(getattr(self, 'config_widgets', {})),
            'cleaning_panel_visible': cleaning_panel_visible,
            'imp_checked': self._checkbox_snapshot(getattr(self, 'imp_method_checkboxes', {})),
            'imputation_configs': copy.deepcopy(getattr(self, 'imputation_configs', {})),
            'scaling_checked': self._checkbox_snapshot(getattr(self, 'scaling_method_checkboxes', {})),
            'scaling_configs': copy.deepcopy(getattr(self, 'scaling_configs', {})),
            'feature_checked': self._checkbox_snapshot(getattr(self, 'feature_method_checkboxes', {})),
            'feature_selection_configs': copy.deepcopy(getattr(self, 'feature_selection_configs', {})),
            'correlation_method_index': (
                self.correlation_method_combo.currentIndex()
                if hasattr(self, 'correlation_method_combo') and self.correlation_method_combo is not None
                else 0
            ),
            'correlation_enabled': (
                self.correlation_analysis_checkbox.isChecked()
                if hasattr(self, 'correlation_analysis_checkbox') and self.correlation_analysis_checkbox is not None
                else False
            ),
            'correlation_threshold': (
                self.correlation_threshold_spin.value()
                if hasattr(self, 'correlation_threshold_spin') and self.correlation_threshold_spin is not None
                else 0.99
            ),
            'remove_exact_duplicate_rows': (
                self.remove_exact_duplicate_rows_checkbox.isChecked()
                if hasattr(self, 'remove_exact_duplicate_rows_checkbox')
                and self.remove_exact_duplicate_rows_checkbox is not None
                else True
            ),
            'row_missing_drop_enabled': (
                self.row_missing_drop_checkbox.isChecked()
                if hasattr(self, 'row_missing_drop_checkbox') and self.row_missing_drop_checkbox is not None
                else False
            ),
            'row_missing_pct': (
                self.row_missing_pct_spin.value()
                if hasattr(self, 'row_missing_pct_spin') and self.row_missing_pct_spin is not None
                else 50.0
            ),
            'col_missing_drop_enabled': (
                self.col_missing_drop_checkbox.isChecked()
                if hasattr(self, 'col_missing_drop_checkbox') and self.col_missing_drop_checkbox is not None
                else False
            ),
            'col_missing_pct': (
                self.col_missing_pct_spin.value()
                if hasattr(self, 'col_missing_pct_spin') and self.col_missing_pct_spin is not None
                else 50.0
            ),
            'classifier_checked': self._checkbox_snapshot(getattr(self, 'classifier_checkboxes', {})),
            'classifier_configs': copy.deepcopy(getattr(self, 'classifier_configs', {})),
            'regressor_checked': self._checkbox_snapshot(
                getattr(self.regressors_gui, 'regressor_checkboxes', {}) if hasattr(self, 'regressors_gui') else {}
            ),
            'regressor_configs': copy.deepcopy(getattr(self, 'regressor_configs', {})),
            'survival_checked': self._checkbox_snapshot(
                getattr(self, 'survival_checkboxes', {})
            ),
            'survival_configs': copy.deepcopy(getattr(self, 'survival_configs', {})),
            'clustering_checked': self._checkbox_snapshot(
                getattr(self, 'clustering_checkboxes', {})
            ),
            'clustering_configs': copy.deepcopy(getattr(self, 'clustering_configs', {})),
            'train_pct': self.train_spin.value() if hasattr(self, 'train_spin') else 80.0,
            'test_pct': self.test_spin.value() if hasattr(self, 'test_spin') else 20.0,
            'train_on_all_data': bool(
                getattr(self, 'train_on_all_data_checkbox', None)
                and self.train_on_all_data_checkbox.isChecked()
            ),
            'saved_normal_train_pct': float(
                getattr(self, '_saved_normal_train_pct', DEFAULT_TRAIN_PCT)
            ),
            'search_algorithm_choice': getattr(self, 'search_algorithm_choice', SEARCH_METHOD_RANDOM),
            'search_budget_profile': normalize_search_budget_profile(
                getattr(self, 'search_budget_profile', None)
                or (
                    self.search_budget_combo.currentText()
                    if hasattr(self, 'search_budget_combo') and self.search_budget_combo is not None
                    else DEFAULT_SEARCH_BUDGET_PROFILE
                )
            ),
            'random_search_n_iter': coerce_random_search_n_iter(
                self.random_search_n_iter_spin.value()
                if hasattr(self, 'random_search_n_iter_spin')
                and self.random_search_n_iter_spin is not None
                else getattr(self, 'random_search_n_iter', DEFAULT_RANDOM_SEARCH_N_ITER)
            ),
            'cpu_percent': (
                self.cpu_percent_spin.value()
                if hasattr(self, 'cpu_percent_spin') and self.cpu_percent_spin is not None
                else DEFAULT_CPU_PERCENT
            ),
            'ram_percent': (
                self.ram_percent_spin.value()
                if hasattr(self, 'ram_percent_spin') and self.ram_percent_spin is not None
                else DEFAULT_RAM_PERCENT
            ),
            'cv_method': self.cv_method_combo.currentText() if hasattr(self, 'cv_method_combo') else default_cv_method_for_mode(mode),
            'cv_splits': self.cv_splits_spin.value() if hasattr(self, 'cv_splits_spin') else 5,
            'bootstrap_ci': (
                bool(self.bootstrap_ci_checkbox.isChecked())
                if hasattr(self, 'bootstrap_ci_checkbox') else False
            ),
            'bootstrap_iterations': (
                int(self.bootstrap_iterations_spin.value())
                if hasattr(self, 'bootstrap_iterations_spin') else DEFAULT_BOOTSTRAP_ITERATIONS
            ),
            'imbalance_mode': (
                self.imbalance_mode_combo.currentText()
                if hasattr(self, 'imbalance_mode_combo')
                else IMBALANCE_MODE_AUTO
            ),
            'balance_strategy': (
                self.balance_strategy_combo.currentText()
                if hasattr(self, 'balance_strategy_combo')
                else BALANCE_STRATEGY_NONE
            ),
            'decision_threshold_mode': (
                self.decision_threshold_mode_combo.currentData()
                if hasattr(self, 'decision_threshold_mode_combo')
                and self.decision_threshold_mode_combo.currentData() is not None
                else DECISION_THRESHOLD_MODE_DEFAULT
            ),
            'decision_threshold_manual': (
                float(self.decision_threshold_manual_spin.value())
                if hasattr(self, 'decision_threshold_manual_spin')
                else DEFAULT_MANUAL_DECISION_THRESHOLD
            ),
            'task_type_index': self.task_type_combo.currentIndex() if hasattr(self, 'task_type_combo') else 0,
            'results_file_path': getattr(self, 'results_file_path', None) or '',
            'results_file_display': (
                self.results_file_display.text() if hasattr(self, 'results_file_display') else ''
            ),
            'current_file_label': (
                self.current_file_label.text()
                if hasattr(self, 'current_file_label')
                else 'Current: No file selected'
            ),
            'results_display_mode': (
                getattr(getattr(self, 'results_gui', None), '_results_display_mode', None)
            ),
        }
        self._mode_states[mode] = state

    def _reload_input_dataframe(self, file_path: str):
        """Load main dataset from path without changing the saved mode snapshot."""
        if not file_path or not os.path.exists(file_path):
            self.df = None
            self._sync_data_description_button_enabled()
            return
        try:
            df = DataLoader(file_path, drop_duplicate_content=False)()
            if df is not None:
                self.df = df
                self._loaded_df = df.copy()
                self.data_loaded = True
            else:
                self.df = None
                self.data_loaded = False
        except Exception:
            self.df = None
            self.data_loaded = False
        self._sync_data_description_button_enabled()

    def _reload_external_dataframe(self, file_path: str):
        if not file_path or not os.path.exists(file_path):
            self.external_df = None
            return
        try:
            df = DataLoader(
                file_path,
                protected_columns=self.get_protected_columns_for_cleaning(),
            )()
            self.external_df = df if df is not None else None
            self._loaded_external_df = df.copy() if df is not None else None
        except Exception:
            self.external_df = None

    def _restore_file_selection_ui(self, state: dict):
        """Apply file-path and column UI from a mode snapshot."""
        self.input_file_path = state.get('input_file_path', '') or ''
        saved_base = state.get('output_base_dir', '') or ''
        saved_out = state.get('output_dir', '') or ''
        if saved_base:
            self.output_base_dir = (
                self._unwrap_timestamp_run_directory(saved_base) or saved_base
            )
        elif saved_out and not self._is_timestamp_run_directory(saved_out):
            self.output_base_dir = saved_out
        elif saved_out and self._is_timestamp_run_directory(saved_out):
            self.output_base_dir = self._unwrap_timestamp_run_directory(saved_out)
        else:
            self.output_base_dir = ''

        # Never reactivate a previous dated run folder as the active write target.
        # Otherwise cancel/progress helpers would os.makedirs that path and resurrect
        # stale YYYY-MM-DD_HH-MM-SS names; Start Procedure would then create a second
        # folder with the real current timestamp.
        # Keep an existing previous run only for Results browsing.
        last_run = ''
        if (
            saved_out
            and self._is_timestamp_run_directory(saved_out)
            and os.path.isdir(saved_out)
        ):
            last_run = saved_out

        # While a procedure is running, keep the live dated run folder so Progress
        # can keep reading search_progress.json after left-panel task switches.
        live_session = ''
        if getattr(self, '_procedure_running', False):
            live_session = (
                getattr(self, '_run_output_session_dir', None)
                or getattr(self, 'output_dir', None)
                or ''
            ).strip()
            if live_session and not os.path.isdir(live_session):
                live_session = ''

        if live_session:
            self._run_output_session_dir = live_session
            self._last_completed_output_dir = live_session
            if getattr(self, '_procedure_running_mode', None) == getattr(
                self, 'current_mode', None,
            ):
                self.output_dir = live_session
            else:
                self.output_dir = ''
                self._reset_run_intermediate_paths()
        else:
            self._last_completed_output_dir = last_run
            self.output_dir = ''
            self._run_output_session_dir = None
            self._reset_run_intermediate_paths()

        self.external_test_file_path = state.get('external_test_file_path', '') or ''

        if hasattr(self, 'file_path_edit'):
            self.file_path_edit.setText(self.input_file_path)
            if not self.input_file_path:
                self.file_path_edit.setPlaceholderText('Select .xlsx or .csv file')
        if hasattr(self, 'out_dir_edit'):
            self._sync_output_base_dir_display()
        if hasattr(self, 'external_test_edit'):
            self.external_test_edit.setText(self.external_test_file_path)
            if not self.external_test_file_path:
                self.external_test_edit.setPlaceholderText(
                    'Optional: Select external test data file (.csv/.xlsx)'
                )

        # Intermediate pipeline files belong to a prior run; do not revive those paths.
        self.data_loaded = bool(state.get('data_loaded', False))

        if self.input_file_path:
            self._reload_input_dataframe(self.input_file_path)
        else:
            self.df = None
            self.data_loaded = False
            self._sync_data_description_button_enabled()

        if hasattr(self, 'label_column_combo'):
            self.label_column_combo.blockSignals(True)
            self.label_column_combo.clear()
            items = state.get('label_column_items') or []
            if not items and self.df is not None and not self.df.empty:
                items = list(self.df.columns)
            if items:
                self.label_column_combo.addItems(items)
            label_text = state.get('label_column_text', '')
            if label_text:
                self.label_column_combo.setEditText(label_text)
            else:
                self.label_column_combo.setEditText('')
                self.label_column_combo.setCurrentIndex(-1)
            self.label_column_combo.blockSignals(False)
            self._update_data_imbalance_status()
            self._update_binary_label_encoding_status()

        if hasattr(self, 'clustering_ground_truth_column_combo'):
            self.clustering_ground_truth_column_combo.blockSignals(True)
            self.clustering_ground_truth_column_combo.clear()
            gt_items = state.get('clustering_ground_truth_column_items') or []
            if not gt_items and self.df is not None and not self.df.empty:
                gt_items = [CLUSTERING_BENCHMARK_NONE_OPTION, *list(self.df.columns)]
            elif CLUSTERING_BENCHMARK_NONE_OPTION not in gt_items:
                gt_items = [CLUSTERING_BENCHMARK_NONE_OPTION, *gt_items]
            if gt_items:
                self.clustering_ground_truth_column_combo.addItems(gt_items)
            gt_text = state.get('clustering_ground_truth_column_text', '')
            if gt_text:
                self.clustering_ground_truth_column_combo.setEditText(gt_text)
            else:
                self.clustering_ground_truth_column_combo.setCurrentText(
                    CLUSTERING_BENCHMARK_NONE_OPTION,
                )
            self.clustering_ground_truth_column_combo.blockSignals(False)

        if hasattr(self, 'record_id_column_combo'):
            self.record_id_column_combo.blockSignals(True)
            self.record_id_column_combo.clear()
            rid_items = state.get('record_id_column_items') or []
            if not rid_items and self.df is not None and not self.df.empty:
                rid_items = list(self.df.columns)
            if NO_ID_COLUMN_OPTION not in rid_items:
                rid_items = [NO_ID_COLUMN_OPTION, *rid_items]
            if rid_items:
                self.record_id_column_combo.addItems(rid_items)
            rid_text = state.get('record_id_column_text', '')
            if rid_text:
                self.record_id_column_combo.setEditText(rid_text)
            else:
                self.record_id_column_combo.setEditText('')
                self.record_id_column_combo.setCurrentIndex(-1)
            self.record_id_column_combo.blockSignals(False)
            self._mirror_record_id_items_to_survival()

        if hasattr(self, 'duration_column_combo'):
            self.duration_column_combo.blockSignals(True)
            self.duration_column_combo.clear()
            dur_items = state.get('duration_column_items') or []
            if not dur_items and self.df is not None and not self.df.empty:
                dur_items = list(self.df.columns)
            if dur_items:
                self.duration_column_combo.addItems(dur_items)
            dur_text = state.get('duration_column_text', '')
            if dur_text:
                self.duration_column_combo.setEditText(dur_text)
            else:
                self.duration_column_combo.setEditText('')
            self.duration_column_combo.blockSignals(False)

        if hasattr(self, 'event_column_combo'):
            self.event_column_combo.blockSignals(True)
            self.event_column_combo.clear()
            evt_items = state.get('event_column_items') or []
            if not evt_items and self.df is not None and not self.df.empty:
                evt_items = list(self.df.columns)
            if evt_items:
                self.event_column_combo.addItems(evt_items)
            evt_text = state.get('event_column_text', '')
            if evt_text:
                self.event_column_combo.setEditText(evt_text)
            else:
                self.event_column_combo.setEditText('')
            self.event_column_combo.blockSignals(False)

        if hasattr(self, 'survival_event_coding_combo'):
            coding_index = int(state.get('survival_event_coding_index', 0) or 0)
            coding_index = max(0, min(coding_index, self.survival_event_coding_combo.count() - 1))
            self.survival_event_coding_combo.blockSignals(True)
            self.survival_event_coding_combo.setCurrentIndex(coding_index)
            self.survival_event_coding_combo.blockSignals(False)

        if hasattr(self, 'duration_unit_combo'):
            unit = state.get('duration_unit', 'auto') or 'auto'
            idx = self.duration_unit_combo.findData(unit)
            self.duration_unit_combo.blockSignals(True)
            self.duration_unit_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.duration_unit_combo.blockSignals(False)
            self._refresh_duration_unit_hint()

        if hasattr(self, 'eval_horizon_mode_combo'):
            mode = state.get('eval_horizon_mode', 'auto') or 'auto'
            idx = self.eval_horizon_mode_combo.findData(mode)
            self.eval_horizon_mode_combo.blockSignals(True)
            self.eval_horizon_mode_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.eval_horizon_mode_combo.blockSignals(False)
        if hasattr(self, 'eval_horizon_custom_edit'):
            self.eval_horizon_custom_edit.setText(state.get('eval_times_custom', '') or '')
        self._on_eval_horizon_mode_changed()

        if hasattr(self, 'decision_threshold_mode_combo'):
            thr_mode = normalize_decision_threshold_mode(
                state.get('decision_threshold_mode', DECISION_THRESHOLD_MODE_DEFAULT)
            )
            thr_idx = self.decision_threshold_mode_combo.findData(thr_mode)
            self.decision_threshold_mode_combo.blockSignals(True)
            self.decision_threshold_mode_combo.setCurrentIndex(thr_idx if thr_idx >= 0 else 0)
            self.decision_threshold_mode_combo.blockSignals(False)
        if hasattr(self, 'decision_threshold_manual_spin'):
            manual_p = parse_manual_decision_threshold(
                state.get('decision_threshold_manual', DEFAULT_MANUAL_DECISION_THRESHOLD)
            )
            if manual_p is None:
                manual_p = DEFAULT_MANUAL_DECISION_THRESHOLD
            self.decision_threshold_manual_spin.blockSignals(True)
            self.decision_threshold_manual_spin.setValue(float(manual_p))
            self.decision_threshold_manual_spin.blockSignals(False)
        self._sync_decision_threshold_manual_enabled()

        self._update_file_selection_for_mode()
        self._update_survival_event_coding_status()

        if hasattr(self, 'column_combo'):
            self.column_combo.blockSignals(True)
            self.column_combo.clear()
            col_items = self._removal_candidate_columns()
            if col_items:
                self.column_combo.addItems(col_items)
            combo_text = state.get('column_combo_text', 'N/A')
            if combo_text and self.column_combo.findText(combo_text) >= 0:
                self.column_combo.setCurrentText(combo_text)
            elif self.column_combo.count():
                self.column_combo.setCurrentIndex(0)
            self.column_combo.blockSignals(False)

        self.selected_columns_to_remove = list(state.get('selected_columns_to_remove') or [])
        if hasattr(self, 'selected_columns_list'):
            self.selected_columns_list.clear()
            for col in self.selected_columns_to_remove:
                self.selected_columns_list.addItem(col)

        if self.external_test_file_path:
            self._reload_external_dataframe(self.external_test_file_path)
        else:
            self.external_df = None

        if hasattr(self, 'auto_save_status_label'):
            status = state.get('auto_save_status_text', '')
            self.auto_save_status_label.setText(status)
            if not status:
                self.auto_save_status_label.clear()

        self._refresh_feature_selection_dataset_hint()

    def _restore_cleaning_ui(self, state: dict):
        if not hasattr(self, 'clean_combo'):
            return
        method = state.get('cleaning_method', self.CLEANING_METHOD_NONE)
        self.clean_combo.blockSignals(True)
        if not self._set_cleaning_combo_index(method):
            self.clean_combo.setCurrentIndex(0)
        self.clean_combo.blockSignals(False)

        if hasattr(self, 'sample_level_clean_combo'):
            sample_method = state.get('sample_level_cleaning_method', self.CLEANING_METHOD_NONE)
            self.sample_level_clean_combo.blockSignals(True)
            if not self._set_sample_level_combo_index(sample_method):
                self.sample_level_clean_combo.setCurrentIndex(0)
            self.sample_level_clean_combo.blockSignals(False)

        self._sync_cleaning_cards_from_combo()
        self._update_cleaning_advanced_controls_enabled()

        if hasattr(self, 'advanced_config_widget'):
            self.advanced_config_widget.setVisible(False)
        if hasattr(self, 'clean_btn'):
            self.clean_btn.setText('More Configs...')

        params = state.get('cleaning_params') or {}
        self.cleaning_params = dict(params)
        if params and hasattr(self, 'config_form'):
            while self.config_form.rowCount():
                self.config_form.removeRow(0)
            self.config_widgets = {}
            self.show_method_config(None)
            self._apply_cleaning_params_to_widgets(params)
            if hasattr(self, 'advanced_config_widget'):
                self.advanced_config_widget.setVisible(state.get('cleaning_panel_visible', False))
                if hasattr(self, 'clean_btn'):
                    self.clean_btn.setText(
                        'Less Configs...' if state.get('cleaning_panel_visible') else 'More Configs...'
                    )
        else:
            self.config_widgets = {}
            if hasattr(self, 'config_form'):
                while self.config_form.rowCount():
                    self.config_form.removeRow(0)

    def _restore_step_checkboxes_ui(self, state: dict):
        """Restore imputation, scaling, feature selection, and model steps."""
        self._hide_config_panels(getattr(self, 'imp_method_config_widgets', {}))
        self._hide_config_panels(getattr(self, 'scaling_method_config_widgets', {}))
        self._hide_config_panels(getattr(self, 'feature_method_config_widgets', {}))
        self._hide_config_panels(getattr(self, 'classifier_config_widgets', {}))
        if hasattr(self, 'regressors_gui'):
            self._hide_config_panels(self.regressors_gui.regressor_config_widgets)
        self._reset_config_buttons(getattr(self, 'imp_method_config_buttons', {}))
        self._reset_config_buttons(getattr(self, 'scaling_method_config_buttons', {}))
        self._reset_config_buttons(getattr(self, 'feature_method_config_buttons', {}))
        self._reset_config_buttons(getattr(self, 'classifier_config_buttons', {}))
        if hasattr(self, 'regressors_gui'):
            self._reset_config_buttons(self.regressors_gui.regressor_config_buttons)

        self.imputation_configs = copy.deepcopy(state.get('imputation_configs') or {})
        self._apply_checkbox_snapshot(
            getattr(self, 'imp_method_checkboxes', {}),
            state.get('imp_checked') or {},
            self.imputation_gui.toggle_imp_method_visibility if hasattr(self, 'imputation_gui') else None,
        )
        self.refresh_selected_configuration()

        self.scaling_configs = copy.deepcopy(state.get('scaling_configs') or {})
        self._apply_checkbox_snapshot(
            getattr(self, 'scaling_method_checkboxes', {}),
            state.get('scaling_checked') or {},
            self.scaling_gui.toggle_scaling_method_visibility if hasattr(self, 'scaling_gui') else None,
        )

        self.feature_selection_configs = copy.deepcopy(state.get('feature_selection_configs') or {})
        if hasattr(self, 'feature_selection_gui'):
            self.feature_selection_gui.sync_inline_param_widgets_from_configs()
        self._apply_checkbox_snapshot(
            getattr(self, 'feature_method_checkboxes', {}),
            state.get('feature_checked') or {},
            self.feature_selection_gui.toggle_feature_method_visibility
            if hasattr(self, 'feature_selection_gui') else None,
        )

        if hasattr(self, 'correlation_analysis_checkbox') and self.correlation_analysis_checkbox is not None:
            self.correlation_analysis_checkbox.blockSignals(True)
            self.correlation_analysis_checkbox.setChecked(bool(state.get('correlation_enabled', False)))
            self.correlation_analysis_checkbox.blockSignals(False)
            self._toggle_correlation_controls_enabled(
                self.correlation_analysis_checkbox.isChecked()
            )
        if (
            hasattr(self, 'remove_exact_duplicate_rows_checkbox')
            and self.remove_exact_duplicate_rows_checkbox is not None
        ):
            self.remove_exact_duplicate_rows_checkbox.blockSignals(True)
            self.remove_exact_duplicate_rows_checkbox.setChecked(
                bool(state.get('remove_exact_duplicate_rows', True))
            )
            self.remove_exact_duplicate_rows_checkbox.blockSignals(False)
        if hasattr(self, 'correlation_method_combo') and self.correlation_method_combo is not None:
            self.correlation_method_combo.blockSignals(True)
            cidx = state.get('correlation_method_index', 0)
            if 0 <= cidx < self.correlation_method_combo.count():
                self.correlation_method_combo.setCurrentIndex(cidx)
            self.correlation_method_combo.blockSignals(False)
        if hasattr(self, 'correlation_threshold_spin') and self.correlation_threshold_spin is not None:
            self.correlation_threshold_spin.blockSignals(True)
            self.correlation_threshold_spin.setValue(float(state.get('correlation_threshold', 0.99)))
            self.correlation_threshold_spin.blockSignals(False)

        if hasattr(self, 'row_missing_drop_checkbox') and self.row_missing_drop_checkbox is not None:
            self.row_missing_drop_checkbox.blockSignals(True)
            self.row_missing_drop_checkbox.setChecked(bool(state.get('row_missing_drop_enabled', False)))
            self.row_missing_drop_checkbox.blockSignals(False)
            self._toggle_row_missing_drop_enabled(self.row_missing_drop_checkbox.isChecked())
        if hasattr(self, 'row_missing_pct_spin') and self.row_missing_pct_spin is not None:
            self.row_missing_pct_spin.blockSignals(True)
            self.row_missing_pct_spin.setValue(float(state.get('row_missing_pct', 50.0)))
            self.row_missing_pct_spin.blockSignals(False)
        if hasattr(self, 'col_missing_drop_checkbox') and self.col_missing_drop_checkbox is not None:
            self.col_missing_drop_checkbox.blockSignals(True)
            self.col_missing_drop_checkbox.setChecked(bool(state.get('col_missing_drop_enabled', False)))
            self.col_missing_drop_checkbox.blockSignals(False)
            self._toggle_col_missing_drop_enabled(self.col_missing_drop_checkbox.isChecked())
        if hasattr(self, 'col_missing_pct_spin') and self.col_missing_pct_spin is not None:
            self.col_missing_pct_spin.blockSignals(True)
            self.col_missing_pct_spin.setValue(float(state.get('col_missing_pct', 50.0)))
            self.col_missing_pct_spin.blockSignals(False)

        self.classifier_configs = copy.deepcopy(state.get('classifier_configs') or {})
        self._apply_checkbox_snapshot(
            getattr(self, 'classifier_checkboxes', {}),
            state.get('classifier_checked') or {},
            self.toggle_classifier_method_visibility,
        )

        self.regressor_configs = copy.deepcopy(state.get('regressor_configs') or {})
        if hasattr(self, 'regressors_gui'):
            self._apply_checkbox_snapshot(
                self.regressors_gui.regressor_checkboxes,
                state.get('regressor_checked') or {},
                self.regressors_gui.toggle_regressor_method_visibility,
            )

        self.survival_configs = copy.deepcopy(state.get('survival_configs') or {})
        if hasattr(self, 'survival_gui'):
            self._apply_checkbox_snapshot(
                getattr(self, 'survival_checkboxes', {}),
                state.get('survival_checked') or {},
                self.survival_gui.toggle_survival_method_visibility,
            )

        self.clustering_configs = copy.deepcopy(state.get('clustering_configs') or {})
        if hasattr(self, 'clustering_gui'):
            self._apply_checkbox_snapshot(
                getattr(self, 'clustering_checkboxes', {}),
                state.get('clustering_checked') or {},
                self.clustering_gui.toggle_clustering_method_visibility,
            )

    def _load_mode_state(self, mode: str):
        """Restore UI from the snapshot for classification or regression."""
        if mode not in self._mode_states:
            return

        self._restoring_mode_state = True
        try:
            state = copy.deepcopy(self._mode_states[mode])
            self._restore_file_selection_ui(state)
            self._restore_cleaning_ui(state)
            self._restore_step_checkboxes_ui(state)

            if hasattr(self, 'train_on_all_data_checkbox'):
                self.train_on_all_data_checkbox.blockSignals(True)
                self.train_on_all_data_checkbox.setChecked(
                    bool(state.get('train_on_all_data', False))
                )
                self.train_on_all_data_checkbox.blockSignals(False)
            self._saved_normal_train_pct = float(
                state.get('saved_normal_train_pct', DEFAULT_TRAIN_PCT)
            )
            if hasattr(self, 'train_spin'):
                self.train_spin.setValue(float(state.get('train_pct', 80)))
            if hasattr(self, 'test_spin'):
                self.test_spin.setValue(float(state.get('test_pct', 20)))
            self._update_data_splitting_for_mode()

            choice = normalize_search_method(state.get('search_algorithm_choice', SEARCH_METHOD_RANDOM))
            self.search_algorithm_choice = choice
            if hasattr(self, 'grid_radio') and hasattr(self, 'random_radio'):
                self.grid_radio.blockSignals(True)
                self.random_radio.blockSignals(True)
                self.grid_radio.setChecked(choice == SEARCH_METHOD_GRID)
                self.random_radio.setChecked(choice != SEARCH_METHOD_GRID)
                self.grid_radio.blockSignals(False)
                self.random_radio.blockSignals(False)
            if hasattr(self, 'hyperparameter_tuning_gui'):
                self.hyperparameter_tuning_gui._update_search_algorithm_choice()
                self.hyperparameter_tuning_gui.set_resource_percentages(
                    state.get('cpu_percent', DEFAULT_CPU_PERCENT),
                    state.get('ram_percent', DEFAULT_RAM_PERCENT),
                )
            if hasattr(self, 'cv_method_combo'):
                cv_text = normalize_cv_method(
                    state.get('cv_method', default_cv_method_for_mode(mode))
                )
                if self.cv_method_combo.findText(cv_text) >= 0:
                    self.cv_method_combo.setCurrentText(cv_text)
            restored_budget_profile = normalize_search_budget_profile(
                state.get('search_budget_profile', DEFAULT_SEARCH_BUDGET_PROFILE)
            )
            if hasattr(self, 'cv_splits_spin'):
                self.cv_splits_spin.setValue(int(state.get(
                    'cv_splits', recommended_cv_splits_for_search_budget(restored_budget_profile)
                )))
            if hasattr(self, 'hyperparameter_tuning_gui'):
                self.hyperparameter_tuning_gui.set_search_budget_profile(
                    restored_budget_profile,
                    apply_cv_splits=False,
                )
                self.hyperparameter_tuning_gui.set_random_search_n_iter(
                    state.get(
                        'random_search_n_iter',
                        recommended_random_search_n_iter_for_budget(restored_budget_profile),
                    ),
                )
            elif hasattr(self, 'search_budget_combo') and self.search_budget_combo is not None:
                budget = normalize_search_budget_profile(
                    state.get('search_budget_profile', DEFAULT_SEARCH_BUDGET_PROFILE)
                )
                self.search_budget_profile = budget
                self.search_budget_combo.blockSignals(True)
                if self.search_budget_combo.findText(budget) >= 0:
                    self.search_budget_combo.setCurrentText(budget)
                self.search_budget_combo.blockSignals(False)
            if hasattr(self, 'random_search_n_iter_spin') and not hasattr(self, 'hyperparameter_tuning_gui'):
                self.random_search_n_iter_spin.setValue(
                    coerce_random_search_n_iter(
                        state.get('random_search_n_iter', DEFAULT_RANDOM_SEARCH_N_ITER)
                    )
                )
            if hasattr(self, 'bootstrap_ci_checkbox'):
                self.bootstrap_ci_checkbox.setChecked(bool(state.get('bootstrap_ci', False)))
            if hasattr(self, 'bootstrap_iterations_spin'):
                self.bootstrap_iterations_spin.setValue(
                    int(state.get('bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS)
                        or DEFAULT_BOOTSTRAP_ITERATIONS),
                )
                self.bootstrap_iterations_spin.setEnabled(
                    bool(getattr(self, 'bootstrap_ci_checkbox', None)
                         and self.bootstrap_ci_checkbox.isChecked()),
                )
            if hasattr(self, 'imbalance_mode_combo'):
                imb_text = state.get('imbalance_mode', IMBALANCE_MODE_AUTO)
                if self.imbalance_mode_combo.findText(imb_text) >= 0:
                    self.imbalance_mode_combo.setCurrentText(imb_text)
            if hasattr(self, 'balance_strategy_combo'):
                strategy_text = state.get('balance_strategy', BALANCE_STRATEGY_NONE)
                if self.balance_strategy_combo.findText(strategy_text) >= 0:
                    self.balance_strategy_combo.setCurrentText(strategy_text)

            if hasattr(self, 'task_type_combo'):
                tidx = int(state.get('task_type_index', 0))
                if 0 <= tidx < self.task_type_combo.count():
                    self.task_type_combo.setCurrentIndex(tidx)

            step = int(state.get('current_step', 1))
            if step < 1:
                step = 1
            # Restore Results paths before switching steps so Results can redraw.
            if hasattr(self, 'results_gui'):
                self.results_gui.restore_results_file_state(state)
            self.switch_to_step(step)

            if mode == 'classification' and hasattr(self, 'task_type_combo'):
                self._on_task_type_changed(self.task_type_combo.currentText())
        finally:
            self._restoring_mode_state = False

    def _set_category_step_panel_visible(self, panel_widget, visible: bool):
        """Show or hide a nested step list under a category button."""
        if panel_widget is None:
            return
        panel_widget.setVisible(visible)
        if visible:
            panel_widget.setMaximumHeight(16777215)
            panel_widget.setMinimumHeight(0)
        else:
            panel_widget.setMaximumHeight(0)
        # Recalculate scroll content height after expand/collapse.
        scroll = getattr(self, 'sidebar_nav_scroll', None)
        if scroll is not None:
            content = scroll.widget()
            if content is not None:
                content.updateGeometry()
                scroll.updateGeometry()

    def _switch_pipeline_mode(self, new_mode: str):
        """Save the outgoing mode and load the incoming pipeline mode state.

        Mode-dependent widget refreshes (scaling / FS / HT / cleaning) run once in
        ``_update_file_selection_for_mode`` via ``_update_task_type_visibility``.
        """
        if new_mode not in ('classification', 'regression', 'survival', 'clustering'):
            return
        old_mode = getattr(self, 'current_mode', 'classification')
        if old_mode == new_mode:
            return
        self._save_mode_state(old_mode)
        self.current_mode = new_mode
        self._load_mode_state(new_mode)
        # Keep live combination status visible after task switches during a run.
        if (
            getattr(self, '_procedure_running', False)
            and hasattr(self, 'hyperparameter_tuning_gui')
        ):
            self._update_search_progress_display()
            self.hyperparameter_tuning_gui.refresh_procedure_cross_task_notice()

    def _pipeline_display_id(self, data, mode=None):
        """Abbreviated pipeline label for Results performance tables."""
        current_mode = mode or getattr(self, 'current_mode', 'classification')
        return format_results_pipeline_header(data, current_mode)

    def _performance_model_param_name(self, mode=None):
        mode = mode or getattr(self, 'current_mode', 'classification')
        return {
            'regression': 'Regressor',
            'survival': 'Survival Model',
            'clustering': 'Clustering Model',
        }.get(mode, 'Classifier')

    def _performance_config_display(self, param_name, value, mode=None):
        """Abbreviated config cell text for Performance Summary table."""
        return format_configuration_param_display(
            param_name, value, mode or getattr(self, 'current_mode', 'classification'),
        )

    def _pipeline_stem_from_data(self, data, mode=None):
        """Filesystem-safe abbreviated stem for pipeline matching."""
        current_mode = mode or getattr(self, 'current_mode', 'classification')
        return safe_pipeline_filename_stem(prepare_pipeline_row_data(data), current_mode)

    def _format_pipeline_xtick_label(self, label) -> str:
        """Show abbreviated pipeline names on multiple lines."""
        text = str(label).strip()
        if not text:
            return ''
        if ' | ' in text:
            return '\n'.join(part.strip() for part in text.split(' | ') if part.strip())
        return '\n'.join(part.strip() for part in text.split('_') if part.strip())

    def _set_pipeline_xticklabels(self, ax, pipeline_ids) -> None:
        ax.set_xticklabels(
            [self._format_pipeline_xtick_label(pid) for pid in pipeline_ids],
            rotation=0, ha='center', fontsize=6,
        )

    def _combo_pipeline_stem(self, combo) -> str:
        if combo is None:
            return ''
        data = combo.currentData()
        if data is not None and str(data).strip():
            return str(data).strip()
        return (combo.currentText() or '').strip()

    def _make_pipeline_list_item(self, display_text: str, stem: str) -> QListWidgetItem:
        item = QListWidgetItem(display_text)
        item.setData(Qt.UserRole, stem)
        return item

    def _list_item_pipeline_stem(self, item) -> str:
        if item is None:
            return ''
        data = item.data(Qt.UserRole)
        if data is not None and str(data).strip():
            return str(data).strip()
        return (item.text() or '').strip()

    def _sync_selected_combinations_from_list(self) -> None:
        stems = []
        if hasattr(self, 'selected_combinations_list'):
            for i in range(self.selected_combinations_list.count()):
                stem = self._list_item_pipeline_stem(self.selected_combinations_list.item(i))
                if stem:
                    stems.append(stem)
        self.selected_combinations = stems

    def _pipeline_matches_selection(self, pipeline_id, data, selected_ids) -> bool:
        if not selected_ids:
            return False
        selected = {str(item).strip() for item in selected_ids if item}
        pid = (pipeline_id or '').strip()
        if pid and pid in selected:
            return True
        if data:
            display = self._pipeline_display_id(data)
            if display in selected:
                return True
            mode = normalize_results_mode(getattr(self, 'current_mode', 'classification'))
            for candidate in pipeline_pkl_candidate_stems(prepare_pipeline_row_data(data), mode):
                if candidate in selected:
                    return True
        return False

    def _cleaning_combo_canonical(self):
        """Canonical Feature-Level cleaning method from the hidden combo (or None)."""
        if not hasattr(self, 'clean_combo'):
            return self.CLEANING_METHOD_NONE
        return gui_combo_canonical_value(self.clean_combo) or self.CLEANING_METHOD_NONE

    def _sample_level_combo_canonical(self):
        """Canonical Sample-Level cleaning method from its hidden combo (or None).

        Independent of _cleaning_combo_canonical(): Feature-Level and
        Sample-Level methods are not mutually exclusive, so each section
        tracks its own selection.
        """
        if not hasattr(self, 'sample_level_clean_combo'):
            return self.CLEANING_METHOD_NONE
        return gui_combo_canonical_value(self.sample_level_clean_combo) or self.CLEANING_METHOD_NONE

    def _is_outlier_cleaning_method(self, method=None) -> bool:
        """True when an outlier detector is selected (not None / skip)."""
        method = method if method is not None else self._cleaning_combo_canonical()
        return bool(method) and method != self.CLEANING_METHOD_NONE

    def _is_feature_level_cleaning_method(self, method=None) -> bool:
        method = method if method is not None else self._cleaning_combo_canonical()
        return method in self.FEATURE_LEVEL_CLEANING_METHODS

    def _is_sample_level_cleaning_method(self, method=None) -> bool:
        method = method if method is not None else self._sample_level_combo_canonical()
        return method in self.SAMPLE_LEVEL_CLEANING_METHODS

    def _combined_cleaning_method_label(self) -> str:
        """Single display/report label combining both independent selections;
        mirrors data_clean.py's own combinator so the label shown here always
        matches what a run would actually report."""
        feature = self._cleaning_combo_canonical()
        sample = self._sample_level_combo_canonical()
        has_feature = feature != self.CLEANING_METHOD_NONE
        has_sample = sample != self.CLEANING_METHOD_NONE
        if has_feature and has_sample:
            return f'{feature} + {sample}'
        if has_feature:
            return feature
        if has_sample:
            return sample
        return self.CLEANING_METHOD_NONE

    def _collect_cleaning_kwargs(self, method=None) -> dict:
        """Parameters for run_data_cleaning from More Configs (Feature-Level
        methods only) plus the independently-selected Sample-Level method, if
        any; both can be active in the same cleaning run."""
        method = method if method is not None else self._cleaning_combo_canonical()
        if self._is_feature_level_cleaning_method(method):
            if getattr(self, 'config_widgets', None):
                params = self._serialize_cleaning_widgets(self.config_widgets)
            else:
                params = dict(getattr(self, 'cleaning_params', None) or {})
            if not params:
                params = dict(self.CLEANING_DEFAULT_PARAMS.get(method, {}))
        elif self._is_sample_level_cleaning_method(method):
            # Sample-level: backend auto-selects from SAMPLE_LEVEL_CLEANING_PARAM_GRIDS
            # (same idea as feature-selection search grids; no user eps/nu/contamination).
            params = {}
        else:
            params = {}
        sample_level_method = self._sample_level_combo_canonical()
        if (
            sample_level_method != self.CLEANING_METHOD_NONE
            and sample_level_method != method
        ):
            params = {**params, 'sample_level_method': sample_level_method}
        return params

    def _set_cleaning_combo_index(self, method):
        """Select a cleaning method in the hidden combo by canonical name."""
        if not hasattr(self, 'clean_combo'):
            return False
        for idx in range(self.clean_combo.count()):
            data = self.clean_combo.itemData(idx)
            canonical = (
                str(data).strip()
                if data is not None and str(data).strip()
                else self.clean_combo.itemText(idx)
            )
            if canonical == method:
                self.clean_combo.setCurrentIndex(idx)
                return True
        return False

    def _set_sample_level_combo_index(self, method):
        """Select a cleaning method in the hidden sample-level combo by canonical name."""
        if not hasattr(self, 'sample_level_clean_combo'):
            return False
        for idx in range(self.sample_level_clean_combo.count()):
            data = self.sample_level_clean_combo.itemData(idx)
            canonical = (
                str(data).strip()
                if data is not None and str(data).strip()
                else self.sample_level_clean_combo.itemText(idx)
            )
            if canonical == method:
                self.sample_level_clean_combo.setCurrentIndex(idx)
                return True
        return False

    def _cleaning_methods_for_mode(self, mode=None):
        """Cleaning methods available for the active pipeline mode."""
        mode = mode or getattr(self, 'current_mode', 'classification')
        if mode == 'clustering':
            return list(self.CLUSTERING_CLEANING_METHODS)
        return list(self.ALL_CLEANING_METHODS)

    def _update_cleaning_combo_for_mode(self):
        """Cleaning methods available for the active mode (same set for every mode)."""
        if not hasattr(self, 'clean_combo'):
            return
        allowed = self._cleaning_methods_for_mode()
        allowed_set = set(allowed)

        feature_allowed = [self.CLEANING_METHOD_NONE] + [
            m for m in self.FEATURE_LEVEL_CLEANING_METHODS if m in allowed_set
        ]
        current_feature = self._cleaning_combo_canonical()
        if current_feature not in feature_allowed:
            current_feature = self.CLEANING_METHOD_NONE
        populate_gui_method_combo(
            self.clean_combo,
            feature_allowed,
            'cleaning',
            preferred=current_feature,
        )

        has_sample_level_methods = any(m in allowed_set for m in self.SAMPLE_LEVEL_CLEANING_METHODS)
        if hasattr(self, 'sample_level_clean_combo'):
            sample_allowed = [self.CLEANING_METHOD_NONE] + [
                m for m in self.SAMPLE_LEVEL_CLEANING_METHODS if m in allowed_set
            ]
            current_sample = self._sample_level_combo_canonical()
            if current_sample not in sample_allowed:
                current_sample = self.CLEANING_METHOD_NONE
            populate_gui_method_combo(
                self.sample_level_clean_combo,
                sample_allowed,
                'cleaning',
                preferred=current_sample,
            )
        sample_section = getattr(self, 'cleaning_section_widgets', {}).get('Sample-Level Methods')
        if sample_section is not None:
            sample_section.setVisible(has_sample_level_methods)

        self._sync_cleaning_cards_from_combo()
        for method, card in getattr(self, 'cleaning_method_row_widgets', {}).items():
            card.setVisible(method in allowed_set)

        if hasattr(self, 'update_advanced_config_on_method_change'):
            self.update_advanced_config_on_method_change()
        self._update_cleaning_advanced_controls_enabled()
        self._on_cleaning_method_changed_for_summary()

    def _notify_guis_for_mode_change(self, *gui_attr_names: str) -> None:
        """Call update_for_mode() only on child panels that implement it."""
        for name in gui_attr_names:
            gui = getattr(self, name, None)
            if gui is None or not hasattr(gui, 'update_for_mode'):
                continue
            try:
                gui.update_for_mode()
            except Exception as exc:
                print(f'Error updating {name} for mode: {exc}')
        self._update_correlation_analysis_for_mode()
    
    def toggle_category(self, category):
        """Toggle the visibility of category steps and update button states"""
        self.setUpdatesEnabled(False)
        try:
            self._toggle_category_impl(category)
        finally:
            self.setUpdatesEnabled(True)

    def _toggle_category_impl(self, category):
        """Toggle the visibility of category steps and update button states"""
        # Toggle the clicked category button
        clicked_btn = self.category_buttons[category]
        is_clicked = clicked_btn.isChecked()
        leaving_survival = (
            getattr(self, 'current_mode', None) == 'survival'
            and category != 'survival'
            and is_clicked
        )
        collapsing_survival = (
            getattr(self, 'current_mode', None) == 'survival'
            and category == 'survival'
            and not is_clicked
        )
        if leaving_survival or collapsing_survival:
            gui = getattr(self, 'interpretability_gui', None)
            if gui is not None and not gui.confirm_close_survshap():
                if leaving_survival:
                    clicked_btn.setChecked(False)
                    survival_btn = self.category_buttons.get('survival')
                    if survival_btn is not None:
                        survival_btn.setChecked(True)
                else:
                    clicked_btn.setChecked(True)
                return

        # Uncheck all other category buttons
        for cat, btn in self.category_buttons.items():
            if cat != category:
                btn.setChecked(False)
        
        # Handle classification steps visibility
        if category == 'classification':
            if is_clicked:
                # Show classification steps when Classification button is clicked
                self._set_category_step_panel_visible(self.classification_step_widget, True)
                self._set_category_step_panel_visible(self.regression_step_widget, False)
                self._set_category_step_panel_visible(self.survival_step_widget, False)
                self._set_category_step_panel_visible(self.clustering_step_widget, False)
                self._switch_pipeline_mode('classification')
                # Update task type visibility for classification mode
                self._update_task_type_visibility()
                # Update Results widget for classification mode
                if hasattr(self, 'results_gui'):
                    self.results_gui.update_results_widget_for_mode()
                self._notify_guis_for_mode_change(
                    'visualization_gui',
                    'interpretability_gui',
                )
                for btn in self.regression_step_buttons.values():
                    btn.setChecked(False)
                # Set first step as active if no step is currently selected
                if not any(btn.isChecked() for btn in self.classification_step_buttons.values()):
                    first_step = list(self.classification_step_buttons.values())[0]
                    first_step.setChecked(True)
                    self.switch_to_step(1)  # Switch to first actual step (File Selection)
            else:
                # Hide classification steps when Classification button is unchecked
                self._save_mode_state('classification')
                self._set_category_step_panel_visible(self.classification_step_widget, False)
                # Uncheck all step buttons and go back to welcome page
                for btn in self.classification_step_buttons.values():
                    btn.setChecked(False)
                self.switch_to_step(0)  # Go back to welcome page
        elif category == 'regression':
            if is_clicked:
                # Show regression steps when Regression button is clicked
                self._set_category_step_panel_visible(self.regression_step_widget, True)
                self._set_category_step_panel_visible(self.classification_step_widget, False)
                self._set_category_step_panel_visible(self.survival_step_widget, False)
                self._set_category_step_panel_visible(self.clustering_step_widget, False)
                self._switch_pipeline_mode('regression')
                # Update task type visibility for regression mode (hide it)
                self._update_task_type_visibility()
                # Update Results widget for regression mode
                if hasattr(self, 'results_gui'):
                    self.results_gui.update_results_widget_for_mode()
                self._notify_guis_for_mode_change(
                    'visualization_gui',
                    'interpretability_gui',
                )
                for btn in self.classification_step_buttons.values():
                    btn.setChecked(False)
                # Set first step as active if no step is currently selected
                if not any(btn.isChecked() for btn in self.regression_step_buttons.values()):
                    first_step = list(self.regression_step_buttons.values())[0]
                    first_step.setChecked(True)
                    self.switch_to_step(1)  # Switch to first actual step (File Selection)
            else:
                # Hide regression steps when Regression button is unchecked
                self._save_mode_state('regression')
                self._set_category_step_panel_visible(self.regression_step_widget, False)
                # Uncheck all step buttons and go back to welcome page
                for btn in self.regression_step_buttons.values():
                    btn.setChecked(False)
                self.switch_to_step(0)  # Go back to welcome page
        elif category == 'survival':
            if is_clicked:
                self._set_category_step_panel_visible(self.classification_step_widget, False)
                self._set_category_step_panel_visible(self.regression_step_widget, False)
                self._set_category_step_panel_visible(self.survival_step_widget, True)
                self._set_category_step_panel_visible(self.clustering_step_widget, False)
                self._switch_pipeline_mode('survival')
                self._update_task_type_visibility()
                if hasattr(self, 'results_gui'):
                    self.results_gui.update_results_widget_for_mode()
                self._notify_guis_for_mode_change(
                    'visualization_gui',
                    'interpretability_gui',
                )
                for btn in self.classification_step_buttons.values():
                    btn.setChecked(False)
                for btn in self.regression_step_buttons.values():
                    btn.setChecked(False)
                if not any(btn.isChecked() for btn in self.survival_step_buttons.values()):
                    first_step = list(self.survival_step_buttons.values())[0]
                    first_step.setChecked(True)
                    self.switch_to_step(1)
            else:
                self._save_mode_state('survival')
                self._set_category_step_panel_visible(self.survival_step_widget, False)
                for btn in self.survival_step_buttons.values():
                    btn.setChecked(False)
                self.switch_to_step(0)
        elif category == 'clustering':
            if is_clicked:
                self._set_category_step_panel_visible(self.classification_step_widget, False)
                self._set_category_step_panel_visible(self.regression_step_widget, False)
                self._set_category_step_panel_visible(self.survival_step_widget, False)
                self._set_category_step_panel_visible(self.clustering_step_widget, True)
                self._switch_pipeline_mode('clustering')
                self._update_task_type_visibility()
                if hasattr(self, 'results_gui'):
                    self.results_gui.update_results_widget_for_mode()
                self._notify_guis_for_mode_change(
                    'visualization_gui',
                )
                for btn in self.classification_step_buttons.values():
                    btn.setChecked(False)
                for btn in self.regression_step_buttons.values():
                    btn.setChecked(False)
                for btn in self.survival_step_buttons.values():
                    btn.setChecked(False)
                if not any(btn.isChecked() for btn in self.clustering_step_buttons.values()):
                    first_step = list(self.clustering_step_buttons.values())[0]
                    first_step.setChecked(True)
                    self.switch_to_step(1)
            else:
                self._save_mode_state('clustering')
                self._set_category_step_panel_visible(self.clustering_step_widget, False)
                for btn in self.clustering_step_buttons.values():
                    btn.setChecked(False)
                self.switch_to_step(0)
        else:
            if self.current_mode in self._mode_states:
                self._save_mode_state(self.current_mode)
            self._set_category_step_panel_visible(self.classification_step_widget, False)
            self._set_category_step_panel_visible(self.regression_step_widget, False)
            self._set_category_step_panel_visible(self.survival_step_widget, False)
            self._set_category_step_panel_visible(self.clustering_step_widget, False)
            # No known category: uncheck classification and regression step buttons
            for btn in self.classification_step_buttons.values():
                btn.setChecked(False)
            for btn in self.regression_step_buttons.values():
                btn.setChecked(False)
            # Go back to welcome page
            self.switch_to_step(0)
        
    def toggle_theme(self):
        """Switch between Corporate Blue light and dark themes."""
        self.is_dark_mode = not self.is_dark_mode
        app = QApplication.instance()
        if app is not None:
            apply_app_theme(app, dark=self.is_dark_mode)
        if hasattr(self, 'interpretability_gui'):
            self.interpretability_gui.refresh_theme_styles()
        if hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui.refresh_theme_styles()
        if hasattr(self, 'results_gui'):
            self.results_gui.refresh_theme_styles()
        if hasattr(self, 'visualization_gui'):
            self.visualization_gui.refresh_theme_styles()
        self._refresh_file_selection_theme()
        if hasattr(self, 'theme_btn'):
            self.theme_btn.setText(
                'Switch to Light Mode' if self.is_dark_mode else 'Switch to Dark Mode'
            )
        self.update()

    @staticmethod
    def about_dialog_html(link_color='#1155cc'):
        """About QuadML copy, with the bold, italic, and spacing from the reference."""
        def link(url):
            return f'<a href="{url}" style="color:{link_color};">{url}</a>'

        gap = 'style="margin-top:0px; margin-bottom:16px; line-height:150%;"'
        return (
            f'<p {gap}><b>QuadML: A General-Purpose, Open-Source Executable '
            f'Machine Learning Framework for Tabular Data</b></p>'
            f'<p {gap}>QuadML lets you build, compare, and explain machine-learning '
            f'pipelines on tabular data without writing code. It covers four tasks '
            f'(classification, regression, survival analysis, and clustering) and '
            f'automatically searches every combination of the preprocessing steps '
            f'and models you select, then reports metrics, plots, and model '
            f'explanations. All analyses run locally on your computer; no data is '
            f'uploaded.</p>'
            f'<p {gap}><b>Developed by:</b> The AI in Cardiovascular Medicine '
            f'Laboratory (AI-CVM), Bern University Hospital, University of Bern, '
            f'Switzerland</p>'
            f'<p {gap}><b>AI-CVM:</b> {link("https://ai-cvm.org/")}</p>'
            f'<p {gap}><b>How to cite:</b> Hamed Mirzakhani, Giovanni Baj, '
            f'Pooya Mohammadi Kazaj, Chaimae Bahou, Ali Hashemi Gheinani, '
            f'Christoph Graeni, Isaac Shiri. <b>QuadML: a general-purpose, '
            f'open-source executable machine learning framework for tabular data.</b> '
            f'arXiv [Preprint]. 2026 Dec 1:arXiv:2612.01423. Available from: '
            f'{link("https://arxiv.org/abs/2612.01423")}</p>'
            f'<p {gap}>'
            f'<b>Publication:</b> {link("https://arxiv.org/abs/2612.01423")}<br>'
            f'<b>QuadML Page:</b> {link("https://ai-cvm.org/quadml/")}<br>'
            f'<b>Download:</b> {link("https://ai-cvm.org/QuadML/")}<br>'
            f'<b>Documentation:</b> {link("https://ai-in-cardiovascular-medicine.github.io/QuadML/")}<br>'
            f'<b>GitHub:</b> {link("https://github.com/AI-in-Cardiovascular-Medicine/QuadML")}<br>'
            f'<b>YouTube Video (QuadML playlist):</b> '
            f'{link("https://www.youtube.com/@AI-CVM/videos")}<br>'
            f'<b>Report an issue:</b> '
            f'{link("https://github.com/AI-in-Cardiovascular-Medicine/QuadML/issues/")}'
            f'</p>'
            f'<p {gap}><b>Built with:</b> Open-source libraries, each under its own '
            f'license; the full list is on GitHub.</p>'
            f'<p {gap}><b>Disclaimer:</b> QuadML is intended for research use only. '
            f'It is not a medical device and must not be used for clinical diagnosis '
            f'or treatment decisions.</p>'
            f'<p style="margin-top:0px; margin-bottom:0px; line-height:150%;"><b>License:</b> '
            f'Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0). '
            f'Free for academic and non-commercial use with attribution.</p>'
        )

    def show_about_dialog(self):
        """Show the About QuadML pop-up."""
        dialog = QDialog(self)
        dialog.setWindowTitle('About QuadML')
        dialog.setModal(True)
        dialog.setMinimumSize(640, 480)
        dialog.resize(840, 740)
        layout = QVBoxLayout(dialog)
        text_display = QTextBrowser()
        text_display.setReadOnly(True)
        text_display.setObjectName('InfoDialogText')
        text_display.setOpenExternalLinks(True)
        link_color = '#8ab4f8' if getattr(self, 'is_dark_mode', False) else '#1155cc'
        text_display.setHtml(self.about_dialog_html(link_color))
        layout.addWidget(text_display)
        button_row = QHBoxLayout()
        button_row.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(dialog.accept)
        button_row.addWidget(ok_button)
        layout.addLayout(button_row)
        dialog.exec_()

    """Add a vertical line separator"""
    def create_content_area(self, content_layout):
        """Create the main content area"""
        content_widget = QWidget()
        content_widget.setObjectName('ContentPanel')
        content_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        content_inner_layout = QVBoxLayout(content_widget)
        content_inner_layout.setContentsMargins(10, 15, 10, 15)
        content_inner_layout.setSpacing(4)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 4)
        header_layout.setSpacing(10)
        header_layout.addStretch(1)

        self.theme_btn = QPushButton(
            'Switch to Light Mode' if self.is_dark_mode else 'Switch to Dark Mode'
        )
        self.theme_btn.setObjectName('ThemeToggle')
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self.toggle_theme)
        header_layout.addWidget(self.theme_btn, 0, Qt.AlignRight | Qt.AlignVCenter)

        self.about_btn = QPushButton('About')
        self.about_btn.setObjectName('AboutButton')
        self.about_btn.setCursor(Qt.PointingHandCursor)
        self.about_btn.clicked.connect(self.show_about_dialog)
        header_layout.addWidget(self.about_btn, 0, Qt.AlignRight | Qt.AlignVCenter)
        content_inner_layout.addLayout(header_layout)

        header_divider = QFrame()
        header_divider.setObjectName('AppHeaderDivider')
        header_divider.setFrameShape(QFrame.HLine)
        header_divider.setFixedHeight(2)
        content_inner_layout.addWidget(header_divider)
        
        self.stacked_widget = QStackedWidget()
        self.stacked_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        content_inner_layout.addWidget(self.stacked_widget)
        content_inner_layout.setStretch(0, 0)
        content_inner_layout.setStretch(1, 0)
        content_inner_layout.setStretch(2, 1)
        
        # Create step content widgets
        self.create_welcome_widget()
        self.create_file_selection_widget()
        self.create_data_cleaning_widget()
        self.create_imputation_widget()
        self.create_scaling_widget()
        self.create_feature_selection_widget()
        self.create_classifiers_widget()
        self.create_regressors_widget()
        self.create_survival_descriptive_widget()
        self.create_survival_models_widget()
        self.create_clustering_models_widget()
        self.create_data_splitting_widget()
        self.create_hyperparameter_tuning_widget()
        self.create_results_widget()
        self.create_visualization_widget()
        # Delegate to InterpretabilityGUI module
        self.interpretability_gui.create_interpretability_widget()
        # Clustering / Regression DR page appended last so existing STACK_* indices stay stable.
        self.create_dimensionality_reduction_widget()
        
        content_layout.addWidget(content_widget)
    
    def create_welcome_widget(self):
        """Create the welcome/empty widget shown on startup"""
        widget = WelcomePageWidget()
        self.stacked_widget.addWidget(widget)
        
    """Create bottom navigation buttons at the bottom of the page"""
    def create_bottom_navigation(self, main_layout):
        """Create bottom navigation buttons at the bottom of the page"""
        bottom_layout = QHBoxLayout()
        bottom_layout.setContentsMargins(20, 5, 20, 8)
        
        # Back button
        self.back_btn = QPushButton("Back")
        self.back_btn.setObjectName('BottomNavPrimary')
        self.back_btn.setFixedSize(120, 50)
        self.back_btn.clicked.connect(self.previous_step)
        
        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName('BottomNavSecondary')
        self.next_btn.setFixedSize(120, 50)
        self.next_btn.clicked.connect(self.next_step)
        
        bottom_layout.addWidget(self.back_btn)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.next_btn)
        main_layout.addLayout(bottom_layout)                # Add the bottom layout to the main layout


        
    """Data Splitting Configuration"""
    def create_data_splitting_widget(self):
        
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        # Data Splitting group
        split_group = QGroupBox('Data Splitting')
        
        split_layout = QHBoxLayout()
        split_layout.setSpacing(24)

        _split_label_font = QFont('Arial', 11, QFont.Bold)
        _split_spin_font = QFont('Arial', 12)
        _split_box_w, _split_box_h = 160, 58
        
        # Train Data
        train_layout = QVBoxLayout()
        train_label = QLabel('Train Data:')
        train_label.setObjectName('DataSplitLabel')
        train_label.setFont(_split_label_font)
        train_layout.addWidget(train_label)
        
        self.train_spin = QDoubleSpinBox()
        self.train_spin.setObjectName('DataSplitSpin')
        self.train_spin.setRange(NORMAL_TRAIN_MIN_PCT, NORMAL_TRAIN_MAX_PCT)
        self.train_spin.setValue(DEFAULT_TRAIN_PCT)
        self.train_spin.setSuffix('%')
        self.train_spin.setFont(_split_spin_font)
        self.train_spin.setAlignment(Qt.AlignCenter)
        self.train_spin.setFixedSize(_split_box_w, _split_box_h)
        train_layout.addWidget(self.train_spin)
        split_layout.addLayout(train_layout)
        
        # Test Data
        test_layout = QVBoxLayout()
        test_label = QLabel('Test Data: (Auto-calculated)')
        test_label.setObjectName('DataSplitLabel')
        test_label.setFont(_split_label_font)
        test_layout.addWidget(test_label)
        
        self.test_spin = QDoubleSpinBox()
        self.test_spin.setObjectName('DataSplitSpin')
        self.test_spin.setRange(0, 100)
        self.test_spin.setValue(20)
        self.test_spin.setSuffix('%')
        self.test_spin.setReadOnly(True)
        self.test_spin.setFont(_split_spin_font)
        self.test_spin.setAlignment(Qt.AlignCenter)
        self.test_spin.setFixedSize(_split_box_w, _split_box_h)
        test_layout.addWidget(self.test_spin)
        split_layout.addLayout(test_layout)

        self.train_on_all_data_checkbox = QCheckBox(
            TRAIN_ON_ALL_DATA_CHECKBOX_LABEL
        )
        self.train_on_all_data_checkbox.setObjectName('DataSplitHint')
        self.train_on_all_data_checkbox.setChecked(False)
        self.train_on_all_data_checkbox.setToolTip(TRAIN_ON_ALL_DATA_HINT)
        self.train_on_all_data_checkbox.toggled.connect(self._on_train_on_all_data_toggled)

        group_layout = QVBoxLayout()
        group_layout.setSpacing(16)
        group_layout.addLayout(split_layout)
        group_layout.addWidget(self.train_on_all_data_checkbox, 0, Qt.AlignCenter)

        split_group.setLayout(group_layout)
        layout.addWidget(split_group)
        
        # Connect signal for automatic adjustment (only training affects test)
        self.train_spin.valueChanged.connect(self._adjust_splits)
        
        # Initialize percentages
        self.train_pct = self.train_spin.value()
        self.test_pct = self.test_spin.value()
        self._saved_normal_train_pct = float(self.train_pct)
        
        # Add explanation
        explanation_label = QLabel(
            "<b>Note</b>: Adjust the Training percentage and the Testing percentage will "
            "automatically update to maintain 100% total."
        )
        explanation_label.setObjectName('DataSplitHint')
        explanation_label.setFont(QFont('Arial', 9))
        explanation_label.setWordWrap(True)
        explanation_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(explanation_label)

        self.train_on_all_data_hint_label = QLabel(TRAIN_ON_ALL_DATA_HINT)
        self.train_on_all_data_hint_label.setObjectName('DataSplitHint')
        self.train_on_all_data_hint_label.setFont(QFont('Arial', 9))
        self.train_on_all_data_hint_label.setWordWrap(True)
        self.train_on_all_data_hint_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.train_on_all_data_hint_label)

        external_notice_label = QLabel(
            '<b>External Data:</b> To run or evaluate an ML search on an external hold-out set, '
            'upload the external data file in the File Selection section '
            '(External Test Data) before starting the search.'
        )
        external_notice_label.setObjectName('DataSplitHint')
        external_notice_label.setFont(QFont('Arial', 9))
        external_notice_label.setTextFormat(Qt.RichText)
        external_notice_label.setWordWrap(True)
        external_notice_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(external_notice_label)
        
        layout.addStretch()
        self.stacked_widget.addWidget(widget)
        

    """File Selection Widget - First step of the procedure"""
    def create_file_selection_widget(self):
        
        widget = QWidget()
        # Set size policy to make the widget stretchable
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        # Comfortable page that fills the window (no scrollbar; free space goes to Column Removal).
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        # File selection section
        file_group = QGroupBox("Input and Output Directory")
        file_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        file_layout = QVBoxLayout(file_group)
        file_layout.setSpacing(12)
        file_layout.setContentsMargins(12, 12, 12, 12)

        # Equal width for all row labels (matches longest: External Test Data)
        _fs_label_w = 170
        _fs_row_h = 36
        _fs_mapping_row_h = 36
        _fs_survival_row_h = 36
        _fs_survival_col_label_w = 142
        self._fs_file_row_h = _fs_row_h
        self._fs_mapping_row_h = _fs_mapping_row_h
        self._fs_survival_row_h = _fs_survival_row_h
        self._fs_label_w = _fs_label_w
        self._fs_survival_col_label_w = _fs_survival_col_label_w
        # File path row
        file_row = QHBoxLayout()
        file_row.setSpacing(12)
        
        file_label = QLabel("Select File:")
        file_label.setFont(QFont('Arial', 10))
        file_label.setObjectName('FieldLabel')
        file_label.setFixedSize(_fs_label_w, _fs_row_h)
        file_label.setAlignment(Qt.AlignCenter)
        file_row.addWidget(file_label)
        
        # File path box configuration - Expanding size policy
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setReadOnly(True)
        self.file_path_edit.setPlaceholderText('Select .xlsx or .csv file')
        self.file_path_edit.setFixedHeight(_fs_row_h)
        self.file_path_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        file_row.addWidget(self.file_path_edit)
        
        # Input File Browse Button
        self.browse_btn = QPushButton('Browse')
        self.browse_btn.setObjectName('SecondaryButton')
        self.browse_btn.setFixedSize(100, _fs_row_h)
        self.browse_btn.clicked.connect(self.load_file)
        file_row.addWidget(self.browse_btn)
        file_layout.addLayout(file_row)
        
        # Output directory row
        out_row = QHBoxLayout()
        out_row.setSpacing(12)
        
        out_label = QLabel('Output Directory:')
        out_label.setFont(QFont('Arial', 10))
        out_label.setObjectName('FieldLabel')
        out_label.setFixedSize(_fs_label_w, _fs_row_h)
        out_label.setAlignment(Qt.AlignCenter)
        out_row.addWidget(out_label)
        
        # Files output path box configuration - Expanding size policy
        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setReadOnly(True)
        self.out_dir_edit.setPlaceholderText('Parent folder — each run saves to a dated subfolder')
        self.out_dir_edit.setFixedHeight(_fs_row_h)
        self.out_dir_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        out_row.addWidget(self.out_dir_edit)
        
        # Output Directory Browse Button
        self.dir_browse_btn = QPushButton('Browse')
        self.dir_browse_btn.setObjectName('SecondaryButton')
        self.dir_browse_btn.setFixedSize(100, _fs_row_h)
        self.dir_browse_btn.clicked.connect(self.select_output_dir)
        out_row.addWidget(self.dir_browse_btn)
        
        file_layout.addLayout(out_row)
        
        # External Test Data row (optional)
        external_row = QHBoxLayout()
        external_row.setSpacing(12)
        
        self.external_label = QLabel('External Test Data:')
        self.external_label.setFont(QFont('Arial', 10))
        self.external_label.setObjectName('FieldLabel')
        self.external_label.setFixedSize(_fs_label_w, _fs_row_h)
        self.external_label.setAlignment(Qt.AlignCenter)
        external_row.addWidget(self.external_label)
        
        self.external_test_edit = QLineEdit()
        self.external_test_edit.setReadOnly(True)
        self.external_test_edit.setPlaceholderText('Optional: Select external test data file (.csv/.xlsx)')
        self.external_test_edit.setFixedHeight(_fs_row_h)
        self.external_test_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        external_row.addWidget(self.external_test_edit)
        
        self.external_test_btn = QPushButton('Browse')
        self.external_test_btn.setObjectName('SecondaryButton')
        self.external_test_btn.setFixedSize(100, _fs_row_h)
        self.external_test_btn.clicked.connect(self.select_external_test_file)
        external_row.addWidget(self.external_test_btn)
        
        file_layout.addLayout(external_row)
        
        # Column mapping row (label / ID / task type OR duration / event / ID, by mode)
        label_row = QHBoxLayout()
        label_row.setSpacing(12)
        _fs_id_label_w = 72
        _fs_task_label_w = 80
        _fs_combo_min_w = 80
        _fs_detect_btn_w = 112
        self._fs_detect_btn_w = _fs_detect_btn_w
        self._fs_id_label_w = _fs_id_label_w
        self._fs_task_label_w = _fs_task_label_w

        def _make_mapping_group():
            group = QWidget()
            group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            group_layout = QHBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.setSpacing(8)
            return group, group_layout

        # Label column title: same width/alignment as Select File / External Test Data rows
        self.label_col_label = QLabel("Label Column:")
        self.label_col_label.setFont(QFont('Arial', 10))
        self.label_col_label.setObjectName('FieldLabel')
        self.label_col_label.setFixedSize(_fs_label_w, _fs_mapping_row_h)
        self.label_col_label.setAlignment(Qt.AlignCenter)
        label_row.addWidget(self.label_col_label)

        # Controls to the right of the fixed label column (combos align with path edit boxes)
        self.mapping_controls_widget = QWidget()
        self.mapping_controls_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        mapping_controls_layout = QHBoxLayout(self.mapping_controls_widget)
        mapping_controls_layout.setContentsMargins(0, 0, 0, 0)
        mapping_controls_layout.setSpacing(12)

        # Label / target column fields
        self.label_mapping_group, label_group_layout = _make_mapping_group()
        self.label_column_combo = QComboBox()
        self.label_column_combo.setFixedHeight(_fs_mapping_row_h)
        self.label_column_combo.setMinimumWidth(_fs_combo_min_w)
        self.label_column_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.label_column_combo.setEditable(True)
        self.label_column_combo.setPlaceholderText("Select or enter label column name")
        self.label_column_combo.currentTextChanged.connect(self._update_data_imbalance_status)
        self.label_column_combo.currentTextChanged.connect(self._update_binary_label_encoding_status)
        self.label_column_combo.currentTextChanged.connect(
            self._refresh_feature_selection_dataset_hint,
        )
        self.label_column_combo.currentTextChanged.connect(self._on_role_column_changed)
        label_group_layout.addWidget(self.label_column_combo, 1)

        self.auto_detect_btn = QPushButton('Auto-Detect')
        self.auto_detect_btn.setObjectName('AutoDetectButton')
        self.auto_detect_btn.setFixedSize(_fs_detect_btn_w, _fs_mapping_row_h)
        self.auto_detect_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.auto_detect_btn.clicked.connect(self.auto_detect_label_column)
        label_group_layout.addWidget(self.auto_detect_btn)
        mapping_controls_layout.addWidget(self.label_mapping_group, 1)

        # ID column group
        self.id_mapping_group, id_group_layout = _make_mapping_group()
        self.record_id_col_label = QLabel('ID Column:')
        self.record_id_col_label.setFont(QFont('Arial', 10))
        self.record_id_col_label.setObjectName('FieldLabel')
        self.record_id_col_label.setFixedSize(_fs_id_label_w, _fs_mapping_row_h)
        self.record_id_col_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        id_group_layout.addWidget(self.record_id_col_label)

        self.record_id_column_combo = QComboBox()
        self.record_id_column_combo.setFixedHeight(_fs_mapping_row_h)
        self.record_id_column_combo.setMinimumWidth(_fs_combo_min_w)
        self.record_id_column_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.record_id_column_combo.setEditable(True)
        self.record_id_column_combo.setPlaceholderText(
            'Optional — else sample_1, sample_2, …'
        )
        self.record_id_column_combo.addItem(NO_ID_COLUMN_OPTION)
        self.record_id_column_combo.currentTextChanged.connect(
            self._on_record_id_column_changed,
        )
        self.record_id_column_combo.currentTextChanged.connect(
            self._refresh_feature_selection_dataset_hint,
        )
        self.record_id_column_combo.currentTextChanged.connect(
            self._mirror_record_id_text_to_survival,
        )
        id_group_layout.addWidget(self.record_id_column_combo, 1)

        self.auto_detect_record_id_btn = QPushButton('Auto-Detect')
        self.auto_detect_record_id_btn.setObjectName('AutoDetectButton')
        self.auto_detect_record_id_btn.setFixedSize(_fs_detect_btn_w, _fs_mapping_row_h)
        self.auto_detect_record_id_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.auto_detect_record_id_btn.clicked.connect(self.auto_detect_record_id_column)
        id_group_layout.addWidget(self.auto_detect_record_id_btn)
        mapping_controls_layout.addWidget(self.id_mapping_group, 1)

        # Task type group (classification only)
        self.task_type_group, task_group_layout = _make_mapping_group()
        self.task_type_label = QLabel("Task Type:")
        self.task_type_label.setFont(QFont('Arial', 10))
        self.task_type_label.setObjectName('FieldLabel')
        self.task_type_label.setFixedSize(_fs_task_label_w, _fs_mapping_row_h)
        self.task_type_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        task_group_layout.addWidget(self.task_type_label)

        self.task_type_combo = QComboBox()
        self.task_type_combo.addItems([
            "Auto-detect from label column",
            "Binary classification (2 classes)",
            "Multi-class classification (3+ classes)",
        ])
        self.task_type_combo.setCurrentIndex(0)
        self.task_type_combo.setFixedHeight(_fs_mapping_row_h)
        self.task_type_combo.setMinimumWidth(_fs_combo_min_w)
        self.task_type_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.task_type_combo.currentTextChanged.connect(self._on_task_type_changed)
        task_group_layout.addWidget(self.task_type_combo, 1)

        mapping_controls_layout.addWidget(self.task_type_group, 1)
        label_row.addWidget(self.mapping_controls_widget, 1)

        self.mapping_controls_layout = mapping_controls_layout
        self.label_row_layout = label_row
        file_layout.addLayout(label_row)

        # Binary 0/1 target mapping alarm, directly under Label / Target options
        self.binary_label_encoding_status_label = QLabel("")
        self.binary_label_encoding_status_label.setAlignment(Qt.AlignCenter)
        self.binary_label_encoding_status_label.setWordWrap(True)
        self.binary_label_encoding_status_label.setVisible(False)
        self.binary_label_encoding_status_label.setStyleSheet(
            'color: #b7791f; font-size: 12px; font-weight: bold; '
            'margin-top: 2px; margin-bottom: 2px; padding: 4px 8px;'
        )
        file_layout.addWidget(self.binary_label_encoding_status_label)

        # Binary decision threshold (hard-label metrics), classification only
        self.classification_threshold_widget = QWidget()
        cls_thr_layout = QHBoxLayout(self.classification_threshold_widget)
        cls_thr_layout.setContentsMargins(0, 0, 0, 0)
        cls_thr_layout.setSpacing(12)

        self.decision_threshold_label = QLabel('Decision Threshold:')
        self.decision_threshold_label.setFont(QFont('Arial', 10))
        self.decision_threshold_label.setObjectName('FieldLabel')
        self.decision_threshold_label.setFixedSize(_fs_label_w, _fs_mapping_row_h)
        self.decision_threshold_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        self.decision_threshold_label.setToolTip(
            'Probability cut for hard-label metrics (Accuracy, Precision/PPV, '
            'Recall/Sensitivity, F1, Specificity, NPV, MCC, kappa, confusion matrix).\n'
            'Chosen on Train and frozen for Test and External (binary only).\n'
            'Youden (Train): maximize Sensitivity + Specificity − 1 on the training ROC.\n'
            'Prevalence (Train): positive-class fraction on Train.\n'
            'Manual: type a probability in (0, 1).\n'
            '0.5: sklearn default (literature comparability only).\n'
            'Multiclass uses argmax (this control is hidden).'
        )
        cls_thr_layout.addWidget(self.decision_threshold_label)

        self.decision_threshold_mode_combo = QComboBox()
        self.decision_threshold_mode_combo.setFixedHeight(_fs_mapping_row_h)
        self.decision_threshold_mode_combo.setMinimumWidth(_fs_combo_min_w)
        self.decision_threshold_mode_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for _label, _mode in DECISION_THRESHOLD_MODE_CHOICES:
            self.decision_threshold_mode_combo.addItem(_label, _mode)
        self.decision_threshold_mode_combo.currentIndexChanged.connect(
            self._on_decision_threshold_mode_changed,
        )
        cls_thr_layout.addWidget(self.decision_threshold_mode_combo, 1)

        self.decision_threshold_manual_spin = QDoubleSpinBox()
        self.decision_threshold_manual_spin.setDecimals(2)
        self.decision_threshold_manual_spin.setRange(0.01, 0.99)
        self.decision_threshold_manual_spin.setSingleStep(0.01)
        self.decision_threshold_manual_spin.setValue(DEFAULT_MANUAL_DECISION_THRESHOLD)
        self.decision_threshold_manual_spin.setFixedHeight(_fs_mapping_row_h)
        self.decision_threshold_manual_spin.setMinimumWidth(90)
        self.decision_threshold_manual_spin.setVisible(False)
        self.decision_threshold_manual_spin.setToolTip(
            'Manual probability cut in (0, 1). Shown only when mode is Manual.',
        )
        self.decision_threshold_manual_spin.valueChanged.connect(
            lambda _v: self.refresh_selected_configuration(),
        )
        cls_thr_layout.addWidget(self.decision_threshold_manual_spin)

        self.decision_threshold_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_decision_threshold_info(),
        )
        self.decision_threshold_info_btn.setToolTip(
            'Explain the selected decision-threshold method.',
        )
        cls_thr_layout.addWidget(self.decision_threshold_info_btn, 0, Qt.AlignVCenter)

        self.classification_threshold_widget.setVisible(False)
        file_layout.addWidget(self.classification_threshold_widget)

        # Survival column mapping: two rows (duration + coding, event/censor + ID)
        self.survival_mapping_widget = QWidget()
        survival_mapping_layout = QVBoxLayout(self.survival_mapping_widget)
        survival_mapping_layout.setContentsMargins(0, 0, 0, 0)
        survival_mapping_layout.setSpacing(10)

        survival_mapping_row_1 = QHBoxLayout()
        survival_mapping_row_1.setSpacing(12)

        self.duration_col_label = QLabel('Duration Column:')
        self.duration_col_label.setFont(QFont('Arial', 10))
        self.duration_col_label.setObjectName('FieldLabel')
        self.duration_col_label.setFixedSize(_fs_label_w, _fs_survival_row_h)
        self.duration_col_label.setAlignment(Qt.AlignCenter)
        survival_mapping_row_1.addWidget(self.duration_col_label)

        _fs_duration_combo_w = 190
        self._fs_duration_combo_w = _fs_duration_combo_w

        self.duration_column_combo = QComboBox()
        self.duration_column_combo.setFixedHeight(_fs_survival_row_h)
        self.duration_column_combo.setFixedWidth(_fs_duration_combo_w)
        self.duration_column_combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.duration_column_combo.setEditable(True)
        self.duration_column_combo.setPlaceholderText('Duration / time column')
        self.duration_column_combo.currentTextChanged.connect(self._on_role_column_changed)
        self.duration_column_combo.currentTextChanged.connect(
            lambda *_a: self._refresh_eval_horizon_fu_hint(),
        )
        self.duration_column_combo.currentTextChanged.connect(
            self._refresh_feature_selection_dataset_hint,
        )
        self.duration_column_combo.currentTextChanged.connect(
            lambda *_a: self._refresh_duration_unit_hint(),
        )
        survival_mapping_row_1.addWidget(self.duration_column_combo)

        self.auto_detect_duration_btn = QPushButton('Auto-Detect')
        self.auto_detect_duration_btn.setObjectName('AutoDetectButton')
        self.auto_detect_duration_btn.setFixedSize(_fs_detect_btn_w, _fs_survival_row_h)
        self.auto_detect_duration_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.auto_detect_duration_btn.clicked.connect(self.auto_detect_duration_column)
        survival_mapping_row_1.addWidget(self.auto_detect_duration_btn)

        self.duration_unit_label = QLabel('Duration Unit:')
        self.duration_unit_label.setFont(QFont('Arial', 10))
        self.duration_unit_label.setObjectName('FieldLabel')
        self.duration_unit_label.setFixedSize(_fs_survival_col_label_w, _fs_survival_row_h)
        self.duration_unit_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        survival_mapping_row_1.addWidget(self.duration_unit_label)

        self.duration_unit_combo = QComboBox()
        self.duration_unit_combo.setFixedHeight(_fs_survival_row_h)
        self.duration_unit_combo.setFixedWidth(130)
        self.duration_unit_combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        for _label, _unit in (
            ('Auto-detect', 'auto'),
            ('Days', 'days'),
            ('Weeks', 'weeks'),
            ('Months', 'months'),
            ('Years', 'years'),
        ):
            self.duration_unit_combo.addItem(_label, _unit)
        self.duration_unit_combo.setToolTip(
            'Unit the Duration Column was recorded in. Auto-detect checks the '
            'column name first (e.g. "fu_months", "time_weeks"), else guesses from magnitude '
            'alone (years when max <= 50 and median <= 25) — which can misread a '
            'short, month-scale follow-up as years, so set it explicitly whenever '
            'the recorded unit is known.'
        )
        self.duration_unit_combo.currentIndexChanged.connect(
            self._refresh_duration_unit_hint,
        )
        survival_mapping_row_1.addWidget(self.duration_unit_combo)

        self.duration_unit_hint_label = QLabel('')
        self.duration_unit_hint_label.setObjectName('MutedLabel')
        self.duration_unit_hint_label.setStyleSheet('color: #6b7280; font-size: 11px;')
        self.duration_unit_hint_label.setWordWrap(True)
        self.duration_unit_hint_label.setToolTip('')  # filled in by _refresh_duration_unit_hint
        survival_mapping_row_1.addWidget(self.duration_unit_hint_label, 1)

        survival_mapping_layout.addLayout(survival_mapping_row_1)
        self.survival_mapping_row_1 = survival_mapping_row_1

        survival_mapping_row_2 = QHBoxLayout()
        survival_mapping_row_2.setSpacing(12)

        self.event_col_label = QLabel('Event / Censor Column:')
        self.event_col_label.setFont(QFont('Arial', 10))
        self.event_col_label.setObjectName('FieldLabel')
        self.event_col_label.setFixedSize(_fs_label_w, _fs_survival_row_h)
        self.event_col_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        survival_mapping_row_2.addWidget(self.event_col_label)

        self.event_column_combo = QComboBox()
        self.event_column_combo.setFixedHeight(_fs_survival_row_h)
        self.event_column_combo.setFixedWidth(_fs_duration_combo_w)
        self.event_column_combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.event_column_combo.setEditable(True)
        self.event_column_combo.setPlaceholderText('Event / censor column')
        self.event_column_combo.currentTextChanged.connect(self._update_survival_event_coding_status)
        self.event_column_combo.currentTextChanged.connect(self._on_role_column_changed)
        self.event_column_combo.currentTextChanged.connect(
            self._refresh_feature_selection_dataset_hint,
        )
        survival_mapping_row_2.addWidget(self.event_column_combo)

        self.auto_detect_event_btn = QPushButton('Auto-Detect')
        self.auto_detect_event_btn.setObjectName('AutoDetectButton')
        self.auto_detect_event_btn.setFixedSize(_fs_detect_btn_w, _fs_survival_row_h)
        self.auto_detect_event_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.auto_detect_event_btn.clicked.connect(self.auto_detect_event_column)
        survival_mapping_row_2.addWidget(self.auto_detect_event_btn)

        self.survival_event_coding_col_label = QLabel('Event Coding:')
        self.survival_event_coding_col_label.setFont(QFont('Arial', 10))
        self.survival_event_coding_col_label.setObjectName('FieldLabel')
        self.survival_event_coding_col_label.setFixedSize(_fs_survival_col_label_w, _fs_survival_row_h)
        self.survival_event_coding_col_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        survival_mapping_row_2.addWidget(self.survival_event_coding_col_label)

        self.survival_event_coding_combo = QComboBox()
        self.survival_event_coding_combo.setFixedHeight(_fs_survival_row_h)
        self.survival_event_coding_combo.setFixedWidth(260)
        self.survival_event_coding_combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.survival_event_coding_combo.addItems([
            'Auto-detect from column name',
            '1 = event observed, 0 = censored',
            '0 = event observed, 1 = censored',
        ])
        self.survival_event_coding_combo.currentIndexChanged.connect(
            self._update_survival_event_coding_status,
        )
        survival_mapping_row_2.addWidget(self.survival_event_coding_combo)
        survival_mapping_row_2.addStretch(1)

        self.survival_mapping_row_2 = survival_mapping_row_2
        survival_mapping_layout.addLayout(survival_mapping_row_2)

        # ID column's own row in survival mode: dedicated widgets (not the
        # shared id_mapping_group) kept in sync with it via text mirroring.
        survival_mapping_row_3 = QHBoxLayout()
        survival_mapping_row_3.setSpacing(12)

        self.survival_record_id_col_label = QLabel('ID Column:')
        self.survival_record_id_col_label.setFont(QFont('Arial', 10))
        self.survival_record_id_col_label.setObjectName('FieldLabel')
        self.survival_record_id_col_label.setFixedSize(_fs_label_w, _fs_survival_row_h)
        self.survival_record_id_col_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        survival_mapping_row_3.addWidget(self.survival_record_id_col_label)

        self.survival_record_id_column_combo = QComboBox()
        self.survival_record_id_column_combo.setFixedHeight(_fs_survival_row_h)
        self.survival_record_id_column_combo.setFixedWidth(_fs_duration_combo_w)
        self.survival_record_id_column_combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.survival_record_id_column_combo.setEditable(True)
        self.survival_record_id_column_combo.setPlaceholderText(
            'Optional — else sample_1, sample_2, …'
        )
        self.survival_record_id_column_combo.addItem(NO_ID_COLUMN_OPTION)
        self.survival_record_id_column_combo.currentTextChanged.connect(
            self._on_survival_record_id_text_changed,
        )
        survival_mapping_row_3.addWidget(self.survival_record_id_column_combo)

        self.survival_auto_detect_record_id_btn = QPushButton('Auto-Detect')
        self.survival_auto_detect_record_id_btn.setObjectName('AutoDetectButton')
        self.survival_auto_detect_record_id_btn.setFixedSize(_fs_detect_btn_w, _fs_survival_row_h)
        self.survival_auto_detect_record_id_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.survival_auto_detect_record_id_btn.clicked.connect(self.auto_detect_record_id_column)
        survival_mapping_row_3.addWidget(self.survival_auto_detect_record_id_btn)

        survival_mapping_row_3.addStretch(1)
        survival_mapping_layout.addLayout(survival_mapping_row_3)
        self.survival_mapping_row_3 = survival_mapping_row_3

        # Evaluation horizons (td-AUC / IBS / calibration): study design, not plot selection
        survival_horizon_row = QHBoxLayout()
        survival_horizon_row.setSpacing(12)

        self.eval_horizon_label = QLabel('Eval. Horizons:')
        self.eval_horizon_label.setFont(QFont('Arial', 10))
        self.eval_horizon_label.setObjectName('FieldLabel')
        self.eval_horizon_label.setFixedSize(_fs_label_w, _fs_survival_row_h)
        self.eval_horizon_label.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        self.eval_horizon_label.setToolTip(
            'Time points (days) for td-AUC, IBS, and calibration metrics.\n'
            'Must be below maximum follow-up in the training set.\n'
            'Default is Auto from follow-up. Long-term (1y–5y) can drop horizons '
            'when observed follow-up is shorter than 5 years.',
        )
        survival_horizon_row.addWidget(self.eval_horizon_label)

        self.eval_horizon_mode_combo = QComboBox()
        self.eval_horizon_mode_combo.setFixedHeight(_fs_survival_row_h)
        self.eval_horizon_mode_combo.setMinimumWidth(_fs_combo_min_w)
        self.eval_horizon_mode_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for _label, _mode in (
            ('Auto from follow-up', 'auto'),
            ('Long-term (1 to 5 years)', 'clinical_1y5y'),
            ('Short-term (30 / 90 / 180 / 365 d)', 'short_term'),
            ('Custom (days, comma-separated)', 'custom'),
        ):
            self.eval_horizon_mode_combo.addItem(_label, _mode)
        auto_idx = self.eval_horizon_mode_combo.findData('auto')
        self.eval_horizon_mode_combo.setCurrentIndex(auto_idx if auto_idx >= 0 else 0)
        self.eval_horizon_mode_combo.currentIndexChanged.connect(
            self._on_eval_horizon_mode_changed,
        )
        survival_horizon_row.addWidget(self.eval_horizon_mode_combo, 1)

        self.eval_horizon_custom_edit = QLineEdit()
        self.eval_horizon_custom_edit.setFixedHeight(_fs_survival_row_h)
        self.eval_horizon_custom_edit.setMinimumWidth(140)
        self.eval_horizon_custom_edit.setPlaceholderText('e.g. 30, 90, 180')
        self.eval_horizon_custom_edit.setEnabled(False)
        self.eval_horizon_custom_edit.setToolTip(
            'Comma-separated evaluation times in days (same unit as duration after conversion).',
        )
        survival_horizon_row.addWidget(self.eval_horizon_custom_edit, 1)

        survival_mapping_layout.addLayout(survival_horizon_row)
        self.survival_horizon_row = survival_horizon_row

        self.eval_horizon_hint_label = QLabel('')
        self.eval_horizon_hint_label.setWordWrap(True)
        self.eval_horizon_hint_label.setObjectName('MutedLabel')
        self.eval_horizon_hint_label.setStyleSheet('color: #b45309; font-size: 11px;')
        self.eval_horizon_hint_label.setVisible(False)
        survival_mapping_layout.addWidget(self.eval_horizon_hint_label)

        self.survival_mapping_widget.setVisible(False)
        file_layout.addWidget(self.survival_mapping_widget)

        # Clustering benchmark label (optional, ARI / NMI evaluation only)
        self.clustering_benchmark_widget = QWidget()
        clustering_benchmark_layout = QHBoxLayout(self.clustering_benchmark_widget)
        clustering_benchmark_layout.setContentsMargins(0, 0, 0, 0)
        clustering_benchmark_layout.setSpacing(12)

        self.clustering_benchmark_col_label = QLabel('Benchmark Label:')
        self.clustering_benchmark_col_label.setFont(QFont('Arial', 10))
        self.clustering_benchmark_col_label.setObjectName('FieldLabel')
        self.clustering_benchmark_col_label.setFixedSize(_fs_label_w, _fs_mapping_row_h)
        self.clustering_benchmark_col_label.setAlignment(Qt.AlignCenter)
        self.clustering_benchmark_col_label.setToolTip(
            'Optional known class column for benchmark datasets.\n'
            'Used only to compute Adjusted Rand Index, Normalized Mutual Information, '
            'and Fowlkes-Mallows Index after clustering — not for training or pipeline ranking.'
        )
        clustering_benchmark_layout.addWidget(self.clustering_benchmark_col_label)

        # Benchmark combo + button share the row with the ID column group (as Label / ID)
        self.clustering_benchmark_group, clustering_benchmark_group_layout = _make_mapping_group()
        clustering_benchmark_layout.addWidget(self.clustering_benchmark_group, 1)

        self.clustering_ground_truth_column_combo = QComboBox()
        self.clustering_ground_truth_column_combo.setFixedHeight(_fs_mapping_row_h)
        self.clustering_ground_truth_column_combo.setMinimumWidth(_fs_combo_min_w)
        self.clustering_ground_truth_column_combo.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed,
        )
        self.clustering_ground_truth_column_combo.setEditable(True)
        self.clustering_ground_truth_column_combo.addItem(CLUSTERING_BENCHMARK_NONE_OPTION)
        self.clustering_ground_truth_column_combo.setCurrentIndex(0)
        self.clustering_ground_truth_column_combo.setPlaceholderText(
            'Optional — for ARI / NMI on benchmark datasets',
        )
        self.clustering_ground_truth_column_combo.setToolTip(
            'Select a ground-truth class column to compare clusters against known labels.\n'
            'Leave as (None) for fully unsupervised runs.\n'
            'The column is excluded from clustering features automatically.'
        )
        self.clustering_ground_truth_column_combo.currentTextChanged.connect(self._on_role_column_changed)
        self.clustering_ground_truth_column_combo.currentTextChanged.connect(
            self.refresh_selected_configuration,
        )
        clustering_benchmark_group_layout.addWidget(self.clustering_ground_truth_column_combo, 1)

        self.auto_detect_clustering_ground_truth_btn = QPushButton('Auto-Detect')
        self.auto_detect_clustering_ground_truth_btn.setObjectName('AutoDetectButton')
        self.auto_detect_clustering_ground_truth_btn.setFixedSize(
            _fs_detect_btn_w, _fs_mapping_row_h,
        )
        self.auto_detect_clustering_ground_truth_btn.setSizePolicy(
            QSizePolicy.Fixed, QSizePolicy.Fixed,
        )
        self.auto_detect_clustering_ground_truth_btn.setToolTip(
            'Suggest a likely class column (same heuristic as classification). '
            'You can clear or change the selection.'
        )
        self.auto_detect_clustering_ground_truth_btn.clicked.connect(
            self.auto_detect_clustering_ground_truth_column,
        )
        clustering_benchmark_group_layout.addWidget(self.auto_detect_clustering_ground_truth_btn)

        self.clustering_benchmark_layout = clustering_benchmark_layout
        self.clustering_benchmark_widget.setVisible(False)
        file_layout.addWidget(self.clustering_benchmark_widget)
        
        # Data Description + Clear, always visible (all task modes)
        clear_row = QHBoxLayout()
        clear_row.setContentsMargins(0, 0, 0, 0)
        clear_row.setSpacing(8)
        clear_row.addStretch()

        self.data_description_btn = QPushButton('Data Description')
        self.data_description_btn.setFixedSize(140, 36)
        self.data_description_btn.setEnabled(False)
        self.data_description_btn.setToolTip(
            'Show pandas describe() summary for the loaded file and export as CSV/Excel.',
        )
        self.data_description_btn.setStyleSheet(
            brand_secondary_button_qss(font_size='11px', padding='4px 10px', radius='4px'),
        )
        self.data_description_btn.clicked.connect(self._on_data_description_clicked)
        clear_row.addWidget(self.data_description_btn)

        self.clear_files_btn = QPushButton("Clear")
        self.clear_files_btn.setFixedSize(100, 36)
        self.clear_files_btn.setStyleSheet("""
            QPushButton {
                border: 2px solid #dc3545;
                border-radius: 4px;
                background-color: #f8f9fa;
                color: #dc3545;
                font-weight: bold;
                font-size: 10px;
            }
            QPushButton:hover {
                background-color: #dc3545;
                color: white;
            }
            QPushButton:pressed {
                background-color: #c82333;
            }
            QPushButton:disabled {
                border-color: #bdc3c7;
                color: #95a5a6;
                background-color: #f8f9fa;
            }
        """)
        self.clear_files_btn.clicked.connect(self.clear_file_selections)
        clear_row.addWidget(self.clear_files_btn)
        file_layout.addLayout(clear_row)

        # Survival hint and resolved event-coding status (column controls are in two rows above)
        self.survival_target_widget = QWidget()
        survival_target_layout = QVBoxLayout(self.survival_target_widget)
        survival_target_layout.setContentsMargins(0, 0, 0, 0)
        survival_target_layout.setSpacing(2)

        survival_hint = QLabel(
            'Survival targets: duration = time to event; event = 1 if event observed, 0 if censored.'
        )
        survival_hint.setWordWrap(True)
        survival_hint.setObjectName('MutedLabel')
        survival_target_layout.addWidget(survival_hint)

        self.survival_event_coding_label = QLabel('')
        self.survival_event_coding_label.setWordWrap(True)
        self.survival_event_coding_label.setObjectName('MutedLabel')
        survival_target_layout.addWidget(self.survival_event_coding_label)

        self.survival_target_widget.setVisible(False)
        file_layout.addWidget(self.survival_target_widget)

        self._update_file_selection_for_mode()
        
        # Column Removal: selector row with Add, then list + Unselect column.
        # Extra page height goes into the list; buttons stay small and fully visible.
        column_removal_group = QGroupBox("Column Removal")
        column_removal_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        column_removal_layout = QVBoxLayout(column_removal_group)
        column_removal_layout.setSpacing(8)
        column_removal_layout.setContentsMargins(10, 8, 10, 10)

        _cr_row_h = 34
        _cr_btn_w = 112
        _cr_btn_h = 34
        _cr_list_min_h = 100

        select_column_label = QLabel('Select Column:')
        select_column_label.setFont(QFont('Arial', 10))
        select_column_label.setObjectName('FieldLabel')
        configure_flex_label(select_column_label, 'Select Column:')
        select_column_label.setMinimumHeight(_cr_row_h)
        select_column_label.setMaximumHeight(_cr_row_h)

        self.column_combo = QComboBox()
        configure_flex_combo(self.column_combo, height=_cr_row_h, floor=COMBO_FLOOR)
        install_combo_popup_theme(self.column_combo)

        def _style_cr_btn(bg: str, hover: str) -> str:
            return f"""
                QPushButton {{
                    background-color: {bg};
                    color: white;
                    border: none;
                    border-radius: 5px;
                    font-size: 13px;
                    font-weight: bold;
                    padding: 4px 8px;
                    min-height: 0px;
                }}
                QPushButton:hover {{ background-color: {hover}; }}
                QPushButton:disabled {{
                    background-color: #bdc3c7;
                    color: #7f8c8d;
                }}
            """

        add_column_btn = QPushButton('Add to list')
        add_column_btn.setFixedSize(_cr_btn_w, _cr_btn_h)
        add_column_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        add_column_btn.setStyleSheet(_style_cr_btn('#27ae60', '#229954'))
        add_column_btn.clicked.connect(self._add_column_to_removal_list)

        remove_column_btn = QPushButton('Unselect')
        remove_column_btn.setFixedSize(_cr_btn_w, _cr_btn_h)
        remove_column_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        remove_column_btn.setStyleSheet(_style_cr_btn('#e74c3c', '#c0392b'))
        remove_column_btn.clicked.connect(self._remove_column_from_removal_list)

        clear_columns_btn = QPushButton('Delete')
        clear_columns_btn.setFixedSize(_cr_btn_w, _cr_btn_h)
        clear_columns_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        clear_columns_btn.setStyleSheet(_style_cr_btn('#95a5a6', '#7f8c8d'))
        clear_columns_btn.clicked.connect(self._remove_all_column_selections)
        # All tasks: Unselect is enough; Delete (clear-all) is hidden.
        self.column_removal_delete_btn = clear_columns_btn
        clear_columns_btn.setVisible(not self._column_removal_hides_delete_button())

        self.selected_columns_list = QListWidget()
        self.selected_columns_list.setMinimumHeight(_cr_list_min_h)
        self.selected_columns_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Add sits on the selector row (it acts on the chosen column); same
        # spacing as the list row so it lines up above Unselect.
        selector_row = QHBoxLayout()
        selector_row.setSpacing(8)
        selector_row.addWidget(select_column_label, 0, Qt.AlignVCenter)
        selector_row.addWidget(self.column_combo, 1, Qt.AlignVCenter)
        selector_row.addWidget(add_column_btn, 0, Qt.AlignVCenter)
        column_removal_layout.addLayout(selector_row)

        list_and_actions = QHBoxLayout()
        list_and_actions.setSpacing(8)
        list_and_actions.addWidget(self.selected_columns_list, 1)

        list_action_col = QVBoxLayout()
        list_action_col.setSpacing(6)
        list_action_col.setContentsMargins(0, 0, 0, 0)
        list_action_col.addWidget(remove_column_btn, 0, Qt.AlignTop)
        list_action_col.addWidget(clear_columns_btn, 0, Qt.AlignTop)
        list_action_col.addStretch(1)
        list_and_actions.addLayout(list_action_col, 0)

        column_removal_layout.addLayout(list_and_actions, 1)

        # Sit Column Removal directly under Clear/hints (use the gap the user pointed out).
        file_layout.addWidget(column_removal_group, 1)
        file_layout.setSpacing(8)
        
        # Status messages: label detection (above) and class imbalance (below)
        status_column = QVBoxLayout()
        status_column.setSpacing(2)
        self.auto_save_status_label = QLabel("")
        self.auto_save_status_label.setStyleSheet("color: #6c5ce7; font-size: 12px; font-weight: bold; margin-top: 4px;")
        self.auto_save_status_label.setAlignment(Qt.AlignCenter)
        self.auto_save_status_label.setWordWrap(True)
        status_column.addWidget(self.auto_save_status_label)

        self.data_imbalance_status_label = QLabel("")
        self.data_imbalance_status_label.setAlignment(Qt.AlignCenter)
        self.data_imbalance_status_label.setWordWrap(True)
        self.data_imbalance_status_label.setVisible(False)
        status_column.addWidget(self.data_imbalance_status_label)

        status_row = QHBoxLayout()
        status_row.addStretch()
        status_row.addLayout(status_column, stretch=1)
        status_row.addStretch()
        file_layout.addLayout(status_row)

        file_group.setLayout(file_layout)
        layout.addWidget(file_group, 1)

        self.stacked_widget.addWidget(widget)
        

    """Data Cleaning Configuration Widget"""
    def _create_cleaning_method_card(self, method):
        """Compact single-select card (Survival-style row height)."""
        card = QWidget()
        card.setObjectName('MethodCardCompact')
        card.setMinimumHeight(42)
        card.setMaximumHeight(42)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(8, 4, 8, 4)
        card_layout.setSpacing(0)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        toggle = ToggleSwitch()
        self.cleaning_method_checkboxes[method] = toggle
        header_layout.addWidget(toggle, 0, Qt.AlignVCenter)

        summary = self.CLEANING_METHOD_SUMMARIES.get(
            method,
            'Outlier detection and data cleaning method.',
        )

        name_label = QLabel(format_gui_method_label(method, 'cleaning'))
        name_label.setObjectName('MethodNameMedium')
        name_label.setWordWrap(False)
        name_label.setToolTip(f'{method}\n{summary}')
        header_layout.addWidget(name_label, 1, Qt.AlignVCenter)

        info_btn = create_info_button(
            on_click=lambda checked, m=method: self.show_method_info(m),
        )
        header_layout.addWidget(info_btn, 0, Qt.AlignVCenter)

        card_layout.addWidget(header_widget)
        toggle.toggled.connect(
            lambda checked, m=method: self._on_cleaning_method_toggled(m, checked),
        )
        self.cleaning_method_row_widgets[method] = card
        return card

    def _sync_cleaning_cards_from_combo(self):
        if not hasattr(self, 'cleaning_method_checkboxes'):
            return
        feature_method = self._cleaning_combo_canonical()
        sample_method = self._sample_level_combo_canonical()
        for name, toggle in self.cleaning_method_checkboxes.items():
            if name in self.SAMPLE_LEVEL_CLEANING_METHODS:
                target = name == sample_method
            else:
                target = name == feature_method
            toggle.blockSignals(True)
            toggle.setChecked(target)
            toggle.blockSignals(False)

    def _set_cleaning_method(self, method):
        """Set the Feature-Level selection (or None). Independent of whatever
        Sample-Level method (if any) is currently also selected."""
        if not hasattr(self, 'clean_combo'):
            return
        self.clean_combo.blockSignals(True)
        if not self._set_cleaning_combo_index(method):
            self.clean_combo.blockSignals(False)
            return
        self.clean_combo.blockSignals(False)
        self._sync_cleaning_cards_from_combo()
        self._update_cleaning_advanced_controls_enabled()
        if self._is_outlier_cleaning_method():
            self.update_advanced_config_on_method_change()
        self._on_cleaning_method_changed_for_summary()

    def _set_sample_level_method(self, method):
        """Set the Sample-Level selection (or None). Independent of whatever
        Feature-Level method (if any) is currently also selected."""
        if not hasattr(self, 'sample_level_clean_combo'):
            return
        self.sample_level_clean_combo.blockSignals(True)
        if not self._set_sample_level_combo_index(method):
            self.sample_level_clean_combo.blockSignals(False)
            return
        self.sample_level_clean_combo.blockSignals(False)
        self._sync_cleaning_cards_from_combo()
        self._update_cleaning_advanced_controls_enabled()
        self._on_cleaning_method_changed_for_summary()

    def _on_cleaning_method_toggled(self, method, checked):
        is_sample_level = method in self.SAMPLE_LEVEL_CLEANING_METHODS
        setter = self._set_sample_level_method if is_sample_level else self._set_cleaning_method
        current = self._sample_level_combo_canonical() if is_sample_level else self._cleaning_combo_canonical()
        if checked:
            setter(method)
            return
        # Untoggling the active method in a section returns that section to
        # None; the other section's selection (if any) is left untouched.
        if current == method:
            setter(self.CLEANING_METHOD_NONE)

    def _update_cleaning_advanced_controls_enabled(self):
        """More Configs only for Feature-Level methods (Sample-Level is auto-tuned).
        Feature-Level and Sample-Level can both be active at once."""
        feature_level = self._is_feature_level_cleaning_method()
        sample_level = self._is_sample_level_cleaning_method()
        if hasattr(self, 'clean_btn'):
            self.clean_btn.setEnabled(feature_level)
            if not feature_level:
                self.clean_btn.setText('More Configs...')
        if hasattr(self, 'advanced_config_widget') and not feature_level:
            self.advanced_config_widget.setVisible(False)
            if hasattr(self, 'config_form'):
                while self.config_form.rowCount():
                    self.config_form.removeRow(0)
            self.config_widgets = {}
        if hasattr(self, 'cleaning_status_label'):
            if not feature_level and not sample_level:
                self.cleaning_status_label.setText(
                    'No cleaning method selected. Baseline hygiene still runs on Start Procedure.'
                )
            elif sample_level and feature_level:
                self.cleaning_status_label.setText(
                    'Feature-level masks outlier cells first; sample-level then drops any '
                    'still-flagged whole rows. Sample-level hyperparameters are selected '
                    'automatically (no More Configs).'
                )
            elif sample_level:
                self.cleaning_status_label.setText(
                    'Sample-level cleaning: hyperparameters are selected automatically '
                    'from backend ranges (no More Configs).'
                )
            elif feature_level:
                text = self.cleaning_status_label.text() or ''
                if (
                    'No cleaning method selected' in text
                    or 'selected automatically' in text
                ):
                    self.cleaning_status_label.clear()

    def _add_cleaning_section_group(self, parent_layout, section_title: str, methods: tuple):
        """Add one Survival-style section group with compact method cards."""
        section = QGroupBox(section_title)
        section.setObjectName('CompactSectionGroup')
        section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        section_layout = QVBoxLayout(section)
        section_layout.setSpacing(4)
        section_layout.setContentsMargins(6, 4, 6, 6)

        hint = self.CLEANING_GUI_SECTION_HINTS.get(section_title, '')
        if hint:
            hint_label = QLabel(hint)
            hint_label.setObjectName('MutedLabel')
            hint_label.setWordWrap(True)
            hint_label.setStyleSheet('font-size: 10px; padding: 0 2px 2px 2px;')
            section_layout.addWidget(hint_label)

        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        grid.setContentsMargins(0, 0, 0, 0)
        for idx, method in enumerate(methods):
            grid.addWidget(self._create_cleaning_method_card(method), idx // 2, idx % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        section_layout.addWidget(grid_host)

        parent_layout.addWidget(section)
        self.cleaning_section_widgets[section_title] = section
        return section

    def create_data_cleaning_widget(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 8, 12, 8)

        self.cleaning_method_checkboxes = {}
        self.cleaning_method_row_widgets = {}
        self.cleaning_section_widgets = {}

        # Hidden combos keep existing pipeline/state logic unchanged. Feature-
        # Level and Sample-Level are independent selections (not mutually
        # exclusive), so each gets its own combo.
        self.clean_combo = QComboBox()
        populate_gui_method_combo(
            self.clean_combo,
            [self.CLEANING_METHOD_NONE, *self.FEATURE_LEVEL_CLEANING_METHODS],
            'cleaning',
            preferred=self.CLEANING_METHOD_NONE,
        )
        self.clean_combo.setVisible(False)
        layout.addWidget(self.clean_combo)

        self.sample_level_clean_combo = QComboBox()
        populate_gui_method_combo(
            self.sample_level_clean_combo,
            [self.CLEANING_METHOD_NONE, *self.SAMPLE_LEVEL_CLEANING_METHODS],
            'cleaning',
            preferred=self.CLEANING_METHOD_NONE,
        )
        self.sample_level_clean_combo.setVisible(False)
        layout.addWidget(self.sample_level_clean_combo)

        # Feature-Level section, then its "More Configs" button/panel on one
        # row (panel opens beside the button, not under it), then Sample-Level.
        self._add_cleaning_section_group(layout, 'Feature-Level Methods', self.FEATURE_LEVEL_CLEANING_METHODS)

        self.cleaning_params = {}
        self.config_widgets = {}

        configs_row = QWidget()
        configs_row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        configs_row_layout = QHBoxLayout(configs_row)
        configs_row_layout.setContentsMargins(0, 0, 0, 0)
        configs_row_layout.setSpacing(8)
        configs_row_layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.clean_btn = QPushButton('More Configs...')
        self.clean_btn.setObjectName('ConfigButton')
        self.clean_btn.setFixedSize(160, 34)
        self.clean_btn.clicked.connect(self.toggle_advanced_config)
        configs_row_layout.addWidget(
            self.clean_btn, 0, Qt.AlignLeft | Qt.AlignVCenter,
        )

        self.advanced_config_widget = QWidget()
        self.advanced_config_widget.setObjectName('AdvancedConfigPanel')
        self.advanced_config_widget.setVisible(False)
        self.advanced_config_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed,
        )
        advanced_layout = QVBoxLayout(self.advanced_config_widget)
        advanced_layout.setSpacing(2)
        advanced_layout.setContentsMargins(6, 2, 6, 2)

        self.config_form = QFormLayout()
        self.config_form.setLabelAlignment(Qt.AlignLeft)
        self.config_form.setFormAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.config_form.setSpacing(2)
        self.config_form.setContentsMargins(0, 0, 0, 0)
        advanced_layout.addLayout(self.config_form)

        # Button stays left; panel grows beside it for Threshold + note.
        configs_row_layout.addWidget(
            self.advanced_config_widget, 1, Qt.AlignLeft | Qt.AlignVCenter,
        )
        layout.addWidget(configs_row)

        self._add_cleaning_section_group(layout, 'Sample-Level Methods', self.SAMPLE_LEVEL_CLEANING_METHODS)

        self._sync_cleaning_cards_from_combo()
        self._update_cleaning_advanced_controls_enabled()

        self.cleaning_status_label = QLabel(
            'No cleaning method selected. Baseline hygiene still runs on Start Procedure.'
        )
        self.cleaning_status_label.setObjectName('MutedLabel')
        self.cleaning_status_label.setAlignment(Qt.AlignCenter)
        self.cleaning_status_label.setWordWrap(True)
        layout.addWidget(self.cleaning_status_label)

        self._create_exact_duplicate_rows_group(layout)
        self._create_correlation_analysis_group(layout)
        self._create_excessive_missing_drop_group(layout)

        layout.addStretch()

        self.stacked_widget.addWidget(widget)
        # Apply mode visibility (e.g. hide Sample-Level in clustering) if mode already set
        if hasattr(self, 'current_mode'):
            self._update_cleaning_combo_for_mode()

    def _create_exact_duplicate_rows_group(self, parent_layout) -> None:
        """Baseline hygiene: exact duplicate rows (ID included when present)."""
        group = QGroupBox('Exact Duplicate Rows')
        group.setObjectName('exact_duplicate_rows_group')
        group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        group_layout = QVBoxLayout()
        group_layout.setSpacing(6)
        group_layout.setContentsMargins(8, 6, 8, 6)

        desc = QLabel(
            'Removes rows that match on every column, including the record ID when '
            'one is selected. Without an ID, identical feature–outcome patterns are '
            'treated as duplicates, which can shrink low-dimensional discrete data '
            'and change class prevalence — Start Procedure will ask before a large drop.'
        )
        desc.setObjectName('MutedLabel')
        desc.setWordWrap(True)
        desc.setStyleSheet('font-size: 10px; padding: 0 2px 2px 2px;')
        group_layout.addWidget(desc)

        toggle_row = QHBoxLayout()
        toggle_row.setContentsMargins(0, 0, 0, 0)
        toggle_row.setSpacing(8)
        self.remove_exact_duplicate_rows_checkbox = ToggleSwitch()
        self.remove_exact_duplicate_rows_checkbox.setChecked(True)
        toggle_row.addWidget(self.remove_exact_duplicate_rows_checkbox, 0, Qt.AlignVCenter)
        toggle_label = QLabel('Remove exact duplicate rows')
        toggle_label.setFont(QFont('Arial', 9, QFont.Bold))
        toggle_row.addWidget(toggle_label, 0, Qt.AlignVCenter)
        toggle_row.addStretch(1)
        group_layout.addLayout(toggle_row)

        group.setLayout(group_layout)
        parent_layout.addWidget(group)
        self.exact_duplicate_rows_group = group

    def _create_correlation_analysis_group(self, parent_layout) -> None:
        """Optional feature-feature correlation filter (chosen here; fitted inside CV as a pipeline step)."""
        correlation_group = QGroupBox('Correlation Analysis')
        correlation_group.setObjectName('correlation_analysis_group')
        correlation_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        group_layout = QVBoxLayout()
        group_layout.setSpacing(6)
        group_layout.setContentsMargins(8, 6, 8, 6)

        corr_desc = QLabel(
            'Detects feature pairs with correlation above a threshold, and within each '
            'correlated pair keeps only the one most associated with the outcome, '
            'removing the rest.'
        )
        corr_desc.setObjectName('MutedLabel')
        corr_desc.setWordWrap(True)
        corr_desc.setStyleSheet('font-size: 10px; padding: 0 2px 2px 2px;')
        group_layout.addWidget(corr_desc)

        correlation_layout = QHBoxLayout()
        correlation_layout.setSpacing(8)
        correlation_layout.setContentsMargins(0, 0, 0, 0)

        corr_toggle_row = QWidget()
        corr_toggle_layout = QHBoxLayout(corr_toggle_row)
        corr_toggle_layout.setContentsMargins(0, 0, 0, 0)
        corr_toggle_layout.setSpacing(8)

        self.correlation_analysis_checkbox = ToggleSwitch()
        self.correlation_analysis_checkbox.setChecked(False)
        self.correlation_analysis_checkbox.toggled.connect(
            self._toggle_correlation_controls_enabled
        )
        corr_toggle_layout.addWidget(self.correlation_analysis_checkbox, 0, Qt.AlignVCenter)

        corr_label = QLabel('Enable correlation analysis')
        corr_label.setFont(QFont('Arial', 9, QFont.Bold))
        corr_toggle_layout.addWidget(corr_label, 0, Qt.AlignVCenter)
        correlation_layout.addWidget(corr_toggle_row)
        correlation_layout.addStretch(1)

        method_label = QLabel('Correlation Method:')
        method_label.setObjectName('FieldLabel')
        method_label.setFont(QFont('Arial', 9))
        method_label.setAlignment(Qt.AlignCenter)

        self.correlation_method_combo = QComboBox()
        self.correlation_method_combo.addItems(['Pearson', 'Spearman'])
        self.correlation_method_combo.setCurrentText('Pearson')
        self.correlation_method_combo.setFixedSize(120, 28)
        self.correlation_method_combo.currentIndexChanged.connect(
            lambda _idx: self._refresh_selected_configuration_for_correlation(),
        )

        self.correlation_info_btn = create_info_button(
            on_click=lambda checked: self.show_correlation_method_info(
                self.correlation_method_combo.currentText().lower()
            ),
        )

        correlation_layout.addWidget(method_label)
        correlation_layout.addWidget(self.correlation_method_combo)
        correlation_layout.addWidget(self.correlation_info_btn)
        correlation_layout.addStretch(1)

        threshold_label = QLabel('Correlation Threshold:')
        threshold_label.setObjectName('FieldLabel')
        threshold_label.setFont(QFont('Arial', 9))
        threshold_label.setAlignment(Qt.AlignCenter)

        self.correlation_threshold_spin = QDoubleSpinBox()
        self.correlation_threshold_spin.setRange(0.0, 1.0)
        self.correlation_threshold_spin.setSingleStep(0.05)
        self.correlation_threshold_spin.setValue(0.99)
        self.correlation_threshold_spin.setDecimals(3)
        self.correlation_threshold_spin.setFixedSize(88, 28)
        self.correlation_threshold_spin.valueChanged.connect(
            lambda _value: self._refresh_selected_configuration_for_correlation(),
        )

        correlation_layout.addWidget(threshold_label)
        correlation_layout.addWidget(self.correlation_threshold_spin)
        correlation_layout.addStretch(1)

        group_layout.addLayout(correlation_layout)

        correlation_group.setLayout(group_layout)
        parent_layout.addWidget(correlation_group)
        self.correlation_analysis_group = correlation_group
        self._toggle_correlation_controls_enabled(False)
        self._update_correlation_analysis_for_mode()

    def _create_excessive_missing_drop_group(self, parent_layout) -> None:
        """
        Drop a column/row once too much of it is missing or outlier-flagged.

        Always visible (unlike the per-method 'More Configs' panel) since it
        applies regardless of cleaning method, including None, where it only
        sees genuinely missing values. Percentage-based and off by default;
        never auto-tuned, never silently overridden by table size.
        """
        group = QGroupBox('Missing / Outlier Threshold')
        group.setObjectName('excessive_missing_drop_group')
        group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        group_layout = QVBoxLayout()
        group_layout.setSpacing(6)
        group_layout.setContentsMargins(8, 6, 8, 6)

        desc = QLabel(
            'Drops a column/row once more than this percentage of its values '
            'are missing or outliers. Columns are decided from training data '
            'and dropped everywhere; rows are judged on their own and dropped '
            'from train, test, and external alike.'
        )
        desc.setObjectName('MutedLabel')
        desc.setWordWrap(True)
        desc.setStyleSheet('font-size: 10px; padding: 0 2px 2px 2px;')
        group_layout.addWidget(desc)

        def _make_row(label_text, toggle_attr, spin_attr, toggle_slot):
            row_layout = QHBoxLayout()
            row_layout.setSpacing(8)
            row_layout.setContentsMargins(0, 0, 0, 0)

            toggle_row = QWidget()
            toggle_layout = QHBoxLayout(toggle_row)
            toggle_layout.setContentsMargins(0, 0, 0, 0)
            toggle_layout.setSpacing(8)
            toggle = ToggleSwitch()
            toggle.setChecked(False)
            setattr(self, toggle_attr, toggle)
            toggle_layout.addWidget(toggle, 0, Qt.AlignVCenter)
            label = QLabel(label_text)
            label.setFont(QFont('Arial', 9, QFont.Bold))
            toggle_layout.addWidget(label, 0, Qt.AlignVCenter)
            row_layout.addWidget(toggle_row, 0, Qt.AlignVCenter)
            row_layout.addStretch(1)

            # Threshold label + spin share one wrapper (same pattern as
            # toggle_row above) so both are vertically centered together,
            # rather than each being independently centered within the
            # taller outer row (which could still look misaligned by a
            # pixel or two depending on each widget's own size hint).
            threshold_row = QWidget()
            threshold_layout = QHBoxLayout(threshold_row)
            threshold_layout.setContentsMargins(0, 0, 0, 0)
            threshold_layout.setSpacing(8)

            pct_label = QLabel('Threshold (%):')
            pct_label.setObjectName('FieldLabel')
            pct_label.setFont(QFont('Arial', 9))
            pct_label.setAlignment(Qt.AlignCenter)
            threshold_layout.addWidget(pct_label, 0, Qt.AlignVCenter)

            spin = QDoubleSpinBox()
            spin.setRange(1.0, 100.0)
            spin.setSingleStep(5.0)
            spin.setValue(50.0)
            spin.setDecimals(0)
            spin.setFixedSize(88, 28)
            spin.setEnabled(False)
            setattr(self, spin_attr, spin)
            threshold_layout.addWidget(spin, 0, Qt.AlignVCenter)
            row_layout.addWidget(threshold_row, 0, Qt.AlignVCenter)
            row_layout.addStretch(1)

            toggle.toggled.connect(toggle_slot)
            group_layout.addLayout(row_layout)

        _make_row(
            'Drop columns with excessive missing/outlier values',
            'col_missing_drop_checkbox', 'col_missing_pct_spin',
            self._toggle_col_missing_drop_enabled,
        )
        _make_row(
            'Drop rows with excessive missing/outlier values',
            'row_missing_drop_checkbox', 'row_missing_pct_spin',
            self._toggle_row_missing_drop_enabled,
        )

        group.setLayout(group_layout)
        parent_layout.addWidget(group)
        self.excessive_missing_drop_group = group

    def _toggle_col_missing_drop_enabled(self, enabled: bool) -> None:
        spin = getattr(self, 'col_missing_pct_spin', None)
        if spin is not None:
            spin.setEnabled(bool(enabled))

    def _toggle_row_missing_drop_enabled(self, enabled: bool) -> None:
        spin = getattr(self, 'row_missing_pct_spin', None)
        if spin is not None:
            spin.setEnabled(bool(enabled))

    def _collect_missing_drop_kwargs(self) -> dict:
        """Row/column excessive-missing kwargs for run_data_cleaning, collected
        unconditionally (unlike _collect_cleaning_kwargs) since this setting
        applies regardless of cleaning method, including None."""
        row_cb = getattr(self, 'row_missing_drop_checkbox', None)
        row_spin = getattr(self, 'row_missing_pct_spin', None)
        col_cb = getattr(self, 'col_missing_drop_checkbox', None)
        col_spin = getattr(self, 'col_missing_pct_spin', None)
        return {
            'row_missing_pct_enabled': bool(row_cb.isChecked()) if row_cb is not None else False,
            'row_missing_pct': float(row_spin.value()) if row_spin is not None else 50.0,
            'col_missing_pct_enabled': bool(col_cb.isChecked()) if col_cb is not None else False,
            'col_missing_pct': float(col_spin.value()) if col_spin is not None else 50.0,
        }

    def _toggle_correlation_controls_enabled(self, enabled: bool) -> None:
        """Enable or disable correlation method/threshold when optional analysis is off."""
        for widget_name in (
            'correlation_method_combo',
            'correlation_threshold_spin',
            'correlation_info_btn',
        ):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setEnabled(enabled)
        self._refresh_selected_configuration_for_correlation()

    def _refresh_selected_configuration_for_correlation(self) -> None:
        """Keep Selected Configuration in sync with Data Cleaning correlation controls."""
        ht = getattr(self, 'hyperparameter_tuning_gui', None)
        if ht is not None and hasattr(ht, 'refresh_selected_configuration_table'):
            ht.refresh_selected_configuration_table()

    def _update_correlation_analysis_for_mode(self) -> None:
        group = getattr(self, 'correlation_analysis_group', None)
        if group is None:
            return
        is_clustering = self.current_mode == 'clustering'
        group.setVisible(not is_clustering)
        if is_clustering:
            corr_cb = getattr(self, 'correlation_analysis_checkbox', None)
            if corr_cb is not None and corr_cb.isChecked():
                corr_cb.blockSignals(True)
                corr_cb.setChecked(False)
                corr_cb.blockSignals(False)
                self._toggle_correlation_controls_enabled(False)

    
    """Change the default configuration text based on selected method"""
    def create_imputation_widget(self):
        """Create the imputation configuration widget"""
        # Delegate to ImputationGUI module
        self.imputation_gui.create_imputation_widget()
        
        # Make imputation GUI attributes accessible from main GUI for backward compatibility
        self.imp_method_checkboxes = self.imputation_gui.imp_method_checkboxes
        self.imp_method_name_labels = self.imputation_gui.imp_method_name_labels
        self.imp_method_config_widgets = self.imputation_gui.imp_method_config_widgets
        self.imp_method_info_buttons = self.imputation_gui.imp_method_info_buttons
        self.imp_method_config_buttons = self.imputation_gui.imp_method_config_buttons
        # Note: imputation_configs is accessed via property that uses parent's imputation_configs
        

    """Create Scaling Configuration Widget"""
    def create_scaling_widget(self):
        """Create the scaling configuration widget"""
        # Delegate to ScalingGUI module
        self.scaling_gui.create_scaling_widget()
        
        # Make scaling GUI attributes accessible from main GUI for backward compatibility
        self.scaling_method_checkboxes = self.scaling_gui.scaling_method_checkboxes
        self.scaling_method_name_labels = self.scaling_gui.scaling_method_name_labels
        self.scaling_method_config_widgets = self.scaling_gui.scaling_method_config_widgets
        self.scaling_method_info_buttons = self.scaling_gui.scaling_method_info_buttons
        self.scaling_method_config_buttons = self.scaling_gui.scaling_method_config_buttons
        # Note: scaling_configs is accessed via property that uses parent's scaling_configs
        


    """Feature Selection Configuration"""
    def create_feature_selection_widget(self):
        """Create the feature selection configuration widget"""
        self.feature_method_checkboxes = {}
        self.feature_method_name_labels = {}
        self.feature_method_config_widgets = {}
        self.feature_method_config_buttons = {}
        self.feature_method_param_widgets = {}
        return self.feature_selection_gui.create_feature_selection_widget()

    def create_dimensionality_reduction_widget(self):
        """Classification / Clustering / Regression Dimensionality Reduction step page."""
        return self.feature_selection_gui.create_clustering_dimensionality_reduction_widget()
    
    def create_regressors_widget(self):
        """Create the regressors configuration widget"""
        self.regressors_gui.create_regressors_widget()

        self.regressor_checkboxes = self.regressors_gui.regressor_checkboxes
        self.regressor_name_labels = self.regressors_gui.regressor_name_labels
        self.regressor_config_widgets = self.regressors_gui.regressor_config_widgets
        self.regressor_info_buttons = self.regressors_gui.regressor_info_buttons
        self.regressor_config_buttons = self.regressors_gui.regressor_config_buttons
        self.regressors_scroll_area = self.regressors_gui.regressors_scroll_area

    def create_survival_models_widget(self):
        """Create the survival models configuration widget (Survival Analysis mode)."""
        self.survival_gui.create_survival_models_widget()

        self.survival_checkboxes = self.survival_gui.survival_checkboxes
        self.survival_name_labels = self.survival_gui.survival_name_labels
        self.survival_info_buttons = self.survival_gui.survival_info_buttons
        self.survival_config_buttons = self.survival_gui.survival_config_buttons
        self.survival_config_widgets = self.survival_gui.survival_config_widgets
        self.survival_scroll_area = self.survival_gui.survival_scroll_area

    def create_survival_descriptive_widget(self):
        """Create the descriptive models widget (Survival Analysis mode)."""
        self.survival_gui.create_survival_descriptive_widget()

        self.survival_checkboxes = self.survival_gui.survival_checkboxes
        self.survival_name_labels = self.survival_gui.survival_name_labels
        self.survival_info_buttons = self.survival_gui.survival_info_buttons
        self.survival_config_buttons = self.survival_gui.survival_config_buttons
        self.survival_config_widgets = self.survival_gui.survival_config_widgets
        self.survival_scroll_area = self.survival_gui.survival_scroll_area

    def create_clustering_models_widget(self):
        """Create the clustering models configuration widget (Clustering mode)."""
        self.clustering_gui.create_clustering_models_widget()

        self.clustering_checkboxes = self.clustering_gui.clustering_checkboxes
        self.clustering_name_labels = self.clustering_gui.clustering_name_labels
        self.clustering_info_buttons = self.clustering_gui.clustering_info_buttons
        self.clustering_scroll_area = self.clustering_gui.clustering_scroll_area

    def create_hyperparameter_tuning_widget(self):
        # Delegate to HyperparameterTuningGUI module
        self.hyperparameter_tuning_gui.create_hyperparameter_tuning_widget()
        
    def create_results_widget(self):
        # Delegate to ResultsGUI module
        self.results_gui.create_results_widget()
        
    def generate_pipeline_combinations(self):
        """Generate all possible pipeline combinations based on user selections"""
        combinations = []
        
        # Get selected methods from each section
        # Data cleaning uses combo box (single selection)
        selected_cleaning = [self._cleaning_combo_canonical()] if self._cleaning_combo_canonical() else []
        
        # Other sections use checkboxes (multiple selection)
        selected_imputation = [name for name, cb in self.imp_method_checkboxes.items() if cb.isChecked()]
        selected_scaling = [name for name, cb in self.scaling_method_checkboxes.items() if cb.isChecked()]
        selected_feature_selection = [name for name, cb in self.feature_method_checkboxes.items() if cb.isChecked()]
        selected_classifiers = [name for name, cb in self.classifier_checkboxes.items() if cb.isChecked()]
        
        # Check if any section has no selections
        if not selected_cleaning or not selected_imputation or not selected_scaling or not selected_feature_selection or not selected_classifiers:
            return []
        
        # Generate combinations with specific strategies and parameters
        for cleaning in selected_cleaning:
            for imputation in selected_imputation:
                # Handle imputation with strategies
                if imputation == 'simple':
                    # Generate combinations for each simple imputation strategy
                    strategies = ['mean', 'median', 'most_frequent', 'constant']
                    for strategy in strategies:
                        for scaling in selected_scaling:
                            # Handle scaling with parameters
                            if scaling == 'PowerTransformer':
                                methods = ['yeo-johnson', 'box-cox']
                                for method in methods:
                                    for feature_selection in selected_feature_selection:
                                        for classifier in selected_classifiers:
                                            combination = {
                                                'cleaning': cleaning,
                                                'imputation': imputation,
                                                'imputation_strategy': strategy,
                                                'scaling': scaling,
                                                'scaling_method': method,
                                                'feature_selection': feature_selection,
                                                'classifier': classifier,
                                                'id': f"{cleaning}_{imputation}_{strategy}_{scaling}_{method}_{feature_selection}_{classifier}"
                                            }
                                            combinations.append(combination)
                            elif scaling == 'QuantileTransformer':
                                output_dists = ['normal', 'uniform']
                                for output_dist in output_dists:
                                    for feature_selection in selected_feature_selection:
                                        for classifier in selected_classifiers:
                                            combination = {
                                                'cleaning': cleaning,
                                                'imputation': imputation,
                                                'imputation_strategy': strategy,
                                                'scaling': scaling,
                                                'scaling_output_dist': output_dist,
                                                'feature_selection': feature_selection,
                                                'classifier': classifier,
                                                'id': f"{cleaning}_{imputation}_{strategy}_{scaling}_{output_dist}_{feature_selection}_{classifier}"
                                            }
                                            combinations.append(combination)
                            elif scaling == 'Normalizer':
                                norms = ['l2', 'l1', 'max']
                                for norm in norms:
                                    for feature_selection in selected_feature_selection:
                                        for classifier in selected_classifiers:
                                            combination = {
                                                'cleaning': cleaning,
                                                'imputation': imputation,
                                                'imputation_strategy': strategy,
                                                'scaling': scaling,
                                                'scaling_norm': norm,
                                                'feature_selection': feature_selection,
                                                'classifier': classifier,
                                                'id': f"{cleaning}_{imputation}_{strategy}_{scaling}_{norm}_{feature_selection}_{classifier}"
                                            }
                                            combinations.append(combination)
                            else:
                                # Standard scaling methods without parameters
                                for feature_selection in selected_feature_selection:
                                    for classifier in selected_classifiers:
                                        combination = {
                                            'cleaning': cleaning,
                                            'imputation': imputation,
                                            'imputation_strategy': strategy,
                                            'scaling': scaling,
                                            'feature_selection': feature_selection,
                                            'classifier': classifier,
                                            'id': f"{cleaning}_{imputation}_{strategy}_{scaling}_{feature_selection}_{classifier}"
                                        }
                                        combinations.append(combination)
                else:
                    # Non-simple imputation methods
                    for scaling in selected_scaling:
                        # Handle scaling with parameters
                        if scaling == 'PowerTransformer':
                            methods = ['yeo-johnson', 'box-cox']
                            for method in methods:
                                for feature_selection in selected_feature_selection:
                                    for classifier in selected_classifiers:
                                        combination = {
                                            'cleaning': cleaning,
                                            'imputation': imputation,
                                            'scaling': scaling,
                                            'scaling_method': method,
                                            'feature_selection': feature_selection,
                                            'classifier': classifier,
                                            'id': f"{cleaning}_{imputation}_{scaling}_{method}_{feature_selection}_{classifier}"
                                        }
                                        combinations.append(combination)
                        elif scaling == 'QuantileTransformer':
                            output_dists = ['normal', 'uniform']
                            for output_dist in output_dists:
                                for feature_selection in selected_feature_selection:
                                    for classifier in selected_classifiers:
                                        combination = {
                                            'cleaning': cleaning,
                                            'imputation': imputation,
                                            'scaling': scaling,
                                            'scaling_output_dist': output_dist,
                                            'feature_selection': feature_selection,
                                            'classifier': classifier,
                                            'id': f"{cleaning}_{imputation}_{scaling}_{output_dist}_{feature_selection}_{classifier}"
                                        }
                                        combinations.append(combination)
                        elif scaling == 'Normalizer':
                            norms = ['l2', 'l1', 'max']
                            for norm in norms:
                                for feature_selection in selected_feature_selection:
                                    for classifier in selected_classifiers:
                                        combination = {
                                            'cleaning': cleaning,
                                            'imputation': imputation,
                                            'scaling': scaling,
                                            'scaling_norm': norm,
                                            'feature_selection': feature_selection,
                                            'classifier': classifier,
                                            'id': f"{cleaning}_{imputation}_{scaling}_{norm}_{feature_selection}_{classifier}"
                                        }
                                        combinations.append(combination)
                        else:
                            # Standard scaling methods without parameters
                            for feature_selection in selected_feature_selection:
                                for classifier in selected_classifiers:
                                    combination = {
                                        'cleaning': cleaning,
                                        'imputation': imputation,
                                        'scaling': scaling,
                                        'feature_selection': feature_selection,
                                        'classifier': classifier,
                                        'id': f"{cleaning}_{imputation}_{scaling}_{feature_selection}_{classifier}"
                                    }
                                    combinations.append(combination)
        
        return combinations
        
    def display_pipeline_combinations(self):
        # Delegate to ResultsGUI module
        self.results_gui.display_pipeline_combinations()
    
    def show_selected_results(self):
        # Delegate to ResultsGUI module
        self.results_gui.show_selected_results()
    
    def clear_results(self, show_placeholder=True, preserve_file=False):
        # Delegate to ResultsGUI module
        self.results_gui.clear_results(show_placeholder, preserve_file)
    
    def clear_results_with_placeholder(self):
        # Delegate to ResultsGUI module
        self.results_gui.clear_results_with_placeholder()
    
    def show_full_csv_file(self):
        # Delegate to ResultsGUI module
        self.results_gui.show_full_csv_file()
    
    def select_results_directory(self):
        """Select a directory containing pipeline results"""
        try:
            directory = QFileDialog.getExistingDirectory(
                self, 
                "Select Results Directory", 
                "",
                QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
            )
            
            if directory:
                # Check if the directory contains pipeline results
                if self._validate_results_directory(directory):
                    self.results_dir_display.setText(directory)
                    self.current_results_dir_label.setText(f"Current: {os.path.basename(directory)}")
                    self.current_results_dir_label.setStyleSheet("""
                        font-size: 10px;
                        color: #28a745;
                        font-weight: bold;
                    """)
                    QMessageBox.information(self, "Success", f"Results directory selected: {directory}")
                else:
                    QMessageBox.warning(self, "Invalid Directory", 
                                      "Selected directory does not contain valid pipeline results.\n"
                                      "Please select a directory containing Final_Results.csv or JSON result files.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to select directory: {str(e)}")
    
    def select_results_file(self):
        # Delegate to ResultsGUI module
        self.results_gui.select_results_file()
    
    def clear_results_file(self):
        # Delegate to ResultsGUI module
        self.results_gui.clear_results_file()
    
    def _validate_results_directory(self, directory):
        """Validate if the directory contains pipeline results"""
        try:
            # Check for Final_Results.csv
            csv_file = os.path.join(directory, "Final_Results.csv")
            if os.path.exists(csv_file):
                return True
            
            # Survival exports: AFT coefficient JSON, PKL, or selected-features CSVs
            for item in os.listdir(directory):
                item_path = os.path.join(directory, item)
                if os.path.isdir(item_path) and model_dir_has_survival_exports(item_path):
                    return True

            return False
        except Exception as e:
            print(f"Error validating directory: {e}")
            return False
    
    def load_results_from_directory(self):
        """Load results from the selected directory"""
        try:
            selected_dir = self.results_dir_display.text().strip()
            
            if not selected_dir:
                QMessageBox.warning(self, "No Directory Selected", 
                                  "Please select a results directory first.")
                return
            
            if not os.path.exists(selected_dir):
                QMessageBox.warning(self, "Directory Not Found", 
                                  "Selected directory no longer exists.")
                return
            
            # Store the selected results directory
            self.results_dir = selected_dir
            
            # Switch to directory mode
            self.mode_combo.setCurrentText('Directory (Final_Results.csv)')
            
            # Clear any custom CSV file selection when switching to directory
            if hasattr(self, 'custom_csv_file'):
                self.custom_csv_file = None
                self.custom_csv_display.clear()
                self.current_csv_file_label.setText("Current: No custom CSV file selected")
                self.current_csv_file_label.setStyleSheet("""
                    font-size: 10px;
                    color: #6c757d;
                    font-style: italic;
                """)
            
            # Update the current directory indicator
            self.current_results_dir_label.setText(f"Current: {os.path.basename(selected_dir)} (Custom)")
            self.current_results_dir_label.setStyleSheet("""
                font-size: 10px;
                color: #6c5ce7;
                font-weight: bold;
            """)
            
            # Clear any existing results
            self.clear_results()
            
            # Show success message
            QMessageBox.information(self, "Success", 
                                  f"Results loaded from: {selected_dir}\n\n"
                                  "You can now use 'Show Results', 'Show All Results', or 'All Results in CSV File' "
                                  "to view the results from this directory.")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load results: {str(e)}")
    
    def filter_pipeline_results(self):
        """Filter pipeline results based on selected methods in combo boxes"""
        try:
            # Clear existing results using the proper method (don't show placeholder, preserve file)
            self.clear_results(show_placeholder=False, preserve_file=True)
            
            # Get selected methods from combo boxes
            selected_cleaning = self.cleaning_results_combo.currentText()
            selected_imputation = self.imputation_results_combo.currentText()
            selected_scaling = self.scaling_results_combo.currentText()
            selected_feature = self.feature_results_combo.currentText()
            selected_classifier = self.classifier_results_combo.currentText()
            
            # Check if we have a results file or directory available
            if not hasattr(self, 'results_file_path') and (not hasattr(self, 'output_dir') or not self.output_dir):
                no_results = QLabel("No results file selected. Please select a CSV file from 'Select Results File' section first.")
                no_results.setStyleSheet("""
                    font-size: 16px;
                    color: #dc3545;
                    text-align: center;
                    padding: 40px;
                """)
                no_results.setAlignment(Qt.AlignCenter)
                self.results_layout.addWidget(no_results)
                return
            
            # Always load CSV files, never load JSON files to prevent them from appearing below results
            pipeline_results = self.load_pipeline_results(show_csv=True, show_json=False)
            if getattr(self, 'current_mode', 'classification') == 'survival':
                try:
                    pipeline_results = self.results_gui._filter_descriptive_survival_from_results_display(
                        pipeline_results,
                    )
                except Exception:
                    pass
            
            if not pipeline_results:
                no_results = QLabel("No pipeline results found. Please run the pipeline first to generate results.")
                no_results.setStyleSheet("""
                    font-size: 16px;
                    color: #dc3545;
                    text-align: center;
                    padding: 40px;
                """)
                no_results.setAlignment(Qt.AlignCenter)
                self.results_layout.addWidget(no_results)
                return
            
            # Filter results based on selections
            filtered_results = []
            for result in pipeline_results:
                # Check if result matches the selected configuration
                if self.matches_selected_config(result, selected_cleaning, selected_imputation, 
                                              selected_scaling, selected_feature, selected_classifier):
                    filtered_results.append(result)
            
            if not filtered_results:
                # Show no filtered results message
                no_filtered = QLabel("No pipeline results match the selected configuration.")
                no_filtered.setStyleSheet("""
                    font-size: 16px;
                    color: #6c757d;
                    text-align: center;
                    padding: 40px;
                """)
                no_filtered.setAlignment(Qt.AlignCenter)
                self.results_layout.addWidget(no_filtered)
                return
            
            # Display filtered results with actual metrics
            for result in filtered_results:
                result_widget = self.create_result_widget(result)
                self.results_layout.addWidget(result_widget)
            
            # Show filter summary
            filter_summary = QLabel(f"Showing {len(filtered_results)} pipeline result(s) for the selected configuration")
            filter_summary.setStyleSheet("""
                font-size: 14px;
                color: #28a745;
                font-weight: bold;
                text-align: center;
                padding: 10px;
                margin-top: 10px;
            """)
            filter_summary.setAlignment(Qt.AlignCenter)
            self.results_layout.addWidget(filter_summary)
            
        except Exception as e:
            # Show error message
            error_label = QLabel(f"Error filtering results: {str(e)}")
            error_label.setStyleSheet("""
                font-size: 16px;
                color: #dc3545;
                text-align: center;
                padding: 40px;
            """)
            error_label.setAlignment(Qt.AlignCenter)
            self.results_layout.addWidget(error_label)
    
    def _get_imputation_strategy(self, combo):
        """Extract imputation strategy from combination"""
        return combo.get('imputation_strategy', 'median')
    
    def _get_scaling_method(self, combo):
        """Extract scaling method parameter from combination"""
        return combo.get('scaling_method', 'yeo-johnson')
    
    def _get_scaling_output_dist(self, combo):
        """Extract scaling output distribution parameter from combination"""
        return combo.get('scaling_output_dist', 'normal')
    
    def _get_scaling_norm(self, combo):
        """Extract scaling norm parameter from combination"""
        return combo.get('scaling_norm', 'l2')
    
    def load_pipeline_results(self, show_csv=True, show_json=True):
        # Delegate to ResultsGUI module
        return self.results_gui.load_pipeline_results(show_csv, show_json)
    
    def matches_selected_config(self, result, selected_cleaning, selected_imputation, 
                               selected_scaling, selected_feature, selected_classifier):
        # Delegate to ResultsGUI module
        return self.results_gui.matches_selected_config(result, selected_cleaning, selected_imputation,
                                                         selected_scaling, selected_feature, selected_classifier)
    
    def create_result_widget(self, result):
        # Delegate to ResultsGUI module
        return self.results_gui.create_result_widget(result)
    
    def show_result_details(self, result):
        # Delegate to ResultsGUI module
        self.results_gui.show_result_details(result)
    
    def export_selected_result(self, result):
        # Delegate to ResultsGUI module
        self.results_gui.export_selected_result(result)
    
    def create_combination_widget(self, combination):
        """Create a widget for displaying a pipeline combination"""
        widget = QWidget()
        widget.setStyleSheet("""
            QWidget {
                background-color: white;
                border: 2px solid #e9ecef;
                border-radius: 8px;
                padding: 15px;
            }
            QWidget:hover {
                border-color: #6c5ce7;
                background-color: #f8f9fa;
            }
        """)
        
        layout = QVBoxLayout(widget)
        layout.setSpacing(10)
        
        # Combination name
        combo_name = QLabel(combination['id'].replace('_', ' → '))
        combo_name.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #2d3436;
            padding: 5px;
        """)
        layout.addWidget(combo_name)
        
        # Detailed pipeline information
        pipeline_details = QLabel()
        details_text = f"Cleaning: {combination['cleaning']}"
        
        # Add imputation details
        if 'imputation_strategy' in combination:
            details_text += f" | Imputation: {combination['imputation']} ({combination['imputation_strategy']})"
        else:
            details_text += f" | Imputation: {combination['imputation']}"
        
        # Add scaling details
        if 'scaling_method' in combination:
            details_text += f" | Scaling: {combination['scaling']} ({combination['scaling_method']})"
        elif 'scaling_output_dist' in combination:
            details_text += f" | Scaling: {combination['scaling']} ({combination['scaling_output_dist']})"
        elif 'scaling_norm' in combination:
            details_text += f" | Scaling: {combination['scaling']} ({combination['scaling_norm']})"
        else:
            details_text += f" | Scaling: {combination['scaling']}"
        
        details_text += f" | Feature Selection: {combination['feature_selection']}"
        details_text += f" | Classifier: {combination['classifier']}"
        
        pipeline_details.setText(details_text)
        pipeline_details.setStyleSheet("""
            font-size: 12px;
            color: #6c757d;
            padding: 5px;
            background-color: #f8f9fa;
            border-radius: 4px;
        """)
        pipeline_details.setWordWrap(True)
        layout.addWidget(pipeline_details)
        
        # Results buttons
        results_layout = QHBoxLayout()
        results_layout.setSpacing(15)
        
        # Train Results button
        train_btn = QPushButton("Train Results")
        train_btn.setFixedSize(120, 45)
        train_btn.setStyleSheet("""
            QPushButton {
                background-color: #17a2b8;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #138496;
            }
        """)
        train_btn.clicked.connect(lambda: self.show_train_results(combination))
        results_layout.addWidget(train_btn)
        
        # Test Results button
        test_btn = QPushButton("Test Results")
        test_btn.setFixedSize(120, 45)
        test_btn.setStyleSheet("""
            QPushButton {
                background-color: #28a745;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #218838;
            }
        """)
        test_btn.clicked.connect(lambda: self.show_test_results(combination))
        results_layout.addWidget(test_btn)
        
        results_layout.addStretch()
        layout.addLayout(results_layout)
        
        return widget
        
    def show_train_results(self, combination):
        """Show training results for a combination"""
        # This would typically load from actual results file
        # For now, show sample metrics
        self.show_results_dialog(combination, "Train")
        
    def show_test_results(self, combination):
        """Show test results for a combination"""
        # This would typically load from actual results file
        # For now, show sample metrics
        self.show_results_dialog(combination, "Test")
        
    def show_results_dialog(self, combination, result_type):
        """Show results dialog with metrics"""
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{result_type} Results - {combination['id']}")
        dialog.setModal(False)
        dialog.setFixedSize(500, 400)
        
        layout = QVBoxLayout(dialog)
        
        # Title
        title = QLabel(f"{result_type} Results")
        title.setStyleSheet("""
            font-size: 20px;
            font-weight: bold;
            color: #2d3436;
            text-align: center;
            margin-bottom: 20px;
        """)
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Pipeline info
        pipeline_info = QLabel(f"Pipeline: {combination['id'].replace('_', ' → ')}")
        pipeline_info.setStyleSheet("""
            font-size: 14px;
            color: #6c757d;
            text-align: center;
            margin-bottom: 20px;
        """)
        pipeline_info.setAlignment(Qt.AlignCenter)
        layout.addWidget(pipeline_info)
        
        # Metrics display
        metrics_group = QGroupBox("Performance Metrics")
        
        metrics_layout = QVBoxLayout()
        metrics_layout.setSpacing(10)
        
        # Sample metrics (in real implementation, these would come from results file)
        metrics = [
            ("Accuracy", "0.85"),
            ("Recall", "0.82"),
            ("Specificity", "0.88"),
            ("AUC", "0.87")
        ]
        
        for metric_name, metric_value in metrics:
            metric_widget = QWidget()
            metric_layout = QHBoxLayout(metric_widget)
            metric_layout.setContentsMargins(0, 0, 0, 0)
            
            name_label = QLabel(f"{metric_name}:")
            name_label.setStyleSheet("""
                font-size: 14px;
                font-weight: bold;
                color: #2d3436;
                min-width: 100px;
            """)
            
            value_label = QLabel(metric_value)
            value_label.setStyleSheet("""
                font-size: 14px;
                color: #28a745;
                font-weight: bold;
            """)
            
            metric_layout.addWidget(name_label)
            metric_layout.addWidget(value_label)
            metric_layout.addStretch()
            
            metrics_layout.addWidget(metric_widget)
        
        metrics_group.setLayout(metrics_layout)
        layout.addWidget(metrics_group)
        
        # Close button
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        close_btn = QPushButton("Close")
        close_btn.setFixedSize(100, 35)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: #6c757d;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #5a6268;
            }
        """)
        close_btn.clicked.connect(dialog.accept)
        button_layout.addWidget(close_btn)
        
        layout.addLayout(button_layout)
        dialog.show()
        
    """Classifiers Configuration """
    def create_classifiers_widget(self):
        """Create the classifiers configuration widget"""
        self.classifiers_gui.create_classifiers_widget()

        self.classifier_checkboxes = self.classifiers_gui.classifier_checkboxes
        self.classifier_name_labels = self.classifiers_gui.classifier_name_labels
        self.classifier_config_widgets = self.classifiers_gui.classifier_config_widgets
        self.classifier_info_buttons = self.classifiers_gui.classifier_info_buttons
        self.classifier_config_buttons = self.classifiers_gui.classifier_config_buttons
        self.classifiers_scroll_area = self.classifiers_gui.classifiers_scroll_area
        # Note: classifier_configs is accessed via property on ClassifiersGUI

    def _show_import_screen_removed_columns(self, removed_columns) -> None:
        """Tell the user which columns the import screen dropped."""
        removed = [str(c) for c in (removed_columns or []) if str(c).strip()]
        if not removed or not hasattr(self, 'auto_save_status_label'):
            return
        shown = ', '.join(removed[:8])
        extra = f' (+{len(removed) - 8} more)' if len(removed) > 8 else ''
        self.auto_save_status_label.setStyleSheet(
            'color: #b26a00; font-size: 12px; font-weight: bold;',
        )
        self.auto_save_status_label.setText(
            f'Import screen removed {len(removed)} column(s): {shown}{extra}'
        )

    def load_file(self):
        """Browse for input file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            'Open Data File',
            '',
            'All Files (*);;CSV Files (*.csv);;Excel Files (*.xlsx)',
        )
        if file_path:
            self.input_file_path = file_path
            self.file_path_edit.setText(file_path)
            try:
                # Role is not known yet, so keep a later copy that may be the
                # outcome. The procedure screen drops it once the role is set.
                loader = DataLoader(file_path, drop_duplicate_content=False)
                df = loader()
                if df is not None:
                    self.df = df
                    self._loaded_df = df.copy()
                    self._train_screen_removed = list(loader.removed_columns)
                    # Populate label column dropdown with column names
                    self.populate_file_column_dropdowns(df)
                    self.auto_save_dataframe()
                    self._show_import_screen_removed_columns(self._train_screen_removed)
                    self._sync_data_description_button_enabled()
                    self._warn_external_column_mismatch()
                else:
                    # Check if it's an Excel file and provide specific error message
                    if file_path.lower().endswith('.xlsx'):
                        self.file_path_edit.setText('Failed to load Excel file. Please install openpyxl: pip install openpyxl')
                        QMessageBox.warning(self, "Excel File Error", 
                                          "Failed to load Excel file.\n\n"
                                          "This usually means the 'openpyxl' library is not installed.\n"
                                          "Please install it using: pip install openpyxl\n\n"
                                          "Then try loading the file again.")
                    else:
                        self.file_path_edit.setText('Failed to load file. Check file format and content.')
                        QMessageBox.warning(self, "File Loading Error", 
                                          "Failed to load the selected file.\n\n"
                                          "Please check:\n"
                                          "1. File format is supported (.csv or .xlsx)\n"
                                          "2. File is not corrupted\n"
                                          "3. File contains data")
                    self._sync_data_description_button_enabled()
            except Exception as e:
                error_msg = f"Error loading file: {str(e)}"
                self.file_path_edit.setText(error_msg)
                QMessageBox.critical(self, "File Loading Error", error_msg)
                self._sync_data_description_button_enabled()
    
    def populate_file_column_dropdowns(self, df):
        """Populate label/target and survival duration/event dropdowns from loaded data."""
        if df is None or df.empty:
            return

        column_names = list(df.columns)

        if hasattr(self, 'label_column_combo'):
            self.label_column_combo.clear()
            self.label_column_combo.addItems(column_names)

        if hasattr(self, 'duration_column_combo'):
            self.duration_column_combo.clear()
            self.duration_column_combo.addItems(column_names)

        if hasattr(self, 'event_column_combo'):
            self.event_column_combo.clear()
            self.event_column_combo.addItems(column_names)

        if hasattr(self, 'clustering_ground_truth_column_combo'):
            current_gt = self.clustering_ground_truth_column_combo.currentText().strip()
            self.clustering_ground_truth_column_combo.blockSignals(True)
            self.clustering_ground_truth_column_combo.clear()
            self.clustering_ground_truth_column_combo.addItem(CLUSTERING_BENCHMARK_NONE_OPTION)
            self.clustering_ground_truth_column_combo.addItems(column_names)
            if current_gt and (
                current_gt == CLUSTERING_BENCHMARK_NONE_OPTION
                or current_gt in column_names
            ):
                self.clustering_ground_truth_column_combo.setCurrentText(current_gt)
            else:
                self.clustering_ground_truth_column_combo.setCurrentText(
                    CLUSTERING_BENCHMARK_NONE_OPTION,
                )
            self.clustering_ground_truth_column_combo.blockSignals(False)

        self._update_survival_event_coding_status()
        self._refresh_eval_horizon_fu_hint()
        self._refresh_duration_unit_hint()
        if hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui._refresh_survival_cv_policy_hint()

        if hasattr(self, 'column_combo'):
            self._refresh_column_combo_after_removal()

        if hasattr(self, 'record_id_column_combo'):
            current_rid = self.record_id_column_combo.currentText().strip()
            self.record_id_column_combo.clear()
            self.record_id_column_combo.addItem(NO_ID_COLUMN_OPTION)
            self.record_id_column_combo.addItems(column_names)
            if current_rid and (current_rid in column_names or current_rid == NO_ID_COLUMN_OPTION):
                self.record_id_column_combo.setCurrentText(current_rid)
            elif not current_rid:
                self.auto_detect_record_id_column()
            self._mirror_record_id_items_to_survival()

        if not hasattr(self, 'selected_columns_to_remove'):
            self.selected_columns_to_remove = []
            
        if self.current_mode == 'survival':
            self.auto_detect_survival_columns()
        elif self.current_mode == 'clustering':
            self.auto_detect_clustering_ground_truth_column(quiet=True)
        else:
            from shared.data.data_clean import suggest_target_column_name
            detected_column = suggest_target_column_name(
                df, mode=getattr(self, 'current_mode', 'classification'),
            )
            if detected_column and hasattr(self, 'label_column_combo'):
                self.label_column_combo.setCurrentText(detected_column)
                if hasattr(self, 'auto_save_status_label'):
                    self.auto_save_status_label.setText(
                        f'Auto-detected label column: {detected_column}'
                    )
            elif hasattr(self, 'auto_save_status_label'):
                self.auto_save_status_label.setText('Please select the label/target column manually')
        self._update_data_imbalance_status()
        self._update_binary_label_encoding_status()
        self._refresh_feature_selection_dataset_hint()

    def populate_label_column_dropdown(self, df):
        """Backward-compatible alias."""
        self.populate_file_column_dropdowns(df)

    def auto_detect_duration_column(self):
        """Suggest duration column for survival mode."""
        if self.df is None or self.df.empty:
            return
        exclude = set(getattr(self, 'selected_columns_to_remove', []) or [])
        if hasattr(self, 'event_column_combo'):
            # Never suggest the selected event column as duration.
            exclude.add(self.event_column_combo.currentText())
        time_col = suggest_time_column(self.df, exclude=exclude)
        if time_col and hasattr(self, 'duration_column_combo'):
            self.duration_column_combo.setCurrentText(time_col)
        if hasattr(self, 'auto_save_status_label'):
            if time_col:
                self.auto_save_status_label.setText(
                    f'Auto-detected duration column: {time_col}'
                )
            else:
                self.auto_save_status_label.setText(
                    'Please select the duration column manually'
                )
        self._update_survival_event_coding_status()

    def auto_detect_event_column(self):
        """Suggest event column for survival mode."""
        if self.df is None or self.df.empty:
            return
        exclude = set(getattr(self, 'selected_columns_to_remove', []) or [])
        event_col = suggest_event_column(self.df, exclude=exclude)
        if event_col and hasattr(self, 'event_column_combo'):
            self.event_column_combo.setCurrentText(event_col)
        if hasattr(self, 'auto_save_status_label'):
            if event_col:
                ep = self._resolve_survival_event_positive(event_col)
                self.auto_save_status_label.setText(
                    'Auto-detected event column: '
                    + event_column_coding_description(event_col, ep)
                )
            else:
                self.auto_save_status_label.setText(
                    'Please select the event column manually'
                )
        self._update_survival_event_coding_status()

    def auto_detect_survival_columns(self):
        """Suggest duration, event, and ID columns for survival mode."""
        if self.df is None or self.df.empty:
            return
        exclude = set(getattr(self, 'selected_columns_to_remove', []) or [])
        # Event first, then a duration that is not the event column.
        event_col = suggest_event_column(self.df, exclude=exclude)
        time_col = suggest_time_column(self.df, exclude=exclude | ({event_col} if event_col else set()))
        if time_col and hasattr(self, 'duration_column_combo'):
            self.duration_column_combo.setCurrentText(time_col)
        if event_col and hasattr(self, 'event_column_combo'):
            self.event_column_combo.setCurrentText(event_col)
        id_col = None
        from shared.data.sample_id import resolve_record_id_column

        id_exclude = set(exclude)
        for col in self.get_protected_columns_for_cleaning() or []:
            id_exclude.add(col)
        id_col = resolve_record_id_column(self.df, exclude=id_exclude, user_column=None)
        if hasattr(self, 'record_id_column_combo'):
            self.record_id_column_combo.setCurrentText(id_col or NO_ID_COLUMN_OPTION)
        if hasattr(self, 'auto_save_status_label'):
            parts = []
            if time_col:
                parts.append(f'duration={time_col}')
            if event_col:
                ep = self._resolve_survival_event_positive(event_col)
                parts.append(event_column_coding_description(event_col, ep))
            if id_col:
                parts.append(f'ID={id_col}')
            elif time_col or event_col:
                parts.append('ID=sample_1, sample_2, … (auto-created)')
            if time_col or event_col:
                self.auto_save_status_label.setText(
                    'Auto-detected survival columns: ' + '; '.join(parts)
                )
            else:
                self.auto_save_status_label.setText(
                    'Please select duration and event columns manually'
                )
        self._update_survival_event_coding_status()

    def _survival_event_positive_override(self) -> Optional[int]:
        """Manual event coding override, or None for auto-detect."""
        if not hasattr(self, 'survival_event_coding_combo'):
            return None
        index = self.survival_event_coding_combo.currentIndex()
        if index == 1:
            return 1
        if index == 2:
            return 0
        return None

    def _resolve_survival_event_positive(self, event_col: str) -> int:
        df = getattr(self, 'df', None)
        values = df[event_col] if df is not None and event_col in getattr(df, 'columns', []) else None
        return resolve_event_positive(
            event_col,
            override=self._survival_event_positive_override(),
            values=values,
        )

    def _update_survival_event_coding_status(self):
        """Show how the selected survival event/censor column is interpreted."""
        if not hasattr(self, 'survival_event_coding_label'):
            return
        event_col = ''
        if hasattr(self, 'event_column_combo'):
            event_col = self.event_column_combo.currentText().strip()
        if not event_col:
            self.survival_event_coding_label.setText(
                'Select an event/censor column to confirm how values are interpreted.'
            )
            return
        event_positive = self._resolve_survival_event_positive(event_col)
        coding_text = event_column_coding_description(event_col, event_positive)
        override = self._survival_event_positive_override()
        if override is None:
            prefix = 'Using auto-detected coding —'
        else:
            prefix = 'Using manual coding —'
        self.survival_event_coding_label.setText(f'{prefix} {coding_text}')
    
    def _no_id_column_status_message(self) -> str:
        """Status text when QuadML will synthesize sample_1, sample_2, ..."""
        return (
            'Note: No ID column found — QuadML will create sample_1, sample_2, … '
            'Select a real ID if available.'
        )

    def _set_record_id_status_message(self, text: str) -> None:
        if not hasattr(self, 'auto_save_status_label'):
            return
        self.auto_save_status_label.setVisible(True)
        self.auto_save_status_label.setText(text)

    def _on_record_id_column_changed(self, text: str = '') -> None:
        """Keep the status line in sync when the user picks an ID option."""
        chosen = (text or '').strip()
        if not chosen:
            return
        if chosen == NO_ID_COLUMN_OPTION:
            self._set_record_id_status_message(self._no_id_column_status_message())
            return
        self._set_record_id_status_message(f'Using ID column: {chosen}')

    def _mirror_record_id_items_to_survival(self) -> None:
        """Copy the primary ID Column combo's item list into the survival one."""
        primary = getattr(self, 'record_id_column_combo', None)
        combo = getattr(self, 'survival_record_id_column_combo', None)
        if primary is None or combo is None:
            return
        combo.blockSignals(True)
        combo.clear()
        for i in range(primary.count()):
            combo.addItem(primary.itemText(i))
        combo.setCurrentText(primary.currentText())
        combo.blockSignals(False)

    def _mirror_record_id_text_to_survival(self, text: str) -> None:
        combo = getattr(self, 'survival_record_id_column_combo', None)
        if combo is not None and combo.currentText() != text:
            combo.blockSignals(True)
            combo.setCurrentText(text)
            combo.blockSignals(False)

    def _on_survival_record_id_text_changed(self, text: str) -> None:
        primary = getattr(self, 'record_id_column_combo', None)
        if primary is not None and primary.currentText() != text:
            primary.blockSignals(True)
            primary.setCurrentText(text)
            primary.blockSignals(False)
        self._on_record_id_column_changed(text)
        self._refresh_feature_selection_dataset_hint(text)

    def auto_detect_record_id_column(self):
        """Auto-detect record ID column (patient, image, document, etc.)."""
        if self.df is None or self.df.empty:
            return
        from shared.data.sample_id import detect_record_id_columns, resolve_record_id_column

        exclude = set(getattr(self, 'selected_columns_to_remove', []) or [])
        for col in self.get_protected_columns_for_cleaning() or []:
            exclude.add(col)
        label_col = self.get_selected_label_column()
        if label_col:
            exclude.add(label_col)

        resolved = resolve_record_id_column(self.df, exclude=exclude, user_column=None)
        if resolved and hasattr(self, 'record_id_column_combo'):
            self.record_id_column_combo.setCurrentText(resolved)
            self._set_record_id_status_message(f'Auto-detected ID column: {resolved}')
            return
        if hasattr(self, 'record_id_column_combo'):
            # Signal handler shows the sample_1... message for No ID Column.
            self.record_id_column_combo.setCurrentText(NO_ID_COLUMN_OPTION)
            if detect_record_id_columns(self.df, exclude=exclude):
                self._set_record_id_status_message(
                    'Multiple possible ID columns found — select the ID column manually.',
                )
            else:
                self._set_record_id_status_message(self._no_id_column_status_message())

    def auto_detect_label_column(self):
        """Auto-detect the most likely label column (Classification and Regression)."""
        if self.df is None or self.df.empty:
            self.auto_save_status_label.setText("Please load a file first")
            return

        from shared.data.data_clean import suggest_target_column_name

        mode = getattr(self, 'current_mode', 'classification')
        selected_col = suggest_target_column_name(self.df, mode=mode)
        if selected_col and hasattr(self, 'label_column_combo'):
            self.label_column_combo.setCurrentText(selected_col)
            if mode == 'classification':
                n_unique = self.df[selected_col].nunique()
                if n_unique == 2:
                    col_type = 'binary'
                elif 3 <= n_unique <= 10:
                    col_type = f'multi-class ({n_unique} classes)'
                else:
                    col_type = f'label ({n_unique} classes)'
                self.auto_save_status_label.setText(
                    f'Auto-detected {col_type} column: {selected_col}'
                )
            else:
                self.auto_save_status_label.setText(
                    f'Auto-detected numeric column: {selected_col}'
                )
            return

        if mode == 'classification':
            self.auto_save_status_label.setText(
                'No obvious categorical label column found. Please select manually.'
            )
        else:
            self.auto_save_status_label.setText(
                'No obvious numeric label column found. Please select manually.'
            )
    
    def refresh_selected_configuration(self):
        """Update the Selected Configuration list on the Hyperparameter Tuning step."""
        if hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui.refresh_selected_configuration_table()

    def _on_cleaning_method_changed_for_summary(self, _text=None):
        self.refresh_selected_configuration()

    def _update_task_type_visibility(self):
        """Sync File Selection widgets (including Task Type) for the active mode."""
        self._update_file_selection_for_mode()
        self.refresh_selected_configuration()

    def _refresh_file_selection_theme(self) -> None:
        """Let column-removal list follow global QListWidget light/dark theme."""
        if hasattr(self, 'selected_columns_list'):
            self.selected_columns_list.setStyleSheet('')

    def _apply_file_selection_row_metrics(self):
        """Match shared row widgets (ID column, detect buttons) to the active mode."""
        mapping_row_h = getattr(self, '_fs_mapping_row_h', 40)
        survival_row_h = getattr(self, '_fs_survival_row_h', 38)
        detect_btn_w = getattr(self, '_fs_detect_btn_w', 112)
        id_label_w = getattr(self, '_fs_id_label_w', 88)
        task_label_w = getattr(self, '_fs_task_label_w', 96)
        fs_label_w = getattr(self, '_fs_label_w', 170)
        survival_col_label_w = getattr(self, '_fs_survival_col_label_w', 142)
        is_survival = self.current_mode == 'survival'
        is_clustering = self.current_mode == 'clustering'
        is_cls_reg = self.current_mode in ('classification', 'regression')
        id_row_h = survival_row_h if is_survival else mapping_row_h

        if is_clustering:
            bench_label = getattr(self, 'clustering_benchmark_col_label', None)
            if bench_label is not None:
                bench_label.setFixedSize(fs_label_w, mapping_row_h)
            for w in (
                getattr(self, 'clustering_ground_truth_column_combo', None),
                getattr(self, 'auto_detect_clustering_ground_truth_btn', None),
            ):
                if w is None:
                    continue
                if isinstance(w, QLabel):
                    w.setFixedHeight(mapping_row_h)
                else:
                    w.setFixedHeight(mapping_row_h)
            bench_detect = getattr(self, 'auto_detect_clustering_ground_truth_btn', None)
            if bench_detect is not None:
                bench_detect.setFixedSize(detect_btn_w, mapping_row_h)
                bench_detect.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            bench_widget = getattr(self, 'clustering_benchmark_widget', None)
            if bench_widget is not None:
                bench_widget.setFixedHeight(mapping_row_h)
            for group in (
                getattr(self, 'clustering_benchmark_group', None),
                getattr(self, 'id_mapping_group', None),
            ):
                if group is not None:
                    group.setFixedHeight(mapping_row_h)

        if is_survival:
            duration_label = getattr(self, 'duration_col_label', None)
            if duration_label is not None:
                duration_label.setFixedSize(fs_label_w, survival_row_h)
            for w in (
                getattr(self, 'duration_column_combo', None),
                getattr(self, 'event_column_combo', None),
                getattr(self, 'event_col_label', None),
                getattr(self, 'survival_event_coding_col_label', None),
                getattr(self, 'survival_event_coding_combo', None),
            ):
                if w is not None:
                    if isinstance(w, QLabel):
                        label_w = fs_label_w if w in (
                            getattr(self, 'duration_col_label', None),
                            getattr(self, 'event_col_label', None),
                        ) else survival_col_label_w
                        w.setFixedSize(label_w, survival_row_h)
                    else:
                        w.setFixedHeight(survival_row_h)

        if is_cls_reg:
            label_label = getattr(self, 'label_col_label', None)
            if label_label is not None:
                label_label.setFixedSize(fs_label_w, mapping_row_h)
            for w in (
                getattr(self, 'label_column_combo', None),
                getattr(self, 'task_type_combo', None),
                getattr(self, 'decision_threshold_mode_combo', None),
                getattr(self, 'decision_threshold_manual_spin', None),
            ):
                if w is not None:
                    w.setFixedHeight(mapping_row_h)
            task_label = getattr(self, 'task_type_label', None)
            if task_label is not None:
                task_label.setFixedSize(task_label_w, mapping_row_h)
            thr_label = getattr(self, 'decision_threshold_label', None)
            if thr_label is not None:
                thr_label.setFixedSize(fs_label_w, mapping_row_h)
            label_detect = getattr(self, 'auto_detect_btn', None)
            if label_detect is not None:
                label_detect.setFixedSize(detect_btn_w, mapping_row_h)
                label_detect.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            for group in (
                getattr(self, 'label_mapping_group', None),
                getattr(self, 'id_mapping_group', None),
                getattr(self, 'task_type_group', None),
                getattr(self, 'mapping_controls_widget', None),
            ):
                if group is not None:
                    group.setFixedHeight(mapping_row_h)

        id_label = getattr(self, 'record_id_col_label', None)
        if id_label is not None:
            id_label.setFixedSize(id_label_w, id_row_h)

        id_combo = getattr(self, 'record_id_column_combo', None)
        if id_combo is not None:
            id_combo.setFixedHeight(id_row_h)

        id_detect = getattr(self, 'auto_detect_record_id_btn', None)
        if id_detect is not None:
            row_h = survival_row_h if is_survival else mapping_row_h
            id_detect.setFixedSize(detect_btn_w, row_h)
            id_detect.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        for btn_name in ('auto_detect_duration_btn', 'auto_detect_event_btn'):
            btn = getattr(self, btn_name, None)
            if btn is not None:
                btn.setFixedSize(detect_btn_w, survival_row_h)
                btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        combo_names = (
            'label_column_combo',
            'duration_column_combo',
            'event_column_combo',
            'record_id_column_combo',
            'task_type_combo',
            'survival_event_coding_combo',
        )
        for combo_name in combo_names:
            combo = getattr(self, combo_name, None)
            if combo is not None:
                combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _remove_widget_from_layout(self, layout, widget):
        if layout is None or widget is None:
            return
        widget.hide()
        layout.removeWidget(widget)
        # Do not call setParent(None): orphaned widgets become top-level windows.

    def _ensure_record_id_widgets_layout(self):
        """Place ID column group on the mapping controls row, or on the Benchmark Label row in Clustering."""
        id_group = getattr(self, 'id_mapping_group', None)
        mapping_layout = getattr(self, 'mapping_controls_layout', None)
        benchmark_layout = getattr(self, 'clustering_benchmark_layout', None)
        self._remove_widget_from_layout(mapping_layout, id_group)
        self._remove_widget_from_layout(benchmark_layout, id_group)

        is_clustering = self.current_mode == 'clustering'
        if is_clustering:
            if benchmark_layout is not None and id_group is not None:
                benchmark_layout.addWidget(id_group, 1)
        elif mapping_layout is not None and id_group is not None:
            insert_at = mapping_layout.indexOf(getattr(self, 'task_type_group', None))
            if insert_at < 0:
                insert_at = mapping_layout.count()
            mapping_layout.insertWidget(insert_at, id_group, 1)

    def _update_mapping_combo_stretch(self):
        """Give visible mapping controls equal horizontal stretch."""
        mapping_layout = getattr(self, 'mapping_controls_layout', None)
        if mapping_layout is not None:
            for group in (
                getattr(self, 'label_mapping_group', None),
                getattr(self, 'id_mapping_group', None),
                getattr(self, 'task_type_group', None),
            ):
                if group is None:
                    continue
                idx = mapping_layout.indexOf(group)
                if idx >= 0:
                    mapping_layout.setStretch(idx, 1 if group.isVisible() else 0)

        surv_row2 = getattr(self, 'survival_mapping_row_2', None)
        surv_row1 = getattr(self, 'survival_mapping_row_1', None)
        if surv_row1 is not None:
            hint = getattr(self, 'duration_unit_hint_label', None)
            if hint is not None:
                idx = surv_row1.indexOf(hint)
                if idx >= 0:
                    surv_row1.setStretch(idx, 1 if hint.isVisible() else 0)


    def _update_file_selection_for_mode(self):
        """Show label/target vs survival duration/event controls for the active pipeline mode."""
        is_survival = self.current_mode == 'survival'
        is_clustering = self.current_mode == 'clustering'
        is_classification = self.current_mode == 'classification'

        for w in (
            getattr(self, 'label_col_label', None),
            getattr(self, 'label_column_combo', None),
            getattr(self, 'auto_detect_btn', None),
        ):
            if w is not None:
                w.setVisible(not is_survival and not is_clustering)
        if hasattr(self, 'label_mapping_group'):
            self.label_mapping_group.setVisible(not is_survival and not is_clustering)
        if hasattr(self, 'mapping_controls_widget'):
            self.mapping_controls_widget.setVisible(not is_survival and not is_clustering)

        if hasattr(self, 'clustering_benchmark_widget'):
            self.clustering_benchmark_widget.setVisible(is_clustering)

        if hasattr(self, 'survival_mapping_widget'):
            self.survival_mapping_widget.setVisible(is_survival)

        for w in (
            getattr(self, 'duration_col_label', None),
            getattr(self, 'duration_column_combo', None),
            getattr(self, 'auto_detect_duration_btn', None),
            getattr(self, 'survival_event_coding_col_label', None),
            getattr(self, 'survival_event_coding_combo', None),
            getattr(self, 'event_col_label', None),
            getattr(self, 'event_column_combo', None),
            getattr(self, 'auto_detect_event_btn', None),
        ):
            if w is not None:
                w.setVisible(is_survival)

        self._ensure_record_id_widgets_layout()

        # ID column: apply after reparent; _remove_widget_from_layout hides during move.
        for w in (
            getattr(self, 'record_id_col_label', None),
            getattr(self, 'record_id_column_combo', None),
            getattr(self, 'auto_detect_record_id_btn', None),
        ):
            if w is not None:
                w.setVisible(True)
        if hasattr(self, 'id_mapping_group'):
            self.id_mapping_group.setVisible(True)

        # Task Type (binary vs multi-class), classification only
        for w in (
            getattr(self, 'task_type_label', None),
            getattr(self, 'task_type_combo', None),
        ):
            if w is not None:
                w.setVisible(is_classification)
        if hasattr(self, 'task_type_group'):
            self.task_type_group.setVisible(is_classification)

        self._update_decision_threshold_visibility()

        if hasattr(self, 'survival_target_widget'):
            self.survival_target_widget.setVisible(is_survival)

        # Clustering never reads an external file.
        for w in (
            getattr(self, 'external_label', None),
            getattr(self, 'external_test_edit', None),
            getattr(self, 'external_test_btn', None),
        ):
            if w is not None:
                w.setVisible(not is_clustering)

        self._apply_file_selection_row_metrics()
        self._update_mapping_combo_stretch()

        if hasattr(self, 'auto_save_status_label'):
            # Used for column-removal status in every mode (including Clustering).
            self.auto_save_status_label.setVisible(True)

        if hasattr(self, 'column_removal_delete_btn'):
            self.column_removal_delete_btn.setVisible(
                not self._column_removal_hides_delete_button()
            )

        self._update_data_imbalance_status()
        self._update_binary_label_encoding_status()

        self._update_cleaning_combo_for_mode()
        self._update_data_splitting_for_mode()
        if hasattr(self, 'scaling_gui'):
            self.scaling_gui.update_for_mode()
        if hasattr(self, 'feature_selection_gui'):
            self.feature_selection_gui.update_for_mode()
        if hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui.update_for_mode()

        if hasattr(self, 'label_col_label') and not is_survival and not is_clustering:
            self.label_col_label.setText(
                'Label Column:' if is_classification else 'Target Column:'
            )
        self._refresh_eval_horizon_fu_hint()
        self._refresh_duration_unit_hint()

    def _on_task_type_changed(self, task_type_text):
        """Handle task type change - enable/disable algorithms based on selection"""
        # Only process task type changes in classification mode
        if self.current_mode != 'classification':
            return
        
        is_multiclass = "Multi-class classification" in task_type_text
        
        # Get lists of algorithms to disable for multi-class
        disabled_imputation = self.multiclass_disabled_algorithms.get('imputation', [])
        disabled_scaling = self.multiclass_disabled_algorithms.get('scaling', [])
        disabled_feature_selection = self.multiclass_disabled_algorithms.get('feature_selection', [])
        disabled_classifiers = self.multiclass_disabled_algorithms.get('classifiers', [])
        
        total_disabled = 0
        
        if is_multiclass:
            # Disable algorithms that don't work with multi-class
            # Imputation methods
            for method in disabled_imputation:
                if hasattr(self, 'imp_method_checkboxes') and method in self.imp_method_checkboxes:
                    checkbox = self.imp_method_checkboxes[method]
                    checkbox.setEnabled(False)
                    checkbox.setChecked(False)
                    name_label = getattr(self, 'imp_method_name_labels', {}).get(method)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompactDisabled')
                    total_disabled += 1
                    # Also disable config button if it exists
                    if hasattr(self, 'imp_method_config_buttons') and method in self.imp_method_config_buttons:
                        config_btn = self.imp_method_config_buttons[method]
                        if config_btn:
                            config_btn.setEnabled(False)
                else:
                    print(f"[WARNING] Imputation method '{method}' not found in checkboxes - check spelling")
            
            # Scaling methods
            for method in disabled_scaling:
                if hasattr(self, 'scaling_method_checkboxes') and method in self.scaling_method_checkboxes:
                    checkbox = self.scaling_method_checkboxes[method]
                    checkbox.setEnabled(False)
                    checkbox.setChecked(False)
                    name_label = getattr(self, 'scaling_method_name_labels', {}).get(method)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompactDisabled')
                    total_disabled += 1
                    if hasattr(self, 'scaling_method_config_buttons') and method in self.scaling_method_config_buttons:
                        config_btn = self.scaling_method_config_buttons[method]
                        if config_btn:
                            config_btn.setEnabled(False)
                else:
                    print(f"[WARNING] Scaling method '{method}' not found in checkboxes - check spelling")
            
            # Feature selection methods
            for method in disabled_feature_selection:
                if hasattr(self, 'feature_method_checkboxes') and method in self.feature_method_checkboxes:
                    checkbox = self.feature_method_checkboxes[method]
                    checkbox.setEnabled(False)
                    checkbox.setChecked(False)
                    name_label = getattr(self, 'feature_method_name_labels', {}).get(method)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompactDisabled')
                    total_disabled += 1
                    if hasattr(self, 'feature_selection_gui'):
                        self.feature_selection_gui.set_inline_param_widgets_enabled(method, False)
                else:
                    print(f"[WARNING] Feature selection method '{method}' not found in checkboxes - check spelling")
            
            # Classifiers
            for clf in disabled_classifiers:
                if hasattr(self, 'classifier_checkboxes') and clf in self.classifier_checkboxes:
                    checkbox = self.classifier_checkboxes[clf]
                    checkbox.setEnabled(False)
                    checkbox.setChecked(False)
                    name_label = getattr(self, 'classifier_name_labels', {}).get(clf)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompactDisabled')
                    total_disabled += 1
                    if hasattr(self, 'classifier_config_buttons') and clf in self.classifier_config_buttons:
                        config_btn = self.classifier_config_buttons[clf]
                        if config_btn:
                            config_btn.setEnabled(False)
                else:
                    print(f"[WARNING] Classifier '{clf}' not found in checkboxes - check spelling")
            
            if total_disabled > 0:
                print(f"[TASK TYPE] Multi-class classification selected - disabled {total_disabled} algorithm(s) that don't support multi-class")
            else:
                print(f"[TASK TYPE] Multi-class classification selected - all algorithms are compatible with multi-class")
        else:
            # Enable all algorithms for binary classification or auto-detect
            if hasattr(self, 'imp_method_checkboxes'):
                for method in self.imp_method_checkboxes:
                    checkbox = self.imp_method_checkboxes[method]
                    checkbox.setEnabled(True)
                    name_label = getattr(self, 'imp_method_name_labels', {}).get(method)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompact')
                    if hasattr(self, 'imp_method_config_buttons') and method in self.imp_method_config_buttons:
                        config_btn = self.imp_method_config_buttons[method]
                        if config_btn:
                            config_btn.setEnabled(True)
            
            if hasattr(self, 'scaling_method_checkboxes'):
                for method in self.scaling_method_checkboxes:
                    checkbox = self.scaling_method_checkboxes[method]
                    checkbox.setEnabled(True)
                    name_label = getattr(self, 'scaling_method_name_labels', {}).get(method)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompact')
                    if hasattr(self, 'scaling_method_config_buttons') and method in self.scaling_method_config_buttons:
                        config_btn = self.scaling_method_config_buttons[method]
                        if config_btn:
                            config_btn.setEnabled(True)
            
            if hasattr(self, 'feature_method_checkboxes'):
                for method in self.feature_method_checkboxes:
                    checkbox = self.feature_method_checkboxes[method]
                    checkbox.setEnabled(True)
                    name_label = getattr(self, 'feature_method_name_labels', {}).get(method)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompact')
                    if hasattr(self, 'feature_selection_gui'):
                        self.feature_selection_gui.set_inline_param_widgets_enabled(method, True)
            
            if hasattr(self, 'classifier_checkboxes'):
                for clf in self.classifier_checkboxes:
                    checkbox = self.classifier_checkboxes[clf]
                    checkbox.setEnabled(True)
                    name_label = getattr(self, 'classifier_name_labels', {}).get(clf)
                    if name_label is not None:
                        name_label.setObjectName('MethodNameFeatureCompact')
                    if hasattr(self, 'classifier_config_buttons') and clf in self.classifier_config_buttons:
                        config_btn = self.classifier_config_buttons[clf]
                        if config_btn:
                            config_btn.setEnabled(True)
            
            print("[TASK TYPE] Binary classification or auto-detect selected - all algorithms enabled")

        self._update_decision_threshold_visibility()
        self.refresh_selected_configuration()
        self._notify_guis_for_mode_change('interpretability_gui')
    
    def get_selected_record_id_column(self):
        """Optional record / sample / image / document ID column.

        Returns ``No ID Column`` when the user opts out (forces synthetic
        ``sample_1``, ``sample_2``, ...). Empty combo gives None (auto-detect).
        """
        if hasattr(self, 'record_id_column_combo'):
            text = self.record_id_column_combo.currentText().strip()
            if not text:
                return None
            if text == NO_ID_COLUMN_OPTION:
                return NO_ID_COLUMN_OPTION
            return text
        return None

    def _wants_exact_duplicate_row_removal(self) -> bool:
        if (
            hasattr(self, 'remove_exact_duplicate_rows_checkbox')
            and self.remove_exact_duplicate_rows_checkbox is not None
        ):
            return bool(self.remove_exact_duplicate_rows_checkbox.isChecked())
        return True

    def _confirm_exact_duplicate_row_removal(self, input_path: str) -> bool:
        """Return whether hygiene should drop exact duplicate rows.

        With no record ID, a large collapse can erase distinct patients that
        share a discrete feature pattern; ask before removing those rows.
        """
        if not self._wants_exact_duplicate_row_removal():
            return False
        if not input_path or not os.path.exists(input_path):
            return True
        try:
            from shared.data.missing_values import read_csv_normalized

            df = read_csv_normalized(input_path)
        except Exception as exc:
            logger.warning(f'Could not preview exact-duplicate collapse: {exc}')
            return True
        label_columns = self.get_protected_columns_for_cleaning() or []
        drop_columns = self.get_selected_columns_to_remove() or []
        resolved_id = resolve_record_id_column(
            df,
            exclude=label_columns,
            user_column=self.get_selected_record_id_column(),
        )
        collapse = assess_exact_duplicate_collapse(
            df,
            label_columns=label_columns,
            columns_to_drop=drop_columns,
        )
        if resolved_id is not None or collapse['fraction'] < DUPLICATE_COLLAPSE_WARN_FRACTION:
            return True
        prev_line = ''
        before = collapse['prevalence_before']
        after = collapse['prevalence_after']
        if before is not None and after is not None:
            prev_line = (
                f"\nOutcome prevalence would change from {before:.3f} to {after:.3f}."
            )
        reply = QMessageBox.warning(
            self,
            'Exact Duplicate Rows',
            (
                f"No record ID column is in use. Exact-row removal would drop "
                f"{collapse['duplicate_rows']} of {collapse['rows_before']} rows "
                f"({collapse['percent']:.1f}%).\n\n"
                f"On low-dimensional discrete data, different people can share the "
                f"same feature–outcome pattern; removing those rows can shrink the "
                f"dataset and change class balance.{prev_line}\n\n"
                f"Remove the duplicate rows anyway?"
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return reply == QMessageBox.Yes

    def _update_data_imbalance_status(self, _label_text=None):
        """Show class-balance warning on the file-selection page (classification only)."""
        label = getattr(self, 'data_imbalance_status_label', None)
        if label is None:
            return
        self._current_class_balance_report = {}

        def _finish_imbalance_status():
            if hasattr(self, 'hyperparameter_tuning_gui'):
                self.hyperparameter_tuning_gui.update_imbalance_recommendation_message()
            self._update_decision_threshold_visibility()

        if getattr(self, 'current_mode', None) != 'classification':
            label.clear()
            label.setVisible(False)
            _finish_imbalance_status()
            return

        df = getattr(self, 'df', None)
        label_col = self.get_selected_label_column()
        if df is None or df.empty or not label_col or label_col not in df.columns:
            label.clear()
            label.setVisible(False)
            _finish_imbalance_status()
            return

        report = analyze_class_balance(df[label_col])
        self._current_class_balance_report = report
        message = format_imbalance_status_message(report)
        if not message:
            label.clear()
            label.setVisible(False)
            _finish_imbalance_status()
            return

        label.setText(message)
        label.setStyleSheet(imbalance_status_stylesheet(bool(report.get('is_imbalanced'))))
        label.setVisible(True)
        _finish_imbalance_status()

    def _update_binary_label_encoding_status(self, _label_text=None):
        """Show 0/1 mapping for a binary text/bool target on File Selection."""
        label = getattr(self, 'binary_label_encoding_status_label', None)
        if label is None:
            return

        if getattr(self, 'current_mode', None) not in ('classification', 'regression'):
            label.clear()
            label.setVisible(False)
            return

        df = getattr(self, 'df', None)
        label_col = self.get_selected_label_column()
        if df is None or df.empty or not label_col or label_col not in df.columns:
            label.clear()
            label.setVisible(False)
            return

        message = format_binary_label_encoding_message(
            df[label_col],
            column_name=label_col,
        )
        if not message:
            label.clear()
            label.setVisible(False)
            return

        label.setText(message)
        label.setVisible(True)

    def get_selected_label_column(self):
        """Get the currently selected label column name"""
        if hasattr(self, 'label_column_combo') and self.label_column_combo.currentText():
            return self.label_column_combo.currentText()
        return None

    def get_clustering_ground_truth_column(self) -> Optional[str]:
        """Optional benchmark label column for clustering ARI / NMI (evaluation only)."""
        combo = getattr(self, 'clustering_ground_truth_column_combo', None)
        if combo is None:
            return None
        text = (combo.currentText() or '').strip()
        if text == CLUSTERING_BENCHMARK_NONE_OPTION:
            return None
        return normalize_ground_truth_column(text)

    def auto_detect_clustering_ground_truth_column(self, quiet: bool = False) -> None:
        """Suggest a benchmark label column when clustering mode file is loaded.

        Name-only: never falls back to the first binary/low-cardinality column
        (that would silently select covariates like sex and drop them from
        clustering features).
        """
        combo = getattr(self, 'clustering_ground_truth_column_combo', None)
        if combo is None:
            return
        if self.df is None or self.df.empty:
            return
        current = (combo.currentText() or '').strip()
        if current and current != CLUSTERING_BENCHMARK_NONE_OPTION:
            return
        from shared.data.data_clean import suggest_clustering_benchmark_column
        detected = suggest_clustering_benchmark_column(self.df)
        if detected:
            combo.setCurrentText(detected)
            if hasattr(self, 'auto_save_status_label'):
                self.auto_save_status_label.setText(
                    f"Auto-selected benchmark '{detected}' for ARI / NMI — "
                    'excluded from clustering features. Clear to (None) for '
                    'fully unsupervised runs.'
                )
                self.auto_save_status_label.setVisible(True)
        elif not quiet and hasattr(self, 'auto_save_status_label'):
            self.auto_save_status_label.setText(
                'No obvious benchmark label column found. Select manually or leave (None).'
            )
            self.auto_save_status_label.setVisible(True)

    def _classification_decision_threshold_ui_visible(self) -> bool:
        """True when File Selection should show the binary decision-threshold row."""
        if getattr(self, 'current_mode', None) != 'classification':
            return False
        task_text = ''
        if hasattr(self, 'task_type_combo'):
            task_text = self.task_type_combo.currentText() or ''
        if 'Multi-class classification' in task_text:
            return False
        if 'Binary classification' in task_text:
            return True
        df = getattr(self, 'df', None)
        label_col = self.get_selected_label_column()
        if df is None or df.empty or not label_col or label_col not in getattr(df, 'columns', []):
            return True
        try:
            return count_target_classes(df[label_col]) < 3
        except Exception:
            return True

    def _update_decision_threshold_visibility(self):
        widget = getattr(self, 'classification_threshold_widget', None)
        if widget is None:
            return
        visible = self._classification_decision_threshold_ui_visible()
        widget.setVisible(visible)
        self._sync_decision_threshold_manual_enabled()

    def _sync_decision_threshold_manual_enabled(self):
        spin = getattr(self, 'decision_threshold_manual_spin', None)
        combo = getattr(self, 'decision_threshold_mode_combo', None)
        widget = getattr(self, 'classification_threshold_widget', None)
        if spin is None:
            return
        mode = combo.currentData() if combo is not None else None
        row_visible = bool(widget is not None and widget.isVisible())
        show_manual = mode == DECISION_THRESHOLD_MANUAL and row_visible
        spin.setVisible(show_manual)
        spin.setEnabled(show_manual)

    def _on_decision_threshold_mode_changed(self, *_args):
        self._sync_decision_threshold_manual_enabled()
        self.refresh_selected_configuration()

    def get_classification_decision_threshold_settings(self) -> dict:
        """Binary decision-threshold policy from File Selection (Train-locked p_t)."""
        mode = DECISION_THRESHOLD_MODE_DEFAULT
        if hasattr(self, 'decision_threshold_mode_combo'):
            data = self.decision_threshold_mode_combo.currentData()
            if data:
                mode = normalize_decision_threshold_mode(data)
        manual = DEFAULT_MANUAL_DECISION_THRESHOLD
        if hasattr(self, 'decision_threshold_manual_spin'):
            parsed = parse_manual_decision_threshold(self.decision_threshold_manual_spin.value())
            if parsed is not None:
                manual = parsed
        return {
            'decision_threshold_mode': mode,
            'decision_threshold_manual': manual,
        }

    def validate_classification_decision_threshold(self) -> tuple:
        """Validate Manual probability when that mode is selected and the row is shown."""
        if not self._classification_decision_threshold_ui_visible():
            return True, ''
        settings = self.get_classification_decision_threshold_settings()
        return validate_decision_threshold_settings(
            settings.get('decision_threshold_mode'),
            settings.get('decision_threshold_manual'),
        )

    def show_decision_threshold_info(self):
        """Explain only the currently selected decision-threshold method."""
        settings = self.get_classification_decision_threshold_settings()
        mode = settings.get('decision_threshold_mode', DECISION_THRESHOLD_MODE_DEFAULT)
        title = f'Decision Threshold: {decision_threshold_mode_label(mode)}'
        body = decision_threshold_info_text(
            mode,
            settings.get('decision_threshold_manual'),
        )
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setModal(False)
        dialog.setMinimumSize(520, 360)
        dialog.resize(540, 400)
        layout = QVBoxLayout(dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setPlainText(body)
        text_display.setObjectName('InfoDialogText')
        layout.addWidget(text_display)
        button_row = QHBoxLayout()
        button_row.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(dialog.accept)
        button_row.addWidget(ok_button)
        layout.addLayout(button_row)
        dialog.show()

    def _refresh_feature_selection_dataset_hint(self, *_args):
        """Refresh instances/features hint on the Feature Selection page."""
        gui = getattr(self, 'feature_selection_gui', None)
        if gui is not None and hasattr(gui, 'refresh_dataset_size_hint'):
            gui.refresh_dataset_size_hint()

    def get_survival_column_roles(self) -> SurvivalColumnRoles:
        """Duration and event columns for survival mode."""
        duration = ''
        event = ''
        if hasattr(self, 'duration_column_combo'):
            duration = self.duration_column_combo.currentText().strip()
        if hasattr(self, 'event_column_combo'):
            event = self.event_column_combo.currentText().strip()
        event_positive = self._resolve_survival_event_positive(event) if event else 1
        duration_unit = None
        if hasattr(self, 'duration_unit_combo'):
            duration_unit = self.duration_unit_combo.currentData()
        return SurvivalColumnRoles(
            duration_column=duration,
            event_column=event,
            event_positive=event_positive,
            duration_unit=duration_unit,
        )

    def _loaded_duration_series(self):
        """Positive, finite values from the loaded duration column, or None."""
        df = getattr(self, 'df', None)
        if df is None or getattr(df, 'empty', True):
            return None
        try:
            roles = self.get_survival_column_roles()
            col = roles.duration_column
            if not col or col not in df.columns:
                return None
            series = pd.to_numeric(df[col], errors='coerce')
            vals = series[np.isfinite(series) & (series > 0)]
            return vals if not vals.empty else None
        except Exception:
            return None

    def _refresh_duration_unit_hint(self, *_args):
        """Show the auto-detected unit, or confirm the user's explicit choice."""
        label = getattr(self, 'duration_unit_hint_label', None)
        if label is None:
            return
        label.setStyleSheet('color: #6b7280; font-size: 11px;')
        if getattr(self, 'current_mode', None) != 'survival':
            label.clear()
            return
        combo = getattr(self, 'duration_unit_combo', None)
        selected = combo.currentData() if combo is not None else None
        vals = self._loaded_duration_series()
        if vals is None:
            label.setText('' if selected not in (None, 'auto') else 'Load data to detect unit.')
            label.setToolTip('')
            return
        column_name = self.get_survival_column_roles().duration_column
        try:
            from shared.app.survival_loader import duration_unit_from_column_name, infer_duration_unit
            guessed = infer_duration_unit(vals, column_name=column_name) or 'days'
            from_name = duration_unit_from_column_name(column_name) is not None
        except Exception:
            guessed = 'days'
            from_name = False
        mx, med = float(vals.max()), float(vals.median())
        detail = (
            f'From the column name "{column_name}".' if from_name else
            f'Based on max={mx:g}, median={med:g}. Set explicitly if this looks wrong, '
            'e.g. short follow-up in months or weeks.'
        )
        from_magnitude = not from_name and guessed != 'days'
        if from_magnitude and selected in (None, 'auto'):
            label.setStyleSheet('color: #b45309; font-size: 11px;')
        if selected in (None, 'auto'):
            label.setText(
                f'Detected: {guessed} - guessed from magnitude, please check'
                if from_magnitude else f'Detected: {guessed}'
            )
        else:
            note = '' if selected == guessed else ' (differs from auto-detected)'
            label.setText(f'Using: {selected}{note}')
        label.setToolTip(detail)

    def _on_eval_horizon_mode_changed(self, *_args):
        """Enable custom days field only for Custom horizon mode; refresh FU hint."""
        if not hasattr(self, 'eval_horizon_custom_edit'):
            return
        mode = None
        if hasattr(self, 'eval_horizon_mode_combo'):
            mode = self.eval_horizon_mode_combo.currentData()
        self.eval_horizon_custom_edit.setEnabled(mode == 'custom')
        self._refresh_eval_horizon_fu_hint()

    def _estimate_loaded_duration_max_followup(self):
        """Max positive finite duration from the loaded File Selection dataframe."""
        vals = self._loaded_duration_series()
        return float(vals.max()) if vals is not None else None

    def _refresh_eval_horizon_fu_hint(self):
        """Show Auto recommendation when Clinical horizons exceed observed follow-up."""
        label = getattr(self, 'eval_horizon_hint_label', None)
        if label is None:
            return
        if getattr(self, 'current_mode', None) != 'survival':
            label.clear()
            label.setVisible(False)
            return
        mode = 'auto'
        if hasattr(self, 'eval_horizon_mode_combo'):
            data = self.eval_horizon_mode_combo.currentData()
            if data:
                mode = str(data)
        max_fu = self._estimate_loaded_duration_max_followup()
        try:
            from survival_config import (
                format_auto_horizon_recommendation,
                should_recommend_auto_eval_horizons,
            )
            if should_recommend_auto_eval_horizons(max_fu, mode):
                label.setText(format_auto_horizon_recommendation(max_fu))
                label.setVisible(True)
                return
        except Exception:
            pass
        label.clear()
        label.setVisible(False)

    def get_survival_eval_horizon_settings(self) -> dict:
        """Evaluation horizon mode and optional custom day list from File Selection."""
        mode = 'auto'
        if hasattr(self, 'eval_horizon_mode_combo'):
            data = self.eval_horizon_mode_combo.currentData()
            if data:
                mode = str(data)
        custom = ''
        if hasattr(self, 'eval_horizon_custom_edit'):
            custom = self.eval_horizon_custom_edit.text().strip()
        eval_times = None
        if mode != 'auto':
            try:
                from survival_config import eval_times_candidates_for_mode
                eval_times = eval_times_candidates_for_mode(mode, custom_text=custom)
            except ImportError:
                if mode == 'short_term':
                    eval_times = [30.0, 90.0, 180.0, 365.0]
                elif mode == 'custom':
                    eval_times = None
                else:
                    eval_times = [365.0, 730.0, 1095.0, 1460.0, 1825.0]
            except ValueError:
                eval_times = None
        return {
            'eval_horizon_mode': mode,
            'eval_times_custom': custom,
            'eval_times': eval_times,
        }

    def validate_survival_eval_horizons(self) -> tuple:
        """Validate custom horizon text when Custom mode is selected."""
        settings = self.get_survival_eval_horizon_settings()
        if settings['eval_horizon_mode'] != 'custom':
            return True, ''
        try:
            from survival_config import parse_custom_eval_times_days
            parse_custom_eval_times_days(settings['eval_times_custom'])
        except ImportError:
            text = settings['eval_times_custom']
            if not text.strip():
                return False, 'Enter custom evaluation times in days (e.g. 30, 90, 180).'
        except ValueError as exc:
            return False, str(exc)
        return True, ''

    def preview_survival_eval_horizon_notes(self) -> list:
        """
        Preview clipping / auto-fallback notes using train-split follow-up.

        Uses the same event-stratified split as search (random_state=42) on the
        loaded File Selection duration so the warning matches search clipping
        as closely as possible before prepared data exists.
        """
        times, notes = self.resolve_survival_eval_horizons_for_frame(self.df)
        return list(notes or [])

    def resolve_survival_eval_horizons_for_frame(
        self,
        df,
        *,
        train_pct=None,
        test_pct=None,
    ):
        """
        Resolve eval horizons against train-split duration for ``df``.

        Returns ``(times_list, notes_list)``. Empty lists when resolution is
        not possible (wrong mode / missing columns).
        """
        if self.current_mode != 'survival' or df is None or getattr(df, 'empty', True):
            return [], []
        try:
            roles = self.get_survival_column_roles()
            duration_col = roles.duration_column
            event_col = roles.event_column
            if (
                not duration_col
                or duration_col not in df.columns
                or not event_col
                or event_col not in df.columns
            ):
                return [], []
            settings = self.get_survival_eval_horizon_settings()
            split_cfg = getattr(self, 'data_splitting_config', None) or {}
            if train_pct is None:
                train_pct = split_cfg.get('train_pct', 80)
            if test_pct is None:
                test_pct = split_cfg.get('test_pct', 20)
            from survival_validation import (
                build_survival_frame,
                train_duration_for_eval_horizons,
                train_event_for_eval_horizons,
            )
            from survival_metrics import resolve_eval_times_for_mode_with_notes

            _X, duration, event, _ = build_survival_frame(df, roles, validate=False)
            duration_train = train_duration_for_eval_horizons(
                duration.values,
                event.values,
                train_pct,
                test_pct,
            )
            event_train = train_event_for_eval_horizons(
                duration.values,
                event.values,
                train_pct,
                test_pct,
            )
            times, notes = resolve_eval_times_for_mode_with_notes(
                duration_train,
                event_train=event_train,
                mode=settings.get('eval_horizon_mode'),
                eval_times=settings.get('eval_times'),
                custom_text=settings.get('eval_times_custom') or '',
            )
            return list(times), list(notes or [])
        except Exception as exc:
            logger.debug('Eval horizon resolve skipped: %s', exc)
            return [], []

    def confirm_survival_eval_horizon_adjustments(self) -> bool:
        """Warn when horizons will be clipped/auto-switched; return False if user cancels."""
        notes = self.preview_survival_eval_horizon_notes()
        actionable = [
            n for n in notes
            if any(
                key in n.lower()
                for key in (
                    'dropped',
                    'too few',
                    'switched',
                    'no evaluation',
                    'invalid',
                    'auto mode',
                    'auto horizons',
                    'recommendation',
                )
            )
        ]
        if not actionable:
            return True
        reply = QMessageBox.warning(
            self,
            'Evaluation Horizons',
            'Evaluation horizons will be adjusted to fit observed follow-up:\n\n'
            + '\n'.join(f'• {n}' for n in actionable)
            + '\n\nContinue with the adjusted horizons?\n'
            '(You can change Eval. Horizons to Auto / Short-term / Custom in File Selection.)',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        return reply == QMessageBox.Yes

    def get_protected_columns_for_cleaning(self):
        """Columns that must not be dropped during cleaning (mode-specific).

        Clustering returns ``[]`` when there is no benchmark so
        every non-ID column is a feature for empty-row hygiene and ambiguous
        missing tokens still apply. Supervised modes return ``None`` until a
        label/roles column is chosen so ambiguous tokens are not wiped before
        the target is known.
        """
        if self.current_mode == 'clustering':
            # Name-only benchmark; never invent covariates as ground truth.
            benchmark = self.get_clustering_ground_truth_column()
            return [benchmark] if benchmark else []
        if self.current_mode == 'survival':
            roles = self.get_survival_column_roles()
            protected = []
            if roles.duration_column:
                protected.append(roles.duration_column)
            if roles.event_column:
                protected.append(roles.event_column)
            return protected or None
        label_column = self.get_selected_label_column()
        return [label_column] if label_column else None

    def _survival_event_columns(self) -> list:
        """Survival event column, whose dictionary event words may share code 1."""
        if self.current_mode != 'survival':
            return []
        event = self.get_survival_column_roles().event_column
        return [event] if event else []

    def _numeric_outcome_columns(self) -> list:
        """Outcome columns that must be numbers: survival duration, regression target."""
        if self.current_mode == 'survival':
            duration = self.get_survival_column_roles().duration_column
            return [duration] if duration else []
        if self.current_mode == 'regression':
            label = self.get_selected_label_column()
            return [label] if label else []
        return []

    def validate_survival_file_selection(self):
        """Validate survival column choices on the loaded dataframe."""
        if self.df is None or self.df.empty:
            return False, 'Load a dataset in File Selection first.'
        roles = self.get_survival_column_roles()
        return validate_survival_dataframe(
            self.df,
            roles.duration_column,
            roles.event_column,
            event_positive=roles.event_positive,
        )

    def validate_survival_prepared_file(self, file_path: str, dataset_label: str = 'Prepared dataset'):
        """
        Validate final prepared CSV used by search_survival.

        Returns ``(ok, message, dataframe_or_None)``. On success the dataframe is the
        normalized loaded table so search can reuse it without a second CSV parse.
        """
        if not file_path or not os.path.exists(file_path):
            return False, f'{dataset_label} not found: {file_path}', None
        try:
            from shared.data.missing_values import read_csv_normalized
            df_prepared = read_csv_normalized(file_path)
        except Exception as exc:
            return False, f'Could not read {dataset_label}: {exc}', None
        roles = self.get_survival_column_roles()
        ok, msg = validate_survival_dataframe(
            df_prepared,
            roles.duration_column,
            roles.event_column,
            event_positive=roles.event_positive,
        )
        if not ok:
            return False, f'{dataset_label} is not valid for survival modeling: {msg}', None
        return True, msg, df_prepared
    @staticmethod
    def _is_timestamp_run_directory(path: str) -> bool:
        name = os.path.basename(os.path.normpath(path or ''))
        return bool(re.match(r'^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}', name))

    @classmethod
    def _unwrap_timestamp_run_directory(cls, path: str) -> str:
        """
        Return the parent output base when ``path`` is a dated run folder.

        Nested stamps (.../2026-07-31_.../2026-08-06_...) unwrap to the first
        non-timestamp ancestor so new runs are siblings, not children.
        """
        path = os.path.normpath((path or '').strip())
        if path in ('', '.', os.sep):
            return ''
        while path and cls._is_timestamp_run_directory(path):
            parent = os.path.dirname(path)
            if not parent or parent == path:
                break
            path = parent
        return path

    def _output_base_directory(self) -> str:
        base = (getattr(self, 'output_base_dir', '') or '').strip()
        if base:
            unwrapped = self._unwrap_timestamp_run_directory(base)
            return unwrapped or base
        legacy = (getattr(self, 'output_dir', '') or '').strip()
        if legacy and not self._is_timestamp_run_directory(legacy):
            return legacy
        if legacy and self._is_timestamp_run_directory(legacy):
            return self._unwrap_timestamp_run_directory(legacy)
        return ''

    def _has_output_base_directory(self) -> bool:
        return bool(self._output_base_directory())

    def _sync_output_base_dir_display(self) -> None:
        if not hasattr(self, 'out_dir_edit'):
            return
        base = self._output_base_directory()
        self.out_dir_edit.setText(base)
        if not base:
            self.out_dir_edit.setPlaceholderText(
                'Parent folder — each run saves to a dated subfolder',
            )

    def _reset_run_intermediate_paths(self) -> None:
        self.first_checked_path = None
        self.cleaned_file_path = None
        self.final_file_path = None
        self.first_checked_external_path = None
        self.cleaned_file_external_path = None
        self.final_file_external_path = None

    def _live_procedure_output_dir(self) -> str:
        """Dated run folder for the in-flight procedure (mode switches may clear output_dir)."""
        if not getattr(self, '_procedure_running', False):
            return (getattr(self, 'output_dir', None) or '').strip()
        for candidate in (
            getattr(self, '_run_output_session_dir', None),
            getattr(self, 'output_dir', None),
            getattr(self, '_last_completed_output_dir', None),
        ):
            path = (candidate or '').strip()
            if path:
                return path
        return ''

    def _completed_run_output_dir(self) -> str:
        """Best available dated run folder for Results after a procedure finishes."""
        for candidate in (
            getattr(self, 'output_dir', None),
            getattr(self, '_run_output_session_dir', None),
            getattr(self, '_last_completed_output_dir', None),
        ):
            path = (candidate or '').strip()
            if path and os.path.isdir(path):
                return path
        return ''

    def _attach_completed_run_results(self, run_dir: str = None) -> str:
        """
        Re-bind Results to the finished run folder.

        Left-panel task switches clear ``output_dir`` while a search runs; after
        completion we must restore the path so Results / filters can load
        ``Final_Results.csv``.
        """
        run_dir = (run_dir or self._live_procedure_output_dir() or self._completed_run_output_dir() or '').strip()
        if not run_dir or not os.path.isdir(run_dir):
            return ''

        self._run_output_session_dir = run_dir
        self._last_completed_output_dir = run_dir
        self.output_dir = run_dir

        csv_path = os.path.join(run_dir, 'Final_Results.csv')
        if os.path.isfile(csv_path):
            self.results_file_path = csv_path
            if hasattr(self, 'results_file_display'):
                self.results_file_display.setText(csv_path)
            if hasattr(self, 'current_file_label'):
                self.current_file_label.setText(f'Current: {os.path.basename(csv_path)}')
                self.current_file_label.setStyleSheet("""
                    font-size: 10px;
                    color: #28a745;
                    font-weight: bold;
                """)

        # Persist into the mode that produced the run so returning to that task
        # still finds Results after another left-panel switch.
        mode = (
            getattr(self, '_procedure_running_mode', None)
            or getattr(self, 'current_mode', None)
        )
        if mode and mode in getattr(self, '_mode_states', {}):
            state = self._mode_states[mode]
            state['output_dir'] = run_dir
            if os.path.isfile(csv_path):
                state['results_file_path'] = csv_path
                state['results_file_display'] = csv_path
                state['current_file_label'] = f'Current: {os.path.basename(csv_path)}'

        return run_dir

    def _write_survival_final_results_after_stop(self) -> Optional[str]:
        """Write Survival ``Final_Results.csv`` from combo_results after Stop Procedure."""
        folder = (
            self._live_procedure_output_dir()
            or self._completed_run_output_dir()
            or ''
        ).strip()
        if not folder or not os.path.isdir(folder):
            return None
        try:
            survival_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'survival_analysis',
            )
            if survival_dir not in sys.path:
                sys.path.insert(0, survival_dir)
            from search_survival import write_survival_final_results_from_combo_store

            path = write_survival_final_results_from_combo_store(folder)
        except Exception as exc:
            logger.warning(
                'Could not write Survival Final_Results.csv after stop: %s', exc,
            )
            return None
        if path and os.path.isfile(path):
            self._attach_completed_run_results(folder)
            return path
        return None

    def _write_partial_final_results(self, mode: Optional[str]) -> Tuple[Optional[str], int]:
        """After Stop or a failed search: write ``Final_Results.csv`` from the combinations
        that finished (combo_results/*.json). Returns ``(csv_path or None, n_finished)``.
        A table the search already wrote is kept as is and reported as ``(None, 0)``
        (it is not a partial run)."""
        folder = (
            self._live_procedure_output_dir()
            or self._completed_run_output_dir()
            or ''
        ).strip()
        if not folder or not os.path.isdir(folder):
            return None, 0
        try:
            from shared.search.combo_results_store import (
                combo_results_count,
                final_results_csv_path,
                rebuild_final_results_csv,
            )
            n_finished = combo_results_count(folder)
            if n_finished <= 0:
                return None, 0
            if os.path.isfile(final_results_csv_path(folder)):
                return None, 0
            if mode == 'survival':
                path = self._write_survival_final_results_after_stop()
                if path:
                    self._mark_final_results_partial(folder, n_finished)
                return path, n_finished
            postprocess = None
            if mode == 'clustering':
                from shared.gui.hyperparameter_tuning_gui import clustering_rebuild_postprocess
                postprocess = clustering_rebuild_postprocess()
            path = rebuild_final_results_csv(folder, postprocess=postprocess)
        except Exception as exc:
            logger.warning('Could not write partial Final_Results.csv: %s', exc)
            return None, 0
        if path and os.path.isfile(path):
            self._mark_final_results_partial(folder, n_finished)
            self._attach_completed_run_results(folder)
            return path, n_finished
        return None, n_finished

    @staticmethod
    def _mark_final_results_partial(folder: str, n_finished: int) -> None:
        try:
            from shared.search.combo_results_store import write_final_results_status
            write_final_results_status(
                folder, 'partial', n_finished,
                reason='Search stopped or failed; table built from the configurations that finished.',
            )
            print(f'[RESULTS] Final_Results.csv is PARTIAL: {n_finished} configuration(s) finished.')
        except Exception as exc:
            logger.warning('Could not write Final_Results status: %s', exc)

    def _prepare_run_output_directory(self, *, force_new: bool = True) -> str:
        """Create a dated subfolder under the user-selected output base path."""
        base = self._output_base_directory()
        if not base:
            raise ValueError('No output directory selected')
        self.output_base_dir = base

        if (
            not force_new
            and getattr(self, 'output_dir', None)
            and os.path.isdir(self.output_dir)
        ):
            try:
                if os.path.commonpath(
                    [os.path.abspath(base), os.path.abspath(self.output_dir)],
                ) == os.path.abspath(base):
                    return self.output_dir
            except ValueError:
                pass

        run_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        run_dir = os.path.join(base, run_name)
        suffix = 1
        while os.path.exists(run_dir):
            run_dir = os.path.join(base, f'{run_name}_{suffix:02d}')
            suffix += 1
        os.makedirs(run_dir, exist_ok=True)
        self.output_dir = run_dir
        self._run_output_session_dir = run_dir
        self._last_completed_output_dir = run_dir
        self._reset_run_intermediate_paths()
        logger.info(f'Run output directory: {run_dir}')
        try:
            # Which data this run used, for the procedure report.
            from shared.results.procedure_report import write_run_data_identity
            write_run_data_identity(self, run_dir)
        except Exception as exc:
            logger.warning(f'Could not record run data identity: {exc}')
        return run_dir

    def get_selected_columns_to_remove(self):
        """Get the list of columns selected for removal"""
        if hasattr(self, 'selected_columns_to_remove'):
            return self.selected_columns_to_remove.copy()
        return []

    def _column_removal_hides_delete_button(self) -> bool:
        """True for all tasks: Unselect is enough; Delete is not needed."""
        return True

    def _column_removal_uses_named_pending_status(self) -> bool:
        """True when status should list queued column names (all tasks)."""
        return True

    @staticmethod
    def _format_columns_will_be_removed_status(columns) -> str:
        """Status line naming columns queued for removal."""
        names = [str(c).strip() for c in (columns or []) if str(c).strip()]
        if not names:
            return ''
        return f"{', '.join(names)} will be removed."
                
    def select_output_dir(self):
        """Browse for the parent output directory (each run creates a dated subfolder)."""
        start_dir = self._output_base_directory() or ''
        dir_path = QFileDialog.getExistingDirectory(self, 'Select Output Directory', start_dir)
        if dir_path:
            # If the user picks a previous dated run folder, use its parent so
            # the next run is a sibling (.../base/NEW) instead of nested
            # (.../OLD/NEW).
            self.output_base_dir = (
                self._unwrap_timestamp_run_directory(dir_path) or dir_path
            )
            self.output_dir = ''
            self._run_output_session_dir = None
            self._last_completed_output_dir = None
            self._reset_run_intermediate_paths()
            self._sync_output_base_dir_display()
            if self.df is not None:
                self.auto_save_dataframe()
            if self.external_df is not None:
                self.auto_save_external_dataframe()

    def select_external_test_file(self):
        """Browse for optional external test data file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            'Select External Test Data',
            '',
            'All Files (*);;CSV Files (*.csv);;Excel Files (*.xlsx)',
        )
        if file_path:
            self.external_test_file_path = file_path
            self.external_test_edit.setText(file_path)
            # Load external data to DataFrame and auto-save if output selected
            try:
                ext_loader = DataLoader(file_path, drop_duplicate_content=False)
                self.external_df = ext_loader()
            except Exception:
                self.external_df = None
            self._loaded_external_df = (
                self.external_df.copy() if self.external_df is not None else None
            )
            if self.external_df is not None:
                self.auto_save_external_dataframe()
                self._warn_external_column_mismatch()

    def _external_column_report(self):
        """External vs training columns, or None when there is nothing to compare."""
        if self.current_mode == 'clustering' or self.df is None:
            return None
        path = self.external_test_file_path
        if not path or not os.path.exists(path):
            return None
        external = DataLoader(path, clean_unwanted_columns=False)()
        if external is None:
            return None
        ignore = list(self.get_selected_columns_to_remove() or [])
        id_col = self.get_selected_record_id_column()
        if id_col:
            ignore.append(id_col)
        return compare_external_columns(
            self.df.columns,
            external.columns,
            target_columns=self.get_protected_columns_for_cleaning() or [],
            ignore_columns=ignore,
            screen_removed_columns=getattr(self, '_train_screen_removed', None) or [],
        )

    def _warn_external_column_mismatch(self):
        """Warning dialog when the external test set's columns differ from training."""
        try:
            report = self._external_column_report()
        except Exception as exc:
            logger.warning(f'External column check failed: {exc}')
            return
        if report is not None and report.has_mismatch:
            QMessageBox.warning(
                self, 'External Test Set Columns', format_external_column_report(report),
            )
    
    def clear_file_selections(self):
        """Clear all file selections and reset the File Selection section"""
        self.input_file_path = ""
        self.file_path_edit.clear()
        self.file_path_edit.setPlaceholderText('Select .xlsx or .csv file')
        self.df = None
        self._loaded_df = None
        self._train_screen_removed = None
        
        # Clear output directory
        self.output_base_dir = ""
        self.output_dir = ""
        self._run_output_session_dir = None
        self._last_completed_output_dir = None
        self.out_dir_edit.clear()
        self.out_dir_edit.setPlaceholderText(
            'Parent folder — each run saves to a dated subfolder',
        )
        
        # Clear external test data
        self.external_test_file_path = ""
        self.external_test_edit.clear()
        self.external_test_edit.setPlaceholderText('Optional: Select external test data file (.csv/.xlsx)')
        self.external_df = None
        self._loaded_external_df = None
        
        # Clear intermediate file paths
        self.first_checked_path = None
        self.cleaned_file_path = None
        self.final_file_path = None
        self.first_checked_external_path = None
        self.cleaned_file_external_path = None
        self.final_file_external_path = None
        
        # Clear label column selection
        if hasattr(self, 'label_column_combo'):
            self.label_column_combo.clear()  # Clear all items from dropdown
            self.label_column_combo.setCurrentIndex(-1)  # Clear selection (no item selected)
            self.label_column_combo.setEditText("")  # Clear editable text field
            self.label_column_combo.setPlaceholderText("Select or enter label column name")

        if hasattr(self, 'duration_column_combo'):
            self.duration_column_combo.clear()
            self.duration_column_combo.setEditText('')
        if hasattr(self, 'event_column_combo'):
            self.event_column_combo.clear()
            self.event_column_combo.setEditText('')
        if hasattr(self, 'clustering_ground_truth_column_combo'):
            self.clustering_ground_truth_column_combo.clear()
            self.clustering_ground_truth_column_combo.addItem(CLUSTERING_BENCHMARK_NONE_OPTION)
            self.clustering_ground_truth_column_combo.setCurrentText(
                CLUSTERING_BENCHMARK_NONE_OPTION,
            )
        self._update_survival_event_coding_status()

        if hasattr(self, 'record_id_column_combo'):
            self.record_id_column_combo.clear()
            self.record_id_column_combo.addItem(NO_ID_COLUMN_OPTION)
            self.record_id_column_combo.setEditText(NO_ID_COLUMN_OPTION)
            self.record_id_column_combo.setPlaceholderText(
                'Optional — else sample_1, sample_2, …'
            )
            self._mirror_record_id_items_to_survival()

        # Clear column removal list
        if hasattr(self, 'selected_columns_list'):
            self.selected_columns_list.clear()
        if hasattr(self, 'selected_columns_to_remove'):
            self.selected_columns_to_remove = []
        if hasattr(self, 'column_combo'):
            self.column_combo.clear()
            self.column_combo.setCurrentText("N/A")
        
        # Clear status message
        if hasattr(self, 'auto_save_status_label'):
            self.auto_save_status_label.clear()
            self.auto_save_status_label.setStyleSheet("color: #6c5ce7; font-size: 12px; font-weight: bold; margin-top: 8px;")
        if hasattr(self, 'data_imbalance_status_label'):
            self.data_imbalance_status_label.clear()
            self.data_imbalance_status_label.setVisible(False)
        if hasattr(self, 'binary_label_encoding_status_label'):
            self.binary_label_encoding_status_label.clear()
            self.binary_label_encoding_status_label.setVisible(False)
        
        # Reset data loaded flag
        self.data_loaded = False
        
        # Show confirmation message
        if hasattr(self, 'auto_save_status_label'):
            self.auto_save_status_label.setText("All file selections cleared. You can now select new files.")
            self.auto_save_status_label.setStyleSheet("color: #e74c3c; font-size: 12px; font-weight: bold; margin-top: 8px;")

        if not getattr(self, '_restoring_mode_state', False):
            self._save_mode_state(self.current_mode)

        self._refresh_feature_selection_dataset_hint()
        self._sync_data_description_button_enabled()

    def _sync_data_description_button_enabled(self) -> None:
        """Enable Data Description only when a non-empty dataset is loaded."""
        btn = getattr(self, 'data_description_btn', None)
        if btn is None:
            return
        ready = self.df is not None and not getattr(self.df, 'empty', True)
        btn.setEnabled(bool(ready))

    def _data_description_default_stem(self) -> str:
        path = getattr(self, 'input_file_path', '') or ''
        stem = os.path.splitext(os.path.basename(path))[0].strip()
        return stem or 'data'

    def _on_data_description_clicked(self) -> None:
        """Show pandas describe() for the loaded File Selection dataset."""
        if self.df is None or self.df.empty:
            QMessageBox.warning(
                self,
                'No data loaded',
                'Load a data file in File Selection before opening Data Description.',
            )
            self._sync_data_description_button_enabled()
            return
        try:
            desc_df = self.df.describe(include='all')
        except Exception as exc:
            QMessageBox.critical(
                self,
                'Data Description Error',
                f'Failed to compute describe() summary:\n{exc}',
            )
            return
        if desc_df is None or desc_df.empty:
            QMessageBox.information(
                self,
                'Data Description',
                'describe() returned no summary rows for this dataset.',
            )
            return
        self._show_data_description_dialog(desc_df)

    def _show_data_description_dialog(self, desc_df: pd.DataFrame) -> None:
        """Popup table for describe() with CSV / Excel export."""
        dialog = QDialog(self)
        dialog.setWindowTitle('Data Description')
        dialog.setModal(True)
        dialog.resize(960, 620)
        dialog.setMinimumSize(720, 480)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        hint = QLabel(
            'Summary from pandas DataFrame.describe(include="all") on the loaded file.',
        )
        hint.setObjectName('MutedLabel')
        hint.setWordWrap(True)
        layout.addWidget(hint)

        table = QTableWidget(dialog)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectItems)
        table.setSortingEnabled(False)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        row_labels = [str(idx) for idx in desc_df.index]
        col_labels = [str(col) for col in desc_df.columns]
        table.setRowCount(len(row_labels))
        table.setColumnCount(len(col_labels))
        table.setHorizontalHeaderLabels(col_labels)
        table.setVerticalHeaderLabels(row_labels)

        for r, row_name in enumerate(desc_df.index):
            for c, col_name in enumerate(desc_df.columns):
                value = desc_df.iat[r, c]
                if pd.isna(value):
                    text = ''
                elif isinstance(value, (float, np.floating)):
                    text = f'{float(value):.6g}'
                else:
                    text = str(value)
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                table.setItem(r, c, item)

        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table._desc_col_mins = self._data_description_column_min_widths(table)
        table._desc_col_layout_busy = False
        self._distribute_data_description_columns(table)

        class _DescViewportResizeFilter(QObject):
            def __init__(self, owner_table, redistribute, parent=None):
                super().__init__(parent)
                self._table = owner_table
                self._redistribute = redistribute

            def eventFilter(self, obj, event):
                if obj is self._table.viewport() and event.type() == QEvent.Resize:
                    self._redistribute()
                return False

        resize_filter = _DescViewportResizeFilter(
            table,
            lambda: self._distribute_data_description_columns(table),
            dialog,
        )
        table.viewport().installEventFilter(resize_filter)
        QTimer.singleShot(0, lambda: self._distribute_data_description_columns(table))

        layout.addWidget(table, 1)

        button_row = QHBoxLayout()
        button_row.setSpacing(8)

        export_btn = QPushButton('Export…')
        export_btn.setFixedHeight(34)
        export_btn.setMinimumWidth(110)
        export_btn.setToolTip('Export as CSV or Excel (.xlsx).')
        export_btn.setStyleSheet(
            brand_secondary_button_qss(font_size='12px', padding='4px 12px', radius='6px'),
        )
        export_btn.clicked.connect(
            lambda: self._export_data_description(desc_df, parent=dialog),
        )
        button_row.addWidget(export_btn)

        button_row.addStretch(1)

        close_btn = QPushButton('Close')
        close_btn.setFixedSize(100, 34)
        close_btn.clicked.connect(dialog.accept)
        button_row.addWidget(close_btn)

        layout.addLayout(button_row)
        dialog.exec_()

    def _data_description_column_min_widths(self, table: QTableWidget) -> List[int]:
        """Minimum widths so each header label stays fully visible."""
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        table.resizeColumnsToContents()
        fm = header.fontMetrics()
        pad = 28
        mins: List[int] = []
        for i in range(table.columnCount()):
            item = table.horizontalHeaderItem(i)
            label = item.text() if item is not None else ''
            if hasattr(fm, 'horizontalAdvance'):
                text_w = fm.horizontalAdvance(label) + pad
            else:
                text_w = fm.width(label) + pad
            width = max(int(table.columnWidth(i)), int(text_w), 72)
            mins.append(width)
            table.setColumnWidth(i, width)
        return mins

    def _distribute_data_description_columns(self, table: QTableWidget) -> None:
        """Grow columns with the window, never below header-visible minimums."""
        if getattr(table, '_desc_col_layout_busy', False):
            return
        mins = getattr(table, '_desc_col_mins', None)
        if not mins or table.columnCount() == 0:
            return
        n = min(len(mins), table.columnCount())
        mins = mins[:n]
        available = max(0, table.viewport().width())
        total_min = sum(mins)
        table._desc_col_layout_busy = True
        try:
            if available <= total_min:
                for i, minimum in enumerate(mins):
                    table.setColumnWidth(i, minimum)
                return
            extra = available - total_min
            allocated = 0
            for i, minimum in enumerate(mins):
                if i == n - 1:
                    share = extra - allocated
                else:
                    share = int(round(extra * (minimum / total_min))) if total_min else 0
                    allocated += share
                table.setColumnWidth(i, minimum + max(0, share))
        finally:
            table._desc_col_layout_busy = False

    def _export_data_description(
        self,
        desc_df: pd.DataFrame,
        *,
        parent=None,
    ) -> None:
        """Save describe() summary as CSV or Excel via one export dialog."""
        parent = parent or self
        stem = self._data_description_default_stem()
        default_name = f'{stem}_data_description.csv'
        file_filter = (
            'CSV Files (*.csv);;Excel Files (*.xlsx);;All Files (*)'
        )
        title = 'Export Data Description'

        out_dir = getattr(self, 'output_base_dir', '') or getattr(self, 'output_dir', '') or ''
        if out_dir and os.path.isdir(out_dir):
            start_dir = os.path.join(out_dir, default_name)
        else:
            start_dir = default_name

        file_path, selected_filter = QFileDialog.getSaveFileName(
            parent, title, start_dir, file_filter,
        )
        if not file_path:
            return

        lower = file_path.lower()
        selected = (selected_filter or '').lower()
        if 'excel' in selected or selected.endswith('*.xlsx)'):
            kind = 'xlsx'
        elif 'csv' in selected:
            kind = 'csv'
        elif lower.endswith('.xlsx'):
            kind = 'xlsx'
        else:
            kind = 'csv'

        try:
            if kind == 'xlsx':
                if lower.endswith('.csv'):
                    file_path = f'{file_path[:-4]}.xlsx'
                elif not lower.endswith('.xlsx'):
                    file_path = f'{file_path}.xlsx'
                desc_df.to_excel(file_path, index=True)
            else:
                if lower.endswith('.xlsx'):
                    file_path = f'{file_path[:-5]}.csv'
                elif not lower.endswith('.csv'):
                    file_path = f'{file_path}.csv'
                desc_df.to_csv(file_path, index=True)
        except Exception as exc:
            QMessageBox.critical(
                parent,
                'Export Error',
                f'Failed to export data description:\n{exc}',
            )
            return

        QMessageBox.information(
            parent,
            'Export Successful',
            f'Data description exported to:\n{file_path}',
        )
            
    def _unreduced_frame(self, attr: str):
        """Loaded data before column removal, so an unselected column comes back.

        Falls back to the current frame when no matching loaded copy exists
        (e.g. it was replaced by code that didn't record one).
        """
        current = getattr(self, attr)
        loaded = getattr(self, f'_loaded_{attr}', None)
        if loaded is None or not set(current.columns) <= set(loaded.columns) or len(loaded) != len(current):
            return current
        return loaded

    def auto_save_dataframe(self):
        """Apply column removals in memory; files are written when the pipeline runs."""
        if self.df is None:
            if hasattr(self, 'auto_save_status_label'):
                self.auto_save_status_label.setText("")
            return

        if hasattr(self, 'auto_save_status_label'):
            self.auto_save_status_label.setStyleSheet(
                "color: #007bff; font-size: 12px; font-weight: bold;",
            )
            self.auto_save_status_label.setText("Processing file...")

        allowed_exts = ['.csv', '.xlsx']
        _, ext = os.path.splitext(self.input_file_path or '')
        if ext.lower() not in allowed_exts:
            if hasattr(self, 'auto_save_status_label'):
                self.auto_save_status_label.setStyleSheet(
                    "color: red; font-size: 12px; font-weight: bold;",
                )
                self.auto_save_status_label.setText(
                    "Error: Only .csv and .xlsx files are supported!",
                )
            return

        try:
            df_to_save = self._unreduced_frame('df').copy()
            pending_remove = list(getattr(self, 'selected_columns_to_remove', []) or [])
            columns_to_remove = [
                col for col in pending_remove if col in df_to_save.columns
            ]
            if columns_to_remove:
                df_to_save = df_to_save.drop(columns=columns_to_remove)

            if self._column_removal_uses_named_pending_status():
                status = self._format_columns_will_be_removed_status(pending_remove)
                if not status:
                    status = "✓ File ready — outputs save when you run the pipeline"
            elif columns_to_remove:
                status = (
                    f"✓ Removed {len(columns_to_remove)} column(s); "
                    "files save when you run the pipeline"
                )
            else:
                status = "✓ File ready — outputs save when you run the pipeline"

            self.df = df_to_save.copy()
            self.first_checked_path = None

            if hasattr(self, 'auto_save_status_label'):
                self.auto_save_status_label.setStyleSheet(
                    "color: green; font-size: 12px; font-weight: bold;",
                )
                self.auto_save_status_label.setText(status)
            self._update_data_imbalance_status()
            self._update_binary_label_encoding_status()
            self._refresh_feature_selection_dataset_hint()
        except Exception as e:
            if hasattr(self, 'auto_save_status_label'):
                self.auto_save_status_label.setStyleSheet(
                    "color: red; font-size: 12px; font-weight: bold;",
                )
                self.auto_save_status_label.setText(
                    f"Error: Failed to prepare DataFrame - {str(e)}",
                )

    def auto_save_external_dataframe(self):
        """Apply column removals to external data in memory; saved on pipeline run."""
        if self.external_df is None:
            return

        try:
            df_to_save = self._unreduced_frame('external_df').copy()
            if hasattr(self, 'selected_columns_to_remove') and self.selected_columns_to_remove:
                columns_to_remove = [
                    col for col in self.selected_columns_to_remove if col in df_to_save.columns
                ]
                if columns_to_remove:
                    df_to_save = df_to_save.drop(columns=columns_to_remove)
            self.external_df = df_to_save.copy()
            self.first_checked_external_path = None
            logger.info("External data prepared in memory (saved when pipeline runs)")
        except Exception as e:
            logger.error(f"Failed to prepare external data: {e}")
            
    def save_file(self):
        """Save the loaded DataFrame (kept for backward compatibility)"""
        self.auto_save_dataframe()

    def _cleaning_config_label(self, text: str, width: int = 200) -> QLabel:
        """Boxed labels for Data Cleaning advanced config controls."""
        label = QLabel(text)
        label.setFixedSize(width, 34)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet(
            'color: #2d3436; font-weight: bold; font-size: 12px;'
            'border: 1px solid #b0b0b0; border-radius: 4px; background: #ffffff;'
        )
        return label
            
    def show_method_config(self, idx):
        """Show configuration options for the selected cleaning method"""
        while self.config_form.rowCount():
            self.config_form.removeRow(0)
        self.config_widgets = {}
        method = self._cleaning_combo_canonical()
        if not method or not self._is_outlier_cleaning_method(method):
            if hasattr(self, 'cleaning_status_label'):
                self.cleaning_status_label.setText(
                    'No Feature-Level method selected. No advanced outlier parameters to configure.'
                )
            return

        def _spin_box(min_v, max_v, value, *, decimals=None, step=None, tip=''):
            if decimals is None:
                w = QSpinBox()
                w.setRange(int(min_v), int(max_v))
                w.setValue(int(value))
            else:
                w = QDoubleSpinBox()
                w.setDecimals(decimals)
                w.setRange(float(min_v), float(max_v))
                w.setValue(float(value))
                if step is not None:
                    w.setSingleStep(step)
            w.setFixedWidth(120)
            w.setFixedHeight(34)
            if tip:
                w.setToolTip(tip)
            return w

        def _labeled_column(label_text, widget, *, label_width=160, extra=None):
            col = QHBoxLayout()
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(8)
            col.addWidget(self._cleaning_config_label(label_text, width=label_width))
            col.addWidget(widget)
            if extra is not None:
                col.addWidget(extra, 1)
            else:
                col.addStretch(1)
            wrap = QWidget()
            wrap.setLayout(col)
            return wrap

        # Feature-level methods: primary threshold + row/col/drop on one horizontal row.
        if method == 'Interquartile Range':
            spin = _spin_box(
                0.5, 5.0, 1.5, decimals=2, step=0.1,
                tip='Multiplier for IQR fences: Q1 − k×IQR and Q3 + k×IQR (classic default k=1.5).',
            )
            self.config_widgets['constant_value'] = spin
            primary = ('IQR Multiplier:', spin, 140)
        elif method == 'Z-Score':
            spin = _spin_box(
                0.5, 10.0, 3.0, decimals=2, step=0.1,
                tip='Flag cells with |Z-score| above this threshold.',
            )
            self.config_widgets['threshold'] = spin
            primary = ('Threshold:', spin, 110)
        elif method == 'Modified Z-Score':
            spin = _spin_box(
                0.5, 10.0, 3.5, decimals=2, step=0.1,
                tip='Flag cells with |modified Z| (median/MAD) above this threshold.',
            )
            self.config_widgets['threshold'] = spin
            primary = ('Threshold:', spin, 110)
        else:
            primary = None

        if primary is not None:
            # Same row as Threshold / IQR controls (beside More Configs...).
            note = QLabel(
                'Dropping columns/rows with excessive missing or outlier values is '
                'configured below, in "Missing / Outlier Threshold" — it '
                'applies regardless of cleaning method.'
            )
            note.setObjectName('MutedLabel')
            note.setWordWrap(False)
            note.setStyleSheet('color: #555; font-size: 11px;')
            note.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            wrap = _labeled_column(
                primary[0], primary[1], label_width=primary[2], extra=note,
            )
            wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.config_form.addRow(wrap)
        elif method == 'Isolation Forest':
            spin = _spin_box(
                0.001, 0.49, 0.05, decimals=3, step=0.01,
                tip='Expected fraction of outlier samples (rows) to drop.',
            )
            self.config_form.addRow(self._cleaning_config_label('Contamination:'), spin)
            self.config_widgets['contamination'] = spin
        elif method == 'Local Outlier Factor':
            n_spin = _spin_box(
                2, 500, 20,
                tip='Neighbor count for local density. Clamped to n_samples−1 at runtime.',
            )
            self.config_form.addRow(self._cleaning_config_label('n_neighbors:'), n_spin)
            self.config_widgets['n_neighbors'] = n_spin
            c_spin = _spin_box(
                0.001, 0.49, 0.05, decimals=3, step=0.01,
                tip='Expected fraction of outlier samples (rows) to drop.',
            )
            self.config_form.addRow(self._cleaning_config_label('Contamination:'), c_spin)
            self.config_widgets['contamination'] = c_spin
        elif method == 'DBSCAN':
            eps_spin = _spin_box(
                0.01, 50.0, 0.5, decimals=3, step=0.05,
                tip='Neighborhood radius on RobustScaler-transformed features.',
            )
            self.config_form.addRow(self._cleaning_config_label('eps:'), eps_spin)
            self.config_widgets['eps'] = eps_spin
            min_samples_spin = _spin_box(
                2, 500, 5,
                tip='Minimum neighbors to form a dense region. Noise points (−1) are dropped.',
            )
            self.config_form.addRow(self._cleaning_config_label('min_samples:'), min_samples_spin)
            self.config_widgets['min_samples'] = min_samples_spin
        elif method == 'One-Class SVM':
            nu_spin = _spin_box(
                0.001, 0.99, 0.1, decimals=3, step=0.01,
                tip='Upper bound on the fraction of outlier samples (rows) to drop.',
            )
            self.config_form.addRow(self._cleaning_config_label('nu:'), nu_spin)
            self.config_widgets['nu'] = nu_spin

        if self._is_sample_level_cleaning_method(method):
            note = QLabel(
                'Sample-level: flagged samples are dropped as whole rows. '
                'The column setting in "Missing / Outlier Threshold" (below) '
                'still applies (based on missing values only).'
            )
            note.setWordWrap(True)
            note.setStyleSheet('color: #555; font-size: 11px;')
            self.config_form.addRow(note)

        saved = getattr(self, 'cleaning_params', None) or {}
        if saved:
            self._apply_cleaning_params_to_widgets(saved)
    def _adjust_splits(self):
        """Adjust data splitting percentages - automatically calculate test percentage"""
        train = self.train_spin.value()
        
        # Calculate test percentage automatically (100% - train%)
        test = 100 - train
        
        # Update test spinbox value
        self.test_spin.blockSignals(True)
        self.test_spin.setValue(test)
        self.test_spin.blockSignals(False)
        
        # Update stored percentages
        self.train_pct = train
        self.test_pct = test
        if not self._train_on_all_data_selected():
            self._saved_normal_train_pct = float(train)

    def _train_on_all_data_selected(self) -> bool:
        return (
            getattr(self, 'current_mode', '') in (
                'classification', 'regression', 'survival',
            )
            and hasattr(self, 'train_on_all_data_checkbox')
            and bool(self.train_on_all_data_checkbox.isChecked())
        )

    def _classification_train_on_all_data_selected(self) -> bool:
        """Backward-compatible alias used by Results / Interpretability / Visualization."""
        return self._train_on_all_data_selected()

    def _validate_train_on_all_data(self):
        """Return (ok, message). Extra option requires a labeled External file."""
        if not self._train_on_all_data_selected():
            return True, ''
        path = getattr(self, 'external_test_file_path', '') or ''
        if not path or not os.path.exists(path):
            return False, MISSING_EXTERNAL_FOR_TRAIN_ON_ALL_MESSAGE
        return True, ''

    def _validate_classification_train_on_all_data(self):
        ok, message = self._validate_train_on_all_data()
        if not ok:
            return ok, message
        return self._validate_classification_class_split()

    def _validate_classification_class_split(self):
        """Return (ok, message): a stratified Train/Test split needs enough rows per class."""
        if getattr(self, 'current_mode', None) != 'classification' or self._train_on_all_data_selected():
            return True, ''
        df = getattr(self, 'df', None)
        label = self.get_selected_label_column() if hasattr(self, 'get_selected_label_column') else None
        if df is None or not label or label not in df.columns or not hasattr(self, 'test_spin'):
            return True, ''
        from classification.classification_imbalance import stratified_split_problem

        problem = stratified_split_problem(df[label], float(self.test_spin.value()))
        return (False, problem) if problem else (True, '')

    def _on_train_on_all_data_toggled(self, checked: bool):
        if checked and hasattr(self, 'train_spin') and self.train_spin.isEnabled():
            self._saved_normal_train_pct = float(self.train_spin.value())
        self._apply_train_on_all_data_ui(bool(checked), restore_saved=not checked)

    def _apply_train_on_all_data_ui(self, enabled: bool, restore_saved: bool = False):
        if not hasattr(self, 'train_spin'):
            return
        if enabled:
            self.train_spin.blockSignals(True)
            self.train_spin.setRange(0, 100)
            self.train_spin.setValue(100)
            self.train_spin.setEnabled(False)
            self.train_spin.blockSignals(False)
            if hasattr(self, 'test_spin'):
                self.test_spin.blockSignals(True)
                self.test_spin.setValue(0)
                self.test_spin.blockSignals(False)
            self.train_pct = 100.0
            self.test_pct = 0.0
        else:
            self.train_spin.setEnabled(True)
            self.train_spin.blockSignals(True)
            self.train_spin.setRange(NORMAL_TRAIN_MIN_PCT, NORMAL_TRAIN_MAX_PCT)
            if restore_saved:
                restore = float(getattr(self, '_saved_normal_train_pct', DEFAULT_TRAIN_PCT))
                restore = min(max(restore, NORMAL_TRAIN_MIN_PCT), NORMAL_TRAIN_MAX_PCT)
                self.train_spin.setValue(restore)
            self.train_spin.blockSignals(False)
            self._adjust_splits()

    def _update_data_splitting_for_mode(self):
        """Show the extra train-on-all option for Classification, Regression, and Survival."""
        supported = getattr(self, 'current_mode', '') in (
            'classification', 'regression', 'survival',
        )
        checkbox = getattr(self, 'train_on_all_data_checkbox', None)
        hint = getattr(self, 'train_on_all_data_hint_label', None)
        if checkbox is not None:
            checkbox.setVisible(supported)
        if hint is not None:
            hint.setVisible(supported)
        if not hasattr(self, 'train_spin'):
            return
        if not supported:
            self.train_spin.setEnabled(True)
            self.train_spin.setRange(0, 100)
            return
        self._apply_train_on_all_data_ui(bool(checkbox.isChecked()) if checkbox else False)

    def _update_search_algorithm_choice(self):
        """Update search algorithm choice"""
        # Delegate to HyperparameterTuningGUI module
        self.hyperparameter_tuning_gui._update_search_algorithm_choice()
            
    """Imputation method extra configuration"""
    def toggle_imp_method_visibility(self, method, checked):
        """Toggle imputation method selection"""
        if checked:
            # Initialize the configuration with default values
            if method == 'simple':
                # For simple imputation, set default strategy to 'median' (matching IMPUTATION_PARAM_GRIDS)
                self.imputation_configs[method] = {'method': method, 'strategy': 'median'}
            else:
                self.imputation_configs[method] = {'method': method}
        else:
            # Remove the configuration when unchecked
            self.imputation_configs.pop(method, None)
            
    """Update imputation config entry by user"""
    def _update_imp_config_entry(self, method, pname, widget):
        if isinstance(widget, QSpinBox) or isinstance(widget, QDoubleSpinBox):
            self.imputation_configs[method][pname] = widget.value()
        else:
            self.imputation_configs[method][pname] = widget.text()
            
    """Update imputation config combo by user"""
    def _update_imp_config_combo(self, method, pname, combo):
        """Update imputation config combo"""
        self.imputation_configs[method][pname] = combo.currentText()
        
    """method configuration"""
    def get_imputation_config(self):
        """Return checked imputation methods only; delegates to ImputationGUI."""
        if hasattr(self, 'imputation_gui') and self.imputation_gui is not None:
            return self.imputation_gui.get_imputation_config()
        # Fallback before the imputation panel exists: never invent selections.
        return []
        
    def toggle_scaling_method_visibility(self, method, checked):
        """Toggle scaling method selection"""
        # Delegate to ScalingGUI module (scaling_configs synced via property)
        self.scaling_gui.toggle_scaling_method_visibility(method, checked)
            
    def _update_scaling_config_entry(self, method, pname, widget):
        """Update scaling config entry"""
        # Delegate to ScalingGUI module (scaling_configs synced via property)
        self.scaling_gui._update_scaling_config_entry(method, pname, widget)
            
    def _update_scaling_config_combo(self, method, pname, combo):
        """Update scaling config combo"""
        # Delegate to ScalingGUI module (scaling_configs synced via property)
        self.scaling_gui._update_scaling_config_combo(method, pname, combo)
        
    def get_scaling_config(self):
        """Get scaling configuration"""
        # Delegate to ScalingGUI module
        return self.scaling_gui.get_scaling_config()
        
    def start_procedure(self):
        """Start the entire ML pipeline procedure (main thread + background resource sampler)."""
        if self._procedure_running:
            running_mode = getattr(self, '_procedure_running_mode', None) or 'another task'
            mode_labels = {
                'classification': 'Classification',
                'regression': 'Regression',
                'survival': 'Survival Analysis',
                'clustering': 'Clustering',
            }
            running_label = mode_labels.get(running_mode, str(running_mode).title())
            QMessageBox.warning(
                self,
                'Pipeline Running',
                f'A pipeline search is already running in {running_label}.\n\n'
                f'Switch to {running_label} to monitor progress, or stop the procedure '
                f'before starting a search in another task.',
            )
            return

        if not self.input_file_path or not os.path.exists(self.input_file_path):
            QMessageBox.warning(self, "Input Error", "Please select a valid input file in the Data Loading section.")
            return

        ok_split, split_msg = self._validate_classification_train_on_all_data()
        if not ok_split:
            QMessageBox.warning(self, "Data Splitting", split_msg)
            return

        ext_report = self._external_column_report()
        if ext_report is not None and ext_report.missing_targets:
            QMessageBox.critical(
                self, 'External Test Set Columns', format_external_column_report(ext_report),
            )
            return
        if ext_report is not None and ext_report.has_mismatch:
            logger.warning(
                'External test set columns differ from training:\n'
                + format_external_column_report(ext_report)
            )

        if not self._has_output_base_directory():
            QMessageBox.warning(self, "Output Error", "Please select an output directory in the Data Loading section.")
            return

        try:
            self._prepare_run_output_directory(force_new=True)
        except ValueError:
            QMessageBox.warning(self, "Output Error", "Please select an output directory in the Data Loading section.")
            return

        if self.df is None:
            QMessageBox.warning(
                self, "Data Processing Error",
                "Please complete the Data Loading step first.",
            )
            return

        if self.current_mode == 'survival':
            if not self.confirm_survival_eval_horizon_adjustments():
                return

        self._procedure_cancel_requested = False
        self._procedure_running = True
        self._procedure_running_mode = getattr(self, 'current_mode', 'classification')
        self._set_procedure_buttons_running(True)
        self._start_procedure_elapsed_timer()

        try:
            from shared.search.search_progress import clear_search_cancel, clear_search_progress
            clear_search_cancel(getattr(self, 'output_dir', None))
            clear_search_progress(getattr(self, 'output_dir', None))
            self._update_search_progress_display()
            self._set_procedure_progress(
                0, 'Starting procedure', 'Initializing pipeline run…', phase='procedure',
            )
            self._set_procedure_progress(
                2, 'Collecting configuration', 'Reading selected pipeline options from the GUI…', phase='procedure',
            )
            self.collect_configuration()
            self._check_procedure_cancelled()

            self._start_resource_monitor()

            self._set_procedure_progress(
                3, 'Data preparation', 'Running data reading, cleaning, and identification…', phase='data',
            )
            self.execute_data_pipeline()
            self._check_procedure_cancelled()

            self._set_procedure_progress(
                10, 'ML model search', 'Starting combinatorial model search…', phase='ml_search',
            )
            self._run_ml_search_with_live_ui()
            self._check_procedure_cancelled()

            self._set_procedure_progress(
                95, 'Finalizing results', 'Writing outputs and refreshing the Results view…', phase='finalize',
            )
            run_dir = self._attach_completed_run_results()
            self._set_procedure_progress(
                100, 'Procedure completed', 'All pipeline steps finished successfully.', phase='finalize',
            )
            if hasattr(self, 'results_gui'):
                self.results_gui.sync_filter_combos_from_results()
                self.results_gui.show_selected_results()
            if hasattr(self, 'visualization_gui'):
                viz = self.visualization_gui
                if hasattr(viz, '_refresh_classification_curve_viz_combos'):
                    viz._refresh_classification_curve_viz_combos()
            # Freeze elapsed before the modal dialog so the timer does not keep
            # counting while the user reads / dismisses the success message.
            self._stop_procedure_elapsed_timer()
            QMessageBox.information(
                self,
                "Success",
                "The entire ML pipeline has been executed successfully!\n\n"
                f"Results saved to:\n{run_dir or self.output_dir}",
            )

        except ProcedureCancelledError:
            mode = (
                getattr(self, '_procedure_running_mode', None)
                or getattr(self, 'current_mode', None)
            )
            partial_csv, n_finished = self._write_partial_final_results(mode)
            stopped_detail = (
                f'Stopped by user. Final_Results.csv was written from the {n_finished} '
                'combination(s) that finished (partial run).'
                if partial_csv else
                'Stopped by user. Use Rebuild Results in Parameter Tuning to write Final_Results.csv.'
            )
            self._set_procedure_progress(
                self.progress_bar.value() if hasattr(self, 'progress_bar') else 0,
                'Procedure stopped',
                stopped_detail,
                phase='procedure',
            )
            self._stop_procedure_elapsed_timer()
            if partial_csv:
                QMessageBox.information(
                    self,
                    "Stopped",
                    "The procedure was stopped.\n\n"
                    f"Final_Results.csv was written from the {n_finished} combination(s) "
                    f"that finished (partial run):\n{partial_csv}",
                )
            else:
                QMessageBox.information(
                    self,
                    "Stopped",
                    "The procedure was stopped.\n\n"
                    "To generate Final_Results.csv from any combinations that finished, "
                    "click Rebuild Results in the Parameter Tuning section.",
                )
        except Exception as e:
            from shared.search.ml_search_subprocess import format_user_crash_message

            raw = str(e)
            is_crash = self._is_procedure_crash_message(raw)
            mode = (
                getattr(self, '_procedure_running_mode', None)
                or getattr(self, 'current_mode', None)
            )
            partial_csv, n_finished = self._write_partial_final_results(mode)
            if partial_csv:
                partial_note = (
                    f'\n\nFinal_Results.csv was written from the {n_finished} combination(s) '
                    f'that finished (partial run):\n{partial_csv}'
                )
            elif n_finished:
                partial_note = (
                    f'\n\n{n_finished} combination(s) finished and were saved; click Rebuild Results '
                    'in Parameter Tuning to write Final_Results.csv from them.'
                )
            else:
                partial_note = ''
            if is_crash:
                crash_msg = format_user_crash_message(raw, reason_code='oom_cpu_ram') + partial_note
                self._set_procedure_progress(
                    self.progress_bar.value() if hasattr(self, 'progress_bar') else 0,
                    'Procedure crashed',
                    crash_msg,
                    phase='procedure',
                )
                self._stop_procedure_elapsed_timer()
                QMessageBox.critical(self, "Procedure Crashed", crash_msg)
                logger.error(f"Pipeline procedure crashed: {e}")
            else:
                error_msg = f"Pipeline execution failed: {raw}" + partial_note
                self._set_procedure_progress(
                    self.progress_bar.value() if hasattr(self, 'progress_bar') else 0,
                    'Procedure failed',
                    error_msg,
                    phase='procedure',
                )
                self._stop_procedure_elapsed_timer()
                QMessageBox.critical(self, "Error", error_msg)
                logger.error(f"Pipeline execution error: {e}")
        finally:
            self._abort_ml_search_worker()
            self._stop_resource_monitor()
            self._stop_procedure_elapsed_timer()
            self._procedure_running = False
            self._procedure_running_mode = None
            self._procedure_cancel_requested = False
            self._set_procedure_buttons_running(False)

    def stop_procedure(self):
        """Stop the running procedure immediately (kills search process tree)."""
        if not self._procedure_running:
            return
        self._procedure_cancel_requested = True
        from shared.search.search_progress import request_search_cancel
        request_search_cancel(self._live_procedure_output_dir())
        self._set_procedure_progress(
            self.progress_bar.value() if hasattr(self, 'progress_bar') else 0,
            'Stopping procedure',
            'Stopping combinations and removing pipeline cache…',
            phase='procedure',
        )
        QApplication.processEvents()
        self._abort_ml_search_worker()
        QApplication.processEvents()

    def reset_configuration(self):
        """Clear all user pipeline selections so a new configuration can be chosen."""
        if self._procedure_running:
            QMessageBox.information(
                self, "Busy",
                "Cannot reset configuration while a procedure is running. Stop the procedure first.",
            )
            return

        reply = QMessageBox.question(
            self,
            "Reset Configuration",
            "Reset the entire application to default settings?\n\n"
            "This will clear:\n"
            "• Input file, output folder, and external test file paths\n"
            "• Label column and columns marked for removal\n"
            "• Data cleaning (default: None / skip outliers; Feature-Level cell→NaN or "
            "Sample-Level row drop when selected) and all step selections\n"
            "• Imputation, scaling, feature selection, and model choices\n"
            "• Data split, task type, and hyperparameter tuning\n"
            "• Visualization pipeline selections and chart lists\n"
            "• Interpretability files, methods, and prepared explainers "
            "(all tasks)\n\n"
            "You can configure everything again from scratch.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        try:
            self._apply_configuration_reset()
        except Exception as exc:
            logger.exception("Configuration reset failed")
            QMessageBox.critical(
                self,
                "Reset Failed",
                f"Reset could not finish completely.\n\n{exc}\n\n"
                "Check the log for details and try again.",
            )
            return

        QMessageBox.information(
            self, "Reset Complete",
            "All settings were reset to defaults. Load your data and configure each step again.",
        )

    def _stacked_page(self, index: int):
        if not hasattr(self, 'stacked_widget') or index < 0 or index >= self.stacked_widget.count():
            return None
        return self.stacked_widget.widget(index)

    def _force_uncheck_all_checkboxes(self, root_widget):
        """Uncheck every toggle/checkbox in a widget tree (used for stacked step pages)."""
        if root_widget is None:
            return
        for cb in root_widget.findChildren(ToggleSwitch):
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
            cb.update()
        for cb in root_widget.findChildren(QCheckBox):
            cb.blockSignals(True)
            cb.setCheckState(Qt.Unchecked)
            cb.blockSignals(False)
            cb.update()

    def _reset_advanced_config_panels_on_page(self, page):
        """Hide every More Configs panel and clear parameter forms on a step page."""
        if page is None:
            return
        for btn in page.findChildren(QPushButton):
            if btn.text() in ('Hide Config', 'Hide Configs...'):
                btn.setText('More Configs...')
        for form in page.findChildren(QFormLayout):
            container = form.parentWidget()
            if container is not None:
                container.setVisible(False)
            while form.rowCount() > 0:
                form.removeRow(0)

    def _reset_checkbox_group(self, checkbox_dict, toggle_fn=None):
        """Uncheck every checkbox and clear related in-memory selection state."""
        for key, cb in list(checkbox_dict.items()):
            cb.blockSignals(True)
            cb.setCheckState(Qt.Unchecked)
            cb.blockSignals(False)
            if toggle_fn is not None:
                toggle_fn(key, False)

    def _reset_feature_selection_step(self):
        """Reset Feature Selection + Correlation Analysis on stacked page."""
        page = self._stacked_page(self.STACK_FEATURE_SELECTION)

        if hasattr(self, 'feature_selection_gui'):
            self.feature_selection_gui.reset_step_to_defaults()
        else:
            self.feature_selection_configs.clear()

        self._force_uncheck_all_checkboxes(page)
        self._reset_advanced_config_panels_on_page(page)
        self._reset_correlation_controls()
        self._hide_config_panels(getattr(self, 'feature_method_config_widgets', {}))
        self._reset_config_buttons(getattr(self, 'feature_method_config_buttons', {}))

    def _reset_classifiers_step(self):
        """Reset Classifiers step (checkboxes on main window, page index STACK_CLASSIFIERS)."""
        page = self._stacked_page(self.STACK_CLASSIFIERS)

        boxes = getattr(self, 'classifier_checkboxes', {})
        for name in list(boxes.keys()):
            cb = boxes[name]
            cb.blockSignals(True)
            cb.setCheckState(Qt.Unchecked)
            cb.blockSignals(False)
            self.toggle_classifier_method_visibility(name, False)

        self.classifier_configs.clear()
        self._force_uncheck_all_checkboxes(page)
        self._reset_advanced_config_panels_on_page(page)
        self._hide_config_panels(getattr(self, 'classifier_config_widgets', {}))
        self._reset_config_buttons(getattr(self, 'classifier_config_buttons', {}))

    def _reset_correlation_controls(self):
        """Reset Correlation Analysis widgets on the Data Cleaning step."""
        page = self._stacked_page(self.STACK_DATA_CLEANING)
        if page is not None:
            group = page.findChild(QGroupBox, 'correlation_analysis_group')
            if group is not None:
                for combo in group.findChildren(QComboBox):
                    if combo.count() > 0:
                        combo.blockSignals(True)
                        combo.setCurrentIndex(0)
                        combo.blockSignals(False)
                for spin in group.findChildren(QDoubleSpinBox):
                    spin.blockSignals(True)
                    spin.setValue(0.99)
                    spin.blockSignals(False)

        if hasattr(self, 'correlation_analysis_checkbox') and self.correlation_analysis_checkbox is not None:
            self.correlation_analysis_checkbox.blockSignals(True)
            self.correlation_analysis_checkbox.setChecked(False)
            self.correlation_analysis_checkbox.blockSignals(False)
        if hasattr(self, 'correlation_method_combo') and self.correlation_method_combo is not None:
            self.correlation_method_combo.blockSignals(True)
            self.correlation_method_combo.setCurrentIndex(0)
            self.correlation_method_combo.blockSignals(False)
        if hasattr(self, 'correlation_threshold_spin') and self.correlation_threshold_spin is not None:
            self.correlation_threshold_spin.blockSignals(True)
            self.correlation_threshold_spin.setValue(0.99)
            self.correlation_threshold_spin.blockSignals(False)
        self._toggle_correlation_controls_enabled(False)

    def _reset_cleaning_to_defaults(self):
        """Data cleaning: nothing selected (skip outliers) with More Configs hidden."""
        if hasattr(self, 'clean_combo'):
            self._set_cleaning_method(self.CLEANING_METHOD_NONE)
        if hasattr(self, 'sample_level_clean_combo'):
            self._set_sample_level_method(self.CLEANING_METHOD_NONE)
        if hasattr(self, 'advanced_config_widget'):
            self.advanced_config_widget.setVisible(False)
        if hasattr(self, 'clean_btn'):
            self.clean_btn.setText('More Configs...')
        if hasattr(self, 'config_form'):
            while self.config_form.rowCount():
                self.config_form.removeRow(0)
        self.config_widgets = {}
        self.cleaning_params = {}
        self._update_cleaning_advanced_controls_enabled()

    def _apply_configuration_reset(self):
        """Reset all user-facing settings to application defaults."""
        # --- Data loading / file selection ---
        self.clear_file_selections()
        if hasattr(self, 'auto_save_status_label'):
            self.auto_save_status_label.clear()

        # --- Data cleaning ---
        self._reset_cleaning_to_defaults()

        # Feature selection + correlation, and classifiers (reset early: user-reported problem area)
        self._reset_feature_selection_step()
        self._reset_classifiers_step()
        self._reset_survival_models_step()
        self._reset_clustering_models_step()

        # --- Imputation ---
        self._reset_checkbox_group(
            getattr(self, 'imp_method_checkboxes', {}),
            self.imputation_gui.toggle_imp_method_visibility if hasattr(self, 'imputation_gui') else None,
        )
        self.imputation_configs.clear()
        self._hide_config_panels(getattr(self, 'imp_method_config_widgets', {}))
        self._reset_config_buttons(getattr(self, 'imp_method_config_buttons', {}))

        # Scaling (some methods store None in scaling_method_config_buttons, handled in helpers)
        self._reset_checkbox_group(
            getattr(self, 'scaling_method_checkboxes', {}),
            self.scaling_gui.toggle_scaling_method_visibility if hasattr(self, 'scaling_gui') else None,
        )
        self.scaling_configs.clear()
        self._hide_config_panels(getattr(self, 'scaling_method_config_widgets', {}))
        self._reset_config_buttons(getattr(self, 'scaling_method_config_buttons', {}))

        # Regressors
        if hasattr(self, 'regressors_gui'):
            self._reset_checkbox_group(
                self.regressors_gui.regressor_checkboxes,
                self.regressors_gui.toggle_regressor_method_visibility,
            )
            self.regressor_configs.clear()
            self._hide_config_panels(self.regressors_gui.regressor_config_widgets)
            self._reset_config_buttons(self.regressors_gui.regressor_config_buttons)

        self.survival_configs.clear()

        # Data splitting
        if hasattr(self, 'train_on_all_data_checkbox'):
            self.train_on_all_data_checkbox.blockSignals(True)
            self.train_on_all_data_checkbox.setChecked(False)
            self.train_on_all_data_checkbox.blockSignals(False)
        self._saved_normal_train_pct = DEFAULT_TRAIN_PCT
        if hasattr(self, 'train_spin'):
            self.train_spin.setEnabled(True)
            self.train_spin.setRange(NORMAL_TRAIN_MIN_PCT, NORMAL_TRAIN_MAX_PCT)
            self.train_spin.setValue(80)
        if hasattr(self, 'test_spin'):
            self.test_spin.setValue(20)

        # Data cleaning method
        if hasattr(self, 'clean_combo'):
            self.clean_combo.setCurrentIndex(0)
        if hasattr(self, 'sample_level_clean_combo'):
            self.sample_level_clean_combo.setCurrentIndex(0)
        if hasattr(self, 'config_widgets'):
            self.config_widgets = {}

        # Task type (classification), before re-applying multi-class rules
        if hasattr(self, 'task_type_combo'):
            self.task_type_combo.setCurrentIndex(0)

        # Hyperparameter tuning
        if hasattr(self, 'random_radio'):
            self.random_radio.setChecked(True)
        if hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui._update_search_algorithm_choice()
            self.hyperparameter_tuning_gui.reset_resource_usage_to_defaults()
        if hasattr(self, 'cv_method_combo'):
            self.cv_method_combo.setCurrentText(
                default_cv_method_for_mode(self.current_mode)
            )
        if hasattr(self, 'cv_splits_spin'):
            self.cv_splits_spin.setValue(5)
        if hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui.set_search_budget_profile(
                DEFAULT_SEARCH_BUDGET_PROFILE,
                apply_cv_splits=False,
            )
            self.hyperparameter_tuning_gui.set_random_search_n_iter(DEFAULT_RANDOM_SEARCH_N_ITER)
        elif hasattr(self, 'search_budget_combo') and self.search_budget_combo is not None:
            self.search_budget_profile = DEFAULT_SEARCH_BUDGET_PROFILE
            self.search_budget_combo.blockSignals(True)
            self.search_budget_combo.setCurrentText(DEFAULT_SEARCH_BUDGET_PROFILE)
            self.search_budget_combo.blockSignals(False)
        if hasattr(self, 'random_search_n_iter_spin') and not hasattr(self, 'hyperparameter_tuning_gui'):
            self.random_search_n_iter_spin.setValue(DEFAULT_RANDOM_SEARCH_N_ITER)
        if hasattr(self, 'bootstrap_ci_checkbox'):
            self.bootstrap_ci_checkbox.setChecked(False)
        if hasattr(self, 'bootstrap_iterations_spin'):
            self.bootstrap_iterations_spin.setValue(DEFAULT_BOOTSTRAP_ITERATIONS)
            self.bootstrap_iterations_spin.setEnabled(
                bool(getattr(self, 'bootstrap_ci_checkbox', None)
                     and self.bootstrap_ci_checkbox.isChecked())
            )
        if hasattr(self, 'imbalance_mode_combo'):
            self.imbalance_mode_combo.setCurrentText(IMBALANCE_MODE_AUTO)
        if hasattr(self, 'balance_strategy_combo'):
            self.balance_strategy_combo.setCurrentText(BALANCE_STRATEGY_NONE)

        # Collected / cached configuration snapshots
        self.imputation_config = []
        self.scaling_config = []
        self.feature_selection_config = []
        self.classifiers_config = {}
        self.regressors_config = {}
        self.data_splitting_config = {}
        self.hyperparameter_config = {}
        self.plotting_config = []
        self.correlation_config = {}
        self.survival_config = {}
        self.config = {}
        self.search_algorithm_choice = SEARCH_METHOD_RANDOM
        self.search_budget_profile = DEFAULT_SEARCH_BUDGET_PROFILE

        if hasattr(self, 'results_file_path'):
            self.results_file_path = None
        if hasattr(self, 'results_file_display'):
            self.results_file_display.clear()
            self.results_file_display.setPlaceholderText('No results file loaded')

        # Visualization + Interpretability (late pipeline steps)
        if hasattr(self, 'visualization_gui') and hasattr(
            self.visualization_gui, 'reset_all_to_defaults',
        ):
            self.visualization_gui.reset_all_to_defaults()
        if hasattr(self, 'interpretability_gui') and hasattr(
            self.interpretability_gui, 'reset_all_to_defaults',
        ):
            self.interpretability_gui.reset_all_to_defaults()

        self._abort_ml_search_worker()
        self._stop_resource_monitor()
        self._procedure_running = False
        self._procedure_running_mode = None
        self._procedure_cancel_requested = False
        if hasattr(self, 'progress_bar'):
            self.progress_bar.setValue(0)
        self._set_procedure_buttons_running(False)
        if hasattr(self, 'reset_procedure_status'):
            self.reset_procedure_status()

        if hasattr(self, 'task_type_combo'):
            self._on_task_type_changed(self.task_type_combo.currentText())

        self.refresh_selected_configuration()

        page = self._stacked_page(self.STACK_FEATURE_SELECTION)
        if page is not None:
            page.update()
        page = self._stacked_page(self.STACK_CLASSIFIERS)
        if page is not None:
            page.update()
        QApplication.processEvents()

        self._save_mode_state(self.current_mode)

    @staticmethod
    def _hide_config_panels(config_widgets: dict):
        for entry in config_widgets.values():
            if not entry:
                continue
            widget, _form = entry
            if widget is not None:
                widget.setVisible(False)

    @staticmethod
    def _reset_config_buttons(config_buttons: dict):
        for btn in config_buttons.values():
            if btn is not None:
                btn.setText('More Configs...')

    def _set_procedure_buttons_running(self, running: bool):
        if hasattr(self, 'start_procedure_btn'):
            self.start_procedure_btn.setEnabled(not running)
        if hasattr(self, 'stop_procedure_btn'):
            self.stop_procedure_btn.setEnabled(running)
        if hasattr(self, 'reset_configuration_btn'):
            self.reset_configuration_btn.setEnabled(not running)
        if hasattr(self, 'rebuild_results_btn'):
            self.rebuild_results_btn.setEnabled(not running)
        if hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui.set_configuration_panels_frozen(running)
            self.hyperparameter_tuning_gui.refresh_procedure_cross_task_notice()

    def _check_procedure_cancelled(self):
        if self._procedure_cancel_requested:
            self._abort_ml_search_worker()
            raise ProcedureCancelledError("Procedure stopped by user.")

    def _abort_ml_search_worker(self):
        """Immediately stop ML search by killing the search process tree."""
        from shared.search.search_progress import request_search_cancel
        request_search_cancel(self._live_procedure_output_dir() or getattr(self, 'output_dir', None))

        if self._ml_search_loop is not None:
            self._ml_search_loop.quit()

        worker = self._ml_search_worker
        # Kill child OS process (+ loky grandchildren) first; do not wait for fits.
        if worker is not None:
            try:
                worker.request_cancel()
            except Exception:
                pass
        try:
            from shared.search.resource_monitor import ResourceMonitor, PSUTIL_AVAILABLE
            if PSUTIL_AVAILABLE:
                pid = getattr(worker, 'search_pid', None) if worker is not None else None
                if pid:
                    ResourceMonitor.kill_process_tree(pid)
                ResourceMonitor().kill_worker_processes()
        except Exception:
            pass
        try:
            from joblib.externals.loky import get_reusable_executor
            get_reusable_executor().shutdown(wait=False, kill_workers=True)
        except Exception:
            pass

        if worker is not None and worker.isRunning():
            # Process is already killed; join the thin QThread quickly.
            if not worker.wait(500):
                worker.terminate()
                worker.wait(200)
        # Drop leftover joblib cache after kill so Stop does not leave multi-GB
        # ``.pipeline_cache`` folders (SEARCH finally may not run).
        self._clear_live_pipeline_cache()
        # Keep references until the poll loop observes the stopped worker; callers
        # clear them in ``finally`` after cancel handling.

    def _clear_live_pipeline_cache(self) -> None:
        """Delete ``.pipeline_cache`` under the in-flight run folder."""
        try:
            from shared.pipeline.pipeline_cache import clear_output_pipeline_cache
            folder = self._live_procedure_output_dir() or getattr(self, 'output_dir', None)
            clear_output_pipeline_cache(folder)
        except Exception as exc:
            logger.warning(f'Could not remove pipeline cache after stop: {exc}')

    def _set_procedure_progress(
        self,
        percent: int,
        step: str,
        detail: str = '',
        *,
        phase: str = 'procedure',
    ):
        """Update progress bar and detail label for the current pipeline step."""
        app = QApplication.instance()
        app_thread = app.thread() if app is not None else None
        if app_thread is not None and QThread.currentThread() is not app_thread:
            QTimer.singleShot(
                0,
                lambda p=percent, s=step, d=detail, ph=phase: self._set_procedure_progress(
                    p, s, d, phase=ph,
                ),
            )
            return
        pct = max(0, min(100, int(percent)))
        if hasattr(self, 'progress_bar'):
            # During combinatorial search, never rewind the bar below live combo %.
            if phase == 'ml_search' and pct < 95 and hasattr(self, 'progress_bar'):
                current = self.progress_bar.value()
                if pct < current:
                    pct = current
            self.progress_bar.setValue(pct)
        from shared.search.search_progress import format_progress_status_text, report_procedure_step
        output_dir = self._live_procedure_output_dir()
        if output_dir and getattr(self, '_procedure_running', False):
            report_procedure_step(output_dir, step, phase=phase, detail=detail)
        if hasattr(self, 'current_combination_label'):
            # Live combo details come from search_progress.json; do not overwrite
            # them with a coarse procedure label while ML search is running.
            if phase == 'ml_search' and pct < 95:
                self._update_search_progress_display()
                # If search has not initialized the progress file yet, show coarse text.
                if not (self.current_combination_label.toPlainText() or '').strip():
                    self.current_combination_label.setText(format_progress_status_text({
                        'phase': phase,
                        'step': step,
                        'detail': detail,
                    }))
            else:
                self.current_combination_label.setText(format_progress_status_text({
                    'phase': phase,
                    'step': step,
                    'detail': detail,
                }))
        QApplication.processEvents()

    def _set_procedure_status(self, text: str, color: str):
        """Backward-compatible alias; maps to the detailed progress label."""
        self._set_procedure_progress(
            self.progress_bar.value() if hasattr(self, 'progress_bar') else 0,
            text,
            phase='procedure',
        )

    def _start_resource_monitor(self):
        if hasattr(self, 'resource_usage_label'):
            if PSUTIL_AVAILABLE:
                self.resource_usage_label.setText("CPU / RAM: measuring...")
            else:
                self.resource_usage_label.setText('CPU/RAM: pip install psutil')
        self._resource_sampler = ResourceSamplerThread(self)
        cfg = getattr(self, 'hyperparameter_config', None) or {}
        self._resource_sampler.set_planned_parallel(cfg.get('n_jobs_outer'))
        self._resource_sampler.usage_updated.connect(
            self._apply_resource_usage, Qt.QueuedConnection
        )
        self._resource_sampler.start()

    def _format_procedure_elapsed(self, elapsed_seconds: float) -> str:
        total = max(0, int(elapsed_seconds))
        minutes = total // 60
        return f'Elapsed: {total} s ({minutes} min)'

    def _start_procedure_elapsed_timer(self):
        """Start wall-clock timer for the whole Start Procedure run."""
        self._procedure_start_time = time.perf_counter()
        if hasattr(self, 'procedure_elapsed_label'):
            self.procedure_elapsed_label.setText(self._format_procedure_elapsed(0))
        if self._procedure_elapsed_timer is None:
            self._procedure_elapsed_timer = QTimer(self)
            self._procedure_elapsed_timer.setInterval(1000)
            self._procedure_elapsed_timer.timeout.connect(self._update_procedure_elapsed_label)
        self._update_procedure_elapsed_label()
        self._procedure_elapsed_timer.start()

    def _update_procedure_elapsed_label(self):
        if self._procedure_start_time is None or not hasattr(self, 'procedure_elapsed_label'):
            return
        elapsed = time.perf_counter() - self._procedure_start_time
        self.procedure_elapsed_label.setText(self._format_procedure_elapsed(elapsed))

    def _stop_procedure_elapsed_timer(self, reset: bool = False):
        """Stop the procedure timer; keep final elapsed time unless reset=True.

        Freezes the displayed value by clearing ``_procedure_start_time`` after the
        last update so a later stop (e.g. in ``finally`` after a modal dialog)
        cannot bump the count for time spent waiting on the user.
        """
        if self._procedure_elapsed_timer is not None:
            self._procedure_elapsed_timer.stop()
        if reset:
            self._procedure_start_time = None
            if hasattr(self, 'procedure_elapsed_label'):
                self.procedure_elapsed_label.setText('Elapsed: —')
            return
        if self._procedure_start_time is not None:
            self._update_procedure_elapsed_label()
            self._procedure_start_time = None

    def _stop_resource_monitor(self):
        if self._resource_sampler is not None:
            self._resource_sampler.stop()
            self._resource_sampler.wait(3000)
            self._resource_sampler = None
        if hasattr(self, 'resource_usage_label'):
            self.resource_usage_label.setText("CPU / RAM: —")
        if getattr(self, '_procedure_running', False):
            return
        if hasattr(self, 'current_combination_label'):
            self.current_combination_label.setText('')
        from shared.search.search_progress import clear_search_progress
        clear_search_progress(self._live_procedure_output_dir() or getattr(self, 'output_dir', None))

    def _apply_resource_usage(self, usage: dict):
        if not hasattr(self, 'resource_usage_label'):
            return
        cfg = getattr(self, 'hyperparameter_config', None) or {}
        if usage.get('planned_parallel') is None and cfg.get('n_jobs_outer') is not None:
            usage = dict(usage)
            usage['planned_parallel'] = cfg.get('n_jobs_outer')
        self.resource_usage_label.setText(ResourceMonitor.format_usage_label_compact(usage))
        tip = (
            'Live usage of the QuadML process tree (GUI + search + combo workers).\n\n'
            'CPU busy = cores QuadML is using right now (rises when combinations run).\n'
            'plan N× = Resource Usage budget (max simultaneous combinations) — '
            'not the same as current busy cores.\n\n'
            'RAM app = memory of QuadML processes only.\n'
            'sys used/total = whole machine (includes other apps/OS).\n\n'
            'live procs = OS processes in the QuadML tree '
            '(should grow when parallel combo workers start).'
        )
        self.resource_usage_label.setToolTip(tip)
        self._update_search_progress_display()

    def _update_search_progress_display(self):
        if not hasattr(self, 'current_combination_label'):
            return
        # Do not overwrite the immediate Stop status with stale combination progress.
        if getattr(self, '_procedure_cancel_requested', False):
            return
        from shared.search.search_progress import (
            clear_search_progress,
            format_progress_status_text,
            ml_search_progress_percent,
            PROGRESS_SEARCH_BASE,
            PROGRESS_SEARCH_SPAN,
            read_search_progress,
        )
        output_dir = self._live_procedure_output_dir()
        if not getattr(self, '_procedure_running', False) or not output_dir:
            self.current_combination_label.setText('')
            return
        state = read_search_progress(output_dir)
        text = format_progress_status_text(state)
        self.current_combination_label.setText(text)
        pct = ml_search_progress_percent(
            state, base=PROGRESS_SEARCH_BASE, span=PROGRESS_SEARCH_SPAN,
        )
        if pct is not None and hasattr(self, 'progress_bar'):
            current = self.progress_bar.value()
            if pct > current:
                self.progress_bar.setValue(pct)
        if not text and not state and not getattr(self, '_procedure_running', False):
            clear_search_progress(output_dir)
    def reset_procedure_status(self):
        """Reset the procedure status to initial state"""
        self._procedure_cancel_requested = True
        self._abort_ml_search_worker()
        self._stop_resource_monitor()
        self._stop_procedure_elapsed_timer(reset=True)
        self._procedure_running = False
        self._procedure_running_mode = None
        self._procedure_cancel_requested = False
        self.progress_bar.setValue(0)
        self._set_procedure_buttons_running(False)
        
    def get_feature_selection_config(self):
        """Get feature selection configuration"""
        # Delegate to FeatureSelectionGUI module
        return self.feature_selection_gui.get_feature_selection_config()
    
    def get_regressor_config(self):
        """Get regressor configuration"""
        # Delegate to RegressorsGUI module
        return self.regressors_gui.regressor_configs
        

            
    
    def show_classifier_method_info(self, clf_name):
        """Show information about the classifier method"""
        # Delegate to ClassifiersGUI module
        self.classifiers_gui.show_classifier_method_info(clf_name)
    
    def get_classifier_method_description(self, clf_name):
        """Get description for classifier method"""
        # Delegate to ClassifiersGUI module
        return self.classifiers_gui.get_classifier_method_description(clf_name)
    
    def get_classifier_method_link(self, clf_name):
        """Get external link for classifier method"""
        # Delegate to ClassifiersGUI module
        return self.classifiers_gui.get_classifier_method_link(clf_name)
    
    def get_correlation_method_description(self, method_name):
        """Get description for correlation method"""
        shared_params = (
            'Parameters / hyperparameters:\n'
            'Correlation Threshold:\n'
            '  Absolute feature–feature correlation cutoff (0 to 1).\n'
            '  A pair is treated as redundant when |r| >= threshold.\n'
            '  Higher threshold → fewer features removed (stricter redundancy rule).\n'
            '  Lower threshold → more features removed (more aggressive filtering).\n'
            '  Default in QuadML: 0.99.\n\n'
            'Keep / remove rule:\n'
            '  For each highly correlated pair, QuadML keeps the feature more associated '
            'with the outcome (higher |feature–outcome correlation|) and removes the other.\n'
            '  If outcome association is unavailable or tied, the higher-variance feature is kept.\n\n'
            'Fitted inside cross-validation:\n'
            '  The filter is a pipeline step, refitted on the training rows of each CV fold '
            '(after outlier cleaning, before imputation), so the CV score does not see the '
            'held-out rows.\n'
            '  The final model refits it on the whole training set; the same features are then '
            'dropped from the test set and from any external test set (no re-fitting on test/external).\n'
            '  Correlations use the rows where both values are present.\n\n'
            'Note: Labels / IDs / survival duration–event columns are protected and not removed.'
        )
        descriptions = {
            'pearson': (
                'Measures linear correlation between two continuous variables '
                '(Pearson’s r).\n\n'
                'Key points:\n'
                '- Detects linear relationships between features\n'
                '- Range: −1 to +1\n'
                '- Sensitive to outliers\n'
                '- Best when relationships are roughly linear and data are continuous\n'
                '- Fast on large feature sets\n\n'
                'When to use:\n'
                '- Continuous numeric features\n'
                '- Approximately linear associations\n'
                '- Normally distributed-ish data (helpful, not strictly required)\n\n'
                'Interpretation of |r|:\n'
                '- 0.0–0.3: weak\n'
                '- 0.3–0.7: moderate\n'
                '- 0.7–1.0: strong\n\n'
                f'{shared_params}'
            ),
            'spearman': (
                'Measures monotonic correlation using ranks (Spearman’s ρ).\n\n'
                'Key points:\n'
                '- Detects monotonic relationships (not necessarily linear)\n'
                '- Range: −1 to +1\n'
                '- More robust to outliers than Pearson\n'
                '- Uses ranks instead of raw values\n'
                '- Useful for skewed or ordinal-like numeric data\n\n'
                'When to use:\n'
                '- Non-normal / skewed features\n'
                '- Monotonic but non-linear relationships\n'
                '- Data with outliers where Pearson may be unstable\n\n'
                'Interpretation of |ρ|:\n'
                '- 0.0–0.3: weak\n'
                '- 0.3–0.7: moderate\n'
                '- 0.7–1.0: strong\n\n'
                f'{shared_params}'
            ),
        }
        return descriptions.get(method_name.lower(), f"{method_name} is a correlation analysis method.")
    
    def get_correlation_method_link(self, method_name):
        """Get external link for correlation method"""
        links = {
            'pearson': 'https://en.wikipedia.org/wiki/Pearson_correlation_coefficient',
            'spearman': 'https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient'
        }
        return links.get(method_name.lower(), 'https://en.wikipedia.org/wiki/Correlation')
    
    def show_correlation_method_info(self, method_name):
        """Show information about the correlation method"""
        description = self.get_correlation_method_description(method_name)
        link = self.get_correlation_method_link(method_name)
        
        # Create custom dialog
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Correlation Method: {method_name.title()}")
        dialog.setModal(False)
        dialog.setFixedSize(680, 620)
        
        layout = QVBoxLayout(dialog)
        
        # Text display
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont("Arial", 9))
        text_display.setStyleSheet("""
            QTextEdit {
                border: 1px solid #d0d0d0;
                border-radius: 4px;
                background-color: white;
                padding: 10px;
            }
        """)
        
        # Format the text
        formatted_text = f"""
{method_name.title()} Correlation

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
        
        # Create clickable link button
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
            import webbrowser
            webbrowser.open(link)
        
        link_button.clicked.connect(open_link)
        link_layout.addWidget(link_button)
        link_layout.addStretch()
        
        layout.addLayout(link_layout)
        
        # Close button
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.close)
        close_button.setStyleSheet("""
            QPushButton {
                background-color: #f0f0f0;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
        """)
        layout.addWidget(close_button)
        
        dialog.exec_()
    
    def show_parameter_tuning_method_info(self, method):
        """Show information about the parameter tuning method"""
        # Delegate to HyperparameterTuningGUI module
        self.hyperparameter_tuning_gui.show_parameter_tuning_method_info(method)
    
    def get_parameter_tuning_method_description(self, method):
        """Get description for parameter tuning method"""
        # Delegate to HyperparameterTuningGUI module
        return self.hyperparameter_tuning_gui.get_parameter_tuning_method_description(method)
    
    def get_parameter_tuning_method_link(self, method):
        """Get external link for parameter tuning method"""
        # Delegate to HyperparameterTuningGUI module
        return self.hyperparameter_tuning_gui.get_parameter_tuning_method_link(method)
    
    def show_cv_info(self):
        """Show information about cross-validation splits"""
        # Delegate to HyperparameterTuningGUI module
        self.hyperparameter_tuning_gui.show_cv_info()
    
    def show_cv_method_info(self):
        """Show information about different CV methods"""
        # Delegate to HyperparameterTuningGUI module
        self.hyperparameter_tuning_gui.show_cv_method_info()
    
    def get_cv_method_description(self, method):
        """Get detailed description for CV method"""
        # Delegate to HyperparameterTuningGUI module
        return self.hyperparameter_tuning_gui.get_cv_method_description(method)
    
    def toggle_classifier_advanced_config(self, clf_name):
        """Toggle advanced configuration for classifier (widgets live on main window)."""
        if clf_name not in self.classifier_config_widgets:
            return
        config_widget, form = self.classifier_config_widgets[clf_name]
        config_btn = self.classifier_config_buttons.get(clf_name)
        if config_btn is None:
            return
        is_visible = config_widget.isVisible()
        config_widget.setVisible(not is_visible)
        if is_visible:
            config_btn.setText('More Configs...')
        else:
            config_btn.setText('Hide Configs...')
            self.classifiers_gui.show_classifier_method_config(clf_name, form)
            self.classifiers_gui.ensure_config_visibility(config_widget)
            QTimer.singleShot(100, self.classifiers_gui.update_scroll_area_layout)
    
    """Show configuration form for classifier method"""
    def show_classifier_method_config(self, clf_name, form):
        # Delegate to ClassifiersGUI module
        self.classifiers_gui.show_classifier_method_config(clf_name, form)
    
    def toggle_classifier_method_visibility(self, clf_name, checked):
        """Toggle classifier method visibility"""
        # Delegate to ClassifiersGUI module (classifier_configs synced via property)
        self.classifiers_gui.toggle_classifier_method_visibility(clf_name, checked)
    
    def _update_classifier_config_entry(self, clf_name, pname, widget):
        """Update classifier config entry"""
        # Delegate to ClassifiersGUI module (classifier_configs synced via property)
        self.classifiers_gui._update_classifier_config_entry(clf_name, pname, widget)
    
    def ensure_config_visibility(self, config_widget):
        """Ensure that the configuration widget is visible in the scroll area"""
        # Delegate to ClassifiersGUI module
        self.classifiers_gui.ensure_config_visibility(config_widget)
    
    """Force a layout update of the scroll area to ensure proper sizing"""
    def update_scroll_area_layout(self):
        # Delegate to ClassifiersGUI module
        self.classifiers_gui.update_scroll_area_layout()
            
    """Get selected classifiers configuration"""
    def get_selected_classifiers(self):
        def ensure_classifier_prefix(d):
            new_d = {}
            for k, v in d.items():
                if '__' in k:
                    param = k.split('__', 1)[1]
                else:
                    param = k
                new_d[f'classifier__{param}'] = v
            return new_d
        return {
            name: ensure_classifier_prefix({k: v for k, v in params.items() if k != 'classifier'})
            for name, params in self.classifier_configs.items()
            if self.classifier_checkboxes.get(name) and self.classifier_checkboxes[name].isChecked()
        }
    
    """Get selected regressors configuration"""
    def get_selected_regressors(self):
        def ensure_regressor_prefix(d):
            new_d = {}
            for k, v in d.items():
                if '__' in k:
                    param = k.split('__', 1)[1]
                else:
                    param = k
                new_d[f'regressor__{param}'] = v
            return new_d
        return {
            name: ensure_regressor_prefix({k: v for k, v in params.items() if k != 'regressor'})
            for name, params in self.regressor_configs.items()
            if self.regressors_gui.regressor_checkboxes.get(name) and self.regressors_gui.regressor_checkboxes[name].isChecked()
        }
    
    def get_selected_survival_models(self):
        if hasattr(self, 'survival_gui'):
            return self.survival_gui.get_selected_survival_models()
        return {}

    def toggle_survival_method_visibility(self, model_name, checked):
        if hasattr(self, 'survival_gui'):
            self.survival_gui.toggle_survival_method_visibility(model_name, checked)

    def _reset_survival_models_step(self):
        page = self._stacked_page(self.STACK_SURVIVAL_MODELS)
        if hasattr(self, 'survival_gui'):
            boxes = getattr(self, 'survival_checkboxes', {})
            for name in list(boxes.keys()):
                self.survival_gui.toggle_survival_method_visibility(name, False)
        self.survival_configs.clear()
        self._force_uncheck_all_checkboxes(page)

    def _current_pipeline_steps(self):
        if self.current_mode == 'classification':
            return self.classification_steps
        if self.current_mode == 'regression':
            return self.regression_steps
        if self.current_mode == 'clustering':
            return self.clustering_steps
        return self.survival_steps

    def _current_step_buttons(self):
        if self.current_mode == 'classification':
            return self.classification_step_buttons
        if self.current_mode == 'regression':
            return self.regression_step_buttons
        if self.current_mode == 'clustering':
            return self.clustering_step_buttons
        return self.survival_step_buttons

    def _resolve_stacked_index(self, step: int) -> int:
        if step == 0:
            return 0
        if step <= 5:
            return step
        if self.current_mode == 'clustering':
            return {
                6: self.STACK_DIMENSIONALITY_REDUCTION,
                7: self.STACK_CLUSTERING_MODELS,
                8: self.STACK_HYPERPARAMETER,
                9: self.STACK_RESULTS,
                10: self.STACK_VISUALIZATION,
            }.get(step, step)
        if self.current_mode == 'regression':
            return {
                6: self.STACK_DIMENSIONALITY_REDUCTION,
                7: self.STACK_REGRESSORS,
                8: self.STACK_DATA_SPLITTING,
                9: self.STACK_HYPERPARAMETER,
                10: self.STACK_RESULTS,
                11: self.STACK_VISUALIZATION,
                12: self.STACK_INTERPRETABILITY,
            }.get(step, step)
        if self.current_mode == 'classification':
            return {
                6: self.STACK_DIMENSIONALITY_REDUCTION,
                7: self.STACK_CLASSIFIERS,
                8: self.STACK_DATA_SPLITTING,
                9: self.STACK_HYPERPARAMETER,
                10: self.STACK_RESULTS,
                11: self.STACK_VISUALIZATION,
                12: self.STACK_INTERPRETABILITY,
            }.get(step, step)
        if self.current_mode == 'survival':
            return {
                6: self.STACK_DIMENSIONALITY_REDUCTION,
                7: self.STACK_SURVIVAL_DESCRIPTIVE,
                8: self.STACK_SURVIVAL_MODELS,
                9: self.STACK_DATA_SPLITTING,
                10: self.STACK_HYPERPARAMETER,
                11: self.STACK_RESULTS,
                12: self.STACK_VISUALIZATION,
                13: self.STACK_INTERPRETABILITY,
            }.get(step, step)
        return step + 4 if step > 6 else step

    def get_selected_clustering_models(self):
        if hasattr(self, 'clustering_gui'):
            return self.clustering_gui.get_selected_clustering_models()
        return {}

    def get_global_cluster_count_config(self):
        if hasattr(self, 'clustering_gui'):
            return self.clustering_gui.get_global_cluster_count_config()
        return {}

    def estimate_search_combination_count(self):
        """
        Approximate pipeline combination count for Resource Usage planning:
        |imputation| x |scaling| x |valid FS x DR pairs| x |models|.

        FS x DR pairs come from each mode's filter_*_fs_dr_pairs, so pairs never
        scheduled (e.g. Laplacian Score with a DR method in Clustering) are not
        counted. Survival descriptive models (Kaplan-Meier, Nelson-Aalen) run once
        regardless of other choices (search_survival.search_algorithm's
        descriptive_scheduled guard), so each adds a flat +1. Returns None when any
        required section is empty.
        """
        try:
            imputation = self.get_imputation_config()
            scaling = self.get_scaling_config()
            feature = self.get_feature_selection_config()
            mode = getattr(self, 'current_mode', 'classification')

            if mode == 'clustering':
                from clustering.clustering_config import filter_clustering_fs_dr_pairs

                allowed_scaling = set(self.CLUSTERING_SCALING_METHODS)
                allowed_fs = set(
                    getattr(
                        self,
                        'CLUSTERING_FEATURE_SELECTION_ONLY_METHODS',
                        getattr(self, 'CLUSTERING_FEATURE_SELECTION_METHODS', ()),
                    )
                )
                # Prefer selection-only allowlist synced by ClusteringGUI.
                only = getattr(self, 'CLUSTERING_FEATURE_SELECTION_ONLY_METHODS', None)
                if only:
                    allowed_fs = set(only)
                scaling = [(m, p) for m, p in (scaling or []) if m in allowed_scaling]
                feature = [
                    (m, p) for m, p in (feature or []) if m in allowed_fs
                ]
                dr = []
                fs_gui = getattr(self, 'feature_selection_gui', None)
                if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                    dr = list(fs_gui.get_dimensionality_reduction_config() or [])
                n_models = len(self.get_selected_clustering_models() or {})
                n_imp = len(imputation or [])
                n_scale = len(scaling or [])
                n_fs = len(feature or [])
                n_dr = len(dr or [])
                if min(n_imp, n_scale, n_fs, n_dr, n_models) < 1:
                    return None
                n_fs_dr_pairs = len(filter_clustering_fs_dr_pairs(feature, dr))
                return int(n_imp * n_scale * n_fs_dr_pairs * n_models)
            elif mode == 'regression':
                from regression.regression_config import (
                    REGRESSION_FEATURE_SELECTION_METHODS,
                    filter_regression_fs_dr_pairs,
                )
                allowed_fs = set(REGRESSION_FEATURE_SELECTION_METHODS)
                feature = [
                    (m, p) for m, p in (feature or []) if m in allowed_fs
                ]
                n_models = len(self.get_selected_regressors() or {})
                dr = []
                fs_gui = getattr(self, 'feature_selection_gui', None)
                if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                    dr = list(fs_gui.get_dimensionality_reduction_config() or [])
                n_imp = len(imputation or [])
                n_scale = len(scaling or [])
                n_fs = len(feature or [])
                n_dr = len(dr or [])
                if min(n_imp, n_scale, n_fs, n_dr, n_models) < 1:
                    return None
                n_fs_dr_pairs = len(filter_regression_fs_dr_pairs(feature, dr))
                return int(n_imp * n_scale * n_fs_dr_pairs * n_models)
            elif mode == 'classification':
                from classification.classification_config import (
                    CLASSIFICATION_FEATURE_SELECTION_METHODS,
                    filter_classification_fs_dr_pairs,
                )
                allowed_fs = set(CLASSIFICATION_FEATURE_SELECTION_METHODS)
                feature = [
                    (m, p) for m, p in (feature or []) if m in allowed_fs
                ]
                n_models = len(self.get_selected_classifiers() or {})
                dr = []
                fs_gui = getattr(self, 'feature_selection_gui', None)
                if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                    dr = list(fs_gui.get_dimensionality_reduction_config() or [])
                n_imp = len(imputation or [])
                n_scale = len(scaling or [])
                n_fs = len(feature or [])
                n_dr = len(dr or [])
                if min(n_imp, n_scale, n_fs, n_dr, n_models) < 1:
                    return None
                n_fs_dr_pairs = len(filter_classification_fs_dr_pairs(feature, dr))
                return int(n_imp * n_scale * n_fs_dr_pairs * n_models)
            elif mode == 'survival':
                from survival_config import SURVIVAL_MODELS_DESCRIPTIVE_ONLY

                from shared.pipeline.feature_selector import SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS

                selected_models = self.get_selected_survival_models() or {}
                n_models = len(selected_models)
                feature = [
                    (m, p) for m, p in (feature or [])
                    if m in SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
                ]
                dr = []
                fs_gui = getattr(self, 'feature_selection_gui', None)
                if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                    dr = list(fs_gui.get_dimensionality_reduction_config() or [])
                n_imp = len(imputation or [])
                n_scale = len(scaling or [])
                n_fs = len(feature or [])
                n_dr = len(dr or [])
                if min(n_imp, n_scale, n_fs, n_dr, n_models) < 1:
                    return None
                n_descriptive = sum(
                    1 for name in selected_models if name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY
                )
                n_tunable = n_models - n_descriptive
                return int(n_imp * n_scale * n_fs * n_dr * n_tunable) + n_descriptive
            else:
                n_models = len(self.get_selected_classifiers() or {})

            n_imp = len(imputation or [])
            n_scale = len(scaling or [])
            n_fs = len(feature or [])
            if min(n_imp, n_scale, n_fs, n_models) < 1:
                return None
            return int(n_imp * n_scale * n_fs * n_models)
        except Exception:
            return None

    def toggle_clustering_method_visibility(self, model_name, checked):
        if hasattr(self, 'clustering_gui'):
            self.clustering_gui.toggle_clustering_method_visibility(model_name, checked)

    def _reset_clustering_models_step(self):
        page = self._stacked_page(self.STACK_CLUSTERING_MODELS)
        if hasattr(self, 'clustering_gui'):
            boxes = getattr(self, 'clustering_checkboxes', {})
            for name in list(boxes.keys()):
                self.clustering_gui.toggle_clustering_method_visibility(name, False)
        self.clustering_configs.clear()
        self._force_uncheck_all_checkboxes(page)

    def _nav_step_button_stylesheet(self, active: bool) -> str:
        """Sidebar step-button style; keep text left-aligned (overrides theme when set)."""
        if active:
            return (
                "QPushButton {"
                " background-color: #6c5ce7;"
                " color: white;"
                " border: 2px solid #6c5ce7;"
                " text-align: left;"
                " padding-left: 6px;"
                " padding-right: 4px;"
                "}"
            )
        return (
            "QPushButton {"
            " background-color: white;"
            " color: #6c5ce7;"
            " border: 2px solid #6c5ce7;"
            " text-align: left;"
            " padding-left: 6px;"
            " padding-right: 4px;"
            "}"
        )

    def _style_nav_step_button(self, btn, active: bool) -> None:
        if btn is None:
            return
        btn.setStyleSheet(self._nav_step_button_stylesheet(bool(active)))

    def switch_to_step(self, step_index):
        """Switch to a specific step"""
        # step_index 0 = welcome page, 1+ = actual steps
        current_steps = self._current_pipeline_steps()
        if step_index > len(current_steps):
            step_index = len(current_steps)
        if 0 <= step_index <= len(current_steps):
            self.current_step = step_index
            self.update_step_content()
            
    """Update the content area based on current step"""
    def update_step_content(self):
        # Handle welcome page (step 0)
        if self.current_step == 0:
            # Uncheck all step buttons when on welcome page
            for btn in self.classification_step_buttons.values():
                btn.setChecked(False)
                self._style_nav_step_button(btn, False)
            for btn in self.regression_step_buttons.values():
                btn.setChecked(False)
                self._style_nav_step_button(btn, False)
            if hasattr(self, 'survival_step_buttons'):
                for btn in self.survival_step_buttons.values():
                    btn.setChecked(False)
                    self._style_nav_step_button(btn, False)
            if hasattr(self, 'clustering_step_buttons'):
                for btn in self.clustering_step_buttons.values():
                    btn.setChecked(False)
                    self._style_nav_step_button(btn, False)
            # Update stacked widget to show welcome page
            self.stacked_widget.setCurrentIndex(0)
            # No navigation buttons on the welcome page
            self.back_btn.setVisible(False)
            self.next_btn.setVisible(False)
            return
        
        # Handle actual steps (step 1+)
        current_steps = self._current_pipeline_steps()
        current_step_buttons = self._current_step_buttons()
        
        for i, step_name in enumerate(current_steps):
            btn = current_step_buttons[step_name]
            active = i == (self.current_step - 1)  # Adjust index since step 0 is welcome page
            btn.setChecked(active)
            self._style_nav_step_button(btn, active)
        
        # Update stacked widget based on current step and mode
        widget_index = self._resolve_stacked_index(self.current_step)
        
        self.stacked_widget.setCurrentIndex(widget_index)

        self.refresh_selected_configuration()

        if (
            widget_index in (self.STACK_SURVIVAL_DESCRIPTIVE, self.STACK_SURVIVAL_MODELS)
            and hasattr(self, 'survival_gui')
        ):
            self.survival_gui.refresh_model_availability()
        if widget_index == self.STACK_HYPERPARAMETER and hasattr(self, 'hyperparameter_tuning_gui'):
            self.hyperparameter_tuning_gui.update_for_mode()
            self.hyperparameter_tuning_gui.refresh_selected_configuration_table()
            # Mode/step navigation can clear output_dir; refresh combo text from the live run.
            if getattr(self, '_procedure_running', False):
                self._update_search_progress_display()
                self.hyperparameter_tuning_gui.refresh_procedure_cross_task_notice()
        if (
            self.current_mode in ('clustering', 'regression', 'classification', 'survival')
            and widget_index in (
                self.STACK_FEATURE_SELECTION,
                self.STACK_DIMENSIONALITY_REDUCTION,
            )
            and hasattr(self, 'feature_selection_gui')
        ):
            fs_gui = self.feature_selection_gui
            if self.current_mode == 'clustering' and hasattr(fs_gui, '_sync_clustering_laplacian_dr_lock'):
                fs_gui._sync_clustering_laplacian_dr_lock()
        
        # Auto-execute first step when switching to Data Cleaning (step 2, index 1)
        if self.current_step == 2:  # Data Cleaning step
            self.auto_execute_first_step()
        
        # Update bottom navigation
        self.back_btn.setVisible(self.current_step > 1)  # No Back on File Selection
        self.next_btn.setVisible(self.current_step < len(current_steps))  # No Next on the last step
        self.next_btn.setEnabled(True)
            
        def _step_number(name):
            return current_steps.index(name) + 1 if name in current_steps else -1

        # Update Results step content if it's the current step
        results_step = _step_number('Results')
        if self.current_step == results_step:
            if hasattr(self, 'results_gui'):
                self.results_gui.update_results_widget_for_mode()
                self.results_gui.redisplay_results_if_available()
            else:
                self.display_pipeline_combinations()
        
        # Update pipeline combo in Visualization section if it's the current step
        visualization_step = _step_number('Visualization')
        if self.current_step == visualization_step:
            # Update visualization GUI for current mode
            if hasattr(self, 'visualization_gui'):
                self.visualization_gui.update_for_mode()
                viz = self.visualization_gui
                if hasattr(self, 'pipeline_combo'):
                    self._populate_pipeline_combo()
                if hasattr(viz, '_refresh_classification_curve_viz_combos'):
                    viz._refresh_classification_curve_viz_combos()

        # Refresh interpretability method list (Classification multi-class hides PDP / ICE)
        if self.current_mode != 'clustering':
            interpretability_step = _step_number('Interpretability')
            if self.current_step == interpretability_step and hasattr(self, 'interpretability_gui'):
                self.interpretability_gui.update_for_mode()
    
    def auto_execute_first_step(self):
        """Disk output is deferred until Start Procedure / Execute Pipeline."""
        return

    def previous_step(self):
        """Go to previous step"""
        if self.current_step > 1:  # Don't go back to welcome page from first step
            self.switch_to_step(self.current_step - 1)
            
    def next_step(self):
        """Go to next step or execute pipeline"""
        current_steps = self._current_pipeline_steps()
        if self.current_step < len(current_steps):
            self.switch_to_step(self.current_step + 1)
        else:
            self.execute_pipeline()

    def execute_pipeline(self):
        """Execute the ML pipeline with current configuration"""
        try:
            # Validate inputs
            if not self.input_file_path or not os.path.exists(self.input_file_path):
                QMessageBox.warning(self, "Input Error", "Please select a valid input file.")
                return

            ok_split, split_msg = self._validate_classification_train_on_all_data()
            if not ok_split:
                QMessageBox.warning(self, "Data Splitting", split_msg)
                return
                
            if not self._has_output_base_directory():
                QMessageBox.warning(self, "Output Error", "Please select an output directory.")
                return

            try:
                self._prepare_run_output_directory(force_new=True)
            except ValueError:
                QMessageBox.warning(self, "Output Error", "Please select an output directory.")
                return
                
            self.collect_configuration()
            
            self.execute_data_pipeline()
            
            self.execute_ml_pipeline()
            
            QMessageBox.information(
                self,
                "Success",
                f"Pipeline executed successfully!\n\nResults saved to:\n{self.output_dir}",
            )
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Pipeline execution failed: {str(e)}")
            logger.error(f"Pipeline execution error: {e}")
            
    """Collect all configuration from UI"""
    def collect_configuration(self):
        # Data splitting
        train_on_all = self._train_on_all_data_selected()
        train_pct, test_pct = resolve_split_percentages(
            train_on_all,
            self.train_spin.value(),
            self.test_spin.value(),
        )
        self.data_splitting_config = {
            'shuffle': True,  # Default
            'train_pct': train_pct,
            'test_pct': test_pct,
            'train_on_all_data': train_on_all,
            'perform_final_test': not train_on_all,
            'kfold': False  # Default
        }
        
        # Imputation - get from checkbox selections
        self.imputation_config = self.get_imputation_config()
        
        # Scaling - get from checkbox selections
        self.scaling_config = self.get_scaling_config()
        
        # Feature selection - get from checkbox selections
        self.feature_selection_config = self.get_feature_selection_config()
        
        # Hyperparameter tuning (+ resource budget for parallel search)
        cpu_percent = DEFAULT_CPU_PERCENT
        ram_percent = DEFAULT_RAM_PERCENT
        if hasattr(self, 'hyperparameter_tuning_gui'):
            resources = self.hyperparameter_tuning_gui.get_resource_percentages()
            cpu_percent = int(resources.get('cpu_percent', DEFAULT_CPU_PERCENT))
            ram_percent = int(resources.get('ram_percent', DEFAULT_RAM_PERCENT))
        elif hasattr(self, 'cpu_percent_spin') and self.cpu_percent_spin is not None:
            cpu_percent = int(self.cpu_percent_spin.value())
            if hasattr(self, 'ram_percent_spin') and self.ram_percent_spin is not None:
                ram_percent = int(self.ram_percent_spin.value())

        n_rows = None
        n_cols = None
        df = getattr(self, 'df', None)
        if df is not None:
            try:
                n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
            except Exception:
                n_rows, n_cols = None, None
        parallel_plan = compute_parallel_jobs(
            cpu_percent,
            ram_percent,
            n_rows=n_rows,
            n_cols=n_cols,
            n_combinations=self.estimate_search_combination_count(),
            cv_splits=(
                int(self.cv_splits_spin.value())
                if hasattr(self, 'cv_splits_spin') and self.cv_splits_spin is not None
                else None
            ),
        )

        self.hyperparameter_config = {
            'search_method': self.search_algorithm_choice,
            'search_budget_profile': normalize_search_budget_profile(
                getattr(self, 'search_budget_profile', None)
                or (
                    self.search_budget_combo.currentText()
                    if hasattr(self, 'search_budget_combo') and self.search_budget_combo is not None
                    else DEFAULT_SEARCH_BUDGET_PROFILE
                )
            ),
            'cv_method': self.cv_method_combo.currentText(),
            'scoring': 'accuracy',  # Default; classification search may override when imbalance handling is active
            'cv_splits': self.cv_splits_spin.value(),
            'random_search_n_iter': coerce_random_search_n_iter(
                self.random_search_n_iter_spin.value()
                if hasattr(self, 'random_search_n_iter_spin')
                and self.random_search_n_iter_spin is not None
                else getattr(self, 'random_search_n_iter', DEFAULT_RANDOM_SEARCH_N_ITER)
            ),
            'bootstrap_ci': (
                bool(self.bootstrap_ci_checkbox.isChecked())
                if hasattr(self, 'bootstrap_ci_checkbox') else False
            ),
            'bootstrap_iterations': (
                int(self.bootstrap_iterations_spin.value())
                if hasattr(self, 'bootstrap_iterations_spin') else DEFAULT_BOOTSTRAP_ITERATIONS
            ),
            'imbalance_mode': (
                self.imbalance_mode_combo.currentText()
                if hasattr(self, 'imbalance_mode_combo')
                else IMBALANCE_MODE_AUTO
            ),
            'balance_strategy': (
                self.balance_strategy_combo.currentText()
                if hasattr(self, 'balance_strategy_combo')
                else BALANCE_STRATEGY_NONE
            ),
            'cpu_percent': cpu_percent,
            'ram_percent': ram_percent,
            'n_jobs_outer': parallel_plan['n_jobs_outer'],
            'n_jobs_inner': parallel_plan['n_jobs_inner'],
            'n_jobs_outer_uncapped': parallel_plan.get('n_jobs_outer_uncapped'),
            'n_jobs_outer_ram_cap': parallel_plan.get('n_jobs_outer_ram_cap'),
            'cpu_budget': parallel_plan['cpu_budget'],
            'blas_threads': parallel_plan.get('blas_threads', 1),
            'ram_budget_gb': parallel_plan['ram_budget_gb'],
            'estimated_gb_per_outer': parallel_plan.get('estimated_gb_per_outer'),
            'ram_capped': bool(parallel_plan.get('ram_capped')),
            'adaptive_throttle_enabled': True,
            'ram_critical': bool(parallel_plan.get('ram_critical')),
            'combo_capped': bool(parallel_plan.get('combo_capped')),
            'n_combinations': parallel_plan.get('n_combinations'),
        }
        
        # Classifiers / Regressors / Survival models
        if self.current_mode == 'regression':
            self.regressors_config = {
                'regressors': self.get_selected_regressors()
            }
        elif self.current_mode == 'survival':
            roles = self.get_survival_column_roles()
            self.survival_config = {
                'duration_column': roles.duration_column,
                'event_column': roles.event_column,
                'event_positive': roles.event_positive,
                'models': self.get_selected_survival_models(),
            }
        elif self.current_mode == 'clustering':
            self.clustering_config = {
                'models': self.get_selected_clustering_models(),
                'global_cluster_count_config': self.get_global_cluster_count_config(),
            }
        else:
            self.classifiers_config = {
                'classifiers': self.get_selected_classifiers()
            }
        
        # Correlation analysis (optional; Data Cleaning UI is the only source of truth)
        if self.current_mode == 'clustering':
            correlation_enabled = False
        else:
            correlation_enabled = (
                self.correlation_analysis_checkbox.isChecked()
                if hasattr(self, 'correlation_analysis_checkbox')
                and self.correlation_analysis_checkbox is not None
                else False
            )
        method = 'pearson'
        threshold = 0.99
        if hasattr(self, 'correlation_method_combo') and self.correlation_method_combo is not None:
            method = self.correlation_method_combo.currentText().lower()
        if hasattr(self, 'correlation_threshold_spin') and self.correlation_threshold_spin is not None:
            threshold = float(self.correlation_threshold_spin.value())
        self.correlation_config = {
            'enabled': bool(correlation_enabled),
            'method': method,
            'threshold': threshold,
            'scope': 'train_after_split',
        }
        
    """Execute the data processing pipeline"""
    def execute_data_pipeline(self):
        try:
            self._check_procedure_cancelled()
            # Data Reading
            logger.info("Starting data reading...")
            self._set_procedure_progress(
                5, 'Data reading', f'Loading input file: {os.path.basename(self.input_file_path)}', phase='data',
            )
            
            if self.first_checked_path and os.path.exists(self.first_checked_path):
                logger.info(f"Using existing first_checked_path: {self.first_checked_path}")
            else:
                self.first_checked_path = run_data_reading(
                    self.input_file_path,
                    output_folder=self.output_dir,
                    protected_columns=self.get_protected_columns_for_cleaning(),
                )
            QApplication.processEvents()
            self._check_procedure_cancelled()
            # Skip for Clustering even if a path lingers from another mode.
            if (
                self.current_mode != 'clustering'
                and self.external_test_file_path
                and os.path.exists(self.external_test_file_path)
            ):
                # Create external folder only if external data exists
                external_folder = os.path.join(self.output_dir, 'external_folder')
                os.makedirs(external_folder, exist_ok=True)
                
                if self.first_checked_external_path and os.path.exists(self.first_checked_external_path):
                    logger.info(f"Using existing first_checked_external_path: {self.first_checked_external_path}")
                else:
                    external_first_checked_path = os.path.join(external_folder, 'first_checked_external.csv')
                    train_removed = load_removed_columns(self.first_checked_path)
                    if train_removed is None:
                        logger.warning('Training import screen removals not found; external columns kept as read.')
                    self.first_checked_external_path = run_data_reading(
                        self.external_test_file_path,
                        output_path=external_first_checked_path,
                        drop_columns=train_removed or [],
                        protected_columns=self.get_protected_columns_for_cleaning(),
                    )
                    logger.info(f"External data reading completed: {self.first_checked_external_path}")
            
            # Data Cleaning: hygiene only (user-excluded columns,
            # duplicate rows, rows with all features missing). Outlier rules
            # and missing-value thresholds are data-fitted and run in each
            # search_* module on encoded data: after the split (classification/
            # regression/survival) or on the whole dataset (clustering).
            logger.info("Starting data cleaning...")
            self._set_procedure_progress(
                7,
                'Data cleaning',
                'Removing excluded columns, duplicate rows and empty rows…',
                phase='data',
            )
            label_columns = self.get_protected_columns_for_cleaning()
            remove_duplicate_rows = self._confirm_exact_duplicate_row_removal(
                self.first_checked_path,
            )
            if self.first_checked_path and os.path.exists(self.first_checked_path):
                self.cleaned_file_path = run_data_cleaning(
                    input_path=self.first_checked_path,
                    output_path=os.path.join(self.output_dir, 'cleaned_data.csv'),
                    label_columns=label_columns,
                    columns_to_auto_remove=self.get_selected_columns_to_remove(),
                    record_id_column=self.get_selected_record_id_column(),
                    remove_duplicate_rows=remove_duplicate_rows,
                )
                self.last_cleaning_config = getattr(
                    run_data_cleaning, 'last_cleaning_config', None
                )
            QApplication.processEvents()
            self._check_procedure_cancelled()
            if self.external_test_file_path and os.path.exists(self.external_test_file_path) and self.first_checked_external_path and os.path.exists(self.first_checked_external_path):
                self._set_procedure_progress(
                    8,
                    'External data cleaning',
                    'Removing excluded columns, duplicate rows and empty rows from external test data…',
                    phase='data',
                )
                external_folder = os.path.join(self.output_dir, 'external_folder')
                self.cleaned_file_external_path = run_data_cleaning(
                    input_path=self.first_checked_external_path,
                    output_path=os.path.join(external_folder, 'cleaned_data_external.csv'),
                    label_columns=label_columns,
                    columns_to_auto_remove=self.get_selected_columns_to_remove(),
                    record_id_column=self.get_selected_record_id_column(),
                    remove_duplicate_rows=remove_duplicate_rows,
                )
                logger.info(f"External data cleaning completed: {self.cleaned_file_external_path}")

            QApplication.processEvents()
            self._check_procedure_cancelled()
            
            # Data Identification
            logger.info("Starting data identification...")
            self._set_procedure_progress(
                9,
                'Data identification',
                'Detecting column types and writing final_file.csv…',
                phase='data',
            )
            
            if self.cleaned_file_path and os.path.exists(self.cleaned_file_path):
                final_out = os.path.join(self.output_dir, 'final_file.csv')
                protected = self.get_protected_columns_for_cleaning() or []
                if self.current_mode not in ('survival', 'clustering'):
                    label_col = self.get_selected_label_column()
                    if label_col and label_col not in protected:
                        protected = list(protected) + [label_col]
                else:
                    protected = list(protected)
                main_identify_result = run_data_identifier(
                    input_path=self.cleaned_file_path,
                    output_path=final_out,
                    protected_columns=protected,
                    record_id_column=self.get_selected_record_id_column(),
                    numeric_columns=self._numeric_outcome_columns(),
                    event_columns=self._survival_event_columns(),
                )
                self.final_file_path = final_out
                self._main_encoding_spec = (
                    (main_identify_result or {}).get('encoding_report') or {}
                ).get('encoding_spec')
            QApplication.processEvents()
            self._check_procedure_cancelled()
            if self.external_test_file_path and os.path.exists(self.external_test_file_path) and self.cleaned_file_external_path and os.path.exists(self.cleaned_file_external_path):
                self._set_procedure_progress(
                    10,
                    'External data identification',
                    'Preparing final_file_external.csv…',
                    phase='data',
                )
                external_folder = os.path.join(self.output_dir, 'external_folder')
                final_ext_out = os.path.join(external_folder, 'final_file_external.csv')
                protected_ext = self.get_protected_columns_for_cleaning() or []
                if self.current_mode not in ('survival', 'clustering'):
                    label_col = self.get_selected_label_column()
                    if label_col and label_col not in protected_ext:
                        protected_ext = list(protected_ext) + [label_col]
                ext_identify_result = run_data_identifier(
                    input_path=self.cleaned_file_external_path,
                    output_path=final_ext_out,
                    protected_columns=protected_ext,
                    record_id_column=self.get_selected_record_id_column(),
                    reuse_encoding_spec=getattr(self, '_main_encoding_spec', None),
                    numeric_columns=self._numeric_outcome_columns(),
                    event_columns=self._survival_event_columns(),
                )
                self.final_file_external_path = final_ext_out
                logger.info(f"External data identification completed: {self.final_file_external_path}")
                if self.final_file_path and os.path.exists(self.final_file_path):
                    from shared.data.external_columns import align_external_to_training

                    aligned = align_external_to_training(final_ext_out, self.final_file_path)
                    if aligned['added']:
                        logger.warning(
                            f"External data: {len(aligned['added'])} training column(s) missing, "
                            f"added empty (imputed from training): {aligned['added']}"
                        )
                    if aligned['dropped']:
                        logger.info(
                            f"External data: dropped {len(aligned['dropped'])} column(s) "
                            f"not in training: {aligned['dropped']}"
                        )
                unseen = (
                    (ext_identify_result or {}).get('encoding_report') or {}
                ).get('unseen_categories') or {}
                for col, count in unseen.items():
                    print(
                        f"[EXTERNAL] {count} non-missing value(s) in column '{col}' were not "
                        f"seen in training — one-hot: all dummies 0; binary/integer codes: "
                        f"missing (imputed)."
                    )
                
        except Exception as e:
            logger.error(f"Data pipeline error: {e}")
            raise

    def _prepare_ml_search_kwargs(self):
        """Read GUI state on the main thread; safe to pass into MLSearchWorkerThread."""
        print(f"[DEBUG] self.imputation_config: {self.imputation_config}")
        imputation_methods = [
            (strategy, method, params)
            for strategy, method, params in self.imputation_config
        ]
        scaling_methods = [(method, params) for method, params in self.scaling_config]
        if self.current_mode == 'clustering':
            allowed_scaling = set(self.CLUSTERING_SCALING_METHODS)
            scaling_methods = [(m, p) for m, p in scaling_methods if m in allowed_scaling]
        feature_selection_algorithms = self.feature_selection_config
        dimensionality_reduction_algorithms = None
        if self.current_mode == 'clustering':
            allowed_fs = set(
                getattr(
                    self,
                    'CLUSTERING_FEATURE_SELECTION_ONLY_METHODS',
                    (),
                )
                or getattr(self, 'CLUSTERING_FEATURE_SELECTION_METHODS', ())
            )
            feature_selection_algorithms = [
                (method, params)
                for method, params in feature_selection_algorithms
                if method in allowed_fs
            ]
            fs_gui = getattr(self, 'feature_selection_gui', None)
            if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                dimensionality_reduction_algorithms = list(
                    fs_gui.get_dimensionality_reduction_config() or []
                )
            else:
                dimensionality_reduction_algorithms = [('None', {})]
        elif self.current_mode == 'regression':
            from regression.regression_config import REGRESSION_FEATURE_SELECTION_METHODS
            allowed_fs = set(REGRESSION_FEATURE_SELECTION_METHODS)
            feature_selection_algorithms = [
                (method, params)
                for method, params in feature_selection_algorithms
                if method in allowed_fs
            ]
            fs_gui = getattr(self, 'feature_selection_gui', None)
            if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                dimensionality_reduction_algorithms = list(
                    fs_gui.get_dimensionality_reduction_config() or []
                )
            else:
                dimensionality_reduction_algorithms = [('None', {})]
        elif self.current_mode == 'classification':
            from classification.classification_config import CLASSIFICATION_FEATURE_SELECTION_METHODS
            allowed_fs = set(CLASSIFICATION_FEATURE_SELECTION_METHODS)
            feature_selection_algorithms = [
                (method, params)
                for method, params in feature_selection_algorithms
                if method in allowed_fs
            ]
            fs_gui = getattr(self, 'feature_selection_gui', None)
            if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                dimensionality_reduction_algorithms = list(
                    fs_gui.get_dimensionality_reduction_config() or []
                )
            else:
                dimensionality_reduction_algorithms = [('None', {})]
        elif self.current_mode == 'survival':
            from shared.pipeline.feature_selector import SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
            feature_selection_algorithms = [
                (method, params)
                for method, params in feature_selection_algorithms
                if method in SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS
            ]
            fs_gui = getattr(self, 'feature_selection_gui', None)
            if fs_gui is not None and hasattr(fs_gui, 'get_dimensionality_reduction_config'):
                dimensionality_reduction_algorithms = list(
                    fs_gui.get_dimensionality_reduction_config() or []
                )
            else:
                dimensionality_reduction_algorithms = [('None', {})]

        fs_ok, fs_msg = self.feature_selection_gui.validate_before_run()
        if not fs_ok:
            raise ValueError(fs_msg)

        if not imputation_methods:
            raise ValueError('Please select at least one imputation method.')
        if not scaling_methods:
            raise ValueError('Please select at least one scaling method.')

        cleaning_method = self._combined_cleaning_method_label() if hasattr(self, 'clean_combo') else None
        # Raw method names + run kwargs for the data-fitted cleaning in each
        # SEARCH_* (apply_train_fitted_outlier_cleaning); `cleaning_method`/
        # `cleaning_detail` are display/report fields for *_run_config.json.
        cleaning_feature_level_method = (
            self._cleaning_combo_canonical() if hasattr(self, 'clean_combo') else self.CLEANING_METHOD_NONE
        )
        cleaning_run_kwargs = (
            self._collect_cleaning_kwargs(cleaning_feature_level_method)
            if hasattr(self, '_collect_cleaning_kwargs') else {}
        )
        if hasattr(self, '_collect_missing_drop_kwargs'):
            cleaning_run_kwargs.update(self._collect_missing_drop_kwargs())

        from shared.data.data_clean import build_cleaning_run_config
        user_selected_cleaning = bool(
            cleaning_method and cleaning_method != self.CLEANING_METHOD_NONE
        )
        cleaning_detail = build_cleaning_run_config(
            cleaning_method,
            parameters=dict(cleaning_run_kwargs or {}),
            parameter_selection=(
                ('user' if cleaning_run_kwargs else 'default') if user_selected_cleaning else 'none'
            ),
            notes=(
                'Fitted on the whole dataset after encoding.'
                if self.current_mode == 'clustering'
                else (
                    'Fitted inside each CV fold on that fold\'s training rows '
                    '(pipeline steps). Sample-level drops affect training folds only; '
                    'feature-level thresholds/masks apply to held-out data without '
                    'refitting. Correlation filter, when enabled, is also fold-fitted.'
                )
            ),
        )
        hygiene = getattr(self, 'last_cleaning_config', None)
        if isinstance(hygiene, dict):
            cleaning_detail['hygiene'] = hygiene

        if self.current_mode == 'survival':
            ok, msg = self.validate_survival_file_selection()
            if not ok:
                raise ValueError(msg)
            horizon_ok, horizon_msg = self.validate_survival_eval_horizons()
            if not horizon_ok:
                raise ValueError(horizon_msg)
            surv_ok, surv_msg = self.survival_gui.validate_before_run()
            if not surv_ok:
                raise ValueError(surv_msg)
            if not dimensionality_reduction_algorithms:
                raise ValueError(
                    'Please select at least one Dimensionality Reduction method '
                    '(None, PCA, ICA, or Kernel PCA).'
                )
            roles = self.get_survival_column_roles()
            horizon_settings = self.get_survival_eval_horizon_settings()
            prep_ok, prep_msg, prepared_df = self.validate_survival_prepared_file(
                self.final_file_path,
                'Prepared survival dataset (final_file.csv)',
            )
            if not prep_ok:
                raise ValueError(prep_msg)
            if prep_msg:
                logger.info(f'[SURVIVAL] {prep_msg}')
            # Authoritative resolve once on prepared train follow-up; search will
            # reuse these times instead of clipping again.
            resolved_times, horizon_notes = self.resolve_survival_eval_horizons_for_frame(
                prepared_df,
                train_pct=self.data_splitting_config['train_pct'],
                test_pct=self.data_splitting_config['test_pct'],
            )
            if not resolved_times and horizon_settings.get('eval_times'):
                resolved_times = list(horizon_settings.get('eval_times') or [])
            external_df = None
            if self.final_file_external_path:
                ext_ok, ext_msg, external_df = self.validate_survival_prepared_file(
                    self.final_file_external_path,
                    'Prepared external survival dataset (final_file_external.csv)',
                )
                if not ext_ok:
                    raise ValueError(ext_msg)
                if ext_msg:
                    logger.info(f'[SURVIVAL][EXTERNAL] {ext_msg}')
            # GUI already validated prepared CSVs; pass frames into search so the
            # subprocess does not re-parse the same CSV files from disk.
            common = dict(
                    output_folder=self.output_dir,
                    imputation_methods=imputation_methods,
                    scaling_methods=scaling_methods,
                    feature_selection_algorithms=feature_selection_algorithms,
                    dimensionality_reduction_algorithms=dimensionality_reduction_algorithms,
                    search_method=self.hyperparameter_config['search_method'],
                    search_budget_profile=self.hyperparameter_config.get(
                        'search_budget_profile', DEFAULT_SEARCH_BUDGET_PROFILE
                    ),
                    random_search_n_iter=coerce_random_search_n_iter(
                        self.hyperparameter_config.get(
                            'random_search_n_iter', DEFAULT_RANDOM_SEARCH_N_ITER
                        )
                    ),
                    train_pct=self.data_splitting_config['train_pct'],
                    test_pct=self.data_splitting_config['test_pct'],
                    train_on_all_data=bool(
                        (self.data_splitting_config or {}).get('train_on_all_data', False)
                    ),
                    selected_plots=self.plotting_config,
                    cleaning_method=cleaning_method,
                    cleaning_detail=cleaning_detail,
                    cleaning_feature_level_method=cleaning_feature_level_method,
                    cleaning_run_kwargs=cleaning_run_kwargs,
                duration_column=roles.duration_column,
                event_column=roles.event_column,
                event_positive=roles.event_positive,
                duration_unit=roles.duration_unit,
                    cv_splits=self.hyperparameter_config['cv_splits'],
                    cv_method=self.hyperparameter_config['cv_method'],
                    external_test_path=self.final_file_external_path,
                    correlation_analysis=bool(self.correlation_config.get('enabled', False)),
                    correlation_method=self.correlation_config.get('method', 'pearson'),
                    correlation_threshold=self.correlation_config.get('threshold', 0.99),
                    eval_times=resolved_times if resolved_times else horizon_settings.get('eval_times'),
                    eval_horizon_mode=horizon_settings.get('eval_horizon_mode'),
                    eval_times_custom=horizon_settings.get('eval_times_custom') or '',
                    eval_times_resolved=bool(resolved_times),
                    eval_horizon_notes=horizon_notes,
                    bootstrap_ci=bool(self.hyperparameter_config.get('bootstrap_ci', False)),
                    bootstrap_iterations=int(
                        self.hyperparameter_config.get('bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS)
                        or DEFAULT_BOOTSTRAP_ITERATIONS
                    ),
                    n_jobs_outer=self.hyperparameter_config.get('n_jobs_outer'),
                    n_jobs_inner=self.hyperparameter_config.get('n_jobs_inner'),
                    n_jobs_outer_ram_cap=self.hyperparameter_config.get('n_jobs_outer_ram_cap'),
                    cpu_budget=self.hyperparameter_config.get('cpu_budget'),
                    blas_threads=self.hyperparameter_config.get('blas_threads'),
                    adaptive_throttle_enabled=bool(
                        self.hyperparameter_config.get('adaptive_throttle_enabled', True)
                    ),
                    cpu_percent=self.hyperparameter_config.get('cpu_percent'),
                    ram_percent=self.hyperparameter_config.get('ram_percent'),
                    skip_prepared_validation=True,
                    prepared_data=prepared_df,
                    external_data=external_df,
                )
            models = self.get_selected_survival_models()
            if not models:
                raise ValueError(
                    'Please select at least one model in Descriptive Analysis or Survival Models.'
                )
            return 'survival', {**common, 'survival_models_to_use': models}

        if self.current_mode == 'clustering':
            clust_ok, clust_msg = self.clustering_gui.validate_before_run()
            if not clust_ok:
                raise ValueError(clust_msg)
            if not feature_selection_algorithms:
                raise ValueError(
                    'Please select at least one Feature Selection method '
                    '(None, Variance Threshold, Correlation Thresholding, …).'
                )
            if not dimensionality_reduction_algorithms:
                raise ValueError(
                    'Please select at least one Dimensionality Reduction method '
                    '(None, PCA, or ICA).'
                )
            if cleaning_method not in self.CLUSTERING_CLEANING_METHODS:
                cleaning_method = self.CLUSTERING_CLEANING_METHODS[0]
            common = dict(
                output_folder=self.output_dir,
                imputation_methods=imputation_methods,
                scaling_methods=scaling_methods,
                feature_selection_algorithms=feature_selection_algorithms,
                dimensionality_reduction_algorithms=dimensionality_reduction_algorithms,
                search_method=self.hyperparameter_config['search_method'],
                selected_plots=self.plotting_config,
                cleaning_method=cleaning_method,
                cleaning_detail=cleaning_detail,
                cleaning_feature_level_method=cleaning_feature_level_method,
                cleaning_run_kwargs=cleaning_run_kwargs,
                correlation_analysis=False,
                correlation_method=self.correlation_config.get('method', 'pearson'),
                correlation_threshold=self.correlation_config.get('threshold', 0.99),
                # Used for inner HP-search width planning (Clustering has no CV UI).
                cv_splits=int(self.hyperparameter_config.get('cv_splits') or 2),
                search_budget_profile=self.hyperparameter_config.get(
                    'search_budget_profile', DEFAULT_SEARCH_BUDGET_PROFILE
                ),
                random_search_n_iter=coerce_random_search_n_iter(
                    self.hyperparameter_config.get(
                        'random_search_n_iter', DEFAULT_RANDOM_SEARCH_N_ITER
                    )
                ),
                n_jobs_outer=self.hyperparameter_config.get('n_jobs_outer'),
                n_jobs_inner=self.hyperparameter_config.get('n_jobs_inner'),
                n_jobs_outer_ram_cap=self.hyperparameter_config.get('n_jobs_outer_ram_cap'),
                cpu_budget=self.hyperparameter_config.get('cpu_budget'),
                blas_threads=self.hyperparameter_config.get('blas_threads'),
                adaptive_throttle_enabled=bool(
                    self.hyperparameter_config.get('adaptive_throttle_enabled', True)
                ),
                cpu_percent=self.hyperparameter_config.get('cpu_percent'),
                ram_percent=self.hyperparameter_config.get('ram_percent'),
                ram_critical=bool(self.hyperparameter_config.get('ram_critical', False)),
            )
            models = self.get_selected_clustering_models()
            if not models:
                raise ValueError('Please select at least one clustering algorithm in the Clustering Models step.')
            return 'clustering', {
                **common,
                'clustering_models_to_use': models,
                'ground_truth_column': self.get_clustering_ground_truth_column(),
                'global_cluster_count_config': self.get_global_cluster_count_config(),
            }

        label_column = self.get_selected_label_column()
        if not label_column:
            raise ValueError("Please select a label column in the File Selection step.")

        common = dict(
                    output_folder=self.output_dir,
                    imputation_methods=imputation_methods,
                    scaling_methods=scaling_methods,
                    feature_selection_algorithms=feature_selection_algorithms,
                    search_method=self.hyperparameter_config['search_method'],
                    train_pct=self.data_splitting_config['train_pct'],
                    test_pct=self.data_splitting_config['test_pct'],
                    selected_plots=self.plotting_config,
                    cleaning_method=cleaning_method,
                    cleaning_detail=cleaning_detail,
                    cleaning_feature_level_method=cleaning_feature_level_method,
                    cleaning_run_kwargs=cleaning_run_kwargs,
                    target_column=label_column,
                    cv_splits=self.hyperparameter_config['cv_splits'],
                    cv_method=self.hyperparameter_config['cv_method'],
                    search_budget_profile=self.hyperparameter_config.get(
                        'search_budget_profile', DEFAULT_SEARCH_BUDGET_PROFILE
                    ),
                    random_search_n_iter=coerce_random_search_n_iter(
                        self.hyperparameter_config.get(
                            'random_search_n_iter', DEFAULT_RANDOM_SEARCH_N_ITER
                        )
                    ),
                    external_test_path=self.final_file_external_path,
                    correlation_analysis=bool(self.correlation_config.get('enabled', False)),
                    correlation_method=self.correlation_config.get('method', 'pearson'),
                    correlation_threshold=self.correlation_config.get('threshold', 0.99),
                    n_jobs_outer=self.hyperparameter_config.get('n_jobs_outer'),
                    n_jobs_inner=self.hyperparameter_config.get('n_jobs_inner'),
                    n_jobs_outer_ram_cap=self.hyperparameter_config.get('n_jobs_outer_ram_cap'),
                    cpu_budget=self.hyperparameter_config.get('cpu_budget'),
                    blas_threads=self.hyperparameter_config.get('blas_threads'),
                    adaptive_throttle_enabled=bool(
                        self.hyperparameter_config.get('adaptive_throttle_enabled', True)
                    ),
                    cpu_percent=self.hyperparameter_config.get('cpu_percent'),
                    ram_percent=self.hyperparameter_config.get('ram_percent'),
                    bootstrap_ci=bool(self.hyperparameter_config.get('bootstrap_ci', False)),
                    bootstrap_iterations=int(
                        self.hyperparameter_config.get('bootstrap_iterations', DEFAULT_BOOTSTRAP_ITERATIONS)
                        or DEFAULT_BOOTSTRAP_ITERATIONS
                    ),
                    train_on_all_data=bool(
                        (self.data_splitting_config or {}).get('train_on_all_data', False)
                    ),
                )

        if self.current_mode == 'regression':
            regressors_to_use = self.get_selected_regressors()
            if not regressors_to_use:
                raise ValueError("Please select at least one regressor in the Regressors step.")
            if not dimensionality_reduction_algorithms:
                raise ValueError(
                    'Please select at least one Dimensionality Reduction method '
                    '(None, PCA, ICA, or Kernel PCA).'
                )
            return 'regression', {
                **common,
                'regressors_to_use': regressors_to_use,
                'dimensionality_reduction_algorithms': dimensionality_reduction_algorithms,
            }

        classifiers_to_use = self.classifiers_config['classifiers']
        if not classifiers_to_use:
            raise ValueError("Please select at least one classifier in the Classifiers step.")
        if not dimensionality_reduction_algorithms:
            raise ValueError(
                'Please select at least one Dimensionality Reduction method '
                '(None, PCA, ICA, Kernel PCA, or LDA).'
            )

        thr_ok, thr_msg = self.validate_classification_decision_threshold()
        if not thr_ok:
            raise ValueError(thr_msg)
        threshold_settings = self.get_classification_decision_threshold_settings()

        problem_type = None
        if hasattr(self, 'task_type_combo'):
            selected_task = self.task_type_combo.currentText()
            if "Binary classification" in selected_task:
                problem_type = 'binary'
            elif "Multi-class classification" in selected_task:
                problem_type = 'multiclass'

        # Align forced task type with the label column's real class count.
        final_path = self.final_file_path or (
            os.path.join(self.output_dir, 'final_file.csv') if self.output_dir else None
        )
        if final_path and os.path.isfile(final_path) and label_column:
            try:
                from shared.data.missing_values import read_csv_normalized
                label_frame = read_csv_normalized(final_path)
                if label_column not in label_frame.columns:
                    raise ValueError(
                        f'Label column {label_column!r} not found in {final_path}.'
                    )
                n_classes = count_target_classes(label_frame[label_column])
                resolution = resolve_classification_problem_type(problem_type, n_classes)
                problem_type = resolution['problem_type']
                logger.info(f"[TASK TYPE] {resolution['message']}")
                if resolution.get('overridden'):
                    QMessageBox.warning(
                        self,
                        'Task type adjusted',
                        resolution['message'],
                    )
            except ValueError:
                raise
            except Exception as exc:
                logger.warning(
                    f'[TASK TYPE] Could not validate problem type against '
                    f'{final_path}: {exc}'
                )

        return 'classification', {
            **common,
            'classifiers_to_use': classifiers_to_use,
            'dimensionality_reduction_algorithms': dimensionality_reduction_algorithms,
            'problem_type': problem_type,
            'imbalance_mode': self.hyperparameter_config.get('imbalance_mode', IMBALANCE_MODE_AUTO),
            'balance_strategy': self.hyperparameter_config.get('balance_strategy', BALANCE_STRATEGY_NONE),
            'decision_threshold_mode': threshold_settings.get(
                'decision_threshold_mode', DECISION_THRESHOLD_MODE_DEFAULT
            ),
            'decision_threshold_manual': threshold_settings.get(
                'decision_threshold_manual', DEFAULT_MANUAL_DECISION_THRESHOLD
            ),
        }

    def _run_ml_search_with_live_ui(self):
        """
        Run ML search in a child process while keeping the GUI event loop responsive
        so Stop can kill the process tree immediately.
        """
        if self._procedure_cancel_requested:
            raise ProcedureCancelledError("Procedure stopped by user.")

        mode, search_kwargs = self._prepare_ml_search_kwargs()
        cfg = self.hyperparameter_config or {}
        print(
            f"[PARALLEL] Resource plan: CPU {cfg.get('cpu_percent')}%, "
            f"RAM {cfg.get('ram_percent')}%, "
            f"using {cfg.get('cpu_budget')} cores, "
            f"up to {cfg.get('n_jobs_outer')} combinations x "
            f"{cfg.get('n_jobs_inner') or 1} CV/search workers, "
            f"BLASx{cfg.get('blas_threads') or 1}"
        )
        self._ml_search_error = None
        self._ml_search_ok = False
        result_path = os.path.join(
            getattr(self, 'output_dir', None) or os.getcwd(),
            'ml_search_subprocess_result.json',
        )
        worker = MLSearchWorkerThread(mode, search_kwargs, result_path)
        self._ml_search_loop = None
        self._ml_search_worker = worker
        worker.error_occurred.connect(self._on_ml_search_worker_error)
        worker.finished_ok.connect(self._on_ml_search_worker_ok)
        worker.start()
        # Wait briefly for search_pid, then track that process tree for CPU/RAM.
        for _ in range(50):
            if worker.search_pid:
                break
            QApplication.processEvents(QEventLoop.AllEvents, 20)
            worker.wait(20)
        if self._resource_sampler is not None and worker.search_pid:
            self._resource_sampler.set_tracked_search_pid(worker.search_pid)
            self._resource_sampler.set_planned_parallel(
                (self.hyperparameter_config or {}).get('n_jobs_outer')
            )
        try:
            # Keep pumping the real GUI event loop so Stop is handled immediately.
            while worker.isRunning():
                QApplication.processEvents(QEventLoop.AllEvents, 50)
                if self._procedure_cancel_requested:
                    self._abort_ml_search_worker()
                    break
                worker.wait(50)
                if (
                    self._resource_sampler is not None
                    and worker.search_pid
                    and not self._procedure_cancel_requested
                ):
                    self._resource_sampler.set_tracked_search_pid(worker.search_pid)
                if not self._procedure_cancel_requested:
                    self._update_search_progress_display()
        finally:
            if self._resource_sampler is not None:
                self._resource_sampler.set_tracked_search_pid(None)
            if self._procedure_cancel_requested and worker.isRunning():
                self._abort_ml_search_worker()
            elif worker.isRunning():
                worker.wait(1000)
            # Drain queued finished_ok / error_occurred signals before deciding.
            for _ in range(20):
                QApplication.processEvents(QEventLoop.AllEvents, 50)
                if self._ml_search_ok or self._ml_search_error:
                    break
                worker.wait(20)
            self._ml_search_worker = None
            self._ml_search_loop = None

        if self._procedure_cancel_requested:
            raise ProcedureCancelledError("Procedure stopped by user.")

        if self._ml_search_error:
            err = str(self._ml_search_error)
            err_l = err.lower()
            if 'stopped by user' in err_l:
                raise ProcedureCancelledError("Procedure stopped by user.")
            raise RuntimeError(err)

        if not self._ml_search_ok:
            from shared.search.ml_search_subprocess import (
                RESOURCE_CRASH_USER_MESSAGE,
                format_user_crash_message,
            )
            raise RuntimeError(
                format_user_crash_message(
                    RESOURCE_CRASH_USER_MESSAGE,
                    reason_code='process_killed',
                    detail='Search finished without an explicit success signal.',
                )
            )

    def _on_ml_search_worker_error(self, message: str):
        self._ml_search_error = message
        self._ml_search_ok = False
        logger.error(f"ML pipeline error: {message}")

    def _on_ml_search_worker_ok(self):
        self._ml_search_ok = True
        self._ml_search_error = None

    @staticmethod
    def _is_procedure_crash_message(message: str) -> bool:
        text = str(message or '').lower()
        if 'stopped by user' in text:
            return False
        tokens = (
            'cpu/ram',
            'cpu/ram problem',
            'simultaneous combinations',
            'memory',
            'oom',
            'process exited',
            'no valid result',
            'without writing a result',
            'without an explicit success',
            'procedure crashed',
            'killed',
            'stale',
            'exit code',
            'claimed ok',
            'ml search failed',
            'search finished without',
            'worker died',
            'unexpectedly terminated',
        )
        return any(token in text for token in tokens)

    def execute_ml_pipeline(self):
        """Execute the ML pipeline (blocking; use _run_ml_search_with_live_ui from Start Procedure)."""
        self._run_ml_search_with_live_ui()

    def show_method_info(self, method=None):
        """Show information about the selected cleaning method."""
        if method is None:
            method = self._cleaning_combo_canonical()
        
        # Define information for each method
        method_info = {
            'None': {
                'title': 'None (skip outlier detection)',
                'description': (
                    'Skips outlier detection methods (IQR, Z-Score, Isolation Forest, etc.). '
                    'Baseline hygiene still runs: optionally drop exact duplicate rows '
                    '(Data Cleaning toggle; confirm when an ID-less table would shrink a lot), '
                    'drop rows whose feature columns are all missing, and honor Column Removal. '
                    'It does not apply an absolute “150 missing” rule or remove all-zero '
                    'rows/columns.\n\n'
                    'Optional percentage missing thresholds (More Configs) are separate '
                    'train-fitted steps when enabled.\n\n'
                    'No outlier cells are turned into NaN by an outlier detector. '
                    'Remaining missing values are handled later in Imputation.'
                ),
                'parameters': 'No outlier-detection parameters',
                'default_values': 'Default selection when you do not need outlier cleaning.',
                'advantages': (
                    '- Preserves values in clean datasets\n'
                    '- Still removes fully empty feature rows; exact duplicates only when enabled'
                ),
                'disadvantages': '- Does not flag extreme cell values as outliers',
                'level': (
                    'Detection level: Not applicable (no outlier detector).\n'
                    'Baseline hygiene may still remove duplicate samples (when enabled) or '
                    'rows with no feature values left. Optional % missing thresholds only if enabled.'
                ),
                'action': '',
                'link': '',
            },
            'Interquartile Range': {
                'title': 'Interquartile Range',
                'description': (
                    'For each numeric feature, computes Q1, Q3, and IQR. '
                    'Values below Q1 − k×IQR or above Q3 + k×IQR are flagged as outliers '
                    '(default k = 1.5).'
                ),
                'parameters': (
                    'IQR Multiplier (k):\n'
                    '  Scales how far beyond Q1/Q3 a value may go before it is flagged.\n'
                    '  Larger k → fewer cells flagged (more tolerant).\n'
                    '  Smaller k → more cells flagged (stricter).\n'
                    '  Classic Tukey rule uses k = 1.5.\n\n'
                    '"Missing / Outlier Threshold" (below, applies to every method):\n'
                    '  After cell flagging, a whole row or column can be dropped if more than '
                    'a chosen percentage of it is missing/outlier-flagged. Off by default.'
                ),
                'default_values': (
                    'Default Values:\n'
                    '- IQR Multiplier = 1.5\n'
                    '- Missing / Outlier Threshold = off'
                ),
                'advantages': '- Robust to outliers\n- Easy to understand\n- Effective for normal data',
                'disadvantages': '- Less effective for skewed data\n- Assumes roughly symmetric spreads',
                'level': self.CLEANING_DETECTION_LEVEL_TEXT,
                'action': self.CLEANING_OUTLIER_ACTION_TEXT,
                'link': 'https://en.wikipedia.org/wiki/Interquartile_range',
            },
            'Z-Score': {
                'title': 'Z-Score',
                'description': (
                    'For each numeric feature, computes how many standard deviations a value '
                    'is from the mean. Cells with |Z| above the threshold (default 3) are '
                    'flagged as outliers.'
                ),
                'parameters': (
                    'Threshold:\n'
                    '  Maximum allowed |Z-score|. A cell is flagged when '
                    '|value − mean| / SD exceeds this value.\n'
                    '  Larger threshold → fewer cells flagged.\n'
                    '  Smaller threshold → more cells flagged.\n'
                    '  Common choices: 2.5–3.5 (3.0 is a classic default).\n\n'
                    '"Missing / Outlier Threshold" (below, applies to every method):\n'
                    '  Drop a row/column if more than a chosen percentage of it is '
                    'missing/outlier-flagged. Off by default.'
                ),
                'default_values': (
                    'Default Values:\n'
                    '- Threshold = 3.0\n'
                    '- Missing / Outlier Threshold = off'
                ),
                'advantages': '- Simple and widely understood\n- Works well with normal distributions\n- Easy to interpret',
                'disadvantages': '- Sensitive to extreme values\n- Assumes normal distribution\n- May not work well with skewed data',
                'level': self.CLEANING_DETECTION_LEVEL_TEXT,
                'action': self.CLEANING_OUTLIER_ACTION_TEXT,
                'link': 'https://en.wikipedia.org/wiki/Standard_score',
            },
            'Modified Z-Score': {
                'title': 'Modified Z-Score',
                'description': (
                    'For each numeric feature, uses median and MAD (median absolute deviation) '
                    'instead of mean/SD. Cells with |modified Z| above the threshold (default 3.5) '
                    'are flagged. More robust on skewed data.'
                ),
                'parameters': (
                    'Threshold:\n'
                    '  Maximum allowed |modified Z| based on median/MAD.\n'
                    '  Larger threshold → fewer cells flagged.\n'
                    '  Smaller threshold → more cells flagged.\n'
                    '  3.5 is a common robust default (often preferred over classic Z-score '
                    'when data are skewed).\n\n'
                    '"Missing / Outlier Threshold" (below, applies to every method):\n'
                    '  Drop a row/column if more than a chosen percentage of it is '
                    'missing/outlier-flagged. Off by default.'
                ),
                'default_values': (
                    'Default Values:\n'
                    '- Threshold = 3.5\n'
                    '- Missing / Outlier Threshold = off'
                ),
                'advantages': '- Handles outliers better\n- Works with skewed data',
                'disadvantages': '- Slightly complex\n- Less intuitive',
                'level': self.CLEANING_DETECTION_LEVEL_TEXT,
                'action': self.CLEANING_OUTLIER_ACTION_TEXT,
                'link': 'https://www.statology.org/modified-Z-Score/',
            },
            'Isolation Forest': {
                'title': 'Isolation Forest',
                'description': (
                    'Fits one Isolation Forest on all numeric features together. '
                    'Samples isolated quickly are labeled outliers (pred = −1) and '
                    'those whole rows are dropped.\n\n'
                    'Scoring uses a temporary median-filled, RobustScaler-transformed copy; '
                    'saved CSV values stay in original units.\n\n'
                    'Contamination is chosen automatically from a backend range '
                    '(same idea as feature-selection search grids).'
                ),
                'parameters': (
                    'Automatic hyperparameters (no user input):\n'
                    '  contamination ∈ {0.01, 0.02, 0.05, 0.08, 0.10}\n'
                    '  QuadML picks the value whose outlier rate is closest to ~5%, '
                    'while avoiding dropping almost none or almost all rows.\n\n'
                    'Note: "Missing / Outlier Threshold" can still drop a column based on missing values alone (sample-level methods have no cell-level outlier flags).'
                ),
                'default_values': (
                    'Default Values:\n'
                    '- Auto-selected contamination (target outlier rate ≈ 5%)'
                ),
                'advantages': '- Handles high-dimensional data\n- No distribution assumptions\n- Fast and efficient\n- No manual tuning',
                'disadvantages': '- Less interpretable\n- Drops entire samples',
                'level': self.CLEANING_SAMPLE_DETECTION_LEVEL_TEXT,
                'action': self.CLEANING_SAMPLE_OUTLIER_ACTION_TEXT,
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html',
            },
            'Local Outlier Factor': {
                'title': 'Local Outlier Factor',
                'description': (
                    'Fits LOF on all numeric features together. '
                    'Samples with much lower local density than their neighbors are flagged '
                    'and those whole rows are dropped.\n\n'
                    'Scoring uses a temporary median-filled, RobustScaler-transformed copy; '
                    'saved CSV values stay in original units.\n\n'
                    'n_neighbors and contamination are chosen automatically from backend ranges.'
                ),
                'parameters': (
                    'Automatic hyperparameters (no user input):\n'
                    '  n_neighbors ∈ {10, 15, 20, 30, 40}\n'
                    '  contamination ∈ {0.01, 0.05, 0.10}\n'
                    '  QuadML picks the combo whose outlier rate is closest to ~5%.\n\n'
                    'Note: "Missing / Outlier Threshold" can still drop a column based on missing values alone (sample-level methods have no cell-level outlier flags).'
                ),
                'default_values': (
                    'Default Values:\n'
                    '- Auto-selected n_neighbors + contamination (target ≈ 5%)'
                ),
                'advantages': '- Finds local outliers\n- Good for clustered data\n- No manual tuning',
                'disadvantages': '- Slow on large data\n- Drops entire samples',
                'level': self.CLEANING_SAMPLE_DETECTION_LEVEL_TEXT,
                'action': self.CLEANING_SAMPLE_OUTLIER_ACTION_TEXT,
                'link': 'https://scikit-learn.org/stable/auto_examples/neighbors/plot_lof_outlier_detection.html',
            },
            'DBSCAN': {
                'title': 'DBSCAN',
                'description': (
                    'Runs DBSCAN on all numeric features together. '
                    'Samples not assigned to any dense cluster (label −1) are treated as '
                    'outliers and those whole rows are dropped.\n\n'
                    'Scoring uses a temporary median-filled, RobustScaler-transformed copy; '
                    'saved CSV values stay in original units.\n\n'
                    'eps and min_samples are chosen automatically (k-distance heuristics + backend grid).'
                ),
                'parameters': (
                    'Automatic hyperparameters (no user input):\n'
                    '  min_samples from {5, 8, 10} plus a dimensionality-aware option\n'
                    '  eps from k-distance percentiles {50, 60, 70, 80, 90}\n'
                    '  QuadML picks the combo whose noise (outlier) rate is closest to ~5%.\n\n'
                    'Note: "Missing / Outlier Threshold" can still drop a column based on missing values alone (sample-level methods have no cell-level outlier flags).'
                ),
                'default_values': (
                    'Default Values:\n'
                    '- Auto-selected eps + min_samples (target outlier rate ≈ 5%)'
                ),
                'advantages': '- Detects any cluster shape\n- Handles noise\n- No manual eps/nu tuning',
                'disadvantages': '- Can struggle with varying densities\n- Drops entire samples',
                'level': self.CLEANING_SAMPLE_DETECTION_LEVEL_TEXT,
                'action': self.CLEANING_SAMPLE_OUTLIER_ACTION_TEXT,
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html',
            },
            'One-Class SVM': {
                'title': 'One-Class SVM',
                'description': (
                    'Fits One-Class SVM on all numeric features together. '
                    'Learns a boundary around “normal” samples; points outside that boundary '
                    'are flagged and those whole rows are dropped.\n\n'
                    'Scoring uses a temporary median-filled, RobustScaler-transformed copy; '
                    'saved CSV values stay in original units.\n\n'
                    'nu is chosen automatically from a backend range.'
                ),
                'parameters': (
                    'Automatic hyperparameters (no user input):\n'
                    '  nu ∈ {0.01, 0.05, 0.10, 0.15}\n'
                    '  QuadML picks the value whose outlier rate is closest to ~5%.\n\n'
                    'Note: RBF kernel with gamma=\"scale\". '
                    '"Missing / Outlier Threshold" can still drop a column based on missing values alone (sample-level methods have no cell-level outlier flags).'
                ),
                'default_values': (
                    'Default Values:\n'
                    '- Auto-selected nu (target outlier rate ≈ 5%)'
                ),
                'advantages': '- Handles high dimensions\n- Flexible with kernels\n- No manual tuning',
                'disadvantages': '- Slower on large data\n- Drops entire samples',
                'level': self.CLEANING_SAMPLE_DETECTION_LEVEL_TEXT,
                'action': self.CLEANING_SAMPLE_OUTLIER_ACTION_TEXT,
                'link': 'https://scikit-learn.org/stable/modules/generated/sklearn.svm.OneClassSVM.html',
            },
        }
        
        if method in method_info:
            info = method_info[method]
            # Show information in a custom dialog with clickable link
            from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit
            from PyQt5.QtGui import QFont, QDesktopServices
            from PyQt5.QtCore import QUrl
            
            # Create custom dialog
            dialog = QDialog(self)
            dialog.setWindowTitle(f"Information: {info['title']}")
            dialog.setFixedSize(680, 640)
            
            layout = QVBoxLayout(dialog)
            
            # Create text display with smaller font
            text_display = QTextEdit()
            text_display.setReadOnly(True)
            text_display.setFont(QFont("Arial", 9))
            text_display.setAlignment(Qt.AlignLeft)  # Align text to the left
            
            level_block = ''
            if info.get('level'):
                level_block = f"""
{info['level']}
"""

            action_block = ''
            if info.get('action'):
                action_block = f"""
What happens when an outlier is found:
{info['action']}
"""

            # Format the text without the link
            formatted_text = f"""
{info['title']}

Description:
{info['description']}
{level_block}{action_block}
Parameters / hyperparameters:
{info['parameters']}

{info['default_values']}

Advantages:
{info['advantages']}

Disadvantages:
{info['disadvantages']}
            """
            
            text_display.setPlainText(formatted_text)
            layout.addWidget(text_display)
            
            if info.get('link'):
                # Create link section
                link_layout = QHBoxLayout()
                link_label = QLabel("For more information:")
                link_label.setFont(QFont("Arial", 10))
                link_layout.addWidget(link_label)
                
                # Create clickable link button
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
                    QDesktopServices.openUrl(QUrl(info['link']))
                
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

            # msg_box.exec_()
            dialog.show()
        else:
            # Show simple message if no detailed info is defined for this method
            QMessageBox.information(
                self,
                "Information",
                f"No detailed information is available yet for the imputation method:\n\n{method}"
            )

    """Update the default configuration label based on the selected cleaning method."""
    def update_advanced_config_on_method_change(self):
        """Automatically update the advanced configuration when cleaning method changes"""
        if hasattr(self, 'config_form'):
            while self.config_form.rowCount():
                self.config_form.removeRow(0)
        self.config_widgets = {}
        self.cleaning_params = {}
        self._update_cleaning_advanced_controls_enabled()

        if not self._is_outlier_cleaning_method():
            return

        panel_visible = (
            hasattr(self, 'advanced_config_widget')
            and self.advanced_config_widget.isVisible()
        )
        if not panel_visible:
            return

        if hasattr(self, 'cleaning_status_label'):
            self.cleaning_status_label.setStyleSheet("color: #007bff; font-size: 11px; margin-top: 10px;")
            self.cleaning_status_label.setText("Updating configuration for new method...")

        self.show_method_config(None)

        if hasattr(self, 'clean_btn'):
            self.clean_btn.setText("Less Configs...")

        if hasattr(self, 'advanced_config_widget'):
            original_style = self.advanced_config_widget.styleSheet()
            highlight_style = """
                QWidget {
                    border: 2px solid #28a745;
                    border-radius: 8px;
                    background-color: #d4edda;
                    padding: 6px;
                    margin-top: 3px;
                }
            """
            self.advanced_config_widget.setStyleSheet(highlight_style)
            QTimer.singleShot(1000, lambda: self.advanced_config_widget.setStyleSheet(original_style))

        if hasattr(self, 'cleaning_status_label'):
            QTimer.singleShot(1500, lambda: self.cleaning_status_label.setText(""))

    def toggle_advanced_config(self):
        """Toggle visibility of the advanced configuration widget."""
        if not self._is_outlier_cleaning_method():
            QMessageBox.information(
                self,
                'No outlier method selected',
                'Select an outlier cleaning method to configure advanced parameters.\n'
                'With None, only baseline hygiene runs (no outlier settings).',
            )
            return

        is_visible = not self.advanced_config_widget.isVisible()
        self.advanced_config_widget.setVisible(is_visible)

        if is_visible:
            self.clean_btn.setText("Less Configs...")
            if not getattr(self, 'config_widgets', None):
                self.show_method_config(None)
        else:
            self.clean_btn.setText("More Configs...")
            if getattr(self, 'config_widgets', None):
                self.cleaning_params = self._serialize_cleaning_widgets(self.config_widgets)

    
    """Information about imputation methods."""
    def show_imputation_method_info(self, method):
        """Show information about the selected imputation method."""
        # Delegate to ImputationGUI module
        self.imputation_gui.show_imputation_method_info(method)
    
    """Toggle visibility of the advanced configuration widget for a specific imputation method."""
    def toggle_imputation_advanced_config(self, method):
        # Delegate to ImputationGUI module
        self.imputation_gui.toggle_imputation_advanced_config(method)
        # Sync the config widgets reference
        self.imp_method_config_widgets = self.imputation_gui.imp_method_config_widgets
    

    """Show configuration options for the selected imputation method"""
    def show_imputation_method_config(self, method, form):
        # Delegate to ImputationGUI module
        self.imputation_gui.show_imputation_method_config(method, form)

    
    def show_scaling_method_info(self, method):
        """Show information about the selected scaling method."""
        # Delegate to ScalingGUI module
        self.scaling_gui.show_scaling_method_info(method)
    
    def toggle_scaling_advanced_config(self, method):
        """Toggle visibility of the advanced configuration widget for a specific scaling method."""
        # Delegate to ScalingGUI module
        self.scaling_gui.toggle_scaling_advanced_config(method)
        # Sync the config widgets reference
        self.scaling_method_config_widgets = self.scaling_gui.scaling_method_config_widgets
    
    def show_scaling_method_config(self, method, form):
        """Show configuration options for the selected scaling method"""
        # Delegate to ScalingGUI module
        self.scaling_gui.show_scaling_method_config(method, form)
    
    def show_performance_comparison(self):
        # Delegate to ResultsGUI module
        self.results_gui.show_performance_comparison()
    
    def create_performance_comparison_dialog(self, pipeline_results):
        """Create and show the performance comparison dialog with native window controls"""
        dialog = QDialog(self)
        dialog.setWindowTitle("Performance Comparison Metrics")
        dialog.setModal(False)
        dialog.setMinimumSize(800, 600)  # Set minimum size instead of fixed size
        dialog.resize(1200, 800)  # Set initial size but allow resizing
        
        # Enable native window controls (minimize, maximize, close)
        dialog.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
        
        layout = QVBoxLayout(dialog)
        layout.setSpacing(5)
        layout.setContentsMargins(5, 5, 5, 5)

        current_mode = getattr(self, 'current_mode', 'classification')
        holdout = 'Test'
        if current_mode in ('classification', 'regression', 'survival'):
            from classification.classification_split import holdout_split_name_from_metrics
            for item in pipeline_results or []:
                if item.get('type') == 'csv':
                    holdout = holdout_split_name_from_metrics(item.get('data') or {})
                    break
        from shared.results.results_format import cv_metric_display_name, cv_rank_scan
        uses_cv_rank, cv_scoring_name = cv_rank_scan(pipeline_results, current_mode)
        ranking_note = (
            format_classification_ranking_note(
                holdout=holdout,
                uses_cv_rank=uses_cv_rank,
                cv_metric_name=cv_metric_display_name(current_mode, cv_scoring_name),
            )
            if current_mode in ('classification', 'regression', 'survival')
            else None
        )
        if ranking_note:
            note_label = QLabel(ranking_note)
            note_label.setWordWrap(True)
            note_label.setStyleSheet(
                "QLabel { background-color: #E8F4F8; border: 1px solid #2A6F97; "
                "border-radius: 4px; padding: 8px; color: #1A303A; }"
                if not getattr(self, 'is_dark_mode', False)
                else "QLabel { background-color: #1C2830; border: 1px solid #4AA3DF; "
                "border-radius: 4px; padding: 8px; color: #E2ECEF; }"
            )
            layout.addWidget(note_label)
        
        # Create tab widget for different comparison views
        tab_widget = QTabWidget()
        tab_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        tab_widget.setStyleSheet(
            performance_comparison_tabs_qss(dark=getattr(self, 'is_dark_mode', False))
        )
        
        # Performance Summary Table (ordered by CV score by default; the
        # separate Pipeline Ranking tab was dropped as redundant once Test/
        # External metrics and the CV score live in this one table).
        summary_tab = self.create_performance_summary_tab(pipeline_results)
        tab_widget.addTab(summary_tab, "Performance Summary")

        layout.addWidget(tab_widget)
        layout.setStretch(1, 1)  # Make tab widget stretch to fill available space
        
        dialog.show()
    
    def create_performance_summary_tab(self, pipeline_results):
        """Create the performance summary tab with a sortable table view"""
        from shared.results.results_format import RUN_TIME_COLUMN

        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        
        # Determine current mode (default to classification if not set)
        current_mode = getattr(self, 'current_mode', 'classification')

        # Create sortable table widget
        table = QTableWidget()
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Show External instead of Test when no internal Test
        # split was used (never Test defaulting to 0); when BOTH exist (internal
        # Test split and a separate External cohort), add a trailing External
        # block alongside the Train/Test columns instead of hiding one. Also
        # add the cross-validated ranking score as the first performance
        # column, same as the Pipeline Ranking tab.
        holdout = 'Test'
        both_test_and_external = False
        if current_mode in ('classification', 'regression', 'survival'):
            from classification.classification_split import (
                frames_have_external,
                frames_have_internal_test,
            )
            rows_data = [
                r.get('data') or {} for r in (pipeline_results or []) if r.get('type') == 'csv'
            ]
            has_test = frames_have_internal_test(rows_data)
            has_external = frames_have_external(rows_data)
            both_test_and_external = has_test and has_external
            holdout = 'External' if (has_external and not has_test) else 'Test'
        from shared.results.results_format import (
            cv_metric_display_name,
            cv_rank_key,
            cv_rank_scan,
            cv_score_for_result_row,
        )
        uses_cv_rank, cv_scoring_name = cv_rank_scan(pipeline_results, current_mode)
        cv_offset = 1 if uses_cv_rank else 0
        # Persisted for _handle_table_sorting / _update_table_with_sorted_data,
        # which rebuild the table on a later header click (no pipeline_results then).
        self._performance_summary_cv_offset = cv_offset
        if uses_cv_rank:
            cv_metric_name = cv_metric_display_name(current_mode, cv_scoring_name)
            # Title-case plain names only, so 'ROC AUC' is not turned into 'Roc Auc'.
            cv_column_label = (
                f'CV {cv_metric_name.title()}'
                if current_mode != 'survival' and cv_metric_name == cv_metric_name.lower()
                else f'CV {cv_metric_name}'
            )

        if current_mode == 'regression':
            # Regression metrics: 5 base columns + optional CV + 10 metric columns
            # + optional External block (when both Test and External exist) + run time
            ext_offset = 5 if both_test_and_external else 0
            self._performance_summary_ext_offset = ext_offset
            table.setColumnCount(16 + cv_offset + ext_offset)
            table.setHorizontalHeaderLabels([
                "Pipeline ID", "Regressor", "Feature Selection", "Imputation", "Scaling",
                *([cv_column_label] if uses_cv_rank else []),
                "Train MAE", f"{holdout} MAE", "Train MSE", f"{holdout} MSE",
                "Train RMSE", f"{holdout} RMSE", "Train R²", f"{holdout} R²",
                "Train MAPE", f"{holdout} MAPE",
                *(["External MAE", "External MSE", "External RMSE", "External R²", "External MAPE"]
                  if both_test_and_external else []),
                RUN_TIME_COLUMN,
            ])
        elif current_mode == 'survival':
            # 5 base + optional CV + 6 metric columns + optional External block (3) + Best Params + run time
            ext_offset = 3 if both_test_and_external else 0
            self._performance_summary_ext_offset = ext_offset
            table.setColumnCount(13 + cv_offset + ext_offset)
            table.setHorizontalHeaderLabels([
                "Pipeline ID", "Survival Model", "Feature Selection", "Imputation", "Scaling",
                *([cv_column_label] if uses_cv_rank else []),
                "Harrell C-index Train", f"Harrell C-index {holdout}",
                "Uno C-index Train", f"Uno C-index {holdout}",
                "IBS Train", f"IBS {holdout}",
                *(["Harrell C-index External", "Uno C-index External", "IBS External"]
                  if both_test_and_external else []),
                "Best Parameters", RUN_TIME_COLUMN,
            ])
        elif current_mode == 'clustering':
            table.setColumnCount(14)
            table.setHorizontalHeaderLabels([
                "Pipeline ID", "Clustering Model", "Feature Selection", "Imputation", "Scaling",
                "Silhouette Score", "Calinski-Harabasz Index", "Davies-Bouldin Index",
                "n_clusters", "Min Cluster Size", "Max Cluster Size", "Noise Fraction",
                "Best Parameters", RUN_TIME_COLUMN,
            ])
        else:
            # Classification metrics: 5 identity columns + optional CV + metrics
            # + optional External block (when both Test and External exist) + run time
            is_multiclass = self._pipeline_results_are_multiclass(pipeline_results)
            self._performance_summary_multiclass = is_multiclass
            extra_keys = self._classification_performance_extra_column_names()
            ext_offset = 10 if both_test_and_external else 0
            self._performance_summary_ext_offset = ext_offset
            table.setColumnCount(15 + len(extra_keys) + 1 + cv_offset + ext_offset)
            if is_multiclass:
                table.setHorizontalHeaderLabels([
                    "Pipeline ID", "Classifier", "Feature Selection", "Imputation", "Scaling",
                    *([cv_column_label] if uses_cv_rank else []),
                    "Train Accuracy", f"{holdout} Accuracy", "Train F1-Score", f"{holdout} F1-Score",
                    "Train Precision", f"{holdout} Precision", "Train Recall", f"{holdout} Recall",
                    "Train ROC-AUC", f"{holdout} ROC-AUC",
                    "Train Log Loss", f"{holdout} Log Loss",
                    "Train MCC", f"{holdout} MCC",
                    "Train Cohen's Kappa", f"{holdout} Cohen's Kappa",
                    "Min AUC OvR Train", f"Min AUC OvR {holdout}",
                    "Max AUC OvR Train", f"Max AUC OvR {holdout}",
                    *([
                        "External Accuracy", "External F1-Score", "External Precision", "External Recall",
                        "External ROC-AUC", "External Log Loss", "External MCC", "External Cohen's Kappa",
                        "Min AUC OvR External", "Max AUC OvR External",
                    ] if both_test_and_external else []),
                    RUN_TIME_COLUMN,
                ])
            else:
                table.setHorizontalHeaderLabels([
                    "Pipeline ID", "Classifier", "Feature Selection", "Imputation", "Scaling",
                    *([cv_column_label] if uses_cv_rank else []),
                    "Train Accuracy", f"{holdout} Accuracy", "Train F1-Score", f"{holdout} F1-Score",
                    "Train Precision (PPV)", f"{holdout} Precision (PPV)",
                    "Train Recall (Sensitivity)", f"{holdout} Recall (Sensitivity)",
                    "Train ROC-AUC", f"{holdout} ROC-AUC",
                    "Train Log Loss", f"{holdout} Log Loss",
                    "Train MCC", f"{holdout} MCC",
                    "Train Cohen's Kappa", f"{holdout} Cohen's Kappa",
                    f"{holdout} Specificity", "Train Specificity",
                    "Train NPV", f"{holdout} NPV",
                    "Decision Threshold", "Threshold Rule",
                    *([
                        "External Accuracy", "External F1-Score", "External Precision (PPV)",
                        "External Recall (Sensitivity)", "External ROC-AUC", "External Log Loss",
                        "External MCC", "External Cohen's Kappa", "External Specificity", "External NPV",
                    ] if both_test_and_external else []),
                    RUN_TIME_COLUMN,
                ])
        
        # Enable sorting by clicking on headers of numerical columns
        table.setSortingEnabled(True)
        
        # Store original data for sorting
        self.performance_data = []
        clustering_norm_cache = {}
        
        # Populate table with data
        table.setRowCount(len(pipeline_results))
        for i, result in enumerate(pipeline_results):
            if result['type'] == 'csv':
                data = result['data']
                if current_mode == 'regression':
                    data = normalize_regression_result_row(data)
                elif current_mode == 'clustering':
                    cache_key = id(data)
                    normalized = clustering_norm_cache.get(cache_key)
                    if normalized is None:
                        normalized = normalize_clustering_result_row(data)
                        clustering_norm_cache[cache_key] = normalized
                    data = normalized
                
                # Get model name based on mode
                if current_mode == 'regression':
                    model_name = regression_config_value(data, 'Regressor', 'N/A')
                elif current_mode == 'survival':
                    model_name = data.get('Survival Model', 'N/A')
                elif current_mode == 'clustering':
                    model_name = data.get('Clustering Model', 'N/A')
                else:
                    model_name = data.get('Classifier', 'N/A')
                
                if current_mode == 'regression':
                    imputation_label = regression_config_value(data, 'Imputation Algorithm', 'N/A')
                    scaling_label = regression_config_value(data, 'Scaling Method', 'N/A')
                    feature_selection = regression_config_value(data, 'Feature Selection', 'N/A')
                else:
                    imputation_label = data.get('Imputation Algorithm', data.get('Imputation', 'N/A'))
                    scaling_label = data.get('Scaling Method', data.get('Scaling', 'N/A'))
                    feature_selection = data.get('Feature Selection', 'N/A')
                
                model_display = self._performance_config_display(
                    self._performance_model_param_name(current_mode), model_name, current_mode,
                )
                feature_display = self._performance_config_display(
                    'Feature Selection', feature_selection, current_mode,
                )
                imputation_display = self._performance_config_display(
                    'Imputation Algorithm', imputation_label, current_mode,
                )
                scaling_display = self._performance_config_display(
                    'Scaling Method', scaling_label, current_mode,
                )

                # Pipeline ID
                pipeline_id = self._pipeline_display_id(data, current_mode)
                
                if current_mode == 'regression':
                    # Regression metrics (canonical + legacy column names)
                    cv_score = cv_score_for_result_row(data, current_mode)
                    train_mae = regression_metric_value(data, 'MAE', 'Train')
                    test_mae = regression_metric_value(data, 'MAE', holdout)
                    train_mse = regression_metric_value(data, 'MSE', 'Train')
                    test_mse = regression_metric_value(data, 'MSE', holdout)
                    train_rmse = regression_metric_value(data, 'RMSE', 'Train')
                    test_rmse = regression_metric_value(data, 'RMSE', holdout)
                    train_r2 = regression_metric_value(data, 'R²', 'Train')
                    test_r2 = regression_metric_value(data, 'R²', holdout)
                    train_mape = regression_metric_value(data, 'MAPE', 'Train')
                    test_mape = regression_metric_value(data, 'MAPE', holdout)
                    run_time = self._run_time_from_result_data(data)
                    if both_test_and_external:
                        ext_mae = regression_metric_value(data, 'MAE', 'External')
                        ext_mse = regression_metric_value(data, 'MSE', 'External')
                        ext_rmse = regression_metric_value(data, 'RMSE', 'External')
                        ext_r2 = regression_metric_value(data, 'R²', 'External')
                        ext_mape = regression_metric_value(data, 'MAPE', 'External')

                    # Store data for sorting (with numeric values for proper sorting)
                    # For regression, lower is better for MAE, MSE, RMSE, MAPE; higher is better for R²
                    row_data = {
                        'pipeline_id': pipeline_id,
                        'model': model_display,
                        'feature_selection': feature_display,
                        'imputation': imputation_display,
                        'scaling': scaling_display,
                        'cv_score': cv_score if cv_score is not None else float('-inf'),
                        'cv_rank': cv_rank_key(data, current_mode),
                        'train_mae': train_mae if isinstance(train_mae, (int, float)) else float('inf'),
                        'test_mae': test_mae if isinstance(test_mae, (int, float)) else float('inf'),
                        'train_mse': train_mse if isinstance(train_mse, (int, float)) else float('inf'),
                        'test_mse': test_mse if isinstance(test_mse, (int, float)) else float('inf'),
                        'train_rmse': train_rmse if isinstance(train_rmse, (int, float)) else float('inf'),
                        'test_rmse': test_rmse if isinstance(test_rmse, (int, float)) else float('inf'),
                        'train_r2': train_r2 if isinstance(train_r2, (int, float)) else float('-inf'),
                        'test_r2': test_r2 if isinstance(test_r2, (int, float)) else float('-inf'),
                        'train_mape': train_mape if isinstance(train_mape, (int, float)) else float('inf'),
                        'test_mape': test_mape if isinstance(test_mape, (int, float)) else float('inf'),
                        'run_time': self._run_time_sort_value(run_time),
                    }
                    if both_test_and_external:
                        row_data.update({
                            'ext_mae': ext_mae if isinstance(ext_mae, (int, float)) else float('inf'),
                            'ext_mse': ext_mse if isinstance(ext_mse, (int, float)) else float('inf'),
                            'ext_rmse': ext_rmse if isinstance(ext_rmse, (int, float)) else float('inf'),
                            'ext_r2': ext_r2 if isinstance(ext_r2, (int, float)) else float('-inf'),
                            'ext_mape': ext_mape if isinstance(ext_mape, (int, float)) else float('inf'),
                        })

                    self.performance_data.append(row_data)

                    # Create table items with proper data for sorting
                    table.setItem(i, 0, QTableWidgetItem(pipeline_id))
                    table.setItem(i, 1, QTableWidgetItem(model_display))
                    table.setItem(i, 2, QTableWidgetItem(feature_display))
                    table.setItem(i, 3, QTableWidgetItem(imputation_display))
                    table.setItem(i, 4, QTableWidgetItem(scaling_display))
                    if uses_cv_rank:
                        table.setItem(i, 5, QTableWidgetItem(self._format_metric(cv_score)))

                    # Populate all metrics in the table with sortable numeric values
                    table.setItem(i, 5 + cv_offset, QTableWidgetItem(self._format_metric(train_mae)))
                    table.setItem(i, 6 + cv_offset, QTableWidgetItem(self._format_metric(test_mae)))
                    table.setItem(i, 7 + cv_offset, QTableWidgetItem(self._format_metric(train_mse)))
                    table.setItem(i, 8 + cv_offset, QTableWidgetItem(self._format_metric(test_mse)))
                    table.setItem(i, 9 + cv_offset, QTableWidgetItem(self._format_metric(train_rmse)))
                    table.setItem(i, 10 + cv_offset, QTableWidgetItem(self._format_metric(test_rmse)))
                    table.setItem(i, 11 + cv_offset, QTableWidgetItem(self._format_metric(train_r2)))
                    table.setItem(i, 12 + cv_offset, QTableWidgetItem(self._format_metric(test_r2)))
                    table.setItem(i, 13 + cv_offset, QTableWidgetItem(self._format_metric(train_mape)))
                    table.setItem(i, 14 + cv_offset, QTableWidgetItem(self._format_metric(test_mape)))
                    if both_test_and_external:
                        table.setItem(i, 15 + cv_offset, QTableWidgetItem(self._format_metric(ext_mae)))
                        table.setItem(i, 16 + cv_offset, QTableWidgetItem(self._format_metric(ext_mse)))
                        table.setItem(i, 17 + cv_offset, QTableWidgetItem(self._format_metric(ext_rmse)))
                        table.setItem(i, 18 + cv_offset, QTableWidgetItem(self._format_metric(ext_r2)))
                        table.setItem(i, 19 + cv_offset, QTableWidgetItem(self._format_metric(ext_mape)))
                    table.setItem(i, 15 + cv_offset + ext_offset, QTableWidgetItem(self._format_metric(run_time)))
                elif current_mode == 'survival':
                    harrell_train = data.get('Harrell C-index | Train', data.get('C-index | Train', 'N/A'))
                    harrell_holdout = data.get(
                        f'Harrell C-index | {holdout}',
                        data.get(f'C-index | {holdout}', 'N/A'),
                    )
                    uno_train = data.get('Uno C-index | Train', 'N/A')
                    uno_holdout = data.get(f'Uno C-index | {holdout}', 'N/A')
                    ibs_train = data.get('Integrated Brier Score | Train', 'N/A')
                    ibs_holdout = data.get(f'Integrated Brier Score | {holdout}', 'N/A')
                    best_params = data.get('Best parameters', 'N/A')
                    run_time = self._run_time_from_result_data(data)
                    cv_score = cv_score_for_result_row(data, current_mode)
                    if both_test_and_external:
                        harrell_ext = data.get(
                            'Harrell C-index | External', data.get('C-index | External', 'N/A'),
                        )
                        uno_ext = data.get('Uno C-index | External', 'N/A')
                        ibs_ext = data.get('Integrated Brier Score | External', 'N/A')

                    row_data = {
                        'pipeline_id': pipeline_id,
                        'model': model_display,
                        'feature_selection': feature_display,
                        'imputation': imputation_display,
                        'scaling': scaling_display,
                        'cv_score': cv_score if cv_score is not None else float('-inf'),
                        'cv_rank': cv_rank_key(data, current_mode),
                        'harrell_train': harrell_train if isinstance(harrell_train, (int, float)) else float('-inf'),
                        'harrell_test': harrell_holdout if isinstance(harrell_holdout, (int, float)) else float('-inf'),
                        'uno_train': uno_train if isinstance(uno_train, (int, float)) else float('-inf'),
                        'uno_test': uno_holdout if isinstance(uno_holdout, (int, float)) else float('-inf'),
                        'ibs_train': ibs_train if isinstance(ibs_train, (int, float)) else float('inf'),
                        'ibs_test': ibs_holdout if isinstance(ibs_holdout, (int, float)) else float('inf'),
                        'best_params': str(best_params),
                        'run_time': self._run_time_sort_value(run_time),
                    }
                    if both_test_and_external:
                        row_data.update({
                            'harrell_ext': harrell_ext if isinstance(harrell_ext, (int, float)) else float('-inf'),
                            'uno_ext': uno_ext if isinstance(uno_ext, (int, float)) else float('-inf'),
                            'ibs_ext': ibs_ext if isinstance(ibs_ext, (int, float)) else float('inf'),
                        })

                    self.performance_data.append(row_data)

                    table.setItem(i, 0, QTableWidgetItem(pipeline_id))
                    table.setItem(i, 1, QTableWidgetItem(model_display))
                    table.setItem(i, 2, QTableWidgetItem(feature_display))
                    table.setItem(i, 3, QTableWidgetItem(imputation_display))
                    table.setItem(i, 4, QTableWidgetItem(scaling_display))
                    if uses_cv_rank:
                        table.setItem(i, 5, QTableWidgetItem(self._format_metric(cv_score)))
                    table.setItem(i, 5 + cv_offset, QTableWidgetItem(self._format_metric(harrell_train)))
                    table.setItem(i, 6 + cv_offset, QTableWidgetItem(self._format_metric(harrell_holdout)))
                    table.setItem(i, 7 + cv_offset, QTableWidgetItem(self._format_metric(uno_train)))
                    table.setItem(i, 8 + cv_offset, QTableWidgetItem(self._format_metric(uno_holdout)))
                    table.setItem(i, 9 + cv_offset, QTableWidgetItem(self._format_metric(ibs_train)))
                    table.setItem(i, 10 + cv_offset, QTableWidgetItem(self._format_metric(ibs_holdout)))
                    if both_test_and_external:
                        table.setItem(i, 11 + cv_offset, QTableWidgetItem(self._format_metric(harrell_ext)))
                        table.setItem(i, 12 + cv_offset, QTableWidgetItem(self._format_metric(uno_ext)))
                        table.setItem(i, 13 + cv_offset, QTableWidgetItem(self._format_metric(ibs_ext)))
                    table.setItem(i, 11 + cv_offset + ext_offset, QTableWidgetItem(str(best_params)))
                    table.setItem(i, 12 + cv_offset + ext_offset, QTableWidgetItem(self._format_metric(run_time)))
                elif current_mode == 'clustering':
                    silhouette = data.get('Silhouette Score', 'N/A')
                    calinski = data.get('Calinski-Harabasz Index', 'N/A')
                    davies = data.get('Davies-Bouldin Index', 'N/A')
                    n_clusters = data.get('n_clusters', 'N/A')
                    min_size = data.get('min_cluster_size', 'N/A')
                    max_size = data.get('max_cluster_size', 'N/A')
                    noise_frac = data.get('noise_fraction', 'N/A')
                    best_params = data.get('Best parameters', 'N/A')
                    run_time = self._run_time_from_result_data(data)

                    def _clustering_sort_value(value, higher_is_better=True):
                        if isinstance(value, (int, float)) and np.isfinite(value):
                            return float(value)
                        return float('-inf') if higher_is_better else float('inf')

                    row_data = {
                        'pipeline_id': pipeline_id,
                        'model': model_display,
                        'feature_selection': feature_display,
                        'imputation': imputation_display,
                        'scaling': scaling_display,
                        'silhouette': _clustering_sort_value(silhouette, True),
                        'calinski': _clustering_sort_value(calinski, True),
                        'davies_bouldin': _clustering_sort_value(davies, False),
                        'n_clusters': _clustering_sort_value(n_clusters, True),
                        'min_cluster_size': _clustering_sort_value(min_size, True),
                        'max_cluster_size': _clustering_sort_value(max_size, True),
                        'noise_fraction': _clustering_sort_value(noise_frac, False),
                        'best_params': str(best_params),
                        'run_time': _clustering_sort_value(run_time, False),
                    }

                    self.performance_data.append(row_data)

                    table.setItem(i, 0, QTableWidgetItem(pipeline_id))
                    table.setItem(i, 1, QTableWidgetItem(model_display))
                    table.setItem(i, 2, QTableWidgetItem(feature_display))
                    table.setItem(i, 3, QTableWidgetItem(imputation_display))
                    table.setItem(i, 4, QTableWidgetItem(scaling_display))
                    table.setItem(i, 5, QTableWidgetItem(self._format_metric(silhouette)))
                    table.setItem(i, 6, QTableWidgetItem(self._format_metric(calinski)))
                    table.setItem(i, 7, QTableWidgetItem(self._format_metric(davies)))
                    table.setItem(i, 8, QTableWidgetItem(self._format_metric(n_clusters)))
                    table.setItem(i, 9, QTableWidgetItem(self._format_metric(min_size)))
                    table.setItem(i, 10, QTableWidgetItem(self._format_metric(max_size)))
                    table.setItem(i, 11, QTableWidgetItem(self._format_metric(noise_frac)))
                    table.setItem(i, 12, QTableWidgetItem(str(best_params)))
                    table.setItem(i, 13, QTableWidgetItem(self._format_metric(run_time)))
                else:
                    # Classification metrics
                    is_multiclass = getattr(self, '_performance_summary_multiclass', False)
                    cv_score = cv_score_for_result_row(data, current_mode)
                    train_acc = data.get('Accuracy Train', 'N/A')
                    test_acc = data.get(f'Accuracy {holdout}', 'N/A')
                    train_f1 = data.get('F1-score Train', 'N/A')
                    test_f1 = data.get(f'F1-score {holdout}', 'N/A')
                    train_precision = data.get('Precision Train', 'N/A')
                    test_precision = data.get(f'Precision {holdout}', 'N/A')
                    train_recall = data.get('Recall Train', 'N/A')
                    test_recall = data.get(f'Recall {holdout}', 'N/A')
                    train_roc = data.get('ROC-AUC Train', 'N/A')
                    test_roc = data.get(f'ROC-AUC {holdout}', 'N/A')
                    train_log_loss = data.get('Log Loss Train', 'N/A')
                    test_log_loss = data.get(f'Log Loss {holdout}', 'N/A')
                    train_mcc = data.get('MCC Train', 'N/A')
                    test_mcc = data.get(f'MCC {holdout}', 'N/A')
                    train_kappa = data.get("Cohen's Kappa Train", 'N/A')
                    test_kappa = data.get(f"Cohen's Kappa {holdout}", 'N/A')
                    run_time = self._run_time_from_result_data(data)
                    if is_multiclass:
                        train_auc_min, train_auc_max = self._multiclass_auc_ovr_min_max(data, 'Train')
                        test_auc_min, test_auc_max = self._multiclass_auc_ovr_min_max(data, holdout)
                    else:
                        test_specificity = data.get(f'Specificity {holdout}', data.get('Specificity', 'N/A'))
                        train_specificity = data.get('Specificity Train', data.get('Specificity', 'N/A'))
                        train_npv = data.get('NPV Train', 'N/A')
                        test_npv = data.get(f'NPV {holdout}', 'N/A')
                        decision_threshold = data.get('Decision Threshold', 'N/A')
                        threshold_rule = decision_threshold_mode_label(
                            data.get('Decision Threshold Rule', ''),
                        ) if data.get('Decision Threshold Rule') not in (None, '') else 'N/A'
                    if both_test_and_external:
                        ext_acc = data.get('Accuracy External', 'N/A')
                        ext_f1 = data.get('F1-score External', 'N/A')
                        ext_precision = data.get('Precision External', 'N/A')
                        ext_recall = data.get('Recall External', 'N/A')
                        ext_roc = data.get('ROC-AUC External', 'N/A')
                        ext_log_loss = data.get('Log Loss External', 'N/A')
                        ext_mcc = data.get('MCC External', 'N/A')
                        ext_kappa = data.get("Cohen's Kappa External", 'N/A')
                        if is_multiclass:
                            ext_auc_min, ext_auc_max = self._multiclass_auc_ovr_min_max(data, 'External')
                        else:
                            ext_specificity = data.get('Specificity External', 'N/A')
                            ext_npv = data.get('NPV External', 'N/A')

                    # Store data for sorting (with numeric values for proper sorting)
                    row_data = {
                        'pipeline_id': pipeline_id,
                        'model': model_display,
                        'feature_selection': feature_display,
                        'imputation': imputation_display,
                        'scaling': scaling_display,
                        'cv_score': cv_score if cv_score is not None else float('-inf'),
                        'cv_rank': cv_rank_key(data, current_mode),
                        'train_acc': train_acc if isinstance(train_acc, (int, float)) else float('-inf'),
                        'test_acc': test_acc if isinstance(test_acc, (int, float)) else float('-inf'),
                        'train_f1': train_f1 if isinstance(train_f1, (int, float)) else float('-inf'),
                        'test_f1': test_f1 if isinstance(test_f1, (int, float)) else float('-inf'),
                        'train_precision': train_precision if isinstance(train_precision, (int, float)) else float('-inf'),
                        'test_precision': test_precision if isinstance(test_precision, (int, float)) else float('-inf'),
                        'train_recall': train_recall if isinstance(train_recall, (int, float)) else float('-inf'),
                        'test_recall': test_recall if isinstance(test_recall, (int, float)) else float('-inf'),
                        'train_roc': train_roc if isinstance(train_roc, (int, float)) else float('-inf'),
                        'test_roc': test_roc if isinstance(test_roc, (int, float)) else float('-inf'),
                        'train_log_loss': train_log_loss if isinstance(train_log_loss, (int, float)) else float('inf'),
                        'test_log_loss': test_log_loss if isinstance(test_log_loss, (int, float)) else float('inf'),
                        'train_mcc': train_mcc if isinstance(train_mcc, (int, float)) else float('-inf'),
                        'test_mcc': test_mcc if isinstance(test_mcc, (int, float)) else float('-inf'),
                        'train_kappa': train_kappa if isinstance(train_kappa, (int, float)) else float('-inf'),
                        'test_kappa': test_kappa if isinstance(test_kappa, (int, float)) else float('-inf'),
                        'run_time': self._run_time_sort_value(run_time),
                    }
                    if is_multiclass:
                        row_data.update({
                            'train_auc_ovr_min': train_auc_min if isinstance(train_auc_min, (int, float)) else float('-inf'),
                            'test_auc_ovr_min': test_auc_min if isinstance(test_auc_min, (int, float)) else float('-inf'),
                            'train_auc_ovr_max': train_auc_max if isinstance(train_auc_max, (int, float)) else float('-inf'),
                            'test_auc_ovr_max': test_auc_max if isinstance(test_auc_max, (int, float)) else float('-inf'),
                        })
                    else:
                        row_data.update({
                            'test_specificity': test_specificity if isinstance(test_specificity, (int, float)) else float('-inf'),
                            'train_specificity': train_specificity if isinstance(train_specificity, (int, float)) else float('-inf'),
                            'train_npv': train_npv if isinstance(train_npv, (int, float)) else float('-inf'),
                            'test_npv': test_npv if isinstance(test_npv, (int, float)) else float('-inf'),
                            'decision_threshold': decision_threshold if isinstance(decision_threshold, (int, float)) else float('-inf'),
                            'threshold_rule': str(threshold_rule),
                        })
                    if both_test_and_external:
                        row_data.update({
                            'ext_acc': ext_acc if isinstance(ext_acc, (int, float)) else float('-inf'),
                            'ext_f1': ext_f1 if isinstance(ext_f1, (int, float)) else float('-inf'),
                            'ext_precision': ext_precision if isinstance(ext_precision, (int, float)) else float('-inf'),
                            'ext_recall': ext_recall if isinstance(ext_recall, (int, float)) else float('-inf'),
                            'ext_roc': ext_roc if isinstance(ext_roc, (int, float)) else float('-inf'),
                            'ext_log_loss': ext_log_loss if isinstance(ext_log_loss, (int, float)) else float('inf'),
                            'ext_mcc': ext_mcc if isinstance(ext_mcc, (int, float)) else float('-inf'),
                            'ext_kappa': ext_kappa if isinstance(ext_kappa, (int, float)) else float('-inf'),
                        })
                        if is_multiclass:
                            row_data.update({
                                'ext_auc_ovr_min': ext_auc_min if isinstance(ext_auc_min, (int, float)) else float('-inf'),
                                'ext_auc_ovr_max': ext_auc_max if isinstance(ext_auc_max, (int, float)) else float('-inf'),
                            })
                        else:
                            row_data.update({
                                'ext_specificity': ext_specificity if isinstance(ext_specificity, (int, float)) else float('-inf'),
                                'ext_npv': ext_npv if isinstance(ext_npv, (int, float)) else float('-inf'),
                            })

                    self.performance_data.append(row_data)
                    
                    # Create table items with proper data for sorting
                    table.setItem(i, 0, QTableWidgetItem(pipeline_id))
                    table.setItem(i, 1, QTableWidgetItem(model_display))
                    table.setItem(i, 2, QTableWidgetItem(feature_display))
                    table.setItem(i, 3, QTableWidgetItem(imputation_display))
                    table.setItem(i, 4, QTableWidgetItem(scaling_display))
                    if uses_cv_rank:
                        table.setItem(i, 5, QTableWidgetItem(self._format_metric(cv_score)))

                    # Populate all metrics in the table with sortable numeric values
                    table.setItem(i, 5 + cv_offset, QTableWidgetItem(self._format_metric(train_acc)))
                    table.setItem(i, 6 + cv_offset, QTableWidgetItem(self._format_metric(test_acc)))
                    table.setItem(i, 7 + cv_offset, QTableWidgetItem(self._format_metric(train_f1)))
                    table.setItem(i, 8 + cv_offset, QTableWidgetItem(self._format_metric(test_f1)))
                    table.setItem(i, 9 + cv_offset, QTableWidgetItem(self._format_metric(train_precision)))
                    table.setItem(i, 10 + cv_offset, QTableWidgetItem(self._format_metric(test_precision)))
                    table.setItem(i, 11 + cv_offset, QTableWidgetItem(self._format_metric(train_recall)))
                    table.setItem(i, 12 + cv_offset, QTableWidgetItem(self._format_metric(test_recall)))
                    table.setItem(i, 13 + cv_offset, QTableWidgetItem(self._format_metric(train_roc)))
                    table.setItem(i, 14 + cv_offset, QTableWidgetItem(self._format_metric(test_roc)))
                    table.setItem(i, 15 + cv_offset, QTableWidgetItem(self._format_metric(train_log_loss)))
                    table.setItem(i, 16 + cv_offset, QTableWidgetItem(self._format_metric(test_log_loss)))
                    table.setItem(i, 17 + cv_offset, QTableWidgetItem(self._format_metric(train_mcc)))
                    table.setItem(i, 18 + cv_offset, QTableWidgetItem(self._format_metric(test_mcc)))
                    table.setItem(i, 19 + cv_offset, QTableWidgetItem(self._format_metric(train_kappa)))
                    table.setItem(i, 20 + cv_offset, QTableWidgetItem(self._format_metric(test_kappa)))
                    if is_multiclass:
                        table.setItem(i, 21 + cv_offset, QTableWidgetItem(self._format_metric(train_auc_min)))
                        table.setItem(i, 22 + cv_offset, QTableWidgetItem(self._format_metric(test_auc_min)))
                        table.setItem(i, 23 + cv_offset, QTableWidgetItem(self._format_metric(train_auc_max)))
                        table.setItem(i, 24 + cv_offset, QTableWidgetItem(self._format_metric(test_auc_max)))
                        if both_test_and_external:
                            table.setItem(i, 25 + cv_offset, QTableWidgetItem(self._format_metric(ext_acc)))
                            table.setItem(i, 26 + cv_offset, QTableWidgetItem(self._format_metric(ext_f1)))
                            table.setItem(i, 27 + cv_offset, QTableWidgetItem(self._format_metric(ext_precision)))
                            table.setItem(i, 28 + cv_offset, QTableWidgetItem(self._format_metric(ext_recall)))
                            table.setItem(i, 29 + cv_offset, QTableWidgetItem(self._format_metric(ext_roc)))
                            table.setItem(i, 30 + cv_offset, QTableWidgetItem(self._format_metric(ext_log_loss)))
                            table.setItem(i, 31 + cv_offset, QTableWidgetItem(self._format_metric(ext_mcc)))
                            table.setItem(i, 32 + cv_offset, QTableWidgetItem(self._format_metric(ext_kappa)))
                            table.setItem(i, 33 + cv_offset, QTableWidgetItem(self._format_metric(ext_auc_min)))
                            table.setItem(i, 34 + cv_offset, QTableWidgetItem(self._format_metric(ext_auc_max)))
                    else:
                        table.setItem(i, 21 + cv_offset, QTableWidgetItem(self._format_metric(test_specificity)))
                        table.setItem(i, 22 + cv_offset, QTableWidgetItem(self._format_metric(train_specificity)))
                        table.setItem(i, 23 + cv_offset, QTableWidgetItem(self._format_metric(train_npv)))
                        table.setItem(i, 24 + cv_offset, QTableWidgetItem(self._format_metric(test_npv)))
                        table.setItem(i, 25 + cv_offset, QTableWidgetItem(self._format_metric(decision_threshold)))
                        table.setItem(i, 26 + cv_offset, QTableWidgetItem(str(threshold_rule)))
                        if both_test_and_external:
                            table.setItem(i, 27 + cv_offset, QTableWidgetItem(self._format_metric(ext_acc)))
                            table.setItem(i, 28 + cv_offset, QTableWidgetItem(self._format_metric(ext_f1)))
                            table.setItem(i, 29 + cv_offset, QTableWidgetItem(self._format_metric(ext_precision)))
                            table.setItem(i, 30 + cv_offset, QTableWidgetItem(self._format_metric(ext_recall)))
                            table.setItem(i, 31 + cv_offset, QTableWidgetItem(self._format_metric(ext_roc)))
                            table.setItem(i, 32 + cv_offset, QTableWidgetItem(self._format_metric(ext_log_loss)))
                            table.setItem(i, 33 + cv_offset, QTableWidgetItem(self._format_metric(ext_mcc)))
                            table.setItem(i, 34 + cv_offset, QTableWidgetItem(self._format_metric(ext_kappa)))
                            table.setItem(i, 35 + cv_offset, QTableWidgetItem(self._format_metric(ext_specificity)))
                            table.setItem(i, 36 + cv_offset, QTableWidgetItem(self._format_metric(ext_npv)))
                    table.setItem(i, 15 + len(extra_keys) + cv_offset + ext_offset, QTableWidgetItem(self._format_metric(run_time)))
        
        # Default sort: by CV score (descending) when available: the same
        # score used to pick each configuration's hyperparameters. Without CV
        # scores rows stay in run order (never sorted by Test/External).
        if uses_cv_rank and self.performance_data:
            sorted_data = sorted(
                self.performance_data,
                key=lambda row: row.get('cv_rank', (float('-inf'), float('-inf'))),
                reverse=True,
            )
            self._update_table_with_sorted_data(table, sorted_data)
            self._current_sort_column = 5
            self._current_sort_order = {5: 'desc'}
            self._update_header_sort_indicator(table, 5, 'desc')
        
        table.horizontalHeader().sectionClicked.connect(lambda logical_index: self._handle_table_sorting(table, logical_index))
        
        # Style the table with enhanced header styling for sorting
        table.setStyleSheet(
            performance_metrics_table_qss(dark=getattr(self, 'is_dark_mode', False))
        )
        
        # Enable alternating row colors and auto-resize
        table.setAlternatingRowColors(True)
        table.resizeColumnsToContents()
        
        layout.addWidget(table)
        return widget
    
    def _format_metric(self, value):
        """Format metric values for display"""
        try:
            from shared.results.results_format import format_metric_for_results_table
            return format_metric_for_results_table(value)
        except ImportError:
            if isinstance(value, (int, float)):
                return f'{round(float(value), 2):.2f}'
            return str(value)

    def _run_time_sort_value(self, value):
        if isinstance(value, (int, float)) and np.isfinite(value):
            return float(value)
        return float('inf')

    def _run_time_from_result_data(self, data):
        from shared.results.results_format import run_time_value_from_row
        return run_time_value_from_row(data)

    def _pipeline_results_are_multiclass(self, pipeline_results) -> bool:
        """True when loaded classification results are from a multi-class task."""
        for result in pipeline_results:
            if result.get('type') != 'csv':
                continue
            if self._is_multiclass_result_data(result.get('data') or {}):
                return True
        return False

    def _is_multiclass_result_data(self, data: dict) -> bool:
        problem_type = str(data.get('Problem Type', '') or '').strip().lower()
        if problem_type in ('multiclass', 'multi-class', 'multi class', 'multilabel', 'multi'):
            return True
        if problem_type == 'binary':
            return False
        if data.get('AUC OVR Train') is not None or data.get('AUC OVR Test') is not None:
            return True
        for suffix in ('Train', 'Test'):
            per_class_key = f'Precision per class {suffix}'
            if data.get(per_class_key) is not None:
                return True
        return False

    def is_multiclass_classification_task(self) -> bool:
        """True when the active classification task or loaded results are multi-class."""
        if getattr(self, 'current_mode', 'classification') != 'classification':
            return False
        if hasattr(self, 'task_type_combo'):
            task_text = self.task_type_combo.currentText() or ''
            if 'Multi-class classification' in task_text:
                return True
            if 'Binary classification' in task_text:
                return False
        if hasattr(self, 'results_gui'):
            try:
                pipeline_results = self.results_gui.load_pipeline_results(
                    show_csv=True, show_json=False,
                )
                if self._pipeline_results_are_multiclass(pipeline_results):
                    return True
            except Exception:
                pass
        df = getattr(self, 'df', None)
        label_col = self.get_selected_label_column()
        if df is not None and label_col and label_col in df.columns:
            try:
                return int(df[label_col].dropna().nunique()) > 2
            except (TypeError, ValueError):
                pass
        return False

    def _parse_list_metric(self, value):
        """Parse list-like metric values stored in Final_Results.csv."""
        if value is None:
            return None
        try:
            if isinstance(value, float) and np.isnan(value):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(value, (list, tuple)):
            return [float(x) for x in value]
        if isinstance(value, np.ndarray):
            return value.astype(float).tolist()
        if isinstance(value, str):
            text = value.strip()
            if not text or text.lower() in ('nan', 'none', ''):
                return None
            try:
                import ast
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple)):
                    return [float(x) for x in parsed]
            except (ValueError, SyntaxError):
                pass
        return None

    def _multiclass_auc_ovr_min_max(self, data: dict, suffix: str):
        """Return (min, max) per-class one-vs-rest AUC for train/test splits."""
        values = self._parse_list_metric(data.get(f'AUC OVR {suffix}'))
        if not values:
            return 'N/A', 'N/A'
        return min(values), max(values)

    def _classification_performance_extra_column_names(self):
        """Sort keys for classification summary columns after ROC-AUC."""
        base_extra = [
            'train_log_loss', 'test_log_loss',
            'train_mcc', 'test_mcc',
            'train_kappa', 'test_kappa',
        ]
        if getattr(self, '_performance_summary_multiclass', False):
            return base_extra + [
                'train_auc_ovr_min', 'test_auc_ovr_min',
                'train_auc_ovr_max', 'test_auc_ovr_max',
            ]
        return base_extra + [
            'test_specificity', 'train_specificity',
            'train_npv', 'test_npv',
            'decision_threshold', 'threshold_rule',
        ]
    
    def _handle_table_sorting(self, table, logical_index):
        """Handle table sorting when column headers are clicked"""
        try:
            current_order = getattr(self, '_current_sort_order', {})
            current_column = getattr(self, '_current_sort_column', None)
            
            # Determine new sort order
            if current_column == logical_index:
                # Same column clicked - reverse order
                new_order = 'desc' if current_order.get(logical_index, 'asc') == 'asc' else 'asc'
            else:
                # New column clicked - default to ascending
                new_order = 'asc'
            
            # Update sort tracking
            self._current_sort_column = logical_index
            if logical_index not in current_order:
                current_order[logical_index] = 'asc'
            current_order[logical_index] = new_order
            self._current_sort_order = current_order
            
            current_mode = getattr(self, 'current_mode', 'classification')
            cv_offset = getattr(self, '_performance_summary_cv_offset', 0)
            cv_cols = ['cv_score'] if cv_offset else []
            ext_offset = getattr(self, '_performance_summary_ext_offset', 0)
            is_multiclass = getattr(self, '_performance_summary_multiclass', False)

            # Get column name for sorting based on mode
            if current_mode == 'regression':
                ext_cols = (
                    ['ext_mae', 'ext_mse', 'ext_rmse', 'ext_r2', 'ext_mape'] if ext_offset else []
                )
                column_names = [
                    'pipeline_id', 'model', 'feature_selection', 'imputation', 'scaling',
                ] + cv_cols + [
                    'train_mae', 'test_mae', 'train_mse', 'test_mse', 'train_rmse',
                    'test_rmse', 'train_r2', 'test_r2', 'train_mape', 'test_mape',
                ] + ext_cols + ['run_time']
            elif current_mode == 'survival':
                ext_cols = ['harrell_ext', 'uno_ext', 'ibs_ext'] if ext_offset else []
                column_names = [
                    'pipeline_id', 'model', 'feature_selection', 'imputation', 'scaling',
                ] + cv_cols + [
                    'harrell_train', 'harrell_test', 'uno_train', 'uno_test',
                    'ibs_train', 'ibs_test',
                ] + ext_cols + ['best_params', 'run_time']
            elif current_mode == 'clustering':
                column_names = [
                    'pipeline_id', 'model', 'feature_selection', 'imputation', 'scaling',
                    'silhouette', 'calinski', 'davies_bouldin', 'n_clusters',
                    'min_cluster_size', 'max_cluster_size', 'noise_fraction',
                    'best_params', 'run_time',
                ]
            else:
                if ext_offset:
                    ext_cols = [
                        'ext_acc', 'ext_f1', 'ext_precision', 'ext_recall', 'ext_roc',
                        'ext_log_loss', 'ext_mcc', 'ext_kappa',
                    ] + (['ext_auc_ovr_min', 'ext_auc_ovr_max'] if is_multiclass else ['ext_specificity', 'ext_npv'])
                else:
                    ext_cols = []
                column_names = [
                    'pipeline_id', 'model', 'feature_selection', 'imputation', 'scaling',
                ] + cv_cols + [
                    'train_acc', 'test_acc', 'train_f1', 'test_f1', 'train_precision',
                    'test_precision', 'train_recall', 'test_recall', 'train_roc', 'test_roc',
                ] + self._classification_performance_extra_column_names() + ext_cols + ['run_time']
            
            if logical_index < len(column_names):
                sort_key = column_names[logical_index]
                
                # Sort the data
                if new_order == 'asc':
                    sorted_data = sorted(self.performance_data, key=lambda x: x[sort_key])
                else:
                    sorted_data = sorted(self.performance_data, key=lambda x: x[sort_key], reverse=True)
                
                self._update_table_with_sorted_data(table, sorted_data)
                
                self._update_header_sort_indicator(table, logical_index, new_order)
                
        except Exception as e:
            print(f"Error in table sorting: {e}")
    
    def _update_table_with_sorted_data(self, table, sorted_data):
        """Update table with sorted data"""
        try:
            # Temporarily disable sorting to prevent conflicts
            table.setSortingEnabled(False)
            
            current_mode = getattr(self, 'current_mode', 'classification')
            cv_offset = getattr(self, '_performance_summary_cv_offset', 0)
            ext_offset = getattr(self, '_performance_summary_ext_offset', 0)
            is_multiclass = getattr(self, '_performance_summary_multiclass', False)

            # Update table rows with sorted data
            for row, data in enumerate(sorted_data):
                # Update each column with sorted data
                table.setItem(row, 0, QTableWidgetItem(data['pipeline_id']))
                table.setItem(row, 1, QTableWidgetItem(data['model']))
                table.setItem(row, 2, QTableWidgetItem(data['feature_selection']))
                table.setItem(row, 3, QTableWidgetItem(data['imputation']))
                table.setItem(row, 4, QTableWidgetItem(data['scaling']))
                if cv_offset:
                    table.setItem(row, 5, QTableWidgetItem(self._format_metric(data.get('cv_score', 'N/A'))))

                # Update metrics with formatted values based on mode
                if current_mode == 'regression':
                    table.setItem(row, 5 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_mae', 'N/A'))))
                    table.setItem(row, 6 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_mae', 'N/A'))))
                    table.setItem(row, 7 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_mse', 'N/A'))))
                    table.setItem(row, 8 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_mse', 'N/A'))))
                    table.setItem(row, 9 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_rmse', 'N/A'))))
                    table.setItem(row, 10 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_rmse', 'N/A'))))
                    table.setItem(row, 11 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_r2', 'N/A'))))
                    table.setItem(row, 12 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_r2', 'N/A'))))
                    table.setItem(row, 13 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_mape', 'N/A'))))
                    table.setItem(row, 14 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_mape', 'N/A'))))
                    if ext_offset:
                        table.setItem(row, 15 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ext_mae', 'N/A'))))
                        table.setItem(row, 16 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ext_mse', 'N/A'))))
                        table.setItem(row, 17 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ext_rmse', 'N/A'))))
                        table.setItem(row, 18 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ext_r2', 'N/A'))))
                        table.setItem(row, 19 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ext_mape', 'N/A'))))
                    table.setItem(row, 15 + cv_offset + ext_offset, QTableWidgetItem(self._format_metric(data.get('run_time', 'N/A'))))
                elif current_mode == 'survival':
                    table.setItem(row, 5 + cv_offset, QTableWidgetItem(self._format_metric(data.get('harrell_train', 'N/A'))))
                    table.setItem(row, 6 + cv_offset, QTableWidgetItem(self._format_metric(data.get('harrell_test', 'N/A'))))
                    table.setItem(row, 7 + cv_offset, QTableWidgetItem(self._format_metric(data.get('uno_train', 'N/A'))))
                    table.setItem(row, 8 + cv_offset, QTableWidgetItem(self._format_metric(data.get('uno_test', 'N/A'))))
                    table.setItem(row, 9 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ibs_train', 'N/A'))))
                    table.setItem(row, 10 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ibs_test', 'N/A'))))
                    if ext_offset:
                        table.setItem(row, 11 + cv_offset, QTableWidgetItem(self._format_metric(data.get('harrell_ext', 'N/A'))))
                        table.setItem(row, 12 + cv_offset, QTableWidgetItem(self._format_metric(data.get('uno_ext', 'N/A'))))
                        table.setItem(row, 13 + cv_offset, QTableWidgetItem(self._format_metric(data.get('ibs_ext', 'N/A'))))
                    table.setItem(row, 11 + cv_offset + ext_offset, QTableWidgetItem(str(data.get('best_params', 'N/A'))))
                    table.setItem(row, 12 + cv_offset + ext_offset, QTableWidgetItem(self._format_metric(data.get('run_time', 'N/A'))))
                elif current_mode == 'clustering':
                    table.setItem(row, 5, QTableWidgetItem(self._format_metric(data.get('silhouette', 'N/A'))))
                    table.setItem(row, 6, QTableWidgetItem(self._format_metric(data.get('calinski', 'N/A'))))
                    table.setItem(row, 7, QTableWidgetItem(self._format_metric(data.get('davies_bouldin', 'N/A'))))
                    table.setItem(row, 8, QTableWidgetItem(self._format_metric(data.get('n_clusters', 'N/A'))))
                    table.setItem(row, 9, QTableWidgetItem(self._format_metric(data.get('min_cluster_size', 'N/A'))))
                    table.setItem(row, 10, QTableWidgetItem(self._format_metric(data.get('max_cluster_size', 'N/A'))))
                    table.setItem(row, 11, QTableWidgetItem(self._format_metric(data.get('noise_fraction', 'N/A'))))
                    table.setItem(row, 12, QTableWidgetItem(str(data.get('best_params', 'N/A'))))
                    table.setItem(row, 13, QTableWidgetItem(self._format_metric(data.get('run_time', 'N/A'))))
                else:
                    table.setItem(row, 5 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_acc', 'N/A'))))
                    table.setItem(row, 6 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_acc', 'N/A'))))
                    table.setItem(row, 7 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_f1', 'N/A'))))
                    table.setItem(row, 8 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_f1', 'N/A'))))
                    table.setItem(row, 9 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_precision', 'N/A'))))
                    table.setItem(row, 10 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_precision', 'N/A'))))
                    table.setItem(row, 11 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_recall', 'N/A'))))
                    table.setItem(row, 12 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_recall', 'N/A'))))
                    table.setItem(row, 13 + cv_offset, QTableWidgetItem(self._format_metric(data.get('train_roc', 'N/A'))))
                    table.setItem(row, 14 + cv_offset, QTableWidgetItem(self._format_metric(data.get('test_roc', 'N/A'))))
                    extra_keys = self._classification_performance_extra_column_names()
                    for idx, key in enumerate(extra_keys, start=15 + cv_offset):
                        table.setItem(
                            row, idx,
                            QTableWidgetItem(self._format_metric(data.get(key, 'N/A'))),
                        )
                    if ext_offset:
                        ext_start = 15 + cv_offset + len(extra_keys)
                        ext_keys = [
                            'ext_acc', 'ext_f1', 'ext_precision', 'ext_recall', 'ext_roc',
                            'ext_log_loss', 'ext_mcc', 'ext_kappa',
                        ] + (
                            ['ext_auc_ovr_min', 'ext_auc_ovr_max'] if is_multiclass
                            else ['ext_specificity', 'ext_npv']
                        )
                        for idx, key in enumerate(ext_keys, start=ext_start):
                            table.setItem(
                                row, idx,
                                QTableWidgetItem(self._format_metric(data.get(key, 'N/A'))),
                            )
                    table.setItem(
                        row,
                        15 + len(extra_keys) + cv_offset + ext_offset,
                        QTableWidgetItem(self._format_metric(data.get('run_time', 'N/A'))),
                    )
            
            # Re-enable sorting
            table.setSortingEnabled(True)
            
        except Exception as e:
            print(f"Error updating table with sorted data: {e}")
    
    def _update_header_sort_indicator(self, table, column_index, sort_order):
        """Update header to show current sort direction"""
        try:
            # Get all header sections
            header = table.horizontalHeader()
            
            # Reset all headers to default style
            for i in range(header.count()):
                header.setStyleSheet("""
                    QHeaderView::section {
                        background-color: #6c5ce7;
                        color: white;
                        padding: 10px;
                        border: none;
                        font-weight: bold;
                        cursor: pointer;
                    }
                    QHeaderView::section:hover {
                        background-color: #5f3dc4;
                    }
                    QHeaderView::section:pressed {
                        background-color: #4c2f9a;
                    }
                """)
            
            # Highlight the sorted column
            if sort_order == 'asc':
                # Ascending sort - add up arrow
                header.setStyleSheet(f"""
                    QHeaderView::section {{
                        background-color: #6c5ce7;
                        color: white;
                        padding: 10px;
                        border: none;
                        font-weight: bold;
                        cursor: pointer;
                    }}
                    QHeaderView::section:hover {{
                        background-color: #5f3dc4;
                    }}
                    QHeaderView::section:pressed {{
                        background-color: #4c2f9a;
                    }}
                    QHeaderView::section:nth-child({column_index + 1}) {{
                        background-color: #28a745;
                        color: white;
                    }}
                """)
            else:
                # Descending sort - add down arrow
                header.setStyleSheet(f"""
                    QHeaderView::section {{
                        background-color: #6c5ce7;
                        color: white;
                        padding: 10px;
                        border: none;
                        font-weight: bold;
                        cursor: pointer;
                    }}
                    QHeaderView::section:hover {{
                        background-color: #5f3dc4;
                    }}
                    QHeaderView::section:pressed {{
                        background-color: #4c2f9a;
                    }}
                    QHeaderView::section:nth-child({column_index + 1}) {{
                        background-color: #dc3545;
                        color: white;
                    }}
                """)
                
        except Exception as e:
            print(f"Error updating header sort indicator: {e}")
    
    def create_metric_comparison_charts_tab(self, pipeline_results):
        """Create the metric comparison charts tab with two separate boxes"""
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        
        # FIRST BOX: All Combinations Charts (existing functionality)
        all_charts_group = QGroupBox("📈 Charts for All Pipeline Combinations")
        all_charts_layout = QVBoxLayout(all_charts_group)
        
        # Create chart selection buttons for ALL combinations
        all_buttons_layout = QGridLayout()
        all_buttons_layout.setSpacing(5)
        all_buttons_layout.setContentsMargins(5, 5, 5, 5)
        
        # Chart buttons with different colors and icons
        all_chart_buttons = [
            ("📈 Accuracy Chart", "accuracy", "#28a745", "Compare Training vs Testing Accuracy across all pipelines"),
            ("🎯 ROC-AUC Chart", "roc_auc", "#6f42c1", "Compare Training vs Testing ROC-AUC scores"),
            ("📊 Testing Recall-Precision", "test_recall_precision", "#fd7e14", "Compare Testing Recall vs Precision (PPV) metrics"),
            ("📈 Training Recall-Precision", "train_recall_precision", "#20c997", "Compare Training Recall vs Precision (PPV) metrics"),
            ("🔍 Specificity Chart", "specificity", "#e83e8c", "Compare Training vs Testing Specificity scores"),
            ("🔥 Correlation Chart", "correlation", "#dc3545", "View correlation heatmap between different metrics")
        ]
        
        # Add buttons to grid layout (4 columns)
        for i, (text, chart_type, color, tooltip) in enumerate(all_chart_buttons):
            row = i // 4
            col = i % 4
            
            btn = QPushButton(text)
            btn.setFixedSize(180, 50)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {color};
                    color: white;
                    border: none;
                    border-radius: 10px;
                    font-size: 11px;
                    font-weight: bold;
                    padding: 10px;
                }}
                QPushButton:hover {{
                    background-color: {self._darken_color(color)};
                    transform: scale(1.05);
                }}
                QPushButton:pressed {{
                    background-color: {self._darken_color(color, 0.3)};
                }}
            """)
            btn.setToolTip(tooltip)
            btn.clicked.connect(lambda checked, ct=chart_type: self._show_chart_by_type(ct, pipeline_results))
            
            all_buttons_layout.addWidget(btn, row, col)
        
        all_charts_layout.addLayout(all_buttons_layout)
        layout.addWidget(all_charts_group)
        
        # SECOND BOX: Selected Combinations Comparison
        comparison_group = QGroupBox("🔍 Compare Selected Pipeline Combinations")
        comparison_layout = QVBoxLayout(comparison_group)
        
        # Instructions for comparison
        comparison_instructions = QLabel("Select specific pipeline combinations to compare (minimum 2 required):")
        comparison_instructions.setStyleSheet("""
            QLabel {
                font-size: 12px;
                color: #7f8c8d;
                margin-bottom: 5px;
            }
        """)
        comparison_layout.addWidget(comparison_instructions)
        
        # Combo box and add button layout
        combo_layout = QHBoxLayout()
        
        # Combo box for pipeline combinations
        self.pipeline_combo = QComboBox()
        self.pipeline_combo.setMinimumHeight(35)
        self.pipeline_combo.setStyleSheet("""
            QComboBox {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                padding: 5px;
                font-size: 11px;
                background-color: white;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid #7f8c8d;
                margin-right: 5px;
            }
        """)
        
        # Populate combo box with pipeline combinations
        self._populate_pipeline_combo(pipeline_results)
        
        # Add button
        add_btn = QPushButton("Add to list")
        add_btn.setFixedSize(160, 35)
        add_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
                color: #7f8c8d;
            }
        """)
        add_btn.clicked.connect(self._add_pipeline_to_comparison)
        
        combo_layout.addWidget(QLabel("Select Pipeline:"))
        combo_layout.addWidget(self.pipeline_combo)
        combo_layout.addWidget(add_btn)
        
        # Data type selection (Train/Test/Both)
        data_type_label = QLabel("Output Results to Compare:")
        data_type_label.setStyleSheet("""
            QLabel {
                font-size: 12px;
                font-weight: bold;
                color: #2c3e50;
            }
        """)
        
        self.data_type_combo = QComboBox()
        self.data_type_combo.addItems(["Both", "Train Only", "Test Only"])
        self.data_type_combo.setCurrentText("Both")
        self.data_type_combo.setFixedSize(150, 35)
        self.data_type_combo.setStyleSheet("""
            QComboBox {
                background-color: white;
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                padding: 5px;
                font-size: 11px;
                font-weight: bold;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid #7f8c8d;
                margin-right: 5px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #bdc3c7;
                selection-background-color: #3498db;
                selection-color: white;
            }
        """)
        self.data_type_combo.currentTextChanged.connect(self._on_data_type_changed)
        
        combo_layout.addWidget(data_type_label)
        combo_layout.addWidget(self.data_type_combo)
        combo_layout.addStretch()
        
        comparison_layout.addLayout(combo_layout)
        
        # Selected combinations list
        list_layout = QHBoxLayout()
        
        # List widget for selected combinations
        self.selected_combinations_list = QListWidget()
        self.selected_combinations_list.setMaximumHeight(70)
        self.selected_combinations_list.setStyleSheet("""
            QListWidget {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                background-color: white;
                font-size: 11px;
            }
            QListWidget::item {
                padding: 5px;
                border-bottom: 1px solid #ecf0f1;
            }
            QListWidget::item:selected {
                background-color: #3498db;
                color: white;
            }
        """)
        
        # Remove button
        remove_btn = QPushButton("Remove Selected")
        remove_btn.setFixedSize(140, 35)
        remove_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
                color: #7f8c8d;
            }
        """)
        remove_btn.clicked.connect(self._remove_pipeline_from_comparison)
        
        list_layout.addWidget(QLabel("Selected for Comparison:"))
        list_layout.addWidget(self.selected_combinations_list)
        list_layout.addWidget(remove_btn)
        
        comparison_layout.addLayout(list_layout)
        
        # Clear all button
        clear_all_btn = QPushButton("Clear All Selections")
        clear_all_btn.setFixedSize(150, 35)
        clear_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        clear_all_btn.clicked.connect(self._clear_all_selections)
        
        comparison_layout.addWidget(clear_all_btn)
        
        # Chart selection buttons for SELECTED combinations
        selected_buttons_layout = QGridLayout()
        selected_buttons_layout.setSpacing(10)
        selected_buttons_layout.setContentsMargins(10, 10, 10, 10)
        
        # Chart buttons with different colors and icons (initially disabled)
        selected_chart_buttons = [
            ("📈 Accuracy Chart", "accuracy_selected", "#28a745", "Compare Training vs Testing Accuracy for selected pipelines"),
            ("🎯 ROC-AUC Chart", "roc_auc_selected", "#6f42c1", "Compare Training vs Testing ROC-AUC for selected pipelines"),
            ("📊 Testing Recall-Precision", "test_recall_precision_selected", "#fd7e14", "Compare Testing Recall vs Precision (PPV) for selected pipelines"),
            ("📈 Training Recall-Precision", "train_recall_precision_selected", "#20c997", "Compare Training Recall vs Precision (PPV) for selected pipelines"),
            ("🔍 Specificity Chart", "specificity_selected", "#e83e8c", "Compare Training vs Testing Specificity for selected pipelines"),
            ("🔥 Correlation Chart", "correlation_selected", "#dc3545", "View correlation heatmap for selected pipelines")
        ]
        
        # Store chart buttons for enabling/disabling
        self.selected_chart_buttons = []
        
        # Add buttons to grid layout (4 columns)
        for i, (text, chart_type, color, tooltip) in enumerate(selected_chart_buttons):
            row = i // 4
            col = i % 4
            
            btn = QPushButton(text)
            btn.setFixedSize(180, 50)
            btn.setEnabled(False)  # Initially disabled
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {color};
                    color: white;
                    border: none;
                    border-radius: 10px;
                    font-size: 11px;
                    font-weight: bold;
                    padding: 10px;
                }}
                QPushButton:hover {{
                    background-color: {self._darken_color(color)};
                    transform: scale(1.05);
                }}
                QPushButton:pressed {{
                    background-color: {self._darken_color(color, 0.3)};
                }}
                QPushButton:disabled {{
                    background-color: #bdc3c7;
                    color: #7f8c8d;
                    border: 2px solid #bdc3c7;
                }}
            """)
            btn.setToolTip(tooltip)
            btn.clicked.connect(lambda checked, ct=chart_type: self._show_selected_chart_by_type(ct, pipeline_results))
            
            selected_buttons_layout.addWidget(btn, row, col)
            self.selected_chart_buttons.append(btn)
        
        comparison_layout.addLayout(selected_buttons_layout)
        layout.addWidget(comparison_group)
        
        # CONFUSION MATRIX: Selected Pipelines
        cm_group = QGroupBox("🧩 Confusion Matrices for Selected Pipelines")
        cm_layout = QVBoxLayout(cm_group)
        
        cm_top_layout = QHBoxLayout()
        cm_top_layout.setSpacing(8)
        
        # Combo for pipeline selection (confusion matrices)
        self.pipeline_combo_cm = QComboBox()
        self.pipeline_combo_cm.setMinimumHeight(32)
        self.pipeline_combo_cm.setStyleSheet("""
            QComboBox {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                padding: 5px;
                font-size: 11px;
                background-color: white;
            }
        """)
        # Populate
        self._populate_pipeline_combo(pipeline_results, target_combo=self.pipeline_combo_cm)
        
        cm_add_btn = QPushButton("Add to list")
        cm_add_btn.setFixedSize(140, 32)
        cm_add_btn.setStyleSheet("""
            QPushButton {
                background-color: #1abc9c;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #16a085;
            }
        """)
        cm_add_btn.clicked.connect(self._add_pipeline_to_cm)
        
        cm_top_layout.addWidget(QLabel("Select Pipeline:"))
        cm_top_layout.addWidget(self.pipeline_combo_cm)
        cm_top_layout.addWidget(cm_add_btn)
        
        # Reuse data_type_combo to choose Train/Test/Both
        cm_show_btn = QPushButton("Show Confusion Matrix")
        cm_show_btn.setFixedSize(200, 32)
        cm_show_btn.setStyleSheet("""
            QPushButton {
                background-color: #2980b9;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2c3e50;
            }
        """)
        cm_show_btn.clicked.connect(self._show_confusion_matrices)
        self.cm_show_btn = cm_show_btn
        
        cm_top_layout.addWidget(QLabel("Use Output Results to Compare for Train/Test selection"))
        cm_top_layout.addStretch()
        cm_top_layout.addWidget(cm_show_btn)
        cm_layout.addLayout(cm_top_layout)
        
        # Selected list and remove/clear
        cm_list_layout = QHBoxLayout()
        self.selected_cm_list = QListWidget()
        self.selected_cm_list.setMaximumHeight(70)
        self.selected_cm_list.setStyleSheet("""
            QListWidget {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                background-color: white;
                font-size: 11px;
            }
        """)
        cm_remove_btn = QPushButton("Remove Selected")
        cm_remove_btn.setFixedSize(140, 32)
        cm_remove_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
        """)
        cm_remove_btn.clicked.connect(self._remove_pipeline_from_cm)
        
        cm_list_layout.addWidget(QLabel("Selected for Confusion Matrix:"))
        cm_list_layout.addWidget(self.selected_cm_list)
        cm_list_layout.addWidget(cm_remove_btn)
        cm_layout.addLayout(cm_list_layout)
        
        cm_clear_btn = QPushButton("Clear All Selections")
        cm_clear_btn.setFixedSize(160, 32)
        cm_clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        cm_clear_btn.clicked.connect(self._clear_all_cm_selections)
        cm_layout.addWidget(cm_clear_btn)
        
        layout.addWidget(cm_group)
        
        # Initialize selected combinations list
        self.selected_combinations = []
        
        # Add stretch to push content to top
        layout.addStretch()
        
        return widget
    
    def _darken_color(self, color, factor=0.2):
        """Helper method to darken a hex color for hover effects"""
        try:
            # Remove # if present
            color = color.lstrip('#')
            
            # Convert to RGB
            r = int(color[0:2], 16)
            g = int(color[2:4], 16)
            b = int(color[4:6], 16)
            
            # Darken by factor
            r = max(0, int(r * (1 - factor)))
            g = max(0, int(g * (1 - factor)))
            b = max(0, int(b * (1 - factor)))
            
            # Convert back to hex
            return f"#{r:02x}{g:02x}{b:02x}"
        except:
            return color
    
    def _populate_pipeline_combo(self, pipeline_results=None, target_combo=None):
        """Populate the combo box with all available pipeline combinations."""
        try:
            combo = target_combo if target_combo is not None else getattr(self, 'pipeline_combo', None)
            if combo is None:
                return

            combo.clear()

            if pipeline_results is None:
                pipeline_results = self.results_gui.load_pipeline_results(
                    show_csv=True, show_json=False,
                )

            if not pipeline_results:
                combo.addItem("No results available - Upload results file first")
                combo.setEnabled(False)
                return

            combo.setEnabled(True)
            current_mode = getattr(self, 'current_mode', 'classification')
            seen = set()
            for result in pipeline_results:
                if result.get('type') != 'csv':
                    continue
                data = result.get('data') or {}
                stem = self._pipeline_stem_from_data(data, current_mode)
                if stem in seen:
                    continue
                seen.add(stem)
                combo.addItem(self._pipeline_display_id(data, current_mode), stem)

        except Exception as e:
            print(f"Error populating pipeline combo: {e}")
    
    def _add_pipeline_to_comparison(self):
        """Add selected pipeline to comparison list"""
        try:
            if not hasattr(self, 'pipeline_combo') or not hasattr(self, 'selected_combinations_list'):
                return

            if not self.pipeline_combo.isEnabled():
                return

            display = self.pipeline_combo.currentText()
            stem = self._combo_pipeline_stem(self.pipeline_combo)
            if not display or not stem or 'No results available' in display:
                return

            for i in range(self.selected_combinations_list.count()):
                if self._list_item_pipeline_stem(self.selected_combinations_list.item(i)) == stem:
                    return

            self.selected_combinations_list.addItem(self._make_pipeline_list_item(display, stem))
            self._sync_selected_combinations_from_list()
            self._update_selected_chart_buttons_state()

        except Exception as e:
            print(f"Error adding pipeline to comparison: {e}")
    
    def _remove_pipeline_from_comparison(self):
        """Remove selected pipeline from comparison list"""
        try:
            if not hasattr(self, 'selected_combinations_list'):
                return

            current_row = self.selected_combinations_list.currentRow()
            if current_row >= 0:
                self.selected_combinations_list.takeItem(current_row)
                self._sync_selected_combinations_from_list()
                self._update_selected_chart_buttons_state()

        except Exception as e:
            print(f"Error removing pipeline from comparison: {e}")
    
    def _clear_all_selections(self):
        """Clear all selected pipeline combinations"""
        try:
            if not hasattr(self, 'selected_combinations_list'):
                return

            self.selected_combinations_list.clear()
            self.selected_combinations = []
            self._update_selected_chart_buttons_state()

        except Exception as e:
            print(f"Error clearing all selections: {e}")
    
    def _add_column_to_removal_list(self):
        """Add selected column to removal list"""
        try:
            if not hasattr(self, 'column_combo') or not hasattr(self, 'selected_columns_list'):
                return
                
            selected_column = self.column_combo.currentText()
            if not selected_column or selected_column == "N/A":
                return
            
            if self.current_mode == 'survival':
                roles = self.get_survival_column_roles()
                if selected_column in (roles.duration_column, roles.event_column):
                    self.auto_save_status_label.setStyleSheet(
                        "color: #e74c3c; font-size: 12px; font-weight: bold;"
                    )
                    self.auto_save_status_label.setText(
                        f"Warning: Cannot remove survival column '{selected_column}'"
                    )
                    return
            else:
                label_column = self.get_selected_label_column()
                if label_column and selected_column == label_column:
                    self.auto_save_status_label.setStyleSheet(
                        "color: #e74c3c; font-size: 12px; font-weight: bold;"
                    )
                    self.auto_save_status_label.setText(
                        f"Warning: Cannot remove label/target column '{selected_column}'"
                    )
                    return

            # Check if already in list
            for i in range(self.selected_columns_list.count()):
                if self.selected_columns_list.item(i).text() == selected_column:
                    return  # Already exists
                    
            # Add to list
            self.selected_columns_list.addItem(selected_column)
            
            # Update selected columns list
            if not hasattr(self, 'selected_columns_to_remove'):
                self.selected_columns_to_remove = []
            self.selected_columns_to_remove.append(selected_column)
            
            # Trigger auto-save if both file and output directory are selected
            if hasattr(self, 'df') and self.df is not None:
                self.auto_save_dataframe()
                # Refresh the column combo box with updated columns
                self._refresh_column_combo_after_removal()
            
        except Exception as e:
            print(f"Error adding column to removal list: {e}")
    
    def _remove_column_from_removal_list(self):
        """Remove selected column from removal list"""
        try:
            if not hasattr(self, 'selected_columns_list'):
                return
                
            current_row = self.selected_columns_list.currentRow()
            if current_row >= 0:
                item = self.selected_columns_list.takeItem(current_row)
                if item:
                    column_name = item.text()
                    
                    if hasattr(self, 'selected_columns_to_remove') and column_name in self.selected_columns_to_remove:
                        self.selected_columns_to_remove.remove(column_name)
                    
                    # Trigger auto-save if both file and output directory are selected
                    if hasattr(self, 'df') and self.df is not None:
                        self.auto_save_dataframe()
                        # Refresh the column combo box with updated columns
                        self._refresh_column_combo_after_removal()
                    
        except Exception as e:
            print(f"Error removing column from removal list: {e}")
    
    def _remove_all_column_selections(self):
        """Remove all selected columns from the data file and clear the selection list"""
        try:
            if not hasattr(self, 'selected_columns_list'):
                return
            
            # Check if there are any columns selected for removal
            if hasattr(self, 'selected_columns_to_remove') and self.selected_columns_to_remove:
                # Apply column removal to the data file first
                if hasattr(self, 'df') and self.df is not None:
                    print(f"[DEBUG] Removing all selected columns: {self.selected_columns_to_remove}")
                    self.auto_save_dataframe()
                    # Refresh the column combo box with updated columns
                    self._refresh_column_combo_after_removal()
                
                # Clear the selection list after applying changes
                self.selected_columns_list.clear()
                self.selected_columns_to_remove = []
                
                # Update status message
                if hasattr(self, 'auto_save_status_label'):
                    self.auto_save_status_label.setStyleSheet("color: green; font-size: 12px; font-weight: bold;")
                    self.auto_save_status_label.setText("✓ All selected columns removed from data file")
            else:
                # No columns selected, just clear the list
                self.selected_columns_list.clear()
                if hasattr(self, 'auto_save_status_label'):
                    self.auto_save_status_label.setStyleSheet("color: #f39c12; font-size: 12px; font-weight: bold;")
                    self.auto_save_status_label.setText("No columns selected for removal")
            
        except Exception as e:
            print(f"Error removing all column selections: {e}")
            if hasattr(self, 'auto_save_status_label'):
                self.auto_save_status_label.setStyleSheet("color: red; font-size: 12px; font-weight: bold;")
                self.auto_save_status_label.setText(f"Error: {str(e)}")
    
    def _role_columns_for_mode(self) -> set:
        """Columns with a role in the current task (never offered for removal)."""
        mode = getattr(self, 'current_mode', None)
        if mode == 'survival':
            roles = self.get_survival_column_roles()
            cols = {roles.duration_column, roles.event_column}
        elif mode == 'clustering':
            cols = {self.get_clustering_ground_truth_column()}
        else:
            cols = {self.get_selected_label_column()}
        return {c for c in cols if c}

    def _removal_candidate_columns(self) -> list:
        """Loaded columns minus those already in the removal list and role columns."""
        if getattr(self, 'df', None) is None:
            return []
        roles = self._role_columns_for_mode()
        return [c for c in self.df.columns if c not in roles]

    def _refresh_column_combo_after_removal(self):
        """Refresh the column combo box after columns have been removed from the data"""
        try:
            if hasattr(self, 'df') and self.df is not None and hasattr(self, 'column_combo'):
                current_columns = self._removal_candidate_columns()
                self.column_combo.blockSignals(True)
                self.column_combo.clear()
                self.column_combo.addItems(current_columns)
                self.column_combo.setCurrentText("N/A")
                self.column_combo.blockSignals(False)
        except Exception as e:
            print(f"Error refreshing column combo box: {e}")

    def _on_role_column_changed(self, *_args):
        """A role column (label / duration / event / ground truth) can't stay in the removal list."""
        if getattr(self, '_restoring_mode_state', False) or not hasattr(self, 'column_combo'):
            return
        try:
            roles = self._role_columns_for_mode()
        except Exception:
            return
        pending = list(getattr(self, 'selected_columns_to_remove', []) or [])
        if roles & set(pending) and hasattr(self, 'selected_columns_list'):
            self.selected_columns_to_remove = [c for c in pending if c not in roles]
            for i in reversed(range(self.selected_columns_list.count())):
                if self.selected_columns_list.item(i).text() in roles:
                    self.selected_columns_list.takeItem(i)
            if getattr(self, 'df', None) is not None:
                self.auto_save_dataframe()
        self._refresh_column_combo_after_removal()
    
    def _update_selected_chart_buttons_state(self):
        """Enable/disable selected chart buttons based on selection count (minimum 2 required)"""
        try:
            if not hasattr(self, 'selected_chart_buttons'):
                return
                
            # Check if we have 2 or more selections
            has_enough_selections = False
            if hasattr(self, 'selected_combinations_list'):
                has_enough_selections = self.selected_combinations_list.count() >= 2
            
            # Enable/disable all selected chart buttons
            for btn in self.selected_chart_buttons:
                btn.setEnabled(has_enough_selections)
                
        except Exception as e:
            print(f"Error updating selected chart buttons state: {e}")
    
    def _on_data_type_changed(self):
        """Handle data type selection change"""
        try:
            # Update tooltips based on data type selection
            data_type = self.data_type_combo.currentText()
            
            if not hasattr(self, 'selected_chart_buttons'):
                return
                
            # Update tooltips for chart buttons based on data type
            tooltips = {
                "Both": [
                    "Compare Training vs Testing Accuracy for selected pipelines",
                    "Compare Training vs Testing ROC-AUC for selected pipelines",
                    "Compare Testing Recall vs Precision (PPV) for selected pipelines",
                    "Compare Training Recall vs Precision (PPV) for selected pipelines",
                    "Compare Training vs Testing Specificity for selected pipelines",
                    "View correlation heatmap for selected pipelines"
                ],
                "Train Only": [
                    "Compare Training Accuracy for selected pipelines",
                    "Compare Training ROC-AUC for selected pipelines",
                    "Compare Training Recall vs Precision (PPV) for selected pipelines",
                    "Compare Training Recall vs Precision (PPV) for selected pipelines",
                    "Compare Training Specificity for selected pipelines",
                    "View training correlation heatmap for selected pipelines"
                ],
                "Test Only": [
                    "Compare Testing Accuracy for selected pipelines",
                    "Compare Testing ROC-AUC for selected pipelines",
                    "Compare Testing Recall vs Precision (PPV) for selected pipelines",
                    "Compare Testing Recall vs Precision (PPV) for selected pipelines",
                    "Compare Testing Specificity for selected pipelines",
                    "View testing correlation heatmap for selected pipelines"
                ]
            }
            
            if data_type in tooltips:
                for i, btn in enumerate(self.selected_chart_buttons):
                    if i < len(tooltips[data_type]):
                        btn.setToolTip(tooltips[data_type][i])
                        
        except Exception as e:
            print(f"Error updating data type: {e}")
    
    def _filter_results_by_selection(self, pipeline_results):
        """Filter pipeline results based on selected combinations"""
        try:
            if not hasattr(self, 'selected_combinations') or not self.selected_combinations:
                return []

            filtered_results = []
            for result in pipeline_results:
                data = result.get('data') if result.get('type') == 'csv' else None
                if data is not None:
                    pipeline_id = self._pipeline_stem_from_data(data)
                else:
                    pipeline_id = result.get('pipeline_id', '') or result.get('combination', '')

                if self._pipeline_matches_selection(pipeline_id, data, self.selected_combinations):
                    filtered_results.append(result)

            return filtered_results

        except Exception as e:
            print(f"Error filtering results by selection: {e}")
            return []
    
    def _show_selected_chart_by_type(self, chart_type, pipeline_results):
        """Show chart based on the selected chart type for selected combinations only"""
        try:
            # Filter pipeline results based on selected combinations
            filtered_results = self._filter_results_by_selection(pipeline_results)
            
            if len(filtered_results) < 2:
                QMessageBox.warning(self, "Insufficient Data", "Please select at least 2 pipeline combinations for comparison.")
                return
            
            # Remove '_selected' suffix from chart_type for chart creation
            base_chart_type = chart_type.replace('_selected', '')
            
            # Create chart dialog with native window controls
            dialog = QDialog(self)
            dialog.setWindowTitle(f"Selected Combinations Chart - {base_chart_type.replace('_', ' ').title()} ({len(filtered_results)} combinations)")
            dialog.setModal(False)
            dialog.setMinimumSize(1000, 700)
            dialog.resize(1200, 800)
            
            # Enable native window controls (minimize, maximize, close)
            dialog.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
            
            layout = QVBoxLayout(dialog)
            layout.setSpacing(10)
            layout.setContentsMargins(10, 10, 10, 10)
            
            # Get data type selection
            data_type = self.data_type_combo.currentText() if hasattr(self, 'data_type_combo') else "Both"
            
            # Create the chart based on type with data type parameter
            if base_chart_type == 'accuracy':
                self.create_accuracy_comparison_chart(layout, filtered_results, data_type)
            elif base_chart_type == 'roc_auc':
                self.create_roc_auc_comparison_chart(layout, filtered_results, data_type)
            elif base_chart_type == 'test_recall_precision':
                self.create_test_recall_precision_chart(layout, filtered_results, data_type)
            elif base_chart_type == 'train_recall_precision':
                self.create_train_recall_precision_chart(layout, filtered_results, data_type)
            elif base_chart_type == 'specificity':
                self.create_specificity_comparison_chart(layout, filtered_results, data_type)
            elif base_chart_type == 'sensitivity':
                self.create_sensitivity_comparison_chart(layout, filtered_results, data_type)
            elif base_chart_type == 'correlation':
                self.create_metric_correlation_chart(layout, filtered_results, data_type)
            
            # Store the figure reference for export functionality
            self.current_chart_figure = None
            self.current_chart_title = f"Selected Combinations - {base_chart_type.replace('_', ' ').title()}"
            
            # Find the canvas widget to get the figure after chart creation
            for i in range(layout.count()):
                widget = layout.itemAt(i).widget()
                if widget and hasattr(widget, 'figure'):
                    self.current_chart_figure = widget.figure
                    break
            
            # Create a fixed button container widget to ensure buttons stay visible
            button_container = QWidget()
            button_container.setFixedHeight(70)  # Fixed height to ensure visibility
            button_container.setStyleSheet("""
                QWidget {
                    background-color: #f8f9fa;
                    border-top: 1px solid #dee2e6;
                    padding: 10px;
                }
            """)
            
            # Button layout with export functionality only
            button_layout = QHBoxLayout(button_container)
            button_layout.setSpacing(10)
            button_layout.setContentsMargins(10, 10, 10, 10)
            
            # Export/Save button
            export_btn = QPushButton("Export")
            export_btn.setFixedSize(140, 45)
            export_btn.setStyleSheet("""
                QPushButton {
                    background-color: #28a745;
                    color: white;
                    border: none;
                    border-radius: 6px;
                    font-size: 14px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #218838;
                }
            """)
            export_btn.clicked.connect(lambda: self._export_chart(base_chart_type))
            
            button_layout.addStretch()
            button_layout.addWidget(export_btn)
            
            layout.addWidget(button_container)
            
            dialog.show()
            
        except Exception as e:
            print(f"Error showing selected chart: {e}")
    
    def _show_chart_by_type(self, chart_type, pipeline_results):
        """Show chart based on the selected chart type"""
        try:
            # Create chart dialog with native window controls
            dialog = QDialog(self)
            dialog.setWindowTitle(f"Performance Chart - {chart_type.replace('_', ' ').title()}")
            dialog.setModal(False)
            dialog.setMinimumSize(1000, 700)
            dialog.resize(1200, 800)
            
            # Enable native window controls (minimize, maximize, close)
            dialog.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
            
            layout = QVBoxLayout(dialog)
            layout.setSpacing(10)
            layout.setContentsMargins(10, 10, 10, 10)
            
            # Title
            title_text = {
                'accuracy': '📈 Training vs Testing Accuracy Comparison',
                'roc_auc': '🎯 Training vs Testing ROC-AUC Comparison',
                'test_recall_precision': '📊 Testing Recall vs Precision Comparison',
                'train_recall_precision': '📈 Training Recall vs Precision Comparison',
                'specificity': '🔍 Training vs Testing Specificity Comparison',
                'sensitivity': '🎭 Training vs Testing Recall (Sensitivity) Comparison',
                'correlation': '🔥 Performance Metrics Correlation Analysis'
            }.get(chart_type, 'Performance Chart')
            
            
            # Create chart based on type
            if chart_type == 'accuracy':
                self.create_accuracy_comparison_chart(layout, pipeline_results)
            elif chart_type == 'roc_auc':
                self.create_roc_auc_comparison_chart(layout, pipeline_results)
            elif chart_type == 'test_recall_precision':
                self.create_test_recall_precision_chart(layout, pipeline_results)
            elif chart_type == 'train_recall_precision':
                self.create_train_recall_precision_chart(layout, pipeline_results)
            elif chart_type == 'specificity':
                self.create_specificity_comparison_chart(layout, pipeline_results)
            elif chart_type == 'sensitivity':
                self.create_sensitivity_comparison_chart(layout, pipeline_results)
            elif chart_type == 'correlation':
                self.create_metric_correlation_chart(layout, pipeline_results)
            
            # Store the figure reference for export functionality
            self.current_chart_figure = None
            self.current_chart_title = title_text
            
            # Find the canvas widget to get the figure after chart creation
            for i in range(layout.count()):
                widget = layout.itemAt(i).widget()
                if widget and hasattr(widget, 'figure'):
                    self.current_chart_figure = widget.figure
                    break
            
            # Create a fixed button container widget to ensure buttons stay visible
            button_container = QWidget()
            button_container.setFixedHeight(70)  # Fixed height to ensure visibility
            button_container.setStyleSheet("""
                QWidget {
                    background-color: #f8f9fa;
                    border-top: 1px solid #dee2e6;
                    padding: 10px;
                }
            """)
            
            # Button layout with export functionality only
            button_layout = QHBoxLayout(button_container)
            button_layout.setSpacing(10)
            button_layout.setContentsMargins(10, 10, 10, 10)
            
            # Export/Save button
            export_btn = QPushButton("Export")
            export_btn.setFixedSize(140, 45)
            export_btn.setStyleSheet("""
                QPushButton {
                    background-color: #28a745;
                    color: white;
                    border: none;
                    border-radius: 6px;
                    font-size: 14px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #218838;
                }
            """)
            export_btn.clicked.connect(lambda: self._export_chart(chart_type))
            
            button_layout.addStretch()
            button_layout.addWidget(export_btn)
            
            layout.addWidget(button_container)
            
            dialog.show()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error displaying chart: {str(e)}")
            print(f"Error in _show_chart_by_type: {e}")
    
    def _export_chart(self, chart_type):
        """Export the current chart as an image file"""
        try:
            if not self.current_chart_figure:
                QMessageBox.warning(self, "Warning", "No chart available to export. Please try opening the chart again.")
                return
            
            # Get file path from user
            file_path, _ = QFileDialog.getSaveFileName(
                self, 
                "Save Chart As", 
                f"{chart_type.replace('_', '_').title()}_Chart.png",
                "PNG Files (*.png);;JPEG Files (*.jpg);;PDF Files (*.pdf);;SVG Files (*.svg);;All Files (*)"
            )
            
            if file_path:
                # Determine file format from extension
                if file_path.lower().endswith('.png'):
                    format = 'png'
                    dpi = 300
                elif file_path.lower().endswith('.jpg') or file_path.lower().endswith('.jpeg'):
                    format = 'jpeg'
                    dpi = 300
                elif file_path.lower().endswith('.pdf'):
                    format = 'pdf'
                    dpi = 300
                elif file_path.lower().endswith('.svg'):
                    format = 'svg'
                    dpi = 300
                else:
                    format = 'png'
                    dpi = 300
                
                # Save the figure with high quality settings
                self.current_chart_figure.savefig(
                    file_path, 
                    format=format, 
                    dpi=dpi, 
                    bbox_inches='tight',
                    facecolor='white',
                    edgecolor='none',
                    pad_inches=0.1
                )
                
                QMessageBox.information(
                    self, 
                    "Export Successful", 
                    f"✅ Chart exported successfully!\n\n📁 File: {os.path.basename(file_path)}\n📂 Location: {os.path.dirname(file_path)}\n📊 Format: {format.upper()}\n🖼️ Resolution: {dpi} DPI"
                )
                
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"❌ Error exporting chart: {str(e)}\n\nPlease ensure you have write permissions to the selected location.")
            print(f"Error in _export_chart: {e}")
    

    
    def create_accuracy_comparison_chart(self, layout, pipeline_results, data_type="Both"):
        """Create accuracy comparison chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data
            pipeline_ids = []
            train_accuracies = []
            test_accuracies = []
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    pipeline_id = self._pipeline_display_id(data)
                    
                    train_acc = data.get('Accuracy Train')
                    test_acc = data.get('Accuracy Test')
                    
                    if isinstance(train_acc, (int, float)) and isinstance(test_acc, (int, float)):
                        pipeline_ids.append(pipeline_id)
                        train_accuracies.append(train_acc)
                        test_accuracies.append(test_acc)
            
            if not pipeline_ids:
                return
            
            # Create chart based on data type selection
            fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
            ax = fig.add_subplot(111)
            
            x = range(len(pipeline_ids))
            width = 0.3
            
            if data_type == "Both":
                bars1 = ax.bar([i - width/2 for i in x], train_accuracies, width, label='Train Accuracy', 
                              color='#17a2b8', alpha=0.5)
                bars2 = ax.bar([i + width/2 for i in x], test_accuracies, width, label='Test Accuracy', 
                              color='#28a745', alpha=0.5)
                
                ax.set_title('Training vs Testing Accuracy Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars1:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                
                for bar in bars2:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Train Only":
                bars = ax.bar(x, train_accuracies, width, label='Train Accuracy', 
                             color='#17a2b8', alpha=0.7)
                
                ax.set_title('Training Accuracy Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Test Only":
                bars = ax.bar(x, test_accuracies, width, label='Test Accuracy', 
                             color='#28a745', alpha=0.7)
                
                ax.set_title('Testing Accuracy Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            ax.set_xlabel('Pipeline Configuration')
            ax.set_ylabel('Accuracy Score')
            ax.set_xticks(x)
            self._set_pipeline_xticklabels(ax, pipeline_ids)
            ax.grid(False)
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(400)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating accuracy chart: {e}")
    
    def create_roc_auc_comparison_chart(self, layout, pipeline_results, data_type="Both"):
        """Create ROC-AUC comparison chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data
            pipeline_ids = []
            train_roc_aucs = []
            test_roc_aucs = []
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    pipeline_id = self._pipeline_display_id(data)
                    
                    train_roc = data.get('ROC-AUC Train')
                    test_roc = data.get('ROC-AUC Test')
                    
                    if isinstance(train_roc, (int, float)) and isinstance(test_roc, (int, float)):
                        pipeline_ids.append(pipeline_id)
                        train_roc_aucs.append(train_roc)
                        test_roc_aucs.append(test_roc)
            
            if not pipeline_ids:
                return
            
            # Create chart based on data type selection
            fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
            ax = fig.add_subplot(111)
            
            x = range(len(pipeline_ids))
            width = 0.3
            
            if data_type == "Both":
                bars1 = ax.bar([i - width/2 for i in x], train_roc_aucs, width, label='Train ROC-AUC', 
                              color='#6f42c1', alpha=0.5)
                bars2 = ax.bar([i + width/2 for i in x], test_roc_aucs, width, label='Test ROC-AUC', 
                              color='#e83e8c', alpha=0.5)
                
                ax.set_title('Training vs Testing ROC-AUC Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars1:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                
                for bar in bars2:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Train Only":
                bars = ax.bar(x, train_roc_aucs, width, label='Train ROC-AUC', 
                             color='#6f42c1', alpha=0.7)
                
                ax.set_title('Training ROC-AUC Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Test Only":
                bars = ax.bar(x, test_roc_aucs, width, label='Test ROC-AUC', 
                             color='#e83e8c', alpha=0.7)
                
                ax.set_title('Testing ROC-AUC Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            ax.set_xlabel('Pipeline Configuration')
            ax.set_ylabel('ROC-AUC Score')
            ax.set_xticks(x)
            self._set_pipeline_xticklabels(ax, pipeline_ids)
            ax.grid(False)
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(400)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating ROC-AUC chart: {e}")
    
    def create_precision_recall_comparison_chart(self, layout, pipeline_results, data_type="Both"):
        """Create precision-recall comparison chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data
            pipeline_ids = []
            train_precisions = []
            train_recalls = []
            test_precisions = []
            test_recalls = []
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    pipeline_id = self._pipeline_display_id(data)
                    
                    train_prec = data.get('Precision Train')
                    train_rec = data.get('Recall Train')
                    test_prec = data.get('Precision Test')
                    test_rec = data.get('Recall Test')
                    
                    if all(isinstance(val, (int, float)) for val in [train_prec, train_rec, test_prec, test_rec]):
                        pipeline_ids.append(pipeline_id)
                        train_precisions.append(train_prec)
                        train_recalls.append(train_rec)
                        test_precisions.append(test_prec)
                        test_recalls.append(test_rec)
            
            if not pipeline_ids:
                return
            
            # Create chart based on data type selection
            if data_type == "Both":
                fig = Figure(figsize=(12, 8), dpi=DISPLAY_PLOT_DPI)
                
                # Subplot 1: Training metrics
                ax1 = fig.add_subplot(2, 1, 1)
                x = range(len(pipeline_ids))
                width = 0.3
                
                bars1 = ax1.bar([i - width/2 for i in x], train_precisions, width, label='Train Precision (PPV)', 
                               color='#fd7e14', alpha=0.5)
                bars2 = ax1.bar([i + width/2 for i in x], train_recalls, width, label='Train Recall (Sensitivity)', 
                               color='#20c997', alpha=0.5)
                
                ax1.set_xlabel('Pipeline Configuration')
                ax1.set_ylabel('Score')
                ax1.set_title('Training Precision (PPV) vs Recall (Sensitivity) Comparison')
                ax1.set_xticks(x)
                self._set_pipeline_xticklabels(ax1, pipeline_ids)
                ax1.legend()
                ax1.grid(False)
                
                # Subplot 2: Testing metrics
                ax2 = fig.add_subplot(2, 1, 2)
                bars3 = ax2.bar([i - width/2 for i in x], test_precisions, width, label='Test Precision (PPV)', 
                               color='#fd7e14', alpha=0.5)
                bars4 = ax2.bar([i + width/2 for i in x], test_recalls, width, label='Test Recall (Sensitivity)', 
                               color='#20c997', alpha=0.5)
                
                ax2.set_xlabel('Pipeline Configuration')
                ax2.set_ylabel('Score')
                ax2.set_title('Testing Precision (PPV) vs Recall (Sensitivity) Comparison')
                ax2.set_xticks(x)
                self._set_pipeline_xticklabels(ax2, pipeline_ids)
                ax2.legend()
                ax2.grid(False)
                
            elif data_type == "Train Only":
                fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
                ax = fig.add_subplot(111)
                x = range(len(pipeline_ids))
                width = 0.3
                
                bars1 = ax.bar([i - width/2 for i in x], train_precisions, width, label='Train Precision (PPV)', 
                               color='#fd7e14', alpha=0.7)
                bars2 = ax.bar([i + width/2 for i in x], train_recalls, width, label='Train Recall (Sensitivity)', 
                               color='#20c997', alpha=0.7)
                
                ax.set_xlabel('Pipeline Configuration')
                ax.set_ylabel('Score')
                ax.set_title('Training Precision (PPV) vs Recall (Sensitivity) Comparison')
                ax.set_xticks(x)
                self._set_pipeline_xticklabels(ax, pipeline_ids)
                ax.legend()
                ax.grid(False)
                
            elif data_type == "Test Only":
                fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
                ax = fig.add_subplot(111)
                x = range(len(pipeline_ids))
                width = 0.3
                
                bars1 = ax.bar([i - width/2 for i in x], test_precisions, width, label='Test Precision (PPV)', 
                               color='#fd7e14', alpha=0.7)
                bars2 = ax.bar([i + width/2 for i in x], test_recalls, width, label='Test Recall (Sensitivity)', 
                               color='#20c997', alpha=0.7)
                
                ax.set_xlabel('Pipeline Configuration')
                ax.set_ylabel('Score')
                ax.set_title('Testing Precision (PPV) vs Recall (Sensitivity) Comparison')
                ax.set_xticks(x)
                self._set_pipeline_xticklabels(ax, pipeline_ids)
                ax.legend()
                ax.grid(False)
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(500)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating precision-recall chart: {e}")
    
    def create_metric_correlation_chart(self, layout, pipeline_results, data_type="Both"):
        """Create metric correlation heatmap chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data based on data type selection
            metrics_data = []
            
            # First, let's see what columns are actually available
            available_columns = set()
            for result in pipeline_results:
                if result['type'] == 'csv':
                    available_columns.update(result['data'].keys())
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    
                    # Collect metrics based on data type selection
                    metrics = {}
                    
                    # Define possible column name variations
                    column_mappings = {
                        'Accuracy Train': ['Accuracy Train', 'Train Accuracy', 'accuracy_train'],
                        'Accuracy Test': ['Accuracy Test', 'Test Accuracy', 'accuracy_test'],
                        'Balanced Accuracy Train': [
                            'Balanced Accuracy Train', 'Train Balanced Accuracy', 'balanced_accuracy_train',
                        ],
                        'Balanced Accuracy Test': [
                            'Balanced Accuracy Test', 'Test Balanced Accuracy', 'balanced_accuracy_test',
                        ],
                        'F1-score Train': ['F1-score Train', 'F1-score Train', 'f1_train', 'F1 Train'],
                        'F1-score Test': ['F1-score Test', 'F1-score Test', 'f1_test', 'F1 Test'],
                        'Precision Train': ['Precision Train', 'Train Precision', 'precision_train'],
                        'Precision Test': ['Precision Test', 'Test Precision', 'precision_test'],
                        'Recall Train': ['Recall Train', 'Train Recall', 'recall_train'],
                        'Recall Test': ['Recall Test', 'Test Recall', 'recall_test'],
                        'ROC-AUC Train': ['ROC-AUC Train', 'Train ROC-AUC', 'roc_auc_train', 'ROC_AUC Train'],
                        'ROC-AUC Test': ['ROC-AUC Test', 'Test ROC-AUC', 'roc_auc_test', 'ROC_AUC Test'],
                        'Log Loss Train': ['Log Loss Train', 'Train Log Loss', 'log_loss_train'],
                        'Log Loss Test': ['Log Loss Test', 'Test Log Loss', 'log_loss_test'],
                        'MCC Train': ['MCC Train', 'Train MCC', 'mcc_train'],
                        'MCC Test': ['MCC Test', 'Test MCC', 'mcc_test'],
                        "Cohen's Kappa Train": ["Cohen's Kappa Train", 'Train Cohen Kappa', 'cohen_kappa_train'],
                        "Cohen's Kappa Test": ["Cohen's Kappa Test", 'Test Cohen Kappa', 'cohen_kappa_test'],
                    }
                    
                    if data_type == "Both":
                        # Collect both train and test metrics
                        for key, possible_names in column_mappings.items():
                            value = None
                            for col_name in possible_names:
                                if col_name in data:
                                    value = data[col_name]
                                    break
                            
                            # Convert to float if possible, handle various data types
                            if value is not None:
                                try:
                                    if str(value).strip() != '' and str(value).lower() not in ['nan', 'none', 'null']:
                                        numeric_value = float(value)
                                        if not pd.isna(numeric_value) and numeric_value != float('inf') and numeric_value != float('-inf'):
                                            metrics[key] = numeric_value
                                except (ValueError, TypeError):
                                    continue
                    elif data_type == "Train Only":
                        # Collect only train metrics
                        train_keys = [
                            'Accuracy Train', 'Balanced Accuracy Train',
                            'F1-score Train', 'Precision Train', 'Recall Train', 'ROC-AUC Train',
                            'Log Loss Train', 'MCC Train', "Cohen's Kappa Train",
                        ]
                        for key in train_keys:
                            if key in column_mappings:
                                value = None
                                for col_name in column_mappings[key]:
                                    if col_name in data:
                                        value = data[col_name]
                                        break
                                
                                if value is not None:
                                    try:
                                        if str(value).strip() != '' and str(value).lower() not in ['nan', 'none', 'null']:
                                            numeric_value = float(value)
                                            if not pd.isna(numeric_value) and numeric_value != float('inf') and numeric_value != float('-inf'):
                                                metrics[key] = numeric_value
                                    except (ValueError, TypeError):
                                        continue
                    elif data_type == "Test Only":
                        # Collect only test metrics
                        test_keys = [
                            'Accuracy Test', 'Balanced Accuracy Test',
                            'F1-score Test', 'Precision Test', 'Recall Test', 'ROC-AUC Test',
                            'Log Loss Test', 'MCC Test', "Cohen's Kappa Test",
                        ]
                        for key in test_keys:
                            if key in column_mappings:
                                value = None
                                for col_name in column_mappings[key]:
                                    if col_name in data:
                                        value = data[col_name]
                                        break
                                
                                if value is not None:
                                    try:
                                        if str(value).strip() != '' and str(value).lower() not in ['nan', 'none', 'null']:
                                            numeric_value = float(value)
                                            if not pd.isna(numeric_value) and numeric_value != float('inf') and numeric_value != float('-inf'):
                                                metrics[key] = numeric_value
                                    except (ValueError, TypeError):
                                        continue
                    
                    if len(metrics) >= 3:  # Need at least 3 metrics for correlation
                        metrics_data.append(metrics)
            
            if len(metrics_data) < 2:
                return
            
            # Convert to DataFrame for correlation analysis
            df = pd.DataFrame(metrics_data)
            
            # Calculate correlation matrix
            try:
                correlation_matrix = df.corr()
            except Exception as e:
                print(f"Error calculating correlation matrix: {e}")
                return
            
            # Check if correlation matrix is valid
            if correlation_matrix.empty or correlation_matrix.isnull().all().all():
                print("No valid correlation data available")
                return
            
            # Create heatmap
            fig = Figure(figsize=(10, 8), dpi=DISPLAY_PLOT_DPI)
            ax = fig.add_subplot(111)
            
            im = ax.imshow(correlation_matrix, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
            
            # Add correlation values as text
            for i in range(len(correlation_matrix.columns)):
                for j in range(len(correlation_matrix.columns)):
                    corr_value = correlation_matrix.iloc[i, j]
                    if pd.isna(corr_value):
                        text = ax.text(j, i, 'N/A',
                                     ha="center", va="center", color="black", fontsize=10)
                    else:
                        text = ax.text(j, i, f'{corr_value:.2f}',
                                     ha="center", va="center", color="black", fontsize=10)
            
            # Set labels
            ax.set_xticks(range(len(correlation_matrix.columns)))
            ax.set_yticks(range(len(correlation_matrix.columns)))
            ax.set_xticklabels(correlation_matrix.columns, rotation=35, ha='right', fontsize=6)
            ax.set_yticklabels(correlation_matrix.columns)
            
            # Set title based on data type
            if data_type == "Both":
                ax.set_title('Performance Metrics Correlation Heatmap (Train vs Test)')
            elif data_type == "Train Only":
                ax.set_title('Training Performance Metrics Correlation Heatmap')
            elif data_type == "Test Only":
                ax.set_title('Testing Performance Metrics Correlation Heatmap')
            
            # Add colorbar
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label('Correlation Coefficient')
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(400)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating correlation chart: {e}")
    
    def create_test_recall_precision_chart(self, layout, pipeline_results, data_type="Both"):
        """Create testing recall vs precision comparison chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data
            pipeline_ids = []
            test_precisions = []
            test_recalls = []
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    pipeline_id = self._pipeline_display_id(data)
                    
                    test_prec = data.get('Precision Test')
                    test_rec = data.get('Recall Test')
                    
                    if isinstance(test_prec, (int, float)) and isinstance(test_rec, (int, float)):
                        pipeline_ids.append(pipeline_id)
                        test_precisions.append(test_prec)
                        test_recalls.append(test_rec)
            
            if not pipeline_ids:
                return
            
            # Create chart
            fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
            ax = fig.add_subplot(111)
            
            x = range(len(pipeline_ids))
            width = 0.35
            
            bars1 = ax.bar([i - width/2 for i in x], test_precisions, width, label='Test Precision (PPV)', 
                          color='#fd7e14', alpha=0.8)
            bars2 = ax.bar([i + width/2 for i in x], test_recalls, width, label='Test Recall (Sensitivity)', 
                          color='#20c997', alpha=0.8)
            
            ax.set_xlabel('Pipeline Configuration')
            ax.set_ylabel('Score')
            ax.set_title('Testing Recall (Sensitivity) vs Precision (PPV) Comparison')
            ax.set_xticks(x)
            self._set_pipeline_xticklabels(ax, pipeline_ids)
            ax.legend()
            ax.grid(False)
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            for bar in bars2:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(400)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating test recall-precision chart: {e}")
    
    def create_train_recall_precision_chart(self, layout, pipeline_results, data_type="Both"):
        """Create training recall vs precision comparison chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data
            pipeline_ids = []
            train_precisions = []
            train_recalls = []
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    pipeline_id = self._pipeline_display_id(data)
                    
                    train_prec = data.get('Precision Train')
                    train_rec = data.get('Recall Train')
                    
                    if isinstance(train_prec, (int, float)) and isinstance(train_rec, (int, float)):
                        pipeline_ids.append(pipeline_id)
                        train_precisions.append(train_prec)
                        train_recalls.append(train_rec)
            
            if not pipeline_ids:
                return
            
            # Create chart
            fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
            ax = fig.add_subplot(111)
            
            x = range(len(pipeline_ids))
            width = 0.35
            
            bars1 = ax.bar([i - width/2 for i in x], train_precisions, width, label='Train Precision (PPV)', 
                          color='#fd7e14', alpha=0.8)
            bars2 = ax.bar([i + width/2 for i in x], train_recalls, width, label='Train Recall (Sensitivity)', 
                          color='#20c997', alpha=0.8)
            
            ax.set_xlabel('Pipeline Configuration')
            ax.set_ylabel('Score')
            ax.set_title('Training Recall (Sensitivity) vs Precision (PPV) Comparison')
            ax.set_xticks(x)
            self._set_pipeline_xticklabels(ax, pipeline_ids)
            ax.legend()
            ax.grid(False)
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            for bar in bars2:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(400)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating train recall-precision chart: {e}")
    
    def create_specificity_comparison_chart(self, layout, pipeline_results, data_type="Both"):
        """Create specificity comparison chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data
            pipeline_ids = []
            train_specificities = []
            test_specificities = []
            has_multiclass = False
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    pipeline_id = self._pipeline_display_id(data)
                    
                    # Check if this is a multi-class problem
                    problem_type = data.get('Problem Type', 'binary')
                    if problem_type == 'multiclass':
                        has_multiclass = True
                        continue  # Skip multi-class results
                    
                    train_spec = data.get('Specificity Train', data.get('Specificity'))
                    test_spec = data.get('Specificity Test', data.get('Specificity'))
                    
                    if isinstance(train_spec, (int, float)) and isinstance(test_spec, (int, float)):
                        pipeline_ids.append(pipeline_id)
                        train_specificities.append(train_spec)
                        test_specificities.append(test_spec)
            
            # If no data and we detected multi-class, show informative message
            if not pipeline_ids and has_multiclass:
                fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
                ax = fig.add_subplot(111)
                ax.axis('off')
                message = "Specificity Chart\n\n"
                message += "Specificity is a binary classification metric.\n"
                message += "It is not available for multi-class problems.\n\n"
                message += "For multi-class problems, please use:\n"
                message += "- Per-class Precision/Recall metrics\n"
                message += "- Macro-averaged Precision/Recall\n"
                message += "- Confusion Matrix visualization"
                ax.text(0.5, 0.5, message, ha='center', va='center', 
                       transform=ax.transAxes, fontsize=12, 
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                canvas = FigureCanvas(fig)
                canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
                canvas.setMinimumHeight(400)
                layout.addWidget(canvas)
                return
            
            if not pipeline_ids:
                return
            
            # Create chart based on data type selection
            fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
            ax = fig.add_subplot(111)
            
            x = range(len(pipeline_ids))
            width = 0.35
            
            if data_type == "Both":
                bars1 = ax.bar([i - width/2 for i in x], train_specificities, width, label='Train Specificity', 
                              color='#e83e8c', alpha=0.8)
                bars2 = ax.bar([i + width/2 for i in x], test_specificities, width, label='Test Specificity', 
                              color='#fd7e14', alpha=0.8)
                
                ax.set_title('Training vs Testing Specificity Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars1:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                
                for bar in bars2:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Train Only":
                bars = ax.bar(x, train_specificities, width, label='Train Specificity', 
                             color='#e83e8c', alpha=0.8)
                
                ax.set_title('Training Specificity Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Test Only":
                bars = ax.bar(x, test_specificities, width, label='Test Specificity', 
                             color='#fd7e14', alpha=0.8)
                
                ax.set_title('Testing Specificity Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            ax.set_xlabel('Pipeline Configuration')
            ax.set_ylabel('Specificity Score')
            ax.set_xticks(x)
            self._set_pipeline_xticklabels(ax, pipeline_ids)
            ax.grid(False)
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(400)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating specificity chart: {e}")
    
    def create_sensitivity_comparison_chart(self, layout, pipeline_results, data_type="Both"):
        """Create sensitivity comparison chart"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            # Prepare data
            pipeline_ids = []
            train_sensitivities = []
            test_sensitivities = []
            
            for result in pipeline_results:
                if result['type'] == 'csv':
                    data = result['data']
                    pipeline_id = self._pipeline_display_id(data)
                    
                    train_sens = data.get('Recall Train', data.get('Sensitivity Train', data.get('Sensitivity')))
                    test_sens = data.get('Recall Test', data.get('Sensitivity Test', data.get('Sensitivity')))
                    
                    if isinstance(train_sens, (int, float)) and isinstance(test_sens, (int, float)):
                        pipeline_ids.append(pipeline_id)
                        train_sensitivities.append(train_sens)
                        test_sensitivities.append(test_sens)
            
            if not pipeline_ids:
                return
            
            # Create chart based on data type selection
            fig = Figure(figsize=(12, 6), dpi=DISPLAY_PLOT_DPI)
            ax = fig.add_subplot(111)
            
            x = range(len(pipeline_ids))
            width = 0.35
            
            if data_type == "Both":
                bars1 = ax.bar([i - width/2 for i in x], train_sensitivities, width, label='Train Recall (Sensitivity)', 
                              color='#17a2b8', alpha=0.8)
                bars2 = ax.bar([i + width/2 for i in x], test_sensitivities, width, label='Test Recall (Sensitivity)', 
                              color='#6f42c1', alpha=0.8)
                
                ax.set_title('Training vs Testing Recall (Sensitivity) Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars1:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                
                for bar in bars2:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Train Only":
                bars = ax.bar(x, train_sensitivities, width, label='Train Recall (Sensitivity)', 
                             color='#17a2b8', alpha=0.8)
                
                ax.set_title('Training Recall (Sensitivity) Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
                           
            elif data_type == "Test Only":
                bars = ax.bar(x, test_sensitivities, width, label='Test Recall (Sensitivity)', 
                             color='#6f42c1', alpha=0.8)
                
                ax.set_title('Testing Recall (Sensitivity) Comparison')
                ax.legend()
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=6)
            
            ax.set_xlabel('Pipeline Configuration')
            ax.set_ylabel('Recall (Sensitivity)')
            ax.set_xticks(x)
            self._set_pipeline_xticklabels(ax, pipeline_ids)
            ax.grid(False)
            
            fig.tight_layout()
            
            # Create canvas and add to layout
            canvas = FigureCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            canvas.setMinimumHeight(400)
            
            layout.addWidget(canvas)
            
        except Exception as e:
            print(f"Error creating sensitivity chart: {e}")

    def handle_resize_event(self, event):
        """Handle window resize events to ensure proper layout updates"""
        super().resizeEvent(event)
        # Force layout update to ensure proper sizing
        if hasattr(self, 'results_gui'):
            self.results_gui._refresh_results_scroll_area()
        elif hasattr(self, 'results_content'):
            self.results_content.updateGeometry()
        self.update_step_content()

    def create_visualization_widget(self):
        """Create the visualization analysis widget"""
        return self.visualization_gui.create_visualization_widget()

    def create_interpretability_widget(self):
        """Create the interpretability analysis widget"""
        # Delegate to InterpretabilityGUI module
        return self.interpretability_gui.create_interpretability_widget()

    def closeEvent(self, event):
        """Prompt to save unsaved Survival SurvSHAP values before exit."""
        gui = getattr(self, 'interpretability_gui', None)
        if gui is not None and not gui.confirm_close_survshap():
            event.ignore()
            return
        event.accept()


def _ensure_stdio_unicode_safe() -> None:
    """Avoid Windows cp1252 ``print()`` crashes on non-ASCII symbols (e.g. >=)."""
    for _stream_name in ("stdout", "stderr"):
        _stream = getattr(sys, _stream_name, None)
        if _stream is None or not hasattr(_stream, "write"):
            continue
        _enc = (getattr(_stream, "encoding", None) or "").lower().replace("-", "")
        if _enc and _enc not in ("utf8", "utf16", "utf32") and hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _configure_frozen_runtime() -> None:
    """PyInstaller windowed builds have no console; patch streams for tqdm/SHAP/joblib."""
    # Always harden stdio encoding (dev + frozen); Windows consoles are often cp1252.
    _ensure_stdio_unicode_safe()
    if not getattr(sys, "frozen", False):
        return
    import io

    os.environ.setdefault("TQDM_DISABLE", "1")
    if sys.stdout is None or not hasattr(sys.stdout, "write"):
        sys.stdout = io.StringIO()
    if sys.stderr is None or not hasattr(sys.stderr, "write"):
        sys.stderr = io.StringIO()
    try:
        from shared.app.app_paths import ensure_pycox_writable_data_dir, quadml_user_data_dir
        ensure_pycox_writable_data_dir()
        os.chdir(quadml_user_data_dir())
    except OSError:
        pass


def main():
    """Main function to run the GUI"""
    _configure_frozen_runtime()
    import multiprocessing
    if multiprocessing.current_process().name != "MainProcess":
        return

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    
    # Set application properties
    app.setApplicationName("QuadML")
    app.setApplicationVersion("1.0")

    # Platform default: always open in light mode
    dark = get_startup_dark_mode()
    apply_app_theme(app, dark=dark)
    brand_icon = _brand_window_icon()
    if not brand_icon.isNull():
        app.setWindowIcon(brand_icon)

    window = MLPipelineGUI()
    window.is_dark_mode = dark
    if hasattr(window, 'theme_btn'):
        window.theme_btn.setText(
            'Switch to Light Mode' if dark else 'Switch to Dark Mode'
        )
    window.show()
    
    # Start the event loop
    sys.exit(app.exec_())

if __name__ == "__main__":
    import multiprocessing

    # Stdlib multiprocessing workers (name=value argv); no-op on the main process.
    multiprocessing.freeze_support()
    if multiprocessing.current_process().name == "MainProcess":
        main()


