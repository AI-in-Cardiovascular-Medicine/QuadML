# -*- coding: utf-8 -*-
"""
PyQt5 Interpretability step: pick a pipeline, prepare an explainer, open plots.

Pipelines come from Final_Results (via interpretability_artifacts, plus an
optional external selected-features CSV from external_folder/<Model>/) or from
browsed .pkl and CSV files; each mode keeps its own loaded files. SHAP, Kernel
SHAP, LIME and SurvSHAP are prepared in InterpretabilityAnalysisThread and cached
as an Interpret session keyed by files, method and mode (not plot type);
PDP/ICE, permutation and Cox/AFT use the session on demand.

Plots open in a popup (style and hover from interpretability_plot_style,
optional PlotAnalyzer text, Export PNG/PDF/SVG). Survival methods and plots come
from survival_loader; user-facing text lives in interpretability_messages.
"""
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QGroupBox, QComboBox, QLineEdit, QScrollArea,
                             QTextEdit, QDialog, QSizePolicy, QMessageBox, QFileDialog,
                             QGridLayout, QProgressBar, QSpinBox, QSlider, QStackedWidget,
                             QFrame, QSplitter, QApplication, QCheckBox,
                             QRadioButton, QButtonGroup)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer, QObject, QEvent
from PyQt5.QtGui import QFont, QFontMetrics, QDesktopServices
from shared.app.mac_modifications import (
    detach_from_layout,
    park_widget,
    prepare_park_holder,
)
from shared.gui.gui_theme import (
    brand_chart_button_qss,
    brand_compact_button_qss,
    brand_export_plot_button_qss,
    brand_muted_button_qss,
    brand_primary_button_qss,
    create_info_button,
    create_matplotlib_figure,
    install_combo_popup_theme,
    matplotlib_canvas_stylesheet,
    matplotlib_theme_tokens,
    style_combo_popup_view,
    theme_tokens,
    is_dark_mode,
    DARK_TOKENS,
    LIGHT_TOKENS,
)
from shared.gui.gui_layout import (
    COMBO_FLOOR,
    CONTROL_ROW_HEIGHT,
    LABEL_FLOOR,
    SPIN_FLOOR,
    combo_content_width,
    configure_flex_button,
    configure_flex_chip,
    configure_flex_combo,
    configure_flex_label,
    configure_flex_progress_bar,
    configure_flex_spin,
    label_min_width,
)
from typing import Any, Dict, List, Optional, Tuple

import os
import sys

import pandas as pd
import numpy as np
from shared.interpretability.interpretability_plot_style import (
    DISPLAY_PLOT_DPI,
    FEATURE_NAME_FONT_SIZE,
    INTERPRETABILITY_EXPORT_DPI,
    INTERPRET_BAR_COLOR_PRESET_NAMES,
    INTERPRET_COLOR_PRESET_NAMES,
    INTERPRET_DEFAULT_BAR_COLOR_PRESET,
    INTERPRET_DEFAULT_COLOR_PRESET,
    INTERPRET_DEFAULT_FONT_SIZE,
    INTERPRET_FONT_SIZE_OPTIONS,
    INTERPRET_FORCE_TEXT_ROTATION_OPTIONS,
    INTERPRET_DEFAULT_FORCE_TEXT_ROTATION,
    apply_interpretability_figure_style,
    attach_interpretability_plot_hover,
    attach_shap_summary_hover,
    cleanup_interpretability_popup,
    close_export_source_figure,
    close_stale_matplotlib_figures,
    aggregate_force_plot_features,
    embed_figure_image_preserving_aspect,
    enforce_white_figure_background,
    finalize_interpretability_figure_background,
    FORCE_PLOT_CONTRIBUTION_THRESHOLD,
    FORCE_PLOT_MAX_DISPLAY,
    force_plot_canvas_scale,
    force_plot_figsize,
    force_text_rotation_label,
    parse_force_text_rotation,
    interpretability_display_figsize,
    resolve_interpretability_display_figure,
    save_interpretability_figure,
    shap_plot_title,
    shap_summary_plot_size,
    shap_beeswarm_colormap,
    interpret_bar_colors_from_preset,
    ice_partial_dependence_kwargs,
    style_lime_explanation_table,
    style_shap_figure,
)
from shared.interpretability.interpretability_artifacts import (
    INTERPRETABILITY_V1_GUI_MODES,
    build_interpret_session_entry,
    build_interpret_session_cache_key,
    interpret_plot_config_panel,
    is_valid_interpret_session_entry,
    method_requires_explainer_prepare,
    method_uses_session_on_demand,
    normalize_interpret_path,
    results_root_from_parent_gui,
    resolve_interpretability_artifacts_for_stem,
)
from shared.interpretability.interpretability_messages import (
    TITLE_EXPORT_FAILED,
    TITLE_EXPORT_SUCCESS,
    TITLE_LIBRARIES_MISSING,
    TITLE_MISSING_FILES,
    TITLE_NO_METHOD,
    TITLE_NO_PIPELINES,
    TITLE_PIPELINE_NOT_FOUND,
    TITLE_PREPARE_FAILED,
    TITLE_PLOT_DISPLAY_ERROR,
    TITLE_PLOT_ERROR,
    TITLE_SESSION_NOT_READY,
    interpretability_export_default_filename,
    interpretability_export_filters,
    interpretability_popup_title,
    INTERPRET_PIPELINE_NO_RESULTS_TEXT,
    msg_export_failed,
    msg_export_no_plot,
    msg_export_success,
    msg_export_widget_missing,
    msg_load_files_before_prepare,
    msg_missing_files_for_plot,
    msg_missing_pipeline_artifacts,
    msg_no_pipelines,
    msg_pipeline_not_found,
    msg_plot_data_unavailable,
    msg_prepare_failed,
    msg_session_not_ready,
)
from shared.interpretability.interpretability_pipeline import (
    classification_regression_pdp_ice_picker_names,
    is_survival_pipeline,
    resolve_pdp_ice_feature_against_matrix,
)
from shared.interpretability.interpretability_plot_analyzer import (
    analyze_interpretability_plot,
    extract_interpretability_analysis_context,
)
from shared.app.random_seed import SEED
from shared.results.abbreviations import (
    abbreviate,
    format_results_pipeline_header,
    prepare_pipeline_row_data,
    safe_pipeline_filename_stem,
)
from shared.app.survival_loader import (
    DataFrameModelWrapper,
    SurvivalExplainableModel,
    SurvivalHorizonEstimator,
    predict_survival_probability_at_time,
    horizon_label_days,
    encode_horizon_plot_id,
    select_interpret_plot_horizons,
    DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE,
    KaplanMeierInterpretabilityError,
    compute_survival_permutation_importance,
    detect_survival_model_name_from_pkl,
    ensure_survival_estimator_sklearn_fitted,
    generate_aft_acceleration_plot,
    generate_cox_coefficient_plot,
    generate_survival_lime_plot,
    generate_survshap_plot,
    get_interpretability_methods,
    get_plot_configs,
    get_interpretability_plot_groups,
    interpretability_plot_label,
    interpretability_methods_for_survival_model,
    survival_model_supports_survshap,
    survshap_missing_survival_function_message,
    SurvSHAPCancelled,
    apply_survshap_cache_to_interpret,
    build_survival_shap_explainer,
    combo_stem_from_pkl_path,
    ensure_survshap_npz_path,
    load_survshap_npz,
    persist_survshap_session_cache,
    resolve_survshap_results_root,
    save_survshap_npz,
    select_survshap_explain_rows,
    shutdown_survshap_loky_workers,
    survshap_archive_identity,
    survshap_archive_name_matches,
    survshap_archive_rows_match,
    survshap_cache_fingerprint,
    survshap_user_archive_filename,
    try_load_survshap_session_cache,
    is_heavy_survshap_kernel_model,
    resolve_survshap_n_train_samples,
    survshap_coalition_budget,
    survshap_method_description,
    is_descriptive_survival_model_name,
    is_kaplan_meier_interpretability_blocked,
    is_survival_interpretability_mode,
    prepare_survival_interpretability_session,
    run_prediction_smoke_test,
    select_estimator_for_interpretability,
)

try:
    from classification.classification_explanations import (
        get_classification_interpretability_method_explanations,
    )
    CLASSIFICATION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE = True
except ImportError:
    CLASSIFICATION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE = False

    def get_classification_interpretability_method_explanations() -> str:
        return ''
try:
    from regression.regression_explanations import (
        get_regression_interpretability_method_explanations,
    )
    REGRESSION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE = True
except ImportError:
    REGRESSION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE = False

    def get_regression_interpretability_method_explanations() -> str:
        return ''
try:
    from shared.app.survival_loader import (
        SURVIVAL_EXPLANATIONS_AVAILABLE,
        get_survival_interpretability_method_explanations,
    )
except ImportError:
    SURVIVAL_EXPLANATIONS_AVAILABLE = False

    def get_survival_interpretability_method_explanations() -> str:
        return ''

# Import matplotlib for charts (backend must be set before pyplot / QtAgg imports).
try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    import matplotlib.pyplot as plt
    plt.ioff()
    matplotlib.rcParams['interactive'] = False
    matplotlib.rcParams['figure.raise_window'] = False
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    matplotlib.rcParams.update({
        'figure.facecolor': '#FFFFFF',
        'axes.facecolor': '#FFFFFF',
        'savefig.facecolor': '#FFFFFF',
        'legend.facecolor': '#FFFFFF',
    })
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Import SHAP and interpretability modules
def _interpretability_import_error() -> Optional[str]:
    try:
        import shap  # noqa: F401
        from lime import lime_tabular  # noqa: F401
        from shared.interpretability.interpretability_session import (  # noqa: F401
            Interpret,
            DataLoader as InterpretDataLoader,
            InterpretabilitySchemaMismatchError,
            ModelHandler,
            compute_permutation_importance,
            lime_task_settings,
            permutation_importance_metric_label,
            regression_permutation_scorer_choices,
            resolve_classification_classes,
            default_shap_class_index,
        )
        return None
    except Exception as exc:
        return str(exc)


def interpretability_libraries_available() -> bool:
    return _interpretability_import_error() is None


def interpretability_libraries_error_message() -> str:
    detail = _interpretability_import_error()
    if detail is None:
        return ""
    if getattr(sys, "frozen", False):
        return (
            "Interpretability libraries could not be loaded in this QuadML build.\n\n"
            f"Details: {detail}\n\n"
            "Try rebuilding with the latest QuadML.spec, or run from source while we fix packaging."
        )
    return (
        "Required interpretability libraries are not installed. Please install with:\n"
        "pip install shap lime"
    )


# 2D PDP (brute) calls predict once per grid point on every row: sklearn's default
# 100x100 grid took over an hour for a Random Forest on 9,000 rows. Use a 30x30
# grid and average over a random row subsample (sklearn's ICE default size).
PDP_TWO_MAX_ROWS = 1000
PDP_TWO_GRID_RESOLUTION = 30


def pdp_row_subsample(X, max_rows: int = PDP_TWO_MAX_ROWS, seed: int = SEED):
    """Return ``X`` unchanged if it has at most ``max_rows`` rows, else a random subset."""
    n = len(X)
    if n <= max_rows:
        return X
    idx = np.sort(np.random.default_rng(seed).choice(n, size=max_rows, replace=False))
    return X.iloc[idx] if hasattr(X, 'iloc') else np.asarray(X)[idx]


_INTERPRETABILITY_IMPORT_ERROR = _interpretability_import_error()
SHAP_AVAILABLE = _INTERPRETABILITY_IMPORT_ERROR is None
if not SHAP_AVAILABLE:
    print(
        "Warning: interpretability libraries not available: "
        f"{_INTERPRETABILITY_IMPORT_ERROR}"
    )

if SHAP_AVAILABLE:
    import shap
    from shared.interpretability.interpretability_session import (
        Interpret,
        DataLoader as InterpretDataLoader,
        InterpretabilitySchemaMismatchError,
        ModelHandler,
        compute_permutation_importance,
        draw_shap_dependence_contribution,
        shap_dependence_color_context_value,
        SHAP_DEPENDENCE_COLOR_AUTO_LABEL,
        SHAP_DEPENDENCE_COLOR_NONE_LABEL,
        lime_task_settings,
        permutation_importance_metric_label,
        regression_permutation_scorer_choices,
        resolve_classification_classes,
        default_shap_class_index,
    )
else:
    SHAP_DEPENDENCE_COLOR_AUTO_LABEL = 'Auto (strongest interaction)'
    SHAP_DEPENDENCE_COLOR_NONE_LABEL = 'None (no colour)'

    def shap_dependence_color_context_value(color_feature=None):
        return 'auto'

    def regression_permutation_scorer_choices():
        return [('R²', 'r2')]

    def permutation_importance_metric_label(*, gui_mode=None, is_survival=False, scoring=None):
        if is_survival:
            return 'C-index'
        if gui_mode == 'regression':
            return 'R²'
        return ''


class PrepareExplainerCancelled(Exception):
    """Raised when the user stops Prepare Explainer."""


class InterpretabilityAnalysisThread(QThread):
    """Background thread for running interpretability analysis"""
    progress_updated = pyqtSignal(int)
    status_updated = pyqtSignal(str)
    plot_ready = pyqtSignal()  # Signal that plot data is ready
    prepare_ready = pyqtSignal()  # Signal that explainer session is ready (Prepare only)
    error_occurred = pyqtSignal(str)
    
    def __init__(
        self,
        plot_id,
        method,
        pkl_file,
        train_file,
        test_file,
        parent,
        *,
        prepare_only: bool = False,
        allow_schema_auto_align: bool = False,
        explain_split: str = 'test',
        external_file: str = '',
        survshap_use_all: bool = False,
        survshap_n_patients: int = 100,
        survshap_n_train_samples: int = 100,
        survshap_n_jobs: int = 10,
        shap_class_index: Optional[int] = None,
        survshap_archive_payload: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.plot_id = plot_id
        self.method = method
        self.pkl_file = pkl_file
        self.train_file = train_file
        self.test_file = test_file
        self.external_file = (external_file or '').strip()
        self.parent = parent
        self.prepare_only = prepare_only
        self.allow_schema_auto_align = bool(allow_schema_auto_align)
        self.survshap_use_all = bool(survshap_use_all)
        self.survshap_n_patients = int(survshap_n_patients) if survshap_n_patients else 100
        self.survshap_n_train_samples = (
            int(survshap_n_train_samples) if survshap_n_train_samples else 100
        )
        self.survshap_n_jobs = int(survshap_n_jobs) if survshap_n_jobs else 10
        self.shap_class_index = (
            int(shap_class_index) if shap_class_index is not None else None
        )
        self.survshap_archive_payload = survshap_archive_payload
        if SHAP_AVAILABLE:
            self.explain_split = Interpret.normalize_explain_split(explain_split)
        else:
            text = (explain_split or 'test').strip().lower()
            if text.startswith('train'):
                self.explain_split = 'train'
            elif text.startswith('external'):
                self.explain_split = 'external'
            else:
                self.explain_split = 'test'
        # Store results for access from main thread
        self.interpret_obj = None
        self.feature_names = None
        self._cancel_requested = False
        self.was_cancelled = False
        self._survshap_explainer = None

    def request_cancel(self) -> None:
        """Ask the worker to stop; for SurvSHAP also abort loky workers immediately."""
        self._cancel_requested = True
        self.requestInterruption()
        explainer = getattr(self, '_survshap_explainer', None)
        if explainer is not None:
            try:
                explainer.abort_parallel()
            except Exception:
                pass

    def _raise_if_cancelled(self) -> None:
        if self._cancel_requested or self.isInterruptionRequested():
            raise PrepareExplainerCancelled()

    def _survshap_cancel_check(self) -> bool:
        return bool(self._cancel_requested or self.isInterruptionRequested())

    @staticmethod
    def _survshap_explained_count(interpret) -> int:
        """Patient count from loaded SurvSHAP frames (never uses DataFrame truthiness)."""
        frame = getattr(interpret, 'survshap_X_explain', None)
        if frame is None:
            mats = getattr(interpret, 'survshap_matrices', None)
            if isinstance(mats, dict) and mats:
                first = next(iter(mats.values()), None)
                if first is not None:
                    try:
                        return int(len(first))
                    except Exception:
                        return 0
            return 0
        try:
            return int(len(frame))
        except Exception:
            return 0
    
    def run(self):
        """Run the interpretability analysis in the background"""
        try:
            self.status_updated.emit("Checking libraries...")
            self.progress_updated.emit(5)
            self._raise_if_cancelled()
            
            if not interpretability_libraries_available():
                self.error_occurred.emit(interpretability_libraries_error_message())
                return
            
            self.status_updated.emit("Validating files...")
            self.progress_updated.emit(10)
            self._raise_if_cancelled()
            
            # Validate files exist
            if not os.path.exists(self.pkl_file):
                self.error_occurred.emit(f"Model file not found:\n{self.pkl_file}")
                return
            if not os.path.exists(self.train_file):
                self.error_occurred.emit(f"Training features file not found:\n{self.train_file}")
                return
            test_path = (self.test_file or '').strip()
            has_test = bool(test_path) and os.path.exists(test_path)
            if test_path and not has_test:
                self.error_occurred.emit(f"Testing features file not found:\n{self.test_file}")
                return
            external_path = (self.external_file or '').strip()
            has_external = bool(external_path) and os.path.exists(external_path)
            if not has_test and not has_external:
                self.error_occurred.emit(
                    "Load a testing selected-features CSV, or an external selected-features CSV "
                    "when the model was trained on all data."
                )
                return
            
            self.status_updated.emit("Loading model...")
            self.progress_updated.emit(25)
            self._raise_if_cancelled()

            model_handler = ModelHandler(self.pkl_file)
            model = model_handler.load()
            self._raise_if_cancelled()

            blocked, km_message = is_kaplan_meier_interpretability_blocked(
                model=model,
                pkl_path=self.pkl_file,
                parent_gui=self.parent.parent,
            )
            if blocked:
                self.error_occurred.emit(km_message)
                return

            gui_mode = getattr(self.parent.parent, 'current_mode', None)
            survival_mode = is_survival_interpretability_mode(model, gui_mode)
            feature_columns = []

            if not survival_mode and is_survival_pipeline(model):
                self.error_occurred.emit(
                    'This .pkl is a survival model pipeline.\n\n'
                    'Switch to Survival mode in the GUI before running interpretability.'
                )
                return
            if survival_mode and not is_survival_pipeline(model):
                self.error_occurred.emit(
                    'This .pkl is not a survival pipeline.\n\n'
                    'Use Classification or Regression mode for this model.'
                )
                return

            if survival_mode:
                self.status_updated.emit("Loading survival data (duration/event columns)...")
                self.progress_updated.emit(35)
                self._raise_if_cancelled()

                duration_column = None
                event_column = None
                parent_gui = getattr(self.parent, 'parent', None)
                if parent_gui is not None and hasattr(parent_gui, 'get_survival_column_roles'):
                    try:
                        roles = parent_gui.get_survival_column_roles()
                        duration_column = getattr(roles, 'duration_column', None) or None
                        event_column = getattr(roles, 'event_column', None) or None
                    except Exception:
                        duration_column = None
                        event_column = None
                # Prefer horizons recorded on Final_Results for the selected pipeline,
                # then File Selection settings (shared resolve_interpret_eval_times).
                eval_times = None
                try:
                    if hasattr(self.parent, 'resolve_interpret_eval_times'):
                        eval_times = self.parent.resolve_interpret_eval_times()
                    elif hasattr(self.parent, 'eval_times_for_selected_interpret_pipeline'):
                        eval_times = self.parent.eval_times_for_selected_interpret_pipeline()
                        if eval_times is None and parent_gui is not None:
                            if hasattr(parent_gui, 'get_survival_eval_horizon_settings'):
                                settings = parent_gui.get_survival_eval_horizon_settings()
                                if settings.get('eval_horizon_mode') != 'auto':
                                    eval_times = settings.get('eval_times')
                except Exception:
                    eval_times = None

                try:
                    interpret, feature_columns = prepare_survival_interpretability_session(
                        self.pkl_file,
                        self.train_file,
                        self.test_file if has_test else None,
                        self.method,
                        duration_column=duration_column,
                        event_column=event_column,
                        eval_times=eval_times,
                        external_path=self.external_file or None,
                        allow_schema_auto_align=self.allow_schema_auto_align,
                    )
                except KaplanMeierInterpretabilityError as km_exc:
                    self.error_occurred.emit(str(km_exc))
                    return
                except InterpretabilitySchemaMismatchError as schema_exc:
                    self.error_occurred.emit(
                        str(schema_exc)
                        + "\n\nTo continue anyway, enable:\n"
                        "\"Allow auto-align columns when train/test schemas differ (unsafe)\" "
                        "in the file upload section."
                    )
                    return
                self._raise_if_cancelled()
                self.status_updated.emit(
                    f"Survival data ready: {len(feature_columns)} selected features for risk explanations"
                )
            else:
                preferred_target = None
                resolve = getattr(self.parent, '_preferred_interpret_target_column', None)
                if callable(resolve):
                    try:
                        preferred_target = resolve()
                    except Exception:
                        preferred_target = None
                data_loader = InterpretDataLoader(
                    self.train_file,
                    self.test_file,
                    external_path=self.external_file or None,
                    strict_schema_validation=True,
                    allow_schema_auto_align=self.allow_schema_auto_align,
                    preferred_target=preferred_target,
                )
                try:
                    data_loader.load()
                except InterpretabilitySchemaMismatchError as schema_exc:
                    hint = (
                        "\n\nTo continue anyway, enable:\n"
                        "\"Allow auto-align columns when train/test schemas differ (unsafe)\" "
                        "in the file upload section."
                    )
                    self.error_occurred.emit(str(schema_exc) + hint)
                    return
                self._raise_if_cancelled()

                self.status_updated.emit("Processing pipeline...")
                self.progress_updated.emit(35)

                from shared.interpretability.interpretability_pipeline import (
                    prepare_classification_interpretability_data,
                    prepare_interpretability_data,
                    prepare_regression_interpretability_data,
                    resolve_classification_pipeline,
                    resolve_regression_pipeline,
                )

                X_disp_tr = None
                X_disp_te = None
                X_disp_ext = None
                cls_pipe = (
                    resolve_classification_pipeline(model)
                    if gui_mode == 'classification' else None
                )
                reg_pipe = (
                    resolve_regression_pipeline(model)
                    if gui_mode == 'regression' else None
                )
                if cls_pipe is not None or reg_pipe is not None or hasattr(model, 'named_steps'):
                    self.status_updated.emit("Aligning features with fitted pipeline...")
                    if cls_pipe is not None:
                        (
                            X_pipe_tr, X_pipe_te, X_shap_tr, X_shap_te,
                            X_disp_tr, X_disp_te,
                        ) = prepare_classification_interpretability_data(
                            model,
                            data_loader.X_train,
                            data_loader.X_test,
                            pkl_path=self.pkl_file,
                            imputed_input=True,  # exported, already imputed tables
                        )
                    elif reg_pipe is not None:
                        (
                            X_pipe_tr, X_pipe_te, X_shap_tr, X_shap_te,
                            X_disp_tr, X_disp_te,
                        ) = prepare_regression_interpretability_data(
                            model,
                            data_loader.X_train,
                            data_loader.X_test,
                            pkl_path=self.pkl_file,
                            imputed_input=True,  # exported, already imputed tables
                        )
                    else:
                        X_pipe_tr, X_pipe_te, X_shap_tr, X_shap_te = prepare_interpretability_data(
                            model,
                            data_loader.X_train,
                            data_loader.X_test,
                            pkl_path=self.pkl_file,
                            imputed_input=True,  # exported, already imputed tables
                        )
                    data_loader.X_pipeline_train = X_pipe_tr
                    data_loader.X_pipeline_test = X_pipe_te
                    data_loader.X_train = X_shap_tr
                    data_loader.X_test = X_shap_te
                    if getattr(data_loader, 'X_external', None) is not None:
                        from shared.interpretability.interpretability_pipeline import (
                            align_pipeline_input,
                            load_pipeline_input_feature_names,
                            transform_classification_to_model_and_display_input,
                            transform_regression_to_model_and_display_input,
                            transform_to_model_input,
                        )
                        expected = load_pipeline_input_feature_names(
                            model, pkl_path=self.pkl_file,
                        )
                        scale_step = (
                            model.named_steps.get('scaling_method')
                            if hasattr(model, 'named_steps') else None
                        )
                        X_pipe_ext = align_pipeline_input(
                            data_loader.X_external, expected, scale_step=scale_step,
                        )
                        if cls_pipe is not None:
                            X_shap_ext, X_disp_ext = transform_classification_to_model_and_display_input(
                                cls_pipe, X_pipe_ext, pkl_path=self.pkl_file, imputed_input=True,
                            )
                        elif reg_pipe is not None:
                            X_shap_ext, X_disp_ext = transform_regression_to_model_and_display_input(
                                reg_pipe, X_pipe_ext, pkl_path=self.pkl_file, imputed_input=True,
                            )
                        else:
                            X_shap_ext = transform_to_model_input(
                                model, X_pipe_ext, pkl_path=self.pkl_file, imputed_input=True,
                            )
                        data_loader.X_pipeline_external = X_pipe_ext
                        data_loader.X_external = X_shap_ext
                    ready_msg = (
                        f"Ready: {X_pipe_tr.shape[1]} pipeline inputs, "
                        f"{X_shap_tr.shape[1]} features for SHAP"
                    )
                    if gui_mode == 'classification' and X_disp_tr is not None:
                        ready_msg += " (pre-scale display values loaded)"
                    elif gui_mode == 'regression' and X_disp_tr is not None:
                        ready_msg += " (pre-scale display values loaded)"
                    self.status_updated.emit(ready_msg)
                self._raise_if_cancelled()

                self.status_updated.emit("Testing model compatibility...")
                self.progress_updated.emit(50)

                try:
                    if getattr(data_loader, 'X_pipeline_test', None) is not None:
                        X_pred = data_loader.X_pipeline_test.iloc[:1]
                    elif getattr(data_loader, 'X_pipeline_external', None) is not None:
                        X_pred = data_loader.X_pipeline_external.iloc[:1]
                    elif getattr(data_loader, 'X_test', None) is not None:
                        X_pred = data_loader.X_test.iloc[:1]
                    elif getattr(data_loader, 'X_external', None) is not None:
                        X_pred = data_loader.X_external.iloc[:1]
                    elif getattr(data_loader, 'X_pipeline_train', None) is not None:
                        X_pred = data_loader.X_pipeline_train.iloc[:1]
                    else:
                        X_pred = data_loader.X_train.iloc[:1]
                    run_prediction_smoke_test(
                        model=model,
                        X_pred=X_pred,
                        pkl_path=self.pkl_file,
                    )
                except Exception as pred_error:
                    self.error_occurred.emit(
                        f"Model Prediction Error\n\nError: {str(pred_error)}\n\n"
                        "This usually means the model and data are incompatible.\n"
                        "Please ensure you're using the same data that was used to train the model."
                    )
                    return

                self._raise_if_cancelled()
                self.status_updated.emit("Preparing interpretability method...")
                self.progress_updated.emit(60)

                method_map = {
                    "SHAP": "shap",
                    "Kernel SHAP": "shap_kernel",
                    "LIME": "lime",
                }
                interpret_method = method_map.get(self.method, "shap")

                model_for_interpret = select_estimator_for_interpretability(model)
                feature_columns = (
                    list(data_loader.X_train.columns)
                    if hasattr(data_loader, 'X_train') and hasattr(data_loader.X_train, 'columns')
                    else []
                )
                wrapped_model = DataFrameModelWrapper(
                    model_for_interpret,
                    reference_columns=feature_columns,
                )

                interpret = Interpret(
                    wrapped_model,
                    data_loader.X_train,
                    data_loader.X_test,
                    data_loader.y_train,
                    data_loader.y_test,
                    method=interpret_method,
                )
                interpret.is_survival = False
                interpret.gui_mode = gui_mode
                interpret.pipeline_model = model
                interpret.X_pipeline_train = getattr(data_loader, 'X_pipeline_train', None)
                interpret.X_pipeline_test = getattr(data_loader, 'X_pipeline_test', None)
                interpret.X_external = getattr(data_loader, 'X_external', None)
                interpret.y_external = getattr(data_loader, 'y_external', None)
                interpret.X_pipeline_external = getattr(data_loader, 'X_pipeline_external', None)
                if gui_mode == 'classification':
                    interpret.shap_X_display_by_split = {}
                    if X_disp_tr is not None:
                        interpret.X_display_train = X_disp_tr
                        interpret.shap_X_display_by_split['train'] = X_disp_tr
                    if X_disp_te is not None:
                        interpret.X_display_test = X_disp_te
                        interpret.shap_X_display_by_split['test'] = X_disp_te
                    if X_disp_ext is not None:
                        interpret.X_display_external = X_disp_ext
                        interpret.shap_X_display_by_split['external'] = X_disp_ext
                elif gui_mode == 'regression':
                    interpret.shap_X_display_by_split = {}
                    if X_disp_tr is not None:
                        interpret.X_display_train = X_disp_tr
                        interpret.shap_X_display_by_split['train'] = X_disp_tr
                    if X_disp_te is not None:
                        interpret.X_display_test = X_disp_te
                        interpret.shap_X_display_by_split['test'] = X_disp_te
                    if X_disp_ext is not None:
                        interpret.X_display_external = X_disp_ext
                        interpret.shap_X_display_by_split['external'] = X_disp_ext
                if gui_mode == 'classification':
                    class_labels = resolve_classification_classes(
                        wrapped_model,
                        getattr(data_loader, 'y_train', None),
                        getattr(data_loader, 'y_test', None),
                    )
                    n_classes = len(class_labels) if class_labels else 2
                    if self.shap_class_index is not None:
                        idx = int(self.shap_class_index)
                        if class_labels and not (0 <= idx < len(class_labels)):
                            idx = default_shap_class_index(n_classes)
                        interpret.shap_class_index = idx
                    elif interpret.shap_class_index is None:
                        interpret.shap_class_index = default_shap_class_index(
                            n_classes,
                        )
            
            self._raise_if_cancelled()

            # Run explainer if needed
            if survival_mode and self.method == 'SurvSHAP':
                # Native SurvSHAP(t) computation (survival only).
                split_label = self.explain_split
                interpret.explain_split = self.explain_split
                duration_train = getattr(interpret, 'duration_train', None)
                event_train = getattr(interpret, 'event_train', None)
                if duration_train is None or event_train is None:
                    raise RuntimeError(
                        'SurvSHAP(t) requires training duration and event columns. '
                        'Re-load Survival files and Prepare Explainer again.',
                    )
                eval_times = getattr(interpret, 'eval_times', None)
                try:
                    n_eval = len(np.asarray(eval_times, dtype=float).ravel())
                except Exception:
                    n_eval = 0
                if n_eval < 1:
                    raise RuntimeError(
                        'SurvSHAP(t) needs at least one evaluation time. '
                        'Check Survival evaluation horizons and re-Prepare.',
                    )

                archive_payload = getattr(self, 'survshap_archive_payload', None)
                results_root = None
                fingerprint = None
                pipeline_stem = os.path.splitext(os.path.basename(self.pkl_file))[0]
                loaded_from_cache = False
                if archive_payload is not None:
                    # The row check is skipped when an archive is loaded before Prepare, so run it now.
                    try:
                        X_check = interpret._X_for_explain_split(self.explain_split)
                    except Exception:
                        X_check = None
                    rows_ok, reason = survshap_archive_rows_match(
                        archive_payload.get('feature_matrix'), X_check,
                    )
                    if not rows_ok:
                        raise RuntimeError(
                            'The loaded SurvSHAP(t) values were computed on different data '
                            f'than the current split ({reason}). Compute SurvSHAP(t) again '
                            'for this data.'
                        )
                    # Load saved matrices only; do not sample rows or run explain_all.
                    apply_survshap_cache_to_interpret(
                        interpret,
                        archive_payload,
                        explain_split=self.explain_split,
                        eval_times=eval_times,
                    )
                    try:
                        from survival_interpretability import _survshap_display_frame
                        if hasattr(interpret, 'survshap_X_display'):
                            delattr(interpret, 'survshap_X_display')
                        aligned_disp = _survshap_display_frame(interpret)
                        if aligned_disp is not None:
                            interpret.survshap_X_display = aligned_disp
                    except Exception:
                        pass
                    loaded_from_cache = True
                    n_cached = self._survshap_explained_count(interpret)
                    archive_name = os.path.basename(
                        str(archive_payload.get('cache_path') or 'archive.npz'),
                    )
                    self.status_updated.emit(
                        f'Loaded SurvSHAP(t) from archive '
                        f'({n_cached} patients; {archive_name})',
                    )
                    self.progress_updated.emit(85)
                else:
                    # Extra points for smoother SurvSHAP(t) curves. The original
                    # horizons stay in the grid, so per-horizon plots are unaffected;
                    # "mean over horizons" trapezoidally integrates over all of them.
                    from survival_interpretability import densify_survshap_eval_times
                    eval_times = densify_survshap_eval_times(
                        eval_times, duration_train=duration_train, event_train=event_train,
                    )
                    try:
                        X_survshap = interpret._X_for_explain_split(self.explain_split)
                    except Exception:
                        X_survshap = None
                    if X_survshap is None:
                        X_survshap = getattr(interpret, 'X_external', None)
                    if X_survshap is None:
                        X_survshap = getattr(interpret, 'X_test', None)
                    if X_survshap is None:
                        X_survshap = interpret.X_train
                    if X_survshap is None or len(X_survshap) == 0:
                        raise RuntimeError(
                            f'No rows available for SurvSHAP on the {split_label} split.',
                        )
                    model_name = (
                        getattr(interpret, 'survival_model_name', None)
                        or getattr(getattr(interpret, 'model', None), 'model_name', None)
                    )
                    if not survival_model_supports_survshap(model_name, getattr(interpret, 'model', None)):
                        raise RuntimeError(survshap_missing_survival_function_message(model_name))
                    X_explain = select_survshap_explain_rows(
                        X_survshap,
                        use_all=bool(self.survshap_use_all),
                        n_patients=int(self.survshap_n_patients),
                        random_state=SEED,
                    )
                    n_explain = int(len(X_explain))
                    n_full = int(len(X_survshap))
                    sample_note = (
                        f'all {n_explain}'
                        if self.survshap_use_all or n_explain >= n_full
                        else f'{n_explain} of {n_full} (sample)'
                    )

                    try:
                        parent_gui = getattr(self.parent, 'parent', None) if self.parent else None
                        gui_for_roots = self.parent
                        candidates = []
                        for src in (gui_for_roots, parent_gui):
                            if src is None:
                                continue
                            for attr in ('output_dir', '_last_completed_output_dir'):
                                val = getattr(src, attr, None)
                                if val:
                                    candidates.append(str(val))
                            try:
                                from shared.interpretability.interpretability_artifacts import results_root_from_parent_gui
                                rr = results_root_from_parent_gui(src)
                                if rr:
                                    candidates.append(str(rr))
                            except Exception:
                                pass
                        results_root = resolve_survshap_results_root(*candidates)
                        feature_names = (
                            list(X_explain.columns)
                            if hasattr(X_explain, 'columns')
                            else list(getattr(interpret.X_train, 'columns', []) or [])
                        )
                        n_train_fp = resolve_survshap_n_train_samples(
                            model_name,
                            int(self.survshap_n_train_samples),
                        )
                        fingerprint = survshap_cache_fingerprint(
                            pkl_path=self.pkl_file,
                            feature_names=feature_names,
                            eval_times=eval_times,
                            explain_split=self.explain_split,
                            use_all=bool(self.survshap_use_all),
                            n_patients=int(self.survshap_n_patients),
                            n_train_samples=int(n_train_fp),
                            random_state=SEED,
                            model_name=model_name,
                            calculation_method='shap_kernel',
                            shap_kernel_nsamples=survshap_coalition_budget(len(feature_names)),
                            X_explain=X_explain,
                        )
                        cache_data = try_load_survshap_session_cache(
                            results_root,
                            pipeline_stem,
                            self.explain_split,
                            fingerprint=fingerprint,
                        )
                        if cache_data is not None:
                            apply_survshap_cache_to_interpret(
                                interpret,
                                cache_data,
                                explain_split=self.explain_split,
                                eval_times=eval_times,
                            )
                            try:
                                from survival_interpretability import _survshap_display_frame
                                if hasattr(interpret, 'survshap_X_display'):
                                    delattr(interpret, 'survshap_X_display')
                                aligned_disp = _survshap_display_frame(interpret)
                                if aligned_disp is not None:
                                    interpret.survshap_X_display = aligned_disp
                            except Exception:
                                pass
                            loaded_from_cache = True
                            n_cached = self._survshap_explained_count(interpret)
                            cached_meta = cache_data.get('meta') or {}
                            cached_features = cache_data.get('feature_matrix')
                            interpret.survshap_method_text = survshap_method_description(
                                cached_features.shape[1] if cached_features is not None else len(feature_names),
                                cached_meta.get('n_train_samples_used') or n_train_fp,
                                n_cached,
                            )
                            self.status_updated.emit(
                                f'{interpret.survshap_method_text} Loaded from results cache '
                                f'({os.path.basename(cache_data.get("cache_path", ""))}).',
                            )
                            self.progress_updated.emit(85)
                    except Exception:
                        loaded_from_cache = False

                if not loaded_from_cache:
                    self.status_updated.emit(
                        f'Computing SurvSHAP(t) on {split_label} '
                        f'({sample_note} patients, background≤'
                        f'{int(self.survshap_n_train_samples)}, '
                        f'n_jobs={int(self.survshap_n_jobs)})…',
                    )
                    # Stay at or above the previous "Preparing..." mark (60).
                    self.progress_updated.emit(60)
                    self._raise_if_cancelled()

                    def _survshap_status(msg: str) -> None:
                        text = str(msg or '').strip()
                        if text:
                            self.status_updated.emit(text)

                    try:
                        native = build_survival_shap_explainer(
                            interpret.model,
                            interpret.X_train,
                            duration_train,
                            event_train,
                            eval_times,
                            n_train_samples=int(self.survshap_n_train_samples),
                            n_jobs=int(self.survshap_n_jobs),
                            random_state=SEED,
                        )
                    except ImportError as exc:
                        raise RuntimeError(
                            'SurvSHAP(t) requires the survshap package. '
                            f'Install survshap in the QuadML environment. ({exc})',
                        ) from exc

                    self._survshap_explainer = native
                    self._raise_if_cancelled()

                    _survshap_progress_peak = {'pct': 60}

                    def _survshap_progress(done: int, total: int) -> None:
                        if total <= 0:
                            return
                        # Map patient progress into the 60-85% prepare band.
                        frac = max(0.0, min(1.0, float(done) / float(total)))
                        pct = int(60 + frac * 25)
                        # Monotonic: ignore any out-of-order worker callbacks.
                        if pct < _survshap_progress_peak['pct']:
                            pct = _survshap_progress_peak['pct']
                        else:
                            _survshap_progress_peak['pct'] = pct
                        self.progress_updated.emit(pct)
                        self.status_updated.emit(
                            f'Computing SurvSHAP(t): {done}/{total}',
                        )

                    try:
                        native.explain_all(
                            X_explain,
                            estimate_time=True,
                            log_fn=_survshap_status,
                            cancel_check=self._survshap_cancel_check,
                            progress_callback=_survshap_progress,
                        )
                    except Exception as exc:
                        if isinstance(exc, SurvSHAPCancelled) or self._survshap_cancel_check():
                            raise PrepareExplainerCancelled() from exc
                        raise
                    finally:
                        self._survshap_explainer = None
                    self._raise_if_cancelled()
                    if native.shap_matrices is None or native.feature_matrix is None:
                        raise RuntimeError('SurvSHAP(t) Compute finished without matrices.')

                    cache_payload = {
                        'shap_matrices': native.shap_matrices,
                        'feature_matrix': native.feature_matrix,
                        'baseline_function': native.baseline_function,
                        'unscaled_feature_matrix': None,
                        'cache_path': None,
                        'fingerprint': fingerprint,
                    }
                    apply_survshap_cache_to_interpret(
                        interpret,
                        cache_payload,
                        explain_split=self.explain_split,
                        eval_times=eval_times,
                    )
                    # Prefer model-scale Explain-on rows for display alignment / plot data.
                    interpret.survshap_X_explain = X_explain
                    interpret.survshap_method_text = survshap_method_description(
                        native.feature_matrix.shape[1],
                        int(getattr(native, 'n_train_samples_used', 0) or 0),
                        n_explain,
                    )
                    try:
                        from survival_interpretability import _survshap_display_frame
                        if hasattr(interpret, 'survshap_X_display'):
                            delattr(interpret, 'survshap_X_display')
                        aligned_disp = _survshap_display_frame(interpret)
                        interpret.survshap_X_display = (
                            aligned_disp if aligned_disp is not None else X_explain
                        )
                    except Exception:
                        interpret.survshap_X_display = X_explain
                    interpret.survshap_n_train_samples_used = getattr(
                        native, 'n_train_samples_used', int(self.survshap_n_train_samples),
                    )
                    interpret.survshap_n_jobs_used = getattr(native, 'n_jobs', int(self.survshap_n_jobs))

                    saved_path = None
                    if results_root and fingerprint:
                        try:
                            saved_path = persist_survshap_session_cache(
                                results_root,
                                pipeline_stem,
                                self.explain_split,
                                shap_matrices=native.shap_matrices,
                                feature_matrix=native.feature_matrix,
                                baseline_function=native.baseline_function,
                                unscaled_feature_matrix=getattr(
                                    interpret, 'survshap_X_display', None,
                                ),
                                fingerprint=fingerprint,
                                extra_meta={
                                    'use_all': bool(self.survshap_use_all),
                                    'n_patients': int(self.survshap_n_patients),
                                    'n_explained': n_explain,
                                    'n_full_split': n_full,
                                    'n_train_samples_requested': int(
                                        self.survshap_n_train_samples,
                                    ),
                                    'n_train_samples_used': int(
                                        getattr(native, 'n_train_samples_used', 0) or 0,
                                    ),
                                    'n_jobs_requested': int(self.survshap_n_jobs),
                                    'n_jobs_used': int(getattr(native, 'n_jobs', 0) or 0),
                                    'model_name': model_name,
                                    'algorithm': 'survshap_native',
                                },
                            )
                            interpret.survshap_cache_path = saved_path
                            interpret.survshap_cache_fingerprint = fingerprint
                        except Exception as exc:
                            _survshap_status(
                                f'SurvSHAP(t) computed but cache save failed: {exc}',
                            )

                    if saved_path:
                        self.status_updated.emit(
                            f'{interpret.survshap_method_text} '
                            f'Saved {os.path.basename(saved_path)}.',
                        )
                    else:
                        self.status_updated.emit(interpret.survshap_method_text)
                    self.progress_updated.emit(85)
                else:
                    interpret.survshap_explain_split = self.explain_split
                    self._raise_if_cancelled()

                interpret.survshap_explain_split = self.explain_split
                interpret.survshap_compute_options = {
                    'use_all': bool(self.survshap_use_all),
                    'n_patients': int(self.survshap_n_patients),
                    'n_train_samples': int(self.survshap_n_train_samples),
                    'n_jobs': int(self.survshap_n_jobs),
                }
            elif self.method == 'LIME' and survival_mode:
                # Survival LIME explains risk score (regression), not class probabilities.
                # Plots run on demand in _generate_lime_plot, with no predict_proba pre-step.
                self.status_updated.emit(
                    'LIME ready — open a plot to explain predicted risk score locally',
                )
                self.progress_updated.emit(85)
            elif self.method in ('SHAP', 'Kernel SHAP', 'LIME'):
                split_label = self.explain_split
                if self.method in ('SHAP', 'Kernel SHAP'):
                    interpret.explain_split = self.explain_split
                    if survival_mode and self.method == 'Kernel SHAP':
                        self.status_updated.emit(
                            f'Computing Kernel SHAP on {split_label} '
                            f'(capped rows/nsamples for survival; this may take a while)...',
                        )
                    else:
                        self.status_updated.emit(
                            f"Running {self.method} explainer on {split_label} "
                            f"(this may take a while)...",
                        )
                else:
                    # LIME's prepare step only builds the explainer, so it is near-instant.
                    self.status_updated.emit(f"Preparing {self.method} explainer...")
                # SHAP/Kernel SHAP report real progress below; stay at 0 until then.
                self.progress_updated.emit(0 if self.method in ('SHAP', 'Kernel SHAP') else 70)

                # Mirrors shap's own per-row tqdm count (same as printed to terminal).
                def _shap_progress(done: int, total: int) -> None:
                    if total <= 0:
                        return
                    frac = max(0.0, min(1.0, float(done) / float(total)))
                    pct = min(99, int(round(frac * 100)))
                    self._last_shap_pct = pct
                    self.progress_updated.emit(pct)
                    self.status_updated.emit(
                        f'Running {self.method} on {split_label}: {done}/{total} samples',
                    )

                max_features = self.parent.feature_count_spin.value()
                progress_cb = _shap_progress if self.method in ('SHAP', 'Kernel SHAP') else None
                interpret.explainer(max_features=max_features, progress_callback=progress_cb)
                self._raise_if_cancelled()
                
                if self.method in ('SHAP', 'Kernel SHAP'):
                    algo = ''
                    if self.method == 'SHAP':
                        algo = getattr(interpret, 'shap_algorithm_label', '') or ''
                    done_verb = 'computed' if (
                        survival_mode and self.method == 'Kernel SHAP'
                    ) else 'explainer completed'
                    if algo:
                        self.status_updated.emit(
                            f'{self.method} {done_verb} ({split_label}; {algo})',
                        )
                    else:
                        self.status_updated.emit(
                            f'{self.method} {done_verb} ({split_label})',
                        )
                else:
                    self.status_updated.emit(f"{self.method} explainer completed")
                # Don't let the bar rewind below real progress already reached.
                self.progress_updated.emit(max(85, getattr(self, '_last_shap_pct', 0)))

            self._raise_if_cancelled()
            interpret.max_features = self.parent.feature_count_spin.value()

            self.interpret_obj = interpret
            self.feature_names = feature_columns or (
                list(interpret.X_train.columns) if hasattr(interpret.X_train, 'columns') else []
            )

            if self.prepare_only:
                self.status_updated.emit('Explainer session ready')
                self.progress_updated.emit(100)
                self.prepare_ready.emit()
                return

            self.status_updated.emit("Preparing plot data...")
            self.progress_updated.emit(max(90, getattr(self, '_last_shap_pct', 0)))
            
            self.status_updated.emit("Plot data ready!")
            self.progress_updated.emit(100)
            
            # Emit signal that data is ready (main thread will access self.interpret_obj)
            self.plot_ready.emit()

        except PrepareExplainerCancelled:
            self.was_cancelled = True
            self.status_updated.emit('Prepare stopped')
        except Exception as e:
            if self._cancel_requested or self.isInterruptionRequested():
                self.was_cancelled = True
                self.status_updated.emit('Prepare stopped')
                return
            import traceback
            error_msg = f"Error generating plot: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"
            self.error_occurred.emit(error_msg)


class _InterpretPlotViewportResizeFilter(QObject):
    """Re-fit interpretability plot when the scroll viewport is resized."""

    def __init__(self, gui: 'InterpretabilityGUI', plot_widget: QWidget):
        super().__init__(plot_widget)
        self._gui = gui
        self._plot_widget = plot_widget

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Resize and getattr(self._plot_widget, 'canvas', None) is not None:
            slider = getattr(self._plot_widget, 'zoom_slider', None)
            zoom_percent = slider.value() if slider is not None else 100
            self._gui._apply_interpretability_plot_zoom(self._plot_widget, zoom_percent)
        return False


class _CurrentPageStackedWidget(QStackedWidget):
    """QStackedWidget sized to its visible page, not its widest sibling page."""

    def sizeHint(self) -> QSize:
        current = self.currentWidget()
        return current.sizeHint() if current is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        current = self.currentWidget()
        return current.minimumSizeHint() if current is not None else super().minimumSizeHint()


class InterpretabilityGUI:
    """Class containing all interpretability-related GUI functions"""

    _FILE_UPLOAD_LABEL_WIDTH = 120
    _FILE_UPLOAD_ROW_HEIGHT = CONTROL_ROW_HEIGHT
    _FILE_UPLOAD_PATH_MIN_WIDTH = 80
    _FILE_UPLOAD_BTN_MIN_WIDTH = 80
    _FILE_UPLOAD_LAYOUT_SPACING = 6
    _FILE_UPLOAD_LAYOUT_MARGINS = (8, 4, 8, 4)  # left, top, right, bottom

    _INTERPRET_CONTROLS_ROW_SPACING = 8
    _INTERPRET_CONTROLS_GROUP_MARGINS = (6, 6, 6, 6)
    # SurvSHAP Survival-only: tighter group chrome so plot section gets vertical room.
    _SURVSHAP_CONTROLS_GROUP_MARGINS = (4, 2, 4, 2)
    _INTERPRET_CONTROL_HEIGHT = CONTROL_ROW_HEIGHT
    _INTERPRET_PREPARE_BTN_MIN_WIDTH = 120
    _INTERPRET_PREPARE_PROGRESS_FLOOR = 140
    _INTERPRET_PREPARE_PROGRESS_MAX_WIDTH = 160
    # SurvSHAP status strings ("Computing SurvSHAP(t): N/M").
    _SURVSHAP_PREPARE_PROGRESS_MAX_WIDTH = 150
    _SURVSHAP_PREPARE_PROGRESS_FLOOR = 100
    _SURVSHAP_PREPARE_STATUS_MIN_WIDTH = 280

    _PLOT_BUTTON_COLUMNS = 4
    _PLOT_BUTTON_SIZE = (168, 40)
    _PLOT_BUTTON_COMPACT_SIZE = (128, 36)
    _PLOT_BUTTON_COMPACT_MAX_WIDTH = 152
    _PLOT_SECTION_GRID_SPACING = 8
    _PLOT_SECTION_GRID_MARGINS = (6, 4, 6, 6)
    _PLOT_SECTIONS_LAYOUT_SPACING = 8
    _PLOT_BUTTONS_CONTAINER_MARGINS = (8, 6, 8, 6)
    
    def __init__(self, parent_gui):
        """
        Initialize InterpretabilityGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        # Cached explainer sessions: cache_key -> {interpret, feature_names}
        self._interpret_session_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        self._prepare_thread: Optional[InterpretabilityAnalysisThread] = None
        self._prepare_stopping = False
        self._prepare_just_stopped = False
        # Separate Interpretability state per pipeline task (classification / regression / survival)
        self._interpret_mode_files: Dict[str, Dict[str, Any]] = {
            mode: self._empty_interpret_mode_entry(mode)
            for mode in ('classification', 'regression', 'survival')
        }
        self._active_interpret_mode: Optional[str] = None
        self.interpretability_explanations_bar = None
        self.interpretability_explanations_label = None
        self.interpretability_explanations_btn = None
        self._interpret_test_sample_ids: Optional[List[str]] = None
        # 1-based Instance index per method (SHAP / Kernel SHAP / LIME / SurvSHAP).
        # Shared Local Explanations widgets are restored from this map on method switch.
        self._interpret_local_instance_by_method: Dict[str, int] = {}
        # SurvSHAP user archive (Save / Load .npz), survival only.
        self._survshap_values_dirty = False
        self._survshap_last_saved_path: Optional[str] = None
        self._survshap_last_save_dir: Optional[str] = None
        self._survshap_tracked_method = ''
        self._survshap_mismatch_status = ''

    @staticmethod
    def _empty_interpret_mode_entry(mode: str) -> Dict[str, Any]:
        """Fresh per-task snapshot (files, method, and light UI state)."""
        entry: Dict[str, Any] = {
            'pkl': '',
            'train': '',
            'test': '',
            'external': '',
            'method': '',
            'max_features': 20,
            'test_sample_ids': None,
            'allow_schema_align': False,
        }
        if mode == 'survival':
            entry['detected_model'] = None
        return entry

    def _refresh_interpretability_explanations_bar_for_mode(self) -> None:
        """Show interpretability-explanations help banner in classification, regression, or survival mode."""
        bar = self.interpretability_explanations_bar
        if bar is None:
            return
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        is_classification = current_mode == 'classification'
        is_regression = current_mode == 'regression'
        is_survival = current_mode == 'survival'
        bar.setVisible(
            (is_classification and CLASSIFICATION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE)
            or (is_regression and REGRESSION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE)
            or (is_survival and SURVIVAL_EXPLANATIONS_AVAILABLE)
        )
        if self.interpretability_explanations_label is not None:
            if is_survival:
                self.interpretability_explanations_label.setText(
                    'Need help understanding SurvSHAP, SurvivalLIME, Cox/AFT coefficients, '
                    'Cox coefficients, and other survival interpretability methods?',
                )
            elif is_regression:
                self.interpretability_explanations_label.setText(
                    'Need help understanding SHAP, Kernel SHAP, LIME, Permutation Importance, '
                    'PDP, ICE, and other regression interpretability methods?',
                )
            else:
                self.interpretability_explanations_label.setText(
                    'Need help understanding SHAP, Kernel SHAP, LIME, Permutation Importance, '
                    'PDP, ICE, and other interpretability methods?',
                )

    def show_interpretability_method_explanations(self) -> None:
        """Open method-explanations dialog for the active Interpretability mode."""
        current_mode = getattr(self.parent, 'current_mode', 'classification')
        if current_mode == 'regression':
            self.show_regression_interpretability_explanations()
        elif current_mode == 'survival':
            self.show_survival_interpretability_explanations()
        else:
            self.show_classification_interpretability_explanations()

    def show_classification_interpretability_explanations(self) -> None:
        """Open dialog explaining classification interpretability methods."""
        if not CLASSIFICATION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE:
            QMessageBox.information(
                self.parent,
                'Method Explanations',
                'Classification interpretability explanations are not available.',
            )
            return

        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Classification Interpretability — Method Explanations')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(get_classification_interpretability_method_explanations())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def show_regression_interpretability_explanations(self) -> None:
        """Open dialog explaining regression interpretability methods."""
        if not REGRESSION_INTERPRETABILITY_EXPLANATIONS_AVAILABLE:
            QMessageBox.information(
                self.parent,
                'Method Explanations',
                'Regression interpretability explanations are not available.',
            )
            return

        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Regression Interpretability — Method Explanations')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(get_regression_interpretability_method_explanations())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def show_survival_interpretability_explanations(self) -> None:
        """Open dialog explaining survival interpretability methods."""
        if not SURVIVAL_EXPLANATIONS_AVAILABLE:
            QMessageBox.information(
                self.parent,
                'Method Explanations',
                'Survival interpretability explanations are not available.',
            )
            return

        info_dialog = QDialog(self.parent)
        info_dialog.setWindowTitle('Survival Interpretability — Method Explanations')
        info_dialog.setModal(False)
        info_dialog.resize(720, 640)
        info_dialog.setMinimumSize(620, 480)

        layout = QVBoxLayout(info_dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setAlignment(Qt.AlignLeft)
        text_display.setFont(QFont('Arial', 9))
        text_display.setObjectName('InfoDialogText')
        text_display.setPlainText(get_survival_interpretability_method_explanations())
        layout.addWidget(text_display)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(info_dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)

        info_dialog.show()

    def _theme_tokens(self) -> dict:
        return DARK_TOKENS if is_dark_mode() else LIGHT_TOKENS

    def _file_field_label_style(self) -> str:
        t = self._theme_tokens()
        return (
            f'font-size: 9px; font-weight: bold; color: {t["label_text"]}; '
            f'border: 1px solid {t["input_border"]}; border-radius: 4px; '
            f'background: {t["input_bg"]};'
        )

    def _file_path_line_style(self) -> str:
        t = self._theme_tokens()
        return f"""
            QLineEdit {{
                border: 2px solid {t['input_border']};
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 10px;
                background-color: {t['input_bg']};
                color: {t['input_text']};
            }}
            QLineEdit:focus {{
                border-color: {t['accent']};
            }}
        """

    def _browse_button_style(self) -> str:
        t = self._theme_tokens()
        return f"""
            QPushButton {{
                border: 2px solid {t['accent']};
                border-radius: 4px;
                background-color: {t['secondary_btn_bg']};
                color: {t['accent']};
                font-weight: bold;
                font-size: 10px;
            }}
            QPushButton:hover {{
                background-color: {t['accent']};
                color: {t['btn_primary_text']};
            }}
        """

    def _clear_files_button_style(self) -> str:
        return """
            QPushButton {
                border: 2px solid #dc3545;
                border-radius: 4px;
                background-color: #dc3545;
                color: white;
                font-weight: bold;
                font-size: 10px;
            }
            QPushButton:hover {
                background-color: #c82333;
                border-color: #bd2130;
            }
            QPushButton:pressed {
                background-color: #bd2130;
            }
        """

    def _load_files_button_style(self) -> str:
        return brand_primary_button_qss(radius='4px', font_size='10px', padding='6px')

    def _info_banner_style(self) -> str:
        t = self._theme_tokens()
        return (
            f'font-size: 10pt; color: {t["info_banner_text"]}; padding: 8px; '
            f'background: {t["info_banner_bg"]}; border-radius: 6px; '
            f'border: 1px solid {t["info_banner_border"]};'
        )

    def _warning_banner_style(self) -> str:
        t = self._theme_tokens()
        return (
            f'font-size: 10pt; color: {t["warning_banner_text"]}; padding: 8px; '
            f'background: {t["warning_banner_bg"]}; border-radius: 6px; '
            f'border: 1px solid {t["warning_banner_border"]};'
        )

    def _error_banner_style(self) -> str:
        t = self._theme_tokens()
        return (
            f'font-size: 10pt; color: {t["error_banner_text"]}; padding: 10px; '
            f'background: {t["error_banner_bg"]}; border: 2px solid {t["error_banner_border"]}; '
            f'border-radius: 8px;'
        )

    def _success_hint_style(self) -> str:
        t = self._theme_tokens()
        return (
            f'font-size: 11px; font-weight: bold; color: {t["success_text"]}; '
            f'padding: 4px 2px; background: transparent;'
        )

    def _plot_buttons_scroll_style(self) -> str:
        return """
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """

    def _interpret_plot_config_combos(self) -> List[QComboBox]:
        combos: List[QComboBox] = []
        for attr in (
            'method_combo',
            'interpret_pipeline_combo',
            'interpret_explain_split_combo',
            'interpret_shap_class_combo',
            'interpret_lime_class_combo',
            'interpret_lime_split_combo',
            'interpret_survlime_split_combo',
            'interpret_perm_split_combo',
            'interpret_perm_scoring_combo',
            'interpret_pdp_feature_combo',
            'interpret_pdp_feature2_combo',
            'interpret_shap_dependence_feature_combo',
            'interpret_shap_dependence_color_combo',
        ):
            combo = getattr(self, attr, None)
            if combo is not None:
                combos.append(combo)
        return combos

    def _install_interpret_plot_config_combo_themes(self) -> None:
        for combo in self._interpret_plot_config_combos():
            install_combo_popup_theme(combo)

    def _apply_interpret_banner_themes(self) -> None:
        if hasattr(self, 'interpret_multiclass_banner'):
            self.interpret_multiclass_banner.setStyleSheet(self._warning_banner_style())
        if hasattr(self, 'survival_detected_model_label'):
            self.survival_detected_model_label.setStyleSheet(self._success_hint_style())
        if hasattr(self, 'survival_descriptive_warning'):
            self.survival_descriptive_warning.setStyleSheet(self._error_banner_style())

    def _refresh_plot_button_styles(self) -> None:
        method = self._current_interpret_method()
        if method and method != 'No methods available':
            self.update_plot_buttons(method)

    def refresh_theme_styles(self) -> None:
        """Re-apply theme-dependent styles across the Interpretability step."""
        self._install_interpret_plot_config_combo_themes()
        self._apply_file_upload_theme()
        self._apply_prepare_session_theme()
        self._apply_interpret_banner_themes()
        self._refresh_plot_button_styles()
        self._sync_prepare_explainer_ui()

    def _configure_interpret_pipeline_combo(self, combo: QComboBox) -> None:
        """Pipeline selector: expands with the window, low floor to avoid clutter."""
        configure_flex_combo(combo, height=self._FILE_UPLOAD_ROW_HEIGHT, floor=COMBO_FLOOR)
        combo.setMinimumContentsLength(12)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

    def _interpret_pipeline_stem_from_data(self, data) -> str:
        mode = self._current_gui_mode()
        if mode not in INTERPRETABILITY_V1_GUI_MODES:
            mode = 'classification'
        return safe_pipeline_filename_stem(prepare_pipeline_row_data(data), mode)

    def _interpret_pipeline_display_from_data(self, data) -> str:
        mode = self._current_gui_mode()
        if mode not in INTERPRETABILITY_V1_GUI_MODES:
            mode = 'classification'
        return format_results_pipeline_header(data, mode)

    @staticmethod
    def _interpret_combo_pipeline_stem(combo) -> str:
        if combo is None:
            return ''
        data = combo.currentData()
        if data is not None and str(data).strip():
            return str(data).strip()
        text = (combo.currentText() or '').strip()
        if ' (' in text:
            text = text.split(' (', 1)[0].strip()
        return text

    def _configure_file_upload_action_button(self, button: QPushButton) -> None:
        """Load / Browse / Clear buttons share the width without fixed sizes."""
        configure_flex_button(
            button,
            min_width=self._FILE_UPLOAD_BTN_MIN_WIDTH,
            height=self._FILE_UPLOAD_ROW_HEIGHT,
        )

    def _refresh_interpret_pipeline_picker(self) -> None:
        """Show pipeline picker for classification, regression, and survival."""
        visible = self._current_gui_mode() in INTERPRETABILITY_V1_GUI_MODES
        for widget in (
            getattr(self, 'interpret_select_label', None),
            getattr(self, 'interpret_pipeline_combo', None),
            getattr(self, 'interpret_load_files_btn', None),
        ):
            if widget is not None:
                widget.setVisible(visible)
        if visible:
            self._populate_interpret_pipeline_combo()

    def _populate_interpret_pipeline_combo(self, pipeline_results=None) -> None:
        """Fill pipeline combo from Final_Results.csv for current mode."""
        combo = getattr(self, 'interpret_pipeline_combo', None)
        if combo is None:
            return
        combo.clear()
        mode = self._current_gui_mode()
        if mode not in INTERPRETABILITY_V1_GUI_MODES:
            combo.setEnabled(False)
            return

        try:
            if pipeline_results is None:
                results_gui = getattr(self.parent, 'results_gui', None)
                if results_gui is None:
                    combo.addItem(INTERPRET_PIPELINE_NO_RESULTS_TEXT)
                    combo.setMinimumContentsLength(
                        min(len(INTERPRET_PIPELINE_NO_RESULTS_TEXT), 90),
                    )
                    combo.setEnabled(False)
                    return
                pipeline_results = results_gui.load_pipeline_results(
                    show_csv=True, show_json=False,
                )

            if not pipeline_results:
                combo.addItem(INTERPRET_PIPELINE_NO_RESULTS_TEXT)
                combo.setMinimumContentsLength(
                    min(len(INTERPRET_PIPELINE_NO_RESULTS_TEXT), 90),
                )
                combo.setEnabled(False)
                return

            combo.setEnabled(True)
            stems = set()
            for result in pipeline_results:
                if result.get('type') != 'csv':
                    continue
                data = result.get('data')
                if not data:
                    continue
                if mode == 'classification' and not data.get('Classifier'):
                    continue
                if mode == 'regression' and not data.get('Regressor'):
                    continue
                if mode == 'survival':
                    if not data.get('Survival Model'):
                        continue
                    if is_descriptive_survival_model_name(data.get('Survival Model')):
                        continue
                stem = self._interpret_pipeline_stem_from_data(data)
                if stem in stems:
                    continue
                stems.add(stem)
                combo.addItem(self._interpret_pipeline_display_from_data(data), stem)

            if stems:
                longest = max(len(stem) for stem in stems)
                combo.setMinimumContentsLength(min(max(longest, 28), 90))
        except Exception as exc:
            print(f'Error populating interpret pipeline combo: {exc}')
            combo.clear()
            combo.addItem('Error loading pipelines')
            combo.setEnabled(False)

    def _resolve_interpretability_artifacts(self, pipeline_stem: str):
        results_root = results_root_from_parent_gui(self.parent)
        if not results_root or not hasattr(self.parent, 'results_gui'):
            return None
        mode = self._current_gui_mode()
        if mode not in INTERPRETABILITY_V1_GUI_MODES:
            mode = 'classification'
        pipeline_results = self.parent.results_gui.load_pipeline_results(
            show_csv=True, show_json=False,
        )
        return resolve_interpretability_artifacts_for_stem(
            results_root, pipeline_stem, pipeline_results, mode=mode,
        )

    def eval_times_for_selected_interpret_pipeline(self):
        """Return run eval horizons (days) from Final_Results for the selected pipeline."""
        if self._current_gui_mode() != 'survival':
            return None
        combo = getattr(self, 'interpret_pipeline_combo', None)
        stem = self._interpret_combo_pipeline_stem(combo)
        if not stem or not hasattr(self.parent, 'results_gui'):
            return None
        try:
            from survival_interpretability import eval_times_from_results_row
        except ImportError:
            return None
        try:
            pipeline_results = self.parent.results_gui.load_pipeline_results(
                show_csv=True, show_json=False,
            )
        except Exception:
            return None
        for result in pipeline_results or []:
            if result.get('type') != 'csv':
                continue
            data = result.get('data') or {}
            if self._interpret_pipeline_stem_from_data(data) == stem:
                return eval_times_from_results_row(data)
        return None

    def resolve_interpret_eval_times(self, *, interpret=None, duration_train=None):
        """
        Resolve interpretability horizons (days) for the current survival session.

        Precedence: Final_Results row for the selected pipeline, then File Selection
        settings, then interpret.eval_times, then defaults (see survival_interpretability).
        """
        if self._current_gui_mode() != 'survival':
            return None
        try:
            from survival_interpretability import resolve_interpret_eval_times as _resolve
        except ImportError:
            return self.eval_times_for_selected_interpret_pipeline()

        results_times = None
        try:
            results_times = self.eval_times_for_selected_interpret_pipeline()
        except Exception:
            results_times = None

        horizon_settings = None
        main = self.parent
        if main is not None and hasattr(main, 'get_survival_eval_horizon_settings'):
            try:
                horizon_settings = main.get_survival_eval_horizon_settings()
            except Exception:
                horizon_settings = None

        return _resolve(
            results_eval_times=results_times,
            horizon_settings=horizon_settings,
            interpret=interpret,
            duration_train=duration_train,
            clip_to_followup=duration_train is not None or (
                interpret is not None and getattr(interpret, 'duration_train', None) is not None
            ),
        )

    def _apply_interpretability_artifacts(self, artifacts) -> bool:
        """Set path fields from resolved artifacts; return True when all files exist."""
        if artifacts is None:
            return False
        if not artifacts.is_complete:
            QMessageBox.warning(
                self.parent,
                TITLE_MISSING_FILES,
                msg_missing_pipeline_artifacts(
                    artifacts.pipeline_stem,
                    artifacts.missing_message(),
                ),
            )
            return False

        self.pkl_file_display.setText(artifacts.pkl_path or '')
        self.train_features_display.setText(artifacts.train_csv_path or '')
        self.test_features_display.setText(artifacts.test_csv_path or '')
        if hasattr(self, 'external_features_display'):
            self.external_features_display.setText(artifacts.external_csv_path or '')
        self._sync_interpret_files_to_mode_state()
        self._refresh_interpret_split_combos()
        if self._current_gui_mode() == 'survival' and artifacts.pkl_path:
            self._on_survival_pkl_selected(artifacts.pkl_path, show_dialog=False)
        self._populate_interpret_feature_combos()
        self._refresh_class_label_combos()
        method = self._current_interpret_method()
        if method and method != 'No methods available':
            self.update_plot_buttons(method)
        self._sync_prepare_explainer_ui()
        return True

    def _load_interpret_pipeline_from_combo(self) -> None:
        combo = getattr(self, 'interpret_pipeline_combo', None)
        if combo is None:
            return

        if not combo.isEnabled():
            QMessageBox.warning(
                self.parent,
                TITLE_NO_PIPELINES,
                msg_no_pipelines(),
            )
            self._populate_interpret_pipeline_combo()
            return

        pipeline_stem = self._interpret_combo_pipeline_stem(combo)
        current_text = (combo.currentText() or '').strip()
        if (
            not pipeline_stem
            or current_text == INTERPRET_PIPELINE_NO_RESULTS_TEXT
            or current_text.startswith('Error loading')
        ):
            QMessageBox.warning(
                self.parent, 'No Selection', 'Please select a pipeline from the dropdown.',
            )
            return

        if not results_root_from_parent_gui(self.parent):
            QMessageBox.warning(
                self.parent,
                'No Results Directory',
                'Could not determine the results directory.\n\n'
                'Upload Final_Results.csv in the Results section first.',
            )
            return

        artifacts = self._resolve_interpretability_artifacts(pipeline_stem)
        if artifacts is None:
            QMessageBox.warning(
                self.parent,
                TITLE_PIPELINE_NOT_FOUND,
                msg_pipeline_not_found(pipeline_stem),
            )
            return

        if not self._survshap_confirm_discard_or_save():
            return

        self._apply_interpretability_artifacts(artifacts)

    def _file_upload_group_style(self) -> str:
        """Compact File Upload group, with less vertical padding than a default QGroupBox."""
        t = self._theme_tokens()
        return f"""
            QGroupBox#InterpretabilityFileUploadGroup {{
                background-color: {t['group_bg']};
                border: 1px solid {t['group_border']};
                border-radius: 10px;
                margin-top: 10px;
                padding: 6px 10px 6px 10px;
                font-size: 14px;
                font-weight: bold;
                color: {t['group_text']};
            }}
            QGroupBox#InterpretabilityFileUploadGroup::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                top: 0px;
                padding: 0 6px;
                color: {t['group_text']};
                background: {t['group_bg']};
            }}
        """

    def _plot_section_group_style(self) -> str:
        """Compact plot-section group boxes (Global overview, Local explanations, ...)."""
        t = self._theme_tokens()
        return f"""
            QGroupBox#InterpretabilityPlotSection {{
                background-color: {t['group_bg']};
                border: 1px solid {t['group_border']};
                border-radius: 8px;
                margin-top: 8px;
                padding: 4px 8px 6px 8px;
                font-size: 12px;
                font-weight: bold;
                color: {t['group_text']};
            }}
            QGroupBox#InterpretabilityPlotSection::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 8px;
                top: 0px;
                padding: 0 5px;
                color: {t['group_text']};
                background: {t['group_bg']};
            }}
        """

    def _plot_button_size_for_label(
        self,
        plot_name: str,
        *,
        compact: bool = False,
        n_in_row: int = 0,
    ) -> Tuple[int, int]:
        """Wide enough for label text; capped so a single button does not dominate the row."""
        if compact:
            base_w, base_h = self._PLOT_BUTTON_COMPACT_SIZE
            max_w = self._PLOT_BUTTON_COMPACT_MAX_WIDTH
            pad = 16
            font_pt = 10
            # Wider buttons when at most 4 per row so longer labels stay readable.
            if 0 < n_in_row <= 4:
                base_w, max_w = 148, 200
                pad = 18
                font_pt = 10
            elif n_in_row == 5:
                base_w, max_w = 122, 148
                pad = 14
            elif n_in_row >= 6:
                base_w, max_w = 116, 138
                pad = 14
            font = QFont('Arial', font_pt)
        else:
            base_w, base_h = self._PLOT_BUTTON_SIZE
            max_w = 220
            pad = 24
            font = QFont('Arial', 11)
        text_w = QFontMetrics(font).horizontalAdvance(plot_name)
        needed_w = text_w + pad
        return (max(base_w, min(needed_w, max_w)), base_h)

    @staticmethod
    def _plot_section_button_columns(section_title: str, n_buttons: int) -> Optional[int]:
        """
        Override column count for horizon-heavy sections.

        Returns None to use the default ``_PLOT_BUTTON_COLUMNS``.
        Global Summaries uses 4 columns (4 + remainder) so labels stay readable.
        Other LIME / Approximation sections keep a single row.
        """
        title = section_title or ''
        n = max(int(n_buttons), 1)
        if 'Global Summaries' in title:
            return min(4, n)
        if 'Global Explanations' in title and n >= 5:
            return 5
        if title.startswith('LIME approximation') or title.startswith('Approximation —'):
            return n
        return None

    def _apply_file_upload_theme(self) -> None:
        """Apply light/dark theme to File Upload labels, paths, and browse buttons."""
        group = getattr(self, 'file_upload_group', None)
        if group is not None:
            group.setStyleSheet(self._file_upload_group_style())
        for label in getattr(self, '_file_upload_labels', []):
            label.setStyleSheet(self._file_field_label_style())
        for attr in (
            'pkl_file_display',
            'train_features_display',
            'test_features_display',
            'external_features_display',
        ):
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.setStyleSheet(self._file_path_line_style())
        for attr in (
            'browse_pkl_btn',
            'browse_train_btn',
            'browse_test_btn',
            'browse_external_btn',
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setStyleSheet(self._browse_button_style())
        if hasattr(self, 'clear_files_btn'):
            self.clear_files_btn.setStyleSheet(self._clear_files_button_style())
        if hasattr(self, 'interpret_load_files_btn'):
            self.interpret_load_files_btn.setStyleSheet(self._load_files_button_style())

    # ------------------------------------------------------------------
    # Per-mode interpretability file paths
    # ------------------------------------------------------------------

    def _sync_interpret_files_to_mode_state(self, mode: Optional[str] = None) -> None:
        """Persist the current task's file paths and UI choices into its snapshot."""
        mode = mode or self._active_interpret_mode or self._current_gui_mode()
        if mode not in self._interpret_mode_files or not hasattr(self, 'pkl_file_display'):
            return
        entry: Dict[str, Any] = {
            'pkl': self.pkl_file_display.text().strip(),
            'train': self.train_features_display.text().strip(),
            'test': self.test_features_display.text().strip(),
            'external': (
                self.external_features_display.text().strip()
                if hasattr(self, 'external_features_display') else ''
            ),
            'method': self._current_interpret_method(),
            'max_features': (
                self.feature_count_spin.value()
                if hasattr(self, 'feature_count_spin') else 20
            ),
            'test_sample_ids': (
                list(self._interpret_test_sample_ids)
                if self._interpret_test_sample_ids else None
            ),
            'allow_schema_align': self._allow_interpret_schema_auto_align(),
        }
        if mode == 'survival':
            entry['detected_model'] = getattr(self, '_survival_detected_model_name', None)
        self._interpret_mode_files[mode] = entry

    def _apply_interpret_files_for_mode(self, mode: str) -> None:
        """Restore file paths and light UI state from the snapshot for ``mode``."""
        if not hasattr(self, 'pkl_file_display'):
            return
        entry = self._interpret_mode_files.get(mode) or self._empty_interpret_mode_entry(mode)
        self.pkl_file_display.setText(entry.get('pkl', '') or '')
        self.train_features_display.setText(entry.get('train', '') or '')
        self.test_features_display.setText(entry.get('test', '') or '')
        if hasattr(self, 'external_features_display'):
            self.external_features_display.setText(entry.get('external', '') or '')
        self._interpret_test_sample_ids = entry.get('test_sample_ids')
        if hasattr(self, 'feature_count_spin'):
            try:
                self.feature_count_spin.blockSignals(True)
                self.feature_count_spin.setValue(int(entry.get('max_features') or 20))
            finally:
                self.feature_count_spin.blockSignals(False)
        checkbox = getattr(self, 'interpret_allow_schema_align_checkbox', None)
        if checkbox is not None:
            checkbox.blockSignals(True)
            checkbox.setChecked(bool(entry.get('allow_schema_align', False)))
            checkbox.blockSignals(False)
        if mode == 'survival':
            self._survival_detected_model_name = entry.get('detected_model')
        else:
            self._survival_detected_model_name = None

    def _preferred_method_for_mode(self, mode: Optional[str] = None) -> str:
        mode = mode or self._current_gui_mode()
        entry = self._interpret_mode_files.get(mode) or {}
        return (entry.get('method') or '').strip()

    def _switch_interpretability_mode_files(self, new_mode: str) -> None:
        """Save outgoing task state and restore the incoming task's saved state."""
        if not hasattr(self, 'pkl_file_display'):
            self._active_interpret_mode = new_mode
            return
        outgoing = self._active_interpret_mode
        if outgoing and outgoing != new_mode and outgoing in self._interpret_mode_files:
            self._sync_interpret_files_to_mode_state(outgoing)
        self._active_interpret_mode = new_mode
        if new_mode in self._interpret_mode_files:
            self._apply_interpret_files_for_mode(new_mode)
            self._refresh_interpret_split_combos()

    # ------------------------------------------------------------------
    # Interpretability session cache (explainer computed once per key)
    # ------------------------------------------------------------------

    def _current_gui_mode(self) -> str:
        return getattr(self.parent, 'current_mode', None) or 'classification'

    def _is_multiclass_classification_task(self) -> bool:
        detector = getattr(self.parent, 'is_multiclass_classification_task', None)
        if callable(detector):
            return bool(detector())
        return False

    def _methods_for_current_gui(self) -> List[str]:
        gui_mode = self._current_gui_mode()
        if gui_mode == 'survival':
            return get_interpretability_methods('survival')
        return get_interpretability_methods(
            gui_mode,
            is_multiclass=self._is_multiclass_classification_task(),
        )

    def _refresh_method_combo(self, preferred_method: Optional[str] = None) -> None:
        """Rebuild interpretability method combo for the current GUI mode and task type."""
        if not hasattr(self, 'method_combo'):
            return
        if self._current_gui_mode() == 'survival':
            return
        preferred = (preferred_method or self._preferred_method_for_mode() or '').strip()
        if not preferred:
            preferred = self.method_combo.currentText()
        methods = self._methods_for_current_gui()
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        if methods:
            self.method_combo.addItems(methods)
            if preferred in methods:
                self.method_combo.setCurrentText(preferred)
            else:
                self.method_combo.setCurrentIndex(0)
            self.method_combo.setEnabled(True)
        else:
            self.method_combo.addItem('No methods available')
            self.method_combo.setEnabled(False)
        self.method_combo.blockSignals(False)
        style_combo_popup_view(self.method_combo)
        self.update_plot_buttons(self.method_combo.currentText())
        self._refresh_plot_config_panel(self.method_combo.currentText())
        self._sync_prepare_explainer_ui()

    @staticmethod
    def _normalize_interpret_path(path: str) -> str:
        """Normalized path for cache keys (stable across Browse / relative paths)."""
        return normalize_interpret_path(path)

    def build_interpret_session_key(
        self,
        pkl_file: str,
        train_file: str,
        test_file: str,
        method: str,
        gui_mode: Optional[str] = None,
        external_file: str = '',
    ) -> Tuple[str, ...]:
        """
        Identity for a reusable interpretability session.

        Same key => same model, data, GUI mode, and method => explainer can be reused.
        Plot type and max_features are not part of the key.
        """
        mode = gui_mode if gui_mode is not None else self._current_gui_mode()
        return build_interpret_session_cache_key(
            pkl_file, train_file, test_file, method, mode, external_file,
        )

    def build_interpret_session_key_from_ui(
        self,
        method: Optional[str] = None,
    ) -> Tuple[str, ...]:
        pkl_file = self.pkl_file_display.text().strip() if hasattr(self, 'pkl_file_display') else ''
        train_file = (
            self.train_features_display.text().strip()
            if hasattr(self, 'train_features_display') else ''
        )
        test_file = (
            self.test_features_display.text().strip()
            if hasattr(self, 'test_features_display') else ''
        )
        external_file = (
            self.external_features_display.text().strip()
            if hasattr(self, 'external_features_display') else ''
        )
        if method is None and hasattr(self, 'method_combo'):
            method = self.method_combo.currentText()
        return self.build_interpret_session_key(
            pkl_file, train_file, test_file, method or '',
            external_file=external_file,
        )

    def invalidate_interpret_session_cache(
        self,
        reason: str = '',
        *,
        gui_mode: Optional[str] = None,
    ) -> None:
        """Drop cached explainer sessions (Clear for one task, or full reset)."""
        if not self._interpret_session_cache:
            if reason:
                print(f'Interpretability session cache cleared: {reason}')
            return
        if gui_mode is None:
            self._interpret_session_cache.clear()
        else:
            mode = (gui_mode or '').strip()
            stale = [
                key for key in self._interpret_session_cache
                if isinstance(key, tuple) and len(key) >= 5 and key[4] == mode
            ]
            for key in stale:
                self._interpret_session_cache.pop(key, None)
        if reason:
            print(f'Interpretability session cache cleared: {reason}')

    def get_cached_interpret_session(
        self,
        cache_key: Tuple[str, ...],
    ) -> Optional[Dict[str, Any]]:
        """Return cached session dict or None if key missing / incomplete."""
        entry = self._interpret_session_cache.get(cache_key)
        if not is_valid_interpret_session_entry(entry):
            return None
        return entry

    def store_interpret_session_cache(
        self,
        cache_key: Tuple[str, ...],
        interpret_obj,
        feature_names: Optional[List[str]] = None,
        *,
        method: Optional[str] = None,
        max_features: Optional[int] = None,
    ) -> None:
        existing = self.get_cached_interpret_session(cache_key)
        if existing is not None and interpret_obj is not None:
            self._merge_shap_split_cache(existing.get('interpret'), interpret_obj)
        self._interpret_session_cache[cache_key] = build_interpret_session_entry(
            interpret_obj,
            feature_names=feature_names,
            method=method,
            max_features=max_features,
            gui_mode=self._current_gui_mode(),
        )

    @staticmethod
    def _merge_shap_split_cache(old_interpret, new_interpret) -> None:
        """Keep previously prepared Train/Test SHAP values when re-preparing one split."""
        if old_interpret is None or new_interpret is None:
            return
        old_by = getattr(old_interpret, 'shap_values_by_split', None) or {}
        old_cls = getattr(old_interpret, 'shap_class_index_by_split', None) or {}
        new_cls_idx = getattr(new_interpret, 'shap_values_class_index', None)
        new_cls = getattr(new_interpret, 'shap_class_index_by_split', None)
        if new_cls is None:
            new_interpret.shap_class_index_by_split = {}
            new_cls = new_interpret.shap_class_index_by_split
        new_by = getattr(new_interpret, 'shap_values_by_split', None)
        if new_by is None:
            new_interpret.shap_values_by_split = {}
            new_by = new_interpret.shap_values_by_split

        # Move old single-cache sessions into by_split.
        if not old_by and getattr(old_interpret, 'shap_values', None) is not None:
            if SHAP_AVAILABLE:
                legacy_split = Interpret.normalize_explain_split(
                    getattr(old_interpret, 'explain_split', 'test'),
                )
            else:
                legacy_split = 'test'
            old_by = {legacy_split: old_interpret.shap_values}

        for split, values in old_by.items():
            split_cls = old_cls.get(split, getattr(old_interpret, 'shap_values_class_index', None))
            # Only splits explained for the same class (multiclass) are reused.
            if values is not None and new_by.get(split) is None and split_cls == new_cls_idx:
                new_by[split] = values
                new_cls[split] = split_cls

        # Keep matching explain matrices (Survival Kernel SHAP may subsample rows).
        old_x = getattr(old_interpret, 'shap_X_by_split', None) or {}
        new_x = getattr(new_interpret, 'shap_X_by_split', None)
        if new_x is None:
            new_interpret.shap_X_by_split = {}
            new_x = new_interpret.shap_X_by_split
        for split, frame in old_x.items():
            if frame is not None and new_x.get(split) is None:
                new_x[split] = frame

        old_x_disp = getattr(old_interpret, 'shap_X_display_by_split', None) or {}
        new_x_disp = getattr(new_interpret, 'shap_X_display_by_split', None)
        if new_x_disp is None:
            new_interpret.shap_X_display_by_split = {}
            new_x_disp = new_interpret.shap_X_display_by_split
        for split, frame in old_x_disp.items():
            if frame is not None and new_x_disp.get(split) is None:
                new_x_disp[split] = frame
        for attr in ('X_display_train', 'X_display_test', 'X_display_external'):
            if getattr(new_interpret, attr, None) is None:
                val = getattr(old_interpret, attr, None)
                if val is not None:
                    setattr(new_interpret, attr, val)

        # Point shap_values at the split that was just prepared when available.
        active = getattr(new_interpret, 'explain_split', None)
        if active and new_by.get(active) is not None:
            new_interpret.shap_values = new_by[active]

    def has_interpret_session_cache(self, cache_key: Tuple[str, ...]) -> bool:
        return self.get_cached_interpret_session(cache_key) is not None

    def _apply_prepare_session_theme(self) -> None:
        if hasattr(self, 'prepare_explainer_btn'):
            self.prepare_explainer_btn.setStyleSheet(
                brand_primary_button_qss(radius='4px', font_size='10px', padding='4px 8px'),
            )
        for attr in ('save_survshap_btn', 'load_survshap_btn'):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setStyleSheet(
                    brand_primary_button_qss(radius='4px', font_size='10px', padding='4px 8px'),
                )
        t = self._theme_tokens()
        if hasattr(self, 'prepare_session_status_label'):
            self.prepare_session_status_label.setStyleSheet(
                f'font-size: 10px; font-weight: bold; color: {t["label_text"]};',
            )
        if hasattr(self, 'prepare_status_label'):
            self.prepare_status_label.setStyleSheet(
                f'font-size: 9px; color: {t["muted_text"]}; font-style: italic;',
            )

    def _interpret_holdout_loaded(self) -> bool:
        """True when a Test CSV or External selected-features CSV is set."""
        test = (
            self.test_features_display.text().strip()
            if hasattr(self, 'test_features_display') else ''
        )
        if test:
            return True
        return bool(self._interpret_external_path())

    def _interpret_files_loaded(self) -> bool:
        if not hasattr(self, 'pkl_file_display'):
            return False
        pkl = self.pkl_file_display.text().strip()
        train = self.train_features_display.text().strip()
        return bool(pkl and train and self._interpret_holdout_loaded())

    def _allow_interpret_schema_auto_align(self) -> bool:
        checkbox = getattr(self, 'interpret_allow_schema_align_checkbox', None)
        return bool(checkbox.isChecked()) if checkbox is not None else False

    def _current_interpret_method(self) -> str:
        if hasattr(self, 'method_combo'):
            return (self.method_combo.currentText() or '').strip()
        return ''

    def _is_prepare_thread_running(self) -> bool:
        thread = getattr(self, '_prepare_thread', None)
        return thread is not None and thread.isRunning()

    def _session_ready_for_current_ui(self) -> bool:
        if not self._interpret_files_loaded():
            return False
        method = self._current_interpret_method()
        if not method or method == 'No methods available':
            return False
        if method_uses_session_on_demand(method):
            return True
        cache_key = self.build_interpret_session_key_from_ui(method)
        entry = self.get_cached_interpret_session(cache_key)
        if entry is None:
            return False
        if method_requires_explainer_prepare(method):
            # Note: max_features (Top features to plot) is a plot-render-time
            # parameter only. It does not affect the underlying SHAP values,
            # so changing it must never invalidate an already-prepared session.
            # SHAP / Kernel SHAP: require values for the currently selected Explain-on split.
            if method in ('SHAP', 'Kernel SHAP'):
                interpret = entry.get('interpret')
                split = self._interpret_explain_split()
                if not self._interpret_has_shap_for_split(interpret, split):
                    return False
            if method == 'SurvSHAP':
                interpret = entry.get('interpret')
                split = self._interpret_explain_split()
                prepared = getattr(interpret, 'survshap_explain_split', None)
                if prepared is None:
                    prepared = 'test'
                if self._normalize_ui_split(prepared) != split:
                    return False
                # Ready only when native SurvSHAP(t) matrices exist.
                if getattr(interpret, 'survshap_matrices', None) is None:
                    return False
                stored_opts = getattr(interpret, 'survshap_compute_options', None)
                if isinstance(stored_opts, dict):
                    ui_opts = self._survshap_compute_options_from_ui()
                    for key in ('use_all', 'n_patients', 'n_train_samples'):
                        if stored_opts.get(key) != ui_opts.get(key):
                            return False
        return True

    @staticmethod
    def _interpret_has_shap_for_split(interpret, split: str) -> bool:
        if interpret is None:
            return False
        if hasattr(interpret, 'has_shap_values_for_split'):
            return bool(interpret.has_shap_values_for_split(split))
        by_split = getattr(interpret, 'shap_values_by_split', None) or {}
        if by_split.get(split) is not None:
            return True
        if by_split:
            return False
        if getattr(interpret, 'shap_values', None) is None:
            return False
        prepared = (getattr(interpret, 'explain_split', 'test') or 'test').strip().lower()
        if SHAP_AVAILABLE:
            prepared = Interpret.normalize_explain_split(prepared)
        else:
            prepared = self._normalize_ui_split(prepared)
        return split == prepared

    def _prepared_shap_split_labels(self, method: Optional[str] = None) -> str:
        """Return e.g. ``test``, ``train``, or ``test+train`` for session badge."""
        method = method or self._current_interpret_method()
        entry = self.get_cached_interpret_session(
            self.build_interpret_session_key_from_ui(method),
        )
        interpret = (entry or {}).get('interpret') if entry else None
        labels = [
            split for split in ('test', 'train', 'external')
            if self._interpret_has_shap_for_split(interpret, split)
        ]
        return '+'.join(labels)

    def _shap_algorithm_session_label(self, method: Optional[str] = None) -> str:
        """Label for the algorithm shap.Explainer selected (empty if unknown)."""
        method = method or self._current_interpret_method()
        if method not in ('SHAP', 'Kernel SHAP'):
            return ''
        entry = self.get_cached_interpret_session(
            self.build_interpret_session_key_from_ui(method),
        )
        interpret = (entry or {}).get('interpret') if entry else None
        return str(getattr(interpret, 'shap_algorithm_label', '') or '').strip()

    def _set_plot_buttons_enabled(self, enabled: bool) -> None:
        """Enable or disable the plot area and every plot button (nested under scroll area)."""
        if hasattr(self, 'plot_buttons_group'):
            self.plot_buttons_group.setEnabled(enabled)
        container = getattr(self, 'plot_buttons_container', None)
        if container is not None:
            for button in container.findChildren(QPushButton):
                button.setEnabled(enabled)

    def _prepare_action_label(self, method: Optional[str] = None) -> str:
        """Primary action label: Compute for SurvSHAP/Kernel SHAP, else Prepare."""
        method = method or self._current_interpret_method()
        if method in ('SurvSHAP', 'Kernel SHAP'):
            return 'Compute SHAP Values'
        return 'Prepare Explainer'

    def _prepare_idle_prompt(self, method: Optional[str] = None) -> str:
        method = method or self._current_interpret_method()
        action = self._prepare_action_label(method)
        return f'Not prepared — click {action}'

    def _sync_prepare_explainer_ui(self) -> None:
        """Refresh Prepare button, session badge, and plot button availability."""
        if not hasattr(self, 'prepare_explainer_btn'):
            return

        files_ok = self._interpret_files_loaded()
        method = self._current_interpret_method()
        preparing = self._is_prepare_thread_running()
        ready = self._session_ready_for_current_ui()
        needs_prepare = method_requires_explainer_prepare(method)

        if hasattr(self, 'prepare_group'):
            self.prepare_group.setVisible(needs_prepare)

        method_config_row = getattr(self, '_method_config_row', None)
        if (
            method_config_row is not None
            and method_config_row.count() >= 2
            and not getattr(self, '_interpret_controls_survshap_active', False)
        ):
            # Default (non-SurvSHAP) page: Method | Plot Configuration | Explainer Session.
            method_config_row.setStretch(0, 1)
            method_config_row.setStretch(1, 3)
            if method_config_row.count() >= 3:
                method_config_row.setStretch(2, 2 if needs_prepare else 0)

        if not needs_prepare:
            self._set_survshap_archive_buttons_visible(False)
            if hasattr(self, 'plot_buttons_group'):
                plots_enabled = (
                    files_ok and bool(method) and method != 'No methods available'
                )
                self._set_plot_buttons_enabled(plots_enabled)
                title_method = method or 'Plots'
                suffix = '' if plots_enabled else ' (load files first)'
                self.plot_buttons_group.setTitle(
                    f'{title_method} — choose a plot{suffix}',
                )
            if files_ok and method and method != 'No methods available':
                self._populate_interpret_feature_combos()
            return

        stopping = getattr(self, '_prepare_stopping', False)
        action_label = self._prepare_action_label(method)
        if stopping:
            self.prepare_explainer_btn.setText('Stop Computing')
            self.prepare_explainer_btn.setEnabled(False)
        elif preparing:
            self.prepare_explainer_btn.setText('Stop Computing')
            self.prepare_explainer_btn.setEnabled(True)
        else:
            self.prepare_explainer_btn.setText(action_label)
            self.prepare_explainer_btn.setEnabled(
                files_ok and bool(method) and method != 'No methods available',
            )

        archive_ui = self._survshap_archive_ui_active(method)
        self._set_survshap_archive_buttons_visible(archive_ui)
        save_btn = getattr(self, 'save_survshap_btn', None)
        load_btn = getattr(self, 'load_survshap_btn', None)
        if save_btn is not None:
            save_btn.setEnabled(archive_ui and ready and not preparing and not stopping)
        if load_btn is not None:
            load_btn.setEnabled(archive_ui and files_ok and not preparing and not stopping)

        t = self._theme_tokens()
        if stopping:
            session_text = 'Stopping…'
            session_color = t['accent']
        elif preparing:
            session_text = (
                'Computing SHAP…' if method in ('SurvSHAP', 'Kernel SHAP') else 'Preparing…'
            )
            session_color = t['accent']
        elif ready:
            if method in ('SHAP', 'Kernel SHAP'):
                prepared_splits = self._prepared_shap_split_labels(method)
                algo = self._shap_algorithm_session_label(method)
                parts = [method]
                if method == 'SHAP' and algo:
                    parts.append(algo)
                if prepared_splits:
                    parts.append(prepared_splits)
                else:
                    parts.append(self._interpret_explain_split())
                session_text = f"Session ready ({' · '.join(parts)})"
            else:
                session_text = f'Session ready ({method})'
            mismatch = getattr(self, '_survshap_mismatch_status', '') or ''
            if method == 'SurvSHAP' and mismatch:
                session_text = mismatch
                session_color = t['muted_text']
            else:
                session_color = t['success_text']
        elif files_ok and method:
            if getattr(self, '_prepare_just_stopped', False):
                session_text = f'Stopped — click {action_label}'
                self._prepare_just_stopped = False
            elif method in ('SHAP', 'Kernel SHAP'):
                split = self._interpret_explain_split()
                entry = self.get_cached_interpret_session(
                    self.build_interpret_session_key_from_ui(method),
                )
                if entry is not None:
                    session_text = (
                        f'Not prepared for {split} — click {action_label}'
                    )
                else:
                    session_text = self._prepare_idle_prompt(method)
            else:
                session_text = self._prepare_idle_prompt(method)
            session_color = t['muted_text']
        else:
            session_text = 'Load all three files first'
            session_color = t['muted_text']

        self.prepare_session_status_label.setText(session_text)
        self.prepare_session_status_label.setStyleSheet(
            f'font-size: 10px; font-weight: bold; color: {session_color};',
        )

        hint = ''
        if method == 'Kernel SHAP' and files_ok and not ready and not preparing and not stopping:
            split = self._interpret_explain_split()
            hint = f'Kernel SHAP can be slow on large {split} sets (survival uses capped rows/nsamples).'
        elif method == 'SurvSHAP' and files_ok and not ready and not preparing and not stopping:
            hint = 'Use Sample/background for speed.'
        elif (
            method in ('SHAP', 'Kernel SHAP')
            and files_ok
            and not ready
            and not preparing
            and not stopping
        ):
            split = self._interpret_explain_split()
            other = 'train' if split == 'test' else 'test'
            entry = self.get_cached_interpret_session(
                self.build_interpret_session_key_from_ui(method),
            )
            interpret = (entry or {}).get('interpret') if entry else None
            if self._interpret_has_shap_for_split(interpret, other):
                hint = f'{other.title()} ready — prepare {split} to enable plots.'
        if hint:
            self.prepare_session_status_label.setText(f'{session_text} ({hint})')

        if hasattr(self, 'prepare_status_label'):
            self.prepare_status_label.setText('')

        if hasattr(self, 'plot_buttons_group'):
            self._set_plot_buttons_enabled(ready and not preparing and not stopping)
            title_method = method or 'Plots'
            if method == 'SHAP':
                algo = self._shap_algorithm_session_label(method)
                if algo:
                    title_method = f'{method} [{algo}]'
            suffix = '' if ready else ' (prepare session first)'
            self.plot_buttons_group.setTitle(f'{title_method} — choose a plot{suffix}')

        if not preparing and not stopping and hasattr(self, 'prepare_progress_bar'):
            if ready:
                self.prepare_progress_bar.setValue(100)
            elif not files_ok:
                self.prepare_progress_bar.setValue(0)

    def _on_interpret_method_changed(self, method: str) -> None:
        previous = getattr(self, '_survshap_tracked_method', '') or ''
        if (
            previous == 'SurvSHAP'
            and method != 'SurvSHAP'
            and not self._survshap_confirm_discard_or_save()
        ):
            combo = getattr(self, 'method_combo', None)
            if combo is not None:
                combo.blockSignals(True)
                combo.setCurrentText('SurvSHAP')
                combo.blockSignals(False)
            return
        self._survshap_tracked_method = method
        self.update_plot_buttons(method)
        self._refresh_plot_config_panel(method)
        self._sync_interpret_files_to_mode_state()
        self._sync_survshap_compute_options_visibility()
        self._sync_prepare_explainer_ui()

    def _on_feature_count_changed(self, _value: int) -> None:
        self._sync_interpret_files_to_mode_state()
        self._sync_prepare_explainer_ui()

    def _interpret_popup_font_size(self, style_state=None) -> int:
        if style_state and style_state.get('font_size') is not None:
            try:
                return int(style_state['font_size'])
            except (TypeError, ValueError):
                pass
        return INTERPRET_DEFAULT_FONT_SIZE

    def _interpret_popup_bar_color_preset(self, style_state=None) -> str:
        if style_state:
            preset = (style_state.get('bar_color_preset') or '').strip()
            if preset:
                return preset
        return INTERPRET_DEFAULT_COLOR_PRESET

    def _interpret_popup_text_rotation(self, style_state=None) -> int:
        if style_state and style_state.get('text_rotation') is not None:
            return parse_force_text_rotation(style_state.get('text_rotation'))
        return INTERPRET_DEFAULT_FORCE_TEXT_ROTATION

    def _on_prepare_explainer_clicked(self) -> None:
        if self._is_prepare_thread_running() or getattr(self, '_prepare_stopping', False):
            self._stop_prepare_explainer()
            return

        if self._check_kaplan_meier_interpretability_blocked():
            return

        pkl_file = self.pkl_file_display.text().strip()
        train_file = self.train_features_display.text().strip()
        test_file = self.test_features_display.text().strip()
        external_file = self._interpret_external_path()
        method = self._current_interpret_method()

        if not pkl_file or not train_file or not self._interpret_holdout_loaded():
            QMessageBox.warning(
                self.parent,
                TITLE_MISSING_FILES,
                msg_load_files_before_prepare(),
            )
            return
        explain_split = self._interpret_explain_split()
        if method in ('LIME', 'SurvivalLIME'):
            explain_split = self._interpret_local_split()
        if explain_split == 'external' and not self._interpret_external_file_loaded():
            QMessageBox.warning(
                self.parent,
                TITLE_MISSING_FILES,
                'Load an external selected-features CSV, or switch Explain on to Test or Train.',
            )
            return
        if not method or method == 'No methods available':
            QMessageBox.warning(
                self.parent,
                TITLE_NO_METHOD,
                'Select an interpretability method from the dropdown.',
            )
            return
        if self._check_kaplan_meier_interpretability_blocked(pkl_file=pkl_file):
            return

        if not interpretability_libraries_available():
            QMessageBox.critical(
                self.parent,
                TITLE_LIBRARIES_MISSING,
                interpretability_libraries_error_message(),
            )
            return

        if method == 'SurvSHAP' and (
            self._session_ready_for_current_ui()
            or getattr(self, '_survshap_values_dirty', False)
        ):
            reply = QMessageBox.question(
                self.parent,
                'Overwrite SurvSHAP Values',
                'This will overwrite the current SHAP values. Unsaved results will be lost.',
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        self.prepare_progress_bar.setValue(0)
        if method in ('SurvSHAP', 'Kernel SHAP'):
            self.prepare_session_status_label.setText(f'Computing {method}…')
        else:
            self.prepare_session_status_label.setText(f'Preparing {method}…')
        self.prepare_explainer_btn.setText('Stop Computing')
        self.prepare_explainer_btn.setEnabled(True)
        self._set_plot_buttons_enabled(False)

        shap_class_index = None
        if method in ('SHAP', 'Kernel SHAP'):
            shap_class_index = self._ui_shap_class_index()

        thread = InterpretabilityAnalysisThread(
            None,
            method,
            pkl_file,
            train_file,
            test_file,
            self,
            prepare_only=True,
            allow_schema_auto_align=self._allow_interpret_schema_auto_align(),
            explain_split=explain_split,
            external_file=external_file,
            shap_class_index=shap_class_index,
            **self._survshap_thread_kwargs(method),
        )
        self._prepare_thread = thread
        thread.progress_updated.connect(self.prepare_progress_bar.setValue)
        thread.status_updated.connect(self.prepare_session_status_label.setText)
        thread.prepare_ready.connect(
            lambda: self._on_prepare_explainer_finished(thread, method),
        )
        thread.error_occurred.connect(
            lambda msg: self._on_prepare_explainer_error(thread, msg),
        )
        thread.finished.connect(lambda: self._on_prepare_thread_finished(thread))
        thread.start()
        self._sync_prepare_explainer_ui()

    def _stop_prepare_explainer(self) -> None:
        """Stop an in-progress Prepare Explainer run so the user can do other work."""
        thread = getattr(self, '_prepare_thread', None)
        if thread is None:
            self._prepare_stopping = False
            self._sync_prepare_explainer_ui()
            return
        if getattr(self, '_prepare_stopping', False):
            return

        self._prepare_stopping = True
        method = getattr(thread, 'method', None) or self._current_interpret_method()
        survival_gui = getattr(self.parent, 'current_mode', None) == 'survival'
        # Survival SurvSHAP (and SHAP/Kernel SHAP) block in native/loky code, so
        # cooperative cancel alone is not enough: abort workers immediately.
        survival_heavy = survival_gui and method in (
            'SurvSHAP', 'SHAP', 'Kernel SHAP',
        )

        try:
            thread.request_cancel()
        except Exception:
            pass
        if survival_heavy:
            self._abort_survival_prepare_workers(thread)

        self.prepare_session_status_label.setText('Stopping…')
        self.prepare_explainer_btn.setText('Stop Computing')
        self.prepare_explainer_btn.setEnabled(False)
        QApplication.processEvents()

        # Avoid late success/error popups after an intentional stop.
        for signal in (
            thread.prepare_ready,
            thread.error_occurred,
            thread.status_updated,
            thread.progress_updated,
        ):
            try:
                signal.disconnect()
            except TypeError:
                pass

        if thread.isRunning():
            if survival_heavy:
                # After loky abort, allow a short cooperative exit before terminate.
                if not thread.wait(1500) and thread.isRunning():
                    thread.terminate()
                    thread.wait(3000)
            else:
                # Non-survival / light prepare: keep prior immediate terminate behavior.
                thread.terminate()
                thread.wait(5000)

        if getattr(self, '_prepare_thread', None) is thread:
            self._prepare_thread = None

        self.prepare_progress_bar.setValue(0)
        self.prepare_session_status_label.setText('Prepare stopped')
        self._prepare_stopping = False
        self._prepare_just_stopped = True
        self._sync_prepare_explainer_ui()

    @staticmethod
    def _abort_survival_prepare_workers(thread=None) -> None:
        """Kill SurvSHAP loky workers for Survival Interpretability Stop Computing."""
        explainer = getattr(thread, '_survshap_explainer', None) if thread is not None else None
        if explainer is not None:
            try:
                explainer.abort_parallel()
                return
            except Exception:
                pass
        try:
            shutdown_survshap_loky_workers()
        except Exception:
            try:
                from joblib.externals.loky import get_reusable_executor
                get_reusable_executor().shutdown(wait=False, kill_workers=True)
            except Exception:
                pass

    def _on_prepare_explainer_finished(
        self,
        thread: InterpretabilityAnalysisThread,
        method: str,
    ) -> None:
        if getattr(self, '_prepare_stopping', False) or getattr(thread, 'was_cancelled', False):
            return
        if thread.interpret_obj is None:
            return
        cache_key = self.build_interpret_session_key_from_ui(method)
        self.store_interpret_session_cache(
            cache_key,
            thread.interpret_obj,
            thread.feature_names,
            method=method,
            max_features=self.feature_count_spin.value(),
        )
        self._populate_interpret_feature_combos(thread.interpret_obj)
        # Rebuild horizon-dependent buttons from session eval_times
        self.update_plot_buttons(method)
        if method == 'SurvSHAP':
            loaded_archive = bool(getattr(thread, 'survshap_archive_payload', None))
            self._survshap_values_dirty = not loaded_archive
            if loaded_archive:
                self._survshap_last_saved_path = str(
                    (thread.survshap_archive_payload or {}).get('cache_path') or '',
                ) or None
            else:
                self._survshap_mismatch_status = ''
            # Local Explanation Instance lists only the explained patients.
            self._sync_instance_spin_range(thread.interpret_obj)
        self._sync_prepare_explainer_ui()

    def _survshap_archive_ui_active(self, method: Optional[str] = None) -> bool:
        method = method if method is not None else self._current_interpret_method()
        return self._current_gui_mode() == 'survival' and method == 'SurvSHAP'

    def _set_survshap_archive_buttons_visible(self, visible: bool) -> None:
        for attr in ('save_survshap_btn', 'load_survshap_btn'):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setVisible(bool(visible))

    def _survshap_combo_stem_from_ui(self) -> str:
        combo = getattr(self, 'interpret_pipeline_combo', None)
        stem = self._interpret_combo_pipeline_stem(combo) if combo is not None else ''
        if stem and combo is not None:
            text = (combo.currentText() or '').strip()
            if (
                text
                and text != INTERPRET_PIPELINE_NO_RESULTS_TEXT
                and not text.startswith('Error')
            ):
                return stem
        pkl = self.pkl_file_display.text().strip() if hasattr(self, 'pkl_file_display') else ''
        return combo_stem_from_pkl_path(pkl)

    def _survshap_expected_archive_filename(self) -> str:
        return survshap_user_archive_filename(
            self._survshap_combo_stem_from_ui(),
            self._interpret_explain_split(),
        )

    def _survshap_default_save_dir(self) -> str:
        last = getattr(self, '_survshap_last_save_dir', None)
        if last and os.path.isdir(last):
            return last
        pkl = self.pkl_file_display.text().strip() if hasattr(self, 'pkl_file_display') else ''
        if pkl:
            folder = os.path.dirname(pkl)
            if folder and os.path.isdir(folder):
                return folder
        return ''

    def _survshap_ready_interpret(self):
        if not self._survshap_archive_ui_active():
            return None
        interpret = self._interpret_obj_from_cache()
        if interpret is None:
            return None
        if getattr(interpret, 'survshap_matrices', None) is None:
            return None
        return interpret

    def _survshap_meta_from_session(self, interpret) -> Dict[str, Any]:
        combo_stem = self._survshap_combo_stem_from_ui()
        split = self._interpret_explain_split()
        opts = getattr(interpret, 'survshap_compute_options', None)
        if not isinstance(opts, dict):
            opts = self._survshap_compute_options_from_ui()
        eval_times = getattr(interpret, 'eval_times', None)
        try:
            times = [float(t) for t in np.asarray(eval_times, dtype=float).ravel().tolist()]
        except Exception:
            times = []
        return {
            'combo_stem': combo_stem,
            'explain_split': split,
            'expected_filename': survshap_user_archive_filename(combo_stem, split),
            'use_all': bool(opts.get('use_all', False)),
            'n_patients': int(opts.get('n_patients', 100) or 100),
            'n_train_samples': int(opts.get('n_train_samples', 100) or 100),
            'n_jobs': int(opts.get('n_jobs', 10) or 10),
            'eval_times': times,
        }

    def _on_save_survshap_values(self) -> bool:
        interpret = self._survshap_ready_interpret()
        if interpret is None:
            QMessageBox.warning(
                self.parent,
                'No SurvSHAP Values',
                'Compute or load SurvSHAP values before saving.',
            )
            return False
        default_name = self._survshap_expected_archive_filename()
        start_dir = self._survshap_default_save_dir()
        start_path = os.path.join(start_dir, default_name) if start_dir else default_name
        file_path, _ = QFileDialog.getSaveFileName(
            self.parent,
            'Save SurvSHAP Values',
            start_path,
            'SurvSHAP archive (*.npz);;All Files (*)',
        )
        if not file_path:
            return False
        return self._write_survshap_npz(interpret, file_path)

    def _write_survshap_npz(self, interpret, file_path: str) -> bool:
        feat = getattr(interpret, 'survshap_feature_matrix', None)
        if feat is None:
            feat = getattr(interpret, 'survshap_X_explain', None)
        try:
            saved = save_survshap_npz(
                file_path,
                shap_matrices=interpret.survshap_matrices,
                feature_matrix=feat,
                baseline_function=getattr(interpret, 'survshap_baseline_function', None),
                unscaled_feature_matrix=getattr(interpret, 'survshap_X_display', None),
                meta=self._survshap_meta_from_session(interpret),
            )
        except Exception as exc:
            QMessageBox.critical(
                self.parent,
                'Save Failed',
                f'Could not save SurvSHAP values:\n{exc}',
            )
            return False
        self._survshap_values_dirty = False
        self._survshap_last_saved_path = saved
        self._survshap_last_save_dir = os.path.dirname(saved)
        self._survshap_mismatch_status = ''
        if hasattr(self, 'prepare_session_status_label'):
            self.prepare_session_status_label.setText(f'Saved {os.path.basename(saved)}')
        self._sync_prepare_explainer_ui()
        return True

    def _on_load_survshap_values(self) -> None:
        if not self._survshap_archive_ui_active():
            return
        if not self._interpret_files_loaded():
            QMessageBox.warning(
                self.parent,
                TITLE_MISSING_FILES,
                msg_load_files_before_prepare(),
            )
            return
        start_dir = self._survshap_default_save_dir()
        file_path, _ = QFileDialog.getOpenFileName(
            self.parent,
            'Load SurvSHAP Values',
            start_dir,
            'SurvSHAP archive (*.npz);;All Files (*)',
        )
        if not file_path:
            return
        try:
            cache_data = load_survshap_npz(file_path)
        except Exception as exc:
            QMessageBox.critical(
                self.parent,
                'Load Failed',
                f'Could not load SurvSHAP values:\n{exc}',
            )
            return
        identity = survshap_archive_identity(
            file_path,
            cache_data.get('meta'),
            self._survshap_combo_stem_from_ui(),
            self._interpret_explain_split(),
        )
        if not identity.get('matches'):
            QMessageBox.warning(
                self.parent,
                'SHAP Values Do Not Match Combo',
                'These SHAP values do not match the current pipeline combo.\n\n'
                f"Current combo: {identity.get('expected_stem')} "
                f"(Explain on: {identity.get('expected_split')})\n"
                f"Expected file: {identity.get('expected_filename')}\n"
                f"Selected file: {identity.get('selected_filename')}\n\n"
                'The file was not loaded. Choose the archive saved for this combo.',
            )
            return
        interpret = self._interpret_obj_from_cache()
        X_current = None
        if interpret is not None:
            try:
                X_current = interpret._X_for_explain_split(self._interpret_explain_split())
            except Exception:
                X_current = None
        rows_ok, reason = survshap_archive_rows_match(cache_data.get('feature_matrix'), X_current)
        if not rows_ok:
            QMessageBox.warning(
                self.parent,
                'SHAP Values Do Not Match Data',
                'These SHAP values were computed on different data than the currently '
                f'loaded split ({reason}).\n\n'
                'The file was not loaded. Compute SurvSHAP(t) again for this data.',
            )
            return
        self._apply_loaded_survshap_archive(cache_data)

    def _apply_loaded_survshap_archive(
        self,
        cache_data: Dict[str, Any],
    ) -> None:
        self._survshap_mismatch_status = ''
        meta = cache_data.get('meta') if isinstance(cache_data.get('meta'), dict) else {}
        self._apply_survshap_archive_options_to_ui(meta)

        interpret = self._interpret_obj_from_cache()
        if interpret is not None:
            apply_survshap_cache_to_interpret(
                interpret,
                cache_data,
                explain_split=self._interpret_explain_split(),
                eval_times=getattr(interpret, 'eval_times', None),
            )
            try:
                from survival_interpretability import _survshap_display_frame
                if hasattr(interpret, 'survshap_X_display'):
                    delattr(interpret, 'survshap_X_display')
                aligned_disp = _survshap_display_frame(interpret)
                if aligned_disp is not None:
                    interpret.survshap_X_display = aligned_disp
            except Exception:
                pass
            interpret.survshap_compute_options = self._survshap_compute_options_from_ui()
            feat = getattr(interpret, 'survshap_X_explain', None)
            names = list(feat.columns) if feat is not None and hasattr(feat, 'columns') else []
            self.store_interpret_session_cache(
                self.build_interpret_session_key_from_ui('SurvSHAP'),
                interpret,
                names,
                method='SurvSHAP',
                max_features=self.feature_count_spin.value()
                if hasattr(self, 'feature_count_spin') else 20,
            )
            self._survshap_values_dirty = False
            self._survshap_last_saved_path = cache_data.get('cache_path')
            self._populate_interpret_feature_combos(interpret)
            self.update_plot_buttons('SurvSHAP')
            self._sync_instance_spin_range(interpret)
            self._sync_prepare_explainer_ui()
            return

        self._start_survshap_archive_prepare(cache_data)

    def _apply_survshap_archive_options_to_ui(self, meta: Dict[str, Any]) -> None:
        if not meta:
            return
        use_all = meta.get('use_all')
        n_patients = meta.get('n_patients')
        all_radio = getattr(self, 'survshap_patients_all_radio', None)
        sample_radio = getattr(self, 'survshap_patients_sample_radio', None)
        sample_spin = getattr(self, 'survshap_sample_size_spin', None)
        if use_all is not None and all_radio is not None and sample_radio is not None:
            all_radio.blockSignals(True)
            sample_radio.blockSignals(True)
            all_radio.setChecked(bool(use_all))
            sample_radio.setChecked(not bool(use_all))
            all_radio.blockSignals(False)
            sample_radio.blockSignals(False)
        if n_patients is not None and sample_spin is not None:
            sample_spin.blockSignals(True)
            sample_spin.setValue(max(1, int(n_patients)))
            sample_spin.blockSignals(False)
        self._on_survshap_compute_options_changed()

    def _start_survshap_archive_prepare(self, cache_data: Dict[str, Any]) -> None:
        pkl_file = self.pkl_file_display.text().strip()
        train_file = self.train_features_display.text().strip()
        test_file = self.test_features_display.text().strip()
        external_file = self._interpret_external_path()
        explain_split = self._interpret_explain_split()
        if explain_split == 'external' and not self._interpret_external_file_loaded():
            QMessageBox.warning(
                self.parent,
                TITLE_MISSING_FILES,
                'Load an external selected-features CSV, or switch Explain on to Test or Train.',
            )
            return
        self.prepare_progress_bar.setValue(0)
        self.prepare_session_status_label.setText('Loading SurvSHAP archive…')
        thread = InterpretabilityAnalysisThread(
            None,
            'SurvSHAP',
            pkl_file,
            train_file,
            test_file,
            self,
            prepare_only=True,
            allow_schema_auto_align=self._allow_interpret_schema_auto_align(),
            explain_split=explain_split,
            external_file=external_file,
            survshap_archive_payload=cache_data,
            **self._survshap_thread_kwargs('SurvSHAP'),
        )
        self._prepare_thread = thread
        thread.progress_updated.connect(self.prepare_progress_bar.setValue)
        thread.status_updated.connect(self.prepare_session_status_label.setText)
        thread.prepare_ready.connect(
            lambda: self._on_prepare_explainer_finished(thread, 'SurvSHAP'),
        )
        thread.error_occurred.connect(
            lambda msg: self._on_prepare_explainer_error(thread, msg),
        )
        thread.finished.connect(lambda: self._on_prepare_thread_finished(thread))
        thread.start()
        self._sync_prepare_explainer_ui()

    def confirm_close_survshap(self) -> bool:
        """Return True if the app / mode switch may discard SurvSHAP values."""
        return self._survshap_confirm_discard_or_save()

    def _survshap_confirm_discard_or_save(self) -> bool:
        if not getattr(self, '_survshap_values_dirty', False):
            return True
        if self._survshap_ready_interpret() is None:
            self._survshap_values_dirty = False
            return True
        expected = self._survshap_expected_archive_filename()
        box = QMessageBox(self.parent)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle('Unsaved SurvSHAP Values')
        box.setText(
            'SurvSHAP values have not been saved.\n'
            'If you leave now, you will need to compute them again.\n\n'
            f'Save as: {expected}'
        )
        save_btn = box.addButton('Save', QMessageBox.AcceptRole)
        discard_btn = box.addButton("Don't save", QMessageBox.DestructiveRole)
        cancel_btn = box.addButton('Cancel', QMessageBox.RejectRole)
        box.setDefaultButton(cancel_btn)
        box.exec_()
        clicked = box.clickedButton()
        if clicked is save_btn:
            return self._on_save_survshap_values()
        if clicked is discard_btn:
            self._survshap_values_dirty = False
            self._survshap_mismatch_status = ''
            return True
        return False

    def _on_prepare_explainer_error(
        self,
        thread: InterpretabilityAnalysisThread,
        error_msg: str,
    ) -> None:
        if getattr(self, '_prepare_stopping', False) or getattr(thread, 'was_cancelled', False):
            self.prepare_session_status_label.setText('Prepare stopped')
            self.prepare_progress_bar.setValue(0)
            self._sync_prepare_explainer_ui()
            return
        QMessageBox.critical(self.parent, TITLE_PREPARE_FAILED, msg_prepare_failed(error_msg))
        print(f'Prepare Explainer failed: {error_msg}')
        self.prepare_session_status_label.setText('Prepare failed.')
        self.prepare_progress_bar.setValue(0)
        self._sync_prepare_explainer_ui()

    def _on_prepare_thread_finished(
        self,
        thread: InterpretabilityAnalysisThread,
    ) -> None:
        if getattr(self, '_prepare_thread', None) is thread:
            self._prepare_thread = None
        if getattr(thread, 'was_cancelled', False) and not getattr(self, '_prepare_stopping', False):
            self.prepare_progress_bar.setValue(0)
            if hasattr(self, 'prepare_session_status_label'):
                current = (self.prepare_session_status_label.text() or '').strip()
                if not current or current.startswith('Preparing') or current == 'Preparing…':
                    self.prepare_session_status_label.setText('Prepare stopped')
        self._sync_prepare_explainer_ui()
        self._populate_interpret_feature_combos()

    # ------------------------------------------------------------------
    # Method-aware plot configuration
    # ------------------------------------------------------------------

    _PLOT_CONFIG_PAGE_SHAP = 0
    _PLOT_CONFIG_PAGE_LIME = 1
    _PLOT_CONFIG_PAGE_PERMUTATION = 2
    _PLOT_CONFIG_PAGE_PDP_ICE = 3
    _PLOT_CONFIG_PAGE_SURVIVAL_LIME = 4
    _PLOT_CONFIG_PAGE_DEFAULT = 5

    def _plot_config_page_for_method(self, method: str):
        panel = interpret_plot_config_panel(method)
        if panel is None:
            return None
        return {
            'shap': self._PLOT_CONFIG_PAGE_SHAP,
            'lime': self._PLOT_CONFIG_PAGE_LIME,
            'permutation': self._PLOT_CONFIG_PAGE_PERMUTATION,
            'pdp_ice': self._PLOT_CONFIG_PAGE_PDP_ICE,
            'survival_lime': self._PLOT_CONFIG_PAGE_SURVIVAL_LIME,
        }[panel]

    def _interpret_obj_from_cache(self):
        if not self._session_ready_for_current_ui():
            return None
        entry = self.get_cached_interpret_session(
            self.build_interpret_session_key_from_ui(self._current_interpret_method()),
        )
        if entry:
            return entry.get('interpret')
        return None

    def _interpret_explain_split(self) -> str:
        combo = getattr(self, 'interpret_explain_split_combo', None)
        if combo is None:
            return 'test'
        return self._normalize_ui_split(combo.currentText())

    def _interpret_local_split(self) -> str:
        """Split used for LIME / SurvivalLIME instance explanations."""
        method = self._current_interpret_method()
        if method == 'SurvivalLIME':
            combo = getattr(self, 'interpret_survlime_split_combo', None)
        elif method == 'LIME':
            combo = getattr(self, 'interpret_lime_split_combo', None)
        else:
            combo = getattr(self, 'interpret_explain_split_combo', None)
        if combo is None:
            return 'test'
        return self._normalize_ui_split(combo.currentText())

    @staticmethod
    def _normalize_ui_split(text) -> str:
        token = (str(text) if text is not None else '').strip().lower()
        if token.startswith('train'):
            return 'train'
        if token.startswith('external'):
            return 'external'
        return 'test'

    def _interpret_external_path(self) -> str:
        if not hasattr(self, 'external_features_display'):
            return ''
        return (self.external_features_display.text() or '').strip()

    def _interpret_external_file_loaded(self) -> bool:
        path = self._interpret_external_path()
        return bool(path and os.path.isfile(path))

    def _parent_used_train_on_all_data(self) -> bool:
        parent = getattr(self, 'parent', None)
        if parent is None:
            return False
        try:
            from classification.classification_split import (
                frames_have_external,
                frames_have_internal_test,
            )
            results_gui = getattr(parent, 'results_gui', None)
            if results_gui is not None:
                pipeline_results = results_gui.load_pipeline_results(
                    show_csv=True, show_json=False,
                )
                rows = [
                    item.get('data') or {}
                    for item in (pipeline_results or [])
                    if item.get('type') == 'csv'
                ]
                if rows:
                    return (
                        not frames_have_internal_test(rows)
                        and frames_have_external(rows)
                    )
        except Exception:
            pass
        if hasattr(parent, '_train_on_all_data_selected'):
            try:
                if parent._train_on_all_data_selected():
                    return True
            except Exception:
                pass
        if hasattr(parent, '_classification_train_on_all_data_selected'):
            try:
                if parent._classification_train_on_all_data_selected():
                    return True
            except Exception:
                pass
        cfg = getattr(parent, 'data_splitting_config', None) or {}
        return bool(cfg.get('train_on_all_data'))

    def _interpret_split_combo_items(self) -> List[str]:
        if self._parent_used_train_on_all_data():
            items = ['Train']
            if self._interpret_external_file_loaded():
                items.insert(0, 'External')
            return items
        items = ['Test', 'Train']
        if self._interpret_external_file_loaded():
            items.append('External')
        return items

    def _refresh_interpret_split_combo(self, combo, *, default: str = 'Test') -> None:
        if combo is None:
            return
        items = self._interpret_split_combo_items()
        if self._parent_used_train_on_all_data() and 'External' in items:
            default = 'External'
        elif default not in items and items:
            default = items[0]
        current = (combo.currentText() or '').strip()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(items)
        if current in items:
            combo.setCurrentText(current)
        elif default in items:
            combo.setCurrentText(default)
        elif items:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def _refresh_interpret_split_combos(self) -> None:
        self._refresh_interpret_split_combo(getattr(self, 'interpret_explain_split_combo', None))
        self._refresh_interpret_split_combo(
            getattr(self, 'interpret_perm_split_combo', None), default='Train',
        )
        self._refresh_interpret_split_combo(getattr(self, 'interpret_lime_split_combo', None))
        self._refresh_interpret_split_combo(getattr(self, 'interpret_survlime_split_combo', None))

    def _on_explain_split_changed(self, _text: str = '') -> None:
        """Switch active SHAP cache when Explain-on changes; require Prepare if missing."""
        interpret = self._interpret_obj_from_cache()
        split = self._interpret_explain_split()
        if interpret is not None:
            interpret.explain_split = split
            if hasattr(interpret, 'get_shap_values_for_split'):
                cached = interpret.get_shap_values_for_split(split)
                if cached is not None:
                    interpret.shap_values = cached
        self._sync_instance_spin_range(interpret)
        self._sync_prepare_explainer_ui()

    def _on_local_split_changed(self, _text: str = '') -> None:
        """Refresh instance range when LIME / SurvivalLIME Explain-on changes."""
        interpret = self._interpret_obj_from_cache()
        if interpret is not None:
            interpret.explain_split = self._interpret_local_split()
        self._sync_instance_spin_range(interpret)
        self._sync_prepare_explainer_ui()

    def _interpret_perm_split(self) -> str:
        combo = getattr(self, 'interpret_perm_split_combo', None)
        if combo is None:
            return 'train'
        return self._normalize_ui_split(combo.currentText())

    def _interpret_on_demand_explain_split(self) -> str:
        """Split the on-demand plot thread should load (perm / LIME / default)."""
        method = self._current_interpret_method()
        if method == 'Permutation Importance':
            return self._interpret_perm_split()
        if method in ('LIME', 'SurvivalLIME'):
            return self._interpret_local_split()
        return self._interpret_explain_split()

    def _cached_session_if_split_loaded(self, cached_session, split: str):
        """Drop a cached session that does not yet have the requested matrix."""
        if not cached_session:
            return None
        interpret = cached_session.get('interpret')
        if interpret is None:
            return None
        X, _y = self._interpret_X_y_for_split(interpret, split)
        if X is None:
            return None
        return cached_session

    def _interpret_perm_scoring(self) -> Optional[str]:
        """Return sklearn scoring name for regression permutation importance, else None."""
        if self._current_gui_mode() != 'regression':
            return None
        combo = getattr(self, 'interpret_perm_scoring_combo', None)
        if combo is None or not combo.isVisible() or combo.count() == 0:
            return 'r2'
        data = combo.currentData()
        if data is not None and str(data).strip():
            return str(data).strip()
        return 'r2'

    def _set_perm_scoring_visibility(self) -> None:
        """Show scoring selector only in regression mode."""
        show = self._current_gui_mode() == 'regression'
        for attr in (
            'interpret_perm_scoring_label',
            'interpret_perm_scoring_combo',
        ):
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.setVisible(show)

    def _load_test_sample_ids_from_file(self) -> Optional[List[str]]:
        """Read ``sample_id`` column from the loaded test features CSV."""
        from shared.data.sample_id import load_sample_ids_from_export_csv

        test_path = (
            self.test_features_display.text().strip()
            if hasattr(self, 'test_features_display') else ''
        )
        ids = load_sample_ids_from_export_csv(test_path)
        self._interpret_test_sample_ids = ids
        return ids

    def _survshap_explained_frame(self, interpret=None):
        """Feature rows explained by the last SurvSHAP Compute/Load, or None."""
        interpret = interpret if interpret is not None else self._interpret_obj_from_cache()
        if interpret is None:
            return None
        frame = getattr(interpret, 'survshap_X_explain', None)
        if frame is None:
            return None
        try:
            if len(frame) <= 0:
                return None
        except Exception:
            return None
        return frame

    def _survshap_explained_pos_to_split_index(
        self, interpret, explained_pos: int, split: Optional[str] = None,
    ) -> Optional[int]:
        """Map a 0-based rank in ``survshap_X_explain`` to the 0-based index in the explain split."""
        frame = self._survshap_explained_frame(interpret)
        if frame is None:
            return None
        pos = int(explained_pos)
        if not 0 <= pos < len(frame):
            return None
        label = frame.index[pos]
        X_split, _ = self._interpret_X_y_for_split(interpret, split)
        if X_split is None:
            getter = getattr(interpret, '_X_for_explain_split', None)
            if callable(getter):
                try:
                    X_split = getter(split)
                except Exception:
                    X_split = None
        if X_split is None or label not in X_split.index:
            return None
        loc = X_split.index.get_loc(label)
        return int(loc) if isinstance(loc, (int, np.integer)) else None

    def _survshap_instance_spin_indexes_explained(self, interpret=None) -> bool:
        """True when SurvSHAP Instance spin ranks explained patients only."""
        return (
            self._current_interpret_method() == 'SurvSHAP'
            and self._survshap_explained_frame(interpret) is not None
        )

    def _sync_instance_sample_id_display(self) -> None:
        """Update the read-only sample ID box for the current instance index."""
        spin = self._interpret_instance_spin_widget()
        displays = [
            w for w in (
                getattr(self, 'interpret_shap_instance_sample_id_display', None),
            )
            if w is not None
        ]
        labels = [
            w for w in (
                getattr(self, 'interpret_shap_instance_sample_id_label', None),
            )
            if w is not None
        ]
        if spin is None or not displays:
            return
        ids = self._interpret_test_sample_ids
        idx = spin.value() - 1
        text = None
        if self._survshap_instance_spin_indexes_explained():
            interpret = self._interpret_obj_from_cache()
            frame = self._survshap_explained_frame(interpret)
            if frame is not None and 0 <= idx < len(frame):
                full_idx = self._survshap_explained_pos_to_split_index(
                    interpret, idx, self._interpret_local_split(),
                )
                if full_idx is not None and ids and 0 <= full_idx < len(ids):
                    text = str(ids[full_idx]).strip() or f'sample_{full_idx + 1}'
                else:
                    label = str(frame.index[idx]).strip()
                    text = label or f'sample_{idx + 1}'
        if text is None:
            if ids and 0 <= idx < len(ids):
                text = str(ids[idx]).strip() or f'sample_{idx + 1}'
            else:
                # Legacy exports without sample_id column still get a clear label.
                text = f'sample_{max(1, spin.value())}'
        for label in labels:
            if label is not None:
                label.setVisible(True)
        for display in displays:
            display.setVisible(True)
            display.setText(text)

    def _interpret_instance_display_label(self, instance_index: int) -> str:
        """Plot title fragment: prefer sample_id (e.g. sample_3) for human clarity."""
        ids = getattr(self, '_interpret_test_sample_ids', None)
        if ids and 0 <= instance_index < len(ids):
            sample_id = str(ids[instance_index]).strip()
            if sample_id:
                return f'{sample_id} (instance {instance_index + 1})'
        # Fallback when export CSV has no sample_id column (legacy runs).
        return f'sample_{instance_index + 1} (instance {instance_index + 1})'

    def _load_sample_ids_for_split(self, split: str = 'test') -> Optional[List[str]]:
        """Load sample_id values for train, test, or external features CSV."""
        from shared.data.sample_id import load_sample_ids_from_export_csv

        split = self._normalize_ui_split(split)
        if split == 'train':
            path = (
                self.train_features_display.text().strip()
                if hasattr(self, 'train_features_display') else ''
            )
        elif split == 'external':
            path = self._interpret_external_path()
        else:
            path = (
                self.test_features_display.text().strip()
                if hasattr(self, 'test_features_display') else ''
            )
            ids = load_sample_ids_from_export_csv(path)
            self._interpret_test_sample_ids = ids
            return ids
        return load_sample_ids_from_export_csv(path)

    def _fallback_sample_ids(self, n_rows: int) -> List[str]:
        return [f'sample_{i}' for i in range(1, max(0, int(n_rows)) + 1)]

    def _hover_context_for_plot(self, plot_id: str, interpret_obj) -> dict:
        """Build sample_id / matrix context used by plot hover tooltips."""
        context: Dict[str, Any] = {}
        if interpret_obj is None:
            return context

        pid = (plot_id or '').strip().lower()
        method = self._current_interpret_method()

        # Single-instance local plots: use the selected instance sample_id.
        if pid in ('lime_local', 'lime_table') or pid.startswith('survival_lime'):
            try:
                local_split = self._interpret_local_split()
                survlime_role = self._survlime_plot_instance_role(plot_id)
                idx = self._interpret_instance_index(
                    interpret_obj,
                    split=local_split,
                    survlime_role=survlime_role,
                )
            except Exception:
                idx = 0
                local_split = 'test'
            ids = self._load_sample_ids_for_split(local_split)
            if ids and 0 <= idx < len(ids):
                context['fixed_sample_id'] = str(ids[idx])
            else:
                context['fixed_sample_id'] = f'sample_{idx + 1}'
            return context

        if method == 'SurvSHAP':
            role = self._survshap_plot_instance_role(plot_id)
            if role in ('waterfall', 'native'):
                try:
                    local_split = self._interpret_local_split()
                    idx = self._interpret_instance_index(interpret_obj, split=local_split)
                except Exception:
                    idx = 0
                    local_split = 'test'
                ids = self._load_sample_ids_for_split(local_split)
                if ids and 0 <= idx < len(ids):
                    context['fixed_sample_id'] = str(ids[idx])
                else:
                    context['fixed_sample_id'] = f'sample_{idx + 1}'
                return context

        # Choose split for row-aligned IDs.
        if 'perm' in pid:
            split = self._interpret_perm_split()
        elif method in ('SHAP', 'Kernel SHAP') or 'shap' in pid:
            split = self._interpret_explain_split()
        else:
            split = self._interpret_explain_split()

        if split == 'train':
            X = getattr(interpret_obj, 'X_train', None)
        elif split == 'external':
            X = getattr(interpret_obj, 'X_external', None)
        else:
            X = getattr(interpret_obj, 'X_test', None)

        n_rows = int(getattr(X, 'shape', [0])[0] or 0) if X is not None else 0
        ids = self._load_sample_ids_for_split(split)
        if not ids and n_rows:
            ids = self._fallback_sample_ids(n_rows)
        if ids and n_rows and len(ids) != n_rows:
            # Prefer leading alignment for selected-feature exports.
            if len(ids) > n_rows:
                ids = list(ids[:n_rows])
            else:
                ids = list(ids) + self._fallback_sample_ids(n_rows)[len(ids):]

        if ids:
            context['sample_ids'] = list(ids)
        if X is not None:
            context['feature_matrix'] = X
            if hasattr(X, 'columns'):
                context['feature_names'] = [str(c) for c in X.columns]

        # SHAP matrices for beeswarm matching (summary / violin).
        # Use the same top-k feature slice as plot generation so row indices
        # and feature names align with PathCollections on the canvas.
        if method in ('SHAP', 'Kernel SHAP') or 'shap' in pid:
            try:
                shap_values, X_plot = self._resolve_shap_values_and_X(interpret_obj)
                shap_values_top = shap_values
                X_top = X_plot
                try:
                    max_features = (
                        self.feature_count_spin.value()
                        if hasattr(self, 'feature_count_spin')
                        else getattr(interpret_obj, 'max_features', 20)
                    )
                    top_indices = None
                    if hasattr(shap_values, 'values') and shap_values.values is not None:
                        mean_abs = np.abs(shap_values.values).mean(0)
                        top_indices = np.argsort(mean_abs)[::-1][:max_features]
                    elif hasattr(shap_values, 'shape') and len(getattr(shap_values, 'shape', ())) >= 2:
                        top_indices = list(range(min(max_features, shap_values.shape[1])))
                    if top_indices is not None and len(top_indices) > 0:
                        shap_values_top = shap_values[:, top_indices]
                        if hasattr(X_plot, 'iloc'):
                            X_top = X_plot.iloc[:, top_indices]
                except Exception:
                    shap_values_top = shap_values
                    X_top = X_plot

                context['feature_matrix'] = X_top
                if hasattr(X_top, 'columns'):
                    context['feature_names'] = [str(c) for c in X_top.columns]
                if hasattr(shap_values_top, 'values'):
                    context['shap_matrix'] = shap_values_top.values
                else:
                    context['shap_matrix'] = shap_values_top
                n_plot = int(getattr(X_top, 'shape', [0])[0] or 0)
                if context.get('sample_ids') and n_plot and len(context['sample_ids']) != n_plot:
                    if len(context['sample_ids']) > n_plot:
                        context['sample_ids'] = list(context['sample_ids'][:n_plot])
                    else:
                        context['sample_ids'] = list(context['sample_ids']) + self._fallback_sample_ids(n_plot)[
                            len(context['sample_ids']):
                        ]
            except Exception:
                pass
        return context

    def _on_survlime_instance_changed(self, store_key: str, value: int) -> None:
        store = getattr(self, '_interpret_local_instance_by_method', None)
        if store is None:
            self._interpret_local_instance_by_method = {}
            store = self._interpret_local_instance_by_method
        store[str(store_key)] = int(value)
        role = {
            'SurvivalLIME_native': 'native',
            'SurvivalLIME_local': 'local',
            'SurvivalLIME_table': 'table',
        }.get(str(store_key))
        if role is not None:
            self._sync_survlime_sample_id_display(role)

    def _on_interpret_instance_index_changed(self, value: int) -> None:
        method = self._current_interpret_method()
        if method == 'SurvivalLIME':
            return
        if method:
            store = getattr(self, '_interpret_local_instance_by_method', None)
            if store is None:
                self._interpret_local_instance_by_method = {}
                store = self._interpret_local_instance_by_method
            store[method] = int(value)
        self._sync_instance_sample_id_display()

    def _sync_survlime_sample_id_display(self, role: str) -> None:
        """Update read-only sample ID for a SurvivalLIME section instance spin."""
        prefix = {
            'native': 'interpret_survlime_native',
            'local': 'interpret_survlime_plot',
            'table': 'interpret_survlime_table',
        }.get(str(role))
        if prefix is None:
            return
        spin = getattr(self, f'{prefix}_instance_spin', None)
        display = getattr(self, f'{prefix}_sample_id_display', None)
        label = getattr(self, f'{prefix}_sample_id_label', None)
        if spin is None or display is None:
            return
        ids = self._interpret_test_sample_ids
        idx = spin.value() - 1
        if ids and 0 <= idx < len(ids):
            text = str(ids[idx]).strip() or f'sample_{idx + 1}'
        else:
            text = f'sample_{max(1, spin.value())}'
        if label is not None:
            label.setVisible(True)
        display.setVisible(True)
        display.setText(text)

    def _restore_local_instance_spin_for_method(self, method: Optional[str] = None) -> None:
        """Restore the Local Explanations Instance spin to the saved value for ``method``."""
        method = method or self._current_interpret_method()
        if not method or method == 'SurvivalLIME':
            return
        spin = getattr(self, 'interpret_shap_instance_spin', None)
        if spin is None:
            return
        store = getattr(self, '_interpret_local_instance_by_method', None) or {}
        saved = int(store.get(method, 1))
        saved = max(spin.minimum(), min(saved, spin.maximum()))
        if spin.value() != saved:
            spin.blockSignals(True)
            spin.setValue(saved)
            spin.blockSignals(False)
        self._sync_instance_sample_id_display()

    def _interpret_X_y_for_split(self, interpret, split: Optional[str] = None):
        split = self._normalize_ui_split(split or self._interpret_explain_split())
        if split == 'train':
            return interpret.X_train, getattr(interpret, 'y_train', None)
        if split == 'external':
            return getattr(interpret, 'X_external', None), getattr(interpret, 'y_external', None)
        return interpret.X_test, getattr(interpret, 'y_test', None)

    def _interpret_feature_matrix(self, interpret):
        """Feature frame for names/PDP: Test if present, else External, else Train."""
        if interpret is None:
            return None
        for attr in ('X_test', 'X_external', 'X_train'):
            X = getattr(interpret, attr, None)
            if X is not None:
                return X
        return None

    def _lime_n_features(self, interpret) -> int:
        X_split, _ = self._interpret_X_y_for_split(interpret, self._interpret_local_split())
        if X_split is not None and hasattr(X_split, 'columns'):
            return len(X_split.columns)
        X_feat = self._interpret_feature_matrix(interpret)
        if X_feat is not None and hasattr(X_feat, 'columns'):
            return len(X_feat.columns)
        return 0

    def _interpret_instance_spin_widget(self):
        """Return the instance-index spin box for the active local-explanation method."""
        # SurvivalLIME uses per-section instance spins; SHAP/LIME/Kernel SHAP share one spin.
        return getattr(self, 'interpret_shap_instance_spin', None)

    def _interpret_instance_index(
        self, interpret, split: Optional[str] = None, *,
        survlime_role: Optional[str] = None,
    ) -> int:
        X_split, _ = self._interpret_X_y_for_split(interpret, split)
        n_rows = len(X_split) if X_split is not None else 0
        if survlime_role == 'native':
            spin = getattr(self, 'interpret_survlime_native_instance_spin', None)
        elif survlime_role == 'local':
            spin = getattr(self, 'interpret_survlime_plot_instance_spin', None)
        elif survlime_role == 'table':
            spin = getattr(self, 'interpret_survlime_table_instance_spin', None)
        else:
            spin = self._interpret_instance_spin_widget()
        idx = (spin.value() - 1) if spin is not None else 0
        # SurvSHAP Local Explanation: spin ranks explained patients (1..n_explained).
        if survlime_role is None and self._survshap_instance_spin_indexes_explained(interpret):
            mapped = self._survshap_explained_pos_to_split_index(interpret, idx, split)
            if mapped is not None:
                return mapped
            frame = self._survshap_explained_frame(interpret)
            if frame is not None and len(frame) > 0:
                return max(0, min(idx, len(frame) - 1))
        if n_rows <= 0:
            return 0
        return max(0, min(idx, n_rows - 1))

    def _survshap_plot_instance_role(self, plot_id: str) -> Optional[str]:
        """Return ``waterfall`` or ``native`` when SurvSHAP plot is instance-specific."""
        pid = str(plot_id or '')
        if pid == 'survshap_native_lines':
            return 'native'
        try:
            from survival_interpretability import parse_horizon_plot_id
            base, _days = parse_horizon_plot_id(pid)
        except Exception:
            base = None
        if (
            base in ('survshap_waterfall', 'survshap_local_bar')
            or pid.startswith('survshap_waterfall')
            or pid.startswith('survshap_local_bar')
        ):
            return 'waterfall'
        return None

    def _survlime_plot_instance_role(self, plot_id: str) -> Optional[str]:
        """Return ``native``, ``local``, or ``table`` for SurvivalLIME instance-specific plots."""
        pid = str(plot_id or '')
        if pid in ('survival_lime_native_bar', 'survival_lime_native_table'):
            return 'native'
        try:
            from survival_interpretability import parse_horizon_plot_id
            base, _days = parse_horizon_plot_id(pid)
        except Exception:
            base = None
        if base == 'survival_lime_local' or pid.startswith('survival_lime_local'):
            return 'local'
        if base == 'survival_lime_table' or pid.startswith('survival_lime_table'):
            return 'table'
        return None

    def _sync_instance_spin_range(self, interpret=None) -> None:
        shap_spin = getattr(self, 'interpret_shap_instance_spin', None)
        survlime_spins = [
            w for w in (
                getattr(self, 'interpret_survlime_native_instance_spin', None),
                getattr(self, 'interpret_survlime_plot_instance_spin', None),
                getattr(self, 'interpret_survlime_table_instance_spin', None),
            )
            if w is not None
        ]
        if shap_spin is None and not survlime_spins:
            return
        self._load_test_sample_ids_from_file()
        n_rows = 0
        local_split = self._interpret_local_split()
        ids = self._load_sample_ids_for_split(local_split)
        if local_split == 'test':
            self._interpret_test_sample_ids = ids
        else:
            self._interpret_test_sample_ids = ids
        if ids:
            n_rows = len(ids)
        elif interpret is not None:
            X_split, _ = self._interpret_X_y_for_split(interpret, local_split)
            n_rows = len(X_split) if X_split is not None else 0
        if n_rows <= 0:
            if local_split == 'train':
                path = (
                    self.train_features_display.text().strip()
                    if hasattr(self, 'train_features_display') else ''
                )
            elif local_split == 'external':
                path = self._interpret_external_path()
            else:
                path = (
                    self.test_features_display.text().strip()
                    if hasattr(self, 'test_features_display') else ''
                )
            if path and os.path.isfile(path):
                try:
                    n_rows = len(pd.read_csv(path))
                except Exception:
                    n_rows = 0
        max_instance = max(1, n_rows)
        for spin in survlime_spins:
            spin.blockSignals(True)
            spin.setMaximum(max_instance)
            spin.blockSignals(False)
        # SurvSHAP Local Explanation: only patients from the last Compute/Load.
        shap_max = max_instance
        explained = self._survshap_explained_frame(interpret)
        if self._current_interpret_method() == 'SurvSHAP' and explained is not None:
            shap_max = max(1, len(explained))
        if shap_spin is not None:
            shap_spin.blockSignals(True)
            shap_spin.setMaximum(shap_max)
            shap_spin.blockSignals(False)
            if self._current_interpret_method() == 'SurvSHAP' and explained is not None:
                shap_spin.setToolTip(
                    'Patient among those explained by the last SurvSHAP Compute '
                    f'(1–{shap_max}). Shared by Local Bar, Waterfall, and '
                    'Time-dependent SHAP(t). ID shows the sample label.'
                )
            else:
                shap_spin.setToolTip(
                    'Row index of the sample to explain (1-based). '
                    'For SurvSHAP this is shared by Waterfall and Time-dependent SHAP(t) '
                    'in Local Explanation. Stored independently per method.'
                )
        # Shared Local Explanations spin: restore this method's independent Instance.
        self._restore_local_instance_spin_for_method()
        for role, store_key in (
            ('native', 'SurvivalLIME_native'),
            ('local', 'SurvivalLIME_local'),
            ('table', 'SurvivalLIME_table'),
        ):
            self._restore_survlime_instance_spin(role, store_key)
        self._sync_instance_sample_id_display()

    def _restore_survlime_instance_spin(
        self, role: str, store_key: Optional[str] = None,
    ) -> None:
        """Restore a SurvivalLIME section instance spin from stored value."""
        prefix = {
            'native': 'interpret_survlime_native',
            'local': 'interpret_survlime_plot',
            'table': 'interpret_survlime_table',
        }.get(str(role))
        if prefix is None:
            return
        spin = getattr(self, f'{prefix}_instance_spin', None)
        if spin is None:
            return
        store = getattr(self, '_interpret_local_instance_by_method', None) or {}
        key = store_key or f'SurvivalLIME_{role}'
        saved = int(store.get(key, 1))
        saved = max(spin.minimum(), min(saved, spin.maximum()))
        if spin.value() != saved:
            spin.blockSignals(True)
            spin.setValue(saved)
            spin.blockSignals(False)
        self._sync_survlime_sample_id_display(role)

    def _feature_names_from_loaded_files(self) -> List[str]:
        path = (
            self.train_features_display.text().strip()
            if hasattr(self, 'train_features_display') else ''
        )
        if not path or not os.path.isfile(path):
            return []
        try:
            df = pd.read_csv(path, nrows=5)
            cols = [str(c).strip() for c in df.columns if str(c).strip()]
            return self._selectable_interpret_feature_names(
                cols,
                raw_columns=cols,
            )
        except Exception:
            return []

    def _feature_sample_frame_from_loaded_files(self):
        """Small train-CSV frame of picker columns for DR component-name lookup."""
        path = (
            self.train_features_display.text().strip()
            if hasattr(self, 'train_features_display') else ''
        )
        if not path or not os.path.isfile(path):
            return None
        try:
            df = pd.read_csv(path, nrows=8)
            names = self._selectable_interpret_feature_names(
                [str(c).strip() for c in df.columns if str(c).strip()],
                raw_columns=[str(c) for c in df.columns],
            )
            keep = [c for c in df.columns if str(c).strip() in set(names)]
            if not keep:
                return None
            return df[keep]
        except Exception:
            return None

    def _cached_pipeline_from_pkl(self):
        path = (
            self.pkl_file_display.text().strip()
            if hasattr(self, 'pkl_file_display') else ''
        )
        if not path or not os.path.isfile(path):
            return None
        cache = getattr(self, '_interpret_pkl_pipeline_cache', None)
        if isinstance(cache, dict) and cache.get('path') == path:
            return cache.get('model')
        model = None
        try:
            from shared.interpretability.interpretability_session import ModelHandler
            model = ModelHandler(path).load()
        except Exception:
            try:
                from shared.pipeline.pipeline_serialization import load_pipeline_pkl
                model, _warnings = load_pipeline_pkl(path)
            except Exception:
                return None
        self._interpret_pkl_pipeline_cache = {'path': path, 'model': model}
        return model

    def _pdp_ice_feature_names(self, interpret=None) -> List[str]:
        csv_names = self._feature_names_from_loaded_files()
        mode = self._current_gui_mode()
        if mode not in ('classification', 'regression'):
            return csv_names
        interpret = interpret if interpret is not None else self._interpret_obj_from_cache()
        pipe = getattr(interpret, 'pipeline_model', None) if interpret is not None else None
        if pipe is None:
            pipe = self._cached_pipeline_from_pkl()
        pkl_path = (
            self.pkl_file_display.text().strip()
            if hasattr(self, 'pkl_file_display') else ''
        )
        return classification_regression_pdp_ice_picker_names(
            pipeline=pipe,
            interpret=interpret,
            csv_names=csv_names,
            X_sample=self._feature_sample_frame_from_loaded_files(),
            pkl_path=pkl_path or None,
        )

    def _interpret_outcome_search_roots(self) -> List[str]:
        """Folders near loaded interpretability CSVs / Results for run-config lookup."""
        roots: List[str] = []
        for attr in (
            'train_features_display',
            'test_features_display',
            'external_features_display',
        ):
            widget = getattr(self, attr, None)
            if widget is None:
                continue
            text = widget.text().strip()
            if text:
                roots.append(text)
        parent = getattr(self, 'parent', None)
        if parent is not None:
            try:
                results_root = results_root_from_parent_gui(parent)
            except Exception:
                results_root = None
            if results_root:
                roots.append(str(results_root))
            output_dir = getattr(parent, 'output_dir', None) or getattr(
                parent, '_last_completed_output_dir', None,
            )
            if output_dir:
                roots.append(str(output_dir))
        return roots

    def _file_selection_outcome_names(self) -> List[str]:
        """Label / duration / event chosen in File Selection (any custom name)."""
        parent = getattr(self, 'parent', None)
        if parent is None:
            return []
        mode = self._current_gui_mode()
        names: List[str] = []
        if mode == 'survival':
            roles_getter = getattr(parent, 'get_survival_column_roles', None)
            if callable(roles_getter):
                try:
                    roles = roles_getter()
                except Exception:
                    roles = None
                if roles is not None:
                    for attr in ('duration_column', 'event_column'):
                        value = getattr(roles, attr, None) or ''
                        text = str(value).strip()
                        if text:
                            names.append(text)
            if not names:
                for attr in ('duration_column_combo', 'event_column_combo'):
                    combo = getattr(parent, attr, None)
                    if combo is not None:
                        text = combo.currentText().strip()
                        if text:
                            names.append(text)
        else:
            getter = getattr(parent, 'get_selected_label_column', None)
            if callable(getter):
                try:
                    label = getter()
                except Exception:
                    label = None
                if label:
                    names.append(str(label).strip())
            if not names:
                combo = getattr(parent, 'label_column_combo', None)
                if combo is not None:
                    text = combo.currentText().strip()
                    if text:
                        names.append(text)
        return [n for n in names if n]

    def _interpret_outcome_names_to_exclude(
        self,
        interpret=None,
        *,
        raw_columns=None,
    ) -> List[str]:
        """Outcome columns that must not appear in PDP/ICE feature pickers.

        Resolution order:
          1. File Selection label / duration / event (custom names supported)
          2. Loaded interpret session (``target_column`` / survival roles)
          3. ``*_run_config.json`` beside Results / selected-features CSVs
          4. For raw selected-features CSVs: appended target column inference
        """
        from shared.interpretability.interpretability_pipeline import (
            infer_selected_features_target_column,
            load_outcome_names_from_run_config,
            match_column_name,
        )

        exclude: List[str] = []
        mode = self._current_gui_mode()
        exclude.extend(self._file_selection_outcome_names())

        interpret = interpret if interpret is not None else self._interpret_obj_from_cache()
        if interpret is not None:
            for attr in ('target_column', 'duration_column', 'event_column'):
                value = getattr(interpret, attr, None)
                if value:
                    exclude.append(str(value).strip())

        exclude.extend(
            load_outcome_names_from_run_config(
                self._interpret_outcome_search_roots(),
                mode=mode,
            )
        )

        # Raw selected-features CSV still includes the appended target under its
        # original name (e.g. disease_percent). Infer it when no preferred name
        # matched the file columns yet.
        if raw_columns is not None and mode != 'survival':
            cols = [str(c) for c in raw_columns]
            matched = any(match_column_name(cols, name) for name in exclude)
            if not matched:
                inferred = infer_selected_features_target_column(cols)
                if inferred:
                    exclude.append(inferred)

        return list(dict.fromkeys(n for n in exclude if n))

    def _selectable_interpret_feature_names(
        self,
        names,
        interpret=None,
        *,
        raw_columns=None,
    ) -> List[str]:
        from shared.interpretability.interpretability_pipeline import filter_feature_picker_names

        return filter_feature_picker_names(
            names,
            extra_exclude=self._interpret_outcome_names_to_exclude(
                interpret,
                raw_columns=raw_columns,
            ),
            drop_outcome_aliases=self._current_gui_mode() == 'survival',
        )

    def _preferred_interpret_target_column(self) -> Optional[str]:
        """Best-known label/target name for classification/regression loading:
        the run's recorded target first, the current File Selection label only
        when no run config is found (it may belong to another dataset/run)."""
        from shared.interpretability.interpretability_pipeline import load_outcome_names_from_run_config

        cfg = load_outcome_names_from_run_config(
            self._interpret_outcome_search_roots(),
            mode=self._current_gui_mode(),
        )
        if cfg:
            return cfg[0]
        names = self._file_selection_outcome_names()
        return names[0] if names else None

    def _default_pdp_feature(self, interpret) -> str:
        if self._current_gui_mode() in ('classification', 'regression'):
            names = self._selectable_interpret_feature_names(
                self._pdp_ice_feature_names(interpret), interpret,
            )
            if interpret is not None and getattr(interpret, 'max_shap_feature', None):
                feat = str(interpret.max_shap_feature)
                if feat in names:
                    return feat
            try:
                if interpret is not None:
                    split = self._interpret_explain_split()
                    shap_values = None
                    if hasattr(interpret, 'get_shap_values_for_split'):
                        shap_values = interpret.get_shap_values_for_split(split)
                    if shap_values is None:
                        shap_values = getattr(interpret, 'shap_values', None)
                    X_ref, _ = self._interpret_X_y_for_split(interpret, split)
                    if shap_values is not None and hasattr(X_ref, 'columns'):
                        col_list = list(X_ref.columns)
                        mean_abs = np.abs(shap_values.values).mean(0)
                        order = np.argsort(mean_abs)[::-1]
                        for idx in order:
                            name = str(col_list[int(idx)])
                            if name in names:
                                return name
            except Exception:
                pass
            return names[0] if names else ''
        if interpret is None:
            names = self._feature_names_from_loaded_files()
            return names[0] if names else ''
        if getattr(interpret, 'max_shap_feature', None):
            feat = str(interpret.max_shap_feature)
            if not self._selectable_interpret_feature_names([feat], interpret):
                feat = ''
            else:
                return feat
        try:
            split = self._interpret_explain_split()
            shap_values = None
            if hasattr(interpret, 'get_shap_values_for_split'):
                shap_values = interpret.get_shap_values_for_split(split)
            if shap_values is None:
                shap_values = getattr(interpret, 'shap_values', None)
            X_ref, _ = self._interpret_X_y_for_split(interpret, split)
            if shap_values is not None and hasattr(X_ref, 'columns'):
                cols = self._selectable_interpret_feature_names(
                    list(X_ref.columns), interpret,
                )
                mean_abs = np.abs(shap_values.values).mean(0)
                order = np.argsort(mean_abs)[::-1]
                col_list = list(X_ref.columns)
                for idx in order:
                    name = str(col_list[int(idx)])
                    if name in cols:
                        return name
        except Exception:
            pass
        X_fb = self._interpret_feature_matrix(interpret)
        if X_fb is not None and hasattr(X_fb, 'columns'):
            cols = self._selectable_interpret_feature_names(
                list(X_fb.columns), interpret,
            )
            if cols:
                return cols[0]
        names = self._feature_names_from_loaded_files()
        return names[0] if names else ''

    def _populate_interpret_feature_combos(self, interpret=None) -> None:
        primary = getattr(self, 'interpret_pdp_feature_combo', None)
        secondary = getattr(self, 'interpret_pdp_feature2_combo', None)
        shap_dep = getattr(self, 'interpret_shap_dependence_feature_combo', None)
        shap_color = getattr(self, 'interpret_shap_dependence_color_combo', None)
        combos = [c for c in (primary, secondary, shap_dep) if c is not None]
        if not combos and shap_color is None:
            return
        interpret = interpret if interpret is not None else self._interpret_obj_from_cache()
        if self._current_gui_mode() in ('classification', 'regression'):
            names = self._selectable_interpret_feature_names(
                self._pdp_ice_feature_names(interpret), interpret,
            )
        else:
            X_feat = self._interpret_feature_matrix(interpret) if interpret is not None else None
            if X_feat is not None and hasattr(X_feat, 'columns'):
                names = self._selectable_interpret_feature_names(
                    [str(c) for c in X_feat.columns],
                    interpret,
                )
            else:
                names = self._feature_names_from_loaded_files()

        for combo in combos:
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            if names:
                combo.addItems(names)
                if current in names:
                    combo.setCurrentText(current)
            combo.blockSignals(False)

        if names:
            default = self._default_pdp_feature(interpret)
            if default and default in names:
                if primary is not None:
                    primary.setCurrentText(default)
                if shap_dep is not None:
                    shap_dep.setCurrentText(default)
            if secondary is not None:
                if len(names) >= 2:
                    primary_name = primary.currentText() if primary is not None else ''
                    second_default = names[1] if names[1] != primary_name else names[0]
                    secondary.setCurrentText(second_default)
                elif names:
                    secondary.setCurrentText(names[0])

        if shap_color is not None:
            current_color = shap_color.currentText()
            shap_color.blockSignals(True)
            shap_color.clear()
            shap_color.addItem(SHAP_DEPENDENCE_COLOR_AUTO_LABEL)
            shap_color.addItem(SHAP_DEPENDENCE_COLOR_NONE_LABEL)
            if names:
                shap_color.addItems(names)
            if current_color and shap_color.findText(current_color) >= 0:
                shap_color.setCurrentText(current_color)
            else:
                shap_color.setCurrentIndex(0)
            shap_color.blockSignals(False)

        self._populate_lime_class_combo(interpret)
        self._populate_shap_class_combo(interpret)
        self._sync_instance_spin_range(interpret)

    def _classification_class_labels(self, interpret=None) -> List[Any]:
        """Class labels aligned with ``predict_proba`` (prefer ``model.classes_``).

        Before Prepare Explainer, fall back to Results Class Names, then unique
        labels from loaded feature CSVs / the File Selection dataframe, so the
        Class label control can appear beside Prepare.
        """
        interpret = interpret if interpret is not None else self._interpret_obj_from_cache()
        model = getattr(interpret, 'model', None) if interpret is not None else None
        y_train = getattr(interpret, 'y_train', None) if interpret is not None else None
        y_test = getattr(interpret, 'y_test', None) if interpret is not None else None
        if SHAP_AVAILABLE:
            try:
                labels = resolve_classification_classes(model, y_train, y_test)
                if labels:
                    return list(labels)
            except Exception:
                pass
        for y_ref in (y_test, y_train):
            if y_ref is None:
                continue
            try:
                unique = pd.Series(y_ref).dropna().unique().tolist()
                if unique:
                    return sorted(unique, key=lambda x: str(x))
            except Exception:
                continue
        for getter in (
            self._class_labels_from_results,
            self._class_labels_from_feature_csvs,
            self._class_labels_from_parent_dataframe,
        ):
            try:
                labels = getter()
            except Exception:
                labels = []
            if labels:
                return list(labels)
        return []

    def _parse_results_class_names(self, data: Optional[dict]) -> List[Any]:
        """Prefer ``Class Names`` (proba column order) over display Class Labels."""
        if not isinstance(data, dict):
            return []
        for key in ('Class Names', 'class_names'):
            value = data.get(key)
            if value is None:
                continue
            if isinstance(value, str):
                text = value.strip()
                if not text:
                    continue
                try:
                    import ast
                    parsed = ast.literal_eval(text)
                    if isinstance(parsed, (list, tuple)):
                        value = parsed
                    else:
                        value = [p.strip() for p in text.split(',') if p.strip()]
                except Exception:
                    value = [p.strip() for p in text.split(',') if p.strip()]
            if isinstance(value, (list, tuple)) and len(value) > 0:
                return list(value)
        return []

    def _class_labels_from_results(self) -> List[Any]:
        if self._current_gui_mode() != 'classification':
            return []
        results_gui = getattr(self.parent, 'results_gui', None)
        if results_gui is None:
            return []
        try:
            pipeline_results = results_gui.load_pipeline_results(
                show_csv=True, show_json=False,
            )
        except Exception:
            return []
        if not pipeline_results:
            return []

        preferred_stem = self._interpret_combo_pipeline_stem(
            getattr(self, 'interpret_pipeline_combo', None),
        )
        fallback: List[Any] = []
        for result in pipeline_results:
            if result.get('type') != 'csv':
                continue
            data = result.get('data') or {}
            names = self._parse_results_class_names(data)
            if len(names) <= 2:
                continue
            stem = self._interpret_pipeline_stem_from_data(data)
            if preferred_stem and stem == preferred_stem:
                return names
            if not fallback:
                fallback = names
        return fallback

    def _class_labels_from_series_values(self, values) -> List[Any]:
        try:
            unique = pd.Series(values).dropna().unique().tolist()
        except Exception:
            return []
        if len(unique) <= 2:
            return []
        return sorted(unique, key=lambda x: str(x))

    def _class_labels_from_feature_csvs(self) -> List[Any]:
        if self._current_gui_mode() != 'classification':
            return []
        from shared.interpretability.interpretability_pipeline import (
            infer_selected_features_target_column,
            match_column_name,
        )

        preferred_names = self._file_selection_outcome_names()
        for attr in ('train_features_display', 'test_features_display'):
            widget = getattr(self, attr, None)
            if widget is None:
                continue
            path = widget.text().strip()
            if not path or not os.path.exists(path):
                continue
            try:
                frame = pd.read_csv(path, nrows=5000)
            except Exception:
                continue
            frame.columns = frame.columns.astype(str).str.strip()
            target_col = None
            for name in preferred_names:
                target_col = match_column_name(frame.columns, name)
                if target_col:
                    break
            if target_col is None:
                target_col = infer_selected_features_target_column(frame.columns)
            if not target_col or target_col not in frame.columns:
                continue
            labels = self._class_labels_from_series_values(frame[target_col])
            if labels:
                return labels
        return []

    def _class_labels_from_parent_dataframe(self) -> List[Any]:
        if self._current_gui_mode() != 'classification':
            return []
        parent = getattr(self, 'parent', None)
        if parent is None:
            return []
        df = getattr(parent, 'df', None)
        if df is None:
            return []
        label_col = None
        getter = getattr(parent, 'get_selected_label_column', None)
        if callable(getter):
            try:
                label_col = getter()
            except Exception:
                label_col = None
        if not label_col:
            names = self._file_selection_outcome_names()
            label_col = names[0] if names else None
        if not label_col or label_col not in df.columns:
            return []
        return self._class_labels_from_series_values(df[label_col])

    def _is_multiclass_for_interpret(self, interpret=None) -> bool:
        if self._current_gui_mode() != 'classification':
            return False
        if self._is_multiclass_classification_task():
            return True
        labels = self._classification_class_labels(interpret)
        return len(labels) > 2

    def _populate_class_combo(
        self,
        combo: Optional[QComboBox],
        label: Optional[QLabel],
        interpret=None,
        *,
        preferred_index: Optional[int] = None,
    ) -> None:
        if combo is None:
            return

        def _hide() -> None:
            combo.setVisible(False)
            if label is not None:
                label.setVisible(False)
            combo.clear()

        interpret = interpret if interpret is not None else self._interpret_obj_from_cache()
        gui_mode = self._current_gui_mode()
        if gui_mode == 'survival' or (
            interpret is not None and getattr(interpret, 'is_survival', False)
        ):
            _hide()
            return
        if not self._is_multiclass_for_interpret(interpret):
            _hide()
            return

        class_labels = self._class_combo_display_labels(
            self._classification_class_labels(interpret),
        )
        if not class_labels:
            _hide()
            return

        combo.setVisible(True)
        if label is not None:
            label.setVisible(True)
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(class_labels)
        if preferred_index is not None and 0 <= preferred_index < len(class_labels):
            combo.setCurrentIndex(preferred_index)
        elif current in class_labels:
            combo.setCurrentText(current)
        else:
            default_idx = 0
            if SHAP_AVAILABLE:
                try:
                    default_idx = int(default_shap_class_index(len(class_labels)))
                except Exception:
                    default_idx = 0
            combo.setCurrentIndex(max(0, min(default_idx, len(class_labels) - 1)))
        combo.blockSignals(False)

    def _class_combo_display_labels(self, codes) -> List[str]:
        """Combo text with the original class names from the run's class_label_map.json
        (``name (code)``); items stay in code order, selection is by index."""
        texts = [str(v) for v in codes]
        names = None
        try:
            from classification.classification_visualization import load_class_label_map
        except Exception:
            return texts
        seen = set()
        for root in self._interpret_outcome_search_roots():
            folder = root if os.path.isdir(root) else os.path.dirname(root)
            for _ in range(5):
                if not folder or folder in seen:
                    break
                seen.add(folder)
                payload = load_class_label_map(folder)
                if payload and payload.get('labels_by_code'):
                    names = list(payload['labels_by_code'])
                    break
                parent = os.path.dirname(folder)
                if parent == folder:
                    break
                folder = parent
            if names:
                break
        if not names or len(names) != len(texts):
            return texts
        out = []
        for code, text in zip(codes, texts):
            try:
                name = names[int(float(code))]
            except (TypeError, ValueError, IndexError):
                return texts
            out.append(text if str(name) == text else f'{name} ({text})')
        return out

    def _explained_class_title_suffix(self, interpret, class_idx) -> str:
        """`` (class=severe (2))`` for plot titles; binary explains the positive class
        (code 1) when no class is selected."""
        labels = self._classification_class_labels(interpret)
        if class_idx is None and len(labels) == 2:
            class_idx = 1
        if class_idx is None or not (0 <= int(class_idx) < len(labels)):
            return ''
        return f' (class={self._class_combo_display_labels(labels)[int(class_idx)]})'

    def _populate_lime_class_combo(self, interpret=None) -> None:
        self._populate_class_combo(
            getattr(self, 'interpret_lime_class_combo', None),
            getattr(self, 'interpret_lime_class_label', None),
            interpret,
        )

    def _populate_shap_class_combo(self, interpret=None) -> None:
        interpret = interpret if interpret is not None else self._interpret_obj_from_cache()
        preferred = None
        if interpret is not None:
            preferred = getattr(interpret, 'shap_class_index', None)
            if preferred is None:
                preferred = getattr(interpret, 'shap_values_class_index', None)
        self._populate_class_combo(
            getattr(self, 'interpret_shap_class_combo', None),
            getattr(self, 'interpret_shap_class_label', None),
            interpret,
            preferred_index=preferred,
        )

    def _refresh_class_label_combos(self, interpret=None) -> None:
        """Show Class label before Prepare when multi-class labels are known."""
        method = self._current_interpret_method()
        if method == 'LIME':
            self._populate_lime_class_combo(interpret)
        elif method in ('SHAP', 'Kernel SHAP'):
            self._populate_shap_class_combo(interpret)

    def _ui_shap_class_index(self) -> Optional[int]:
        """Selected SHAP class index from the Plot Configuration combo (pre-prepare OK)."""
        combo = getattr(self, 'interpret_shap_class_combo', None)
        if combo is None or not combo.isVisible() or combo.count() == 0:
            return None
        return int(combo.currentIndex())

    def _interpret_class_index_from_combo(self, combo, interpret) -> Optional[int]:
        if combo is None or not combo.isVisible() or combo.count() == 0:
            return None
        # Prefer combo index: items are listed in predict_proba / Class Names order.
        idx = int(combo.currentIndex())
        labels = self._classification_class_labels(interpret)
        if labels and 0 <= idx < len(labels):
            return idx
        label = combo.currentText()
        for i, value in enumerate(labels):
            if str(value) == label:
                return i
        return idx if combo.count() > 0 else None

    def _interpret_lime_class_index(self, interpret) -> Optional[int]:
        return self._interpret_class_index_from_combo(
            getattr(self, 'interpret_lime_class_combo', None),
            interpret,
        )

    def _interpret_shap_class_index(self, interpret) -> Optional[int]:
        idx = self._interpret_class_index_from_combo(
            getattr(self, 'interpret_shap_class_combo', None),
            interpret,
        )
        if idx is not None:
            return idx
        stored = getattr(interpret, 'shap_class_index', None)
        return int(stored) if stored is not None else None

    def _ensure_shap_values_for_selected_class(self, interpret) -> None:
        """Re-run SHAP when the selected class differs from cached values."""
        if getattr(interpret, 'gui_mode', None) != 'classification':
            return
        if getattr(interpret, 'is_survival', False):
            return
        if not hasattr(interpret, '_predict_for_shap'):
            return
        class_idx = self._interpret_shap_class_index(interpret)
        if class_idx is None:
            return
        current = getattr(interpret, 'shap_values_class_index', None)
        if (
            current is not None
            and int(current) == int(class_idx)
            and getattr(interpret, 'shap_values', None) is not None
        ):
            # Still require the active split to be present for the current class.
            split = self._interpret_explain_split()
            split_cls = (getattr(interpret, 'shap_class_index_by_split', None) or {}).get(split, current)
            if (
                self._interpret_has_shap_for_split(interpret, split)
                and split_cls is not None
                and int(split_cls) == int(class_idx)
            ):
                return
        interpret.shap_class_index = int(class_idx)
        # Class change invalidates previously prepared split caches.
        interpret.shap_values_by_split = {}
        interpret.shap_class_index_by_split = {}
        interpret.explain_split = self._interpret_explain_split()
        method = getattr(interpret, 'method', 'shap')
        if method == 'shap_kernel':
            interpret._run_shap_kernel()
        else:
            interpret._run_shap()

    def _interpret_pdp_primary_feature(self, interpret) -> str:
        combo = getattr(self, 'interpret_pdp_feature_combo', None)
        if self._current_gui_mode() in ('classification', 'regression'):
            names = self._selectable_interpret_feature_names(
                self._pdp_ice_feature_names(interpret), interpret,
            )
            if combo is not None and combo.currentText().strip():
                text = combo.currentText().strip()
                if text in names:
                    return text
            return names[0] if names else self._default_pdp_feature(interpret)
        if combo is not None and combo.currentText().strip():
            text = combo.currentText().strip()
            if self._selectable_interpret_feature_names([text], interpret):
                return text
        return self._default_pdp_feature(interpret)

    def _interpret_shap_dependence_feature(self, interpret) -> str:
        combo = getattr(self, 'interpret_shap_dependence_feature_combo', None)
        if combo is not None and combo.currentText().strip():
            text = combo.currentText().strip()
            if self._selectable_interpret_feature_names([text], interpret):
                return text
        return self._default_pdp_feature(interpret)

    def _interpret_shap_dependence_color_choice(self) -> str:
        combo = getattr(self, 'interpret_shap_dependence_color_combo', None)
        if combo is not None and combo.currentText().strip():
            return combo.currentText().strip()
        return SHAP_DEPENDENCE_COLOR_AUTO_LABEL

    def _interpret_pdp_secondary_feature(self, interpret, primary: str) -> str:
        combo = getattr(self, 'interpret_pdp_feature2_combo', None)
        if self._current_gui_mode() in ('classification', 'regression'):
            names = [
                n for n in self._selectable_interpret_feature_names(
                    self._pdp_ice_feature_names(interpret), interpret,
                )
                if n != primary
            ]
            if combo is not None and combo.currentText().strip():
                candidate = combo.currentText().strip()
                if candidate in names:
                    return candidate
            return names[0] if names else primary
        if combo is not None and combo.currentText().strip():
            candidate = combo.currentText().strip()
            if (
                candidate != primary
                and self._selectable_interpret_feature_names([candidate], interpret)
            ):
                return candidate
        X_feat = self._interpret_feature_matrix(interpret)
        if X_feat is not None and hasattr(X_feat, 'columns'):
            for name in self._selectable_interpret_feature_names(
                list(X_feat.columns), interpret,
            ):
                if str(name) != primary:
                    return str(name)
        names = self._feature_names_from_loaded_files()
        for name in names:
            if name != primary:
                return name
        return primary

    def _resolve_shap_values_and_X(self, interpret):
        """Return cached SHAP values and feature matrix for the selected explain split.

        Prefer ``shap_X_by_split`` / ``_X_for_explain_split`` so the feature matrix
        matches the SHAP matrix rows (Survival Kernel SHAP may subsample explain
        rows for speed).
        """
        split = self._interpret_explain_split()
        X_plot = None
        getter = getattr(interpret, '_X_for_explain_split', None)
        if callable(getter):
            try:
                X_plot = getter(split)
            except ValueError:
                X_plot = None
        if X_plot is None:
            by_x = getattr(interpret, 'shap_X_by_split', None) or {}
            X_plot = by_x.get(split)
        if X_plot is None:
            if split == 'train':
                X_plot = interpret.X_train
            elif split == 'external':
                X_plot = getattr(interpret, 'X_external', None)
                if X_plot is None:
                    raise ValueError(
                        "External selected-features data is not loaded. "
                        "Load the external CSV or switch Explain on to Test/Train.",
                    )
            else:
                X_plot = interpret.X_test
                if X_plot is None:
                    raise ValueError(
                        'No test selected-features data is loaded. '
                        'Explain on Train or External instead.',
                    )
        if hasattr(interpret, 'get_shap_values_for_split'):
            shap_values = interpret.get_shap_values_for_split(split)
        else:
            shap_values = None
            by_split = getattr(interpret, 'shap_values_by_split', None) or {}
            if by_split.get(split) is not None:
                shap_values = by_split[split]
            elif getattr(interpret, 'shap_values', None) is not None:
                prepared = (getattr(interpret, 'explain_split', 'test') or 'test').strip().lower()
                if SHAP_AVAILABLE:
                    prepared = Interpret.normalize_explain_split(prepared)
                else:
                    prepared = self._normalize_ui_split(prepared)
                if split == prepared:
                    shap_values = interpret.shap_values

        if shap_values is None:
            raise ValueError(
                f"SHAP values for '{split}' are not prepared. "
                f"Click {self._prepare_action_label()} with Explain on: {split.title()}.",
            )
        interpret.shap_values = shap_values
        interpret.explain_split = split
        if getattr(interpret, 'gui_mode', None) == 'classification':
            from shared.interpretability.interpretability_session import classification_plot_feature_matrix
            X_plot = classification_plot_feature_matrix(interpret, X_plot, split=split)
        elif getattr(interpret, 'gui_mode', None) == 'regression':
            from shared.interpretability.interpretability_session import regression_plot_feature_matrix
            X_plot = regression_plot_feature_matrix(interpret, X_plot, split=split)
        return shap_values, X_plot

    def _refresh_multiclass_interpretability_banner(self) -> None:
        """Keep the multi-class Interpretability banner hidden (Classification)."""
        banner = getattr(self, 'interpret_multiclass_banner', None)
        if banner is None:
            return
        # This alarm is not used by any task, so always leave the banner collapsed.
        banner.setVisible(False)
        banner.setText('')

    def _refresh_plot_config_panel(self, method: Optional[str] = None) -> None:
        method = method or self._current_interpret_method()
        panel = interpret_plot_config_panel(method)
        group = getattr(self, 'interpret_plot_config_group', None)
        if group is not None:
            group.setVisible(panel is not None)
        stack = getattr(self, 'interpret_plot_config_stack', None)
        page_idx = self._plot_config_page_for_method(method)
        if stack is not None and page_idx is not None:
            stack.setCurrentIndex(page_idx)
            stack.updateGeometry()
        # Survival can leave this disabled after the pre-pkl state; restore when usable.
        if hasattr(self, 'feature_count_spin') and method in (
            'SHAP', 'Kernel SHAP', 'SurvSHAP',
            'Cox Coefficients', 'AFT Acceleration Factors',
        ):
            descriptive = (
                getattr(self, '_survival_detected_model_name', None)
                and is_descriptive_survival_model_name(self._survival_detected_model_name)
            )
            self.feature_count_spin.setEnabled(not bool(descriptive))
        self._set_pdp_secondary_feature_visibility(method)
        self._set_perm_scoring_visibility()
        self._refresh_multiclass_interpretability_banner()
        if method in ('Partial Dependence Plot', 'ICE', 'SHAP', 'Kernel SHAP', 'LIME', 'SurvSHAP'):
            self._populate_interpret_feature_combos()
        if method in ('LIME', 'SurvivalLIME', 'SHAP', 'Kernel SHAP', 'SurvSHAP'):
            self._load_test_sample_ids_from_file()
            self._sync_instance_spin_range(self._interpret_obj_from_cache())
        if method == 'LIME':
            self._populate_lime_class_combo(self._interpret_obj_from_cache())
        if method in ('SHAP', 'Kernel SHAP'):
            self._populate_shap_class_combo(self._interpret_obj_from_cache())
        if method in ('Permutation Importance',):
            perm_combo = getattr(self, 'interpret_perm_split_combo', None)
            if perm_combo is not None and perm_combo.currentIndex() < 0:
                perm_combo.setCurrentIndex(0)
        self._sync_survshap_instance_placement(method)

    def _build_plot_config_page(self, layout: QHBoxLayout, widgets: List[QWidget]) -> None:
        """Lay out plot options so labels stay readable and combos/spins share free width."""
        layout.setSpacing(6)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        for widget in widgets:
            if isinstance(widget, QLabel):
                widget.setWordWrap(False)
                configure_flex_label(widget)
                widget.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
                layout.addWidget(widget, 0, Qt.AlignVCenter)
            elif isinstance(widget, QComboBox):
                configure_flex_combo(
                    widget, height=self._INTERPRET_CONTROL_HEIGHT, floor=COMBO_FLOOR,
                )
                layout.addWidget(widget, 1, Qt.AlignVCenter)
            elif isinstance(widget, QSpinBox):
                configure_flex_spin(
                    widget, height=self._INTERPRET_CONTROL_HEIGHT, min_width=SPIN_FLOOR,
                )
                layout.addWidget(widget, 1, Qt.AlignVCenter)
            elif isinstance(widget, QLineEdit):
                widget.setMinimumWidth(72)
                widget.setMinimumHeight(self._INTERPRET_CONTROL_HEIGHT)
                widget.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
                widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                layout.addWidget(widget, 1, Qt.AlignVCenter)
            else:
                layout.addWidget(widget, 0, Qt.AlignVCenter)

    def _set_pdp_secondary_feature_visibility(self, method: Optional[str]) -> None:
        """Show the second-feature control only for 2D PDP (hide for ICE)."""
        show_secondary = (method or '').strip() == 'Partial Dependence Plot'
        label = getattr(self, 'interpret_pdp_feature2_label', None)
        combo = getattr(self, 'interpret_pdp_feature2_combo', None)
        if label is not None:
            label.setVisible(show_secondary)
        if combo is not None:
            combo.setVisible(show_secondary)

    def create_interpretability_widget(self):
        """Create the interpretability analysis widget"""
        widget = QWidget()
        # Set size policy to make the widget stretchable
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)

        self.interpret_multiclass_banner = QLabel('')
        self.interpret_multiclass_banner.setWordWrap(True)
        self.interpret_multiclass_banner.setVisible(False)
        layout.addWidget(self.interpret_multiclass_banner)
        self._survival_detected_model_name = None

        self.survival_detected_model_label = QLabel('')
        self.survival_detected_model_label.setWordWrap(True)
        self.survival_detected_model_label.setVisible(False)
        layout.addWidget(self.survival_detected_model_label)

        self.survival_descriptive_warning = QLabel(DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE)
        self.survival_descriptive_warning.setWordWrap(True)
        self.survival_descriptive_warning.setVisible(False)
        layout.addWidget(self.survival_descriptive_warning)
        self._apply_interpret_banner_themes()
        
        # File Upload Section
        self.file_upload_group = QGroupBox('File Upload')
        self.file_upload_group.setObjectName('InterpretabilityFileUploadGroup')
        
        file_upload_layout = QVBoxLayout()
        file_upload_layout.setSpacing(self._FILE_UPLOAD_LAYOUT_SPACING)
        file_upload_layout.setContentsMargins(*self._FILE_UPLOAD_LAYOUT_MARGINS)

        file_field_label_font = QFont('Arial', 9, QFont.Bold)

        file_upload_grid = QGridLayout()
        file_upload_grid.setHorizontalSpacing(8)
        file_upload_grid.setVerticalSpacing(self._FILE_UPLOAD_LAYOUT_SPACING)
        file_upload_grid.setColumnStretch(1, 1)

        self.interpret_select_label = QLabel('Select Pipeline:')
        self.interpret_select_label.setObjectName('FieldLabel')
        self.interpret_select_label.setFont(file_field_label_font)
        self.interpret_select_label.setAlignment(Qt.AlignCenter)
        self.interpret_select_label.setMinimumWidth(self._FILE_UPLOAD_LABEL_WIDTH)
        self.interpret_select_label.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.interpret_select_label.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.interpret_select_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        self.interpret_pipeline_combo = QComboBox()
        self._configure_interpret_pipeline_combo(self.interpret_pipeline_combo)
        install_combo_popup_theme(self.interpret_pipeline_combo)

        self.interpret_load_files_btn = QPushButton('Load files')
        self._configure_file_upload_action_button(self.interpret_load_files_btn)
        self.interpret_load_files_btn.clicked.connect(self._load_interpret_pipeline_from_combo)

        file_upload_grid.addWidget(self.interpret_select_label, 0, 0)
        file_upload_grid.addWidget(self.interpret_pipeline_combo, 0, 1)
        file_upload_grid.addWidget(self.interpret_load_files_btn, 0, 2, Qt.AlignRight)

        pkl_label = QLabel('Model File (.pkl):')
        pkl_label.setFont(file_field_label_font)
        pkl_label.setAlignment(Qt.AlignCenter)
        pkl_label.setMinimumWidth(self._FILE_UPLOAD_LABEL_WIDTH)
        pkl_label.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        pkl_label.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        pkl_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        self.pkl_file_display = QLineEdit()
        self.pkl_file_display.setReadOnly(True)
        self.pkl_file_display.setPlaceholderText('Select trained model .pkl file...')
        self.pkl_file_display.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.pkl_file_display.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.pkl_file_display.setMinimumWidth(self._FILE_UPLOAD_PATH_MIN_WIDTH)
        self.pkl_file_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.browse_pkl_btn = QPushButton('Browse')
        self._configure_file_upload_action_button(self.browse_pkl_btn)
        self.browse_pkl_btn.clicked.connect(self.select_pkl_file)

        file_upload_grid.addWidget(pkl_label, 1, 0)
        file_upload_grid.addWidget(self.pkl_file_display, 1, 1)
        file_upload_grid.addWidget(self.browse_pkl_btn, 1, 2, Qt.AlignRight)

        train_label = QLabel('Training Set:')
        train_label.setFont(file_field_label_font)
        train_label.setAlignment(Qt.AlignCenter)
        train_label.setMinimumWidth(self._FILE_UPLOAD_LABEL_WIDTH)
        train_label.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        train_label.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        train_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        self.train_features_display = QLineEdit()
        self.train_features_display.setReadOnly(True)
        self.train_features_display.setPlaceholderText('Select training set file...')
        self.train_features_display.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.train_features_display.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.train_features_display.setMinimumWidth(self._FILE_UPLOAD_PATH_MIN_WIDTH)
        self.train_features_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.browse_train_btn = QPushButton('Browse')
        self._configure_file_upload_action_button(self.browse_train_btn)
        self.browse_train_btn.clicked.connect(self.select_train_features_file)

        file_upload_grid.addWidget(train_label, 2, 0)
        file_upload_grid.addWidget(self.train_features_display, 2, 1)
        file_upload_grid.addWidget(self.browse_train_btn, 2, 2, Qt.AlignRight)

        test_label = QLabel('Testing Set:')
        test_label.setFont(file_field_label_font)
        test_label.setAlignment(Qt.AlignCenter)
        test_label.setMinimumWidth(self._FILE_UPLOAD_LABEL_WIDTH)
        test_label.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        test_label.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        test_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        self.test_features_display = QLineEdit()
        self.test_features_display.setReadOnly(True)
        self.test_features_display.setPlaceholderText('Select testing set file...')
        self.test_features_display.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.test_features_display.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.test_features_display.setMinimumWidth(self._FILE_UPLOAD_PATH_MIN_WIDTH)
        self.test_features_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.browse_test_btn = QPushButton('Browse')
        self._configure_file_upload_action_button(self.browse_test_btn)
        self.browse_test_btn.clicked.connect(self.select_test_features_file)

        file_upload_grid.addWidget(test_label, 3, 0)
        file_upload_grid.addWidget(self.test_features_display, 3, 1)
        file_upload_grid.addWidget(self.browse_test_btn, 3, 2, Qt.AlignRight)

        external_label = QLabel('External Set:')
        external_label.setFont(file_field_label_font)
        external_label.setAlignment(Qt.AlignCenter)
        external_label.setMinimumWidth(self._FILE_UPLOAD_LABEL_WIDTH)
        external_label.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        external_label.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        external_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self._external_file_label = external_label

        self.external_features_display = QLineEdit()
        self.external_features_display.setReadOnly(True)
        self.external_features_display.setPlaceholderText(
            'Optional: selected features external.csv',
        )
        self.external_features_display.setMinimumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.external_features_display.setMaximumHeight(self._FILE_UPLOAD_ROW_HEIGHT)
        self.external_features_display.setMinimumWidth(self._FILE_UPLOAD_PATH_MIN_WIDTH)
        self.external_features_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.browse_external_btn = QPushButton('Browse')
        self._configure_file_upload_action_button(self.browse_external_btn)
        self.browse_external_btn.clicked.connect(self.select_external_features_file)

        file_upload_grid.addWidget(external_label, 4, 0)
        file_upload_grid.addWidget(self.external_features_display, 4, 1)
        file_upload_grid.addWidget(self.browse_external_btn, 4, 2, Qt.AlignRight)

        self._file_upload_labels = [pkl_label, train_label, test_label, external_label]

        self.clear_files_btn = QPushButton('Clear')
        self._configure_file_upload_action_button(self.clear_files_btn)
        self.clear_files_btn.clicked.connect(self.clear_interpretability_files)

        self.interpret_allow_schema_align_checkbox = QCheckBox(
            'Allow auto-align columns when train/test schemas differ (unsafe)',
        )
        self.interpret_allow_schema_align_checkbox.setChecked(False)
        self.interpret_allow_schema_align_checkbox.setToolTip(
            'When disabled (recommended), interpretability stops on schema mismatches. '
            'Enable only if you intentionally want to continue with shared columns only.',
        )

        clear_row = QHBoxLayout()
        clear_row.setContentsMargins(0, 0, 0, 0)
        clear_row.setSpacing(8)
        clear_row.addStretch(1)
        clear_row.addWidget(self.interpret_allow_schema_align_checkbox, 0, Qt.AlignVCenter)
        clear_row.addWidget(self.clear_files_btn, 0, Qt.AlignRight)
        file_upload_grid.addLayout(clear_row, 5, 0, 1, 3)

        file_upload_layout.addLayout(file_upload_grid)
        
        self.file_upload_group.setLayout(file_upload_layout)
        layout.addWidget(self.file_upload_group)
        self._apply_file_upload_theme()
        
        # Interpretability Method
        method_selection_group = QGroupBox('Interpretability Method')
        self.method_selection_group = method_selection_group
        method_layout = QHBoxLayout(method_selection_group)
        method_layout.setContentsMargins(*self._INTERPRET_CONTROLS_GROUP_MARGINS)
        method_layout.setSpacing(6)
        method_layout.setAlignment(Qt.AlignVCenter)

        self.method_combo = QComboBox()
        self.method_combo.setObjectName('InterpretabilityMethodCombo')
        configure_flex_combo(
            self.method_combo, height=self._INTERPRET_CONTROL_HEIGHT, floor=COMBO_FLOOR,
        )

        # Methods filled by update_for_mode()
        self.method_combo.addItems(self._methods_for_current_gui())
        install_combo_popup_theme(self.method_combo)

        self.method_combo.currentTextChanged.connect(self._on_interpret_method_changed)
        method_layout.addWidget(self.method_combo)

        # Info button for interpretability methods
        self.interpretability_info_btn = create_info_button(
            on_click=lambda: self.show_interpretability_method_info(self.method_combo.currentText()),
        )
        method_layout.addWidget(self.interpretability_info_btn)

        # Method-aware plot configuration
        feature_config_group = QGroupBox('Explainer Configuration')
        self.interpret_plot_config_group = feature_config_group
        feature_config_layout = QHBoxLayout(feature_config_group)
        feature_config_layout.setContentsMargins(*self._INTERPRET_CONTROLS_GROUP_MARGINS)
        feature_config_layout.setSpacing(0)
        feature_config_layout.setAlignment(Qt.AlignVCenter)

        self.interpret_plot_config_stack = _CurrentPageStackedWidget()
        self.interpret_plot_config_stack.setFixedHeight(self._INTERPRET_CONTROL_HEIGHT)
        self.interpret_plot_config_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # SHAP / Kernel SHAP
        shap_page = QWidget()
        shap_layout = QHBoxLayout(shap_page)
        # Top features to plot: a plot-render-time parameter, not part of the
        # explainer computation. It lives in the Global Explanations plot section
        # (see _place_top_features_controls / _park_top_features_controls), not
        # in Plot Configuration, so changing it never requires re-preparing.
        self._top_features_holder = QWidget(shap_page)
        prepare_park_holder(self._top_features_holder)
        self.interpret_top_features_label = QLabel('Top features to plot:')
        self.interpret_top_features_label.setObjectName('FieldLabel')
        self.feature_count_spin = QSpinBox()
        self.feature_count_spin.setRange(1, 150)
        self.feature_count_spin.setValue(20)
        self.feature_count_spin.valueChanged.connect(self._on_feature_count_changed)
        self._park_top_features_controls()
        self.interpret_explain_split_label = QLabel('Explain on:')
        self.interpret_explain_split_label.setObjectName('FieldLabel')
        self.interpret_explain_split_combo = QComboBox()
        self.interpret_explain_split_combo.addItems(['Test', 'Train'])
        install_combo_popup_theme(self.interpret_explain_split_combo)
        # Sizes off character count so 'External' always fits.
        self.interpret_explain_split_combo.setMinimumContentsLength(9)
        self.interpret_explain_split_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.interpret_explain_split_combo.setMaximumWidth(170)
        self.interpret_explain_split_combo.currentTextChanged.connect(
            self._on_explain_split_changed,
        )
        self.interpret_shap_class_label = QLabel('Class label:')
        self.interpret_shap_class_label.setObjectName('FieldLabel')
        self.interpret_shap_class_combo = QComboBox()
        install_combo_popup_theme(self.interpret_shap_class_combo)
        self.interpret_shap_class_label.setVisible(False)
        self.interpret_shap_class_combo.setVisible(False)
        self._shap_dependence_feature_holder = QWidget(shap_page)
        prepare_park_holder(self._shap_dependence_feature_holder)
        self.interpret_shap_dependence_feature_label = QLabel('Dependence feature:')
        self.interpret_shap_dependence_feature_label.setObjectName('FieldLabel')
        self.interpret_shap_dependence_feature_combo = QComboBox()
        install_combo_popup_theme(self.interpret_shap_dependence_feature_combo)
        self.interpret_shap_dependence_feature_combo.setToolTip(
            'Feature for the Dependence Scatter Plot: SHAP value (φ) vs this '
            'feature’s value. Colour is controlled separately by Color by.',
        )
        configure_flex_combo(
            self.interpret_shap_dependence_feature_combo,
            height=self._INTERPRET_CONTROL_HEIGHT,
            floor=COMBO_FLOOR,
        )
        configure_flex_label(self.interpret_shap_dependence_feature_label)
        self.interpret_shap_dependence_color_label = QLabel('Color by:')
        self.interpret_shap_dependence_color_label.setObjectName('FieldLabel')
        self.interpret_shap_dependence_color_combo = QComboBox()
        install_combo_popup_theme(self.interpret_shap_dependence_color_combo)
        self.interpret_shap_dependence_color_combo.addItem(SHAP_DEPENDENCE_COLOR_AUTO_LABEL)
        self.interpret_shap_dependence_color_combo.addItem(SHAP_DEPENDENCE_COLOR_NONE_LABEL)
        self.interpret_shap_dependence_color_combo.setToolTip(
            'Colour overlay for the Dependence Scatter Plot. Auto picks the strongest '
            'estimated interacting feature; None removes colour; or choose a feature.',
        )
        configure_flex_combo(
            self.interpret_shap_dependence_color_combo,
            height=self._INTERPRET_CONTROL_HEIGHT,
            floor=COMBO_FLOOR,
        )
        configure_flex_label(self.interpret_shap_dependence_color_label)
        self._park_shap_dependence_feature_controls()

        # ── Instance selector for SHAP Local Explanations ────────────────────
        # Parked in a hidden holder; injected into the "Local Explanations"
        # section grid the same way the dependence combo is injected into
        # "Dependence Scatter Plot".
        self._shap_instance_holder = QWidget(shap_page)
        prepare_park_holder(self._shap_instance_holder)
        self._shap_instance_in_plot_config = False
        self.interpret_shap_instance_label = QLabel('Instance:')
        self.interpret_shap_instance_label.setObjectName('FieldLabel')
        self.interpret_shap_instance_spin = QSpinBox()
        self.interpret_shap_instance_spin.setRange(1, 1)
        self.interpret_shap_instance_spin.setValue(1)
        self.interpret_shap_instance_spin.setToolTip(
            'Row index of the sample to explain (1-based). '
            'For SurvSHAP this is shared by Waterfall and Time-dependent SHAP(t) '
            'in Local Explanation. Stored independently per method.'
        )
        self.interpret_shap_instance_spin.setFixedHeight(self._INTERPRET_CONTROL_HEIGHT)
        self.interpret_shap_instance_spin.setMinimumWidth(70)
        self.interpret_shap_instance_spin.setAlignment(Qt.AlignCenter)
        self.interpret_shap_instance_spin.valueChanged.connect(
            self._on_interpret_instance_index_changed
        )
        self.interpret_shap_instance_sample_id_label = QLabel('ID:')
        self.interpret_shap_instance_sample_id_label.setObjectName('FieldLabel')
        self.interpret_shap_instance_sample_id_display = QLineEdit()
        self.interpret_shap_instance_sample_id_display.setReadOnly(True)
        self.interpret_shap_instance_sample_id_display.setPlaceholderText('—')
        self.interpret_shap_instance_sample_id_display.setMaximumWidth(160)
        configure_flex_label(self.interpret_shap_instance_label)
        self._park_shap_instance_controls()

        self._shap_plot_config_layout = shap_layout

        self._build_plot_config_page(
            shap_layout,
            [
                self.interpret_explain_split_label,
                self.interpret_explain_split_combo,
                self.interpret_shap_class_label,
                self.interpret_shap_class_combo,
            ],
        )
        # Generic floor clipped 'Explain on:' / 'External'; give both a real minimum.
        self.interpret_explain_split_label.setMinimumWidth(
            label_min_width('Explain on:', self.interpret_explain_split_label)
        )
        self.interpret_explain_split_combo.setMinimumWidth(
            combo_content_width(
                self.interpret_explain_split_combo, extra_items=['External'], padding=44,
            )
        )

        # LIME: Instance/ID live under Local Explanations (shared with SHAP).
        lime_page = QWidget()
        lime_layout = QHBoxLayout(lime_page)
        lime_split_label = QLabel('Explain on:')
        lime_split_label.setObjectName('FieldLabel')
        self.interpret_lime_split_combo = QComboBox()
        self.interpret_lime_split_combo.addItems(['Test', 'Train'])
        install_combo_popup_theme(self.interpret_lime_split_combo)
        self.interpret_lime_split_combo.currentTextChanged.connect(
            self._on_local_split_changed,
        )
        self.interpret_lime_class_label = QLabel('Class label:')
        self.interpret_lime_class_label.setObjectName('FieldLabel')
        self.interpret_lime_class_combo = QComboBox()
        install_combo_popup_theme(self.interpret_lime_class_combo)
        self.interpret_lime_class_label.setVisible(False)
        self.interpret_lime_class_combo.setVisible(False)
        self._build_plot_config_page(
            lime_layout,
            [
                lime_split_label,
                self.interpret_lime_split_combo,
                self.interpret_lime_class_label,
                self.interpret_lime_class_combo,
            ],
        )

        # SurvivalLIME: Explain on in Plot Configuration; Instance/ID per section row.
        survival_lime_page = QWidget()
        survival_lime_layout = QHBoxLayout(survival_lime_page)
        survlime_split_label = QLabel('Explain on:')
        survlime_split_label.setObjectName('FieldLabel')
        self.interpret_survlime_split_combo = QComboBox()
        self.interpret_survlime_split_combo.addItems(['Test', 'Train'])
        install_combo_popup_theme(self.interpret_survlime_split_combo)
        self.interpret_survlime_split_combo.currentTextChanged.connect(
            self._on_local_split_changed,
        )
        self._build_plot_config_page(
            survival_lime_layout,
            [
                survlime_split_label,
                self.interpret_survlime_split_combo,
            ],
        )

        def _init_survlime_instance_block(
            holder: QWidget,
            *,
            prefix: str,
            store_key: str,
            tooltip: str,
        ) -> None:
            label = QLabel('Instance:')
            label.setObjectName('FieldLabel')
            spin = QSpinBox()
            spin.setRange(1, 1)
            spin.setValue(1)
            spin.setToolTip(tooltip)
            spin.setFixedHeight(self._INTERPRET_CONTROL_HEIGHT)
            spin.setMinimumWidth(70)
            spin.setAlignment(Qt.AlignCenter)
            spin.valueChanged.connect(
                lambda value, key=store_key: self._on_survlime_instance_changed(key, value),
            )
            id_label = QLabel('ID:')
            id_label.setObjectName('FieldLabel')
            id_disp = QLineEdit()
            id_disp.setReadOnly(True)
            id_disp.setPlaceholderText('—')
            id_disp.setMaximumWidth(160)
            configure_flex_label(label)
            setattr(self, f'{prefix}_instance_label', label)
            setattr(self, f'{prefix}_instance_spin', spin)
            setattr(self, f'{prefix}_sample_id_label', id_label)
            setattr(self, f'{prefix}_sample_id_display', id_disp)
            holder_layout = QHBoxLayout(holder)
            holder_layout.setContentsMargins(0, 0, 0, 0)
            for widget in (label, spin, id_label, id_disp):
                holder_layout.addWidget(widget)
            prepare_park_holder(holder)

        self._survlime_native_instance_holder = QWidget(survival_lime_page)
        _init_survlime_instance_block(
            self._survlime_native_instance_holder,
            prefix='interpret_survlime_native',
            store_key='SurvivalLIME_native',
            tooltip=(
                'Row index for Local Cox Surrogate plots (1-based). '
                'Independent from Local Survival Plot and Local Tables.'
            ),
        )
        self._survlime_plot_instance_holder = QWidget(survival_lime_page)
        _init_survlime_instance_block(
            self._survlime_plot_instance_holder,
            prefix='interpret_survlime_plot',
            store_key='SurvivalLIME_local',
            tooltip=(
                'Row index for Local Survival Plot (1-based). '
                'Independent from Local Cox Surrogate and Local Tables.'
            ),
        )
        self._survlime_table_instance_holder = QWidget(survival_lime_page)
        _init_survlime_instance_block(
            self._survlime_table_instance_holder,
            prefix='interpret_survlime_table',
            store_key='SurvivalLIME_table',
            tooltip=(
                'Row index for Local Tables (1-based). '
                'Independent from Local Cox Surrogate and Local Survival Plot.'
            ),
        )

        # Permutation Importance
        perm_page = QWidget()
        perm_layout = QHBoxLayout(perm_page)
        perm_split_label = QLabel('Explain on:')
        perm_split_label.setObjectName('FieldLabel')
        self.interpret_perm_split_combo = QComboBox()
        self.interpret_perm_split_combo.addItems(['Train', 'Test'])
        install_combo_popup_theme(self.interpret_perm_split_combo)
        self.interpret_perm_scoring_label = QLabel('Scoring:')
        self.interpret_perm_scoring_label.setObjectName('FieldLabel')
        self.interpret_perm_scoring_combo = QComboBox()
        self.interpret_perm_scoring_combo.setToolTip(
            'Metric used to measure performance drop when shuffling each feature '
            '(regression only).',
        )
        install_combo_popup_theme(self.interpret_perm_scoring_combo)
        if SHAP_AVAILABLE:
            for label, scorer in regression_permutation_scorer_choices():
                self.interpret_perm_scoring_combo.addItem(label, scorer)
        else:
            self.interpret_perm_scoring_combo.addItem('R²', 'r2')
        self.interpret_perm_scoring_combo.setCurrentIndex(0)
        self._build_plot_config_page(
            perm_layout,
            [
                perm_split_label,
                self.interpret_perm_split_combo,
                self.interpret_perm_scoring_label,
                self.interpret_perm_scoring_combo,
            ],
        )
        self._set_perm_scoring_visibility()

        # PDP / ICE
        pdp_page = QWidget()
        pdp_layout = QHBoxLayout(pdp_page)
        pdp_feat_label = QLabel('Primary feature:')
        pdp_feat_label.setObjectName('FieldLabel')
        self.interpret_pdp_feature_combo = QComboBox()
        install_combo_popup_theme(self.interpret_pdp_feature_combo)
        self.interpret_pdp_feature2_label = QLabel('Second feature (2D PDP):')
        self.interpret_pdp_feature2_label.setObjectName('FieldLabel')
        self.interpret_pdp_feature2_combo = QComboBox()
        install_combo_popup_theme(self.interpret_pdp_feature2_combo)
        self._build_plot_config_page(
            pdp_layout,
            [
                pdp_feat_label,
                self.interpret_pdp_feature_combo,
                self.interpret_pdp_feature2_label,
                self.interpret_pdp_feature2_combo,
            ],
        )

        # Default / survival / no extra controls
        default_page = QWidget()
        default_layout = QHBoxLayout(default_page)
        default_layout.setContentsMargins(0, 0, 0, 0)
        default_layout.setAlignment(Qt.AlignVCenter)
        default_hint = QLabel('No plot-specific options for this method.')
        default_hint.setObjectName('FieldLabel')
        default_hint.setWordWrap(False)
        default_hint.setFixedHeight(self._INTERPRET_CONTROL_HEIGHT)
        default_hint.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        default_layout.addWidget(default_hint)
        default_layout.addStretch()

        for page in (shap_page, lime_page, perm_page, pdp_page, survival_lime_page, default_page):
            page.setMinimumHeight(self._INTERPRET_CONTROL_HEIGHT)
            page.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            page.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.interpret_plot_config_stack.addWidget(page)
        feature_config_layout.addWidget(self.interpret_plot_config_stack)

        method_selection_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        feature_config_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # Same row as Method + Plot Configuration (avoids stealing height from plots below).
        self.prepare_group = QGroupBox('Explainer Session')
        self.prepare_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        prepare_layout = QHBoxLayout(self.prepare_group)
        prepare_layout.setContentsMargins(*self._INTERPRET_CONTROLS_GROUP_MARGINS)
        prepare_layout.setSpacing(6)
        prepare_layout.setAlignment(Qt.AlignVCenter)

        self.prepare_explainer_btn = QPushButton('Prepare Explainer')
        configure_flex_button(
            self.prepare_explainer_btn,
            min_width=self._INTERPRET_PREPARE_BTN_MIN_WIDTH,
            height=self._INTERPRET_CONTROL_HEIGHT,
        )
        self.prepare_explainer_btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.prepare_explainer_btn.clicked.connect(self._on_prepare_explainer_clicked)
        prepare_layout.addWidget(self.prepare_explainer_btn, 0)

        self.prepare_progress_bar = QProgressBar()
        self.prepare_progress_bar.setMinimum(0)
        self.prepare_progress_bar.setMaximum(100)
        self.prepare_progress_bar.setValue(0)
        self.prepare_progress_bar.setTextVisible(True)
        configure_flex_progress_bar(
            self.prepare_progress_bar,
            min_width=self._INTERPRET_PREPARE_PROGRESS_FLOOR,
            height=self._INTERPRET_CONTROL_HEIGHT,
        )
        self.prepare_progress_bar.setMaximumWidth(self._INTERPRET_PREPARE_PROGRESS_MAX_WIDTH)
        prepare_layout.addWidget(self.prepare_progress_bar, 1)

        self.prepare_session_status_label = QLabel('Not prepared')
        self.prepare_session_status_label.setWordWrap(False)
        configure_flex_chip(
            self.prepare_session_status_label,
            min_width=100,
            height=self._INTERPRET_CONTROL_HEIGHT,
            max_height=self._INTERPRET_CONTROL_HEIGHT,
        )
        prepare_layout.addWidget(self.prepare_session_status_label, 1)

        self.save_survshap_btn = QPushButton('Save SHAP Values')
        configure_flex_button(
            self.save_survshap_btn,
            min_width=self._INTERPRET_PREPARE_BTN_MIN_WIDTH,
            height=self._INTERPRET_CONTROL_HEIGHT,
        )
        self.save_survshap_btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.save_survshap_btn.setVisible(False)
        self.save_survshap_btn.clicked.connect(self._on_save_survshap_values)
        prepare_layout.addWidget(self.save_survshap_btn, 0)

        self.load_survshap_btn = QPushButton('Load SHAP Values')
        configure_flex_button(
            self.load_survshap_btn,
            min_width=self._INTERPRET_PREPARE_BTN_MIN_WIDTH,
            height=self._INTERPRET_CONTROL_HEIGHT,
        )
        self.load_survshap_btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.load_survshap_btn.setVisible(False)
        self.load_survshap_btn.clicked.connect(self._on_load_survshap_values)
        prepare_layout.addWidget(self.load_survshap_btn, 0)

        # Kept for the theme and reset code that still style or clear it; not shown in the compact layout.
        self.prepare_status_label = QLabel('')
        self.prepare_status_label.setVisible(False)

        # Default page (all tasks / non-SurvSHAP): Method | Plot Configuration+Explainer Session.
        # prepare_group nests inside feature_config_group here (merged into one box:
        # Explain on + Prepare Explainer) with its own border/title blanked; SurvSHAP
        # mode below detaches it back out into its own standalone "Explainer Session"
        # box (title/border restored) beside the 2-row left column.
        self._blank_prepare_group_chrome()
        feature_config_layout.addWidget(self.prepare_group, 1)

        self._default_interpret_controls_page = QWidget()
        method_plot_row = QHBoxLayout(self._default_interpret_controls_page)
        method_plot_row.setContentsMargins(0, 0, 0, 0)
        method_plot_row.setSpacing(self._INTERPRET_CONTROLS_ROW_SPACING)
        method_plot_row.addWidget(method_selection_group, 1)
        method_plot_row.addWidget(feature_config_group, 5)
        self._method_config_row = method_plot_row
        self._default_method_plot_row = method_plot_row

        # SurvSHAP-only page (Survival Analysis): Method | Explainer Configuration
        # on row 1, Compute SurvSHAP(t) full-width below (see
        # _apply_survshap_interpret_controls_layout for ordering).
        self._survshap_interpret_controls_page = QWidget()
        survshap_page_v = QVBoxLayout(self._survshap_interpret_controls_page)
        survshap_page_v.setContentsMargins(0, 0, 0, 0)
        survshap_page_v.setSpacing(4)
        self._survshap_page_v = survshap_page_v

        self._survshap_method_plot_row_widget = QWidget()
        self._survshap_method_plot_row = QHBoxLayout(self._survshap_method_plot_row_widget)
        self._survshap_method_plot_row.setContentsMargins(0, 0, 0, 0)
        self._survshap_method_plot_row.setSpacing(self._INTERPRET_CONTROLS_ROW_SPACING)
        survshap_page_v.addWidget(self._survshap_method_plot_row_widget)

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
        self.interpretability_explanations_label = guide_label
        guide_layout.addWidget(guide_label)
        guide_layout.addStretch()
        guide_btn = QPushButton('Method Explanations')
        guide_btn.setObjectName('GuideActionButton')
        configure_flex_button(guide_btn, min_width=140, height=26)
        guide_btn.clicked.connect(self.show_interpretability_method_explanations)
        self.interpretability_explanations_btn = guide_btn
        guide_layout.addWidget(guide_btn)
        self.interpretability_explanations_bar = guide_bar
        layout.addWidget(guide_bar)
        self._refresh_interpretability_explanations_bar_for_mode()

        self._interpret_controls_stack = QStackedWidget()
        self._interpret_controls_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self._interpret_controls_stack.addWidget(self._default_interpret_controls_page)
        self._interpret_controls_stack.addWidget(self._survshap_interpret_controls_page)
        self._interpret_controls_survshap_active = False
        layout.addWidget(self._interpret_controls_stack)
        self._apply_prepare_session_theme()

        # SurvSHAP Explainer Configuration (Survival + SurvSHAP only).
        self.survshap_compute_group = QGroupBox('Explainer Configuration')
        self.survshap_compute_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._survshap_compute_options_store: Dict[str, Any] = {
            'use_all': False,
            'n_patients': 100,
            # Background / n_jobs are not user-editable but set automatically (see
            # resolve_survshap_n_train_samples / resolve_survshap_n_jobs).
            'n_train_samples': 100,
            'n_jobs': min(10, max(1, int(os.cpu_count() or 4))),
        }
        # Options on row 1; RSF/EST warning on its own line below (SurvSHAP only).
        survshap_opt_outer = QVBoxLayout(self.survshap_compute_group)
        survshap_opt_outer.setContentsMargins(*self._INTERPRET_CONTROLS_GROUP_MARGINS)
        survshap_opt_outer.setSpacing(2)
        survshap_opt_row = QHBoxLayout()
        survshap_opt_row.setContentsMargins(0, 0, 0, 0)
        survshap_opt_row.setSpacing(8)
        survshap_opt_row.setAlignment(Qt.AlignVCenter)
        self._survshap_opt_row = survshap_opt_row

        patients_label = QLabel('Samples:')
        patients_label.setObjectName('FieldLabel')
        configure_flex_label(patients_label)
        self.survshap_patients_all_radio = QRadioButton('All')
        self.survshap_patients_sample_radio = QRadioButton('Sample')
        self.survshap_patients_sample_radio.setChecked(True)
        self.survshap_patients_group = QButtonGroup(self.survshap_compute_group)
        self.survshap_patients_group.addButton(self.survshap_patients_all_radio, 0)
        self.survshap_patients_group.addButton(self.survshap_patients_sample_radio, 1)
        self.survshap_patients_all_radio.setToolTip(
            'Explain every row in the selected Explain-on split (can be slow for RSF).',
        )
        self.survshap_patients_sample_radio.setToolTip(
            'Explain a random subset of patients (faster; recommended for large cohorts).',
        )
        self.survshap_patients_group.buttonClicked.connect(self._on_survshap_compute_options_changed)

        sample_label = QLabel('Sample size:')
        sample_label.setObjectName('FieldLabel')
        configure_flex_label(sample_label)
        self.survshap_sample_size_spin = QSpinBox()
        self.survshap_sample_size_spin.setRange(1, 100000)
        self.survshap_sample_size_spin.setValue(100)
        self.survshap_sample_size_spin.setToolTip(
            'Number of Explain-on patients to explain when Sample is selected.',
        )
        configure_flex_spin(
            self.survshap_sample_size_spin,
            height=self._INTERPRET_CONTROL_HEIGHT,
            min_width=SPIN_FLOOR,
        )
        self.survshap_sample_size_spin.valueChanged.connect(self._on_survshap_compute_options_changed)

        self.survshap_rsf_warning_label = QLabel('')
        self.survshap_rsf_warning_label.setObjectName('FieldLabel')
        # One full-width line under the options row (SurvSHAP / RSF-EST only).
        self.survshap_rsf_warning_label.setWordWrap(False)
        self.survshap_rsf_warning_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.survshap_rsf_warning_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.survshap_rsf_warning_label.setVisible(False)

        for w in (
            patients_label,
            self.survshap_patients_all_radio,
            self.survshap_patients_sample_radio,
            sample_label,
            self.survshap_sample_size_spin,
        ):
            survshap_opt_row.addWidget(w, 0, Qt.AlignVCenter)
        survshap_opt_row.addStretch(1)
        survshap_opt_outer.addLayout(survshap_opt_row)
        survshap_opt_outer.addWidget(self.survshap_rsf_warning_label)
        # Shown beside Method (SurvSHAP only); see _apply_survshap_interpret_controls_layout.
        self.survshap_compute_group.setVisible(False)

        # Dynamic Plot Buttons Section
        self.plot_buttons_group = QGroupBox('Available Plots')
        
        # Create scroll area for plot buttons
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setStyleSheet(self._plot_buttons_scroll_style())
        
        # Container widget for plot buttons (vertical sections per plot group)
        self.plot_buttons_container = QWidget()
        self.plot_buttons_layout = QVBoxLayout(self.plot_buttons_container)
        self.plot_buttons_layout.setSpacing(self._PLOT_SECTIONS_LAYOUT_SPACING)
        self.plot_buttons_layout.setContentsMargins(*self._PLOT_BUTTONS_CONTAINER_MARGINS)
        
        scroll_area.setWidget(self.plot_buttons_container)
        
        plot_buttons_main_layout = QVBoxLayout()
        plot_buttons_main_layout.addWidget(scroll_area)
        self.plot_buttons_group.setLayout(plot_buttons_main_layout)
        
        layout.addWidget(self.plot_buttons_group)
        
        # Initialize with SHAP plots
        self.update_plot_buttons("SHAP")
        self._sync_prepare_explainer_ui()
        self.refresh_theme_styles()

        self.update_for_mode()
        self._wire_file_selection_outcome_combo_refresh()
        
        # Add the widget to the stacked widget
        self.parent.stacked_widget.addWidget(widget)
        
        return widget

    def _wire_file_selection_outcome_combo_refresh(self) -> None:
        """Refresh PDP/ICE feature pickers when File Selection label/roles change."""
        parent = getattr(self, 'parent', None)
        if parent is None:
            return
        combos = []
        for attr in (
            'label_column_combo',
            'duration_column_combo',
            'event_column_combo',
        ):
            combo = getattr(parent, attr, None)
            if combo is not None:
                combos.append(combo)
        for combo in combos:
            try:
                combo.currentTextChanged.disconnect(
                    self._on_file_selection_outcome_changed,
                )
            except TypeError:
                pass
            combo.currentTextChanged.connect(self._on_file_selection_outcome_changed)

    def _on_file_selection_outcome_changed(self, *_args) -> None:
        self._populate_interpret_feature_combos()

    def update_for_mode(self):
        """Refresh method list, hints, and plot buttons for the active pipeline mode.

        Saves/restores each task's files and UI independently. Explainer sessions
        remain cached per task until Clear (for that task) or app exit.
        """
        gui_mode = getattr(self.parent, 'current_mode', 'classification')
        self._switch_interpretability_mode_files(gui_mode)
        show_external = gui_mode != 'clustering'
        for attr in ('_external_file_label', 'external_features_display', 'browse_external_btn'):
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.setVisible(show_external)
        preferred = self._preferred_method_for_mode(gui_mode)
        try:
            if gui_mode == 'survival':
                self._refresh_interpret_pipeline_picker()
                self._update_survival_interpretability_ui(preferred_method=preferred)
                self._refresh_interpretability_explanations_bar_for_mode()
                self._restore_interpret_session_ui_for_current_mode()
                return

            if hasattr(self, 'survival_detected_model_label'):
                self.survival_detected_model_label.setVisible(False)
            if hasattr(self, 'survival_descriptive_warning'):
                self.survival_descriptive_warning.setVisible(False)

            if hasattr(self, 'pkl_file_display'):
                self.pkl_file_display.setPlaceholderText('Select trained model .pkl file...')
                self.train_features_display.setPlaceholderText('Select training features file...')
                if self._parent_used_train_on_all_data():
                    self.test_features_display.setPlaceholderText(
                        'Not required when training on all data — use External Features',
                    )
                    if hasattr(self, 'external_features_display'):
                        self.external_features_display.setPlaceholderText(
                            'Required: selected features external CSV',
                        )
                else:
                    self.test_features_display.setPlaceholderText('Select testing features file...')
                    if hasattr(self, 'external_features_display'):
                        self.external_features_display.setPlaceholderText(
                            'Optional: selected features external.csv',
                        )
            self._refresh_interpret_split_combos()

            if hasattr(self, 'method_combo'):
                self.method_combo.setEnabled(True)
            if hasattr(self, 'feature_count_spin'):
                self.feature_count_spin.setEnabled(True)

            if hasattr(self, 'method_combo'):
                self._refresh_method_combo(preferred_method=preferred)
            self._refresh_interpret_pipeline_picker()
            self._refresh_multiclass_interpretability_banner()
            self._refresh_interpretability_explanations_bar_for_mode()
            self._restore_interpret_session_ui_for_current_mode()
            self._refresh_class_label_combos()
        except Exception as exc:
            print(f'Error updating interpretability GUI for mode: {exc}')

    def _restore_interpret_session_ui_for_current_mode(self) -> None:
        """Re-bind feature/instance helpers from the cached session for this task."""
        method = self._current_interpret_method()
        if method and method not in (
            '',
            'No methods available',
            'Upload a .pkl file first',
            'No methods for this model',
            'Not available for descriptive models',
        ):
            cached = self.get_cached_interpret_session(
                self.build_interpret_session_key_from_ui(method),
            )
            if cached and cached.get('interpret') is not None:
                self._populate_interpret_feature_combos(cached.get('interpret'))
        self._sync_prepare_explainer_ui()

    def _update_survival_interpretability_ui(self, preferred_method: Optional[str] = None):
        """Survival-only UI refresh (classification/regression unchanged)."""
        if hasattr(self, 'pkl_file_display'):
            self.pkl_file_display.setPlaceholderText(
                'Select survival pipeline .pkl from search output (pkl_files/)...',
            )
            self.train_features_display.setPlaceholderText(
                'Select train selected-features CSV (includes duration/event)...',
            )
            self.test_features_display.setPlaceholderText(
                'Select test selected-features CSV (includes duration/event)...',
            )
        pkl_path = self.pkl_file_display.text().strip() if hasattr(self, 'pkl_file_display') else ''
        if pkl_path:
            self._on_survival_pkl_selected(
                pkl_path,
                show_dialog=False,
                preferred_method=preferred_method,
            )
        else:
            self._survival_detected_model_name = None
            self._update_survival_detected_model_label()
            self._populate_survival_method_combo(preferred_method=preferred_method)
            self._sync_interpret_files_to_mode_state('survival')

    def _update_survival_detected_model_label(self):
        if not hasattr(self, 'survival_detected_model_label'):
            return
        if self._survival_detected_model_name:
            model_label = abbreviate(self._survival_detected_model_name, category='survival')
            self.survival_detected_model_label.setText(
                f'Detected survival model: {model_label}',
            )
            self.survival_detected_model_label.setVisible(True)
        else:
            self.survival_detected_model_label.clear()
            self.survival_detected_model_label.setVisible(False)

    def _on_survival_pkl_selected(
        self,
        pkl_path: str,
        show_dialog: bool = True,
        preferred_method: Optional[str] = None,
    ):
        """Detect model from .pkl and fill the method combo with compatible XAI methods."""
        self._survival_detected_model_name = detect_survival_model_name_from_pkl(pkl_path)
        self._update_survival_detected_model_label()
        descriptive = (
            self._survival_detected_model_name
            and is_descriptive_survival_model_name(self._survival_detected_model_name)
        )
        if hasattr(self, 'survival_descriptive_warning'):
            self.survival_descriptive_warning.setVisible(bool(descriptive))
        if descriptive and show_dialog:
            QMessageBox.information(
                self.parent,
                'Descriptive Survival Model',
                DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE,
            )
        self._populate_survival_method_combo(preferred_method=preferred_method)
        self._sync_interpret_files_to_mode_state('survival')

    def _populate_survival_method_combo(self, preferred_method: Optional[str] = None):
        """Fill interpretability method combo for the detected survival model."""
        if not hasattr(self, 'method_combo'):
            return

        descriptive = (
            self._survival_detected_model_name
            and is_descriptive_survival_model_name(self._survival_detected_model_name)
        )
        if descriptive:
            self.method_combo.blockSignals(True)
            self.method_combo.clear()
            self.method_combo.addItem('Not available for descriptive models')
            self.method_combo.setEnabled(False)
            self.method_combo.blockSignals(False)
            if hasattr(self, 'plot_buttons_group'):
                self.plot_buttons_group.setEnabled(False)
            if hasattr(self, 'feature_count_spin'):
                self.feature_count_spin.setEnabled(False)
            self._clear_plot_buttons_layout()
            self.plot_buttons_group.setTitle('Interpretability not available')
            self._sync_survshap_compute_options_visibility('')
            return

        if not self._survival_detected_model_name:
            self.method_combo.blockSignals(True)
            self.method_combo.clear()
            self.method_combo.addItem('Upload a .pkl file first')
            self.method_combo.setEnabled(False)
            self.method_combo.blockSignals(False)
            if hasattr(self, 'plot_buttons_group'):
                self.plot_buttons_group.setEnabled(False)
            if hasattr(self, 'feature_count_spin'):
                self.feature_count_spin.setEnabled(False)
            self._clear_plot_buttons_layout()
            self.plot_buttons_group.setTitle('Available Plots')
            # Leave SurvSHAP-only control row so Method/Plot/Prepare stay visible.
            self._sync_survshap_compute_options_visibility('')
            return

        methods = interpretability_methods_for_survival_model(self._survival_detected_model_name)
        preferred = (preferred_method or self._preferred_method_for_mode('survival') or '').strip()
        if not preferred:
            preferred = self.method_combo.currentText()
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        if methods:
            self.method_combo.addItems(methods)
            if preferred in methods:
                self.method_combo.setCurrentText(preferred)
            else:
                self.method_combo.setCurrentIndex(0)
            self.method_combo.setEnabled(True)
            # Re-enable after the "upload .pkl first" / descriptive paths disabled it
            if hasattr(self, 'feature_count_spin'):
                self.feature_count_spin.setEnabled(True)
        else:
            self.method_combo.addItem('No methods for this model')
            self.method_combo.setEnabled(False)
            if hasattr(self, 'feature_count_spin'):
                self.feature_count_spin.setEnabled(False)
        self.method_combo.blockSignals(False)
        style_combo_popup_view(self.method_combo)

        if methods:
            self.update_plot_buttons(self.method_combo.currentText())
            self._refresh_plot_config_panel(self.method_combo.currentText())
        else:
            self._clear_plot_buttons_layout()
        self._sync_prepare_explainer_ui()

    def _park_top_features_controls(self) -> None:
        """Reparent the Top-features spinbox so plot-button rebuilds do not delete it."""
        holder = getattr(self, '_top_features_holder', None)
        label = getattr(self, 'interpret_top_features_label', None)
        spin = getattr(self, 'feature_count_spin', None)
        wrap = getattr(self, '_top_features_wrap', None)
        if holder is None:
            return
        for widget in (label, spin):
            park_widget(widget, holder)
        if wrap is not None:
            wrap.hide()
            wrap.deleteLater()
            self._top_features_wrap = None

    def _park_shap_dependence_feature_controls(self) -> None:
        """Reparent the dependence-feature combo so plot-button rebuilds do not delete it."""
        holder = getattr(self, '_shap_dependence_feature_holder', None)
        label = getattr(self, 'interpret_shap_dependence_feature_label', None)
        combo = getattr(self, 'interpret_shap_dependence_feature_combo', None)
        color_label = getattr(self, 'interpret_shap_dependence_color_label', None)
        color_combo = getattr(self, 'interpret_shap_dependence_color_combo', None)
        wrap = getattr(self, '_shap_dependence_feature_wrap', None)
        if holder is None:
            return
        # Restore shared defaults used by Classification / Regression SHAP Dependence.
        if label is not None:
            label.setText('Dependence feature:')
        if combo is not None:
            combo.setMaximumWidth(16777215)
            combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for widget in (label, combo, color_label, color_combo):
            park_widget(widget, holder)
        if wrap is not None:
            wrap.hide()
            wrap.deleteLater()
            self._shap_dependence_feature_wrap = None

    def _park_shap_instance_controls(self) -> None:
        """Reparent the SHAP instance spinbox so plot-button rebuilds do not delete it."""
        holder = getattr(self, '_shap_instance_holder', None)
        label = getattr(self, 'interpret_shap_instance_label', None)
        spin = getattr(self, 'interpret_shap_instance_spin', None)
        id_label = getattr(self, 'interpret_shap_instance_sample_id_label', None)
        id_disp = getattr(self, 'interpret_shap_instance_sample_id_display', None)
        wrap = getattr(self, '_shap_instance_wrap', None)
        if holder is None:
            return
        for widget in (label, spin, id_label, id_disp):
            park_widget(widget, holder)
        if wrap is not None:
            wrap.hide()
            wrap.deleteLater()
            self._shap_instance_wrap = None
        self._shap_instance_in_plot_config = False

    def _qt_widget_alive(self, widget) -> bool:
        """True if a Qt wrapper still points at a live C++ object."""
        if widget is None:
            return False
        try:
            import sip
            return not sip.isdeleted(widget)
        except (ImportError, TypeError, AttributeError):
            pass
        try:
            widget.isHidden()
            return True
        except RuntimeError:
            return False

    def _park_survlime_instance_controls(self, role: str) -> None:
        """Reparent SurvivalLIME Instance/ID widgets before plot-button rebuild."""
        holder_attr = {
            'native': '_survlime_native_instance_holder',
            'local': '_survlime_plot_instance_holder',
            'table': '_survlime_table_instance_holder',
        }.get(str(role))
        prefix = {
            'native': 'interpret_survlime_native',
            'local': 'interpret_survlime_plot',
            'table': 'interpret_survlime_table',
        }.get(str(role))
        if holder_attr is None or prefix is None:
            return
        holder = getattr(self, holder_attr, None)
        if holder is None or not self._qt_widget_alive(holder):
            return
        for suffix in (
            '_instance_label',
            '_instance_spin',
            '_sample_id_label',
            '_sample_id_display',
        ):
            attr = f'{prefix}{suffix}'
            widget = getattr(self, attr, None)
            if not self._qt_widget_alive(widget):
                setattr(self, attr, None)
                continue
            park_widget(widget, holder)

    def _park_all_survlime_instance_controls(self) -> None:
        for role in ('native', 'local', 'table'):
            self._park_survlime_instance_controls(role)

    def _place_survlime_instance_block(self, row_layout: QHBoxLayout, role: str) -> None:
        """SurvivalLIME section row with Instance and sample ID inline."""
        self._park_survlime_instance_controls(role)
        prefix = {
            'native': 'interpret_survlime_native',
            'local': 'interpret_survlime_plot',
            'table': 'interpret_survlime_table',
        }.get(str(role))
        store_key = {
            'native': 'SurvivalLIME_native',
            'local': 'SurvivalLIME_local',
            'table': 'SurvivalLIME_table',
        }.get(str(role))
        if prefix is None or store_key is None:
            return
        label = getattr(self, f'{prefix}_instance_label', None)
        spin = getattr(self, f'{prefix}_instance_spin', None)
        id_label = getattr(self, f'{prefix}_sample_id_label', None)
        id_disp = getattr(self, f'{prefix}_sample_id_display', None)
        if label is None or spin is None:
            return

        label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
        configure_flex_label(label)
        row_layout.addWidget(label, 0, Qt.AlignVCenter)
        configure_flex_spin(
            spin, height=self._INTERPRET_CONTROL_HEIGHT, min_width=SPIN_FLOOR,
        )
        row_layout.addWidget(spin, 0, Qt.AlignVCenter)

        if id_label is not None and id_disp is not None:
            id_label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            configure_flex_label(id_label)
            row_layout.addWidget(id_label, 0, Qt.AlignVCenter)
            id_disp.setMinimumWidth(72)
            id_disp.setMinimumHeight(self._INTERPRET_CONTROL_HEIGHT)
            id_disp.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            id_disp.setMaximumWidth(120)
            id_disp.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            row_layout.addWidget(id_disp, 0, Qt.AlignVCenter)
            id_label.show()
            id_disp.show()

        self._restore_survlime_instance_spin(role, store_key)
        label.show()
        spin.show()

    def _place_survlime_native_row(
        self,
        grid: QGridLayout,
        *,
        method: str,
        plots_enabled: bool,
        btn_index: int,
        plot_entries,
        col_span: int = 4,
    ) -> int:
        """Local Cox Surrogate: Instance, ID, Cox bar + coefficient table in one row."""
        wrap = QWidget()
        row_layout = QHBoxLayout(wrap)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)

        self._place_survlime_instance_block(row_layout, 'native')

        for plot_name, pid in (plot_entries or []):
            button = QPushButton(plot_name)
            button.setFixedSize(*self._plot_button_size_for_label(
                plot_name, compact=True, n_in_row=4,
            ))
            button.setToolTip(f'Open {plot_name}')
            button.setStyleSheet(
                brand_chart_button_qss(
                    btn_index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            button.setEnabled(plots_enabled)
            button.clicked.connect(
                lambda checked, plot_id=pid, meth=method: self.generate_interpretability_plot(
                    plot_id, meth,
                ),
            )
            row_layout.addWidget(button, 0, Qt.AlignVCenter)
            btn_index += 1

        row_layout.addStretch(1)
        wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        grid.addWidget(wrap, 0, 0, 1, max(1, int(col_span)))
        return btn_index

    def _place_shap_instance_in_plot_config(self) -> None:
        """SurvSHAP: put Instance/ID in Plot Configuration (applies to all SurvSHAP plots)."""
        layout = getattr(self, '_shap_plot_config_layout', None)
        label = getattr(self, 'interpret_shap_instance_label', None)
        spin = getattr(self, 'interpret_shap_instance_spin', None)
        id_label = getattr(self, 'interpret_shap_instance_sample_id_label', None)
        id_disp = getattr(self, 'interpret_shap_instance_sample_id_display', None)
        if layout is None or label is None or spin is None:
            return
        if getattr(self, '_shap_instance_in_plot_config', False):
            self._restore_local_instance_spin_for_method('SurvSHAP')
            label.show()
            spin.show()
            if id_label is not None:
                id_label.show()
            if id_disp is not None:
                id_disp.show()
            return
        self._park_shap_instance_controls()
        label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
        configure_flex_label(label)
        layout.addWidget(label, 0, Qt.AlignVCenter)
        configure_flex_spin(
            spin, height=self._INTERPRET_CONTROL_HEIGHT, min_width=SPIN_FLOOR,
        )
        layout.addWidget(spin, 0, Qt.AlignVCenter)
        if id_label is not None and id_disp is not None:
            id_label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            configure_flex_label(id_label)
            layout.addWidget(id_label, 0, Qt.AlignVCenter)
            id_disp.setMinimumWidth(72)
            id_disp.setMinimumHeight(self._INTERPRET_CONTROL_HEIGHT)
            id_disp.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            id_disp.setMaximumWidth(120)
            id_disp.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            layout.addWidget(id_disp, 0, Qt.AlignVCenter)
            id_label.show()
            id_disp.show()
        label.show()
        spin.show()
        self._shap_instance_in_plot_config = True
        self._restore_local_instance_spin_for_method('SurvSHAP')

    def _sync_survshap_instance_placement(self, method: Optional[str] = None) -> None:
        """SurvSHAP Instance/ID live in Local Explanation; other methods use their local section."""
        method = method or self._current_interpret_method()
        top_label = getattr(self, 'interpret_top_features_label', None)
        if method == 'SurvSHAP':
            if top_label is not None:
                top_label.setText('Top features to plot:')
            if getattr(self, '_shap_instance_in_plot_config', False):
                self._park_shap_instance_controls()
            self._set_shap_plot_config_labels_keep_text(False)
        else:
            if top_label is not None:
                top_label.setText('Top features to plot:')
            self._set_shap_plot_config_labels_keep_text(False)
            if getattr(self, '_shap_instance_in_plot_config', False):
                self._park_shap_instance_controls()
        if method != 'SurvivalLIME':
            self._park_all_survlime_instance_controls()
        self._sync_survshap_compute_options_visibility(method)

    def _survshap_compute_options_from_ui(self) -> Dict[str, Any]:
        """Current SurvSHAP Compute option values (Survival SurvSHAP only)."""
        store = getattr(self, '_survshap_compute_options_store', None)
        if not isinstance(store, dict):
            store = {
                'use_all': False,
                'n_patients': 100,
                'n_train_samples': 100,
                'n_jobs': 10,
            }
            self._survshap_compute_options_store = store
        use_all = False
        n_patients = int(store.get('n_patients', 100) or 100)
        # Background / n_jobs have no UI control, so always use the stored/auto default.
        n_train = int(store.get('n_train_samples', 100) or 100)
        n_jobs = int(store.get('n_jobs', 10) or 10)
        all_radio = getattr(self, 'survshap_patients_all_radio', None)
        sample_spin = getattr(self, 'survshap_sample_size_spin', None)
        if all_radio is not None:
            use_all = bool(all_radio.isChecked())
        if sample_spin is not None:
            n_patients = max(1, int(sample_spin.value()))
        return {
            'use_all': use_all,
            'n_patients': n_patients,
            'n_train_samples': n_train,
            'n_jobs': n_jobs,
        }

    def _survshap_thread_kwargs(self, method: Optional[str] = None) -> Dict[str, Any]:
        """Kwargs for InterpretabilityAnalysisThread SurvSHAP Compute options."""
        method = method or self._current_interpret_method()
        gui_mode = self._current_gui_mode()
        if gui_mode != 'survival' or method != 'SurvSHAP':
            return {}
        opts = self._survshap_compute_options_from_ui()
        return {
            'survshap_use_all': bool(opts['use_all']),
            'survshap_n_patients': int(opts['n_patients']),
            'survshap_n_train_samples': int(opts['n_train_samples']),
            'survshap_n_jobs': int(opts['n_jobs']),
        }

    def _on_survshap_compute_options_changed(self, *_args) -> None:
        """Persist SurvSHAP Compute options and refresh Prepare readiness."""
        if not hasattr(self, 'survshap_patients_sample_radio'):
            return
        opts = self._survshap_compute_options_from_ui()
        self._survshap_compute_options_store = dict(opts)
        sample_spin = getattr(self, 'survshap_sample_size_spin', None)
        if sample_spin is not None:
            sample_spin.setEnabled(not bool(opts['use_all']))
        self._sync_survshap_rsf_warning()
        self._sync_prepare_explainer_ui()

    def _sync_survshap_rsf_warning(self) -> None:
        label = getattr(self, 'survshap_rsf_warning_label', None)
        if label is None:
            return
        model_name = getattr(self, '_survival_detected_model_name', None)
        show = bool(
            self._current_gui_mode() == 'survival'
            and self._current_interpret_method() == 'SurvSHAP'
            and is_heavy_survshap_kernel_model(model_name),
        )
        if show:
            label.setText(
                'RSF / Extra Survival Trees: SurvSHAP(t) can take a long time '
                'on large cohorts — prefer Sample.',
            )
            label.setStyleSheet(f'color: {self._theme_tokens()["muted_text"]};')
            label.setVisible(True)
        else:
            label.clear()
            label.setVisible(False)

    @staticmethod
    def _detach_widget_from_layout(widget: QWidget) -> None:
        """Hide and remove from layout without promoting to a top-level window."""
        # Do not call setParent(None): that flashes a brief top-level window.
        detach_from_layout(widget)

    def _blank_prepare_group_chrome(self) -> None:
        """Hide Explainer Session's own border/title so it reads as part of the
        merged Plot Configuration box (default, non-SurvSHAP layout)."""
        group = getattr(self, 'prepare_group', None)
        if group is None:
            return
        group.setTitle('')
        group.setStyleSheet('QGroupBox { border: none; margin: 0; padding: 0; }')

    def _restore_plot_config_chrome(self) -> None:
        """Restore Explainer Configuration's own border/title (default, non-SurvSHAP layout)."""
        group = getattr(self, 'interpret_plot_config_group', None)
        if group is None:
            return
        group.setTitle('Explainer Configuration')
        group.setStyleSheet('')

    def _set_survshap_controls_compact(self, compact: bool) -> None:
        """Tighter group-box chrome for Survival SurvSHAP only; restore defaults otherwise."""
        margins = (
            self._SURVSHAP_CONTROLS_GROUP_MARGINS
            if compact
            else self._INTERPRET_CONTROLS_GROUP_MARGINS
        )
        object_name = 'CompactSectionGroup' if compact else ''
        for group in (
            getattr(self, 'method_selection_group', None),
            getattr(self, 'interpret_plot_config_group', None),
            getattr(self, 'prepare_group', None),
            getattr(self, 'survshap_compute_group', None),
        ):
            if group is None:
                continue
            group.setObjectName(object_name)
            group_layout = group.layout()
            if group_layout is not None:
                group_layout.setContentsMargins(*margins)
            style = group.style()
            if style is not None:
                style.unpolish(group)
                style.polish(group)
            group.update()
        self._set_survshap_prepare_session_widths(compact)

    def _set_survshap_prepare_session_widths(self, survshap_mode: bool) -> None:
        """
        Survival SurvSHAP only: shrink the progress bar so
        ``Computing SurvSHAP(t): ...`` stays fully readable, and keep
        Explainer Session compact (top-aligned, no tall empty card).
        """
        bar = getattr(self, 'prepare_progress_bar', None)
        status = getattr(self, 'prepare_session_status_label', None)
        prepare_g = getattr(self, 'prepare_group', None)
        if bar is None or status is None:
            return
        layout = prepare_g.layout() if prepare_g is not None else None
        if survshap_mode:
            bar.setMinimumWidth(self._SURVSHAP_PREPARE_PROGRESS_FLOOR)
            bar.setMaximumWidth(self._SURVSHAP_PREPARE_PROGRESS_MAX_WIDTH)
            bar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            status.setMinimumWidth(self._SURVSHAP_PREPARE_STATUS_MIN_WIDTH)
            status.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            status.setWordWrap(False)
            if layout is not None:
                layout.setContentsMargins(*self._SURVSHAP_CONTROLS_GROUP_MARGINS)
                layout.setSpacing(4)
                layout.setAlignment(Qt.AlignTop)
                layout.setStretchFactor(bar, 1)
                layout.setStretchFactor(status, 4)
            if prepare_g is not None:
                prepare_g.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
                prepare_g.setMinimumHeight(0)
                prepare_g.setMaximumHeight(16777215)
        else:
            configure_flex_progress_bar(
                bar,
                min_width=self._INTERPRET_PREPARE_PROGRESS_FLOOR,
                height=self._INTERPRET_CONTROL_HEIGHT,
            )
            bar.setMaximumWidth(self._INTERPRET_PREPARE_PROGRESS_MAX_WIDTH)
            status.setMinimumWidth(100)
            status.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            if layout is not None:
                layout.setContentsMargins(*self._INTERPRET_CONTROLS_GROUP_MARGINS)
                layout.setSpacing(6)
                layout.setAlignment(Qt.AlignVCenter)
                layout.setStretchFactor(bar, 1)
                layout.setStretchFactor(status, 2)
            if prepare_g is not None:
                prepare_g.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _place_survshap_explain_split_in_config(self) -> None:
        """SurvSHAP: move 'Explain on' from the shared shap_page into Explainer Configuration."""
        label = getattr(self, 'interpret_explain_split_label', None)
        combo = getattr(self, 'interpret_explain_split_combo', None)
        row = getattr(self, '_survshap_opt_row', None)
        compute_g = getattr(self, 'survshap_compute_group', None)
        if label is None or combo is None or row is None or compute_g is None:
            return
        if label.parentWidget() is compute_g:
            return
        shap_layout = getattr(self, '_shap_plot_config_layout', None)
        if shap_layout is not None:
            shap_layout.removeWidget(label)
            shap_layout.removeWidget(combo)
        row.insertWidget(0, label, 0)
        row.insertWidget(1, combo, 0)
        label.show()
        combo.show()

    def _restore_survshap_explain_split_in_plot_config(self) -> None:
        """Non-SurvSHAP: 'Explain on' lives back in the shared shap_page row."""
        label = getattr(self, 'interpret_explain_split_label', None)
        combo = getattr(self, 'interpret_explain_split_combo', None)
        shap_layout = getattr(self, '_shap_plot_config_layout', None)
        if label is None or combo is None or shap_layout is None:
            return
        row = getattr(self, '_survshap_opt_row', None)
        if row is not None:
            row.removeWidget(label)
            row.removeWidget(combo)
        shap_layout.insertWidget(0, label, 0)
        shap_layout.insertWidget(1, combo, 1)
        label.show()
        combo.show()

    def _apply_survshap_interpret_controls_layout(self, survshap_mode: bool) -> None:
        """
        Survival + SurvSHAP only: Method | Explainer Configuration (Explain on +
        Samples/Sample size + RSF warning) on row 1, Compute SurvSHAP(t) (button
        + progress + status) spanning the full row below. All other methods
        keep the default 3-column row (generic Explainer Configuration merged
        with Explainer Session instead).
        """
        stack = getattr(self, '_interpret_controls_stack', None)
        if stack is None:
            return
        survshap_mode = bool(survshap_mode)
        already = bool(getattr(self, '_interpret_controls_survshap_active', False))
        method_g = getattr(self, 'method_selection_group', None)
        plot_g = getattr(self, 'interpret_plot_config_group', None)
        prepare_g = getattr(self, 'prepare_group', None)
        compute_g = getattr(self, 'survshap_compute_group', None)
        if method_g is None or plot_g is None or prepare_g is None:
            return

        if already == survshap_mode:
            if compute_g is not None:
                compute_g.setVisible(survshap_mode)
            return

        default_row = getattr(self, '_default_method_plot_row', None)
        surv_mp = getattr(self, '_survshap_method_plot_row', None)
        page_v = getattr(self, '_survshap_page_v', None)
        if default_row is None or surv_mp is None or page_v is None:
            return

        if survshap_mode:
            for widget in (method_g, plot_g, prepare_g):
                self._detach_widget_from_layout(widget)
            surv_mp.addWidget(method_g, 1)
            if compute_g is not None:
                self._detach_widget_from_layout(compute_g)
                surv_mp.addWidget(compute_g, 3)
                compute_g.setVisible(True)
                self._place_survshap_explain_split_in_config()
            prepare_g.setTitle('Compute SurvSHAP(t)')
            prepare_g.setStyleSheet('')
            prepare_g.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            page_v.addWidget(prepare_g)
            # plot_g (generic Explainer Configuration) is replaced by compute_g here.
            for widget in (method_g, compute_g, prepare_g):
                if widget is not None:
                    widget.show()
            self._set_survshap_controls_compact(True)
            stack.setCurrentIndex(1)
        else:
            for widget in (method_g, plot_g, prepare_g):
                self._detach_widget_from_layout(widget)
            if compute_g is not None:
                self._detach_widget_from_layout(compute_g)
                compute_g.setVisible(False)
                self._restore_survshap_explain_split_in_plot_config()
            default_row.addWidget(method_g, 1)
            default_row.addWidget(plot_g, 5)
            self._restore_plot_config_chrome()
            plot_layout = plot_g.layout()
            if plot_layout is not None:
                plot_layout.addWidget(prepare_g, 1)
            self._blank_prepare_group_chrome()
            for group in (method_g, plot_g, prepare_g):
                group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                # hide() during detach must be undone after re-parenting into the layout.
                group.show()
            self._set_survshap_controls_compact(False)
            stack.setCurrentIndex(0)

        self._interpret_controls_survshap_active = survshap_mode

    def _sync_survshap_compute_options_visibility(self, method: Optional[str] = None) -> None:
        """Show Explainer Configuration (Samples/Sample size) only for Survival + SurvSHAP."""
        group = getattr(self, 'survshap_compute_group', None)
        if group is None:
            return
        method = method or self._current_interpret_method()
        visible = (
            self._current_gui_mode() == 'survival'
            and method == 'SurvSHAP'
        )
        self._apply_survshap_interpret_controls_layout(visible)
        group.setVisible(visible)
        if visible:
            # Restore widgets from store without treating restore as a user edit.
            store = getattr(self, '_survshap_compute_options_store', None) or {}
            all_radio = getattr(self, 'survshap_patients_all_radio', None)
            sample_radio = getattr(self, 'survshap_patients_sample_radio', None)
            sample_spin = getattr(self, 'survshap_sample_size_spin', None)
            use_all = bool(store.get('use_all', False))
            for w in (all_radio, sample_radio, sample_spin):
                if w is not None:
                    w.blockSignals(True)
            try:
                if all_radio is not None and sample_radio is not None:
                    all_radio.setChecked(use_all)
                    sample_radio.setChecked(not use_all)
                if sample_spin is not None:
                    sample_spin.setValue(int(store.get('n_patients', sample_spin.value()) or 100))
                    sample_spin.setEnabled(not use_all)
            finally:
                for w in (all_radio, sample_radio, sample_spin):
                    if w is not None:
                        w.blockSignals(False)
            self._sync_survshap_rsf_warning()
        else:
            warn = getattr(self, 'survshap_rsf_warning_label', None)
            if warn is not None:
                warn.clear()
                warn.setVisible(False)

    def _set_shap_plot_config_labels_keep_text(self, keep_full_text: bool) -> None:
        """Avoid clipping Plot Configuration field labels when SurvSHAP adds Instance/ID."""
        labels = [
            getattr(self, 'interpret_top_features_label', None),
            getattr(self, 'interpret_shap_instance_label', None),
            getattr(self, 'interpret_shap_instance_sample_id_label', None),
        ]
        for label in labels:
            if label is None:
                continue
            if keep_full_text:
                preferred = label_min_width(label.text() or '', label, floor=LABEL_FLOOR)
                label.setMinimumWidth(preferred)
                label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            else:
                configure_flex_label(label)
        # 'Explain on:' is excluded; it keeps its own permanent floor from construction.

    def _place_shap_instance_controls(self, grid: QGridLayout, *, row: int, column: int,
                                       col_span: int = 1) -> None:
        """Inject the instance spinbox + sample-ID display into the Local Explanations section."""
        if self._current_interpret_method() == 'SurvSHAP':
            # SurvSHAP Instance/ID live in Plot Configuration instead.
            return
        label = getattr(self, 'interpret_shap_instance_label', None)
        spin = getattr(self, 'interpret_shap_instance_spin', None)
        id_label = getattr(self, 'interpret_shap_instance_sample_id_label', None)
        id_disp = getattr(self, 'interpret_shap_instance_sample_id_display', None)
        if label is None or spin is None:
            return
        wrap = QWidget()
        wrap.setObjectName('InterpretabilityInstanceRow')
        row_layout = QHBoxLayout(wrap)
        row_layout.setContentsMargins(8, 2, 8, 2)
        row_layout.setSpacing(6)
        row_layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
        row_layout.addWidget(label, 0, Qt.AlignVCenter)
        row_layout.addWidget(spin, 0, Qt.AlignVCenter)
        if id_label is not None and id_disp is not None:
            id_label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            row_layout.addWidget(id_label, 0, Qt.AlignVCenter)
            row_layout.addWidget(id_disp, 0, Qt.AlignVCenter)
            id_label.show()
            id_disp.show()
        wrap.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._shap_instance_wrap = wrap
        grid.addWidget(wrap, row, column, 1, col_span, Qt.AlignLeft | Qt.AlignVCenter)
        self._restore_local_instance_spin_for_method()
        label.show()
        spin.show()
        wrap.show()

    @staticmethod
    def _is_local_explanations_section(section_title: str, plot_ids) -> bool:
        local_ids = {
            'shap_waterfall', 'shap_force', 'shap_decision',
            'kernel_shap_waterfall', 'kernel_shap_force', 'kernel_shap_decision',
            'survshap_waterfall', 'survshap_force', 'survshap_decision',
            'lime_local', 'lime_table',
        }
        if 'Local Explanation' in (section_title or ''):
            return True
        return any(pid in local_ids for pid in (plot_ids or ()))

    @staticmethod
    def _is_dependence_contribution_section(section_title: str, plot_ids) -> bool:
        if 'Dependence Scatter' in (section_title or '') or 'Dependence Contribution' in (section_title or ''):
            return True
        return any(
            pid in ('shap_pdp', 'kernel_shap_pdp', 'survshap_dependence')
            or str(pid).startswith('survshap_dependence@')
            or pid == '__survshap_dependence_horizon__'
            for pid in (plot_ids or ())
        )

    def _place_top_features_controls(
        self, grid: QGridLayout, *, row: int, column: int, col_span: int = 1,
        inline: bool = False,
    ) -> None:
        """Inject the Top-features spinbox into the Global Explanations section."""
        wrap = self._build_top_features_wrap(inline=inline)
        if wrap is None:
            return
        if inline:
            grid.addWidget(
                wrap, row, column, 1, max(1, int(col_span)),
                Qt.AlignLeft | Qt.AlignVCenter,
            )
        else:
            grid.addWidget(wrap, row, column, 1, max(1, int(col_span)))
        wrap.show()
        label = getattr(self, 'interpret_top_features_label', None)
        spin = getattr(self, 'feature_count_spin', None)
        if label is not None:
            label.show()
        if spin is not None:
            spin.show()

    def _build_top_features_wrap(self, *, inline: bool = False) -> Optional[QWidget]:
        """Build the Top-features label + spinbox row (reparents the shared widgets)."""
        label = getattr(self, 'interpret_top_features_label', None)
        spin = getattr(self, 'feature_count_spin', None)
        if label is None or spin is None:
            return None
        wrap = QWidget()
        wrap.setObjectName('InterpretabilityTopFeaturesRow')
        row_layout = QHBoxLayout(wrap)
        if inline:
            # Same row as Global Explanations plot buttons
            # (Classification / Regression SHAP / Kernel SHAP).
            row_layout.setContentsMargins(8, 0, 4, 0)
            wrap.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        else:
            row_layout.setContentsMargins(8, 2, 8, 6)
        row_layout.setSpacing(6)
        row_layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
        configure_flex_label(label)
        row_layout.addWidget(label, 0, Qt.AlignVCenter)
        configure_flex_spin(
            spin, height=self._INTERPRET_CONTROL_HEIGHT, min_width=SPIN_FLOOR,
        )
        row_layout.addWidget(spin, 0, Qt.AlignVCenter)
        if not inline:
            row_layout.addStretch(1)
        self._top_features_wrap = wrap
        return wrap

    def _place_shap_dependence_feature_controls(self, grid: QGridLayout, *, row: int, column: int) -> None:
        wrap = self._build_shap_dependence_feature_wrap()
        if wrap is None:
            return
        grid.addWidget(wrap, row, column)
        grid.setColumnStretch(column, 1)
        # Show only after parenting, to avoid top-level flashes at startup.
        label = getattr(self, 'interpret_shap_dependence_feature_label', None)
        combo = getattr(self, 'interpret_shap_dependence_feature_combo', None)
        color_label = getattr(self, 'interpret_shap_dependence_color_label', None)
        color_combo = getattr(self, 'interpret_shap_dependence_color_combo', None)
        wrap.show()
        if label is not None:
            label.show()
        if combo is not None:
            combo.show()
        if color_label is not None and color_combo is not None:
            color_label.show()
            color_combo.show()

    def _build_shap_dependence_feature_wrap(self) -> Optional[QWidget]:
        """Build the Dependence feature / Color-by control block (reparents shared widgets)."""
        label = getattr(self, 'interpret_shap_dependence_feature_label', None)
        combo = getattr(self, 'interpret_shap_dependence_feature_combo', None)
        color_label = getattr(self, 'interpret_shap_dependence_color_label', None)
        color_combo = getattr(self, 'interpret_shap_dependence_color_combo', None)
        if label is None or combo is None:
            return None
        wrap = QWidget()
        wrap.setObjectName('InterpretabilityDependenceFeatureRow')
        col_layout = QVBoxLayout(wrap)
        col_layout.setContentsMargins(0, 0, 0, 0)
        col_layout.setSpacing(4)

        feat_row = QHBoxLayout()
        feat_row.setContentsMargins(0, 0, 0, 0)
        feat_row.setSpacing(6)
        feat_row.setAlignment(Qt.AlignVCenter)
        label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
        feat_row.addWidget(label, 0, Qt.AlignVCenter)
        feat_row.addWidget(combo, 1, Qt.AlignVCenter)
        col_layout.addLayout(feat_row)

        if color_label is not None and color_combo is not None:
            color_row = QHBoxLayout()
            color_row.setContentsMargins(0, 0, 0, 0)
            color_row.setSpacing(6)
            color_row.setAlignment(Qt.AlignVCenter)
            color_label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            color_row.addWidget(color_label, 0, Qt.AlignVCenter)
            color_row.addWidget(color_combo, 1, Qt.AlignVCenter)
            col_layout.addLayout(color_row)
            color_label.hide()
            color_combo.hide()

        wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._shap_dependence_feature_wrap = wrap
        # Do not show() the wrap here: it has no parent until addWidget.
        # Showing a parentless wrap flashes a tiny top-level window at startup.
        label.hide()
        combo.hide()
        wrap.hide()
        return wrap

    def _survshap_section_pipe_label(self) -> QLabel:
        pipe = QLabel('|')
        pipe.setStyleSheet(
            self._interpretability_toolbar_label_style()
            + ' QLabel { color: #888888; font-weight: 600; padding: 0 4px; }'
        )
        pipe.setAlignment(Qt.AlignCenter)
        return pipe

    def _survshap_global_subpanel(self) -> QFrame:
        """One of three equal Global Explanation sub-layouts (Survival SurvSHAP only)."""
        t = self._theme_tokens()
        panel = QFrame()
        panel.setObjectName('SurvshapGlobalSubpanel')
        panel.setFrameShape(QFrame.StyledPanel)
        panel.setFrameShadow(QFrame.Plain)
        panel.setStyleSheet(
            f"""
            QFrame#SurvshapGlobalSubpanel {{
                background-color: {t['group_bg']};
                border: 1px solid {t['group_border']};
                border-radius: 8px;
            }}
            """
        )
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        return panel

    def _place_survshap_global_explanation_row(
        self,
        grid: QGridLayout,
        *,
        method: str,
        plots_enabled: bool,
        btn_index: int,
        heatmap_entry=None,
        lines_entry=None,
        col_span: int = 4,
    ) -> int:
        """Survival SurvSHAP Global Explanation: unboxed button row (Beeswarm,
        Bar, Heatmap, Lines) plus a boxed Feature/Dependence/Color panel."""
        outer = QWidget()
        outer_layout = QHBoxLayout(outer)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(8)

        # --- Unboxed button row: Beeswarm / Bar / Heatmap / Lines ---
        buttons_layout = QHBoxLayout()
        buttons_layout.setContentsMargins(0, 0, 0, 0)
        buttons_layout.setSpacing(8)

        def _make_horizon_button(index: int, label: str, tooltip: str, base: str) -> tuple:
            btn = QPushButton(label)
            btn.setFixedSize(*self._plot_button_size_for_label(
                label, compact=True, n_in_row=4,
            ))
            btn.setToolTip(tooltip)
            btn.setStyleSheet(
                brand_chart_button_qss(
                    index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            btn.setEnabled(plots_enabled)

            def _open(_checked=False, meth=method, base=base) -> None:
                self.generate_interpretability_plot(f'{base}_integrated', meth)

            btn.clicked.connect(_open)
            return btn, index + 1

        beeswarm_btn, btn_index = _make_horizon_button(
            btn_index, 'Beeswarm Plot',
            'Beeswarm for the selected evaluation horizon, or Integrated '
            '(mean SHAP over horizons)',
            'survshap_summary',
        )
        buttons_layout.addWidget(beeswarm_btn, 0, Qt.AlignVCenter)
        bar_btn, btn_index = _make_horizon_button(
            btn_index, 'Bar Plot',
            'Global mean(|SHAP|) ranking for the selected evaluation horizon, or '
            'Integrated (mean SHAP over horizons) — same values as Beeswarm, '
            'collapsed across instances and sign.',
            'survshap_global_bar',
        )
        buttons_layout.addWidget(bar_btn, 0, Qt.AlignVCenter)

        def _add_static_plot_button(plot_name: str, pid: str, index: int) -> int:
            button = QPushButton(plot_name)
            button.setFixedSize(*self._plot_button_size_for_label(
                plot_name, compact=True, n_in_row=4,
            ))
            button.setToolTip(f'Open {plot_name}')
            button.setStyleSheet(
                brand_chart_button_qss(
                    index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            button.setEnabled(plots_enabled)
            button.clicked.connect(
                lambda checked, plot_id=pid, meth=method: self.generate_interpretability_plot(
                    plot_id, meth,
                ),
            )
            buttons_layout.addWidget(button, 0, Qt.AlignVCenter)
            return index + 1

        if heatmap_entry is not None:
            btn_index = _add_static_plot_button(heatmap_entry[0], heatmap_entry[1], btn_index)
        if lines_entry is not None:
            btn_index = _add_static_plot_button(lines_entry[0], lines_entry[1], btn_index)
        buttons_layout.addStretch(1)
        outer_layout.addLayout(buttons_layout, 1)

        # --- Right sub-layout: Feature + Show Plot / Color by ---
        right = self._survshap_global_subpanel()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(4)

        label = getattr(self, 'interpret_shap_dependence_feature_label', None)
        combo = getattr(self, 'interpret_shap_dependence_feature_combo', None)
        color_label = getattr(self, 'interpret_shap_dependence_color_label', None)
        color_combo = getattr(self, 'interpret_shap_dependence_color_combo', None)

        wrap = QWidget()
        wrap.setObjectName('InterpretabilityDependenceFeatureRow')
        wrap_layout = QVBoxLayout(wrap)
        wrap_layout.setContentsMargins(0, 0, 0, 0)
        wrap_layout.setSpacing(4)

        if label is not None and combo is not None:
            label.setText('Feature:')
            label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            combo.setMaximumWidth(140)
            combo.setMinimumWidth(90)
            combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

            feat_row = QHBoxLayout()
            feat_row.setContentsMargins(0, 0, 0, 0)
            feat_row.setSpacing(6)
            feat_row.addWidget(label, 0, Qt.AlignVCenter)
            feat_row.addWidget(combo, 0, Qt.AlignVCenter)

            show_label = 'Dependence Plot'
            dep_btn = QPushButton(show_label)
            dep_btn.setFixedSize(*self._plot_button_size_for_label(
                show_label, compact=True, n_in_row=3,
            ))
            dep_btn.setToolTip(
                'Dependence scatter using SHAP values averaged over evaluation '
                'horizons (same probability scale as a single-horizon Summary)'
            )
            dep_btn.setStyleSheet(
                brand_chart_button_qss(
                    btn_index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            dep_btn.setEnabled(plots_enabled)
            dep_btn.clicked.connect(
                lambda checked, meth=method: self.generate_interpretability_plot(
                    'survshap_dependence', meth,
                ),
            )
            feat_row.addWidget(dep_btn, 0, Qt.AlignVCenter)
            feat_row.addStretch(1)
            wrap_layout.addLayout(feat_row)
            btn_index += 1

        if color_label is not None and color_combo is not None:
            color_row = QHBoxLayout()
            color_row.setContentsMargins(0, 0, 0, 0)
            color_row.setSpacing(6)
            color_label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            color_row.addWidget(color_label, 0, Qt.AlignVCenter)
            color_row.addWidget(color_combo, 1, Qt.AlignVCenter)
            wrap_layout.addLayout(color_row)

        wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._shap_dependence_feature_wrap = wrap
        wrap.hide()
        right_layout.addWidget(wrap)
        wrap.show()
        if label is not None:
            label.show()
        if combo is not None:
            combo.show()
        if color_label is not None and color_combo is not None:
            color_label.show()
            color_combo.show()
        right_layout.addStretch(1)

        outer_layout.addWidget(right, 1)

        outer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        grid.addWidget(outer, 0, 0, 1, max(1, int(col_span)))
        return btn_index

    def _place_survshap_local_instance_block(self, row_layout: QHBoxLayout) -> None:
        """SurvSHAP Local Explanation: shared Instance/ID (Waterfall and Time-dependent SHAP(t))."""
        self._park_shap_instance_controls()
        label = getattr(self, 'interpret_shap_instance_label', None)
        spin = getattr(self, 'interpret_shap_instance_spin', None)
        id_label = getattr(self, 'interpret_shap_instance_sample_id_label', None)
        id_disp = getattr(self, 'interpret_shap_instance_sample_id_display', None)
        if label is None or spin is None:
            return

        label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
        configure_flex_label(label)
        row_layout.addWidget(label, 0, Qt.AlignVCenter)
        configure_flex_spin(
            spin, height=self._INTERPRET_CONTROL_HEIGHT, min_width=SPIN_FLOOR,
        )
        row_layout.addWidget(spin, 0, Qt.AlignVCenter)

        if id_label is not None and id_disp is not None:
            id_label.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            configure_flex_label(id_label)
            row_layout.addWidget(id_label, 0, Qt.AlignVCenter)
            id_disp.setMinimumWidth(72)
            id_disp.setMinimumHeight(self._INTERPRET_CONTROL_HEIGHT)
            id_disp.setMaximumHeight(self._INTERPRET_CONTROL_HEIGHT)
            id_disp.setMaximumWidth(120)
            id_disp.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            row_layout.addWidget(id_disp, 0, Qt.AlignVCenter)
            id_label.show()
            id_disp.show()

        self._shap_instance_in_plot_config = False
        self._sync_instance_spin_range(self._interpret_obj_from_cache())
        self._restore_local_instance_spin_for_method('SurvSHAP')
        label.show()
        spin.show()

    def _place_survshap_local_explanation_row(
        self,
        grid: QGridLayout,
        *,
        method: str,
        plots_enabled: bool,
        btn_index: int,
        native_lines_entry=None,
        col_span: int = 4,
    ) -> int:
        """Survival SurvSHAP Local Explanation: Instance/ID, Bar Plot, Waterfall
        Plot, Time-dependent SHAP(t), unboxed in one row."""
        outer = QWidget()
        outer_layout = QHBoxLayout(outer)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(8)

        self._place_survshap_local_instance_block(outer_layout)

        # Opens at the first horizon; Time is changed in the plot popup itself.
        default_horizons = self._survshap_horizon_days_for_combo()
        default_local_days = float(default_horizons[0]) if default_horizons else 365.0

        def _make_local_horizon_button(index: int, label: str, tooltip: str, base: str) -> tuple:
            btn = QPushButton(label)
            btn.setFixedSize(*self._plot_button_size_for_label(
                label, compact=True, n_in_row=3,
            ))
            btn.setToolTip(tooltip)
            btn.setStyleSheet(
                brand_chart_button_qss(
                    index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            btn.setEnabled(plots_enabled)

            def _open(_checked=False, meth=method, base=base, days=default_local_days) -> None:
                plot_id = encode_horizon_plot_id(base, days)
                self.generate_interpretability_plot(plot_id, meth)

            btn.clicked.connect(_open)
            return btn, index + 1

        local_bar_btn, btn_index = _make_local_horizon_button(
            btn_index, 'Bar Plot',
            'Signed SHAP contribution per feature for this instance, at the '
            'selected evaluation horizon — same data as Waterfall, as a bar chart.',
            'survshap_local_bar',
        )
        outer_layout.addWidget(local_bar_btn, 0, Qt.AlignVCenter)
        waterfall_btn, btn_index = _make_local_horizon_button(
            btn_index, 'Waterfall Plot',
            'Waterfall plot for the selected evaluation horizon',
            'survshap_waterfall',
        )
        outer_layout.addWidget(waterfall_btn, 0, Qt.AlignVCenter)

        if native_lines_entry is not None:
            plot_name, pid = native_lines_entry
            native_btn = QPushButton(plot_name)
            native_btn.setFixedSize(*self._plot_button_size_for_label(
                plot_name, compact=True, n_in_row=4,
            ))
            native_btn.setToolTip(f'Open {plot_name}')
            native_btn.setStyleSheet(
                brand_chart_button_qss(
                    btn_index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            native_btn.setEnabled(plots_enabled)
            native_btn.clicked.connect(
                lambda checked, plot_id=pid, meth=method: self.generate_interpretability_plot(
                    plot_id, meth,
                ),
            )
            outer_layout.addWidget(native_btn, 0, Qt.AlignVCenter)
            btn_index += 1

        outer_layout.addStretch(1)

        outer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        grid.addWidget(outer, 0, 0, 1, max(1, int(col_span)))
        return btn_index

    def _clear_plot_buttons_layout(self) -> None:
        self._park_top_features_controls()
        self._park_shap_dependence_feature_controls()
        self._park_shap_instance_controls()
        self._park_all_survlime_instance_controls()
        layout = getattr(self, 'plot_buttons_layout', None)
        if layout is None:
            return
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # Hide and deleteLater; setParent(None) flashes a top-level window.
                widget.hide()
                widget.deleteLater()

    def _interpret_eval_times_for_plots(self):
        """Day horizons for dynamic SurvSHAP / SurvivalLIME / PDP / ICE buttons."""
        if self._current_gui_mode() != 'survival':
            return None
        interpret = None
        method = self._current_interpret_method()
        if method and method != 'No methods available':
            try:
                cached = self.get_cached_interpret_session(
                    self.build_interpret_session_key_from_ui(method),
                )
                if cached:
                    interpret = cached.get('interpret')
            except Exception:
                interpret = None
        if interpret is None:
            interpret = getattr(self, 'interpret_obj', None)

        duration = getattr(interpret, 'duration_train', None) if interpret is not None else None
        try:
            if hasattr(self, 'resolve_interpret_eval_times'):
                times = self.resolve_interpret_eval_times(
                    interpret=interpret,
                    duration_train=duration,
                )
                if times is not None:
                    return times
        except Exception:
            pass
        if interpret is not None:
            return getattr(interpret, 'eval_times', None)
        return None

    def _plot_config_lookup(
        self,
        method: str,
        gui_mode: Optional[str] = None,
    ) -> Dict[str, Tuple[str, str, str, str]]:
        gui_mode = gui_mode or getattr(self.parent, 'current_mode', 'classification')
        eval_times = self._interpret_eval_times_for_plots() if gui_mode == 'survival' else None
        return {
            plot_id: (label, color, icon, plot_id)
            for label, color, icon, plot_id in get_plot_configs(
                method, gui_mode, eval_times=eval_times,
            )
        }

    def _interpretability_popup_title(self, method: str, plot_id: str) -> str:
        gui_mode = getattr(self.parent, 'current_mode', 'classification')
        return interpretability_popup_title(method, plot_id, gui_mode)

    def _survshap_horizon_days_for_combo(self):
        """Evaluation horizons (days) for SurvSHAP Summary / Waterfall time combos."""
        times = self._interpret_eval_times_for_plots()
        try:
            return list(select_interpret_plot_horizons(times, max_buttons=5))
        except Exception:
            return list(select_interpret_plot_horizons(None, max_buttons=5))

    def _place_survshap_horizon_action_row(
        self,
        grid: QGridLayout,
        *,
        row: int,
        method: str,
        base: str,
        button_text: str,
        plots_enabled: bool,
        btn_index: int,
        col_span: int = 4,
        extra_plot_entries=None,
        extra_horizon_actions=None,
        row_spacing: int = 8,
        survlime_role: Optional[str] = None,
    ) -> int:
        """Horizon Time combo + Show button for SurvSHAP / SurvivalLIME (survival only).

        ``extra_horizon_actions``: ``(button_text, plot_base)`` pairs sharing the
        Time combo (e.g. Dependence next to Summary). With ``survlime_role``,
        Instance + ID start the row. Returns the next brand-chart button index
        after the widgets added here.
        """
        wrap = QWidget()
        row_layout = QHBoxLayout(wrap)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(max(8, int(row_spacing)))

        if survlime_role:
            self._place_survlime_instance_block(row_layout, survlime_role)

        time_label = QLabel('Time:')
        time_label.setStyleSheet(self._interpretability_toolbar_label_style())
        time_combo = QComboBox()
        time_combo.setFixedHeight(self._INTERPRET_CONTROL_HEIGHT)
        time_combo.setMinimumWidth(110)
        time_combo.setStyleSheet(self._interpretability_toolbar_combo_style())
        install_combo_popup_theme(time_combo)
        for days in self._survshap_horizon_days_for_combo():
            time_combo.addItem(horizon_label_days(days), float(days))
        if time_combo.count() == 0:
            time_combo.addItem('1y', 365.0)

        def _add_horizon_button(label: str, plot_base: str, index: int) -> int:
            btn = QPushButton(label)
            btn.setFixedSize(*self._plot_button_size_for_label(
                label, compact=True, n_in_row=3,
            ))
            btn.setToolTip(f'{label} for the selected evaluation horizon')
            btn.setStyleSheet(
                brand_chart_button_qss(
                    index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            btn.setEnabled(plots_enabled and time_combo.count() > 0)

            def _open_horizon_plot(
                _checked=False,
                combo=time_combo,
                plot_b=plot_base,
                meth=method,
            ) -> None:
                days = combo.currentData()
                if days is None:
                    return
                plot_id = encode_horizon_plot_id(plot_b, float(days))
                self.generate_interpretability_plot(plot_id, meth)

            btn.clicked.connect(_open_horizon_plot)
            row_layout.addWidget(btn, 0, Qt.AlignVCenter)
            return index + 1

        row_layout.addWidget(time_label, 0, Qt.AlignVCenter)
        row_layout.addWidget(time_combo, 0, Qt.AlignVCenter)
        btn_index = _add_horizon_button(button_text, base, btn_index)
        for action_text, action_base in (extra_horizon_actions or []):
            btn_index = _add_horizon_button(str(action_text), str(action_base), btn_index)

        for plot_name, pid in (extra_plot_entries or []):
            button = QPushButton(plot_name)
            button.setFixedSize(*self._plot_button_size_for_label(
                plot_name, compact=True, n_in_row=4,
            ))
            button.setToolTip(f'Open {plot_name}')
            button.setStyleSheet(
                brand_chart_button_qss(
                    btn_index,
                    radius='7px',
                    font_size='10px',
                    padding='5px 8px',
                    include_disabled=True,
                ),
            )
            button.setEnabled(plots_enabled)
            button.clicked.connect(
                lambda checked, plot_id=pid, meth=method: self.generate_interpretability_plot(
                    plot_id, meth,
                ),
            )
            row_layout.addWidget(button, 0, Qt.AlignVCenter)
            btn_index += 1

        row_layout.addStretch(1)
        wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        grid.addWidget(wrap, row, 0, 1, max(1, int(col_span)))
        return btn_index

    def update_plot_buttons(self, method):
        """Update grouped plot buttons for the selected interpretability method."""
        self._clear_plot_buttons_layout()

        gui_mode = getattr(self.parent, 'current_mode', 'classification')
        eval_times = self._interpret_eval_times_for_plots() if gui_mode == 'survival' else None
        lookup = self._plot_config_lookup(method, gui_mode)
        supports_survival_function = (
            survival_model_supports_survshap(getattr(self, '_survival_detected_model_name', None))
            if gui_mode == 'survival' else True
        )
        groups = get_interpretability_plot_groups(
            method, gui_mode, eval_times=eval_times,
            supports_survival_function=supports_survival_function,
        )
        if not lookup:
            self.plot_buttons_group.setTitle(f'Available {method} Plots')
            self._set_plot_buttons_enabled(False)
            self._sync_survshap_instance_placement(method)
            return

        plots_enabled = self._session_ready_for_current_ui()
        section_style = self._plot_section_group_style()
        btn_index = 0
        built_sections: list = []

        def _build_section(section_title, plot_ids, *, start_btn_index: int):
            """Build one plot-section group box; returns (widget_or_None, next_btn_index)."""
            nonlocal plots_enabled, method, gui_mode, lookup, section_style
            section = QGroupBox(section_title)
            section.setObjectName('InterpretabilityPlotSection')
            section.setStyleSheet(section_style)
            section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            grid = QGridLayout(section)
            grid.setSpacing(self._PLOT_SECTION_GRID_SPACING)
            grid.setContentsMargins(*self._PLOT_SECTION_GRID_MARGINS)

            survshap_summary_row = (
                method == 'SurvSHAP'
                and gui_mode == 'survival'
                and 'Global' in (section_title or '')
            )
            survshap_waterfall_row = (
                method == 'SurvSHAP'
                and gui_mode == 'survival'
                and 'Local Explanation' in (section_title or '')
            )
            survival_lime_native_row = (
                method == 'SurvivalLIME'
                and gui_mode == 'survival'
                and section_title == 'Local Cox Surrogate'
            )
            survival_lime_curves_row = (
                method == 'SurvivalLIME'
                and gui_mode == 'survival'
                and section_title == 'Local Survival Plot'
            )
            survival_lime_tables_row = (
                method == 'SurvivalLIME'
                and gui_mode == 'survival'
                and section_title == 'Local Tables'
            )
            survival_ice_st_row = (
                method == 'ICE'
                and gui_mode == 'survival'
                and section_title == 'Event probability 1−S(t)'
            )
            survival_pdp_st_row = (
                method == 'Partial Dependence Plot'
                and gui_mode == 'survival'
                and section_title == 'Event probability 1−S(t)'
            )
            horizon_action_row = (
                survshap_summary_row
                or survshap_waterfall_row
                or survival_lime_native_row
                or survival_lime_curves_row
                or survival_lime_tables_row
                or survival_ice_st_row
                or survival_pdp_st_row
            )

            render_ids = [
                pid for pid in (plot_ids or [])
                if pid not in (
                    '__survshap_summary_horizon__',
                    '__survshap_waterfall_horizon__',
                    '__survshap_dependence_horizon__',
                    '__survival_lime_local_horizon__',
                    '__survival_lime_table_horizon__',
                    '__ice_survival_horizon__',
                    '__pdp_survival_horizon__',
                )
            ]
            n_for_columns = len(render_ids) + (1 if horizon_action_row else 0)
            section_columns = self._plot_section_button_columns(
                section_title, max(n_for_columns, 1),
            )
            compact = section_columns is not None
            columns = section_columns if section_columns is not None else self._PLOT_BUTTON_COLUMNS
            is_local = self._is_local_explanations_section(section_title, plot_ids)
            place_local_instance = is_local and method != 'SurvSHAP'
            col_offset = 1 if place_local_instance else 0
            place_top_features = (
                method in ('SHAP', 'Kernel SHAP') and section_title == 'Global Explanations'
            )
            # Classification / Regression: Top features first on the button row (left),
            # then plot buttons. Other modes keep the dedicated row above the buttons.
            top_features_inline = (
                place_top_features and gui_mode in ('classification', 'regression')
            )
            if top_features_inline:
                col_offset += 1
            placed = 0
            button_row_offset = 0 if (not place_top_features or top_features_inline) else 1
            btn_i = start_btn_index

            if survshap_summary_row:
                heatmap_entry = None
                lines_entry = None
                remaining_ids = []
                for plot_id in render_ids:
                    entry = lookup.get(plot_id)
                    if entry is None:
                        continue
                    plot_name, _color, _icon, pid = entry
                    if pid == 'survshap_horizon_heatmap':
                        heatmap_entry = (plot_name, pid)
                    elif pid == 'survshap_horizon_lines':
                        lines_entry = (plot_name, pid)
                    else:
                        remaining_ids.append(plot_id)
                render_ids = remaining_ids
                btn_i = self._place_survshap_global_explanation_row(
                    grid,
                    method=method,
                    plots_enabled=plots_enabled,
                    btn_index=btn_i,
                    heatmap_entry=heatmap_entry,
                    lines_entry=lines_entry,
                    col_span=max(columns, 4),
                )
                button_row_offset = 1
            elif survshap_waterfall_row:
                native_lines_entry = None
                remaining_ids = []
                for plot_id in render_ids:
                    entry = lookup.get(plot_id)
                    if entry is None:
                        continue
                    plot_name, _color, _icon, pid = entry
                    if pid == 'survshap_native_lines':
                        native_lines_entry = (plot_name, pid)
                    else:
                        remaining_ids.append(plot_id)
                render_ids = remaining_ids
                btn_i = self._place_survshap_local_explanation_row(
                    grid,
                    method=method,
                    plots_enabled=plots_enabled,
                    btn_index=btn_i,
                    native_lines_entry=native_lines_entry,
                    col_span=max(columns, 2),
                )
                button_row_offset = 1
            elif survival_lime_native_row:
                native_entries = []
                for plot_id in render_ids:
                    entry = lookup.get(plot_id)
                    if entry is None:
                        continue
                    plot_name, _color, _icon, pid = entry
                    native_entries.append((plot_name, pid))
                render_ids = []
                btn_i = self._place_survlime_native_row(
                    grid,
                    method=method,
                    plots_enabled=plots_enabled,
                    btn_index=btn_i,
                    plot_entries=native_entries,
                    col_span=max(columns, 4),
                )
                button_row_offset = 1
            elif survival_lime_curves_row:
                btn_i = self._place_survshap_horizon_action_row(
                    grid,
                    row=0,
                    method=method,
                    base='survival_lime_local',
                    button_text='Show Plot',
                    plots_enabled=plots_enabled,
                    btn_index=btn_i,
                    col_span=max(columns, 4),
                    row_spacing=8,
                    survlime_role='local',
                )
                button_row_offset = 1
            elif survival_lime_tables_row:
                btn_i = self._place_survshap_horizon_action_row(
                    grid,
                    row=0,
                    method=method,
                    base='survival_lime_table',
                    button_text='Show Table',
                    plots_enabled=plots_enabled,
                    btn_index=btn_i,
                    col_span=max(columns, 4),
                    row_spacing=8,
                    survlime_role='table',
                )
                button_row_offset = 1
            elif survival_ice_st_row:
                btn_i = self._place_survshap_horizon_action_row(
                    grid,
                    row=0,
                    method=method,
                    base='ice_survival',
                    button_text='ICE Plot',
                    plots_enabled=plots_enabled,
                    btn_index=btn_i,
                    col_span=max(columns, 2),
                    row_spacing=8,
                )
                button_row_offset = 1
            elif survival_pdp_st_row:
                btn_i = self._place_survshap_horizon_action_row(
                    grid,
                    row=0,
                    method=method,
                    base='pdp_survival',
                    button_text='PDP Plot',
                    plots_enabled=plots_enabled,
                    btn_index=btn_i,
                    col_span=max(columns, 2),
                    row_spacing=8,
                )
                button_row_offset = 1

            for plot_id in render_ids:
                entry = lookup.get(plot_id)
                if entry is None:
                    continue
                plot_name, _color, _icon, pid = entry
                row, col = divmod(placed, columns)
                button = QPushButton(plot_name)
                button.setFixedSize(*self._plot_button_size_for_label(
                    plot_name,
                    compact=compact,
                    n_in_row=columns if compact else 0,
                ))
                button.setToolTip(f'Open {plot_name}')
                button.setStyleSheet(
                    brand_chart_button_qss(
                        btn_i,
                        radius='7px',
                        font_size='10px' if compact else '11px',
                        padding='5px 8px' if compact else '6px 8px',
                        include_disabled=True,
                    ),
                )
                button.setEnabled(plots_enabled)
                button.clicked.connect(
                    lambda checked, plot_id=pid, method=method: self.generate_interpretability_plot(
                        plot_id, method,
                    ),
                )
                grid.addWidget(button, row + button_row_offset, col + col_offset)
                btn_i += 1
                placed += 1

            if (
                placed
                and not survshap_summary_row
                and self._is_dependence_contribution_section(section_title, plot_ids)
            ):
                self._place_shap_dependence_feature_controls(grid, row=0, column=1)

            if placed and place_local_instance:
                self._place_shap_instance_controls(grid, row=0, column=0, col_span=1)

            if placed and place_top_features:
                if top_features_inline:
                    # Leftmost on the Global Explanations button row.
                    self._place_top_features_controls(
                        grid, row=0, column=0, col_span=1, inline=True,
                    )
                else:
                    self._place_top_features_controls(
                        grid, row=0, column=0, col_span=columns,
                    )

            if placed or horizon_action_row:
                return section, btn_i
            section.hide()
            section.deleteLater()
            return None, btn_i

        for section_title, plot_ids in groups:
            section, btn_index = _build_section(
                section_title, plot_ids, start_btn_index=btn_index,
            )
            if section is not None:
                built_sections.append((section_title, section))

        # SurvSHAP order: Continuous, Global Explanation, Local Explanation.
        if method == 'SurvSHAP' and gui_mode == 'survival' and built_sections:
            for _title, section in built_sections:
                self.plot_buttons_layout.addWidget(section)
        else:
            for _title, section in built_sections:
                self.plot_buttons_layout.addWidget(section)

        self._set_plot_buttons_enabled(plots_enabled)
        self.plot_buttons_group.setTitle(f'{method} — choose a plot')
        self._sync_survshap_instance_placement(method)

    def _check_kaplan_meier_interpretability_blocked(self, pkl_file=None):
        """Return True and show a message when descriptive survival models block XAI."""
        if getattr(self.parent, 'current_mode', None) == 'survival':
            if self._survival_detected_model_name and is_descriptive_survival_model_name(
                self._survival_detected_model_name,
            ):
                QMessageBox.information(
                    self.parent,
                    'Descriptive Survival Model',
                    DESCRIPTIVE_SURVIVAL_INTERPRETABILITY_MESSAGE,
                )
                return True
        blocked, message = is_kaplan_meier_interpretability_blocked(
            pkl_path=pkl_file,
            parent_gui=None if getattr(self.parent, 'current_mode', None) == 'survival' else self.parent,
        )
        if blocked:
            QMessageBox.information(self.parent, 'Kaplan-Meier Model', message)
            return True
        return False

    def generate_interpretability_plot(self, plot_id, method):
        """Generate interpretability plot based on plot_id and method"""
        if self._check_kaplan_meier_interpretability_blocked():
            return

        # Check if required files are selected
        pkl_file = self.pkl_file_display.text().strip()
        train_file = self.train_features_display.text().strip()
        test_file = self.test_features_display.text().strip()
        
        if not pkl_file or not train_file or not self._interpret_holdout_loaded():
            QMessageBox.warning(
                self.parent,
                TITLE_MISSING_FILES,
                msg_missing_files_for_plot(),
            )
            return

        if self._check_kaplan_meier_interpretability_blocked(pkl_file=pkl_file):
            return

        cache_key = self.build_interpret_session_key_from_ui(method)
        cached_session = self.get_cached_interpret_session(cache_key)

        if method_uses_session_on_demand(method):
            split = self._interpret_on_demand_explain_split()
            if split == 'external' and not self._interpret_external_file_loaded():
                QMessageBox.warning(
                    self.parent,
                    TITLE_MISSING_FILES,
                    'Load an external selected-features CSV, or switch Explain on to Test or Train.',
                )
                return
            cached_session = self._cached_session_if_split_loaded(cached_session, split)
            self.show_interpretability_plot_popup(
                plot_id,
                method,
                pkl_file,
                train_file,
                test_file,
                cached_session=cached_session,
            )
            return

        if not self._session_ready_for_current_ui():
            QMessageBox.warning(
                self.parent,
                TITLE_SESSION_NOT_READY,
                msg_session_not_ready(method),
            )
            self._sync_prepare_explainer_ui()
            return

        if cached_session is None:
            QMessageBox.warning(
                self.parent,
                TITLE_SESSION_NOT_READY,
                msg_session_not_ready(method),
            )
            self._sync_prepare_explainer_ui()
            return

        self.show_interpretability_plot_popup(
            plot_id,
            method,
            pkl_file,
            train_file,
            test_file,
            cached_session=cached_session,
        )

    def _interpretability_canvas_pixel_size(self, canvas) -> QSize:
        """Pixel size at DISPLAY_PLOT_DPI, as in the Visualization ROC dialogs."""
        figure = getattr(canvas, 'figure', None)
        if figure is not None:
            dpi = float(figure.get_dpi() or DISPLAY_PLOT_DPI)
            return QSize(
                max(1, int(round(figure.get_figwidth() * dpi))),
                max(1, int(round(figure.get_figheight() * dpi))),
            )
        hint = canvas.sizeHint()
        if hint.width() > 0 and hint.height() > 0:
            return hint
        return QSize(960, 640)

    def _interpretability_plot_viewport_size(self, plot_widget) -> QSize:
        scroll = getattr(plot_widget, 'plot_scroll', None)
        if scroll is not None:
            viewport = scroll.viewport().size()
            if viewport.width() > 80 and viewport.height() > 80:
                return viewport
        return QSize(920, 580)

    def _interpretability_fit_scale(
        self,
        plot_widget,
        natural: QSize,
        zoom_percent: int,
    ) -> float:
        """Scale so 100% zoom fits the full plot inside the scroll viewport."""
        if natural.width() <= 0 or natural.height() <= 0:
            return 1.0

        viewport = self._interpretability_plot_viewport_size(plot_widget)
        margin = 16
        avail_w = max(120, viewport.width() - margin)
        avail_h = max(120, viewport.height() - margin)

        canvas = getattr(plot_widget, 'canvas', None)
        figure = getattr(canvas, 'figure', None) if canvas is not None else None
        plot_kind = getattr(figure, '_interpret_plot_kind', None)
        if plot_kind == 'force':
            fit_scale = force_plot_canvas_scale(
                natural.width(),
                natural.height(),
                avail_w,
                avail_h,
            )
        else:
            fit_scale = min(avail_w / natural.width(), avail_h / natural.height())

        zoom_scale = max(0.5, min(2.0, zoom_percent / 100.0))
        return fit_scale * zoom_scale

    def _apply_interpretability_plot_zoom(self, plot_widget, zoom_percent: int) -> None:
        """100% = entire plot visible in the page; higher zoom enables scroll.

        Canvas and its container stay fixed to the scaled natural size so the
        scroll area can center them (setWidgetResizable(False)). Do not expand
        the container to the viewport width, which left-aligns the plot.
        """
        canvas = getattr(plot_widget, 'canvas', None)
        if canvas is None:
            return

        natural = getattr(plot_widget, 'natural_canvas_size', None)
        if natural is None:
            natural = self._interpretability_canvas_pixel_size(canvas)
            plot_widget.natural_canvas_size = natural

        scale = self._interpretability_fit_scale(plot_widget, natural, zoom_percent)
        scaled_w = max(1, int(natural.width() * scale))
        scaled_h = max(1, int(natural.height() * scale))
        pad_w, pad_h = 16, 16
        canvas.setFixedSize(scaled_w, scaled_h)
        canvas.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        container = getattr(plot_widget, 'plot_canvas_container', None)
        if container is not None:
            # Match the canvas exactly; growing only height/min-width leaves the
            # fixed canvas pinned to the left of a wide Expanding host.
            container.setFixedSize(scaled_w, scaled_h + 4)
            container.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        content_w = scaled_w + pad_w
        content_h = scaled_h + pad_h
        # Always size to content. With setWidgetResizable(False), a widget
        # smaller than the viewport is centered via scroll.setAlignment.
        plot_widget.setFixedSize(content_w, content_h)

        scroll = getattr(plot_widget, 'plot_scroll', None)
        if scroll is not None:
            scroll.setAlignment(Qt.AlignCenter)

        zoom_label = getattr(plot_widget, 'zoom_pct_label', None)
        if zoom_label is not None:
            zoom_label.setText(f'{zoom_percent}%')

        canvas.draw_idle()

    def _interpretability_zoom_button_style(self) -> str:
        return """
            QPushButton {
                background: transparent;
                border: none;
                font-size: 20px;
                font-weight: bold;
                color: #424242;
                padding: 0;
            }
            QPushButton:hover {
                background: #f0f0f0;
                border-radius: 4px;
            }
            QPushButton:disabled {
                color: #bdbdbd;
            }
        """

    def _interpretability_zoom_slider_style(self) -> str:
        return """
            QSlider::groove:horizontal {
                border: none;
                height: 2px;
                background: #9e9e9e;
                margin: 0 4px;
            }
            QSlider::handle:horizontal {
                background: #424242;
                width: 10px;
                height: 18px;
                margin: -8px 0;
                border-radius: 1px;
            }
            QSlider::sub-page:horizontal,
            QSlider::add-page:horizontal {
                background: #9e9e9e;
            }
        """

    def _interpretability_toolbar_label_style(self) -> str:
        return 'font-size: 11px; color: #424242;'

    def _interpretability_toolbar_combo_style(self) -> str:
        return """
            QComboBox {
                font-size: 11px;
                border: 1px solid #ced4da;
                border-radius: 3px;
                padding: 2px 4px;
                background: #ffffff;
                color: #424242;
            }
            QComboBox::drop-down {
                border: none;
                width: 16px;
            }
        """

    def _build_interpretability_plot_toolbar(
        self,
        popup,
        plot_widget: QWidget,
        plot_id: str,
        method: str,
        redraw_fn,
    ) -> QWidget:
        """Zoom control plus optional bar-color / font-size controls below the plot."""
        toolbar_widget = QWidget()
        toolbar_layout = QHBoxLayout(toolbar_widget)
        toolbar_layout.setContentsMargins(12, 4, 12, 4)
        toolbar_layout.setSpacing(6)
        toolbar_layout.addStretch()

        zoom_out_btn = QPushButton('−')
        zoom_out_btn.setFixedSize(32, 32)
        zoom_out_btn.setCursor(Qt.PointingHandCursor)
        zoom_out_btn.setStyleSheet(self._interpretability_zoom_button_style())
        zoom_out_btn.setEnabled(False)

        zoom_slider = QSlider(Qt.Horizontal)
        zoom_slider.setObjectName('InterpretabilityZoomSlider')
        zoom_slider.setRange(50, 200)
        zoom_slider.setValue(100)
        zoom_slider.setSingleStep(5)
        zoom_slider.setPageStep(10)
        zoom_slider.setFixedWidth(200)
        zoom_slider.setEnabled(False)
        zoom_slider.setStyleSheet(self._interpretability_zoom_slider_style())

        zoom_in_btn = QPushButton('+')
        zoom_in_btn.setFixedSize(32, 32)
        zoom_in_btn.setCursor(Qt.PointingHandCursor)
        zoom_in_btn.setStyleSheet(self._interpretability_zoom_button_style())
        zoom_in_btn.setEnabled(False)

        zoom_pct_label = QLabel('100%')
        zoom_pct_label.setFixedWidth(44)
        zoom_pct_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        zoom_pct_label.setStyleSheet(self._interpretability_toolbar_label_style())

        toolbar_layout.addWidget(zoom_out_btn)
        toolbar_layout.addWidget(zoom_slider)
        toolbar_layout.addWidget(zoom_in_btn)
        toolbar_layout.addWidget(zoom_pct_label)

        style_state = getattr(popup, 'style_state', None)
        color_preset = str(
            (style_state or {}).get('bar_color_preset', INTERPRET_DEFAULT_COLOR_PRESET),
        )
        font_size = str((style_state or {}).get('font_size', INTERPRET_DEFAULT_FONT_SIZE))
        text_rotation = parse_force_text_rotation(
            (style_state or {}).get('text_rotation', INTERPRET_DEFAULT_FORCE_TEXT_ROTATION),
        )
        show_rotation = 'force' in (plot_id or '').lower()
        # SurvSHAP multi-series / heatmap plots use fixed palettes; Color does nothing useful.
        show_color = (plot_id or '') not in {
            'survshap_native_lines',
            'survshap_horizon_heatmap',
            'survshap_horizon_lines',
        }

        toolbar_layout.addSpacing(16)

        color_label = None
        color_combo = None
        if show_color:
            color_label = QLabel('Color:')
            color_label.setStyleSheet(self._interpretability_toolbar_label_style())
            color_combo = QComboBox()
            color_combo.addItems(list(INTERPRET_COLOR_PRESET_NAMES))
            color_combo.setCurrentText(color_preset)
            color_combo.setFixedSize(128, 26)
            color_combo.setEnabled(False)
            color_combo.setStyleSheet(self._interpretability_toolbar_combo_style())
            install_combo_popup_theme(color_combo)
            toolbar_layout.addWidget(color_label)
            toolbar_layout.addWidget(color_combo)

        font_label = QLabel('Font size:')
        font_label.setStyleSheet(self._interpretability_toolbar_label_style())
        font_combo = QComboBox()
        font_combo.addItems(list(INTERPRET_FONT_SIZE_OPTIONS))
        font_combo.setCurrentText(font_size)
        font_combo.setFixedSize(56, 26)
        font_combo.setEnabled(False)
        font_combo.setStyleSheet(self._interpretability_toolbar_combo_style())
        install_combo_popup_theme(font_combo)
        toolbar_layout.addWidget(font_label)
        toolbar_layout.addWidget(font_combo)

        rotation_combo = None
        if show_rotation:
            rotation_label = QLabel('Text rotation:')
            rotation_label.setStyleSheet(self._interpretability_toolbar_label_style())
            rotation_combo = QComboBox()
            rotation_combo.addItems(list(INTERPRET_FORCE_TEXT_ROTATION_OPTIONS))
            rotation_combo.setCurrentText(force_text_rotation_label(text_rotation))
            rotation_combo.setFixedSize(72, 26)
            rotation_combo.setEnabled(False)
            rotation_combo.setStyleSheet(self._interpretability_toolbar_combo_style())
            rotation_combo.setToolTip(
                'Rotate Force Plot feature names from 0° (horizontal) to 90° (vertical). '
                'Use a steeper angle when long names overlap.',
            )
            install_combo_popup_theme(rotation_combo)
            toolbar_layout.addWidget(rotation_label)
            toolbar_layout.addWidget(rotation_combo)

        # Survival SurvSHAP Dependence only: toggle the classic density strip.
        density_check = None
        is_survshap_dependence = (
            method == 'SurvSHAP'
            and (
                (plot_id or '') == 'survshap_dependence'
                or str(plot_id or '').startswith('survshap_dependence@')
            )
        )
        if is_survshap_dependence:
            if style_state is not None and 'hide_density_bar' not in style_state:
                style_state['hide_density_bar'] = False
            density_check = QCheckBox('Hide density bar')
            density_check.setChecked(bool((style_state or {}).get('hide_density_bar', False)))
            density_check.setEnabled(False)
            density_check.setStyleSheet(self._interpretability_toolbar_label_style())
            density_check.setToolTip(
                'Hide the feature-density histogram along the bottom of the Dependence plot.',
            )
            toolbar_layout.addSpacing(12)
            toolbar_layout.addWidget(density_check)

        toolbar_layout.addStretch()

        plot_widget.zoom_slider = zoom_slider
        plot_widget.zoom_pct_label = zoom_pct_label
        plot_widget.zoom_out_btn = zoom_out_btn
        plot_widget.zoom_in_btn = zoom_in_btn
        plot_widget.bar_color_combo = color_combo
        plot_widget.font_combo = font_combo
        plot_widget.rotation_combo = rotation_combo
        plot_widget.hide_density_check = density_check

        def _on_zoom_changed(value: int, pw=plot_widget) -> None:
            self._apply_interpretability_plot_zoom(pw, value)
            zoom_out_btn.setEnabled(value > zoom_slider.minimum())
            zoom_in_btn.setEnabled(value < zoom_slider.maximum())

        def _step_zoom(delta: int) -> None:
            zoom_slider.setValue(
                max(zoom_slider.minimum(), min(zoom_slider.maximum(), zoom_slider.value() + delta)),
            )

        zoom_slider.valueChanged.connect(_on_zoom_changed)
        zoom_out_btn.clicked.connect(lambda: _step_zoom(-5))
        zoom_in_btn.clicked.connect(lambda: _step_zoom(5))

        if color_combo is not None:
            def _on_color_changed(text: str) -> None:
                popup.style_state['bar_color_preset'] = text
                redraw_fn()

            color_combo.currentTextChanged.connect(_on_color_changed)

        if font_combo is not None:
            def _on_font_changed(text: str) -> None:
                try:
                    popup.style_state['font_size'] = int(text)
                except ValueError:
                    return
                redraw_fn()

            font_combo.currentTextChanged.connect(_on_font_changed)

        if rotation_combo is not None:
            def _on_rotation_changed(text: str) -> None:
                popup.style_state['text_rotation'] = parse_force_text_rotation(text)
                redraw_fn()

            rotation_combo.currentTextChanged.connect(_on_rotation_changed)

        if density_check is not None:
            def _on_density_toggled(checked: bool) -> None:
                popup.style_state['hide_density_bar'] = bool(checked)
                redraw_fn()

            density_check.toggled.connect(_on_density_toggled)

        return toolbar_widget

    _SURVSHAP_TIME_ROW_BASES_WITH_INTEGRATED = frozenset({'survshap_summary', 'survshap_global_bar'})
    _SURVSHAP_TIME_ROW_BASES_NO_INTEGRATED = frozenset({'survshap_waterfall', 'survshap_local_bar'})

    def _build_survshap_time_row(
        self, popup, plot_widget, plot_id: str, method: str, redraw_fn,
    ) -> Optional[QWidget]:
        """Top-left Time control for SurvSHAP Beeswarm/Bar/Waterfall, on its own
        row, directly above the canvas, left-aligned."""
        if method != 'SurvSHAP':
            return None
        from survival_interpretability import parse_horizon_plot_id
        pid_str = str(plot_id or '')
        if pid_str.endswith('_integrated'):
            base = pid_str[: -len('_integrated')]
        else:
            base, _days = parse_horizon_plot_id(pid_str)
        has_integrated = base in self._SURVSHAP_TIME_ROW_BASES_WITH_INTEGRATED
        if not has_integrated and base not in self._SURVSHAP_TIME_ROW_BASES_NO_INTEGRATED:
            return None

        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(12, 6, 12, 6)
        row_layout.setSpacing(8)

        time_label = QLabel('Time:')
        time_label.setStyleSheet(
            self._interpretability_toolbar_label_style() + 'font-weight: bold;',
        )
        time_combo = QComboBox()
        time_combo.setFixedSize(110, 26)
        time_combo.setEnabled(False)
        time_combo.setStyleSheet(self._interpretability_toolbar_combo_style())
        install_combo_popup_theme(time_combo)
        for days in self._survshap_horizon_days_for_combo():
            time_combo.addItem(horizon_label_days(days), float(days))
        if time_combo.count() == 0:
            time_combo.addItem('1y', 365.0)
        if has_integrated:
            time_combo.insertItem(0, 'Integrated', 'integrated')
        if pid_str.endswith('_integrated'):
            time_combo.setCurrentIndex(0)
        else:
            _base2, cur_days = parse_horizon_plot_id(pid_str)
            found = time_combo.findData(float(cur_days)) if cur_days is not None else -1
            time_combo.setCurrentIndex(found if found >= 0 else 0)
        time_combo.setToolTip(
            'Change the evaluation horizon'
            + (' (or Integrated)' if has_integrated else '')
            + ' for this plot in place.',
        )
        plot_widget.survshap_time_combo = time_combo

        def _on_time_changed(_index: int, combo=time_combo, base=base) -> None:
            choice = combo.currentData()
            if choice is None:
                return
            if choice == 'integrated':
                popup.plot_id = f'{base}_integrated'
            else:
                popup.plot_id = encode_horizon_plot_id(base, float(choice))
            redraw_fn()

        time_combo.currentIndexChanged.connect(_on_time_changed)

        row_layout.addWidget(time_label)
        row_layout.addWidget(time_combo)
        row_layout.addStretch(1)
        return row_widget

    def _enable_interpretability_plot_toolbar(self, plot_widget) -> None:
        slider = getattr(plot_widget, 'zoom_slider', None)
        if slider is not None:
            slider.setEnabled(True)
        for attr in ('zoom_out_btn', 'zoom_in_btn'):
            btn = getattr(plot_widget, attr, None)
            if btn is not None:
                btn.setEnabled(True)
        for attr in ('bar_color_combo', 'font_combo', 'rotation_combo', 'survshap_time_combo'):
            combo = getattr(plot_widget, attr, None)
            if combo is not None:
                combo.setEnabled(True)
        density_check = getattr(plot_widget, 'hide_density_check', None)
        if density_check is not None:
            density_check.setEnabled(True)

    def _reset_interpretability_plot_zoom(self, plot_widget, zoom_percent: int = 100) -> None:
        slider = getattr(plot_widget, 'zoom_slider', None)
        plot_widget.natural_canvas_size = None
        if slider is not None:
            slider.blockSignals(True)
            slider.setValue(zoom_percent)
            slider.blockSignals(False)
            slider.setEnabled(True)
        for attr in ('zoom_out_btn', 'zoom_in_btn'):
            btn = getattr(plot_widget, attr, None)
            if btn is not None:
                btn.setEnabled(True)
        for attr in ('bar_color_combo', 'font_combo', 'rotation_combo', 'survshap_time_combo'):
            combo = getattr(plot_widget, attr, None)
            if combo is not None:
                combo.setEnabled(True)
        density_check = getattr(plot_widget, 'hide_density_check', None)
        if density_check is not None:
            density_check.setEnabled(True)
        if slider is not None:
            zoom_out = getattr(plot_widget, 'zoom_out_btn', None)
            zoom_in = getattr(plot_widget, 'zoom_in_btn', None)
            if zoom_out is not None:
                zoom_out.setEnabled(zoom_percent > slider.minimum())
            if zoom_in is not None:
                zoom_in.setEnabled(zoom_percent < slider.maximum())
        self._apply_interpretability_plot_zoom(plot_widget, zoom_percent)

    def _resize_popup_to_natural_canvas(self, popup, natural: QSize) -> None:
        """Size the popup to the actual plot instead of a fixed 1200x800 for
        every plot type. Runs once, on first render. ``natural`` must be the
        figure's real pixel size, captured before the canvas is laid out and
        zoom-fit is applied (see call site)."""
        if popup is None or getattr(popup, '_auto_sized', False):
            return
        if natural is None or natural.width() <= 0 or natural.height() <= 0:
            return
        popup._auto_sized = True
        chrome_w, chrome_h = 50, 200  # Time row + toolbar + button row + margins
        target_w = max(820, min(1200, natural.width() + chrome_w))
        target_h = max(620, min(850, natural.height() + chrome_h))
        popup.resize(target_w, target_h)
        QApplication.processEvents()

    def _apply_interpretability_canvas_layout(self, plot_widget, canvas) -> None:
        """Fit plot to the scroll viewport at the current zoom level."""
        plot_widget.natural_canvas_size = self._interpretability_canvas_pixel_size(canvas)
        slider = getattr(plot_widget, 'zoom_slider', None)
        zoom_percent = slider.value() if slider is not None else 100
        self._apply_interpretability_plot_zoom(plot_widget, zoom_percent)

    def _display_interpretability_plot(
        self,
        plot_widget,
        plot_id,
        method,
        interpret_obj,
        export_btn,
        popup=None,
    ):
        """Display the interpretability plot - creates Qt widgets in main thread"""
        try:
            if interpret_obj is None:
                QMessageBox.critical(
                    self.parent,
                    TITLE_PLOT_ERROR,
                    msg_plot_data_unavailable(),
                )
                return

            if popup is not None:
                popup.interpret_obj = interpret_obj
                # Analyze describes the split this figure was drawn on.
                try:
                    popup.explain_split = self._interpret_explain_split()
                except Exception:
                    popup.explain_split = ''

            style_state = getattr(popup, 'style_state', None) if popup is not None else None
            zoom_percent = 100
            slider = getattr(plot_widget, 'zoom_slider', None)
            if slider is not None and slider.isEnabled():
                zoom_percent = slider.value()
            
            close_stale_matplotlib_figures()

            if getattr(plot_widget, 'canvas', None) is not None:
                close_export_source_figure(plot_widget.canvas.figure)

            # Clear the plot widget
            for i in reversed(range(plot_widget.layout().count())):
                item = plot_widget.layout().itemAt(i)
                if item:
                    widget = item.widget()
                    if widget:
                        # Hide first; setParent(None) would flash a top-level window.
                        widget.hide()
                        plot_widget.layout().removeWidget(widget)
                        widget.deleteLater()

            max_features = (
                self.feature_count_spin.value()
                if hasattr(self, 'feature_count_spin') else getattr(interpret_obj, 'max_features', 20)
            )
            feature_names = None
            X_feat = self._interpret_feature_matrix(interpret_obj)
            if X_feat is not None and hasattr(X_feat, 'columns'):
                feature_names = list(X_feat.columns)
            figsize = interpretability_display_figsize(
                plot_id,
                max_features=max_features,
                feature_names=feature_names,
                text_rotation=self._interpret_popup_text_rotation(style_state),
            )
            placeholder_fig = create_matplotlib_figure(figsize=figsize, dpi=DISPLAY_PLOT_DPI)
            self._generate_plot_by_id(
                plot_id, method, interpret_obj, placeholder_fig, style_state=style_state,
            )
            display_fig = resolve_interpretability_display_figure(placeholder_fig)
            apply_interpretability_figure_style(
                display_fig, plot_id, method, style_state,
                gui_mode=self._current_gui_mode(),
                interpret=interpret_obj,
            )
            if display_fig.get_dpi() != DISPLAY_PLOT_DPI:
                display_fig.set_dpi(DISPLAY_PLOT_DPI)
            # Capture natural figure size before the canvas is laid out.
            # Expanding/stretch layouts overwrite fig width/height via resize.
            natural_px = QSize(
                max(1, int(round(display_fig.get_figwidth() * DISPLAY_PLOT_DPI))),
                max(1, int(round(display_fig.get_figheight() * DISPLAY_PLOT_DPI))),
            )

            canvas = FigureCanvas(display_fig)
            canvas.setStyleSheet(matplotlib_canvas_stylesheet())
            # Fixed size + scroll AlignCenter keeps SHAP figures centered
            # (Expanding + stretch left-aligns them in a wide viewport).
            canvas.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            hover_context = self._hover_context_for_plot(plot_id, interpret_obj)
            attach_interpretability_plot_hover(
                canvas, plot_id=plot_id, hover_context=hover_context,
            )

            plot_canvas_container = QWidget()
            plot_canvas_container.setStyleSheet(matplotlib_canvas_stylesheet())
            container_layout = QVBoxLayout(plot_canvas_container)
            container_layout.setContentsMargins(0, 0, 0, 0)
            container_layout.setSpacing(0)
            container_layout.setAlignment(Qt.AlignCenter)
            canvas_row = QHBoxLayout()
            canvas_row.setContentsMargins(0, 0, 0, 0)
            canvas_row.setSpacing(0)
            canvas_row.addStretch()
            canvas_row.addWidget(canvas)
            canvas_row.addStretch()
            container_layout.addLayout(canvas_row)
            plot_canvas_container.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

            plot_layout = plot_widget.layout()
            plot_layout.setAlignment(Qt.AlignCenter)
            plot_layout.addWidget(plot_canvas_container, 0, Qt.AlignCenter)
            plot_widget.plot_canvas_container = plot_canvas_container
            plot_widget.canvas = canvas
            plot_widget.natural_canvas_size = natural_px
            self._resize_popup_to_natural_canvas(popup, natural_px)
            # Always fit/center (including 100%) so the plot is not left-aligned.
            self._apply_interpretability_plot_zoom(plot_widget, zoom_percent)
            QTimer.singleShot(
                50,
                lambda pw=plot_widget, z=zoom_percent: self._apply_interpretability_plot_zoom(pw, z),
            )

            # Enable export / analyze once a figure is on screen
            export_btn.setEnabled(True)
            analyze_btn = getattr(popup, 'analyze_btn', None) if popup is not None else None
            if analyze_btn is not None:
                analyze_btn.setEnabled(True)
            self._enable_interpretability_plot_toolbar(plot_widget)
            if popup is not None and getattr(popup, 'analysis_visible', False):
                self._fill_interpretability_plot_analysis(popup)
        except Exception as e:
            import traceback
            error_msg = f"Error displaying plot: {str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            QMessageBox.critical(
                self.parent,
                TITLE_PLOT_DISPLAY_ERROR,
                msg_export_failed(str(e)),
            )
    
    def _handle_interpretability_error(self, popup, error_msg):
        """Handle errors during interpretability analysis"""
        print(error_msg)
        QMessageBox.critical(popup, TITLE_PLOT_ERROR, msg_export_failed(error_msg))
        popup.close()

    def _fill_interpretability_plot_analysis(self, popup) -> None:
        """Fill the popup analysis pane for the current method/plot."""
        text_edit = getattr(popup, 'analysis_text', None)
        if text_edit is None:
            return
        method = getattr(popup, 'method', '') or ''
        plot_id = getattr(popup, 'plot_id', '') or ''
        gui_mode = self._current_gui_mode()
        interpret_obj = getattr(popup, 'interpret_obj', None)
        explain_split = getattr(popup, 'explain_split', '') or ''
        if not explain_split:
            try:
                explain_split = self._interpret_explain_split()
            except Exception:
                explain_split = ''
        pdp_feature = ''
        pdp_feature2 = ''
        shap_dependence_color = ''
        try:
            if (plot_id or '') in ('shap_pdp', 'kernel_shap_pdp') or str(plot_id or '').startswith(
                'survshap_dependence',
            ):
                shap_dependence_color = shap_dependence_color_context_value(
                    self._interpret_shap_dependence_color_choice(),
                )
            if interpret_obj is not None:
                if (plot_id or '') in ('shap_pdp', 'kernel_shap_pdp') or str(plot_id or '').startswith(
                    'survshap_dependence',
                ):
                    pdp_feature = self._interpret_shap_dependence_feature(interpret_obj) or ''
                else:
                    pdp_feature = self._interpret_pdp_primary_feature(interpret_obj) or ''
                    pdp_feature2 = self._interpret_pdp_secondary_feature(
                        interpret_obj, pdp_feature,
                    ) or ''
        except Exception:
            pdp_feature = ''
            pdp_feature2 = ''
            shap_dependence_color = shap_dependence_color or ''
        instance_index = None
        try:
            if interpret_obj is not None:
                instance_index = self._interpret_instance_index(interpret_obj)
        except Exception:
            instance_index = None
        context = extract_interpretability_analysis_context(
            interpret_obj,
            plot_id=plot_id,
            method=method,
            explain_split=explain_split,
            pdp_feature=pdp_feature,
            pdp_feature2=pdp_feature2,
            shap_dependence_color=shap_dependence_color,
            instance_index=instance_index,
        )
        # Prefer human-readable instance label when available.
        inst_idx = context.get('instance_index')
        if inst_idx is not None and 'instance_label' not in context:
            try:
                context['instance_label'] = self._interpret_instance_display_label(int(inst_idx))
            except Exception:
                pass
        text_edit.setPlainText(
            analyze_interpretability_plot(
                method=method,
                plot_id=plot_id,
                gui_mode=gui_mode,
                context=context,
            ),
        )
        self._sync_interpretability_analysis_action_buttons(popup)

    def _interpretability_analysis_text(self, popup) -> str:
        text_edit = getattr(popup, 'analysis_text', None)
        if text_edit is None:
            return ''
        return (text_edit.toPlainText() or '').strip()

    def _sync_interpretability_analysis_action_buttons(self, popup) -> None:
        has_text = bool(self._interpretability_analysis_text(popup))
        for attr in ('copy_analysis_btn', 'export_analysis_btn'):
            btn = getattr(popup, attr, None)
            if btn is not None:
                btn.setEnabled(has_text)

    def _copy_interpretability_plot_analysis(self, popup) -> None:
        """Copy analysis text to the system clipboard."""
        text = self._interpretability_analysis_text(popup)
        if not text:
            QMessageBox.warning(
                popup,
                'Copy Analysis',
                'No analysis text is available. Click Analyze first.',
            )
            return
        QApplication.clipboard().setText(text)
        copy_btn = getattr(popup, 'copy_analysis_btn', None)
        if copy_btn is not None:
            previous = copy_btn.text()
            copy_btn.setText('Copied')
            QTimer.singleShot(1200, lambda: copy_btn.setText(previous))

    def _export_interpretability_plot_analysis(self, popup) -> None:
        """Export analysis text as TXT, Markdown, PDF, or Word (.docx)."""
        text = self._interpretability_analysis_text(popup)
        if not text:
            QMessageBox.warning(
                popup,
                'Export Analysis',
                'No analysis text is available. Click Analyze first.',
            )
            return
        method = getattr(popup, 'method', '') or ''
        plot_id = getattr(popup, 'plot_id', '') or ''
        gui_mode = self._current_gui_mode()
        default_name = interpretability_export_default_filename(method, plot_id, gui_mode)
        if default_name.lower().endswith(('.png', '.pdf', '.svg', '.jpg', '.jpeg')):
            default_name = os.path.splitext(default_name)[0]
        default_name = f'{default_name}_analysis'

        file_path, selected_filter = QFileDialog.getSaveFileName(
            popup,
            'Export Analysis As',
            default_name,
            'Text File (*.txt);;Markdown (*.md);;PDF Document (*.pdf);;Word Document (*.docx)',
        )
        if not file_path:
            return
        try:
            lower_filter = (selected_filter or '').lower()
            lower_path = file_path.lower()
            if 'pdf' in lower_filter or lower_path.endswith('.pdf'):
                if not lower_path.endswith('.pdf'):
                    file_path = f'{os.path.splitext(file_path)[0]}.pdf'
                self._write_interpretability_analysis_pdf(
                    file_path, text, method=method, plot_id=plot_id,
                )
            elif 'word' in lower_filter or lower_path.endswith('.docx'):
                if not lower_path.endswith('.docx'):
                    file_path = f'{os.path.splitext(file_path)[0]}.docx'
                self._write_interpretability_analysis_docx(
                    file_path, text, method=method, plot_id=plot_id,
                )
            elif 'markdown' in lower_filter or lower_path.endswith('.md'):
                if not lower_path.endswith('.md'):
                    file_path = f'{os.path.splitext(file_path)[0]}.md'
                with open(file_path, 'w', encoding='utf-8') as handle:
                    handle.write(text)
                    if not text.endswith('\n'):
                        handle.write('\n')
            else:
                if not lower_path.endswith('.txt'):
                    file_path = f'{os.path.splitext(file_path)[0]}.txt'
                with open(file_path, 'w', encoding='utf-8') as handle:
                    handle.write(text)
                    if not text.endswith('\n'):
                        handle.write('\n')
            QMessageBox.information(
                popup,
                TITLE_EXPORT_SUCCESS,
                f'Analysis exported to:\n{file_path}',
            )
        except Exception as exc:
            QMessageBox.critical(
                popup,
                TITLE_EXPORT_FAILED,
                msg_export_failed(str(exc)),
            )

    def _interpretability_analysis_export_figures(
        self,
        text: str,
        *,
        method: str = '',
        plot_id: str = '',
    ):
        """Render analysis text onto matplotlib letter pages for PDF export."""
        import textwrap

        import matplotlib.pyplot as plt

        wrapped_lines = []
        for raw in (text or '').splitlines():
            if not raw.strip():
                wrapped_lines.append('')
            else:
                wrapped_lines.extend(textwrap.wrap(raw, width=96) or [''])
        if not wrapped_lines:
            wrapped_lines = ['(empty analysis)']

        lines_per_page = 52
        figures = []
        title = self._interpretability_popup_title(method, plot_id) if method or plot_id else 'Interpretability'
        for start in range(0, len(wrapped_lines), lines_per_page):
            chunk = wrapped_lines[start:start + lines_per_page]
            fig = plt.figure(figsize=(8.5, 11.0), dpi=DISPLAY_PLOT_DPI)
            fig.patch.set_facecolor('#FFFFFF')
            ax = fig.add_axes([0.06, 0.04, 0.88, 0.92])
            ax.set_facecolor('#FFFFFF')
            ax.axis('off')
            page_no = start // lines_per_page + 1
            total_pages = (len(wrapped_lines) + lines_per_page - 1) // lines_per_page
            header = f'{title} — Analysis (page {page_no}/{total_pages})\n\n'
            ax.text(
                0.0, 1.0, header + '\n'.join(chunk),
                transform=ax.transAxes,
                va='top', ha='left',
                fontsize=8,
                family='DejaVu Sans Mono',
                wrap=False,
                color='#2d3436',
            )
            figures.append(fig)
        return figures

    def _write_interpretability_analysis_pdf(
        self,
        file_path: str,
        text: str,
        *,
        method: str = '',
        plot_id: str = '',
    ) -> None:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt

        figures = self._interpretability_analysis_export_figures(
            text, method=method, plot_id=plot_id,
        )
        try:
            with PdfPages(file_path) as pdf:
                for fig in figures:
                    pdf.savefig(fig, facecolor='white', edgecolor='none')
        finally:
            for fig in figures:
                try:
                    plt.close(fig)
                except Exception:
                    pass

    def _write_interpretability_analysis_docx(
        self,
        file_path: str,
        text: str,
        *,
        method: str = '',
        plot_id: str = '',
    ) -> None:
        try:
            from docx import Document
            from docx.shared import Pt
        except ImportError as exc:
            raise RuntimeError(
                'Word export requires the python-docx package.\n'
                'Install it with: pip install python-docx'
            ) from exc

        doc = Document()
        title = self._interpretability_popup_title(method, plot_id) if method or plot_id else 'Interpretability Analysis'
        heading = doc.add_heading(title, level=1)
        for run in heading.runs:
            run.font.size = Pt(16)

        for raw in (text or '').splitlines():
            paragraph = doc.add_paragraph(raw)
            for run in paragraph.runs:
                run.font.size = Pt(11)
                run.font.name = 'Calibri'
        doc.save(file_path)

    def _toggle_interpretability_plot_analysis(self, popup) -> None:
        """Show or hide the analysis column beside the plot."""
        panel = getattr(popup, 'analysis_panel', None)
        splitter = getattr(popup, 'plot_analysis_splitter', None)
        if panel is None:
            return
        show = not bool(getattr(popup, 'analysis_visible', False))
        popup.analysis_visible = show
        panel.setVisible(show)
        if show:
            self._fill_interpretability_plot_analysis(popup)
            if splitter is not None:
                total = max(splitter.width(), 1)
                # About 62% plot / 38% analysis
                left = int(total * 0.62)
                splitter.setSizes([left, max(total - left, 280)])
        else:
            self._sync_interpretability_analysis_action_buttons(popup)
        analyze_btn = getattr(popup, 'analyze_btn', None)
        if analyze_btn is not None:
            analyze_btn.setText('Hide Analysis' if show else 'Analyze')

    def show_interpretability_plot_popup(
        self,
        plot_id,
        method,
        pkl_file,
        train_file,
        test_file,
        cached_session=None,
    ):
        """Create and show a popup window for interpretability plot"""
        # Create popup dialog
        popup = QDialog(self.parent)
        popup.setWindowTitle(self._interpretability_popup_title(method, plot_id))
        popup.setModal(False)
        popup.setMinimumSize(1000, 700)
        popup.resize(1200, 800)
        popup.setWindowFlags(
            Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint,
        )
        
        # Set window icon and style
        popup.setStyleSheet("""
            QDialog {
                background-color: #ffffff;
                border: 2px solid #6c5ce7;
                border-radius: 10px;
            }
        """)
        
        # Create main layout
        layout = QVBoxLayout(popup)
        layout.setContentsMargins(10, 10, 10, 10)  # Reduced margins for more space
        layout.setSpacing(10)  # Reduced spacing
        
        # Close button removed - users can use window's standard close button
        
        # Progress bar section at the top (moved to top for larger plot area)
        progress_widget = QWidget()
        progress_layout = QHBoxLayout(progress_widget)  # Horizontal for compact layout
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(8)
        
        progress_label = QLabel("Processing Status:")
        progress_label.setStyleSheet("font-size: 9px; font-weight: bold; color: #2d3436;")
        progress_label.setFixedWidth(100)
        progress_layout.addWidget(progress_label)
        
        progress_bar = QProgressBar()
        progress_bar.setMinimum(0)
        progress_bar.setMaximum(100)
        progress_bar.setValue(0)
        progress_bar.setFormat("%p% - %v")
        progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #dee2e6;
                border-radius: 3px;
                text-align: center;
                font-size: 8px;
                height: 18px;
                background-color: #f8f9fa;
            }
            QProgressBar::chunk {
                background-color: #6c5ce7;
                border-radius: 2px;
            }
        """)
        progress_layout.addWidget(progress_bar)
        
        status_label = QLabel("Initializing...")
        status_label.setStyleSheet("font-size: 8px; color: #6c757d; font-style: italic;")
        status_label.setFixedWidth(150)
        progress_layout.addWidget(status_label)

        # Cached sessions render synchronously (no real progress to show).
        if cached_session is None:
            layout.addWidget(progress_widget)

        plot_section = QWidget()
        plot_section.setObjectName('InterpretabilityPlotSection')
        plot_section.setStyleSheet("""
            QWidget#InterpretabilityPlotSection {
                background-color: #FFFFFF;
            }
        """)
        plot_section_layout = QVBoxLayout(plot_section)
        plot_section_layout.setContentsMargins(0, 0, 0, 0)
        plot_section_layout.setSpacing(0)

        # False so AlignCenter can center a content-sized plot_widget when it
        # is smaller than the viewport (True forces the widget to fill width).
        plot_scroll = QScrollArea()
        plot_scroll.setWidgetResizable(False)
        plot_scroll.setAlignment(Qt.AlignCenter)
        plot_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        plot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        plot_scroll.setFrameShape(QFrame.NoFrame)
        plot_bg = theme_tokens()['content_panel_bg']
        plot_scroll.setStyleSheet(f'QScrollArea {{ background-color: {plot_bg}; border: none; }}')
        plot_scroll.viewport().setStyleSheet(f'background-color: {plot_bg};')

        plot_widget = QWidget()
        plot_widget.setStyleSheet(f'background-color: {plot_bg};')
        plot_widget.plot_scroll = plot_scroll
        plot_widget._viewport_resize_filter = _InterpretPlotViewportResizeFilter(self, plot_widget)
        plot_scroll.viewport().installEventFilter(plot_widget._viewport_resize_filter)

        popup.style_state = {
            'font_size': INTERPRET_DEFAULT_FONT_SIZE,
            'bar_color_preset': INTERPRET_DEFAULT_COLOR_PRESET,
            'text_rotation': INTERPRET_DEFAULT_FORCE_TEXT_ROTATION,
            'hide_density_bar': False,
        }
        popup.interpret_obj = None
        popup.analysis_visible = False

        analyze_btn = QPushButton('Analyze')
        analyze_btn.setFixedSize(120, 35)
        analyze_btn.setEnabled(False)
        analyze_btn.setCursor(Qt.PointingHandCursor)
        analyze_btn.setStyleSheet(brand_export_plot_button_qss())
        analyze_btn.setToolTip(
            'Show a plain-language guide for this plot (what it is, how to read it, what looks useful).',
        )

        export_btn = QPushButton("💾 Export Plot")
        export_btn.setFixedSize(120, 35)
        export_btn.setEnabled(False)
        export_btn.setStyleSheet(brand_export_plot_button_qss())
        popup.plot_widget = plot_widget
        popup.analyze_btn = analyze_btn
        popup.export_btn = export_btn
        popup.plot_id = plot_id
        popup.method = method

        def _redraw_popup_plot() -> None:
            if popup.interpret_obj is None:
                return
            popup.setWindowTitle(self._interpretability_popup_title(method, popup.plot_id))
            self._display_interpretability_plot(
                plot_widget,
                popup.plot_id,
                method,
                popup.interpret_obj,
                popup.export_btn,
                popup=popup,
            )

        toolbar_widget = self._build_interpretability_plot_toolbar(
            popup, plot_widget, plot_id, method, _redraw_popup_plot,
        )
        survshap_time_row = self._build_survshap_time_row(
            popup, plot_widget, plot_id, method, _redraw_popup_plot,
        )

        # Show loading message initially
        if cached_session:
            loading_text = 'Rendering plot…'
        elif method_uses_session_on_demand(method):
            loading_text = 'Computing plot…'
        else:
            loading_text = '🔄 Waiting to start analysis…'
        loading_label = QLabel(loading_text)
        loading_label.setAlignment(Qt.AlignCenter)
        loading_label.setStyleSheet("""
            QLabel {
                font-size: 14px;
                color: #6c5ce7;
                font-weight: bold;
                padding: 20px;
            }
        """)
        plot_layout = QVBoxLayout(plot_widget)
        plot_layout.setAlignment(Qt.AlignCenter)
        plot_layout.setContentsMargins(8, 8, 8, 8)
        plot_layout.setSpacing(0)
        plot_layout.addWidget(loading_label)

        plot_scroll.setWidget(plot_widget)
        if survshap_time_row is not None:
            plot_section_layout.addWidget(survshap_time_row)
        plot_section_layout.addWidget(plot_scroll, 1)
        plot_section_layout.addWidget(toolbar_widget)

        analysis_panel = QWidget()
        analysis_panel.setObjectName('InterpretabilityAnalysisPanel')
        analysis_panel.setMinimumWidth(280)
        analysis_panel.setStyleSheet("""
            QWidget#InterpretabilityAnalysisPanel {
                background-color: #ffffff;
                border: 2px solid #dee2e6;
                border-radius: 8px;
            }
        """)
        analysis_layout = QVBoxLayout(analysis_panel)
        analysis_layout.setContentsMargins(10, 8, 10, 8)
        analysis_layout.setSpacing(6)

        analysis_header = QWidget()
        analysis_header_layout = QHBoxLayout(analysis_header)
        analysis_header_layout.setContentsMargins(0, 0, 0, 0)
        analysis_header_layout.setSpacing(6)
        analysis_title = QLabel('Analysis')
        analysis_title.setStyleSheet('font-weight: bold; font-size: 13px; color: #2d3436;')
        analysis_header_layout.addWidget(analysis_title)
        analysis_header_layout.addStretch()

        copy_analysis_btn = QPushButton('Copy')
        copy_analysis_btn.setFixedHeight(28)
        copy_analysis_btn.setCursor(Qt.PointingHandCursor)
        copy_analysis_btn.setEnabled(False)
        copy_analysis_btn.setToolTip('Copy the analysis text to the clipboard.')
        copy_analysis_btn.setStyleSheet(brand_compact_button_qss('secondary', font_size='11px', padding='4px 10px'))
        copy_analysis_btn.clicked.connect(
            lambda: self._copy_interpretability_plot_analysis(popup),
        )

        export_analysis_btn = QPushButton('Export Analysis')
        export_analysis_btn.setFixedHeight(28)
        export_analysis_btn.setCursor(Qt.PointingHandCursor)
        export_analysis_btn.setEnabled(False)
        export_analysis_btn.setToolTip('Save the analysis as .txt, .md, .pdf, or Word (.docx).')
        export_analysis_btn.setStyleSheet(brand_compact_button_qss('primary', font_size='11px', padding='4px 10px'))
        export_analysis_btn.clicked.connect(
            lambda: self._export_interpretability_plot_analysis(popup),
        )

        analysis_header_layout.addWidget(copy_analysis_btn)
        analysis_header_layout.addWidget(export_analysis_btn)
        analysis_layout.addWidget(analysis_header)

        analysis_text = QTextEdit()
        analysis_text.setReadOnly(True)
        analysis_text.setPlaceholderText(
            'Click Analyze for a plain-language guide to this plot.',
        )
        analysis_text.setStyleSheet("""
            QTextEdit {
                background-color: #f8f9fa;
                border: 1px solid #dee2e6;
                border-radius: 6px;
                padding: 8px;
                font-size: 13px;
                color: #2d3436;
            }
        """)
        analysis_layout.addWidget(analysis_text, 1)
        analysis_panel.setVisible(False)
        popup.analysis_panel = analysis_panel
        popup.analysis_text = analysis_text
        popup.copy_analysis_btn = copy_analysis_btn
        popup.export_analysis_btn = export_analysis_btn

        plot_analysis_splitter = QSplitter(Qt.Horizontal)
        plot_analysis_splitter.setChildrenCollapsible(False)
        plot_analysis_splitter.addWidget(plot_section)
        plot_analysis_splitter.addWidget(analysis_panel)
        plot_analysis_splitter.setStretchFactor(0, 3)
        plot_analysis_splitter.setStretchFactor(1, 2)
        popup.plot_analysis_splitter = plot_analysis_splitter
        layout.addWidget(plot_analysis_splitter, 1)

        # Analyze (left of Export), bottom-right of the dialog
        button_widget = QWidget()
        button_layout = QHBoxLayout(button_widget)
        button_layout.setContentsMargins(0, 4, 0, 0)

        analyze_btn.clicked.connect(
            lambda: self._toggle_interpretability_plot_analysis(popup),
        )
        export_btn.clicked.connect(
            lambda: self.export_interpretability_plot(popup),
        )
        button_layout.addStretch()
        button_layout.addWidget(analyze_btn)
        button_layout.addWidget(export_btn)
        layout.addWidget(button_widget)
        
        if cached_session is not None:
            progress_bar.setValue(100)
            status_label.setText('Rendering plot…')
            interpret_obj = cached_session.get('interpret')
            popup.show()
            self._display_interpretability_plot(
                plot_widget, plot_id, method, interpret_obj, export_btn, popup=popup,
            )
            status_label.setText('Plot ready')
            for i in reversed(range(plot_layout.count())):
                item = plot_layout.itemAt(i)
                if item and item.widget() is loading_label:
                    loading_label.hide()
                    plot_layout.removeWidget(loading_label)
                    loading_label.deleteLater()
                    break
            popup.finished.connect(lambda _result: cleanup_interpretability_popup(popup))
            return

        # Fallback when the cache is missing: run the full analysis thread
        analysis_thread = InterpretabilityAnalysisThread(
            plot_id,
            method,
            pkl_file,
            train_file,
            test_file,
            self,
            allow_schema_auto_align=self._allow_interpret_schema_auto_align(),
            explain_split=self._interpret_on_demand_explain_split(),
            external_file=self._interpret_external_path(),
            shap_class_index=(
                self._ui_shap_class_index()
                if method in ('SHAP', 'Kernel SHAP')
                else None
            ),
            **self._survshap_thread_kwargs(method),
        )
        analysis_thread.progress_updated.connect(progress_bar.setValue)
        analysis_thread.status_updated.connect(status_label.setText)
        analysis_thread.plot_ready.connect(
            lambda: self._display_interpretability_plot(
                plot_widget,
                analysis_thread.plot_id,
                analysis_thread.method,
                analysis_thread.interpret_obj,
                export_btn,
                popup=popup,
            ),
        )
        analysis_thread.error_occurred.connect(lambda msg: self._handle_interpretability_error(popup, msg))
        
        # Start the thread
        analysis_thread.start()
        
        # Store thread reference to prevent garbage collection
        popup.analysis_thread = analysis_thread
        
        popup.finished.connect(lambda _result: cleanup_interpretability_popup(popup))

        # Show the popup
        popup.show()

    def _finalize_interpret_figure(self, fig, interpret) -> None:
        """Apply plot background/theme after generation (Classification uses dark-aware theme)."""
        finalize_interpretability_figure_background(
            fig,
            gui_mode=getattr(interpret, 'gui_mode', None) or self._current_gui_mode(),
            interpret=interpret,
        )

    def _generate_plot_by_id(self, plot_id, method, interpret, fig, style_state=None):
        """Generate specific plot based on plot_id and method"""
        if getattr(interpret, 'gui_mode', None) == 'classification':
            fig._interpret_gui_mode = 'classification'
        try:
            if method == 'SurvSHAP' or plot_id.startswith('survshap_'):
                split = self._interpret_local_split()
                instance_idx = self._interpret_instance_index(interpret, split=split)
                if 'survshap_dependence' in str(plot_id):
                    interpret._survshap_dependence_feature = (
                        self._interpret_shap_dependence_feature(interpret) or ''
                    )
                    X_for_color = None
                    for attr in (
                        'survshap_X_display',
                        'survshap_X_explain',
                        'X_test',
                        'X_train',
                    ):
                        candidate = getattr(interpret, attr, None)
                        if candidate is not None:
                            X_for_color = candidate
                            break
                    try:
                        from shared.interpretability.interpretability_session import resolve_shap_dependence_interaction_index
                        interpret._survshap_dependence_color = resolve_shap_dependence_interaction_index(
                            X_for_color,
                            self._interpret_shap_dependence_color_choice(),
                        )
                    except Exception:
                        interpret._survshap_dependence_color = 'auto'
                generate_survshap_plot(
                    plot_id, interpret, fig, style_state=style_state,
                    instance_index=instance_idx,
                    instance_label=self._interpret_instance_display_label(instance_idx),
                    instance_split=split,
                )
                fig.tight_layout()
                enforce_white_figure_background(fig)
                return

            if method == 'SurvivalLIME' or plot_id.startswith('survival_lime_'):
                interpret.explain_split = self._interpret_local_split()
                split = self._interpret_local_split()
                survlime_role = self._survlime_plot_instance_role(plot_id)
                instance_idx = self._interpret_instance_index(
                    interpret,
                    split=split,
                    survlime_role=survlime_role,
                )
                generate_survival_lime_plot(
                    plot_id, interpret, fig,
                    instance_index=instance_idx,
                    instance_label=self._interpret_instance_display_label(instance_idx),
                )
                fig.tight_layout()
                enforce_white_figure_background(fig)
                return

            if method == 'Cox Coefficients' or plot_id.startswith('cox_'):
                generate_cox_coefficient_plot(plot_id, interpret, fig)
                fig.tight_layout()
                enforce_white_figure_background(fig)
                return

            if method == 'AFT Acceleration Factors' or plot_id.startswith('aft_'):
                generate_aft_acceleration_plot(plot_id, interpret, fig)
                fig.tight_layout()
                enforce_white_figure_background(fig)
                return

            # For SHAP plots, they handle everything internally (save to buffer and display)
            if method in ["SHAP", "Kernel SHAP"]:
                if method == "SHAP":
                    self._generate_shap_plot(plot_id, interpret, fig, style_state=style_state)
                elif method == "Kernel SHAP":
                    self._generate_kernel_shap_plot(plot_id, interpret, fig, style_state=style_state)
            else:
                # For other methods, use the standard approach
                ax = fig.add_subplot(111)
                if method == "LIME":
                    self._generate_lime_plot(plot_id, interpret, ax)
                elif method == "Permutation Importance":
                    self._generate_permutation_plot(plot_id, interpret, ax)
                elif method == "Partial Dependence Plot":
                    self._generate_pdp_plot(plot_id, interpret, ax)
                elif method == "ICE":
                    self._generate_ice_plot(plot_id, interpret, ax)
            
            fig.tight_layout()
            self._finalize_interpret_figure(fig, interpret)
            
        except Exception as e:
            import traceback
            # Show error message in the plot
            fig.clear()
            ax = fig.add_subplot(111)
            error_text = f"Error generating plot:\n{str(e)}"
            ax.text(0.5, 0.5, error_text, 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, color='red')
            ax.set_title(f"Error - {plot_id.replace('_', ' ').title()}", fontsize=14, fontweight='bold')

    def show_interpretability_method_info(self, method):
        """Show information about the selected interpretability method."""
        
        # Define information for each interpretability method
        method_info = {
            'SHAP': {
                'title': 'SHAP (SHapley Additive exPlanations)',
                'description': (
                    'The SHAP method explains model predictions by showing how much each feature '
                    'contributed, positively or negatively, to a specific prediction. It\'s based on '
                    'Shapley values, a concept from game theory that fairly splits credit for an '
                    'outcome among all contributing factors, here applied to distribute a prediction\'s '
                    'outcome among the input features.\n\n'
                    'In this implementation, the most efficient calculation algorithm for your model is '
                    'automatically selected (for example, TreeSHAP for tree-based models, Exact for '
                    'small feature sets, or Permutation otherwise). The selected algorithm is shown '
                    'after preparing the explainer.\n\n'
                    'Note: this is not Kernel SHAP. If you specifically need that approach, use the '
                    'separate KernelSHAP method instead.\n\n'
                    'Technical details: this method uses shap.Explainer, a class from the SHAP package '
                    'that automatically dispatches to the most efficient underlying algorithm for your '
                    'model. For further details, see shap.Explainer in the SHAP package documentation.'
                ),
                'parameters': 'max_features: Maximum number of features to display in plots (default: 20)\nalgorithm: auto (shap.Explainer selects among exact, permutation, partition, tree, linear, additive, deep)',
                'default_values': 'Default Values:\n- max_features = 20\n- shap.Explainer algorithm = auto',
                'advantages': '- Unified framework for feature importance\n- Satisfies game-theoretic properties\n- Auto-selects an efficient estimator for the model\n- Provides both global and local explanations\n- Well-documented and widely used',
                'disadvantages': '- Can be computationally expensive\n- Requires background data\n- Auto choice depends on the model/masker, not a user setting\n- Memory intensive for many features',
                'link': 'https://shap.readthedocs.io/en/latest/generated/shap.Explainer.html'
            },
            'Kernel SHAP': {
                'title': 'Kernel SHAP',
                'description': 'A model-agnostic version of SHAP that uses a weighted linear regression to approximate SHAP values. It is slower than tree-based SHAP but works with any model type.',
                'parameters': 'max_features: Maximum number of features to display in plots (default: 20)',
                'default_values': 'Default Values:\n- max_features = 20',
                'advantages': '- Model-agnostic (works with any model)\n- Provides SHAP values for any model\n- Easy to use\n- Good approximation of SHAP values',
                'disadvantages': '- Slower than tree-based SHAP\n- Requires background data\n- May be inaccurate for complex models\n- Computationally expensive',
                'link': 'https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html'
            },
            'LIME': {
                'title': 'LIME (Local Interpretable Model-agnostic Explanations)',
                'description': 'LIME explains individual predictions by approximating the model locally with an interpretable model. It perturbs the input and observes how predictions change to understand feature importance.',
                'parameters': 'num_features: Number of features to include in explanation (default: all features)',
                'default_values': 'Default Values:\n- num_features = all features',
                'advantages': '- Model-agnostic\n- Provides local explanations\n- Easy to understand\n- Fast for individual predictions\n- Good for explaining single instances',
                'disadvantages': '- Only provides local explanations\n- May not capture global patterns\n- Sensitive to perturbation method\n- Can be unstable',
                'link': 'https://github.com/marcotcr/lime'
            },
            'Permutation Importance': {
                'title': 'Permutation Importance',
                'description': 'Measures feature importance by calculating how much the model\'s performance decreases when a feature\'s values are randomly shuffled. A larger decrease indicates higher importance.',
                'parameters': 'random_state: Seed for reproducibility (default: 1)',
                'default_values': 'Default Values:\n- random_state = 1',
                'advantages': '- Model-agnostic\n- Easy to understand\n- Computationally efficient\n- Provides global feature importance\n- Works with any model',
                'disadvantages': '- May be biased for correlated features\n- Requires model retraining\n- Can be slow for many features\n- May not capture interactions',
                'link': 'https://scikit-learn.org/stable/modules/permutation_importance.html'
            },
            'Partial Dependence Plot': {
                'title': 'Partial Dependence Plot (PDP)',
                'description': 'Shows the marginal effect of one or two features on the predicted outcome. It plots how the average prediction changes as the feature value changes, while averaging over all other features.',
                'parameters': 'feature: Feature(s) to plot (default: feature with max SHAP value)',
                'default_values': 'Default Values:\n- Uses feature with maximum SHAP value',
                'advantages': '- Easy to interpret\n- Shows feature effects clearly\n- Works with any model\n- Can show interactions (2D PDP)\n- Intuitive visualization',
                'disadvantages': '- Assumes features are independent\n- May be misleading with correlated features\n- Can be slow for many features\n- Limited to 1-2 features at a time',
                'link': 'https://scikit-learn.org/stable/modules/partial_dependence.html'
            },
            'ICE': {
                'title': 'ICE (Individual Conditional Expectation)',
                'description': 'Shows one curve per instance to illustrate how the prediction changes as a single feature varies, revealing heterogeneous effects that PDP can average away.',
                'parameters': 'feature: Feature to plot (default: feature with max SHAP value); subsample: optional to reduce number of curves',
                'default_values': 'Default Values:\n- Uses feature with maximum SHAP value\n- Uses full test set for curves',
                'advantages': '- Reveals individual (instance-level) effects\n- Highlights heterogeneity hidden by PDP\n- Works with any model\n- Complements PDP',
                'disadvantages': '- Can be cluttered with many instances\n- Harder to read than PDP for large datasets\n- Only single-feature view in current UI',
                'link': 'https://scikit-learn.org/stable/modules/partial_dependence.html'
            },
            'SurvSHAP': {
                'title': 'SurvSHAP(t) — time-dependent Shapley values on 1−S(t)',
                'description': (
                    'Compute uses the published SurvSHAP(t) algorithm (Krzyzinski, Spytek, '
                    'Baniecki & Biecek, 2023) via the MIT-licensed survshap package — genuine '
                    'Shapley attributions over the evaluation-time grid for All patients or a '
                    'Sample of N. Values are reported for event probability 1−S(t) '
                    '(positive = higher event risk). Use Save SHAP Values / Load SHAP Values '
                    'on the Compute row to keep a {combo}_SurvSHAP_{split}.npz archive and '
                    'restore it later without recomputing (the file must match this combo). '
                    'Results are also saved under Interpretability/SurvSHAP/ in the results '
                    'folder and reloaded on Compute when the fingerprint matches. Explainer '
                    'Configuration controls All vs Sample; background rows and parallel jobs '
                    'are managed automatically.'
                ),
                'parameters': (
                    'Patients: All or Sample size; Explain-on split; '
                    'Save SHAP Values / Load SHAP Values (.npz); '
                    'Local Explanation Instance lists only explained patients'
                ),
                'default_values': (
                    'Sample of 100 patients; background 100 (auto-shrink toward 50 on slow/large '
                    'RSF); evaluation horizons from Final_Results / File Selection; '
                    'Save default name {combo_stem}_SurvSHAP_{split}.npz'
                ),
                'advantages': (
                    '- SurvSHAP(t) implementation matching the published algorithm\n'
                    '- Time-varying feature effects across horizons\n'
                    '- User speed levers (Sample) plus Save/Load .npz and results-folder cache\n'
                    '- Works with Cox, AFT, RSF, SGBM, DeepSurv when S(t) is defined\n'
                    '- Not available for SSVM (risk ranking only; no S(t) curves)'
                ),
                'disadvantages': (
                    '- Can be slow on large cohorts (especially RSF / Extra Survival Trees)\n'
                    '- Sample mode shows fewer points on Summary / Dependence\n'
                    '- Requires duration/event CSVs and the survshap package\n'
                    '- Load rejects a .npz whose name does not match the current combo'
                ),
                'link': 'https://doi.org/10.1016/j.knosys.2022.110234'
            },
            'SurvivalLIME': {
                'title': 'SurvivalLIME (local Cox surrogate / 1−S(t|x) explanations)',
                'description': 'Native: the published SurvLIME algorithm (Kovalev, Utkin & Kasimov, 2020) — a locally-weighted Cox proportional-hazards surrogate fit to the black-box model\'s cumulative hazard curve around one instance, implemented from scratch (numpy/scipy) to avoid the GPL license of the only third-party SurvLIME package. LIME approximation: ordinary LIME regression on predicted event probability 1−S(t|x) at one evaluation horizon (days from the run).',
                'parameters': 'Explain on: Test or Train split. Each section row has its own Instance + ID — Local Cox Surrogate, Local Survival Plot, and Local Tables are independent.',
                'default_values': 'First test instance; all features; horizons from Final_Results / File Selection',
                'advantages': '- Native plots give one coefficient per feature, valid across all follow-up time (not tied to one horizon)\n- Model-agnostic\n- No GPL dependency',
                'disadvantages': '- Perturbation-based instability (both native and approximation)\n- Native fidelity depends on having enough observed events in the training data\n- Approximation mode explains only one horizon per plot',
                'link': 'https://doi.org/10.1016/j.knosys.2020.106164'
            },
            'Cox Coefficients': {
                'title': 'Cox PH — Coefficients & Hazard Ratios',
                'description': 'Intrinsic Cox proportional hazards interpretability: β coefficients, hazard ratios exp(β), and 95% confidence intervals from the fitted lifelines CoxPHFitter.',
                'parameters': 'max_features: top |β| features shown in forest/bar plots',
                'default_values': 'Coefficients read from the loaded Cox .pkl pipeline',
                'advantages': '- Standard clinical reporting (HR + CI)\n- No perturbation / fast\n- Matches Cox partial likelihood fit',
                'disadvantages': '- Cox PH only (not RSF / DeepSurv)\n- Assumes proportional hazards\n- Linear log-hazard effects',
                'link': 'https://lifelines.readthedocs.io/en/latest/CoxPHFitter.html',
            },
            'AFT Acceleration Factors': {
                'title': 'AFT — Acceleration Factors',
                'description': 'Intrinsic AFT interpretability from lifelines: β on the log-time scale (λ_ Weibull, μ_ Log-Normal, α_ Log-Logistic) and acceleration factors exp(β); the intercept (baseline scale) is not shown. AF > 1 means longer survival (protective); AF < 1 means shorter time to event.',
                'parameters': 'max_features: top |β| covariates shown in forest/bar plots',
                'default_values': 'Coefficients read from the loaded Weibull / Log-Normal / Log-Logistic AFT .pkl',
                'advantages': '- Direct time-scale interpretation\n- Standard for parametric AFT reporting\n- Fast (no SHAP/LIME run)',
                'disadvantages': '- AFT models only (Weibull, Log-Normal, Log-Logistic)\n- Time-scale covariates only (not the shape parameter or intercept)\n- Assumes AFT model form',
                'link': 'https://lifelines.readthedocs.io/en/latest/fitters/regression/WeibullAFTFitter.html',
            },
        }
        
        if method in method_info:
            info = method_info[method]
            session_note = ''
            if method == 'SHAP':
                algo = self._shap_algorithm_session_label(method)
                if algo:
                    session_note = (
                        f'\nThis session: shap.Explainer selected {algo} '
                        f'(algorithm=auto).\n'
                    )
            # Format the text without the link
            formatted_text = f"""
{info['title']}

Description:
{info['description']}
{session_note}
Parameters:
{info['parameters']}

{info['default_values']}

Advantages:
{info['advantages']}

Disadvantages:
{info['disadvantages']}
            """
            
            # Show information in a custom dialog with clickable link
            from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit
            from PyQt5.QtGui import QFont, QDesktopServices
            from PyQt5.QtCore import QUrl
            
            # Create custom dialog
            dialog = QDialog(self.parent)
            dialog.setWindowTitle(f"Information: {info['title']}")
            dialog.setMinimumSize(520, 480)
            dialog.resize(540, 560)
            
            layout = QVBoxLayout(dialog)
            
            # Create text display with smaller font
            text_display = QTextEdit()
            text_display.setReadOnly(True)
            text_display.setFont(QFont("Arial", 9))
            text_display.setAlignment(Qt.AlignLeft)
            text_display.setPlainText(formatted_text)
            layout.addWidget(text_display)
            
            # Create link section
            link_layout = QHBoxLayout()
            link_label = QLabel("For more information:")
            link_label.setFont(QFont("Arial", 12))
            link_layout.addWidget(link_label)
            
            # Create clickable link button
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
            link_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(info['link'])))
            link_layout.addWidget(link_button)
            link_layout.addStretch()
            layout.addLayout(link_layout)
            
            # Close button
            close_btn = QPushButton("Close")
            close_btn.setStyleSheet(brand_primary_button_qss(radius='4px', font_size='11px', padding='8px 20px'))
            close_btn.clicked.connect(dialog.close)
            layout.addWidget(close_btn)
            
            dialog.exec_()
        else:
            QMessageBox.warning(self.parent, "Method Not Found", f"No information available for method: {method}")
    
    def clear_interpretability_files(self):
        """Clear uploaded files and the prepared session for the current task only."""
        if not self._survshap_confirm_discard_or_save():
            return
        mode = self._current_gui_mode()
        self.invalidate_interpret_session_cache(
            f'interpretability files cleared ({mode})',
            gui_mode=mode if mode in self._interpret_mode_files else None,
        )
        if mode in self._interpret_mode_files:
            self._interpret_mode_files[mode] = self._empty_interpret_mode_entry(mode)
            self._apply_interpret_files_for_mode(mode)
        else:
            self.pkl_file_display.clear()
            self.train_features_display.clear()
            self.test_features_display.clear()
            if hasattr(self, 'external_features_display'):
                self.external_features_display.clear()

        if mode == 'survival':
            self._survival_detected_model_name = None
            self._update_survival_detected_model_label()
            if hasattr(self, 'survival_descriptive_warning'):
                self.survival_descriptive_warning.setVisible(False)
            self._populate_survival_method_combo()
        elif hasattr(self, 'method_combo'):
            self._refresh_method_combo()
        self._sync_interpret_files_to_mode_state(mode if mode in self._interpret_mode_files else None)
        self._refresh_interpret_split_combos()
        self._sync_prepare_explainer_ui()

        QMessageBox.information(
            self.parent,
            'Files Cleared',
            'Uploaded files and the prepared explainer for this task were cleared. '
            'Other tasks (classification / regression / survival) are unchanged.',
        )

    def clear_interpretability_selection(self):
        """Clear interpretability selections for the current task only."""
        mode = self._current_gui_mode()
        self.invalidate_interpret_session_cache(
            f'interpretability selection cleared ({mode})',
            gui_mode=mode if mode in self._interpret_mode_files else None,
        )
        if mode in self._interpret_mode_files:
            self._interpret_mode_files[mode] = self._empty_interpret_mode_entry(mode)
            self._apply_interpret_files_for_mode(mode)
        else:
            self.pkl_file_display.clear()
            self.train_features_display.clear()
            self.test_features_display.clear()
            if hasattr(self, 'external_features_display'):
                self.external_features_display.clear()

        if mode == 'survival':
            self._survival_detected_model_name = None
            self._update_survival_detected_model_label()
            if hasattr(self, 'survival_descriptive_warning'):
                self.survival_descriptive_warning.setVisible(False)
            self._populate_survival_method_combo()
            self._sync_interpret_files_to_mode_state('survival')
            self._refresh_interpret_split_combos()
            self._sync_prepare_explainer_ui()
            return

        if hasattr(self, 'method_combo'):
            self._refresh_method_combo()
        self._sync_interpret_files_to_mode_state(mode if mode in self._interpret_mode_files else None)
        self._refresh_interpret_split_combos()
        self._sync_prepare_explainer_ui()

    def reset_all_to_defaults(self) -> None:
        """Full reset used by Reset Configuration (all tasks, no confirmation dialog)."""
        self.invalidate_interpret_session_cache('reset configuration')
        for mode in ('classification', 'regression', 'survival'):
            self._interpret_mode_files[mode] = self._empty_interpret_mode_entry(mode)

        active = self._current_gui_mode()
        if active not in self._interpret_mode_files:
            active = 'classification'
        self._active_interpret_mode = active
        self._survival_detected_model_name = None
        self._interpret_test_sample_ids = None
        self._interpret_local_instance_by_method = {}

        if hasattr(self, 'pkl_file_display'):
            self._apply_interpret_files_for_mode(active)
            self._refresh_interpret_split_combos()

        if hasattr(self, 'interpret_pipeline_combo'):
            try:
                self._populate_interpret_pipeline_combo()
            except Exception:
                pass

        if active == 'survival':
            self._update_survival_detected_model_label()
            if hasattr(self, 'survival_descriptive_warning'):
                self.survival_descriptive_warning.setVisible(False)
            self._populate_survival_method_combo()
        elif hasattr(self, 'method_combo'):
            self._refresh_method_combo()

        if hasattr(self, 'plot_buttons_group'):
            self._clear_plot_buttons_layout()
            self.plot_buttons_group.setTitle('Available Plots')
            self._set_plot_buttons_enabled(False)

        self._sync_prepare_explainer_ui()
        self._refresh_interpretability_explanations_bar_for_mode()

    def _darken_color(self, color, factor=0.2):
        """Darken a hex color by a given factor"""
        # Remove # if present
        color = color.lstrip('#')
        # Convert to RGB
        r, g, b = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
        # Darken
        r = max(0, int(r * (1 - factor)))
        g = max(0, int(g * (1 - factor)))
        b = max(0, int(b * (1 - factor)))
        # Convert back to hex
        return f"#{r:02x}{g:02x}{b:02x}"

    def _generate_shap_plot(self, plot_id, interpret, fig, style_state=None):
        """Generate SHAP plots based on plot_id"""
        import matplotlib.pyplot as plt
        import numpy as np

        close_stale_matplotlib_figures()
        self._ensure_shap_values_for_selected_class(interpret)

        def _finish_shap_figure(shap_fig, base_title, *, plot_kind='summary', display_names=None):
            if getattr(interpret, 'gui_mode', None) == 'classification':
                shap_fig._interpret_gui_mode = 'classification'
            style_shap_figure(
                shap_fig,
                interpret,
                plot_kind=plot_kind,
                display_feature_names=display_names,
                font_size=self._interpret_popup_font_size(style_state),
                bar_color_preset=self._interpret_popup_bar_color_preset(style_state),
                text_rotation=self._interpret_popup_text_rotation(style_state),
            )
            title = shap_plot_title(base_title, interpret)
            if getattr(interpret, 'gui_mode', None) == 'classification':
                title += self._explained_class_title_suffix(
                    interpret, getattr(interpret, 'shap_values_class_index', None),
                )
            embed_figure_image_preserving_aspect(shap_fig, fig, title)

        try:
            shap_values_plot, X_plot = self._resolve_shap_values_and_X(interpret)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc

        # Set feature names on SHAP Explanation from the active explain split.
        if hasattr(X_plot, 'columns'):
            feature_names = X_plot.columns.tolist()
            try:
                if hasattr(shap_values_plot, 'feature_names'):
                    shap_values_plot.feature_names = feature_names
                if hasattr(shap_values_plot, '__dict__'):
                    shap_values_plot.__dict__['feature_names'] = feature_names
                if hasattr(shap_values_plot, 'data'):
                    if hasattr(shap_values_plot.data, 'columns'):
                        shap_values_plot.data.columns = feature_names
                    elif (
                        isinstance(shap_values_plot.data, (list, tuple))
                        and len(shap_values_plot.data) > 0
                    ):
                        try:
                            import pandas as pd
                            if isinstance(
                                shap_values_plot.data[0], (list, tuple, np.ndarray),
                            ):
                                shap_values_plot.data = pd.DataFrame(
                                    shap_values_plot.data, columns=feature_names,
                                )
                        except Exception:
                            pass
            except Exception:
                pass

        try:
            max_features = self.feature_count_spin.value() if hasattr(self, 'feature_count_spin') else getattr(
                interpret, 'max_features', 20,
            )
            top_indices = None
            shap_values_top = shap_values_plot
            X_top = X_plot
            try:
                if hasattr(shap_values_plot, "values") and shap_values_plot.values is not None:
                    mean_abs = np.abs(shap_values_plot.values).mean(0)
                    top_indices = np.argsort(mean_abs)[::-1][:max_features]
                elif hasattr(shap_values_plot, "__getitem__"):
                    top_indices = list(range(min(
                        max_features,
                        shap_values_plot.shape[1] if hasattr(shap_values_plot, "shape") else max_features,
                    )))
                if top_indices is not None and len(top_indices) > 0:
                    shap_values_top = shap_values_plot[:, top_indices]
                    if hasattr(X_plot, "iloc"):
                        X_top = X_plot.iloc[:, top_indices]
            except Exception:
                shap_values_top = shap_values_plot
                X_top = X_plot

            instance_idx = self._interpret_instance_index(interpret)

            if plot_id == "shap_summary":
                raw_names = list(getattr(X_top, 'columns', X_plot.columns))
                shap.summary_plot(
                    shap_values_top,
                    X_top,
                    feature_names=raw_names,
                    show=False,
                    plot_size=shap_summary_plot_size(len(raw_names), raw_names),
                )
                _finish_shap_figure(
                    plt.gcf(), 'Summary Plot', plot_kind='summary', display_names=raw_names,
                )
            elif plot_id == "shap_waterfall":
                feature_names = X_plot.columns.tolist() if hasattr(X_plot, 'columns') else None
                if feature_names:
                    try:
                        shap_explanation = shap_values_plot[instance_idx]
                        gui_mode = getattr(interpret, 'gui_mode', None)
                        if gui_mode == 'classification':
                            from shared.interpretability.interpretability_session import classification_explanation_with_display
                            shap_explanation = classification_explanation_with_display(
                                shap_explanation, interpret, instance_index=instance_idx,
                            )
                            display_row = interpret.classification_display_row(
                                instance_idx, split=interpret.explain_split,
                            )
                            shap.waterfall_plot(
                                shap_explanation,
                                max_display=max_features,
                                show=False,
                            )
                        elif gui_mode == 'regression':
                            from shared.interpretability.interpretability_session import regression_explanation_with_display
                            shap_explanation = regression_explanation_with_display(
                                shap_explanation, interpret, instance_index=instance_idx,
                            )
                            shap.waterfall_plot(
                                shap_explanation,
                                max_display=max_features,
                                show=False,
                            )
                        else:
                            shap.waterfall_plot(
                                shap_explanation,
                                max_display=max_features,
                                show=False,
                            )
                    except Exception as e:
                        print(f"Warning: Error in waterfall plot: {e}")
                        if getattr(interpret, 'gui_mode', None) == 'regression':
                            try:
                                from shared.interpretability.interpretability_session import regression_explanation_with_display
                                shap_explanation = regression_explanation_with_display(
                                    shap_values_plot[instance_idx],
                                    interpret,
                                    instance_index=instance_idx,
                                )
                                shap.waterfall_plot(
                                    shap_explanation, max_display=max_features, show=False,
                                )
                            except Exception:
                                shap.waterfall_plot(
                                    shap_values_plot[instance_idx],
                                    max_display=max_features,
                                    show=False,
                                )
                        else:
                            fallback = shap_values_plot[instance_idx]
                            if getattr(interpret, 'gui_mode', None) == 'classification':
                                try:
                                    from shared.interpretability.interpretability_session import classification_explanation_with_display
                                    fallback = classification_explanation_with_display(
                                        fallback, interpret, instance_index=instance_idx,
                                    )
                                except Exception:
                                    pass
                            shap.waterfall_plot(fallback, max_display=max_features, show=False)
                else:
                    shap.waterfall_plot(shap_values_plot[instance_idx], max_display=max_features, show=False)
                _finish_shap_figure(plt.gcf(), f'Waterfall Plot (instance {instance_idx + 1})', plot_kind='waterfall')
            elif plot_id == "shap_force":
                import pandas as pd

                base_value = shap_values_plot.base_values
                if hasattr(base_value, '__len__') and not isinstance(base_value, str):
                    if hasattr(base_value, '__getitem__'):
                        base_value = float(np.asarray(base_value[instance_idx]).ravel()[0])
                    else:
                        base_value = float(np.asarray(base_value).ravel()[0])

                feature_names = X_plot.columns.tolist() if hasattr(X_plot, 'columns') else None
                shap_row = shap_values_plot.values[instance_idx]
                feature_row = X_plot.iloc[instance_idx]

                max_display = min(max_features, FORCE_PLOT_MAX_DISPLAY)
                shap_slice, feat_slice, names_slice = aggregate_force_plot_features(
                    shap_row,
                    feature_row,
                    feature_names or list(range(len(shap_row))),
                    max_display=max_display,
                )
                features_df = pd.DataFrame([feat_slice], columns=names_slice)

                text_rotation = self._interpret_popup_text_rotation(style_state)
                force_figsize = force_plot_figsize(
                    len(names_slice), text_rotation=text_rotation,
                )
                shap.force_plot(
                    base_value,
                    shap_slice.reshape(1, -1),
                    features_df,
                    feature_names=names_slice,
                    matplotlib=True,
                    show=False,
                    figsize=force_figsize,
                    text_rotation=text_rotation,
                    contribution_threshold=FORCE_PLOT_CONTRIBUTION_THRESHOLD,
                )
                force_fig = plt.gcf()
                force_fig.set_size_inches(*force_figsize)
                force_fig.set_dpi(120)
                _finish_shap_figure(force_fig, f'Force Plot (instance {instance_idx + 1})', plot_kind='force')
            elif plot_id == "shap_bar":
                raw_names = list(getattr(X_plot, 'columns', []))
                shap.summary_plot(
                    shap_values_plot,
                    X_plot,
                    feature_names=raw_names,
                    plot_type='bar',
                    max_display=max_features,
                    show=False,
                    plot_size=shap_summary_plot_size(
                        min(max_features, len(raw_names) or max_features),
                        raw_names,
                    ),
                )
                bar_fig = plt.gcf()
                bar_ax = bar_fig.get_axes()[0] if bar_fig.get_axes() else None
                bar_tick_names = [
                    lbl.get_text()
                    for lbl in (bar_ax.get_yticklabels() if bar_ax is not None else [])
                    if (lbl.get_text() or '').strip()
                ]
                _finish_shap_figure(
                    bar_fig,
                    'Bar Plot (mean |SHAP|)',
                    plot_kind='bar',
                    display_names=bar_tick_names or raw_names or None,
                )
            elif plot_id == "shap_heatmap":
                feature_names = X_plot.columns.tolist() if hasattr(X_plot, 'columns') else None
                if feature_names:
                    try:
                        if hasattr(shap, 'Explanation'):
                            new_explanation = shap.Explanation(
                                values=shap_values_plot.values,
                                base_values=shap_values_plot.base_values,
                                data=X_plot.values if hasattr(X_plot, 'values') else shap_values_plot.data,
                                feature_names=feature_names,
                            )
                            shap.plots.heatmap(new_explanation, max_display=max_features, show=False)
                        else:
                            if hasattr(shap_values_plot, 'feature_names'):
                                shap_values_plot.feature_names = feature_names
                            shap.plots.heatmap(
                                shap_values_plot, max_display=max_features,
                                feature_names=feature_names, show=False,
                            )
                    except Exception as e:
                        print(f"Warning: Could not recreate Explanation with feature names: {e}")
                        shap.plots.heatmap(
                            shap_values_plot, max_display=max_features,
                            feature_names=feature_names, show=False,
                        )
                else:
                    shap.plots.heatmap(shap_values_plot, max_display=max_features, show=False)
                raw_names = list(getattr(X_plot, 'columns', []))
                _finish_shap_figure(
                    plt.gcf(), 'Heatmap', plot_kind='heatmap', display_names=raw_names or None,
                )
            elif plot_id == "shap_pdp":
                feature_to_plot = self._interpret_shap_dependence_feature(interpret)
                if feature_to_plot:
                    preset = self._interpret_popup_bar_color_preset(style_state)
                    positive_color, negative_color = interpret_bar_colors_from_preset(preset)
                    display_name = draw_shap_dependence_contribution(
                        shap_values_plot,
                        X_plot,
                        feature_to_plot,
                        interaction_index=self._interpret_shap_dependence_color_choice(),
                        class_index=getattr(interpret, 'shap_values_class_index', None),
                        cmap=shap_beeswarm_colormap(negative_color, positive_color),
                        show=False,
                    )
                    _finish_shap_figure(
                        plt.gcf(),
                        f'Dependence Scatter Plot — {display_name}',
                        plot_kind='dependence',
                    )
                else:
                    ax = fig.add_subplot(111)
                    ax.text(0.5, 0.5, "No feature selected for dependence scatter plot",
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title("SHAP Dependence Scatter Plot", fontsize=14, fontweight='bold')
            elif plot_id == "shap_violin":
                raw_names = list(getattr(X_top, 'columns', X_plot.columns))
                shap.violin_plot(
                    shap_values_top,
                    features=X_top,
                    feature_names=raw_names,
                    show=False,
                )
                _finish_shap_figure(
                    plt.gcf(), 'Violin Plot', plot_kind='violin', display_names=raw_names,
                )
            elif plot_id in ("shap_decision", "shap_decision_global"):
                raw_names = list(getattr(X_plot, 'columns', []))
                is_classification_local = (
                    plot_id == "shap_decision"
                    and getattr(interpret, 'gui_mode', None) == 'classification'
                )
                is_regression_local = (
                    plot_id == "shap_decision"
                    and getattr(interpret, 'gui_mode', None) == 'regression'
                )
                if is_classification_local:
                    from shared.interpretability.interpretability_session import classification_decision_plot_inputs
                    base_value, shap_values_array, features_df, raw_names = (
                        classification_decision_plot_inputs(
                            shap_values_plot, X_plot, interpret, instance_idx,
                        )
                    )
                    shap.decision_plot(
                        base_value,
                        shap_values_array,
                        features=features_df,
                        feature_names=raw_names,
                        show=False,
                    )
                    decision_title = f'Decision Plot (instance {instance_idx + 1})'
                elif is_regression_local:
                    from shared.interpretability.interpretability_session import regression_decision_plot_inputs
                    base_value, shap_values_array, features_df, raw_names = (
                        regression_decision_plot_inputs(
                            shap_values_plot, X_plot, interpret, instance_idx,
                        )
                    )
                    shap.decision_plot(
                        base_value,
                        shap_values_array,
                        features=features_df,
                        feature_names=raw_names,
                        show=False,
                    )
                    decision_title = f'Decision Plot (instance {instance_idx + 1})'
                else:
                    shap_values_array = (
                        shap_values_plot.values
                        if isinstance(shap_values_plot, shap.Explanation)
                        else shap_values_plot
                    )
                    shap.decision_plot(
                        interpret.expected_value,
                        shap_values_array,
                        features=X_plot,
                        feature_names=raw_names,
                        show=False,
                    )
                    decision_title = 'Decision Plot'
                _finish_shap_figure(
                    plt.gcf(), decision_title, plot_kind='decision', display_names=raw_names or None,
                )
        except Exception as e:
            import traceback
            # Clear and show error
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Error generating SHAP plot:\n{str(e)}", 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, color='red')
            ax.set_title(f"Error - {plot_id.replace('_', ' ').title()}", fontsize=14, fontweight='bold')

    def _generate_kernel_shap_plot(self, plot_id, interpret, fig, style_state=None):
        """Generate Kernel SHAP plots based on plot_id"""
        # Kernel SHAP uses the same plot types as regular SHAP
        self._generate_shap_plot(plot_id.replace("kernel_", ""), interpret, fig, style_state=style_state)
        # Update title if axes exist
        import matplotlib.pyplot as plt
        if len(fig.get_axes()) > 0:
            ax = fig.get_axes()[0]
            current_title = ax.get_title()
            ax.set_title(current_title.replace("SHAP", "Kernel SHAP"))

    def _lime_explainer_kwargs(self, interpret):
        """Return LIME mode kwargs and predict function for classification / regression / survival."""
        lime_mode, predict_fn = lime_task_settings(
            interpret.model,
            is_survival=getattr(interpret, 'is_survival', False),
            gui_mode=getattr(interpret, 'gui_mode', None),
        )
        kwargs: Dict[str, Any] = {'mode': lime_mode}
        if lime_mode == 'classification':
            class_labels = self._classification_class_labels(interpret)
            if class_labels:
                # Display names only; explanations are still requested by class index.
                kwargs['class_names'] = self._class_combo_display_labels(class_labels)
        return kwargs, predict_fn

    def _ensure_lime_explainer(self, interpret):
        """Reuse prepared LIME explainer when config matches; rebuild only on change."""
        lime_kwargs, predict_fn = self._lime_explainer_kwargs(interpret)
        extra = {k: v for k, v in lime_kwargs.items() if k != 'mode'}
        if hasattr(interpret, 'ensure_lime_explainer'):
            return interpret.ensure_lime_explainer(**extra)
        from lime import lime_tabular
        explainer = lime_tabular.LimeTabularExplainer(
            interpret.X_train.values,
            feature_names=interpret.X_train.columns,
            feature_selection='auto',
            **lime_kwargs,
        )
        return explainer, predict_fn

    def _resolve_pdp_estimator_and_data(self, interpret):
        """
        Return ``(estimator, X)`` for sklearn PDP/ICE.

        Custom explain wrappers (e.g. ``SurvivalExplainableModel``) are not sklearn
        estimators and must be unwrapped to the fitted inner step.
        """
        if getattr(interpret, 'gui_mode', None) == 'classification':
            from shared.interpretability.interpretability_session import classification_pdp_estimator_and_data
            pdp_ctx = classification_pdp_estimator_and_data(interpret)
            if pdp_ctx is not None:
                return pdp_ctx
        elif getattr(interpret, 'gui_mode', None) == 'regression':
            from shared.interpretability.interpretability_session import regression_pdp_estimator_and_data
            pdp_ctx = regression_pdp_estimator_and_data(interpret)
            if pdp_ctx is not None:
                return pdp_ctx

        wrapped = interpret.model
        X = self._interpret_feature_matrix(interpret)
        if X is None:
            raise ValueError('No feature matrix is loaded for PDP/ICE.')

        if isinstance(wrapped, SurvivalExplainableModel):
            est = wrapped.estimator
            ensure_survival_estimator_sklearn_fitted(est, X)
            return est, X

        if getattr(interpret, 'is_survival', False):
            ensure_survival_estimator_sklearn_fitted(wrapped, X)

        if isinstance(wrapped, DataFrameModelWrapper):
            return wrapped.model, X

        if hasattr(wrapped, 'model'):
            inner = getattr(wrapped, 'model', None)
            if inner is not None and inner is not wrapped:
                return inner, X

        if hasattr(wrapped, 'estimator'):
            return wrapped.estimator, X

        return wrapped, X

    def _resolve_survival_horizon_estimator(self, interpret, horizon_time: float):
        """
        Return ``(estimator, X)`` where ``estimator.predict`` yields 1−S(t|x) at
        ``horizon_time``, for sklearn PDP/ICE on horizon event probability.
        """
        wrapped = interpret.model
        X = self._interpret_feature_matrix(interpret)
        if X is None:
            raise ValueError('No feature matrix is loaded for PDP/ICE.')
        base = wrapped.estimator if isinstance(wrapped, SurvivalExplainableModel) else wrapped
        return SurvivalHorizonEstimator(base, horizon_time, X_reference=X), X

    def _permutation_importance_xlabel(self, interpret) -> str:
        metric = permutation_importance_metric_label(
            gui_mode=getattr(interpret, 'gui_mode', None),
            is_survival=bool(getattr(interpret, 'is_survival', False)),
            scoring=self._interpret_perm_scoring(),
        )
        if metric:
            return f'Permutation Importance ({metric} drop)'
        return 'Permutation Importance'

    def _lime_plot_title(self, interpret, base: str = 'LIME Local Explanation') -> str:
        if getattr(interpret, 'is_survival', False):
            title = f'{base} (Risk Score)'
        elif getattr(interpret, 'gui_mode', None) == 'regression':
            title = f'{base} (Regression Target)'
        else:
            title = base
        if getattr(interpret, 'gui_mode', None) == 'classification':
            title += self._explained_class_title_suffix(
                interpret, self._interpret_lime_class_index(interpret),
            )
        return title

    def _lime_explain_instance_kwargs(self, interpret) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        class_idx = self._interpret_lime_class_index(interpret)
        if class_idx is not None:
            kwargs['labels'] = (int(class_idx),)
        return kwargs

    def _lime_explain_instance(self, lime_explainer, interpret, predict_fn, num_features: int):
        split = self._interpret_local_split()
        instance_index = self._interpret_instance_index(interpret, split=split)
        explain_kwargs = self._lime_explain_instance_kwargs(interpret)
        labels = explain_kwargs.get('labels')
        if hasattr(interpret, 'explain_lime_instance') and lime_explainer is getattr(interpret, 'lime_explainer', None):
            explanation = interpret.explain_lime_instance(
                instance_index,
                predict_fn=predict_fn,
                num_features=num_features,
                labels=labels,
                split=split,
            )
            return explanation, instance_index
        X_split, _ = self._interpret_X_y_for_split(interpret, split)
        row = X_split.iloc[instance_index]
        return lime_explainer.explain_instance(
            row,
            predict_fn,
            num_features=num_features,
            **explain_kwargs,
        ), instance_index

    def _generate_lime_plot(self, plot_id, interpret, ax):
        """Generate LIME plots based on plot_id"""
        lime_explainer, predict_fn = self._ensure_lime_explainer(interpret)
        if plot_id == "lime_local":
            # Generate LIME local explanation
            try:
                explanation, instance_index = self._lime_explain_instance(
                    lime_explainer,
                    interpret,
                    predict_fn,
                    self._lime_n_features(interpret),
                )

                from shared.interpretability.interpretability_session import (
                    classification_lime_bar_labels,
                    lime_explanation_as_list,
                )

                lime_label = self._interpret_lime_class_index(interpret)
                exp_list = lime_explanation_as_list(explanation, label=lime_label)
                features, values = zip(*exp_list)
                y_pos = range(len(features))
                y_labels = list(features)
                if getattr(interpret, 'gui_mode', None) == 'classification':
                    display_row = interpret.classification_display_row(
                        instance_index, split=self._interpret_local_split(),
                    )
                    display_labels = classification_lime_bar_labels(
                        explanation, display_row, label=lime_label,
                    )
                    if display_labels and len(display_labels) == len(y_labels):
                        y_labels = display_labels
                elif getattr(interpret, 'gui_mode', None) == 'regression':
                    display_row = interpret.regression_display_row(
                        instance_index, split=self._interpret_local_split(),
                    )
                    display_labels = classification_lime_bar_labels(
                        explanation, display_row, label=lime_label,
                    )
                    if display_labels and len(display_labels) == len(y_labels):
                        y_labels = display_labels
                
                ax.barh(y_pos, values, height=0.52, color='#3498db', alpha=0.85)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(y_labels, fontsize=FEATURE_NAME_FONT_SIZE)
                ax.set_xlabel('Feature Importance', fontsize=9)
                ax.set_title(
                    self._lime_plot_title(
                        interpret,
                        f'LIME Local Explanation ({self._interpret_instance_display_label(instance_index)})',
                    ),
                    fontsize=14, fontweight='bold',
                )
            except Exception as e:
                ax.text(0.5, 0.5, f"LIME Error: {str(e)}", ha='center', va='center', transform=ax.transAxes)
        elif plot_id == "lime_importance":
            # Generate LIME feature importance by aggregating multiple local explanations
            try:
                import numpy as np

                from shared.interpretability.interpretability_session import (
                    classification_lime_importance_labels,
                    lime_explanation_as_list,
                    lime_feature_name_from_condition,
                )

                # Get feature importance by averaging explanations from multiple instances
                split = self._interpret_local_split()
                X_split, _ = self._interpret_X_y_for_split(interpret, split)
                if X_split is None:
                    raise ValueError(f'No {split} data loaded for LIME.')
                num_instances = min(10, len(X_split))
                feature_importance_dict = {}
                explain_kwargs = self._lime_explain_instance_kwargs(interpret)
                labels = explain_kwargs.get('labels')
                lime_label = labels[0] if labels else self._interpret_lime_class_index(interpret)
                lime_feature_names = list(
                    getattr(lime_explainer, 'feature_names', None)
                    or list(getattr(X_split, 'columns', []))
                )
                display_frame = None
                if getattr(interpret, 'gui_mode', None) == 'classification':
                    from shared.interpretability.interpretability_session import classification_display_frame
                    display_frame = classification_display_frame(interpret, split=split)
                elif getattr(interpret, 'gui_mode', None) == 'regression':
                    from shared.interpretability.interpretability_session import regression_display_frame
                    display_frame = regression_display_frame(interpret, split=split)
                
                for i in range(num_instances):
                    try:
                        if hasattr(interpret, 'explain_lime_instance'):
                            explanation = interpret.explain_lime_instance(
                                i,
                                predict_fn=predict_fn,
                                num_features=self._lime_n_features(interpret),
                                labels=labels,
                                split=split,
                            )
                        else:
                            explanation = lime_explainer.explain_instance(
                                X_split.iloc[i],
                                predict_fn,
                                num_features=self._lime_n_features(interpret),
                                **explain_kwargs,
                            )
                        exp_list = lime_explanation_as_list(explanation, label=lime_label)
                        
                        # Aggregate by feature name (not scaled rule text).
                        for condition, value in exp_list:
                            feat_key = lime_feature_name_from_condition(
                                condition, lime_feature_names,
                            )
                            if feat_key not in feature_importance_dict:
                                feature_importance_dict[feat_key] = []
                            feature_importance_dict[feat_key].append(abs(value))
                    except Exception:
                        continue
                
                if feature_importance_dict:
                    avg_importance = {
                        feat: np.mean(vals) for feat, vals in feature_importance_dict.items()
                    }
                    sorted_features = sorted(
                        avg_importance.items(), key=lambda x: x[1], reverse=True,
                    )
                    max_display = min(20, len(sorted_features))
                    top_features = sorted_features[:max_display]
                    
                    features, importances = zip(*top_features)
                    y_pos = range(len(features))
                    y_labels = list(features)
                    if getattr(interpret, 'gui_mode', None) == 'classification':
                        y_labels = classification_lime_importance_labels(
                            features,
                            display_frame=display_frame,
                            feature_names=lime_feature_names,
                        )
                    elif getattr(interpret, 'gui_mode', None) == 'regression':
                        y_labels = classification_lime_importance_labels(
                            features,
                            display_frame=display_frame,
                            feature_names=lime_feature_names,
                        )
                    
                    bars = ax.barh(y_pos, importances, color='steelblue', alpha=0.7, height=0.52)
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(y_labels, fontsize=FEATURE_NAME_FONT_SIZE)
                    ax.set_xlabel('Average Feature Importance (Absolute Value)', fontsize=11)
                    ax.set_title(
                        self._lime_plot_title(interpret, 'LIME Feature Importance (Aggregated)'),
                        fontsize=14, fontweight='bold',
                    )
                    ax.grid(axis='x', alpha=0.3)
                    
                    # Add value labels on bars
                    for i, (bar, imp) in enumerate(zip(bars, importances)):
                        ax.text(imp, bar.get_y() + bar.get_height()/2, 
                               f'{imp:.3f}', ha='left', va='center', fontsize=9)
                else:
                    ax.text(0.5, 0.5, "Could not generate LIME feature importance.\nPlease try Local Explanation instead.", 
                           ha='center', va='center', transform=ax.transAxes, fontsize=12)
                    ax.set_title("LIME Feature Importance", fontsize=14, fontweight='bold')
            except Exception as e:
                import traceback
                error_msg = f"Error generating LIME feature importance: {str(e)}"
                ax.text(0.5, 0.5, f"LIME Error:\n{error_msg}", 
                       ha='center', va='center', transform=ax.transAxes, fontsize=11, color='red')
                ax.set_title("LIME Feature Importance", fontsize=14, fontweight='bold')
        elif plot_id == "lime_table":
            # Generate LIME explanation table
            try:
                import pandas as pd

                explanation, instance_index = self._lime_explain_instance(
                    lime_explainer,
                    interpret,
                    predict_fn,
                    self._lime_n_features(interpret),
                )

                from shared.interpretability.interpretability_session import (
                    classification_lime_bar_labels,
                    lime_explanation_as_list,
                )

                lime_label = self._interpret_lime_class_index(interpret)
                exp_list = lime_explanation_as_list(explanation, label=lime_label)
                
                if exp_list:
                    features, values = zip(*exp_list)
                    display_labels = list(features)
                    if getattr(interpret, 'gui_mode', None) == 'classification':
                        display_row = interpret.classification_display_row(
                            instance_index, split=self._interpret_local_split(),
                        )
                        lime_labels = classification_lime_bar_labels(
                            explanation, display_row, label=lime_label,
                        )
                        if lime_labels and len(lime_labels) == len(display_labels):
                            display_labels = lime_labels
                    elif getattr(interpret, 'gui_mode', None) == 'regression':
                        display_row = interpret.regression_display_row(
                            instance_index, split=self._interpret_local_split(),
                        )
                        lime_labels = classification_lime_bar_labels(
                            explanation, display_row, label=lime_label,
                        )
                        if lime_labels and len(lime_labels) == len(display_labels):
                            display_labels = lime_labels
                    
                    # Create DataFrame for better table display
                    df = pd.DataFrame({
                        'Feature': display_labels,
                        'Importance': values
                    })
                    
                    # Sort by absolute importance
                    df['Abs_Importance'] = df['Importance'].abs()
                    df = df.sort_values('Abs_Importance', ascending=False)
                    df = df.drop('Abs_Importance', axis=1)
                    
                    # Limit to top features for display
                    max_display = min(15, len(df))
                    df_display = df.head(max_display)
                    
                    # Create table visualization
                    ax.axis('tight')
                    ax.axis('off')
                    
                    # Create table
                    table = ax.table(cellText=df_display.values,
                                   colLabels=['Feature', 'Importance'],
                                   cellLoc='left',
                                   loc='center',
                                   bbox=[0, 0, 1, 1])
                    
                    # Style the table
                    table.auto_set_font_size(False)
                    table.set_fontsize(9)
                    table.scale(1, 2)
                    style_lime_explanation_table(table, df_display)

                    title_color = matplotlib_theme_tokens()['title']
                    ax.set_title(
                        self._lime_plot_title(
                            interpret,
                            f'LIME Explanation Table ({self._interpret_instance_display_label(instance_index)})',
                        ),
                        fontsize=14, fontweight='bold', pad=20, color=title_color,
                    )
                else:
                    ax.text(
                        0.5, 0.5, "No LIME explanation data available.",
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=12, color=matplotlib_theme_tokens()['text'],
                    )
                    ax.set_title(
                        "LIME Explanation Table",
                        fontsize=14, fontweight='bold',
                        color=matplotlib_theme_tokens()['title'],
                    )
            except Exception as e:
                import traceback
                error_msg = f"Error generating LIME explanation table: {str(e)}"
                ax.text(0.5, 0.5, f"LIME Error:\n{error_msg}", 
                       ha='center', va='center', transform=ax.transAxes, fontsize=11, color='red')
                ax.set_title(
                    "LIME Explanation Table",
                    fontsize=14, fontweight='bold',
                    color=matplotlib_theme_tokens()['title'],
                )

    def _generate_permutation_plot(self, plot_id, interpret, ax):
        """Generate Permutation Importance plots based on plot_id"""
        try:
            split = self._interpret_perm_split()
            if getattr(interpret, 'is_survival', False):
                if split == 'test':
                    X_perm = interpret.X_test
                    duration_perm = getattr(interpret, 'duration_test', None)
                    event_perm = getattr(interpret, 'event_test', None)
                    if X_perm is None:
                        raise ValueError(
                            'No test selected-features data is loaded. '
                            'Use Train or External for permutation importance.'
                        )
                elif split == 'external':
                    X_perm = getattr(interpret, 'X_external', None)
                    duration_perm = getattr(interpret, 'duration_external', None)
                    event_perm = getattr(interpret, 'event_external', None)
                    if X_perm is None:
                        raise ValueError('External selected-features data is not loaded.')
                else:
                    X_perm = interpret.X_train
                    duration_perm = getattr(interpret, 'duration_train', None)
                    event_perm = getattr(interpret, 'event_train', None)
                importances, feature_names = compute_survival_permutation_importance(
                    interpret.model,
                    X_perm,
                    duration_perm,
                    event_perm,
                )
            else:
                X_split, y_split = self._interpret_X_y_for_split(interpret, split)
                if X_split is None:
                    if split == 'external':
                        raise ValueError(
                            'External selected-features data is not loaded. '
                            'Load the external CSV or switch Explain on to Train/Test.',
                        )
                    raise ValueError(
                        f'{split.title()} selected-features data is not loaded.',
                    )
                if y_split is None:
                    raise ValueError(
                        f'The {split.title()} file has no outcome column, and permutation '
                        'importance needs outcomes. Switch Explain on to Train/Test or load '
                        'an external file that includes the outcome.',
                    )
                importances, feature_names = compute_permutation_importance(
                    interpret.model,
                    X_split,
                    y_split,
                    gui_mode=getattr(interpret, 'gui_mode', None),
                    scoring=self._interpret_perm_scoring(),
                )
            split_label = split.title()
            metric = permutation_importance_metric_label(
                gui_mode=getattr(interpret, 'gui_mode', None),
                is_survival=bool(getattr(interpret, 'is_survival', False)),
                scoring=self._interpret_perm_scoring(),
            )
            title_suffix = f' ({split_label})'
            if metric and not getattr(interpret, 'is_survival', False):
                title_suffix = f' ({split_label}, {metric})'

            if plot_id == "perm_importance":
                y_pos = range(len(feature_names))
                ax.barh(y_pos, importances, height=0.52)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(feature_names, fontsize=FEATURE_NAME_FONT_SIZE)
                ax.set_xlabel(self._permutation_importance_xlabel(interpret))
                ax.set_title(f'Permutation Feature Importance{title_suffix}', fontsize=14, fontweight='bold')
            elif plot_id == "perm_plot":
                y_pos = range(len(feature_names))
                bars = ax.barh(y_pos, importances, color='skyblue', alpha=0.7, height=0.52)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(feature_names, fontsize=FEATURE_NAME_FONT_SIZE)
                ax.set_xlabel(self._permutation_importance_xlabel(interpret))
                ax.set_title(f'Permutation Importance Plot{title_suffix}', fontsize=14, fontweight='bold')
                
                # Add value labels on bars
                for i, bar in enumerate(bars):
                    width = bar.get_width()
                    ax.text(width, bar.get_y() + bar.get_height()/2, 
                           f'{width:.3f}', ha='left', va='center')
        except Exception as e:
            ax.text(0.5, 0.5, f"Permutation Error: {str(e)}", ha='center', va='center', transform=ax.transAxes)

    _PDP_ICE_SURVIVAL_HORIZONS = {
        'pdp_survival_1y': 365.0,
        'pdp_survival_3y': 1095.0,
        'ice_survival_1y': 365.0,
        'ice_survival_3y': 1095.0,
    }

    @staticmethod
    def _parse_pdp_ice_survival_horizon(plot_id: str):
        """Return (kind, days) for PDP/ICE 1−S(t) plots; kind is 'pdp' or 'ice'."""
        try:
            from survival_interpretability import parse_horizon_plot_id
        except ImportError:
            days = InterpretabilityGUI._PDP_ICE_SURVIVAL_HORIZONS.get(plot_id)
            if days is None:
                return None, None
            kind = 'ice' if 'ice' in plot_id else 'pdp'
            return kind, float(days)
        base, days = parse_horizon_plot_id(plot_id)
        if base == 'pdp_survival' and days is not None:
            return 'pdp', float(days)
        if base == 'ice_survival' and days is not None:
            return 'ice', float(days)
        return None, None

    # Keyword arguments of PartialDependenceDisplay.plot (the rest are computation only).
    _PDP_DISPLAY_PLOT_KWARGS = ('line_kw', 'ice_lines_kw', 'pd_line_kw', 'contour_kw')

    def _cached_pdp_display(self, interpret, plot_id, estimator, X, features, *, ax, **kwargs):
        """
        ``PartialDependenceDisplay.from_estimator`` cached on ``interpret``: a style
        redraw (colour, font size) re-plots the stored result instead of predicting
        again. Colours are applied afterwards by the figure styling.
        """
        from sklearn.inspection import PartialDependenceDisplay

        try:
            columns = tuple(str(c) for c in X.columns) if hasattr(X, 'columns') else None
        except Exception:
            columns = None
        key = (
            plot_id,
            id(getattr(interpret, 'model', None)),
            id(getattr(interpret, 'pipeline_model', None)),
            type(estimator).__name__,
            tuple(np.shape(X)),
            columns,
            repr(features),
            repr(sorted(kwargs.items())),
        )
        cache = getattr(interpret, '_pdp_display_cache', None)
        if not isinstance(cache, dict):
            cache = {}
            try:
                interpret._pdp_display_cache = cache
            except Exception:
                pass
        display = cache.get(key)
        if display is None:
            display = PartialDependenceDisplay.from_estimator(estimator, X, features, ax=ax, **kwargs)
            cache[key] = display
        else:
            plot_kwargs = {k: v for k, v in kwargs.items() if k in self._PDP_DISPLAY_PLOT_KWARGS}
            display.plot(ax=ax, **plot_kwargs)
        return display

    def _generate_survival_horizon_pdp_ice(self, plot_id, interpret, ax, kind: str):
        """Shared PDP/ICE rendering for 1−S(t|x)-at-horizon plot_ids."""

        _kind, horizon = self._parse_pdp_ice_survival_horizon(plot_id)
        if horizon is None:
            # Fallback for unexpected ids
            horizon = self._PDP_ICE_SURVIVAL_HORIZONS.get(plot_id)
        if horizon is None:
            ax.text(
                0.5, 0.5, f'Unknown survival {kind.upper()} plot: {plot_id}',
                ha='center', va='center', transform=ax.transAxes,
            )
            return
        if _kind is not None:
            kind = _kind
        base_model, X_pdp = self._resolve_survival_horizon_estimator(interpret, horizon)
        feature_to_plot = self._interpret_pdp_primary_feature(interpret)
        label = horizon_label_days(horizon)
        try:
            from survival_interpretability import HORIZON_EVENT_PROB_LABEL
        except ImportError:
            HORIZON_EVENT_PROB_LABEL = '1−S(t)'

        if not feature_to_plot:
            ax.text(0.5, 0.5, f"No features available for {kind.upper()}", ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{kind.upper()} — {HORIZON_EVENT_PROB_LABEL} at {label}', fontsize=14, fontweight='bold')
            return

        self._cached_pdp_display(
            interpret,
            plot_id,
            base_model,
            X_pdp,
            [feature_to_plot],
            ax=ax,
            **(ice_partial_dependence_kwargs() if kind == 'ice' else {'kind': 'average'}),
        )
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(f'Event probability {HORIZON_EVENT_PROB_LABEL} at {label}')
        name = 'ICE' if kind == 'ice' else 'PDP'
        ax.set_title(f'{name} — {HORIZON_EVENT_PROB_LABEL} at {label} — {feature_to_plot}', fontsize=14, fontweight='bold')

    def _generate_pdp_plot(self, plot_id, interpret, ax):
        """Generate Partial Dependence plots based on plot_id using sklearn"""
        try:
            pdp_kind, _days = self._parse_pdp_ice_survival_horizon(plot_id)
            if pdp_kind == 'pdp':
                self._generate_survival_horizon_pdp_ice(plot_id, interpret, ax, kind='pdp')
                return


            base_model, X_pdp = self._resolve_pdp_estimator_and_data(interpret)
            # Brute force like ICE: probabilities for classifiers whatever the scaler,
            # never tree 'recursion' log-odds.
            survival_pdp = getattr(interpret, 'is_survival', False)

            if hasattr(X_pdp, 'columns'):
                feature_names = X_pdp.columns.tolist()
            else:
                feature_names = [f'Feature_{i}' for i in range(np.asarray(X_pdp).shape[1])]
            
            if plot_id == "pdp_single":
                feature_to_plot = resolve_pdp_ice_feature_against_matrix(
                    self._interpret_pdp_primary_feature(interpret),
                    feature_names,
                )
                
                if feature_to_plot:
                    self._cached_pdp_display(
                        interpret,
                        plot_id,
                        base_model,
                        X_pdp,
                        [feature_to_plot],
                        ax=ax,
                        method='brute',
                    )
                    ax.set_title(
                        f"PDP (risk score) - {feature_to_plot}" if survival_pdp else f"PDP - {feature_to_plot}",
                        fontsize=14, fontweight='bold',
                    )
                    if survival_pdp:
                        ax.set_ylabel('Predicted risk score')
                else:
                    ax.text(0.5, 0.5, "No features available for PDP", ha='center', va='center', transform=ax.transAxes)
                    ax.set_title("Partial Dependence Plot", fontsize=14, fontweight='bold')
            elif plot_id == "pdp_two":
                if len(feature_names) >= 2:
                    feat_a = resolve_pdp_ice_feature_against_matrix(
                        self._interpret_pdp_primary_feature(interpret),
                        feature_names,
                    )
                    feat_b = resolve_pdp_ice_feature_against_matrix(
                        self._interpret_pdp_secondary_feature(interpret, feat_a),
                        feature_names,
                        exclude=[feat_a],
                    )
                    self._cached_pdp_display(
                        interpret,
                        plot_id,
                        base_model,
                        pdp_row_subsample(X_pdp),
                        [(feat_a, feat_b)],
                        ax=ax,
                        method='brute',
                        grid_resolution=PDP_TWO_GRID_RESOLUTION,
                    )
                    ax.set_title(f"2D PDP - {feat_a} vs {feat_b}", fontsize=14, fontweight='bold')
                else:
                    ax.text(0.5, 0.5, "Two Feature PDP\n(Not enough features)", 
                           ha='center', va='center', transform=ax.transAxes, fontsize=12)
                    ax.set_title("Two Feature Partial Dependence Plot", fontsize=14, fontweight='bold')
            elif plot_id == "pdp_grid":
                # Build a small grid of PDPs for the first few features
                # Use up to 4 features to keep the grid readable
                features_to_plot = feature_names[:4]
                if not features_to_plot:
                    ax.text(0.5, 0.5, "No features available for PDP Grid", ha='center', va='center', transform=ax.transAxes, fontsize=12)
                    ax.set_title("PDP Grid Plot", fontsize=14, fontweight='bold')
                else:
                    # Clear the parent figure and create a grid of subplots
                    fig = ax.figure
                    fig.clf()
                    
                    # Determine grid shape (2x2 for up to 4 features)
                    n_feats = len(features_to_plot)
                    n_rows = 2 if n_feats > 2 else 1
                    n_cols = 2 if n_feats > 1 else 1
                    
                    axes = fig.subplots(n_rows, n_cols, squeeze=False)
                    axes_flat = axes.flatten()
                    
                    self._cached_pdp_display(
                        interpret,
                        plot_id,
                        base_model,
                        X_pdp,
                        features_to_plot,
                        ax=axes_flat[:n_feats],
                        method='brute',
                    )
                    
                    # Remove any unused axes
                    for extra_ax in axes_flat[n_feats:]:
                        extra_ax.set_visible(False)
                    
                    fig.suptitle("PDP Grid", fontsize=14, fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, f"PDP Error: {str(e)}", ha='center', va='center', transform=ax.transAxes)

    def _generate_ice_plot(self, plot_id, interpret, ax):
        """Generate ICE plot (Individual Conditional Expectation) using sklearn"""
        try:
            ice_kind, _days = self._parse_pdp_ice_survival_horizon(plot_id)
            if ice_kind == 'ice':
                self._generate_survival_horizon_pdp_ice(plot_id, interpret, ax, kind='ice')
                return


            base_model, X_pdp = self._resolve_pdp_estimator_and_data(interpret)
            survival_ice = getattr(interpret, 'is_survival', False)
            
            if hasattr(X_pdp, 'columns'):
                feature_names = X_pdp.columns.tolist()
            else:
                feature_names = [f'Feature_{i}' for i in range(np.asarray(X_pdp).shape[1])]
            
            feature_to_plot = resolve_pdp_ice_feature_against_matrix(
                self._interpret_pdp_primary_feature(interpret),
                feature_names,
            )
            
            if feature_to_plot:
                # sklearn ICE example: same-colour individual curves + dashed average (PDP)
                self._cached_pdp_display(
                    interpret,
                    plot_id,
                    base_model,
                    X_pdp,
                    [feature_to_plot],
                    ax=ax,
                    **ice_partial_dependence_kwargs(),
                )
                ax.set_title(
                    f"ICE (risk score) - {feature_to_plot}" if survival_ice else f"ICE - {feature_to_plot}",
                    fontsize=14, fontweight='bold',
                )
                if survival_ice:
                    ax.set_ylabel('Predicted risk score')
            else:
                ax.text(0.5, 0.5, "No features available for ICE", ha='center', va='center', transform=ax.transAxes)
                ax.set_title("ICE Plot", fontsize=14, fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, f"ICE Error: {str(e)}", ha='center', va='center', transform=ax.transAxes)

    def export_interpretability_plot(self, popup):
        """Export the interpretability plot to file."""
        method = getattr(popup, 'method', '') or ''
        plot_id = getattr(popup, 'plot_id', '') or ''
        gui_mode = self._current_gui_mode()
        default_name = interpretability_export_default_filename(method, plot_id, gui_mode)

        file_path, selected_filter = QFileDialog.getSaveFileName(
            popup,
            'Save Plot As',
            default_name,
            interpretability_export_filters(),
        )
        if not file_path:
            return

        # QFileDialog doesn't append the chosen filter's extension on its own.
        lower_filter = (selected_filter or '').lower()
        lower_path = file_path.lower()
        if not lower_path.endswith(('.png', '.pdf', '.svg')):
            if 'pdf' in lower_filter:
                file_path = f'{file_path}.pdf'
            elif 'svg' in lower_filter:
                file_path = f'{file_path}.svg'
            else:
                file_path = f'{file_path}.png'

        try:
            plot_widget = popup.plot_widget
            if plot_widget is None:
                QMessageBox.warning(popup, TITLE_EXPORT_FAILED, msg_export_widget_missing())
                return

            canvas = getattr(plot_widget, 'canvas', None)
            if canvas is None and plot_widget.layout() is not None:
                for i in range(plot_widget.layout().count()):
                    item = plot_widget.layout().itemAt(i)
                    if item:
                        widget = item.widget()
                        if widget and isinstance(widget, FigureCanvas):
                            canvas = widget
                            break

            if canvas and canvas.figure:
                save_interpretability_figure(canvas.figure, file_path)
                QMessageBox.information(
                    popup,
                    TITLE_EXPORT_SUCCESS,
                    msg_export_success(file_path, INTERPRETABILITY_EXPORT_DPI),
                )
            else:
                QMessageBox.warning(popup, TITLE_EXPORT_FAILED, msg_export_no_plot())
        except Exception as e:
            import traceback
            error_msg = f"Error exporting plot: {str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)
            QMessageBox.critical(popup, TITLE_EXPORT_FAILED, msg_export_failed(str(e)))

    def select_pkl_file(self):
        """Select PKL model file for interpretability analysis"""
        file_path, _ = QFileDialog.getOpenFileName(
            self.parent, 
            "Select Model File (.pkl)", 
            "", 
            "Pickle Files (*.pkl);;All Files (*)"
        )
        if file_path:
            current = self.pkl_file_display.text().strip() if hasattr(self, 'pkl_file_display') else ''
            if file_path != current and not self._survshap_confirm_discard_or_save():
                return
            from shared.pipeline.pipeline_serialization import (
                PICKLE_TRUST_WARNING,
                compare_pipeline_versions,
                read_pipeline_meta,
            )
            trust = QMessageBox.warning(
                self.parent,
                'Trusted model file',
                PICKLE_TRUST_WARNING + '\n\nContinue loading this file?',
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if trust != QMessageBox.Yes:
                return
            version_notes = compare_pipeline_versions(read_pipeline_meta(file_path))
            if version_notes:
                QMessageBox.information(
                    self.parent,
                    'Pipeline version check',
                    'Version notes for this .pkl:\n\n' + '\n'.join(f'• {n}' for n in version_notes),
                )
            self.pkl_file_display.setText(file_path)
            if getattr(self.parent, 'current_mode', None) == 'survival':
                self._on_survival_pkl_selected(file_path)
            else:
                self._sync_interpret_files_to_mode_state()
            self._refresh_class_label_combos()
            self._sync_prepare_explainer_ui()

    def select_train_features_file(self):
        """Select training features file for interpretability analysis"""
        file_path, _ = QFileDialog.getOpenFileName(
            self.parent, 
            "Select Training Features File (.csv)", 
            "", 
            "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            current = self.train_features_display.text().strip() if hasattr(self, 'train_features_display') else ''
            if file_path != current and not self._survshap_confirm_discard_or_save():
                return
            self.train_features_display.setText(file_path)
            self._sync_interpret_files_to_mode_state()
            self._refresh_class_label_combos()
            self._sync_prepare_explainer_ui()

    def select_test_features_file(self):
        """Select testing features file for interpretability analysis"""
        file_path, _ = QFileDialog.getOpenFileName(
            self.parent, 
            "Select Testing Features File (.csv)", 
            "", 
            "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            current = self.test_features_display.text().strip() if hasattr(self, 'test_features_display') else ''
            if file_path != current and not self._survshap_confirm_discard_or_save():
                return
            self.test_features_display.setText(file_path)
            self._sync_interpret_files_to_mode_state()
            self._refresh_class_label_combos()
            self._sync_prepare_explainer_ui()

    def select_external_features_file(self):
        """Select optional external selected-features CSV for interpretability."""
        file_path, _ = QFileDialog.getOpenFileName(
            self.parent,
            'Select External Features File (.csv)',
            '',
            'CSV Files (*.csv);;All Files (*)',
        )
        if file_path:
            current = (
                self.external_features_display.text().strip()
                if hasattr(self, 'external_features_display') else ''
            )
            if file_path != current and not self._survshap_confirm_discard_or_save():
                return
            self.external_features_display.setText(file_path)
            self._sync_interpret_files_to_mode_state()
            self._refresh_interpret_split_combos()
            self._sync_prepare_explainer_ui()

