# -*- coding: utf-8 -*-
"""
PyQt5 step for search algorithm, CV, resources, and Start Procedure.

HyperparameterTuningGUI builds the Grid/Random Search choice, the search budget
profile (Fast / Balanced / Thorough scales Random Search n_iter and the
suggested CV folds, not which methods are selected), CV method and splits
(hidden in clustering; stratified only in classification and survival),
classification imbalance handling, bootstrap CIs, CPU/RAM caps, the
configuration tree, progress and the procedure buttons (including rebuilding
Final_Results.csv from combo_results JSON and the Procedure Report export).
update_for_mode shows or hides controls per mode; panels are frozen while a run
from another task is active. The module-level helpers are also used by the
search modules.
"""
import json
from typing import Any, Optional

from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QGroupBox, QRadioButton, QComboBox,
                             QSpinBox, QProgressBar, QButtonGroup, QTextEdit,
                             QDialog, QListWidget, QListWidgetItem, QMessageBox,
                             QSizePolicy, QPlainTextEdit, QFrame, QFileDialog,
                             QTreeWidget, QTreeWidgetItem, QAbstractItemView,
                             QCheckBox)
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QFont, QDesktopServices
import os

SEARCH_METHOD_GRID = 'Grid Search'
SEARCH_METHOD_RANDOM = 'Random Search'


class ProgressStatusBox(QPlainTextEdit):
    """Read-only status area under the progress bar; scrolls when content overflows."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTabChangesFocus(False)
        self.setUndoRedoEnabled(False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Keep stick-to-bottom only when the user has not scrolled up.
        self._stick_to_bottom = True
        self.verticalScrollBar().valueChanged.connect(self._on_scroll_value_changed)

    def _on_scroll_value_changed(self, value: int) -> None:
        bar = self.verticalScrollBar()
        self._stick_to_bottom = value >= bar.maximum() - 2

    def setText(self, text: str) -> None:
        bar = self.verticalScrollBar()
        stick = self._stick_to_bottom
        bar.blockSignals(True)
        try:
            self.setPlainText(text or '')
            if stick:
                bar.setValue(bar.maximum())
        finally:
            bar.blockSignals(False)
        self._stick_to_bottom = stick or bar.value() >= bar.maximum() - 2

    def wheelEvent(self, event) -> None:
        # Prefer scrolling this box when it has overflow; otherwise let parents handle it.
        bar = self.verticalScrollBar()
        if bar.maximum() > 0:
            super().wheelEvent(event)
            event.accept()
            return
        event.ignore()

SEARCH_METHOD_CHOICES = (SEARCH_METHOD_GRID, SEARCH_METHOD_RANDOM)

CV_METHOD_SHUFFLE_SPLIT = 'Shuffle Split'
CV_METHOD_K_FOLD = 'K-Fold'
CV_METHOD_STRATIFIED_K_FOLD = 'Stratified K Fold'
CV_METHOD_LEAVE_ONE_OUT = 'Leave One Out'
CV_METHOD_STRATIFIED_SHUFFLE_SPLIT = 'Stratified Shuffle Split'
# Validation fraction of every (stratified) shuffle split, all tasks.
SHUFFLE_SPLIT_TEST_SIZE = 0.2

# Every recognised method (incl. legacy names kept for old configs).
CV_METHOD_CHOICES = (
    CV_METHOD_SHUFFLE_SPLIT,
    CV_METHOD_K_FOLD,
    CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
    CV_METHOD_LEAVE_ONE_OUT,
)

# Classification tunes on ROC-AUC: every validation fold needs every class.
CV_METHOD_CHOICES_CLASSIFICATION = (
    CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
)

CV_METHOD_CHOICES_REGRESSION = (
    CV_METHOD_K_FOLD,
    CV_METHOD_SHUFFLE_SPLIT,
)

# Survival: event-stratified folds.
CV_METHOD_CHOICES_SURVIVAL = (
    CV_METHOD_STRATIFIED_K_FOLD,
    CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
)


CLASSIFICATION_CV_NOTE = """

Classification in QuadML:
Hyperparameters are tuned on ROC-AUC (macro one-vs-rest for multiclass), which
needs every class in each validation fold, so only stratified methods are
offered. The number of folds is capped at the size of the smallest class in the
training set (Stratified Shuffle Split instead enlarges its validation fraction
when needed), and a class with fewer than 2 training samples stops the run."""


def cv_method_choices_for_mode(mode: str):
    """Return CV methods available for the active ML task."""
    if mode == 'classification':
        return CV_METHOD_CHOICES_CLASSIFICATION
    if mode == 'regression':
        return CV_METHOD_CHOICES_REGRESSION
    if mode == 'survival':
        return CV_METHOD_CHOICES_SURVIVAL
    return CV_METHOD_CHOICES


def default_cv_method_for_mode(mode: str) -> str:
    """Default CV method for the active ML task.

    Stratified K Fold for classification and survival (event-aware splits);
    K-Fold for regression (no class/event label to stratify on); Shuffle
    Split otherwise (clustering has no CV method at all).
    """
    if mode in ('classification', 'survival'):
        return CV_METHOD_STRATIFIED_K_FOLD
    if mode == 'regression':
        return CV_METHOD_K_FOLD
    return CV_METHOD_SHUFFLE_SPLIT


def bootstrap_ci_ui_visible_for_mode(mode: str) -> bool:
    """Show Bootstrap CIs on Parameter Tuning except Clustering."""
    from shared.results.bootstrap_ci import mode_shows_bootstrap_ci

    return mode_shows_bootstrap_ci(mode)


def normalize_search_method(method: str) -> str:
    """Map legacy/internal aliases to the display labels.

    Handles Grid Search / GridSearchCV and Random Search / RandomSearchCV
    variants (common sklearn aliases). Unknown methods raise ValueError.
    """
    m = (method or SEARCH_METHOD_RANDOM).strip()
    compact = m.replace(' ', '').lower()
    if compact in ('gridsearch', 'gridsearchcv'):
        return SEARCH_METHOD_GRID
    if compact in ('randomsearch', 'randomsearchcv'):
        return SEARCH_METHOD_RANDOM
    if m in SEARCH_METHOD_CHOICES:
        return m
    raise ValueError(f'Unknown search method: {method!r}')


# Search Budget: Fast / Balanced / Thorough. Affects CV fold suggestions and
# Random Search n_iter (and Grid Search discrete-grid richness per task).
SEARCH_BUDGET_FAST = 'Fast'
SEARCH_BUDGET_BALANCED = 'Balanced'
SEARCH_BUDGET_THOROUGH = 'Thorough'
SEARCH_BUDGET_PROFILE_CHOICES = (
    SEARCH_BUDGET_FAST,
    SEARCH_BUDGET_BALANCED,
    SEARCH_BUDGET_THOROUGH,
)
DEFAULT_SEARCH_BUDGET_PROFILE = SEARCH_BUDGET_BALANCED

# Default Random Search draws shown in the Search Algorithm UI (all modes).
# Sklearn RandomizedSearchCV also uses 10 when n_iter is omitted.
DEFAULT_RANDOM_SEARCH_N_ITER = 10
MIN_RANDOM_SEARCH_N_ITER = 1
MAX_RANDOM_SEARCH_N_ITER = 10000

SEARCH_BUDGET_RECOMMENDED_CV_SPLITS = {
    SEARCH_BUDGET_FAST: 3,
    SEARCH_BUDGET_BALANCED: 5,
    SEARCH_BUDGET_THOROUGH: 10,
}

# Random Search runtime is set by n_iter (and CV folds), not by the sampled
# distributions' width, so Search Budget scales n_iter directly here.
SEARCH_BUDGET_RECOMMENDED_N_ITER = {
    SEARCH_BUDGET_FAST: 10,
    SEARCH_BUDGET_BALANCED: 100,
    SEARCH_BUDGET_THOROUGH: 1000,
}


def coerce_random_search_n_iter(
    value: Any,
    *,
    default: int = DEFAULT_RANDOM_SEARCH_N_ITER,
) -> int:
    """Parse UI / config Random Search n_iter to a positive int."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = int(default)
    return max(MIN_RANDOM_SEARCH_N_ITER, min(int(MAX_RANDOM_SEARCH_N_ITER), n))


def count_discrete_param_grid_combinations(param_grid: Any) -> int:
    """Cartesian product size; sums products when ``param_grid`` is a list of dicts.

    Used by resolve_random_search_n_iter to cap Random Search n_iter by grid size.
    """
    if not param_grid:
        return 0
    if isinstance(param_grid, list):
        return int(sum(count_discrete_param_grid_combinations(g) for g in param_grid))
    n = 1
    for values in param_grid.values():
        try:
            n *= max(len(list(values)), 1)
        except TypeError:
            n *= 1
    return int(n)


def resolve_random_search_n_iter(
    user_n_iter: Any,
    param_grid: Any = None,
    *,
    default: int = DEFAULT_RANDOM_SEARCH_N_ITER,
) -> int:
    """
    Effective RandomizedSearchCV ``n_iter`` from the UI value, capped by grid size.

    When the grid is empty/unknown, returns the coerced user value (sklearn will
    still validate at fit time).
    """
    n_iter = coerce_random_search_n_iter(user_n_iter, default=default)
    n_grid = count_discrete_param_grid_combinations(param_grid)
    if n_grid > 0:
        return max(1, min(n_iter, n_grid))
    return n_iter


def normalize_search_budget_profile(profile: Optional[str] = None) -> str:
    """Map UI / config aliases to Fast / Balanced / Thorough.

    Handles common aliases (Fast/Quick/Screen, Balanced/Default/Medium,
    Thorough/Full/Deep). Unknown profiles default to Balanced.
    """
    raw = (profile if profile is not None else DEFAULT_SEARCH_BUDGET_PROFILE) or ''
    m = str(raw).strip()
    compact = m.replace(' ', '').replace('_', '').replace('-', '').lower()
    aliases = {
        'fast': SEARCH_BUDGET_FAST,
        'quick': SEARCH_BUDGET_FAST,
        'screen': SEARCH_BUDGET_FAST,
        'balanced': SEARCH_BUDGET_BALANCED,
        'default': SEARCH_BUDGET_BALANCED,
        'medium': SEARCH_BUDGET_BALANCED,
        'thorough': SEARCH_BUDGET_THOROUGH,
        'full': SEARCH_BUDGET_THOROUGH,
        'deep': SEARCH_BUDGET_THOROUGH,
    }
    if compact in aliases:
        return aliases[compact]
    if m in SEARCH_BUDGET_PROFILE_CHOICES:
        return m
    return DEFAULT_SEARCH_BUDGET_PROFILE


def recommended_cv_splits_for_search_budget(profile: Optional[str] = None) -> int:
    """Suggested CV fold count when the user selects a search budget profile.

    Uses SEARCH_BUDGET_RECOMMENDED_CV_SPLITS to map the profile to a fold count.
    """
    key = normalize_search_budget_profile(profile)
    return int(SEARCH_BUDGET_RECOMMENDED_CV_SPLITS.get(key, 5))


def recommended_random_search_n_iter_for_budget(profile: Optional[str] = None) -> int:
    """Suggested RandomizedSearchCV n_iter when the user selects a search budget profile.

    Uses SEARCH_BUDGET_RECOMMENDED_N_ITER to map the profile to a draw count.
    """
    key = normalize_search_budget_profile(profile)
    return int(SEARCH_BUDGET_RECOMMENDED_N_ITER.get(key, DEFAULT_RANDOM_SEARCH_N_ITER))


def _evenly_sample_param_values(values: list, max_count: int) -> list:
    """Keep up to ``max_count`` evenly spaced entries (order preserved).

    Used by apply_search_budget_to_param_grid to shrink Random Search param grids.
    """
    if max_count <= 0 or not values:
        return []
    if len(values) <= max_count:
        return list(values)
    if max_count == 1:
        return [values[len(values) // 2]]
    idxs = [
        int(round(i * (len(values) - 1) / (max_count - 1)))
        for i in range(max_count)
    ]
    out = []
    seen = set()
    for i in idxs:
        if i in seen:
            continue
        seen.add(i)
        out.append(values[i])
    return out


def _expand_numeric_param_values(values: list) -> list:
    """Insert midpoints between consecutive numeric values (Thorough).

    Used by apply_search_budget_to_param_grid to expand Random Search param grids.
    """
    if len(values) < 2:
        return list(values)
    out = []
    for i, current in enumerate(values):
        out.append(current)
        if i + 1 >= len(values):
            break
        nxt = values[i + 1]
        if isinstance(current, bool) or isinstance(nxt, bool):
            continue
        if current is None or nxt is None:
            continue
        if isinstance(current, (int, float)) and isinstance(nxt, (int, float)):
            mid = (float(current) + float(nxt)) / 2.0
            if isinstance(current, int) and isinstance(nxt, int) and not isinstance(current, bool):
                mid_i = int(round(mid))
                if mid_i != current and mid_i != nxt:
                    out.append(mid_i)
            else:
                if mid != current and mid != nxt:
                    out.append(mid)
    return out


def clustering_rebuild_postprocess():
    """Postprocess for rebuilding clustering Final_Results.csv from combo JSONs
    (same column formatting / internal-column cleanup as a normal search), or None."""
    try:
        import sys as _sys
        _clustering_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', '..', 'clustering',
        )
        if _clustering_dir not in _sys.path:
            _sys.path.insert(0, _clustering_dir)
        from clustering_results_format import format_final_results_dataframe
        from search_clustering import _INTERNAL_RESULT_COLUMNS as _CLUST_INTERNAL
    except Exception as exc:
        print(f'[COMBO RESULTS] Could not load clustering postprocess: {exc}')
        return None

    def postprocess(df):
        rows = df.to_dict('records') if hasattr(df, 'to_dict') else df
        df = format_final_results_dataframe(rows)
        drop = [c for c in df.columns if c in _CLUST_INTERNAL]
        if drop:
            df = df.drop(columns=drop)
        return df

    return postprocess


def _pin_value_from_text(value, searched):
    """A pin stored as text (older sessions / combo text, e.g. '10', 'None', '(50, 50)')
    becomes the matching value of the searched list, else its Python literal;
    a stored 1/0 for a True/False list becomes the bool."""
    if (
        isinstance(value, int) and not isinstance(value, bool)
        and isinstance(searched, (list, tuple)) and searched
        and all(isinstance(c, bool) for c in searched) and value in (0, 1)
    ):
        # Older sessions stored True/False from an int spin box as 1/0.
        return bool(value)
    if not isinstance(value, str):
        return value
    if isinstance(searched, (list, tuple)):
        for candidate in searched:
            if str(candidate) == value:
                return candidate
    import ast
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def pin_user_params_in_search_space(space, user_params):
    """Replace searched values for keys the user pinned (More Configs) with a one-value list.

    Keys the user did not set stay searchable. Does not mutate ``space``.
    A pin that is not in the space is left to ``set_params``. Only edited
    controls are stored, so a ``None`` value is a pin (e.g. max_depth=None).
    """
    pins = {}
    for key, value in (user_params or {}).items():
        name = str(key)
        if name in ('classifier', 'regressor', 'survival_model'):
            continue
        # A tuple is one value (e.g. hidden_layer_sizes=(50, 50)), not a candidate list.
        if isinstance(value, list):
            pins[name] = list(value)
        else:
            pins[name] = [value]
    if not pins:
        return space

    def _apply(branch):
        if not isinstance(branch, dict):
            return branch
        out = dict(branch)
        for key, values in pins.items():
            if key in out:
                out[key] = [_pin_value_from_text(v, out[key]) for v in values]
        return out

    if isinstance(space, list):
        return [_apply(branch) for branch in space]
    if isinstance(space, dict):
        return _apply(space)
    return space


def apply_search_budget_to_param_grid(
    param_grid: Optional[dict] = None,
    search_budget_profile: Optional[str] = None,
    *,
    fast_max_values: int = 2,
) -> dict:
    """
    Scale a sklearn-style param grid by Search Budget profile.

    Fast keeps at most ``fast_max_values`` evenly spaced entries per list,
    Balanced keeps the curated grids, Thorough inserts midpoints between adjacent
    numeric values (others kept). Does not mutate ``param_grid``. Not used by
    survival, which keeps its model-specific adaptive grids.
    """
    profile = normalize_search_budget_profile(search_budget_profile)
    grid = dict(param_grid or {})
    if profile == SEARCH_BUDGET_BALANCED or not grid:
        return {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in grid.items()}

    out = {}
    for key, raw in grid.items():
        if not isinstance(raw, (list, tuple)):
            out[key] = raw
            continue
        values = list(raw)
        if profile == SEARCH_BUDGET_FAST:
            out[key] = _evenly_sample_param_values(values, fast_max_values)
        elif profile == SEARCH_BUDGET_THOROUGH:
            out[key] = _expand_numeric_param_values(values)
        else:
            out[key] = values
    return out


def normalize_cv_method(method: str) -> str:
    """Map legacy/internal aliases to the cross-validation display labels.

    Handles Shuffle Split / ShuffleSplit, K-Fold / KFold, Stratified K-Fold / StratifiedKFold,
    and Leave One Out / LeaveOneOut variants (common sklearn aliases). Unknown methods raise ValueError.
    """
    m = (method or CV_METHOD_SHUFFLE_SPLIT).strip()
    compact = m.replace(' ', '').replace('-', '').lower()
    aliases = {
        'shufflesplit': CV_METHOD_SHUFFLE_SPLIT,
        'kfold': CV_METHOD_K_FOLD,
        'stratifiedkfold': CV_METHOD_STRATIFIED_K_FOLD,
        'stratifiedshufflesplit': CV_METHOD_STRATIFIED_SHUFFLE_SPLIT,
        'leaveoneout': CV_METHOD_LEAVE_ONE_OUT,
    }
    if compact in aliases:
        return aliases[compact]
    if m in CV_METHOD_CHOICES:
        return m
    raise ValueError(f'Unknown cross-validation method: {method!r}')


from shared.gui.selected_configuration_summary import (
    collect_grouped_configuration_display,
    unselect_configuration,
    clear_removable_selections,
)
from shared.results.procedure_report import (
    collect_procedure_report_data,
    default_procedure_report_basename,
    default_procedure_report_directory,
    format_procedure_report_text,
    save_procedure_report_docx,
    save_procedure_report_txt,
)
from shared.gui.gui_theme import create_info_button, install_combo_popup_theme, theme_tokens
from shared.gui.gui_layout import (
    BUTTON_FLOOR as _LAYOUT_BUTTON_FLOOR,
    BUTTON_HEIGHT as _LAYOUT_BUTTON_HEIGHT,
    CHIP_FLOOR as _LAYOUT_CHIP_FLOOR,
    CHIP_HEIGHT as _LAYOUT_CHIP_HEIGHT,
    COMBO_FLOOR as _LAYOUT_COMBO_FLOOR,
    CONTROL_GAP as _LAYOUT_CONTROL_GAP,
    CONTROL_ROW_HEIGHT as _LAYOUT_CONTROL_ROW_HEIGHT,
    FIELD_GAP as _LAYOUT_FIELD_GAP,
    INFO_BTN_SIZE as _LAYOUT_INFO_BTN_SIZE,
    PROGRESS_BAR_FLOOR as _LAYOUT_PROGRESS_BAR_FLOOR,
    PROGRESS_BAR_HEIGHT as _LAYOUT_PROGRESS_BAR_HEIGHT,
    RADIO_FLOOR as _LAYOUT_RADIO_FLOOR,
    ROW_SPACING as _LAYOUT_ROW_SPACING,
    SPIN_FLOOR as _LAYOUT_SPIN_FLOOR,
    configure_flex_button,
    configure_flex_chip,
    configure_flex_combo,
    configure_flex_label,
    configure_flex_progress_bar,
    configure_flex_radio,
    configure_flex_spin,
    make_field_group,
    make_flex_row,
)
from shared.search.parallel_config import (
    DEFAULT_CPU_PERCENT,
    DEFAULT_RAM_PERCENT,
    compute_parallel_jobs,
    detect_system_resources,
)

_TASK_MODE_LABELS = {
    'classification': 'Classification',
    'regression': 'Regression',
    'survival': 'Survival Analysis',
    'clustering': 'Clustering',
}

IMBALANCE_MODE_AUTO = 'Auto (recommended)'
IMBALANCE_MODE_ON = 'On'
IMBALANCE_MODE_OFF = 'Off'

IMBALANCE_MODE_CHOICES = (
    IMBALANCE_MODE_AUTO,
    IMBALANCE_MODE_ON,
    IMBALANCE_MODE_OFF,
)

BALANCE_STRATEGY_NONE = 'None'
BALANCE_STRATEGY_SMOTE = 'SMOTE'

BALANCE_STRATEGY_CHOICES = (
    BALANCE_STRATEGY_NONE,
    BALANCE_STRATEGY_SMOTE,
)

# Search Algorithm section: flexible layout for all platforms (shared.gui.gui_layout).
# Controls use font-metric minimums and Expanding policies so they share width
# as the main window resizes. Classification uses three rows so fields do not
# collide on laptop widths:
#   1) Search Budget | Grid | Random | Iterations
#   2) CV Method | CV Splits | Bootstrap CIs
#   3) Imbalance Handling | Balance Strategy
_SEARCH_COMBO_HEIGHT = _LAYOUT_CONTROL_ROW_HEIGHT
_SEARCH_RADIO_HEIGHT = _SEARCH_COMBO_HEIGHT
_SEARCH_ROW_SPACING = _LAYOUT_ROW_SPACING
_SEARCH_ROW_MIN_HEIGHT = _LAYOUT_CONTROL_ROW_HEIGHT
_SEARCH_CONTROL_GAP = _LAYOUT_CONTROL_GAP
_SEARCH_FIELD_GAP = _LAYOUT_FIELD_GAP
_SEARCH_INFO_BTN_SIZE = _LAYOUT_INFO_BTN_SIZE
_SEARCH_SECONDARY_GAP = _LAYOUT_FIELD_GAP
# Minimum width of the Iterations, CV Splits and bootstrap Iterations spin boxes.
_SEARCH_ITERATIONS_SPIN_WIDTH = _LAYOUT_SPIN_FLOOR
_SEARCH_SPLITS_SPIN_WIDTH = _LAYOUT_SPIN_FLOOR

def _muted_hint_style(*, color_key: str = 'muted_text', padding: str = '2px 6px') -> str:
    t = theme_tokens()
    return f'font-size: 10px; color: {t[color_key]}; padding: {padding};'


def _search_radio_style() -> str:
    t = theme_tokens()
    return f"""
    QRadioButton {{
        font-size: 11px;
        font-weight: bold;
        color: {t['input_text']};
        padding: 1px 6px;
        border: 1px solid {t['accent']};
        border-radius: 5px;
        background-color: {t['input_bg']};
    }}
    QRadioButton:hover {{
        background-color: {t['combo_item_hover_bg']};
        border-color: {t['accent_dark']};
    }}
    QRadioButton:checked {{
        background-color: {t['accent']};
        color: {t['combo_selection_text']};
        border-color: {t['accent_dark']};
    }}
    QRadioButton::indicator {{
        width: 12px;
        height: 12px;
    }}
"""


_SEARCH_RADIO_STYLE = _search_radio_style()


def _search_field_label_style() -> str:
    t = theme_tokens()
    return f"""
    QLabel {{
        color: {t['field_label']};
        font-size: 11px;
        font-weight: 600;
        font-family: 'Segoe UI', Arial, sans-serif;
        background: transparent;
        border: none;
        padding: 0 2px 0 0;
    }}
"""


def _search_combo_style() -> str:
    t = theme_tokens()
    return f"""
    QComboBox {{
        color: {t['input_text']};
        font-size: 11px;
        font-family: 'Segoe UI', Arial, sans-serif;
        background-color: {t['input_bg']};
        border: 1px solid {t['input_border']};
        border-radius: 5px;
        padding: 2px 22px 2px 6px;
        min-height: 18px;
    }}
    QComboBox:hover {{
        border-color: {t['accent']};
    }}
    QComboBox:focus {{
        border: 1.5px solid {t['input_focus']};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: center right;
        width: 18px;
        border: none;
    }}
    QComboBox::down-arrow {{
        image: none;
        border-left: 3px solid transparent;
        border-right: 3px solid transparent;
        border-top: 4px solid {t['muted_text']};
        width: 0;
        height: 0;
        margin-right: 6px;
    }}
    QComboBox QAbstractItemView {{
        border: 1px solid {t['accent']};
        background-color: {t['combo_popup_bg']};
        color: {t['input_text']};
        outline: none;
        padding: 2px;
    }}
"""


def _make_section_separator() -> QLabel:
    """Vertical '|' divider between field groups in a search-config row."""
    sep = QLabel('|')
    sep.setStyleSheet('color: #aaaaaa; font-size: 16px; padding: 0 4px;')
    sep.setAlignment(Qt.AlignCenter)
    sep.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
    return sep


def _search_spin_style() -> str:
    t = theme_tokens()
    return f"""
    QSpinBox {{
        color: {t['input_text']};
        font-size: 11px;
        font-family: 'Segoe UI', Arial, sans-serif;
        background-color: {t['input_bg']};
        border: 1px solid {t['input_border']};
        border-radius: 5px;
        padding: 2px 6px;
        min-height: 18px;
    }}
    QSpinBox:focus {{
        border: 1.5px solid {t['input_focus']};
    }}
    QSpinBox:disabled {{
        background-color: {t['btn_disabled_bg']};
        color: {t['btn_disabled_text']};
    }}
"""


def _selected_config_frame_style() -> str:
    t = theme_tokens()
    return f"""
        QFrame#SelectedConfigFrame {{
            border: 1px solid {t['input_border']};
            border-radius: 6px;
            background: {t['input_bg']};
        }}
    """


def _selected_config_tree_style() -> str:
    t = theme_tokens()
    return f"""
        QTreeWidget {{
            border: none;
            background: transparent;
            color: {t['input_text']};
            font-size: 12px;
            outline: none;
        }}
        QTreeWidget::item {{
            color: {t['input_text']};
            padding: 3px 4px;
        }}
        QTreeWidget::item:selected {{
            background-color: {t['accent']};
            color: {t['combo_selection_text']};
        }}
        QTreeWidget::item:hover {{
            background-color: {t['combo_item_hover_bg']};
            color: {t.get('combo_item_hover_text', t['input_text'])};
        }}
        QTreeWidget::branch {{
            background: transparent;
        }}
    """


def _progress_status_frame_style() -> str:
    t = theme_tokens()
    return f"""
        QFrame#ProgressStatusFrame {{
            background: {t['input_bg']};
            border-radius: 6px;
            border: 1px solid {t['input_border']};
        }}
    """


def _progress_status_text_style() -> str:
    t = theme_tokens()
    return f"""
        QPlainTextEdit {{
            font-size: 11px;
            color: {t['input_text']};
            background: transparent;
            border: none;
            padding: 0px;
        }}
    """


def _procedure_chip_style(*, bold: bool = False) -> str:
    t = theme_tokens()
    weight = 'bold' if bold else 'normal'
    return f"""
        font-size: 11px;
        font-weight: {weight};
        color: {t['input_text']};
        padding: 4px 8px;
        background: {t['card_bg']};
        border-radius: 6px;
        border: 1px solid {t['input_border']};
    """


def _procedure_progress_bar_style() -> str:
    t = theme_tokens()
    return f"""
        QProgressBar {{
            border: 2px solid {t['success_text']};
            border-radius: 8px;
            text-align: center;
            font-size: 12px;
            font-weight: bold;
            color: {t['input_text']};
            background: {t['input_bg']};
        }}
        QProgressBar::chunk {{
            background-color: {t['success_text']};
            border-radius: 6px;
        }}
    """


# Resolved at call time via helpers so dark/light switches stay correct.
_SEARCH_FIELD_LABEL_STYLE = _search_field_label_style()
_SEARCH_COMBO_STYLE = _search_combo_style()
_SEARCH_SPIN_STYLE = _search_spin_style()


class HyperparameterTuningGUI:
    """Class containing all hyperparameter tuning-related GUI functions.

    Manages search algorithm selection (Grid vs Random, n_iter), search budget profile,
    CV method/splits, imbalance handling, bootstrap CI, CPU/RAM caps,
    selected-configuration tree, progress bar, and Start Procedure. Also handles
    cross-task warnings and freezing of panels when a run is active.
    """
    
    def __init__(self, parent_gui):
        """
        Initialize HyperparameterTuningGUI with reference to parent GUI
        
        Parameters:
        -----------
        parent_gui : MLPipelineGUI
            Reference to the main GUI instance
        """
        self.parent = parent_gui
        # Initialize hyperparameter tuning-related attributes
        self.grid_radio = None
        self.random_radio = None
        self.search_button_group = None
        self.cv_method_combo = None
        self.cv_splits_spin = None
        self.search_budget_combo = None
        self.search_budget_profile = DEFAULT_SEARCH_BUDGET_PROFILE
        self.random_search_n_iter_spin = None
        self.random_search_n_iter = DEFAULT_RANDOM_SEARCH_N_ITER
        self.progress_bar = None
        self.procedure_status_label = None
        self.start_procedure_btn = None
        self.search_algorithm_choice = SEARCH_METHOD_RANDOM  # Default

    def refresh_theme_styles(self) -> None:
        """Re-apply theme-dependent styles for dark / light mode."""
        combo_style = _search_combo_style()
        spin_style = _search_spin_style()

        for combo_name in (
            'cv_method_combo',
            'imbalance_mode_combo',
            'balance_strategy_combo',
            'search_budget_combo',
        ):
            combo = getattr(self, combo_name, None)
            if combo is not None:
                combo.setStyleSheet(combo_style)
                install_combo_popup_theme(combo)
        for spin_name in (
            'cv_splits_spin',
            'bootstrap_iterations_spin',
            'random_search_n_iter_spin',
            'cpu_percent_spin',
            'ram_percent_spin',
        ):
            spin = getattr(self, spin_name, None)
            if spin is not None:
                spin.setStyleSheet(spin_style)

        frame = getattr(self, 'selected_config_frame', None)
        if frame is not None:
            frame.setStyleSheet(_selected_config_frame_style())
        tree = getattr(self, 'selected_config_list', None)
        if tree is not None:
            tree.setStyleSheet(_selected_config_tree_style())
        progress_frame = getattr(self, 'current_combination_frame', None)
        if progress_frame is not None:
            progress_frame.setStyleSheet(_progress_status_frame_style())
        progress_text = getattr(self, 'current_combination_label', None)
        if progress_text is not None:
            progress_text.setStyleSheet(_progress_status_text_style())
        progress_bar = getattr(self, 'progress_bar', None)
        if progress_bar is not None:
            progress_bar.setStyleSheet(_procedure_progress_bar_style())
        for chip_name, bold in (
            ('resource_usage_label', False),
            ('procedure_elapsed_label', True),
        ):
            chip = getattr(self, chip_name, None)
            if chip is not None:
                chip.setStyleSheet(_procedure_chip_style(bold=bold))
        detect = getattr(self, 'resource_detect_label', None)
        if detect is not None:
            t = theme_tokens()
            detect.setStyleSheet(f'font-size: 11px; color: {t["muted_text"]};')

        label_style = _search_field_label_style()
        radio_style = _search_radio_style()
        for group_name in (
            'search_algorithm_group',
            'resource_usage_group',
        ):
            group = getattr(self, group_name, None)
            if group is None:
                continue
            for label in group.findChildren(QLabel):
                name = label.objectName()
                if name == 'FieldLabel':
                    label.setStyleSheet(label_style)
                elif label is getattr(self, 'cv_policy_hint_label', None):
                    label.setStyleSheet(
                        f'color: {theme_tokens()["warning_banner_text"]}; font-size: 11px;'
                    )
                elif name == 'MutedLabel' and label is not detect:
                    label.setStyleSheet(
                        f'color: {theme_tokens()["muted_text"]}; font-size: 11px;'
                    )
            for radio in group.findChildren(QRadioButton):
                radio.setStyleSheet(radio_style)

        for attr in ('grid_radio', 'random_radio'):
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.setStyleSheet(radio_style)

        summary = getattr(self, 'resource_budget_summary_label', None)
        if summary is not None:
            summary.setStyleSheet(_muted_hint_style(color_key='input_text', padding='2px 6px'))
        warn = getattr(self, 'resource_budget_warning_label', None)
        if warn is not None:
            warn.setStyleSheet(_muted_hint_style(color_key='warning_banner_text', padding='2px 6px'))

        self.update_imbalance_recommendation_message()
        self.refresh_procedure_cross_task_notice()
        # Keep Selected Configuration readable after palette changes.
        if tree is not None:
            self.refresh_selected_configuration_table()

    @staticmethod
    def _make_search_field_label(text: str, width: int = 0) -> QLabel:
        """Field label sized from font metrics; ``width`` is an optional minimum."""
        label = QLabel(text)
        label.setObjectName('FieldLabel')
        label.setStyleSheet(_search_field_label_style())
        configure_flex_label(label, text)
        if width and width > label.minimumWidth():
            label.setMinimumWidth(int(width))
        return label

    @staticmethod
    def _style_search_combo(combo: QComboBox, width: int = 0) -> None:
        """Combo expands with the row; low floor so the window can shrink far.

        Sets height, floor, and adjusts popup menu to match the theme.
        """
        floor = max(_LAYOUT_COMBO_FLOOR, int(width) if width else _LAYOUT_COMBO_FLOOR)
        configure_flex_combo(combo, height=_SEARCH_COMBO_HEIGHT, floor=floor)
        combo.setStyleSheet(_search_combo_style())
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMaxVisibleItems(12)
        install_combo_popup_theme(combo)

    @staticmethod
    def _prepare_search_row(widget: QWidget) -> None:
        """Keep each Search Algorithm row tall enough that controls are not clipped."""
        widget.setMinimumHeight(_SEARCH_ROW_MIN_HEIGHT)
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    @staticmethod
    def _flex_radio(radio: QRadioButton) -> QRadioButton:
        """Radio control with a low shrink floor; shares row width when resized."""
        return configure_flex_radio(
            radio, height=_SEARCH_RADIO_HEIGHT, floor=_LAYOUT_RADIO_FLOOR,
        )
    
    @staticmethod
    def _cross_task_warning_banner_style() -> str:
        t = theme_tokens()
        return (
            f'font-size: 10pt; color: {t["warning_banner_text"]}; padding: 8px 10px; '
            f'background: {t["warning_banner_bg"]}; border-radius: 6px; '
            f'border: 1px solid {t["warning_banner_border"]};'
        )

    def refresh_procedure_cross_task_notice(self) -> None:
        """Warn when a pipeline search is running in another analysis task."""
        banner = getattr(self, 'cross_task_running_banner', None)
        label = getattr(self, 'cross_task_running_label', None)
        if banner is None or label is None:
            return

        parent = self.parent
        running = bool(getattr(parent, '_procedure_running', False))
        running_mode = getattr(parent, '_procedure_running_mode', None)
        current_mode = getattr(parent, 'current_mode', 'classification')
        wrong_task = running and running_mode and current_mode != running_mode

        if wrong_task:
            running_label = _TASK_MODE_LABELS.get(running_mode, str(running_mode).title())
            current_label = _TASK_MODE_LABELS.get(current_mode, str(current_mode).title())
            label.setText(
                f'A pipeline search is running in {running_label}. '
                f'You are viewing {current_label} — switch to {running_label} to monitor '
                f'progress, or stop the procedure before starting a search here.'
            )
            label.setStyleSheet(self._cross_task_warning_banner_style())
            banner.setVisible(True)
        else:
            banner.setVisible(False)

        if self.start_procedure_btn is not None:
            self.start_procedure_btn.setEnabled(not running)
        if self.stop_procedure_btn is not None:
            self.stop_procedure_btn.setEnabled(running)

    def set_configuration_panels_frozen(self, frozen: bool) -> None:
        """Freeze Search Algorithm / Selected Configuration / Resource Usage while a run is active."""
        enabled = not bool(frozen)
        for attr in (
            'search_algorithm_group',
            'selected_configuration_group',
            'resource_usage_group',
        ):
            group = getattr(self, attr, None)
            if group is not None:
                group.setEnabled(enabled)

        if enabled:
            # Restore nested enable rules that depend on current selections.
            self._sync_random_search_n_iter_enabled()
            spin = getattr(self, 'bootstrap_iterations_spin', None)
            checkbox = getattr(self, 'bootstrap_ci_checkbox', None)
            if spin is not None:
                spin.setEnabled(bool(checkbox is not None and checkbox.isChecked()))
    
    def create_hyperparameter_tuning_widget(self):
        """Create the hyperparameter tuning configuration widget.

        Builds the main widget with layout, groups, and controls for search algorithm,
        CV method/splits, imbalance handling, bootstrap CI, CPU/RAM caps,
        selected-configuration tree, progress bar, and Start Procedure.
        """
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 10, 12, 8)
        layout.setSpacing(8)

        self.cross_task_running_banner = QWidget()
        self.cross_task_running_banner.setVisible(False)
        banner_layout = QVBoxLayout(self.cross_task_running_banner)
        banner_layout.setContentsMargins(0, 0, 0, 0)
        self.cross_task_running_label = QLabel('')
        self.cross_task_running_label.setWordWrap(True)
        self.cross_task_running_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        banner_layout.addWidget(self.cross_task_running_label)
        layout.addWidget(self.cross_task_running_banner)
        
        # Search Algorithm group
        search_group = QGroupBox('Search Algorithm Configuration')
        search_group.setObjectName('CompactSectionGroup')
        self.search_algorithm_group = search_group
        # Prefer content height; geometry refresh locks min/max so it does not
        # stretch into Resource Usage and fuse the two group borders.
        search_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        
        # Create main vertical layout for search algorithm
        search_layout = QVBoxLayout()
        search_layout.setSpacing(_SEARCH_ROW_SPACING)
        search_layout.setContentsMargins(6, 6, 6, 6)

        # Full-width column so fields flex when the main window is resized.
        aligned_column = QWidget()
        aligned_column.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        aligned_column_layout = QVBoxLayout(aligned_column)
        aligned_column_layout.setContentsMargins(0, 0, 0, 0)
        aligned_column_layout.setSpacing(_SEARCH_ROW_SPACING)
        
        # Row 1: Search Budget | Grid Search | Random Search | Iterations
        self.search_method_widget = QWidget()
        self._prepare_search_row(self.search_method_widget)
        method_selection_layout = QHBoxLayout(self.search_method_widget)
        method_selection_layout.setContentsMargins(0, 0, 0, 0)
        method_selection_layout.setSpacing(_SEARCH_FIELD_GAP)
        self._method_selection_layout = method_selection_layout

        self.grid_radio = QRadioButton(SEARCH_METHOD_GRID)
        self.grid_radio.setFont(QFont('Arial', 11))
        self.grid_radio.setStyleSheet(_search_radio_style())
        self._flex_radio(self.grid_radio)

        self.random_radio = QRadioButton(SEARCH_METHOD_RANDOM)
        self.random_radio.setFont(QFont('Arial', 11))
        self.random_radio.setStyleSheet(_search_radio_style())
        self._flex_radio(self.random_radio)
        self.random_radio.setChecked(True)

        self.search_button_group = QButtonGroup()
        self.search_button_group.addButton(self.grid_radio)
        self.search_button_group.addButton(self.random_radio)
        self.grid_radio.toggled.connect(self._update_search_algorithm_choice)
        self.random_radio.toggled.connect(self._update_search_algorithm_choice)

        grid_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_parameter_tuning_method_info(SEARCH_METHOD_GRID),
        )
        random_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_parameter_tuning_method_info(SEARCH_METHOD_RANDOM),
        )

        # Grid / Random: no text label; control and info share flex width
        self.method_primary = QWidget()
        method_primary_layout = QHBoxLayout(self.method_primary)
        method_primary_layout.setContentsMargins(0, 0, 0, 0)
        method_primary_layout.setSpacing(_SEARCH_CONTROL_GAP)
        method_primary_layout.addWidget(self.grid_radio, 1, Qt.AlignVCenter)
        method_primary_layout.addWidget(grid_info_btn, 0, Qt.AlignVCenter)
        self.method_primary.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.method_secondary = QWidget()
        method_secondary_layout = QHBoxLayout(self.method_secondary)
        method_secondary_layout.setContentsMargins(0, 0, 0, 0)
        method_secondary_layout.setSpacing(_SEARCH_CONTROL_GAP)
        method_secondary_layout.addWidget(self.random_radio, 1, Qt.AlignVCenter)
        method_secondary_layout.addWidget(random_info_btn, 0, Qt.AlignVCenter)
        self.method_secondary.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # Iterations
        n_iter_label = self._make_search_field_label('Iterations:')
        self.random_search_n_iter_spin = QSpinBox()
        self.random_search_n_iter_spin.setObjectName('RandomSearchNIterSpin')
        self.random_search_n_iter_spin.setMinimum(MIN_RANDOM_SEARCH_N_ITER)
        self.random_search_n_iter_spin.setMaximum(MAX_RANDOM_SEARCH_N_ITER)
        self.random_search_n_iter_spin.setValue(
            recommended_random_search_n_iter_for_budget(DEFAULT_SEARCH_BUDGET_PROFILE)
        )
        configure_flex_spin(
            self.random_search_n_iter_spin,
            height=_SEARCH_COMBO_HEIGHT,
            min_width=_SEARCH_ITERATIONS_SPIN_WIDTH,
        )
        self.random_search_n_iter_spin.setAlignment(Qt.AlignCenter)
        self.random_search_n_iter_spin.setStyleSheet(_search_spin_style())
        self.random_search_n_iter_spin.setToolTip(
            'Number of random hyperparameter combinations to try per pipeline '
            f'(default {DEFAULT_RANDOM_SEARCH_N_ITER}). '
            'Capped automatically by the size of each model\'s search grid. '
            'Used only when Random Search is selected.'
        )
        n_iter_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_random_search_n_iter_info(),
        )
        self.random_search_n_iter_spin.valueChanged.connect(self._on_random_search_n_iter_changed)
        self.random_search_n_iter = self.random_search_n_iter_spin.value()
        self.random_search_n_iter_widget = make_field_group(
            n_iter_label, self.random_search_n_iter_spin, n_iter_info_btn,
        )

        # Search Budget
        search_budget_label = self._make_search_field_label('Search Budget:')
        self.search_budget_combo = QComboBox()
        self.search_budget_combo.setObjectName('SearchBudgetCombo')
        self.search_budget_combo.addItems(list(SEARCH_BUDGET_PROFILE_CHOICES))
        self.search_budget_combo.setCurrentText(DEFAULT_SEARCH_BUDGET_PROFILE)
        self._style_search_combo(self.search_budget_combo)
        self.search_budget_combo.setToolTip(
            'Scales hyperparameter grid richness (Fast / Balanced / Thorough) '
            'and suggests CV folds when cross-validation is available. '
            'Random Search iterations are set with the Iterations control. '
            'Does not change which imputation, scaling, feature-selection, or models you selected.'
        )
        search_budget_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_search_budget_info(),
        )
        self.search_budget_combo.currentTextChanged.connect(self._on_search_budget_profile_changed)
        self.search_budget_profile = DEFAULT_SEARCH_BUDGET_PROFILE
        self.search_budget_widget = make_field_group(
            search_budget_label, self.search_budget_combo, search_budget_info_btn,
        )

        # Kept for compatibility with older layout helpers; always hidden.
        self.search_budget_row_widget = QWidget()
        self._prepare_search_row(self.search_budget_row_widget)
        self._search_budget_row_layout = QHBoxLayout(self.search_budget_row_widget)
        self._search_budget_row_layout.setContentsMargins(0, 0, 0, 0)
        self._search_budget_row_layout.setSpacing(0)
        self.search_budget_row_widget.setVisible(False)

        method_row_sep1 = _make_section_separator()
        method_row_sep2 = _make_section_separator()
        method_row_sep3 = _make_section_separator()
        method_selection_layout.addWidget(self.search_budget_widget, 1, Qt.AlignVCenter)
        method_selection_layout.addWidget(method_row_sep1, 0, Qt.AlignVCenter)
        method_selection_layout.addWidget(self.method_primary, 1, Qt.AlignVCenter)
        method_selection_layout.addWidget(method_row_sep2, 0, Qt.AlignVCenter)
        method_selection_layout.addWidget(self.method_secondary, 1, Qt.AlignVCenter)
        method_selection_layout.addWidget(method_row_sep3, 0, Qt.AlignVCenter)
        method_selection_layout.addWidget(self.random_search_n_iter_widget, 1, Qt.AlignVCenter)
        aligned_column_layout.addWidget(self.search_method_widget)
        # Grid/Random/Iterations do not apply to Clustering's unified search
        # (always fits the full curated grid + samples continuous params).
        self._grid_random_iterations_widgets = (
            method_row_sep1, self.method_primary,
            method_row_sep2, self.method_secondary,
            method_row_sep3, self.random_search_n_iter_widget,
        )

        # Row 2: CV Method | CV Splits | Bootstrap (survival)
        self.cv_config_widget = QWidget()
        self._prepare_search_row(self.cv_config_widget)
        self._cv_config_layout = QHBoxLayout(self.cv_config_widget)
        self._cv_config_layout.setSpacing(_SEARCH_FIELD_GAP)
        self._cv_config_layout.setContentsMargins(0, 0, 0, 0)

        cv_method_label = self._make_search_field_label('CV Method:')
        self.cv_method_combo = QComboBox()
        self.cv_method_combo.setObjectName('CvMethodCombo')
        self.cv_method_combo.addItems(list(CV_METHOD_CHOICES_CLASSIFICATION))
        self.cv_method_combo.setCurrentText(CV_METHOD_STRATIFIED_K_FOLD)
        self._style_search_combo(self.cv_method_combo)
        cv_method_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_cv_method_info(),
        )
        self.cv_method_container = make_field_group(
            cv_method_label, self.cv_method_combo, cv_method_info_btn,
        )

        cv_splits_label = self._make_search_field_label('CV Splits:')
        self.cv_splits_spin = QSpinBox()
        self.cv_splits_spin.setMinimum(2)
        self.cv_splits_spin.setMaximum(20)
        self.cv_splits_spin.setValue(recommended_cv_splits_for_search_budget(DEFAULT_SEARCH_BUDGET_PROFILE))
        configure_flex_spin(
            self.cv_splits_spin,
            height=_SEARCH_COMBO_HEIGHT,
            min_width=_SEARCH_SPLITS_SPIN_WIDTH,
        )
        # Just a 1-2 digit number; don't let it stretch to fill the row.
        self.cv_splits_spin.setMaximumWidth(_SEARCH_SPLITS_SPIN_WIDTH)
        self.cv_splits_spin.setAlignment(Qt.AlignCenter)
        self.cv_splits_spin.setStyleSheet(_search_spin_style())
        cv_splits_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_cv_info(),
        )
        self.cv_splits_container = make_field_group(
            cv_splits_label, self.cv_splits_spin, cv_splits_info_btn,
        )

        # Row 3 (classification): Imbalance Handling | Balance Strategy
        imbalance_label = self._make_search_field_label('Imbalance Handling:')
        self.imbalance_mode_combo = QComboBox()
        self.imbalance_mode_combo.setObjectName('ImbalanceModeCombo')
        self.imbalance_mode_combo.addItems(list(IMBALANCE_MODE_CHOICES))
        self.imbalance_mode_combo.setCurrentText(IMBALANCE_MODE_AUTO)
        self._style_search_combo(self.imbalance_mode_combo)
        self.imbalance_mode_container = make_field_group(
            imbalance_label, self.imbalance_mode_combo, None,
        )

        balance_strategy_label = self._make_search_field_label('Balance Strategy:')
        self.balance_strategy_combo = QComboBox()
        self.balance_strategy_combo.setObjectName('BalanceStrategyCombo')
        self.balance_strategy_combo.addItems(list(BALANCE_STRATEGY_CHOICES))
        self.balance_strategy_combo.setCurrentText(BALANCE_STRATEGY_NONE)
        self._style_search_combo(self.balance_strategy_combo)
        self.imbalance_mode_combo.currentTextChanged.connect(
            lambda _text: self.update_imbalance_recommendation_message(),
        )
        self.balance_strategy_combo.currentTextChanged.connect(
            lambda _text: self.update_imbalance_recommendation_message(),
        )
        imbalance_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_imbalance_handling_info(),
        )
        self.balance_strategy_container = make_field_group(
            balance_strategy_label, self.balance_strategy_combo, imbalance_info_btn,
        )
        self.imbalance_config_widget = self.imbalance_mode_container

        self.imbalance_row_widget = QWidget()
        _imb_row_layout = QHBoxLayout(self.imbalance_row_widget)
        _imb_row_layout.setContentsMargins(0, 0, 0, 0)
        _imb_row_layout.setSpacing(4)
        _imb_row_layout.addWidget(self.imbalance_mode_container, 1, Qt.AlignVCenter)
        _imb_row_layout.addWidget(_make_section_separator(), 0, Qt.AlignVCenter)
        _imb_row_layout.addWidget(self.balance_strategy_container, 1, Qt.AlignVCenter)
        self.imbalance_row_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._prepare_search_row(self.imbalance_row_widget)

        # Bootstrap CIs (classification / regression / survival), on the CV row
        from shared.results.bootstrap_ci import (
            DEFAULT_BOOTSTRAP_CI,
            DEFAULT_BOOTSTRAP_ITERATIONS,
            MAX_BOOTSTRAP_ITERATIONS,
            MIN_BOOTSTRAP_ITERATIONS,
        )

        self.bootstrap_ci_widget = QWidget()
        bootstrap_layout = QHBoxLayout(self.bootstrap_ci_widget)
        bootstrap_layout.setContentsMargins(0, 0, 0, 0)
        bootstrap_layout.setSpacing(_SEARCH_CONTROL_GAP)

        bootstrap_label = self._make_search_field_label('Bootstrap CIs:')
        self.bootstrap_ci_checkbox = QCheckBox('Enabled')
        self.bootstrap_ci_checkbox.setChecked(bool(DEFAULT_BOOTSTRAP_CI))
        self.bootstrap_ci_checkbox.setToolTip(
            'Percentile bootstrap confidence intervals for reported scalar metrics. '
            'Resamples the evaluation set with replacement; does not refit models '
            'or retune the classification decision threshold. '
            'Increases search time when many pipelines are evaluated.',
        )
        bootstrap_n_label = self._make_search_field_label('Iterations:')
        self.bootstrap_iterations_spin = QSpinBox()
        self.bootstrap_iterations_spin.setMinimum(MIN_BOOTSTRAP_ITERATIONS)
        self.bootstrap_iterations_spin.setMaximum(MAX_BOOTSTRAP_ITERATIONS)
        self.bootstrap_iterations_spin.setValue(DEFAULT_BOOTSTRAP_ITERATIONS)
        configure_flex_spin(
            self.bootstrap_iterations_spin,
            height=_SEARCH_COMBO_HEIGHT,
            min_width=_SEARCH_ITERATIONS_SPIN_WIDTH,
        )
        self.bootstrap_iterations_spin.setAlignment(Qt.AlignCenter)
        self.bootstrap_iterations_spin.setStyleSheet(_search_spin_style())
        self.bootstrap_iterations_spin.setToolTip(
            f'Number of bootstrap resamples (minimum {MIN_BOOTSTRAP_ITERATIONS}). '
            'Larger values give stabler CIs but take longer.',
        )

        def _sync_bootstrap_spin(_checked=False):
            self.bootstrap_iterations_spin.setEnabled(self.bootstrap_ci_checkbox.isChecked())
            self.refresh_selected_configuration_table()

        def _on_bootstrap_iterations_changed(_value=None):
            self.refresh_selected_configuration_table()

        self.bootstrap_ci_checkbox.toggled.connect(_sync_bootstrap_spin)
        self.bootstrap_iterations_spin.valueChanged.connect(_on_bootstrap_iterations_changed)
        _sync_bootstrap_spin()

        bootstrap_layout.addWidget(bootstrap_label, 0, Qt.AlignVCenter)
        bootstrap_layout.addWidget(self.bootstrap_ci_checkbox, 0, Qt.AlignVCenter)
        bootstrap_layout.addWidget(bootstrap_n_label, 0, Qt.AlignVCenter)
        bootstrap_layout.addWidget(self.bootstrap_iterations_spin, 1, Qt.AlignVCenter)
        bootstrap_info_btn = create_info_button(
            on_click=lambda _checked=False: self.show_bootstrap_ci_info(),
        )
        bootstrap_layout.addWidget(bootstrap_info_btn, 0, Qt.AlignVCenter)
        self.bootstrap_ci_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # CV Splits is just a label and a 1-2 digit spinner; give it no stretch
        # share so that space goes to CV Method / Bootstrap CIs instead.
        self._cv_config_layout.addWidget(self.cv_method_container, 1, Qt.AlignVCenter)
        self._cv_config_layout.addWidget(_make_section_separator(), 0, Qt.AlignVCenter)
        self._cv_config_layout.addWidget(self.cv_splits_container, 0, Qt.AlignVCenter)
        self._cv_config_layout.addWidget(_make_section_separator(), 0, Qt.AlignVCenter)
        self._cv_config_layout.addWidget(self.bootstrap_ci_widget, 1, Qt.AlignVCenter)
        aligned_column_layout.addWidget(self.cv_config_widget)
        aligned_column_layout.addWidget(self.imbalance_row_widget)
        self._search_budget_on_method_row = True

        self.cv_policy_hint_label = QLabel('')
        self.cv_policy_hint_label.setWordWrap(True)
        self.cv_policy_hint_label.setObjectName('MutedLabel')
        self.cv_policy_hint_label.setStyleSheet(
            f'color: {theme_tokens()["warning_banner_text"]}; font-size: 11px;'
        )
        self.cv_policy_hint_label.setVisible(False)
        aligned_column_layout.addWidget(self.cv_policy_hint_label)
        self.cv_method_combo.currentTextChanged.connect(
            lambda *_a: self._refresh_survival_cv_policy_hint(),
        )
        self.cv_splits_spin.valueChanged.connect(
            lambda *_a: self._refresh_survival_cv_policy_hint(),
        )
        self.cv_splits_spin.valueChanged.connect(
            lambda *_a: self.refresh_resource_budget_summary(),
        )

        aligned_row = QHBoxLayout()
        aligned_row.setContentsMargins(0, 0, 0, 0)
        aligned_row.addWidget(aligned_column, 1)
        search_layout.addLayout(aligned_row)

        self.imbalance_recommendation_label = QLabel('')
        self.imbalance_recommendation_label.setWordWrap(True)
        self.imbalance_recommendation_label.setAlignment(Qt.AlignCenter)
        self.imbalance_recommendation_label.setMinimumHeight(22)
        self.imbalance_recommendation_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.imbalance_recommendation_label.setStyleSheet(_muted_hint_style())
        search_layout.addWidget(self.imbalance_recommendation_label)
        
        search_group.setLayout(search_layout)
        layout.addWidget(search_group)
        
        # Initialize search algorithm choice
        self.search_algorithm_choice = SEARCH_METHOD_RANDOM

        # Selected Configuration fills the remaining space; the tree scrolls inside
        selected_group = QGroupBox('Selected Configuration')
        selected_group.setObjectName('CompactSectionGroup')
        selected_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.selected_configuration_group = selected_group
        selected_layout = QVBoxLayout(selected_group)
        selected_layout.setContentsMargins(8, 10, 8, 10)
        selected_layout.setSpacing(6)

        list_row = QHBoxLayout()
        list_row.setSpacing(12)

        # Outer frame holds border/radius so the tree's scrollbar is not clipped.
        self._selected_config_min_height = 100
        self.selected_config_frame = QFrame()
        self.selected_config_frame.setObjectName('SelectedConfigFrame')
        self.selected_config_frame.setMinimumHeight(self._selected_config_min_height)
        self.selected_config_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.selected_config_frame.setStyleSheet(_selected_config_frame_style())
        selected_frame_layout = QVBoxLayout(self.selected_config_frame)
        selected_frame_layout.setContentsMargins(0, 1, 0, 1)
        selected_frame_layout.setSpacing(0)

        self.selected_config_list = QTreeWidget()
        self.selected_config_list.setHeaderHidden(True)
        self.selected_config_list.setRootIsDecorated(True)
        self.selected_config_list.setUniformRowHeights(True)
        self.selected_config_list.setWordWrap(False)
        self.selected_config_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.selected_config_list.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.selected_config_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.selected_config_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.selected_config_list.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.selected_config_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.selected_config_list.setStyleSheet(_selected_config_tree_style())
        selected_frame_layout.addWidget(self.selected_config_list)
        list_row.addWidget(self.selected_config_frame, stretch=1)

        sel_btn_col = QVBoxLayout()
        sel_btn_col.setSpacing(8)
        sel_btn_col.setAlignment(Qt.AlignTop)

        remove_sel_btn = QPushButton('Remove')
        configure_flex_button(remove_sel_btn, min_width=100, height=32)
        remove_sel_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 10px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #c0392b; }
        """)
        remove_sel_btn.clicked.connect(self._remove_selected_configuration_from_list)
        sel_btn_col.addWidget(remove_sel_btn, 0, Qt.AlignTop)

        clear_sel_btn = QPushButton('Clear All')
        configure_flex_button(clear_sel_btn, min_width=100, height=32)
        clear_sel_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 10px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #7f8c8d; }
        """)
        clear_sel_btn.clicked.connect(self._clear_removable_configuration_rows)
        sel_btn_col.addWidget(clear_sel_btn, 0, Qt.AlignTop)
        sel_btn_col.addStretch(1)
        list_row.addLayout(sel_btn_col)
        selected_layout.addLayout(list_row, stretch=1)

        self.parent.selected_config_list = self.selected_config_list

        # One row: Selected Configuration (left) | Resource Usage (right)
        resource_group = self._create_resource_usage_group()
        config_resource_row = QHBoxLayout()
        config_resource_row.setContentsMargins(0, 0, 0, 0)
        config_resource_row.setSpacing(12)
        config_resource_row.addWidget(selected_group, stretch=3)
        config_resource_row.addWidget(resource_group, stretch=2)
        layout.addLayout(config_resource_row, stretch=1)

        # Progress: status row flexes, log scrolls inside
        progress_group = QGroupBox('Progress')
        progress_group.setObjectName('CompactSectionGroup')
        progress_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.progress_group = progress_group

        progress_layout = QVBoxLayout(progress_group)
        progress_layout.setContentsMargins(8, 10, 8, 10)
        progress_layout.setSpacing(8)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(_SEARCH_FIELD_GAP)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat('%p%')
        configure_flex_progress_bar(
            self.progress_bar,
            min_width=_LAYOUT_PROGRESS_BAR_FLOOR,
            height=_LAYOUT_PROGRESS_BAR_HEIGHT,
        )
        self.progress_bar.setStyleSheet(_procedure_progress_bar_style())

        self.resource_usage_label = QLabel('CPU / RAM: —')
        self.resource_usage_label.setWordWrap(True)
        configure_flex_chip(
            self.resource_usage_label,
            min_width=_LAYOUT_CHIP_FLOOR,
            height=_LAYOUT_CHIP_HEIGHT,
            max_height=52,
        )
        self.resource_usage_label.setAlignment(Qt.AlignCenter)
        self.resource_usage_label.setToolTip(
            'Live CPU/RAM for the QuadML process tree during a procedure.'
        )
        self.resource_usage_label.setStyleSheet(_procedure_chip_style(bold=False))

        self.procedure_elapsed_label = QLabel('Elapsed: —')
        self.procedure_elapsed_label.setWordWrap(False)
        configure_flex_chip(
            self.procedure_elapsed_label,
            min_width=100,
            height=_LAYOUT_CHIP_HEIGHT,
            max_height=_LAYOUT_CHIP_HEIGHT,
        )
        self.procedure_elapsed_label.setAlignment(Qt.AlignCenter)
        self.procedure_elapsed_label.setToolTip(
            'Total wall-clock time for the whole procedure (all steps), '
            'shown as seconds and whole minutes.'
        )
        self.procedure_elapsed_label.setStyleSheet(_procedure_chip_style(bold=True))

        progress_row.addWidget(self.resource_usage_label, 2)
        progress_row.addWidget(self.procedure_elapsed_label, 1)
        progress_row.addWidget(self.progress_bar, 2)
        progress_layout.addLayout(progress_row)

        self.current_combination_frame = QFrame()
        self.current_combination_frame.setObjectName('ProgressStatusFrame')
        self.current_combination_frame.setMinimumHeight(80)
        self.current_combination_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.current_combination_frame.setStyleSheet(_progress_status_frame_style())
        combination_frame_layout = QVBoxLayout(self.current_combination_frame)
        combination_frame_layout.setContentsMargins(8, 6, 4, 6)
        combination_frame_layout.setSpacing(0)

        self.current_combination_label = ProgressStatusBox()
        self.current_combination_label.setStyleSheet(_progress_status_text_style())
        combination_frame_layout.addWidget(self.current_combination_label)
        progress_layout.addWidget(self.current_combination_frame, stretch=1)

        self.procedure_status_label = None

        layout.addWidget(progress_group, stretch=1)

        # ── helpers ────────────────────────────────────────────────────────────
        def _make_info_btn(title: str, text: str) -> QPushButton:
            """Standard info button (matches the rest of the app) that shows a dialog on click."""
            btn = create_info_button()
            btn.setToolTip(text)
            btn.clicked.connect(
                lambda _checked, t=title, m=text:
                    QMessageBox.information(widget, t, m)
            )
            return btn

        def _make_sep() -> QLabel:
            sep = QLabel('|')
            sep.setStyleSheet('color: #aaaaaa; font-size: 16px; padding: 0 4px;')
            sep.setAlignment(Qt.AlignCenter)
            return sep

        def _btn_group(main_btn, info_btn) -> QWidget:
            """Wrap a main button + its ⓘ button side by side."""
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(4)
            h.addWidget(main_btn, 1)
            h.addWidget(info_btn, 0)
            return w

        # ── Procedure actions: two flex rows ────────────────────────────────
        start_button_layout = QVBoxLayout()
        start_button_layout.setSpacing(8)

        action_row_1 = QHBoxLayout()
        action_row_1.setSpacing(4)
        action_row_2 = QHBoxLayout()
        action_row_2.setSpacing(4)

        # ── Start Procedure ─────────────────────────────────────────────────
        self.start_procedure_btn = QPushButton('Start Procedure')
        configure_flex_button(
            self.start_procedure_btn,
            min_width=_LAYOUT_BUTTON_FLOOR,
            height=_LAYOUT_BUTTON_HEIGHT,
        )
        self.start_procedure_btn.setStyleSheet("""
            QPushButton {
                font-size: 12px; font-weight: bold;
                background-color: #28a745; color: white;
                border: 2px solid #28a745; border-radius: 8px; padding: 4px 8px;
            }
            QPushButton:hover  { background-color: #218838; border-color: #218838; }
            QPushButton:pressed{ background-color: #1e7e34; border-color: #1e7e34; }
            QPushButton:disabled{ background-color: #6c757d; border-color: #6c757d; }
        """)
        self.start_procedure_btn.clicked.connect(self.parent.start_procedure)
        action_row_1.addWidget(_btn_group(
            self.start_procedure_btn,
            _make_info_btn('Start Procedure',
                'Runs the full ML pipeline with the current configuration.\n\n'
                'Reads and pre-processes data, then searches over all selected '
                'pipeline combinations (imputation, scaling, feature selection, '
                'model) using the chosen search algorithm and cross-validation '
                'strategy. Results are saved to Final_Results.csv when done.')
        ), 1)

        action_row_1.addWidget(_make_sep())

        # ── Stop Procedure ──────────────────────────────────────────────────
        self.stop_procedure_btn = QPushButton('Stop Procedure')
        configure_flex_button(
            self.stop_procedure_btn,
            min_width=_LAYOUT_BUTTON_FLOOR,
            height=_LAYOUT_BUTTON_HEIGHT,
        )
        self.stop_procedure_btn.setEnabled(False)
        self.stop_procedure_btn.setStyleSheet("""
            QPushButton {
                font-size: 12px; font-weight: bold;
                background-color: #dc3545; color: white;
                border: 2px solid #dc3545; border-radius: 8px; padding: 4px 8px;
            }
            QPushButton:hover  { background-color: #c82333; border-color: #bd2130; }
            QPushButton:pressed{ background-color: #bd2130; border-color: #b21f2d; }
            QPushButton:disabled{ background-color: #6c757d; border-color: #6c757d; }
        """)
        self.stop_procedure_btn.clicked.connect(self.parent.stop_procedure)
        action_row_1.addWidget(_btn_group(
            self.stop_procedure_btn,
            _make_info_btn('Stop Procedure',
                'Gracefully stops a running procedure.\n\n'
                'The current pipeline combination finishes before stopping. '
                'Partial results already computed are preserved in the output '
                'folder and can be recovered with "Rebuild Results".')
        ), 1)

        action_row_1.addWidget(_make_sep())

        # ── Reset Configuration ─────────────────────────────────────────────
        self.reset_configuration_btn = QPushButton('Reset Configuration')
        configure_flex_button(
            self.reset_configuration_btn,
            min_width=_LAYOUT_BUTTON_FLOOR,
            height=_LAYOUT_BUTTON_HEIGHT,
        )
        self.reset_configuration_btn.setStyleSheet("""
            QPushButton {
                font-size: 12px; font-weight: bold;
                background-color: #f39c12; color: white;
                border: 2px solid #e67e22; border-radius: 8px; padding: 4px 8px;
            }
            QPushButton:hover  { background-color: #e67e22; border-color: #d35400; }
            QPushButton:pressed{ background-color: #d35400; border-color: #c0392b; }
            QPushButton:disabled{ background-color: #bdc3c7; border-color: #95a5a6; color: #ecf0f1; }
        """)
        self.reset_configuration_btn.clicked.connect(self.parent.reset_configuration)
        action_row_1.addWidget(_btn_group(
            self.reset_configuration_btn,
            _make_info_btn('Reset Configuration',
                'Resets all settings on the current tab back to their defaults.\n\n'
                'Clears selected methods, parameters, and any loaded data so you '
                'can start a fresh configuration. Does not delete previously '
                'saved results.')
        ), 1)

        # ── Export Procedure Report ─────────────────────────────────────────
        self.export_procedure_report_btn = QPushButton('Export Procedure Report')
        configure_flex_button(
            self.export_procedure_report_btn,
            min_width=140,
            height=_LAYOUT_BUTTON_HEIGHT,
        )
        self.export_procedure_report_btn.setStyleSheet("""
            QPushButton {
                font-size: 12px; font-weight: bold;
                background-color: #2980b9; color: white;
                border: 2px solid #2471a3; border-radius: 8px; padding: 4px 8px;
            }
            QPushButton:hover  { background-color: #2471a3; border-color: #1f618d; }
            QPushButton:pressed{ background-color: #1f618d; border-color: #1a5276; }
            QPushButton:disabled{ background-color: #bdc3c7; border-color: #95a5a6; color: #ecf0f1; }
        """)
        self.export_procedure_report_btn.clicked.connect(self.show_procedure_report_dialog)
        action_row_2.addWidget(_btn_group(
            self.export_procedure_report_btn,
            _make_info_btn('Export Procedure Report',
                'Generates and saves a detailed report of the completed procedure.\n\n'
                'The report includes the full pipeline configuration, search '
                'settings, cross-validation strategy, run time, and a summary '
                'of the best pipeline combinations found.')
        ), 1)

        action_row_2.addWidget(_make_sep())

        # ── Rebuild Results ─────────────────────────────────────────────────
        self.rebuild_results_btn = QPushButton('Rebuild Results')
        configure_flex_button(
            self.rebuild_results_btn,
            min_width=_LAYOUT_BUTTON_FLOOR,
            height=_LAYOUT_BUTTON_HEIGHT,
        )
        self.rebuild_results_btn.setToolTip(
            'Rebuild Final_Results.csv from combo_results/*.json in the search '
            'output folder (useful after a crash or interrupted run).'
        )
        self.rebuild_results_btn.setStyleSheet("""
            QPushButton {
                font-size: 12px; font-weight: bold;
                background-color: #6f42c1; color: white;
                border: 2px solid #5a32a3; border-radius: 8px; padding: 4px 8px;
            }
            QPushButton:hover  { background-color: #5a32a3; border-color: #4c2b8a; }
            QPushButton:pressed{ background-color: #4c2b8a; border-color: #3d236e; }
            QPushButton:disabled{ background-color: #bdc3c7; border-color: #95a5a6; color: #ecf0f1; }
        """)
        self.rebuild_results_btn.clicked.connect(self.rebuild_results_from_combo_json)
        action_row_2.addWidget(_btn_group(
            self.rebuild_results_btn,
            _make_info_btn('Rebuild Results',
                'Rebuilds Final_Results.csv from the individual combo_results/*.json files.\n\n'
                'Useful when a run was interrupted or crashed before the CSV was '
                'written. Any combination that finished will be included in the '
                'rebuilt results file.')
        ), 1)

        start_button_layout.addLayout(action_row_1)
        start_button_layout.addLayout(action_row_2)
        layout.addLayout(start_button_layout)

        self.parent.stacked_widget.addWidget(widget)
        
        # Store references in parent for access from other methods
        self.parent.grid_radio = self.grid_radio
        self.parent.random_radio = self.random_radio
        self.parent.cv_method_combo = self.cv_method_combo
        self.parent.cv_splits_spin = self.cv_splits_spin
        self.parent.search_budget_combo = self.search_budget_combo
        self.parent.random_search_n_iter_spin = self.random_search_n_iter_spin
        self.parent.bootstrap_ci_checkbox = self.bootstrap_ci_checkbox
        self.parent.bootstrap_iterations_spin = self.bootstrap_iterations_spin
        self.parent.imbalance_mode_combo = self.imbalance_mode_combo
        self.parent.balance_strategy_combo = self.balance_strategy_combo
        self.parent.progress_bar = self.progress_bar
        self.parent.procedure_status_label = self.procedure_status_label
        self.parent.resource_usage_label = self.resource_usage_label
        self.parent.procedure_elapsed_label = self.procedure_elapsed_label
        self.parent.current_combination_label = self.current_combination_label
        self.parent.start_procedure_btn = self.start_procedure_btn
        self.parent.stop_procedure_btn = self.stop_procedure_btn
        self.parent.reset_configuration_btn = self.reset_configuration_btn
        self.parent.export_procedure_report_btn = self.export_procedure_report_btn
        self.parent.rebuild_results_btn = self.rebuild_results_btn
        self.parent.search_algorithm_choice = self.search_algorithm_choice
        self.parent.search_budget_profile = self.search_budget_profile
        self.parent.random_search_n_iter = self.random_search_n_iter
        self.parent.cpu_percent_spin = self.cpu_percent_spin
        self.parent.ram_percent_spin = self.ram_percent_spin
        self.parent.resource_budget_summary_label = self.resource_budget_summary_label

        self._sync_random_search_n_iter_enabled()
        self.refresh_selected_configuration_table()
        self.update_for_mode()
        self.update_imbalance_recommendation_message()
        self.refresh_procedure_cross_task_notice()
        self.refresh_resource_budget_summary()
        self.refresh_theme_styles()

    def _create_resource_usage_group(self) -> QGroupBox:
        """CPU/RAM percent controls with live resource-budget preview."""
        group = QGroupBox('Resource Usage')
        group.setObjectName('CompactSectionGroup')
        self.resource_usage_group = group
        # Side column beside Selected Configuration; stretches vertically with that row.
        group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        group.setMinimumWidth(220)

        root = QVBoxLayout(group)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self._resource_detect_cache = detect_system_resources()
        cores = int(self._resource_detect_cache.get('cpu_count') or 1)
        ram_gb = float(self._resource_detect_cache.get('ram_total_gb') or 0.0)

        detect_label = QLabel(
            f'Detected: {cores} logical CPU core(s) · {ram_gb:.1f} GB RAM'
        )
        detect_label.setObjectName('MutedLabel')
        detect_label.setWordWrap(True)
        detect_label.setAlignment(Qt.AlignCenter)
        detect_label.setStyleSheet(
            f'font-size: 11px; color: {theme_tokens()["muted_text"]};'
        )
        self.resource_detect_label = detect_label
        root.addWidget(detect_label)

        # Stack CPU/RAM vertically so the side column stays readable.
        controls = QVBoxLayout()
        controls.setSpacing(8)

        cpu_row = QHBoxLayout()
        cpu_row.setSpacing(8)
        cpu_label = QLabel('CPU Usage:')
        cpu_label.setObjectName('FieldLabel')
        cpu_label.setStyleSheet(_search_field_label_style())
        configure_flex_label(cpu_label, 'CPU Usage:')
        self.cpu_percent_spin = QSpinBox()
        self.cpu_percent_spin.setRange(1, 100)
        self.cpu_percent_spin.setSuffix('%')
        self.cpu_percent_spin.setValue(DEFAULT_CPU_PERCENT)
        configure_flex_spin(
            self.cpu_percent_spin,
            height=_SEARCH_COMBO_HEIGHT,
            min_width=_LAYOUT_SPIN_FLOOR,
        )
        self.cpu_percent_spin.setStyleSheet(_search_spin_style())
        self.cpu_percent_spin.setToolTip(
            'Percent of CPU cores allowed for the search. That core budget is used '
            'first for how many pipeline combinations can run at once; leftover cores '
            'go to CV / hyperparameter search inside each combination.'
        )
        self.cpu_percent_spin.valueChanged.connect(self.refresh_resource_budget_summary)
        cpu_row.addWidget(cpu_label, 0, Qt.AlignVCenter)
        cpu_row.addWidget(self.cpu_percent_spin, 1, Qt.AlignVCenter)
        controls.addLayout(cpu_row)

        ram_row = QHBoxLayout()
        ram_row.setSpacing(8)
        ram_label = QLabel('RAM Usage:')
        ram_label.setObjectName('FieldLabel')
        ram_label.setStyleSheet(_search_field_label_style())
        configure_flex_label(ram_label, 'RAM Usage:')
        self.ram_percent_spin = QSpinBox()
        self.ram_percent_spin.setRange(1, 100)
        self.ram_percent_spin.setSuffix('%')
        self.ram_percent_spin.setValue(DEFAULT_RAM_PERCENT)
        configure_flex_spin(
            self.ram_percent_spin,
            height=_SEARCH_COMBO_HEIGHT,
            min_width=_LAYOUT_SPIN_FLOOR,
        )
        self.ram_percent_spin.setStyleSheet(_search_spin_style())
        self.ram_percent_spin.setToolTip(
            'Percent of system RAM reserved as a planning budget. If memory is '
            'tight, QuadML reduces how many combinations run at once (CPU leftover '
            'then goes to CV workers inside each combination).'
        )
        self.ram_percent_spin.valueChanged.connect(self.refresh_resource_budget_summary)
        ram_row.addWidget(ram_label, 0, Qt.AlignVCenter)
        ram_row.addWidget(self.ram_percent_spin, 1, Qt.AlignVCenter)
        controls.addLayout(ram_row)
        root.addLayout(controls)

        self.resource_budget_summary_label = QLabel('')
        self.resource_budget_summary_label.setWordWrap(True)
        self.resource_budget_summary_label.setAlignment(Qt.AlignCenter)
        self.resource_budget_summary_label.setStyleSheet(
            _muted_hint_style(color_key='input_text', padding='2px 6px')
        )
        root.addWidget(self.resource_budget_summary_label)

        self.resource_budget_warning_label = QLabel('')
        self.resource_budget_warning_label.setWordWrap(True)
        self.resource_budget_warning_label.setAlignment(Qt.AlignCenter)
        self.resource_budget_warning_label.setStyleSheet(
            _muted_hint_style(color_key='warning_banner_text', padding='2px 6px')
        )
        self.resource_budget_warning_label.setVisible(False)
        root.addWidget(self.resource_budget_warning_label)
        root.addStretch(1)

        return group

    def refresh_resource_budget_summary(self) -> None:
        """Update resource plan summary from current CPU/RAM percent spins."""
        if not hasattr(self, 'cpu_percent_spin') or not hasattr(self, 'ram_percent_spin'):
            return
        resources = getattr(self, '_resource_detect_cache', None) or detect_system_resources()
        self._resource_detect_cache = resources
        n_combinations = None
        if hasattr(self.parent, 'estimate_search_combination_count'):
            try:
                n_combinations = self.parent.estimate_search_combination_count()
            except Exception:
                n_combinations = None
        plan = compute_parallel_jobs(
            self.cpu_percent_spin.value(),
            self.ram_percent_spin.value(),
            resources=resources,
            n_combinations=n_combinations,
            cv_splits=(
                int(self.cv_splits_spin.value())
                if getattr(self, 'cv_splits_spin', None) is not None
                else None
            ),
        )
        inner = int(plan.get('n_jobs_inner') or 1)
        combo_note = ''
        if plan.get('n_combinations'):
            combo_note = f" · {plan['n_combinations']} combo(s) selected"
        if inner > 1:
            parallel_note = (
                f"up to {plan['n_jobs_outer']}×{inner} "
                f"(combinations × CV workers)"
            )
        else:
            parallel_note = f"up to {plan['n_jobs_outer']} combinations at once"
        summary = (
            f"Using {plan['cpu_budget']} of {plan['cpu_count']} CPU cores · "
            f"RAM budget {plan['ram_budget_gb']:.1f} GB · "
            f"{parallel_note}{combo_note}"
        )
        if hasattr(self, 'resource_budget_summary_label'):
            self.resource_budget_summary_label.setText(summary)
            self.resource_budget_summary_label.setStyleSheet(
                _muted_hint_style(color_key='input_text', padding='2px 6px')
            )

        warn = getattr(self, 'resource_budget_warning_label', None)
        if warn is not None:
            messages = []
            if plan.get('ram_critical'):
                messages.append(
                    'RAM budget is very low — only one combination can run at a time.'
                )
            elif plan.get('ram_capped'):
                messages.append(
                    f"RAM limits how many combinations can run at once "
                    f"({plan['n_jobs_outer_uncapped']} → {plan['n_jobs_outer']})."
                )
            if plan.get('combo_capped'):
                messages.append(
                    f"With {plan.get('n_combinations')} selected combination(s), "
                    f"unused outer slots are moved to CV/search workers "
                    f"(up to {plan['n_jobs_inner']} per combination)."
                )
            if plan['cpu_percent'] >= 90:
                messages.append(
                    'High CPU usage selected — the machine and GUI may feel less responsive '
                    'while many combinations run.'
                )
            if messages:
                warn.setText(' '.join(messages))
                warn.setStyleSheet(
                    _muted_hint_style(color_key='warning_banner_text', padding='2px 6px')
                )
                warn.setVisible(True)
            else:
                warn.clear()
                warn.setVisible(False)

    def get_resource_percentages(self) -> dict:
        """Return current CPU/RAM percent selections (defaults if widgets missing)."""
        cpu = (
            self.cpu_percent_spin.value()
            if hasattr(self, 'cpu_percent_spin') and self.cpu_percent_spin is not None
            else DEFAULT_CPU_PERCENT
        )
        ram = (
            self.ram_percent_spin.value()
            if hasattr(self, 'ram_percent_spin') and self.ram_percent_spin is not None
            else DEFAULT_RAM_PERCENT
        )
        return {'cpu_percent': int(cpu), 'ram_percent': int(ram)}

    def set_resource_percentages(self, cpu_percent=None, ram_percent=None) -> None:
        """Apply saved CPU/RAM percent values to the spins.

        Also refreshes the resource budget summary.
        """
        if hasattr(self, 'cpu_percent_spin') and self.cpu_percent_spin is not None and cpu_percent is not None:
            self.cpu_percent_spin.blockSignals(True)
            self.cpu_percent_spin.setValue(int(cpu_percent))
            self.cpu_percent_spin.blockSignals(False)
        if hasattr(self, 'ram_percent_spin') and self.ram_percent_spin is not None and ram_percent is not None:
            self.ram_percent_spin.blockSignals(True)
            self.ram_percent_spin.setValue(int(ram_percent))
            self.ram_percent_spin.blockSignals(False)
        self.refresh_resource_budget_summary()

    def reset_resource_usage_to_defaults(self) -> None:
        self.set_resource_percentages(DEFAULT_CPU_PERCENT, DEFAULT_RAM_PERCENT)

    def update_for_mode(self):
        """Hide cross-validation controls in clustering; search + Start Procedure stay available.

        Also updates the search budget placement, CV method choices, imbalance
        handling and bootstrap CI controls for the current mode.
        """
        mode = getattr(self.parent, 'current_mode', 'classification')
        is_clustering = mode == 'clustering'
        is_classification = mode == 'classification'
        self._place_search_budget_for_mode(is_clustering=is_clustering)
        if hasattr(self, 'cv_method_container') and self.cv_method_container is not None:
            self.cv_method_container.setVisible(not is_clustering)
        if hasattr(self, 'cv_splits_container') and self.cv_splits_container is not None:
            self.cv_splits_container.setVisible(not is_clustering)
        if hasattr(self, 'bootstrap_ci_widget') and self.bootstrap_ci_widget is not None:
            self.bootstrap_ci_widget.setVisible(bootstrap_ci_ui_visible_for_mode(mode))
        if hasattr(self, 'cv_policy_hint_label') and self.cv_policy_hint_label is not None:
            if mode != 'survival':
                self.cv_policy_hint_label.clear()
                self.cv_policy_hint_label.setVisible(False)
            else:
                self._refresh_survival_cv_policy_hint()
        self._update_cv_method_choices_for_mode()
        if hasattr(self, 'imbalance_mode_container') and self.imbalance_mode_container is not None:
            self.imbalance_mode_container.setVisible(is_classification)
        if hasattr(self, 'balance_strategy_container') and self.balance_strategy_container is not None:
            self.balance_strategy_container.setVisible(is_classification)
        if hasattr(self, 'imbalance_row_widget') and self.imbalance_row_widget is not None:
            self.imbalance_row_widget.setVisible(is_classification)
        if hasattr(self, 'imbalance_recommendation_label') and self.imbalance_recommendation_label is not None:
            self.imbalance_recommendation_label.setVisible(is_classification)
        if hasattr(self, 'search_algorithm_group') and self.search_algorithm_group is not None:
            self.search_algorithm_group.setTitle(
                'Clustering Search Settings' if is_clustering else 'Search Algorithm Configuration',
            )
        self._refresh_search_algorithm_geometry()
        self.update_imbalance_recommendation_message()
        self.refresh_procedure_cross_task_notice()
        self.refresh_resource_budget_summary()

    def _place_search_budget_for_mode(self, *, is_clustering: bool):
        """
        All modes: method row with Search Budget | Grid | Random | Iterations.
        Clustering hides the CV row; classification also shows the Imbalance row.
        """
        budget = getattr(self, 'search_budget_widget', None)
        method_layout = getattr(self, '_method_selection_layout', None)
        budget_row = getattr(self, 'search_budget_row_widget', None)
        cv_row = getattr(self, 'cv_config_widget', None)
        if budget is None or method_layout is None:
            return

        if not bool(getattr(self, '_search_budget_on_method_row', False)):
            while method_layout.count():
                item = method_layout.takeAt(0)
                if item.widget() is None:
                    continue
            method_layout.addWidget(budget, 1, Qt.AlignVCenter)
            method_layout.addWidget(self.method_primary, 1, Qt.AlignVCenter)
            method_layout.addWidget(self.method_secondary, 1, Qt.AlignVCenter)
            method_layout.addWidget(self.random_search_n_iter_widget, 1, Qt.AlignVCenter)
            self._search_budget_on_method_row = True

        budget.setVisible(True)
        if budget_row is not None:
            budget_row.setVisible(False)
        if cv_row is not None:
            cv_row.setVisible(not is_clustering)
        for widget in getattr(self, '_grid_random_iterations_widgets', ()):
            widget.setVisible(not is_clustering)

    def _refresh_search_algorithm_geometry(self):
        """Resize Search Algorithm group to fit visible rows (avoids border clipping)."""
        group = getattr(self, 'search_algorithm_group', None)
        if group is None:
            return
        # Clear prior locks so sizeHint reflects current visible rows.
        group.setMinimumHeight(0)
        group.setMaximumHeight(16777215)
        layout = group.layout()
        if layout is not None:
            layout.activate()
        # Lock to content height so the group does not stretch into Resource Usage.
        hint = group.sizeHint()
        if hint.isValid() and hint.height() > 0:
            h = int(hint.height())
            group.setMinimumHeight(h)
            group.setMaximumHeight(h)
        group.updateGeometry()

        parent = group.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().activate()
            parent.updateGeometry()

    def _update_cv_method_choices_for_mode(self):
        """Limit CV methods by task (stratified in classification/survival; plain in regression)."""
        combo = getattr(self, 'cv_method_combo', None)
        if combo is None:
            return

        mode = getattr(self.parent, 'current_mode', 'classification')
        choices = cv_method_choices_for_mode(mode)
        default = default_cv_method_for_mode(mode)
        try:
            current = normalize_cv_method(combo.currentText())
        except ValueError:
            current = default
        if current not in choices:
            current = default

        combo.blockSignals(True)
        combo.clear()
        combo.addItems(list(choices))
        combo.setCurrentText(current)
        combo.blockSignals(False)

    def update_imbalance_recommendation_message(self):
        """Show a short recommendation under Search Algorithm based on detected balance."""
        label = getattr(self, 'imbalance_recommendation_label', None)
        if label is None:
            return
        if getattr(self.parent, 'current_mode', 'classification') != 'classification':
            label.clear()
            label.setVisible(False)
            self._refresh_search_algorithm_geometry()
            return

        report = getattr(self.parent, '_current_class_balance_report', None) or {}
        applicable = bool(report.get('applicable'))
        is_imbalanced = bool(report.get('is_imbalanced'))
        mode = self.imbalance_mode_combo.currentText() if self.imbalance_mode_combo else IMBALANCE_MODE_AUTO
        strategy = self.balance_strategy_combo.currentText() if self.balance_strategy_combo else BALANCE_STRATEGY_NONE
        t = theme_tokens()

        if not applicable:
            label.setText(
                'Load a dataset and select a valid label column to get balance recommendations.',
            )
            label.setStyleSheet(_muted_hint_style())
            label.setVisible(True)
            self._refresh_search_algorithm_geometry()
            return

        if not is_imbalanced:
            label.setText(
                "The data is balanced. Use pre-defined configs "
                "(Auto Class Imbalanced Handling and None for Class Balance Strategy).",
            )
            if mode != IMBALANCE_MODE_AUTO or strategy != BALANCE_STRATEGY_NONE:
                label.setStyleSheet(
                    f'font-size: 11px; color: {t["warning_banner_text"]}; padding: 2px 8px;'
                )
            else:
                label.setStyleSheet(
                    f'font-size: 11px; color: {t["success_text"]}; padding: 2px 8px;'
                )
            label.setVisible(True)
            self._refresh_search_algorithm_geometry()
            return

        label.setText(
            'Imbalanced classes detected. Recommended: Auto Class Imbalanced Handling. '
            'Use Class Balance Strategy = SMOTE only when needed.',
        )
        if mode == IMBALANCE_MODE_OFF:
            label.setStyleSheet(
                f'font-size: 11px; color: {t["error_banner_text"]}; padding: 2px 8px;'
            )
        else:
            label.setStyleSheet(
                f'font-size: 11px; color: {t["warning_banner_text"]}; padding: 2px 8px;'
            )
        label.setVisible(True)
        self._refresh_search_algorithm_geometry()

    def _update_selected_config_list_height(self):
        """Selected Configuration scrolls inside a fixed/expanding frame (no dynamic resize)."""
        frame = getattr(self, 'selected_config_frame', None)
        if frame is not None:
            frame.setMinimumHeight(getattr(self, '_selected_config_min_height', 100))
            frame.setMaximumHeight(16777215)

    def refresh_selected_configuration_table(self):
        """
        Rebuild Selected Configuration as:
          Feature selection:
            Boruta
            Select K Best
        Section headers show the category only; methods are selectable children.
        """
        tree = getattr(self, 'selected_config_list', None)
        if tree is None or not isinstance(tree, QTreeWidget):
            return
        tree.clear()
        for group in collect_grouped_configuration_display(self.parent):
            title = (group.get('text') or 'Section').rstrip(':')
            section_item = QTreeWidgetItem([f'{title}:'])
            section_item.setData(
                0,
                Qt.UserRole,
                json.dumps({
                    'kind': 'section',
                    'removable': bool(group.get('removable', True)),
                    'entries': group.get('entries') or [],
                    'method_labels': group.get('method_labels') or [],
                }),
            )
            font = section_item.font(0)
            font.setBold(True)
            section_item.setFont(0, font)
            section_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)

            method_labels = list(group.get('method_labels') or [])
            entries = list(group.get('entries') or [])
            removable_section = bool(group.get('removable', True))

            # Non-removable informational children (e.g. Data cleaning = None)
            if not entries and method_labels:
                for label in method_labels:
                    child = QTreeWidgetItem([label])
                    child.setData(
                        0,
                        Qt.UserRole,
                        json.dumps({
                            'kind': 'method',
                            'section_key': 'data_cleaning',
                            'method_key': '',
                            'removable': False,
                        }),
                    )
                    child.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    section_item.addChild(child)
            else:
                for index, ent in enumerate(entries):
                    method_label = (
                        method_labels[index]
                        if index < len(method_labels)
                        else ent.get('method_key', '')
                    )
                    child = QTreeWidgetItem([method_label])
                    child.setData(
                        0,
                        Qt.UserRole,
                        json.dumps({
                            'kind': 'method',
                            'section_key': ent.get('section_key', ''),
                            'method_key': ent.get('method_key', ''),
                            'removable': bool(ent.get('removable', removable_section)),
                        }),
                    )
                    child.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    section_item.addChild(child)

            tree.addTopLevelItem(section_item)
            section_item.setExpanded(True)
        self._update_selected_config_list_height()
        self.refresh_resource_budget_summary()

    def _remove_selected_configuration_from_list(self):
        tree = getattr(self, 'selected_config_list', None)
        if tree is None or not isinstance(tree, QTreeWidget):
            return
        selected_items = tree.selectedItems()
        if not selected_items:
            QMessageBox.information(
                self.parent,
                'No Selection',
                'Select one or more methods under a section to remove.\n'
                'Example: expand Feature selection and select Boruta only.',
            )
            return

        to_remove = []  # list of (section_key, method_key)
        for item in selected_items:
            try:
                payload = json.loads(item.data(0, Qt.UserRole) or '{}')
            except (json.JSONDecodeError, TypeError):
                payload = {}
            kind = payload.get('kind')
            if kind == 'method' and payload.get('removable', True):
                sk = payload.get('section_key') or ''
                mk = payload.get('method_key') or ''
                if sk and mk:
                    to_remove.append((sk, mk))
            elif kind == 'section' and payload.get('removable', True):
                # Section selected: let user pick which methods to remove (not forced all)
                entries = payload.get('entries') or []
                if not entries:
                    continue
                labels = payload.get('method_labels') or []
                picked = self._prompt_methods_to_remove(
                    item.text(0), entries, method_labels=labels,
                )
                for ent in picked:
                    sk = ent.get('section_key') or ''
                    mk = ent.get('method_key') or ''
                    if sk and mk:
                        to_remove.append((sk, mk))

        # De-duplicate while preserving order
        seen = set()
        unique = []
        for pair in to_remove:
            if pair not in seen:
                seen.add(pair)
                unique.append(pair)

        if not unique:
            QMessageBox.information(
                self.parent,
                'Cannot Remove',
                'No removable method was selected.\n'
                'Select an individual method under a section (e.g. IQR under Data cleaning), '
                'then click Remove.\n'
                'Removing Data cleaning resets it to None.',
            )
            return

        for section_key, method_key in unique:
            unselect_configuration(self.parent, section_key, method_key)
        self.refresh_selected_configuration_table()

    def _prompt_methods_to_remove(
        self,
        section_text: str,
        entries: list,
        method_labels: list = None,
    ) -> list:
        """Dialog when a whole section is selected: choose which methods to remove."""
        if len(entries) == 1:
            return list(entries)

        dialog = QDialog(self.parent)
        dialog.setWindowTitle('Remove methods')
        dialog.setModal(True)
        dialog.setMinimumWidth(420)
        layout = QVBoxLayout(dialog)
        section_name = section_text.rstrip(':').strip()
        hint = QLabel(
            f'Choose which methods to remove from {section_name}.'
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        checks = []
        labels = list(method_labels or [])
        for index, ent in enumerate(entries):
            label = labels[index] if index < len(labels) else ent.get('method_key', 'method')
            cb = QCheckBox(label)
            cb.setChecked(False)
            layout.addWidget(cb)
            checks.append((cb, ent))

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton('Cancel')
        cancel_btn.clicked.connect(dialog.reject)
        ok_btn = QPushButton('Remove selected')
        ok_btn.clicked.connect(dialog.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

        if dialog.exec_() != QDialog.Accepted:
            return []
        return [ent for cb, ent in checks if cb.isChecked()]

    def _clear_removable_configuration_rows(self):
        clear_removable_selections(self.parent)
        self.refresh_selected_configuration_table()

    def _candidate_rebuild_output_folders(self):
        """Return likely search output folders that may contain combo_results/."""
        from shared.search.combo_results_store import combo_results_count

        candidates = []
        seen = set()

        def _add(path):
            path = (path or '').strip()
            if not path or not os.path.isdir(path):
                return
            key = os.path.abspath(path)
            if key in seen:
                return
            seen.add(key)
            candidates.append(path)

        _add(getattr(self.parent, 'output_dir', None))
        _add(getattr(self.parent, '_last_completed_output_dir', None))
        base = ''
        if hasattr(self.parent, '_output_base_directory'):
            try:
                base = self.parent._output_base_directory() or ''
            except Exception:
                base = ''
        _add(base)
        if base and os.path.isdir(base):
            try:
                for name in os.listdir(base):
                    child = os.path.join(base, name)
                    if os.path.isdir(child) and combo_results_count(child) > 0:
                        _add(child)
            except OSError:
                pass
        return candidates

    def _resolve_rebuild_output_folder(self):
        """Pick a folder with combo_results/, or ask the user to browse."""
        from shared.search.combo_results_store import combo_results_count

        candidates = self._candidate_rebuild_output_folders()
        with_json = [p for p in candidates if combo_results_count(p) > 0]
        if with_json:
            # Prefer current run dir when it has JSON; else newest by mtime.
            current = (getattr(self.parent, 'output_dir', '') or '').strip()
            if current and os.path.abspath(current) in {
                os.path.abspath(p) for p in with_json
            }:
                return current
            with_json.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return with_json[0]

        start = candidates[0] if candidates else ''
        folder = QFileDialog.getExistingDirectory(
            self.parent,
            'Select search output folder (the folder that contains combo_results)',
            start,
        )
        if folder and os.path.isdir(folder):
            return folder
        return None

    def rebuild_results_from_combo_json(self):
        """Rebuild Final_Results.csv from durable combo_results/*.json files."""
        from shared.search.combo_results_store import (
            combo_results_count,
            rebuild_final_results_csv,
        )

        folder = self._resolve_rebuild_output_folder()
        if not folder:
            QMessageBox.information(
                self.parent,
                'Rebuild Results',
                'No output folder selected.\n\n'
                'Choose the search run folder that contains a combo_results directory.',
            )
            return

        n_json = combo_results_count(folder)
        if n_json <= 0:
            QMessageBox.warning(
                self.parent,
                'Rebuild Results',
                'No combo_results/*.json files were found in:\n'
                f'{folder}\n\n'
                'Open the dated run folder from a previous search '
                '(the folder that contains combo_results).',
            )
            return

        postprocess_fn = None
        if getattr(self.parent, 'current_mode', None) == 'clustering':
            postprocess_fn = clustering_rebuild_postprocess()

        try:
            csv_path = rebuild_final_results_csv(folder, postprocess=postprocess_fn)
        except Exception as exc:
            QMessageBox.critical(
                self.parent,
                'Rebuild Results',
                f'Could not rebuild Final_Results.csv:\n{exc}',
            )
            return

        if not csv_path or not os.path.isfile(csv_path):
            QMessageBox.warning(
                self.parent,
                'Rebuild Results',
                'Rebuild finished but Final_Results.csv was not created.',
            )
            return

        self.parent.output_dir = folder
        self.parent.results_file_path = csv_path
        if hasattr(self.parent, '_sync_output_base_dir_display'):
            try:
                # Keep the parent base path display; do not overwrite with run subfolder.
                pass
            except Exception:
                pass

        # For Clustering: write clustering_config.json if it does not already exist,
        # so that Visualization can load the rebuilt results.
        if getattr(self.parent, 'current_mode', None) == 'clustering':
            import json as _json
            _config_path = os.path.join(folder, 'clustering_config.json')
            if not os.path.isfile(_config_path):
                try:
                    import pandas as _pd
                    _df = _pd.read_csv(csv_path)
                    _config = {
                        'mode': 'clustering',
                        'search_method': 'partial',
                        'n_combinations': len(_df),
                    }
                    with open(_config_path, 'w', encoding='utf-8') as _fh:
                        _json.dump(_config, _fh, indent=2)
                    print(f'[CLUSTERING] Wrote clustering_config.json to {folder}')
                except Exception as _exc:
                    print(f'[CLUSTERING] Could not write clustering_config.json: {_exc}')

        try:
            if hasattr(self.parent, 'display_pipeline_combinations'):
                self.parent.display_pipeline_combinations()
            elif hasattr(self.parent, 'results_gui'):
                self.parent.results_gui.display_pipeline_combinations()
        except Exception as exc:
            print(f'[COMBO RESULTS] Results UI refresh failed: {exc}')

        if hasattr(self.parent, 'visualization_gui'):
            viz = self.parent.visualization_gui
            if hasattr(viz, '_refresh_classification_curve_viz_combos'):
                try:
                    viz._refresh_classification_curve_viz_combos()
                except Exception as exc:
                    print(f'[COMBO RESULTS] Classification curve combo refresh failed: {exc}')

        QMessageBox.information(
            self.parent,
            'Rebuild Results',
            f'Rebuilt Final_Results.csv from {n_json} combo JSON file(s).\n\n'
            f'{csv_path}',
        )

    def show_procedure_report_dialog(self):
        """Preview the current procedure configuration and export TXT / Word."""
        try:
            data = collect_procedure_report_data(self.parent)
            report_text = format_procedure_report_text(data)
        except Exception as exc:
            QMessageBox.critical(
                self.parent,
                'Procedure Report',
                f'Could not build the procedure report:\n{exc}',
            )
            return

        dialog = QDialog(self.parent)
        dialog.setWindowTitle('Procedure Report')
        dialog.setModal(True)
        dialog.resize(720, 640)
        dialog.setMinimumSize(560, 420)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(10)

        hint = QLabel(
            'Preview of the current pipeline configuration. '
            'Save as TXT or Word when ready.'
        )
        hint.setWordWrap(True)
        hint.setStyleSheet('color: #555; font-size: 12px;')
        layout.addWidget(hint)

        preview = QPlainTextEdit()
        preview.setReadOnly(True)
        preview.setPlainText(report_text)
        preview.setFont(QFont('Consolas', 10))
        layout.addWidget(preview, 1)

        button_row = QHBoxLayout()
        button_row.addStretch()

        def _default_path(extension: str) -> str:
            directory = default_procedure_report_directory(self.parent)
            basename = default_procedure_report_basename(data)
            return os.path.join(directory, f'{basename}.{extension}')

        def _save_txt():
            path, _ = QFileDialog.getSaveFileName(
                dialog,
                'Save Procedure Report (TXT)',
                _default_path('txt'),
                'Text Files (*.txt);;All Files (*)',
            )
            if not path:
                return
            if not path.lower().endswith('.txt'):
                path += '.txt'
            try:
                save_procedure_report_txt(path, report_text)
            except Exception as exc:
                QMessageBox.critical(dialog, 'Save Failed', str(exc))
                return
            QMessageBox.information(dialog, 'Saved', f'Report saved to:\n{path}')

        def _save_docx():
            path, _ = QFileDialog.getSaveFileName(
                dialog,
                'Save Procedure Report (Word)',
                _default_path('docx'),
                'Word Documents (*.docx);;All Files (*)',
            )
            if not path:
                return
            if not path.lower().endswith('.docx'):
                path += '.docx'
            try:
                save_procedure_report_docx(path, data, text=report_text)
            except Exception as exc:
                QMessageBox.critical(dialog, 'Save Failed', str(exc))
                return
            QMessageBox.information(dialog, 'Saved', f'Report saved to:\n{path}')

        save_txt_btn = QPushButton('Save as TXT…')
        save_txt_btn.setFixedHeight(36)
        save_txt_btn.clicked.connect(_save_txt)
        button_row.addWidget(save_txt_btn)

        save_docx_btn = QPushButton('Save as Word…')
        save_docx_btn.setFixedHeight(36)
        save_docx_btn.clicked.connect(_save_docx)
        button_row.addWidget(save_docx_btn)

        close_btn = QPushButton('Close')
        close_btn.setFixedHeight(36)
        close_btn.clicked.connect(dialog.accept)
        button_row.addWidget(close_btn)

        layout.addLayout(button_row)
        dialog.exec_()

    def _update_search_algorithm_choice(self):
        """Update search algorithm choice"""
        if self.grid_radio.isChecked():
            self.search_algorithm_choice = SEARCH_METHOD_GRID
            self.parent.search_algorithm_choice = SEARCH_METHOD_GRID
        else:
            self.search_algorithm_choice = SEARCH_METHOD_RANDOM
            self.parent.search_algorithm_choice = SEARCH_METHOD_RANDOM
        self._sync_random_search_n_iter_enabled()
        self.refresh_selected_configuration_table()

    def _sync_random_search_n_iter_enabled(self) -> None:
        """Enable Random Search iterations only when Random Search is selected."""
        spin = getattr(self, 'random_search_n_iter_spin', None)
        if spin is None:
            return
        if bool(getattr(self.parent, '_procedure_running', False)):
            # Parent panels are frozen; avoid flipping child enabled flags mid-run.
            return
        use_random = bool(
            getattr(self, 'random_radio', None) is not None and self.random_radio.isChecked()
        )
        spin.setEnabled(use_random)
        widget = getattr(self, 'random_search_n_iter_widget', None)
        if widget is not None:
            widget.setEnabled(use_random)

    def _on_random_search_n_iter_changed(self, value: int = 0) -> None:
        n_iter = coerce_random_search_n_iter(
            value if value else (
                self.random_search_n_iter_spin.value()
                if getattr(self, 'random_search_n_iter_spin', None) is not None
                else DEFAULT_RANDOM_SEARCH_N_ITER
            )
        )
        self.random_search_n_iter = n_iter
        self.parent.random_search_n_iter = n_iter
        self.refresh_selected_configuration_table()

    def get_random_search_n_iter(self) -> int:
        if getattr(self, 'random_search_n_iter_spin', None) is not None:
            return coerce_random_search_n_iter(self.random_search_n_iter_spin.value())
        return coerce_random_search_n_iter(
            getattr(self, 'random_search_n_iter', None)
            or getattr(self.parent, 'random_search_n_iter', None)
        )

    def set_random_search_n_iter(self, value: Any) -> None:
        n_iter = coerce_random_search_n_iter(value)
        self.random_search_n_iter = n_iter
        self.parent.random_search_n_iter = n_iter
        spin = getattr(self, 'random_search_n_iter_spin', None)
        if spin is not None:
            spin.blockSignals(True)
            spin.setValue(n_iter)
            spin.blockSignals(False)
        self._sync_random_search_n_iter_enabled()

    def show_random_search_n_iter_info(self):
        """Explain the Random Search iterations control (mode-aware)."""
        mode = getattr(self.parent, 'current_mode', 'classification')
        mode_label = _TASK_MODE_LABELS.get(mode, mode.title())
        combo_product = (
            'imputation × scaling × feature selection × dimensionality reduction × model'
            if mode in ('clustering', 'regression', 'classification')
            else 'imputation × scaling × feature selection × model'
        )
        description = f"""Iterations (Random Search) — {mode_label}

Sets how many random hyperparameter combinations RandomizedSearchCV tries
for each pipeline combination ({combo_product}).

Default: {DEFAULT_RANDOM_SEARCH_N_ITER} (sklearn RandomizedSearchCV default).
Range: {MIN_RANDOM_SEARCH_N_ITER}–{MAX_RANDOM_SEARCH_N_ITER}.

Notes:
- Used only when Random Search is selected (disabled for Grid Search).
- Does not change which models or preprocessing methods you selected.
"""
        if mode == 'classification':
            description += """
- Classification Random Search uses continuous/integer distributions; Iterations
  is the draw count and is not capped by a discrete grid size.
- Search Budget sets this Iterations count directly (Fast/Balanced/Thorough =
  10/100/1000 draws); it does not narrow or widen distribution bounds.
"""
        elif mode == 'regression':
            description += """
- Regression Random Search uses continuous/integer distributions; Iterations
  is the draw count and is not capped by a discrete grid size when distributions
  are used (list-only models such as Linear/Stacking are still capped by grid size).
- Search Budget sets this Iterations count directly (Fast/Balanced/Thorough =
  10/100/1000 draws); it does not narrow or widen distribution bounds.
"""
        elif mode == 'clustering':
            description += """
- Automatically capped by the number of points in that model's search grid.

Clustering note:
- Clustering has no CV fold row; Iterations only control Random Search draws.
- Search Budget sets this Iterations count directly (Fast/Balanced/Thorough =
  10/100/1000 draws) and separately scales each clustering model's grid.
"""
        elif mode == 'survival':
            description += """
- Survival Random Search uses continuous/integer distributions; Iterations
  is the draw count and is not capped by a discrete grid size when distributions
  are used.
- Search Budget sets this Iterations count directly (Fast/Balanced/Thorough =
  10/100/1000 draws); it does not narrow or widen Random Search distribution
  bounds. Grid Search still uses cohort-adaptive discrete lists.
- Separate from Bootstrap CIs Iterations on the CV row.
"""
        else:
            description += """
- Automatically capped by the number of points in that model's search grid.

Search Budget sets this Iterations count directly (Fast/Balanced/Thorough =
10/100/1000 draws), scales hyperparameter grid richness, and suggests CV folds.
"""
        self._show_plain_info_dialog('Iterations', description, 560, 380)

    def show_bootstrap_ci_info(self):
        """Explain bootstrap metric confidence intervals."""
        description = """Bootstrap metric CIs (Classification, Regression, Survival)

When Enabled, QuadML computes 95% percentile bootstrap confidence intervals for
reported scalar metrics after search (for example Accuracy or R\u00b2; Survival:
Harrell/Uno C-index, time-dependent AUC, IBS, and calibration summaries).
Curve arrays, confusion matrices, and heatmaps are not intervalled.

How it works:
- Resamples the evaluation set with replacement
- Does not refit models for each bootstrap draw
- Does not retune the classification decision threshold
- Iterations = number of bootstrap resamples (any integer >= 1)
- Larger Iterations give stabler CIs but take longer

Splits:
- Classification and Regression: Train, Test, and External (when present)
- Survival: Test and External by default

Notes:
- This Iterations spin is only for bootstrap CIs \u2014 it is not Random Search
  Iterations (beside Random Search on the method row).
- Hidden in Clustering.
"""
        self._show_plain_info_dialog('Bootstrap CIs', description, 560, 440)

    def _show_plain_info_dialog(self, title: str, description: str, width: int = 560, height: int = 420):
        """Shared non-modal plain-text info dialog used by Search Algorithm help buttons."""
        dialog = QDialog(self.parent)
        dialog.setWindowTitle(title)
        dialog.setModal(False)
        dialog.setFixedSize(width, height)
        layout = QVBoxLayout(dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setPlainText(description)
        text_display.setObjectName('InfoDialogText')
        layout.addWidget(text_display)
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        ok_button = QPushButton('OK')
        ok_button.clicked.connect(dialog.accept)
        button_layout.addWidget(ok_button)
        layout.addLayout(button_layout)
        dialog.show()

    def _on_search_budget_profile_changed(self, text: str = ''):
        """Apply Fast / Balanced / Thorough: store profile and suggest CV fold count."""
        profile = normalize_search_budget_profile(
            text or (
                self.search_budget_combo.currentText()
                if getattr(self, 'search_budget_combo', None) is not None
                else DEFAULT_SEARCH_BUDGET_PROFILE
            )
        )
        self.search_budget_profile = profile
        self.parent.search_budget_profile = profile
        mode = getattr(self.parent, 'current_mode', 'classification')
        # Clustering has no CV UI; Survival / Class / Reg get suggested fold counts.
        if mode != 'clustering' and getattr(self, 'cv_splits_spin', None) is not None:
            self.cv_splits_spin.setValue(recommended_cv_splits_for_search_budget(profile))
        # All modes with Random Search: budget sets Iterations (10/100/1000).
        # Survival Random Search uses fixed distributions; Grid keeps adaptive lists.
        if getattr(self, 'random_search_n_iter_spin', None) is not None:
            self.random_search_n_iter_spin.setValue(
                recommended_random_search_n_iter_for_budget(profile)
            )
        self._refresh_survival_cv_policy_hint()
        self.refresh_selected_configuration_table()

    def _estimate_loaded_survival_event_counts(self):
        """Return (n_events, n_subjects) from parent File Selection data when available."""
        parent = self.parent
        df = getattr(parent, 'df', None)
        if df is None or getattr(df, 'empty', True):
            return None, None
        if not hasattr(parent, 'get_survival_column_roles'):
            return None, None
        try:
            import numpy as np
            import pandas as pd
            roles = parent.get_survival_column_roles()
            event_col = roles.event_column
            if not event_col or event_col not in df.columns:
                return None, None
            # Prefer prepared binary coding when available via parent helpers.
            series = df[event_col]
            pos = int(getattr(roles, 'event_positive', 1) or 1)
            numeric = pd.to_numeric(series, errors='coerce')
            if numeric.notna().sum() >= max(1, int(0.5 * len(series))):
                observed = (numeric == pos).astype(int)
            else:
                # Fallback: treat non-null as subjects; cannot count events reliably.
                return None, int(len(series))
            mask = numeric.notna()
            n_subjects = int(mask.sum())
            n_events = int(observed[mask].sum())
            return n_events, n_subjects
        except Exception:
            return None, None

    def _refresh_survival_cv_policy_hint(self):
        """Show Stratified K Fold tip when events are scarce (Survival only)."""
        label = getattr(self, 'cv_policy_hint_label', None)
        if label is None:
            return
        if getattr(self.parent, 'current_mode', None) != 'survival':
            label.clear()
            label.setVisible(False)
            return
        try:
            from survival_config import (
                format_stratified_kfold_recommendation,
                should_recommend_stratified_kfold,
            )
        except ImportError:
            try:
                import sys
                import os
                sa = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    'survival_analysis',
                )
                if sa not in sys.path:
                    sys.path.insert(0, sa)
                from survival_config import (
                    format_stratified_kfold_recommendation,
                    should_recommend_stratified_kfold,
                )
            except Exception:
                label.clear()
                label.setVisible(False)
                return
        n_events, n_subjects = self._estimate_loaded_survival_event_counts()
        cv_method = (
            self.cv_method_combo.currentText()
            if getattr(self, 'cv_method_combo', None) is not None
            else CV_METHOD_SHUFFLE_SPLIT
        )
        cv_splits = (
            self.cv_splits_spin.value()
            if getattr(self, 'cv_splits_spin', None) is not None
            else 5
        )
        if should_recommend_stratified_kfold(
            n_events,
            n_subjects,
            cv_method=cv_method,
            cv_splits=cv_splits,
        ):
            label.setText(format_stratified_kfold_recommendation(n_events, n_subjects))
            label.setVisible(True)
            return
        label.clear()
        label.setVisible(False)

    def get_search_budget_profile(self) -> str:
        if getattr(self, 'search_budget_combo', None) is not None:
            return normalize_search_budget_profile(self.search_budget_combo.currentText())
        return normalize_search_budget_profile(
            getattr(self, 'search_budget_profile', None)
            or getattr(self.parent, 'search_budget_profile', None)
        )

    def set_search_budget_profile(self, profile: str, *, apply_cv_splits: bool = False):
        """Restore profile; optionally apply recommended CV folds."""
        normalized = normalize_search_budget_profile(profile)
        self.search_budget_profile = normalized
        self.parent.search_budget_profile = normalized
        combo = getattr(self, 'search_budget_combo', None)
        if combo is not None:
            combo.blockSignals(True)
            if combo.findText(normalized) >= 0:
                combo.setCurrentText(normalized)
            combo.blockSignals(False)
        if apply_cv_splits and getattr(self, 'cv_splits_spin', None) is not None:
            mode = getattr(self.parent, 'current_mode', 'classification')
            if mode != 'clustering':
                self.cv_splits_spin.setValue(recommended_cv_splits_for_search_budget(normalized))

    def show_search_budget_info(self):
        """Explain Fast / Balanced / Thorough for the current task mode only."""
        mode = getattr(self.parent, 'current_mode', 'classification')
        mode_label = _TASK_MODE_LABELS.get(mode, mode.title())

        if mode == 'clustering':
            description = f"""Search Budget — {mode_label}

Controls hyperparameter grid richness for each clustering pipeline
(imputation × scaling × feature selection × dimensionality reduction × clustering model).

Clustering has no cross-validation row; Search Budget does not change CV folds.

Fast:
- Leaner hyperparameter grids (fewer values per parameter)
- Prefer Random Search for a quicker screen of the same space

Balanced (default):
- Curated baseline clustering grids used by QuadML today

Thorough:
- Richer numeric grids (extra midpoints between adjacent values)
- Grid Search tries every combo — can be slower on larger grids

Notes:
- Does not change which imputation, scaling, feature-selection, or models
  you selected.
- Random Search Iterations are set directly by this Search Budget
  (Fast/Balanced/Thorough = 10/100/1000 draws).
"""
        elif mode == 'survival':
            description = f"""Search Budget — {mode_label}

Controls Survival Grid Search hyperparameter richness for each pipeline
combination, suggests a CV fold count, and sets Random Search Iterations.

Fast:
- Leaner Grid Search grids for expensive models (e.g. RSF / EST / SGBM / DeepSurv)
- Suggests 3 CV folds
- Random Search Iterations = 10

Balanced (default):
- Cohort-adaptive lean Grid Search grids
- Suggests 5 CV folds
- Random Search Iterations = 100

Thorough:
- Richer Grid Search model-specific hyperparameter corners
- Suggests 10 CV folds
- Random Search Iterations = 1000

Notes:
- Random Search uses fixed scipy distributions; Search Budget does not
  widen or narrow those bounds — only the Iterations draw count.
- Adaptive Search Profile on each Survival model shows Grid ranges for the
  current cohort/budget and Random distribution summaries when Random is selected.
- Bootstrap CIs Iterations on the CV row are separate from Random Search Iterations.
- Does not change which imputation, scaling, feature-selection, or models
  you selected.
"""
        elif mode == 'regression':
            description = f"""Search Budget — {mode_label}

Controls hyperparameter grid richness for each regression pipeline, and
suggests a CV fold count.

Fast:
- Leaner Grid Search hyperparameter grids (fewer values per parameter)
- Suggests 3 CV folds
- Prefer Random Search for large spaces

Balanced (default):
- Curated baseline regressor grids used by QuadML today
- Suggests 5 CV folds

Thorough:
- Richer Grid Search numeric grids (extra midpoints between adjacent values)
- Suggests 10 CV folds
- Prefer Random Search for large grids; Grid Search tries every combo

Notes:
- Does not change which imputation, scaling, feature-selection, or models
  you selected.
- Applies to Grid Search grids only. Random Search uses fixed distributions
  at every budget and instead gets its Iterations count set directly by this
  Search Budget (Fast/Balanced/Thorough = 10/100/1000 draws).
"""
        else:
            # classification (default)
            description = f"""Search Budget — {mode_label}

Controls hyperparameter grid richness for each classification pipeline, and
suggests a CV fold count.

Fast:
- Leaner hyperparameter grids (fewer values per parameter)
- Suggests 3 CV folds
- Prefer Random Search for large spaces

Balanced (default):
- Curated baseline classifier grids used by QuadML today
- Suggests 5 CV folds

Thorough:
- Richer numeric grids (extra midpoints between adjacent values)
- Suggests 10 CV folds
- Prefer Random Search for large grids; Grid Search tries every combo

Notes:
- Does not change which imputation, scaling, feature-selection, or models
  you selected.
- Class Imbalance Handling / Balance Strategy are separate controls.
- Applies to Grid Search grids only. Random Search uses fixed distributions
  at every budget and instead gets its Iterations count set directly by this
  Search Budget (Fast/Balanced/Thorough = 10/100/1000 draws).
"""
        self._show_plain_info_dialog('Search Budget', description, 560, 460)

    def show_parameter_tuning_method_info(self, method):
        """Show information about the parameter tuning method"""
        method = normalize_search_method(method)
        description = self.get_parameter_tuning_method_description(method)
        link = self.get_parameter_tuning_method_link(method)
        
        # Create custom dialog
        dialog = QDialog(self.parent)
        dialog.setWindowTitle(f"Parameter Tuning Method: {method}")
        dialog.setModal(False)
        dialog.setFixedSize(600, 500)
        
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
{method}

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
    
    def get_parameter_tuning_method_description(self, method):
        """Get description for parameter tuning method (mode-aware)."""
        method = normalize_search_method(method)
        mode = getattr(self.parent, 'current_mode', 'classification')
        mode_label = _TASK_MODE_LABELS.get(mode, mode.title())

        if method == SEARCH_METHOD_GRID:
            common = f"""Grid Search — {mode_label}

Grid Search is an exhaustive hyperparameter tuning method that systematically
searches through all listed combinations of hyperparameters.

Key Points:
- Tests all combinations in the model's search grid
- Guarantees finding the best listed combination
- Uses cross-validation to evaluate each combination (except Clustering)
- Computationally expensive but thorough
"""
            if mode == 'clustering':
                return common + """
Clustering notes:
- Grids are curated large-but-safe spaces (e.g. DBSCAN ~8, K-Means/Spectral ~18, GMM ~36)
- Prefer Random Search when you want a faster screen of the same space
- K/components ranges include typical defaults (e.g. K-Means n_clusters=8)
"""
            if mode == 'survival':
                return common + """
Survival notes:
- Search Budget (Fast / Balanced / Thorough) scales grid richness and suggests CV folds
- Prefer Random Search for large ML model grids (RSF / EST / SGBM / DeepSurv)
- Adaptive Search Profile on each model shows the grid for the current cohort
"""
            if mode == 'regression':
                return common + """
Regression notes:
- Grids are curated large-but-safe spaces centered on sklearn defaults
- Prefer Random Search when you want a faster screen of the same space
- RandomForestRegressor includes max_features 1.0 / sqrt / log2; boosters keep
  shallow depths near library defaults
"""
            return common + """
Classification notes:
- Grids are curated large-but-safe spaces centered on sklearn defaults
- Prefer Random Search when you want a faster screen of the same space
- Class Imbalance Handling can change scoring / class_weight search separately
"""

        if method == SEARCH_METHOD_RANDOM:
            if mode in ('classification', 'regression'):
                common = f"""Random Search — {mode_label}

Random Search samples hyperparameter combinations from scipy distributions
and categorical lists (RandomizedSearchCV).

Key Points:
- More efficient than Grid Search for larger spaces
- Draw count is set by Iterations (beside Random Search)
- Continuous/integer knobs use log-uniform / uniform / randint
- Uses a fixed random_state so re-runs draw the same candidates
"""
            else:
                common = f"""Random Search — {mode_label}

Random Search samples random hyperparameter combinations from the model's
search grid (RandomizedSearchCV).

Key Points:
- More efficient than Grid Search for larger spaces
- Draw count is set by Iterations (beside Random Search)
- Draws are capped by the size of that model's grid
- Uses a fixed random_state so re-runs draw the same candidates
"""
            if mode == 'clustering':
                return common + """
Clustering notes:
- Uses the same curated grids as Grid Search
- Default Iterations = 10 (or fewer when the grid is smaller)
- No CV fold row — scoring uses full-data silhouette-style evaluation
- Search Budget scales grid richness separately from Iterations
"""
            if mode == 'survival':
                return common + """
Survival notes:
- Iterations set the Random Search draw count (UI control)
- Search Budget scales grid richness and suggested CV folds
- Prefer Random Search for large ML grids; DeepSurv may show minor
  GPU/CPU numeric variation across runs
"""
            if mode == 'regression':
                return common + """
Regression notes:
- Random Search samples scipy distributions (log-uniform / uniform / randint)
  with categorical hyperparameters kept as lists
- Default Iterations follow Search Budget (10/100/1000); not capped by
  discrete grid size when distributions are used
- Search Budget does not change distribution bounds
"""
            return common + """
Classification notes:
- Random Search samples scipy distributions (log-uniform / uniform / randint)
  with categorical hyperparameters kept as lists
- Default Iterations follow Search Budget (10/100/1000); not capped by
  discrete grid size
- Search Budget does not change distribution bounds
- Class Imbalance Handling can change scoring / class_weight search separately
"""

        return f'No detailed information available for {method}'

    def show_imbalance_handling_info(self):
        """Explain Auto / On / Off imbalance handling for classification search."""
        description = """Class Imbalance Handling — Classification

Auto (recommended):
- Activates when the training label column is imbalanced (minority class < 25% or ratio >= 3:1).
- Switches cross-validation to Stratified K Fold when you use Shuffle Split or K-Fold.
- Optimizes hyperparameters with F1 (binary) or F1 macro (multi-class).
- Searches class_weight = balanced for supported classifiers.

On:
- Always applies the imbalance settings above, even when classes look balanced.

Off:
- Uses your selected CV method and accuracy-based search (previous default behaviour).

Class Balance Strategy:
- None: no resampling.
- SMOTE: apply Synthetic Minority Over-sampling Technique inside CV folds
  (classification only).

This section is shown only for Classification.
"""
        self._show_plain_info_dialog('Class Imbalance Handling', description, 560, 440)
    
    def get_parameter_tuning_method_link(self, method):
        """Get external link for parameter tuning method"""
        method = normalize_search_method(method)
        links = {
            SEARCH_METHOD_GRID: 'https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html',
            SEARCH_METHOD_RANDOM: 'https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html'
        }
        return links.get(method, 'https://scikit-learn.org/stable/modules/grid_search.html')
    
    def show_cv_info(self):
        """Show information about cross-validation splits (mode-aware)."""
        mode = getattr(self.parent, 'current_mode', 'classification')
        mode_label = _TASK_MODE_LABELS.get(mode, mode.title())
        description = f"""CV Splits — {mode_label}

Cross-validation splits determine how many times the data is divided for
model evaluation during hyperparameter tuning.

Key Points:
- Higher splits = more robust evaluation but longer training time
- Lower splits = faster training but potentially less reliable evaluation
- Common values: 3–10
- Each split uses different train/validation combinations

Recommendations:
- Start with the Search Budget suggestion (Fast 3 / Balanced 4 / Thorough 5)
- Use 3–5 splits for quick experiments
- Use ~10 splits for final model selection when compute allows
"""
        if mode == 'survival':
            description += """
Survival note:
- Prefer Stratified K Fold when events are scarce (few events / low event rate).
- Search Budget changes the suggested fold count; you can still override it.
"""
        elif mode == 'classification':
            description += """
Classification note:
- With Class Imbalance Handling Auto/On, Shuffle Split / K-Fold may be
  switched to Stratified K Fold during search.
"""
        elif mode == 'regression':
            description += """
Regression note:
- Stratified K Fold is not used (no class labels to stratify on).
"""
        self._show_plain_info_dialog('CV Splits', description, 560, 420)
    
    def show_cv_method_info(self):
        """Show information about different CV methods"""
        method = self.cv_method_combo.currentText()
        description = self.get_cv_method_description(method)
        
        # Create custom dialog
        dialog = QDialog(self.parent)
        dialog.setWindowTitle(f"CV Method: {method}")
        dialog.setModal(False)
        dialog.setFixedSize(600, 500)
        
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
        
        text_display.setPlainText(description)
        layout.addWidget(text_display)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: #fd79a8;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e84393;
            }
        """)
        close_btn.clicked.connect(dialog.accept)
        
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(close_btn)
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
        dialog.show()
    
    def get_cv_method_description(self, method):
        """Get detailed description for CV method (mode-aware for Survival)."""
        method = normalize_cv_method(method)
        mode = getattr(self.parent, 'current_mode', 'classification')
        if mode == 'survival':
            return self._get_survival_cv_method_description(method)

        descriptions = {
            CV_METHOD_SHUFFLE_SPLIT: """Shuffle Split Cross-Validation

Description:
Shuffle Split randomly splits the data into train/validation sets multiple times. Each split is independent and samples may overlap across iterations.

Key Features:
- Independent random splits
- Flexible train/validation size ratios
- Good for large datasets
- Overlapping samples across iterations are possible

Parameters:
- n_splits: Number of re-shuffling and splitting iterations
- test_size: Proportion of data used for validation in each split
- random_state: Controls randomness for reproducibility

Advantages:
- Flexible and fast
- Good for large datasets
- Easy to control train/validation ratios

Disadvantages:
- May reuse the same samples across different iterations
- Less systematic than K-Fold
- Can be less stable on small datasets

Best For:
- Large datasets
- Quick experiments
- When random sampling is preferred""",

            CV_METHOD_K_FOLD: """K-Fold Cross-Validation

Description:
K-Fold divides the data into k equal-sized folds. The model is trained on k-1 folds and validated on the remaining fold. This process is repeated k times so each sample is used once for validation.

Key Features:
- Non-overlapping folds
- Each sample used exactly once for validation
- Systematic evaluation
- Does not preserve class balance within folds

Parameters:
- n_splits: Number of folds (k)
- shuffle: Whether to shuffle before splitting
- random_state: Controls randomness if shuffle=True

Advantages:
- No overlapping validation sets
- Systematic evaluation
- Deterministic when seeded

Disadvantages:
- Less flexible than Shuffle Split
- Can produce uneven class rates across folds on imbalanced data

Best For:
- Balanced datasets
- Systematic evaluation
- Small to medium datasets

Note:
For class-balanced folds, prefer Stratified K Fold.""",

            CV_METHOD_STRATIFIED_K_FOLD: """Stratified K Fold Cross-Validation

Description:
Stratified K Fold is like K-Fold but keeps a similar class distribution in every fold. This is important for imbalanced classification problems.

Key Features:
- Maintains class distribution in each fold
- Non-overlapping folds
- Each sample used exactly once for validation
- Handles imbalanced classes well

Parameters:
- n_splits: Number of folds (k)
- shuffle: Whether to shuffle before splitting
- random_state: Controls randomness if shuffle=True

Advantages:
- Preserves class distribution
- Excellent for imbalanced datasets
- Systematic evaluation

Disadvantages:
- Needs enough samples per class for the chosen k
- Less flexible than Shuffle Split

Best For:
- Imbalanced classification datasets
- When class distribution in every fold matters""",

            CV_METHOD_STRATIFIED_SHUFFLE_SPLIT: """Stratified Shuffle Split Cross-Validation

Description:
Stratified Shuffle Split randomly splits the data into train/validation sets multiple times, keeping the class distribution of the whole training set in every split.

Key Features:
- Independent random splits
- Class distribution preserved in each validation set
- Overlapping samples across iterations are possible

Parameters:
- n_splits: Number of re-shuffling and splitting iterations
- test_size: Proportion of data used for validation in each split (20%)
- random_state: Controls randomness for reproducibility

Advantages:
- Flexible and fast
- Every class is represented in each validation set

Disadvantages:
- May reuse the same samples across different iterations
- Less systematic than Stratified K Fold

Best For:
- Large datasets
- Quick experiments""",

            CV_METHOD_LEAVE_ONE_OUT: """Leave One Out Cross-Validation

Description:
Leave One Out uses each sample as a validation set exactly once. For n samples it creates n folds, each with n-1 training samples and 1 validation sample.

Key Features:
- Each sample used exactly once for validation
- Maximum use of available data
- Deterministic results

Parameters:
- No fold count needed (determined by sample size)

Advantages:
- Maximum data utilization
- Thorough evaluation on tiny datasets

Disadvantages:
- Very slow for large datasets
- High computational cost
- Validation metrics on a single sample can be unstable

Best For:
- Very small datasets
- When computational time is not a concern
- Research settings that need exhaustive leave-one-out estimates"""
        }
        text = descriptions.get(method, f"No detailed information available for {method}")
        if mode == 'classification':
            text += CLASSIFICATION_CV_NOTE
        return text

    def _get_survival_cv_method_description(self, method):
        """Survival-specific CV help: event/censor stratification and search scoring."""
        descriptions = {
            CV_METHOD_SHUFFLE_SPLIT: """Shuffle Split Cross-Validation (Survival)

Description:
Shuffle Split draws independent random train/validation partitions for hyperparameter search (scored with Harrell C-index).
In Survival Analysis, QuadML uses event-stratified Shuffle Split when there are enough events and censors, so each draw keeps a similar event rate. If stratification is not possible, a plain Shuffle Split is used.

Key Features:
- Independent random splits (samples may overlap across iterations)
- Default CV method for Survival
- Event/censor balance preserved when possible
- Flexible number of iterations (CV splits)

Parameters:
- n_splits: Number of shuffle iterations
- Validation fraction: about 20% per split
- random_state: Fixed for reproducibility of the splits

Advantages:
- Fast and flexible
- Good default for survival hyperparameter search
- Event-aware when counts allow

Disadvantages:
- Less systematic than K-Fold (possible reuse across iterations)
- Can be less stable on very small cohorts

Best For:
- Typical survival searches (default)
- Medium to large cohorts
- When you want random event-balanced draws

Tip:
- If events are scarce (few events or low event rate), prefer Stratified K Fold for more stable hyperparameter selection. Search Budget Fast suggests fewer CV folds (3).""",

            CV_METHOD_STRATIFIED_SHUFFLE_SPLIT: """Stratified Shuffle Split Cross-Validation (Survival)

Description:
Stratified Shuffle Split draws independent random train/validation partitions for hyperparameter search (scored with Harrell C-index), keeping a similar event vs censor mix in every draw.
If there are too few events or censors to stratify, a plain Shuffle Split is used.

Key Features:
- Independent random splits (samples may overlap across iterations)
- Event/censor balance preserved in each split
- Flexible number of iterations (CV splits)

Parameters:
- n_splits: Number of shuffle iterations
- Validation fraction: about 20% per split
- random_state: Fixed for reproducibility of the splits

Advantages:
- Fast and flexible
- Event-aware validation sets

Disadvantages:
- Less systematic than Stratified K Fold (subjects can be validated several times or never)
- Can be less stable on very small cohorts

Best For:
- Medium to large cohorts
- Quick searches with many random event-balanced draws""",

            CV_METHOD_K_FOLD: """K-Fold Cross-Validation (Survival)

Description:
K-Fold divides the training cohort into k folds. Each fold is used once for validation while the model is trained on the remaining folds. Scoring uses Harrell C-index.
In Survival Analysis, plain K-Fold does not stratify on the event/censor indicator. Fold event rates may differ.

Key Features:
- Non-overlapping folds
- Each subject used exactly once for validation
- No automatic event stratification

Parameters:
- n_splits: Number of folds (k)
- shuffle: Enabled with a fixed random_state

Advantages:
- Systematic coverage of the training cohort
- Lower overlap than Shuffle Split

Disadvantages:
- Event imbalance across folds can make CV Harrell noisy
- Fold event counts may fall below recommended thresholds on small cohorts

Best For:
- Larger cohorts with many events
- When you explicitly want unstratified folds

Tip:
- Prefer Stratified K Fold when event balance matters. QuadML warns when a fold has fewer than 5 observed events.""",

            CV_METHOD_STRATIFIED_K_FOLD: """Stratified K Fold Cross-Validation (Survival)

Description:
Stratified K Fold is like K-Fold but keeps a similar event vs censor mix in every fold.
QuadML stratifies on the binary event indicator (observed vs censored), then scores with Harrell C-index.

Key Features:
- Non-overlapping folds with event-aware balance
- More stable CV selection when events are scarce
- Falls back to plain K-Fold if stratification is impossible

Parameters:
- n_splits: Number of folds (k)
- shuffle: Enabled with a fixed random_state

Advantages:
- Better fold event balance than plain K-Fold / unstratified Shuffle Split
- Recommended when events are few or event rate is low

Disadvantages:
- Requires enough events and censors per fold to stratify
- Slightly more rigid than Shuffle Split

Best For:
- Small / low-event cohorts
- Stable hyperparameter selection under censoring

Tip:
- You still choose the CV method; QuadML only recommends Stratified K Fold when events look scarce.
- Search Budget Fast suggests 3 folds; Balanced 5; Thorough 10.""",
        }
        return descriptions.get(method, f"No detailed information available for {method}")

