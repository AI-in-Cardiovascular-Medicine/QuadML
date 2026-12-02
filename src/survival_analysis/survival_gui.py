# -*- coding: utf-8 -*-
"""
Survival model selection widget.

Mirrors regression.regressors_gui: scrollable two-column checkboxes, info dialogs,
checkbox-driven survival_configs on the parent MLPipelineGUI.
"""
import os
import sys
import pandas as pd

# This file lives inside 'survival_analysis/'; ensure sibling modules import.
_SA_DIR = os.path.dirname(os.path.abspath(__file__))
if _SA_DIR not in sys.path:
    sys.path.insert(0, _SA_DIR)

from survival_models import SurvivalModels
from survival_models import count_param_grid_combinations
from shared.results.abbreviations import format_gui_method_label

try:
    from survival_config import (
        COX_AFT_MODEL_NAMES,
        LARGE_PKL_SURVIVAL_MODEL_NAMES,
        LARGE_PKL_SURVIVAL_TOOLTIP_NOTE,
        SURVIVAL_GUI_SECTION_ORDER,
        SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
        large_pkl_survival_warning_banner_text,
        selected_large_pkl_survival_models,
        survival_cohort_size_bucket,
    )
except ImportError:
    from .survival_config import (
        COX_AFT_MODEL_NAMES,
        LARGE_PKL_SURVIVAL_MODEL_NAMES,
        LARGE_PKL_SURVIVAL_TOOLTIP_NOTE,
        SURVIVAL_GUI_SECTION_ORDER,
        SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
        large_pkl_survival_warning_banner_text,
        selected_large_pkl_survival_models,
        survival_cohort_size_bucket,
    )
from shared.gui.hyperparameter_tuning_gui import (
    SEARCH_METHOD_GRID,
    SEARCH_METHOD_RANDOM,
    DEFAULT_SEARCH_BUDGET_PROFILE,
    DEFAULT_RANDOM_SEARCH_N_ITER,
    coerce_random_search_n_iter,
    normalize_search_budget_profile,
    normalize_search_method,
    recommended_cv_splits_for_search_budget,
    resolve_random_search_n_iter,
)
from survival_models import (
    is_distributional_search_space,
    summarize_param_distributions,
)

_ADAPTIVE_SEARCH_HELP = (
    'Grid Search uses cohort-adaptive ranges (small / medium / large n_train) and '
    'the Search Budget (Fast / Balanced / Thorough) from Parameter Tuning.\n\n'
    'Random Search uses fixed scipy distributions (bounds match Balanced/medium '
    'Grid endpoints). Search Budget sets Random Search Iterations '
    '(Fast/Balanced/Thorough = 10/100/1000) and suggested CV folds; it does not '
    'widen or narrow Random distribution bounds.\n\n'
    'Search Budget (Grid Search):\n'
    '  • Fast — leaner ML and Cox/AFT grids; fewer suggested CV folds.\n'
    '  • Balanced — default medium grids.\n'
    '  • Thorough — richer ML corners; Cox/AFT includes penalizer '
    '100.0 on medium/large cohorts.\n\n'
    'Evaluation horizons: set Clinical / Short-term / Auto / Custom in Parameter '
    'Tuning. Auto is recommended when follow-up is shorter than the fixed clinical '
    'year marks.\n\n'
    'Cross-validation: Search Budget suggests fold count. When events are scarce, '
    'prefer Stratified K Fold (see Parameter Tuning recommendations).\n\n'
    'See Adaptive Search Profile for Grid ranges / combo counts or Random '
    'distribution summaries. Search Budget does not limit which pipeline methods '
    'or models you can select.'
)

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QScrollArea, QGroupBox,
    QPushButton, QFormLayout, QLabel, QTextEdit, QDialog,
    QSizePolicy,
)
from shared.gui.gui_theme import ToggleSwitch, create_info_button
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QFont, QDesktopServices


SURVIVAL_METHOD_SUMMARIES = {
    'Kaplan-Meier': 'Non-parametric survival curve for censored cohort data.',
    'Nelson-Aalen': 'Non-parametric cumulative hazard estimator.',
    'Cox Proportional Hazards': 'Semi-parametric model with interpretable hazard ratios.',
    'Weibull AFT': 'Parametric Weibull model on accelerated failure time scale.',
    'Log-Normal AFT': 'Parametric log-normal model for skewed survival times.',
    'Log-Logistic AFT': 'Parametric model for non-monotonic hazard shapes.',
    'Random Survival Forest (RSF)': 'Ensemble survival trees for nonlinear effects.',
    'Extra Survival Trees': 'Extremely randomized survival forest ensemble.',
    'Survival Gradient Boosting Machine (SGBM)': 'Gradient-boosted survival trees (Cox partial likelihood).',
    'Survival Support Vector Machine (SSVM)': 'Linear fast survival SVM for risk ranking.',
    'DeepSurv': 'Neural network Cox model for nonlinear risk.',
}


class SurvivalGUI:
    """GUI for survival model selection (parallel to RegressorsGUI)."""

    def __init__(self, parent_gui):
        self.parent = parent_gui
        self.survival_info_buttons = {}
        self.survival_config_buttons = {}
        self.survival_config_widgets = {}
        self.survival_method_row_widgets = {}
        self.survival_scroll_area = None
        self.large_pkl_warning_banner = None
        self._models = SurvivalModels()

    @property
    def survival_checkboxes(self):
        if not hasattr(self.parent, 'survival_checkboxes'):
            self.parent.survival_checkboxes = {}
        return self.parent.survival_checkboxes

    @property
    def survival_name_labels(self):
        if not hasattr(self.parent, 'survival_name_labels'):
            self.parent.survival_name_labels = {}
        return self.parent.survival_name_labels

    @property
    def survival_configs(self):
        if not hasattr(self.parent, 'survival_configs'):
            self.parent.survival_configs = {}
        return self.parent.survival_configs

    @survival_configs.setter
    def survival_configs(self, value):
        self.parent.survival_configs = value

    def _apply_name_label_style(self, model_name, name_label, available, descriptive, compact=True):
        if name_label is None:
            return
        if compact:
            if not available:
                name_label.setObjectName('SurvivalMethodNameDisabled')
            elif descriptive:
                name_label.setObjectName('SurvivalMethodNameDescriptive')
            else:
                name_label.setObjectName('SurvivalMethodName')
        elif not available:
            name_label.setObjectName('MethodNameDisabled')
        elif descriptive:
            name_label.setObjectName('MethodNameDescriptive')
        else:
            name_label.setObjectName('MethodName')
        name_label.style().unpolish(name_label)
        name_label.style().polish(name_label)

    def _survival_method_tooltip(self, model_name, available, hint, descriptive):
        summary = SURVIVAL_METHOD_SUMMARIES.get(
            model_name,
            'Time-to-event model with censoring.',
        )
        if descriptive:
            summary = f'{summary} Descriptive only — not in feature-based search.'
        tooltip = f'{model_name}\n{summary}'
        if model_name in LARGE_PKL_SURVIVAL_MODEL_NAMES:
            tooltip = f'{tooltip}\n\n{LARGE_PKL_SURVIVAL_TOOLTIP_NOTE}'
        if not available:
            tooltip = f'{tooltip}\n\nNot available: {hint}'
        return tooltip

    def selected_enabled_survival_model_names(self):
        """Checked, enabled survival models currently shown in the GUI."""
        names = []
        for name, toggle in self.survival_checkboxes.items():
            if toggle is not None and toggle.isChecked() and toggle.isEnabled():
                names.append(name)
        return names

    def _sync_large_pkl_warning(self) -> None:
        banner = getattr(self, 'large_pkl_warning_banner', None)
        if banner is None:
            return
        large = selected_large_pkl_survival_models(
            self.selected_enabled_survival_model_names(),
        )
        if not large:
            banner.clear()
            banner.setVisible(False)
            return
        banner.setText(large_pkl_survival_warning_banner_text(large))
        banner.setVisible(True)

    def _create_survival_method_card(self, model_name: str, card_height: int = 42) -> QWidget:
        """Compact card: toggle, title, info button (summary in tooltip)."""
        available, hint = self._models.is_available(model_name)
        descriptive = model_name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY

        card = QWidget()
        card.setObjectName('SurvivalMethodCard')
        card.setMinimumHeight(card_height)
        card.setMaximumHeight(card_height)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(8, 4, 8, 4)
        card_layout.setSpacing(0)

        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        toggle = ToggleSwitch()
        toggle.setEnabled(available)
        self.survival_checkboxes[model_name] = toggle
        header_layout.addWidget(toggle, 0, Qt.AlignVCenter)

        name_label = QLabel(format_gui_method_label(model_name, 'survival_model'))
        self.survival_name_labels[model_name] = name_label
        self._apply_name_label_style(model_name, name_label, available, descriptive)
        name_label.setWordWrap(False)
        name_label.setToolTip(
            self._survival_method_tooltip(model_name, available, hint, descriptive),
        )
        header_layout.addWidget(name_label, 1, Qt.AlignVCenter)

        info_btn = create_info_button(
            on_click=lambda checked, m=model_name: self.show_survival_method_info(m),
        )
        info_btn.setEnabled(available)
        self.survival_info_buttons[model_name] = info_btn
        header_layout.addWidget(info_btn, 0, Qt.AlignVCenter)

        card_layout.addWidget(header_widget)
        toggle.toggled.connect(
            lambda checked, n=model_name: self.toggle_survival_method_visibility(n, checked),
        )
        self.survival_method_row_widgets[model_name] = card
        return card

    def validate_before_run(self):
        selected = [
            n for n, cb in self.survival_checkboxes.items()
            if cb.isChecked() and cb.isEnabled()
        ]
        if not selected:
            return False, (
                'Please select at least one model in Descriptive Analysis or Survival Models.'
            )
        unavailable = []
        for name in selected:
            ok, hint = self._models.is_available(name)
            if not ok:
                unavailable.append(f'{name} ({hint})')
        if unavailable:
            return False, 'Selected models are not available:\n' + '\n'.join(unavailable)
        return True, ''

    def _create_survival_selection_widget(
        self,
        model_names,
        section_order,
        reset_registry=False,
        card_height: int = 42,
        include_select_all: bool = False,
    ):
        """Build and register one survival-selection page."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        if include_select_all:
            banner = QLabel('')
            banner.setObjectName('SurvivalLargePklWarningLabel')
            banner.setAlignment(Qt.AlignCenter)
            banner.setWordWrap(True)
            banner.setStyleSheet(
                'QLabel#SurvivalLargePklWarningLabel {'
                ' color: #e65100;'
                ' font-weight: 600;'
                ' padding: 8px 12px;'
                '}'
            )
            banner.setVisible(False)
            self.large_pkl_warning_banner = banner

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setAlignment(Qt.AlignTop)

        scroll_content = QWidget()
        scroll_content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(6, 2, 6, 4)
        scroll_layout.setSpacing(2)
        scroll_layout.setAlignment(Qt.AlignTop)

        if reset_registry:
            self.parent.survival_checkboxes = {}
            self.parent.survival_name_labels = {}
            self.parent.survival_configs = {}

        scoped_names = list(model_names)
        if include_select_all:
            scroll_layout.addWidget(
                self._create_select_all_bar(scoped_names),
            )

        by_section = {title: [] for title in section_order}
        for model_name in model_names:
            meta = self._models.get_model_metadata(model_name)
            section = meta.get('model_type', 'Unknown')
            by_section.setdefault(section, []).append(model_name)

        for section_title in section_order:
            names = by_section.get(section_title) or []
            if not names:
                continue

            section = QGroupBox(section_title)
            section.setObjectName('CompactSectionGroup')
            section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
            section_grid = QGridLayout()
            section_grid.setHorizontalSpacing(8)
            section_grid.setVerticalSpacing(2)
            section_grid.setContentsMargins(0, 0, 0, 0)

            for idx, model_name in enumerate(names):
                section_grid.addWidget(
                    self._create_survival_method_card(model_name, card_height=card_height),
                    idx,
                    0,
                )

            section_grid.setColumnStretch(0, 1)
            section.setLayout(section_grid)
            scroll_layout.addWidget(section)

        # Pin widgets to the top (avoid vertical centering with extra viewport space).
        scroll_layout.addStretch(1)

        scroll_area.setWidget(scroll_content)
        layout.addWidget(scroll_area)
        if include_select_all:
            layout.addWidget(self.large_pkl_warning_banner)
        self.survival_scroll_area = scroll_area

        if include_select_all:
            self._sync_select_all_button(scoped_names)
            self._sync_large_pkl_warning()

        self.parent.stacked_widget.addWidget(widget)
        return widget

    def _create_select_all_bar(self, model_names) -> QWidget:
        """Select All / Unselect All toggle for the models on this page."""
        bar = QWidget()
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(0, 4, 0, 6)
        bar_layout.setSpacing(8)

        btn = QPushButton('Select All')
        btn.setObjectName('SecondaryButton')
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(
            'Select all available models on this page. '
            'Click again to unselect all.'
        )
        names = list(model_names)
        btn.clicked.connect(lambda _checked=False: self._on_select_all_clicked(names))
        self.survival_select_all_button = btn
        self.survival_select_all_model_names = names
        bar_layout.addWidget(btn, 0, Qt.AlignLeft)
        bar_layout.addStretch(1)
        return bar

    def _enabled_toggles_for_models(self, model_names):
        toggles = []
        for name in model_names:
            toggle = self.survival_checkboxes.get(name)
            if toggle is not None and toggle.isEnabled():
                toggles.append(toggle)
        return toggles

    def _all_enabled_models_selected(self, model_names) -> bool:
        toggles = self._enabled_toggles_for_models(model_names)
        return bool(toggles) and all(t.isChecked() for t in toggles)

    def _sync_select_all_button(self, model_names=None) -> None:
        btn = getattr(self, 'survival_select_all_button', None)
        if btn is None:
            return
        names = model_names
        if names is None:
            names = getattr(self, 'survival_select_all_model_names', None) or []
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
        self._sync_large_pkl_warning()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def create_survival_descriptive_widget(self):
        """Create descriptive-only survival models page (KM and Nelson-Aalen)."""
        descriptive_names = [
            n for n in self._models.list_model_names()
            if n in SURVIVAL_MODELS_DESCRIPTIVE_ONLY
        ]
        return self._create_survival_selection_widget(
            model_names=descriptive_names,
            section_order=('Non-Parametric',),
            reset_registry=True,
            card_height=62,
            include_select_all=False,
        )

    def create_survival_models_widget(self):
        """Create predictive survival models page and add it to the stacked widget."""
        model_names = [
            n for n in self._models.list_model_names()
            if n not in SURVIVAL_MODELS_DESCRIPTIVE_ONLY
        ]
        return self._create_survival_selection_widget(
            model_names=model_names,
            section_order=SURVIVAL_GUI_SECTION_ORDER,
            reset_registry=False,
            card_height=52,
            include_select_all=True,
        )

    def refresh_model_availability(self, *, force: bool = False):
        """Sync model card enablement from cached optional-dependency probes.

        Probes run once per process unless ``force=True`` (e.g. after installing packages).
        """
        self._models._refresh_availability(force=force)
        for model_name, toggle in self.survival_checkboxes.items():
            available, hint = self._models.is_available(model_name)
            descriptive = model_name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY
            toggle.setEnabled(available)
            name_label = self.survival_name_labels.get(model_name)
            if name_label is not None:
                name_label.setToolTip(
                    self._survival_method_tooltip(
                        model_name, available, hint, descriptive,
                    ),
                )
                self._apply_name_label_style(
                    model_name, name_label, available, descriptive,
                )
            info_btn = self.survival_info_buttons.get(model_name)
            if info_btn is not None:
                info_btn.setEnabled(available)
            if not available:
                toggle.setChecked(False)
        self._sync_select_all_button()
        self._sync_large_pkl_warning()

    def toggle_survival_method_visibility(self, model_name, checked):
        if checked:
            if model_name not in self.survival_configs:
                self.survival_configs[model_name] = {'survival_model': model_name}
        else:
            self.survival_configs.pop(model_name, None)
        self._sync_select_all_button()
        self._sync_large_pkl_warning()
        if hasattr(self.parent, 'refresh_selected_configuration'):
            self.parent.refresh_selected_configuration()

    def get_selected_survival_models(self):
        """Selected models for search_survival."""
        def ensure_prefix(d):
            new_d = {}
            for k, v in d.items():
                if k == 'survival_model':
                    continue
                if '__' in k:
                    param = k.split('__', 1)[1]
                else:
                    param = k
                new_d[f'survival_model__{param}'] = v
            return new_d

        result = {}
        for name, params in self.survival_configs.items():
            cb = self.survival_checkboxes.get(name)
            if cb is None or not cb.isChecked() or not cb.isEnabled():
                continue
            ok, _ = self._models.is_available(name)
            if not ok:
                continue
            result[name] = ensure_prefix({k: v for k, v in params.items() if k != 'survival_model'})
        return result

    def show_survival_method_info(self, model_name):
        description = self.get_survival_method_description(model_name)
        link = self.get_survival_method_link(model_name)
        available, hint = self._models.is_available(model_name)

        dialog = QDialog(self.parent)
        dialog.setWindowTitle(f'Survival Model: {model_name}')
        dialog.setModal(False)
        dialog.setFixedSize(620, 480)

        layout = QVBoxLayout(dialog)
        text_display = QTextEdit()
        text_display.setReadOnly(True)
        text_display.setFont(QFont('Arial', 9))
        extra = ''
        if not available:
            extra = f'\n\n[Not available] {hint}'
        elif model_name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY:
            extra = '\n\n[Descriptive only] Used for baseline curves; not included in feature-based grid search combinations.'
        elif model_name in LARGE_PKL_SURVIVAL_MODEL_NAMES:
            extra = f'\n\n[Large .pkl files] {LARGE_PKL_SURVIVAL_TOOLTIP_NOTE}'

        meta = self._models.get_model_metadata(model_name)
        matrix_block = self._format_matrix_info(model_name, meta)
        adaptive_block = self._format_adaptive_search_profile(model_name)
        text_display.setPlainText(
            f'{model_name}\n\n{matrix_block}\n\n{adaptive_block}\n\n{description}{extra}'
        )
        layout.addWidget(text_display)

        link_layout = QHBoxLayout()
        link_layout.addWidget(QLabel('Documentation:'))
        link_btn = QPushButton('Open link')
        link_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(link)))
        link_layout.addWidget(link_btn)
        link_layout.addStretch()
        layout.addLayout(link_layout)

        ok_btn = QPushButton('OK')
        ok_btn.clicked.connect(dialog.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)
        dialog.show()

    def _read_prepared_survival_row_count(self):
        """Best-effort row count from prepared survival dataset (final_file.csv)."""
        file_candidates = []
        final_file = getattr(self.parent, 'final_file_path', None)
        if final_file:
            file_candidates.append(final_file)
        output_dir = getattr(self.parent, 'output_dir', None)
        if output_dir:
            file_candidates.append(os.path.join(output_dir, 'final_file.csv'))

        for path in file_candidates:
            if not path or not os.path.exists(path):
                continue
            try:
                return int(pd.read_csv(path).shape[0])
            except Exception:
                continue
        return None

    def _current_train_percent(self):
        cfg = getattr(self.parent, 'data_splitting_config', None)
        if isinstance(cfg, dict):
            train = cfg.get('train_pct')
            if train is not None:
                try:
                    return float(train)
                except Exception:
                    pass
        spin = getattr(self.parent, 'train_spin', None)
        if spin is not None:
            try:
                return float(spin.value())
            except Exception:
                pass
        return 70.0

    @staticmethod
    def _format_grid_values(values):
        if not isinstance(values, (list, tuple)):
            return str(values)
        if len(values) <= 8:
            return ', '.join(str(v) for v in values)
        return f'{", ".join(str(v) for v in values[:8])}, ... ({len(values)} values)'

    def _format_adaptive_search_profile(self, model_name: str) -> str:
        """Short UI note: active cohort profile + exact adaptive model ranges."""
        if model_name in SURVIVAL_MODELS_DESCRIPTIVE_ONLY:
            return (
                'Adaptive Search Profile (before run)\n'
                '  • Not applicable: descriptive-only model (no feature-based hyperparameter search).'
            )

        n_total = self._read_prepared_survival_row_count()
        train_pct = self._current_train_percent()
        n_train = None if n_total is None else max(1, int(round(n_total * (train_pct / 100.0))))
        # Cohort bucket follows n_train (same input as grids / Random Search n_iter).
        cohort = survival_cohort_size_bucket(n_train)

        search_method = normalize_search_method(
            getattr(self.parent, 'search_algorithm_choice', None)
            or (
                (getattr(self.parent, 'hyperparameter_config', {}) or {}).get('search_method')
            )
            or SEARCH_METHOD_RANDOM,
        )
        search_budget = normalize_search_budget_profile(
            getattr(self.parent, 'search_budget_profile', None)
            or (
                self.parent.search_budget_combo.currentText()
                if getattr(self.parent, 'search_budget_combo', None) is not None
                else None
            )
            or (
                (getattr(self.parent, 'hyperparameter_config', {}) or {}).get(
                    'search_budget_profile'
                )
            )
            or DEFAULT_SEARCH_BUDGET_PROFILE,
        )

        base_grid = self._models.get_param_grid(
            model_name,
            n_subjects=n_train,
            search_budget_profile=search_budget,
        )
        if isinstance(base_grid, list):
            model_grid = {}
            for g in base_grid:
                for k, v in (g or {}).items():
                    if not str(k).startswith('survival_model__'):
                        continue
                    vals = model_grid.setdefault(k, [])
                    for item in (v if isinstance(v, (list, tuple)) else [v]):
                        if item not in vals:
                            vals.append(item)
        else:
            model_grid = {
                k: v for k, v in (base_grid or {}).items()
                if str(k).startswith('survival_model__')
            }
        combo_count = count_param_grid_combinations(base_grid)
        user_n_iter = None
        if getattr(self.parent, 'random_search_n_iter_spin', None) is not None:
            try:
                user_n_iter = int(self.parent.random_search_n_iter_spin.value())
            except (TypeError, ValueError):
                user_n_iter = None
        if user_n_iter is None:
            user_n_iter = getattr(self.parent, 'random_search_n_iter', None)
        hp_cfg = getattr(self.parent, 'hyperparameter_config', None) or {}
        if user_n_iter is None:
            user_n_iter = hp_cfg.get('random_search_n_iter', DEFAULT_RANDOM_SEARCH_N_ITER)
        dist_space = getattr(self._models, 'param_distributions', None) or {}
        if isinstance(dist_space, dict):
            dist_space = dist_space.get(model_name)
        else:
            dist_space = None
        if search_method == SEARCH_METHOD_RANDOM and is_distributional_search_space(dist_space):
            n_iter = coerce_random_search_n_iter(
                user_n_iter, default=DEFAULT_RANDOM_SEARCH_N_ITER,
            )
        else:
            n_iter = resolve_random_search_n_iter(
                user_n_iter,
                base_grid,
                default=DEFAULT_RANDOM_SEARCH_N_ITER,
            )
        recommended_cv = recommended_cv_splits_for_search_budget(search_budget)

        lines = [
            'Adaptive Search Profile (before run)',
            f'  • Cohort profile: {cohort}',
            f'  • Search budget: {search_budget}',
        ]
        if n_total is not None:
            lines.append(
                f'  • Estimated split: n_total={n_total}, n_train≈{n_train} ({train_pct:.0f}% train)'
            )
        else:
            lines.append(
                '  • Estimated split: final_file.csv not found yet '
                '(showing medium-baseline ranges until n_train is known)'
            )

        lines.append(f'  • Selected search method: {search_method}')
        lines.append(f'  • Suggested CV folds for this budget: {recommended_cv}')

        if search_method == SEARCH_METHOD_RANDOM and is_distributional_search_space(dist_space):
            lines.append('  • Random Search distributions (fixed; budget sets draw count only):')
            summary = summarize_param_distributions(dist_space)
            for key, text in summary.items():
                short_key = str(key).replace('survival_model__', '')
                lines.append(f'      - {short_key}: {text}')
            lines.append(
                f'  • Random Search draws: {n_iter} '
                f'(from Parameter Tuning / Search Budget; not capped by Grid size)'
            )
        elif model_grid:
            lines.append('  • Adaptive Grid Search ranges:')
            for key, values in model_grid.items():
                short_key = str(key).replace('survival_model__', '')
                lines.append(f'      - {short_key}: {self._format_grid_values(values)}')
            if model_name in COX_AFT_MODEL_NAMES:
                n_pen = len(model_grid.get('survival_model__penalizer') or [])
                n_l1 = len(model_grid.get('survival_model__l1_ratio') or [])
                lines.append(
                    f'  • Cox/AFT model-only combinations: ~{combo_count} '
                    f'({n_pen} penalizer × {n_l1} l1_ratio)'
                )
            else:
                lines.append(f'  • Model-only combinations: ~{combo_count}')
            if search_method == SEARCH_METHOD_GRID:
                lines.append(
                    '  • Random Search draws: N/A (Grid Search tries all combinations above)'
                )
            else:
                lines.append(
                    f'  • Random Search draws: {n_iter} '
                    f'(from Parameter Tuning; capped by grid size {combo_count})'
                )
        else:
            lines.append('  • Model search space: not available (dependency/model unavailable).')

        lines.append(
            '  • Horizons / CV: set in Parameter Tuning '
            '(Auto horizons for short FU; Stratified K Fold when events are scarce)'
        )
        if model_name == 'DeepSurv':
            try:
                from survival_config import deepsurv_early_stopping_patience
            except ImportError:
                from .survival_config import deepsurv_early_stopping_patience
            patience = deepsurv_early_stopping_patience(search_budget)
            lines.append(
                f'  • DeepSurv early stopping: validation holdout + patience={patience} '
                f'(skipped on very small / low-event fits)'
            )
        return '\n'.join(lines)

    @staticmethod
    def _format_catalog_items(items) -> str:
        """Format catalog list fields for the info dialog (str-safe, readable bullets)."""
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
        """Format catalog fields for the info dialog."""
        libs = ', '.join(meta.get('libraries', ()))
        metrics = SurvivalGUI._format_catalog_items(meta.get('measurable_metrics', ()))
        outputs = SurvivalGUI._format_catalog_items(meta.get('core_outputs', ()))
        xai = SurvivalGUI._format_catalog_items(meta.get('interpretability', ()))
        return (
            f'Model type: {meta.get("model_type", "—")}\n'
            f'Libraries: {libs or "—"}\n\n'
            f'Measurable metrics (Final_Results.csv):\n{metrics}\n\n'
            f'Core outputs:\n{outputs}\n\n'
            f'Interpretability (XAI):\n{xai}'
        )

    def get_survival_method_description(self, model_name):
        descriptions = {
            'Kaplan-Meier': (
                'Overview\n'
                'The Kaplan–Meier estimator (also called the product-limit estimator) is a '
                'non-parametric statistic used to estimate the survival function S(t) — the '
                'probability that survival time exceeds t — from lifetime data with censoring. '
                'Named after Edward L. Kaplan and Paul Meier (1958), it is one of the most '
                'widely used methods in survival analysis.\n\n'
                'What it estimates\n'
                'At each distinct event time tᵢ where at least one event occurs, the estimator '
                'multiplies survival probabilities from all earlier times:\n'
                '  Ŝ(t) = ∏(1 − dᵢ/nᵢ)  for all tᵢ <= t\n'
                'where dᵢ is the number of events at tᵢ and nᵢ is the number still at risk '
                '(not yet event or censored) just before tᵢ.\n\n'
                'The Kaplan–Meier curve is a step function: horizontal between event times, '
                'with downward steps at each observed event. With enough data it approaches the '
                'true population survival function. Vertical tick marks on plots indicate '
                'right-censored observations (lost to follow-up, withdrawal, or still event-free '
                'at last follow-up).\n\n'
                'Data required\n'
                'For each subject you need:\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event occurred, 0 = censored)\n'
                'No input features (covariates) are used — the curve describes the whole cohort.\n\n'
                'In this pipeline\n'
                'Kaplan–Meier is descriptive only: it does not enter feature-based grid/random '
                'search. When selected, the pipeline fits KM curves on train and test splits, '
                'reports median survival per split, and compares train vs test as two cohorts '
                'using log-rank, Wilcoxon, and Tarone–Ware tests. Optional plots include '
                'train/test KM curves and train-vs-test overlays.\n\n'
                'Advantages\n'
                '  • Handles right-censored data without discarding incomplete observations\n'
                '  • Makes no assumption about the underlying survival distribution\n'
                '  • Easy to interpret: fraction surviving at any time t\n'
                '  • Natural baseline for comparing groups (e.g. train vs test, risk strata)\n'
                '  • Related to the Nelson–Aalen cumulative hazard estimator\n\n'
                'Limitations\n'
                '  • Does not adjust survival for covariates (use Cox PH or AFT/ML models)\n'
                '  • Assumes censoring is non-informative (independent of event time)\n'
                '  • Can be unstable with very small samples or heavy censoring at early times\n'
                '  • Confidence bands (e.g. Greenwood formula) widen as follow-up increases\n\n'
                'Comparing curves\n'
                'To test whether two survival curves differ (e.g. train vs test), this pipeline '
                'reports log-rank, Wilcoxon (Gehan), and Tarone–Ware p-values.'
            ),
            'Nelson-Aalen': (
                'Overview\n'
                'The Nelson–Aalen estimator is a non-parametric estimator of the cumulative '
                'hazard function H(t) from censored survival data. Developed by Wayne Nelson '
                'and Odd Aalen, it counts how hazard accumulates over follow-up time rather '
                'than estimating survival probabilities directly (as Kaplan–Meier does).\n\n'
                'What it estimates\n'
                'At each distinct event time tᵢ, the estimator adds the event rate among those '
                'still at risk:\n'
                '  H̃(t) = Σ (dᵢ/nᵢ)  for all tᵢ <= t\n'
                'where dᵢ is the number of events at tᵢ and nᵢ is the number at risk just '
                'before tᵢ. The cumulative hazard starts at 0 and increases in steps at event '
                'times.\n\n'
                'The shape of the Nelson–Aalen curve reflects hazard behaviour: a concave curve '
                'suggests decreasing hazard over time (e.g. infant mortality), while a convex '
                'curve suggests increasing hazard (e.g. wear-out). It is closely related to the '
                'Kaplan–Meier estimator — both arise from empirical likelihood in survival '
                'analysis.\n\n'
                'Data required\n'
                'For each subject you need:\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event occurred, 0 = censored)\n'
                'No input features (covariates) are used — the curve describes the whole cohort.\n\n'
                'In this pipeline\n'
                'Nelson–Aalen is descriptive only: it does not enter feature-based grid/random '
                'search. When selected, the pipeline fits cumulative hazard curves on train and '
                'test splits, reports cumulative hazard at the last event time, and compares '
                'train vs test cohorts with log-rank statistics. Optional plots include '
                'train/test cumulative hazard curves and overlays.\n\n'
                'Advantages\n'
                '  • Handles right-censored data naturally\n'
                '  • Non-parametric — no distributional assumptions\n'
                '  • Direct view of hazard accumulation (complements KM survival curves)\n'
                '  • Useful for comparing cohort hazard profiles (e.g. train vs test)\n\n'
                'Limitations\n'
                '  • Does not adjust for covariates (use Cox PH or AFT/ML models)\n'
                '  • Less familiar to some audiences than Kaplan–Meier survival curves\n'
                '  • Can be unstable with very small samples or sparse events\n'
                '  • Interpretability (XAI) not applicable — no features to explain\n\n'
                'Relation to Kaplan–Meier\n'
                'KM estimates S(t) (survival probability); Nelson–Aalen estimates H(t) '
                '(cumulative hazard). Under large samples they convey equivalent information '
                'about the same underlying process.'
            ),
            'Cox Proportional Hazards': (
                'Overview\n'
                'The Cox proportional hazards model (CPH, Cox model) is a semi-parametric '
                'survival model that relates time-to-event to covariates (input features). '
                'Introduced by Sir David Cox, it estimates how features shift the hazard rate '
                'while leaving the baseline hazard λ₀(t) unspecified — making it the standard '
                'choice for clinical and tabular survival data with censoring.\n\n'
                'What it models\n'
                'The hazard for subject i at time t is:\n'
                '  λ(t | Xᵢ) = λ₀(t) · exp(Xᵢ · β)\n'
                'where Xᵢ are covariates and β are coefficients. The name "proportional hazards" '
                'means the hazard ratio between any two subjects is constant over time:\n'
                '  λ(t | Xᵢ) / λ(t | Xⱼ) = exp((Xᵢ − Xⱼ) · β)\n'
                'Coefficients are reported as hazard ratios exp(β): values > 1 increase risk, '
                '< 1 decrease risk (holding other covariates fixed).\n\n'
                'Semi-parametric nature\n'
                'β is estimated by maximizing Cox partial likelihood — the baseline hazard '
                'λ₀(t) cancels out and need not be specified. This differs from fully '
                'parametric models (Weibull AFT, etc.) and from accelerated failure time models, '
                'which model time acceleration rather than proportional hazards.\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'Cox PH participates in full imputation × scaling × feature-selection × model '
                'search. Grid/Random Search tunes penalizer and l1_ratio (elastic-net style '
                'regularization). '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs include Harrell / Uno C-index, time-dependent AUC, '
                'integrated Brier score, partial-likelihood AIC/BIC, Schoenfeld PH test, forest '
                'plot of hazard ratios, log-log PH diagnostic plot, and coefficient summary. '
                'Interpretability: intrinsic hazard ratios, PDP, permutation importance, ICE, '
                'SHAP, and LIME.\n\n'
                'Advantages\n'
                '  • Interpretable hazard ratios for each covariate\n'
                '  • No assumption on the shape of λ₀(t)\n'
                '  • Handles right-censored data efficiently\n'
                '  • Well-established theory and clinical reporting standards\n'
                '  • Regularization (penalizer, l1_ratio) supports high-dimensional features\n\n'
                'Limitations\n'
                '  • Proportional hazards assumption: effect of covariates must be constant over '
                'time (check with Schoenfeld test and log-log plots)\n'
                '  • Hazard ratios describe rates, not absolute survival probabilities without '
                'estimating λ₀(t)\n'
                '  • Non-linear or time-varying covariate effects need extensions or other models\n'
                '  • Tied event times require Breslow or Efron handling in the likelihood'
            ),
            'Weibull AFT': (
                'Overview\n'
                'The Weibull Accelerated Failure Time (AFT) model is a fully parametric '
                'regression model for censored survival data. Unlike Cox PH (which models '
                'proportional hazards), AFT models how covariates accelerate or decelerate '
                'the time scale to an event. Weibull is the most common AFT distribution '
                'because it has a flexible hazard shape and a closed-form survival function.\n\n'
                'What it models\n'
                'In lifelines, the scale parameter depends on covariates:\n'
                '  λ(x) = exp(β₀ + β₁x₁ + … + βₙxₙ)\n'
                'Survival probability is:\n'
                '  S(t; x) = exp(−(t / λ(x))^ρ)\n'
                'where ρ (rho) is the shape parameter. The cumulative hazard is '
                'H(t; x) = (t / λ(x))^ρ. Coefficients act as acceleration factors: '
                'exp(β) > 1 lengthens expected survival; exp(β) < 1 shortens it.\n\n'
                'Parameter interpretation\n'
                '  • λ (scale): characteristic time scale; with no covariates, λ is the time '
                'at which about 37% of the population has experienced the event\n'
                '  • ρ (shape): controls hazard shape — ρ > 1 gives increasing hazard '
                '(wear-out), ρ < 1 decreasing hazard (infant mortality), ρ = 1 reduces to '
                'exponential survival\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'Weibull AFT participates in full imputation × scaling × feature-selection × '
                'model search. Grid/Random Search tunes penalizer and l1_ratio (elastic-net '
                'regularization). '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs include Harrell / Uno C-index, time-dependent AUC, '
                'integrated Brier score, parametric AIC/BIC, Weibull_Coefficients.json '
                '(λ_, ρ_, acceleration factors), and AFT diagnostic plots '
                '(QQ / P–P / accelerated timeline on Train, Test, and External). '
                'Interpretability: intrinsic '
                'acceleration factors, PDP, permutation importance, ICE, SHAP, and LIME.\n\n'
                'Advantages\n'
                '  • Fully specified survival distribution — can predict S(t) and median survival\n'
                '  • Interpretable time-scale effects (acceleration factors)\n'
                '  • Flexible hazard shapes via ρ\n'
                '  • Handles right-censored data with maximum likelihood\n'
                '  • Regularization supports high-dimensional covariates\n\n'
                'Limitations\n'
                '  • Weibull assumption may not fit all datasets (compare Log-Normal / '
                'Log-Logistic AFT alternatives)\n'
                '  • Mis-specified distribution can bias coefficient and survival estimates\n'
                '  • Assumes covariate effects act multiplicatively on the time scale (AFT)\n'
                '  • Less standard than Cox PH in some clinical reporting contexts'
            ),
            'Log-Normal AFT': (
                'Overview\n'
                'The Log-Normal Accelerated Failure Time (AFT) model is a fully parametric '
                'regression model that assumes survival times are log-normally distributed '
                'after accounting for covariates. It is well suited to right-skewed time-to-event '
                'data where a few subjects experience late events. Like other AFT models, '
                'covariates accelerate or decelerate the time scale rather than multiply hazards '
                '(as in Cox PH).\n\n'
                'What it models\n'
                'In lifelines, the location parameter depends on covariates:\n'
                '  μ(x) = a₀ + a₁x₁ + … + aₙxₙ\n'
                'Optionally the scale σ can depend on ancillary covariates: '
                'σ(y) = exp(b₀ + b₁y₁ + …). Equivalently, log(T) follows a normal '
                'distribution with mean μ(x) and standard deviation σ. Survival and cumulative '
                'hazard follow from the log-normal law; the cumulative hazard involves the '
                'standard normal CDF Φ.\n\n'
                'Parameter interpretation\n'
                '  • Location coefficients: shift log(time) — positive values lengthen '
                'expected survival (acceleration factors exp(a) > 1)\n'
                '  • Scale σ: controls dispersion of log survival times around μ(x)\n'
                '  • Hazard is non-monotonic in general (can rise then fall), unlike Weibull\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'Log-Normal AFT participates in full imputation × scaling × feature-selection × '
                'model search. Grid/Random Search tunes penalizer and l1_ratio (elastic-net '
                'regularization). '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs include Harrell / Uno C-index, time-dependent AUC, '
                'integrated Brier score, parametric AIC/BIC, Log-Normal_Coefficients.json '
                '(acceleration factors per pipeline), and AFT diagnostic plots '
                '(QQ / P–P / accelerated timeline on Train, Test, and External). '
                'Interpretability: intrinsic '
                'acceleration factors, PDP, permutation importance, ICE, SHAP, and LIME.\n\n'
                'Advantages\n'
                '  • Natural fit for skewed, positive survival times\n'
                '  • Fully parametric — predicts S(t), median survival, and expected lifetime\n'
                '  • Interpretable time-scale effects via acceleration factors\n'
                '  • Can model non-monotonic hazards better than exponential/Weibull in some cases\n'
                '  • Handles right-censored data with maximum likelihood\n\n'
                'Limitations\n'
                '  • Log-normality assumption may be inappropriate for heavy tails or multimodal data\n'
                '  • Mis-specified distribution biases survival and coefficient estimates\n'
                '  • Assumes covariate effects act on the log-time scale (AFT structure)\n'
                '  • Compare diagnostic plots against Weibull or Log-Logistic AFT when uncertain'
            ),
            'Log-Logistic AFT': (
                'Overview\n'
                'The Log-Logistic Accelerated Failure Time (AFT) model is a fully parametric '
                'regression model based on the log-logistic (Fisk) distribution. It is especially '
                'useful when the hazard rate is non-monotonic — for example, risk rises early and '
                'then falls (a “hump-shaped” hazard). Like other AFT models, covariates scale the '
                'time to event rather than multiply hazards as in Cox PH.\n\n'
                'What it models\n'
                'In lifelines, the scale parameter depends on covariates:\n'
                '  α(x) = exp(a₀ + a₁x₁ + … + aₙxₙ)\n'
                'Optionally the shape β can depend on ancillary covariates: '
                'β(y) = exp(b₀ + b₁y₁ + …). The cumulative hazard is:\n'
                '  H(t; x) = log(1 + (t / α(x))^β)\n'
                'Coefficient effects are reported as acceleration factors exp(a): values > 1 lengthen '
                'expected survival; < 1 shorten it.\n\n'
                'Parameter interpretation\n'
                '  • α (scale): equals the median lifetime when β is fixed — direct median-time '
                'interpretation\n'
                '  • β (shape): controls hazard shape; allows non-monotonic hazards unlike '
                'Weibull or exponential models\n'
                '  • Useful when early-period risk increases then decreases over follow-up\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'Log-Logistic AFT participates in full imputation × scaling × feature-selection × '
                'model search. Grid/Random Search tunes penalizer and l1_ratio (elastic-net '
                'regularization). '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs include Harrell / Uno C-index, time-dependent AUC, '
                'integrated Brier score, parametric AIC/BIC, Log-Logistic_Coefficients.json '
                '(acceleration factors per pipeline), and AFT diagnostic plots '
                '(QQ / P–P / accelerated timeline on Train, Test, and External). '
                'Interpretability: intrinsic '
                'acceleration factors, PDP, permutation importance, ICE, SHAP, and LIME.\n\n'
                'Advantages\n'
                '  • Captures non-monotonic hazard shapes\n'
                '  • Fully parametric — predicts S(t), median survival, and expected lifetime\n'
                '  • α has a clear median-time interpretation\n'
                '  • Handles right-censored data with maximum likelihood\n'
                '  • Regularization supports high-dimensional covariates\n\n'
                'Limitations\n'
                '  • Log-logistic assumption may not fit all datasets\n'
                '  • Mis-specified distribution biases estimates — use AFT diagnostic plots\n'
                '  • Assumes covariate effects act multiplicatively on the time scale (AFT)\n'
                '  • Compare against Weibull or Log-Normal AFT when hazard shape is uncertain'
            ),
            'Random Survival Forest (RSF)': (
                'Overview\n'
                'Random Survival Forest (RSF) is an ensemble of survival trees from '
                'scikit-survival. Like random forests for classification/regression, it builds '
                'many de-correlated trees on bootstrap samples and random feature subsets, but '
                'splits are chosen using survival criteria (typically log-rank based) to handle '
                'censored outcomes. It models non-linear effects and interactions without assuming '
                'a parametric survival distribution.\n\n'
                'How it works\n'
                'Each tree is grown on a bootstrap sample; at each node only a random subset of '
                'features and split points is evaluated. A sample reaches a terminal (leaf) node; '
                'survival in that leaf is estimated non-parametrically (Kaplan–Meier / '
                'Nelson–Aalen). The forest aggregates predictions across trees — risk scores, '
                'survival functions S(t), and cumulative hazard H(t) are averaged over trees.\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'RSF participates in full imputation × scaling × feature-selection × model search. '
                'Grid/Random Search tunes n_estimators, min_samples_split, min_samples_leaf, '
                'max_features, and max_depth. '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs '
                'include Harrell / Uno C-index, time-dependent AUC (1y–5y), integrated Brier '
                'score, fitted pipeline PKL per combination, selected-features CSV, optional '
                'calibration and risk-stratified KM plots (test). Requires scikit-survival: '
                'pip install scikit-survival.\n\n'
                'Interpretability\n'
                '  • Global: permutation importance (C-index drop), PDP, PFI\n'
                '  • Local: ICE, Kernel SHAP, LIME on predicted risk scores\n'
                '  • Visualization: risk-score histograms, risk vs duration, KM by risk group\n'
                'Note: built-in feature_importances_ is not available for survival trees; '
                'permutation importance is preferred.\n\n'
                'Advantages\n'
                '  • Captures non-linear covariate effects and interactions\n'
                '  • No parametric survival law required\n'
                '  • Predicts individual survival curves and risk scores\n'
                '  • Robust ensemble reduces variance vs single survival trees\n'
                '  • Handles right-censored data natively\n\n'
                'Limitations\n'
                '  • Less interpretable than Cox PH or AFT coefficient models\n'
                '  • Computationally heavier than linear/semi-parametric models\n'
                '  • Large hyperparameter space — needs sufficient data and search budget\n'
                '  • Risk scores are relative rankings, not absolute hazards without calibration'
            ),
            'Extra Survival Trees': (
                'Overview\n'
                'Extra Survival Trees (EST) implements an extremely randomized survival '
                'forest from scikit-survival. Like Random Survival Forest (RSF), it is an '
                'ensemble of survival trees for censored data, but adds extra randomness at '
                'each split: thresholds are drawn randomly for candidate features rather than '
                'optimizing the best threshold. This often reduces variance and can improve '
                'generalization on noisy or high-dimensional tabular data.\n\n'
                'How it differs from RSF\n'
                'Both use bootstrap samples, random feature subsets, and log-rank split '
                'criteria. RSF searches for the most discriminative threshold among candidates; '
                'EST picks the best among randomly generated thresholds per feature. EST is the '
                'survival analogue of sklearn ExtraTrees — faster splits, more randomization, '
                'sometimes stronger regularization.\n\n'
                'How prediction works\n'
                'Each tree routes a sample to a leaf; survival in the leaf is estimated with '
                'Kaplan–Meier / Nelson–Aalen. The forest averages risk scores, survival '
                'functions S(t), and cumulative hazards H(t) across trees.\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'EST participates in full imputation × scaling × feature-selection × model search. '
                'Grid/Random Search tunes n_estimators, min_samples_split, min_samples_leaf, '
                'max_features, and max_depth. '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs include Harrell / Uno C-index, time-dependent AUC (1y–5y), '
                'integrated Brier score, fitted pipeline PKL per combination, selected-features '
                'CSV, and optional calibration and risk-stratified KM plots (test). Requires '
                'scikit-survival: pip install scikit-survival.\n\n'
                'Interpretability\n'
                '  • Global: permutation feature importance (PFI), PDP\n'
                '  • Local: ICE, SurvSHAP, Kernel SHAP, SurvivalLIME on risk scores\n'
                '  • Visualization: risk-score histograms, risk vs duration, KM by risk group\n\n'
                'Advantages\n'
                '  • Non-linear effects and interactions without parametric assumptions\n'
                '  • Extra randomization can reduce overfitting vs standard RSF\n'
                '  • Predicts individual survival curves and risk scores\n'
                '  • Handles right-censored data natively\n'
                '  • Often faster to train than RSF due to random thresholds\n\n'
                'Limitations\n'
                '  • Less interpretable than Cox PH or AFT models\n'
                '  • May underperform RSF when optimal splits matter strongly\n'
                '  • Computation and hyperparameter search still costly on small data\n'
                '  • Risk scores are relative, not absolute calibrated hazards'
            ),
            'Survival Gradient Boosting Machine (SGBM)': (
                'Overview\n'
                'Survival Gradient Boosting Machine (SGBM) fits '
                'sksurv.ensemble.GradientBoostingSurvivalAnalysis: an ensemble of '
                'shallow regression trees trained sequentially to optimize the Cox partial '
                'likelihood (loss=coxph). It captures non-linear effects and interactions '
                'while often outperforming a single survival tree on structured tabular data.\n\n'
                'What it models\n'
                'Each boosting stage adds a regression tree that refines the ensemble risk '
                'score. The default Cox partial-likelihood loss ranks subjects by event risk '
                'under right censoring. Predicted risk scores and individual survival curves '
                'S(t) are available after fitting.\n\n'
                'Implementation in this pipeline\n'
                'Fitted via scikit-survival inside the standard imputation × scaling × '
                'feature-selection × model Pipeline. Requires: pip install scikit-survival '
                '(already included in QuadML requirements).\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'SGBM participates in full combinatorial search. Grid/Random Search tunes '
                'n_estimators, learning_rate, max_depth, min_samples_split, min_samples_leaf, '
                'max_features, and subsample. '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs '
                'include Harrell / Uno C-index, time-dependent AUC (1y–5y), integrated Brier '
                'score, fitted pipeline PKL per combination, and optional calibration / '
                'risk-stratified KM plots (test). Random Search is recommended.\n\n'
                'Interpretability\n'
                '  • Global: permutation feature importance (PFI), PDP\n'
                '  • Local: ICE, SurvSHAP, Kernel SHAP, SurvivalLIME on risk scores\n'
                '  • Risk-score diagnostics in Visualization\n\n'
                'Advantages\n'
                '  • Strong non-linear learner for tabular survival data\n'
                '  • Often competitive with RSF on medium-sized cohorts\n'
                '  • Native right-censoring support and full sksurv metric suite\n'
                '  • Subsample and learning-rate regularization reduce overfitting\n\n'
                'Limitations\n'
                '  • Slower to train than RSF/EST for large hyperparameter grids\n'
                '  • Can overfit small cohorts without conservative depth/learning rate\n'
                '  • Less interpretable than Cox PH or AFT coefficients\n'
                '  • Risk scores are relative rankings, not calibrated hazards'
            ),
            'Survival Support Vector Machine (SSVM)': (
                'Overview\n'
                'Survival Support Vector Machine (SSVM) fits sksurv.svm.FastSurvivalSVM: '
                'a linear support vector machine optimized for censored survival ranking. '
                'It learns a weighted feature combination that separates high-risk from '
                'low-risk subjects under right censoring via a fast coordinate-descent solver.\n\n'
                'What it models\n'
                'The objective blends a ranking (hinge) loss with optional squared-loss '
                'regularization (rank_ratio). Higher predicted risk scores indicate worse '
                'prognosis. Unlike tree ensembles, SSVM outputs risk rankings only — it does '
                'not produce individual survival curves S(t).\n\n'
                'Implementation in this pipeline\n'
                'Fitted via scikit-survival inside the standard imputation × scaling × '
                'feature-selection × model Pipeline. Feature scaling is strongly recommended. '
                'Requires: pip install scikit-survival.\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'SSVM participates in full combinatorial search. Grid/Random Search tunes '
                'alpha, rank_ratio, max_iter, and fit_intercept. '
                'Note: sksurv allows fit_intercept=True only when rank_ratio < 1; '
                'QuadML excludes invalid combinations from the search grid and reports the '
                'effective intercept in Best parameters. '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs include Harrell / Uno C-index '
                'and time-dependent AUC (1y–5y). Integrated Brier score and calibration curves '
                'require S(t) and are not available for SSVM. Random Search is recommended.\n\n'
                'Interpretability\n'
                '  • Global: permutation feature importance (PFI), PDP\n'
                '  • Local: ICE, SurvSHAP, Kernel SHAP, SurvivalLIME on risk scores\n'
                '  • Risk-score diagnostics in Visualization\n\n'
                'Advantages\n'
                '  • Fast linear learner with strong ranking performance on tabular data\n'
                '  • Handles high-dimensional sparse features when regularized (alpha)\n'
                '  • Native right-censoring support via survival-aware hinge loss\n'
                '  • Often competitive with Cox PH on linear signal with interactions absent\n\n'
                'Limitations\n'
                '  • Linear decision boundary — no non-linear effects without feature engineering\n'
                '  • No individual survival curves — C-index / td-AUC only for curve-based metrics\n'
                '  • Sensitive to feature scale; pair with Standard/Robust scaling in search\n'
                '  • May need higher max_iter on large cohorts (convergence warnings)'
            ),
            'DeepSurv': (
                'Overview\n'
                'DeepSurv is a deep learning generalization of the Cox proportional hazards '
                'model: a neural network learns a non-linear risk function from covariates '
                'while retaining the Cox partial-likelihood framework. Introduced by Katzman '
                'et al., it can discover feature interactions adaptively without hand-crafted '
                'covariate transforms. See the original project on GitHub (jaredleekatzman/DeepSurv).\n\n'
                'What it models\n'
                'Under the Cox PH structure, the hazard is:\n'
                '  λ(t | x) = λ₀(t) · exp(f_θ(x))\n'
                'where f_θ is a feed-forward neural network with parameters θ instead of a '
                'linear term X·β. The network is trained by minimizing the Cox partial '
                'likelihood (negative log-likelihood) on censored data. Risk scores rank '
                'subjects by relative event risk; baseline hazard can be estimated for '
                'survival curves after training.\n\n'
                'Implementation in this pipeline\n'
                'This GUI fits DeepSurv via pycox (CoxPH + PyTorch MLP) with ReLU hidden '
                'layers — conceptually aligned with the original DeepSurv paper but using '
                'modern PyTorch rather than Theano/Lasagne. Requires: pip install pycox torch '
                'torchtuples.\n\n'
                'Data required\n'
                '  • Duration (follow-up or survival time)\n'
                '  • Event indicator (1 = event, 0 = censored)\n'
                '  • Covariates (features after imputation, scaling, and feature selection)\n\n'
                'In this pipeline\n'
                'DeepSurv participates in full imputation × scaling × feature-selection × model '
                'search. Grid/Random Search tunes learning_rate, epochs, batch_size, and '
                'hidden_dim. Fit uses a validation holdout with early stopping when the cohort '
                'is large enough (patience follows Search Budget: shorter on Fast). '
                f'{_ADAPTIVE_SEARCH_HELP} Outputs include '
                'Harrell / Uno C-index, time-dependent AUC (1y–5y), integrated Brier score, '
                'and predicted risk / survival curves. Train/validation loss is monitored during '
                'fit for early stopping (not exported as a Results plot). '
                'Random Search is recommended — the full grid can be large.\n\n'
                'Interpretability\n'
                '  • Global: permutation feature importance (PFI), PDP\n'
                '  • Local: SurvSHAP, Kernel SHAP, SurvivalLIME on risk scores\n'
                '  • Less intrinsic interpretability than linear Cox PH coefficients\n\n'
                'Advantages\n'
                '  • Captures non-linear and interaction effects in tabular covariates\n'
                '  • No manual feature engineering for complex risk surfaces\n'
                '  • Scales to larger feature sets when regularized and tuned\n'
                '  • Concordance-based evaluation (C-index) aligns with ranking goals\n\n'
                'Limitations\n'
                '  • Needs sufficient sample size — deep models can overfit small cohorts\n'
                '  • Training is slower and less stable than Cox PH or tree ensembles\n'
                '  • Proportional hazards still assumed at the Cox likelihood level\n'
                '  • Hyperparameters (learning rate, epochs, architecture) require careful search\n'
                '  • GPU optional but PyTorch dependency adds install complexity'
            ),
        }
        return descriptions.get(
            model_name,
            f'{model_name}: time-to-event model with censoring.',
        )

    def get_survival_method_link(self, model_name):
        links = {
            'Kaplan-Meier': 'https://en.wikipedia.org/wiki/Kaplan%E2%80%93Meier_estimator',
            'Nelson-Aalen': 'https://en.wikipedia.org/wiki/Nelson%E2%80%93Aalen_estimator',
            'Cox Proportional Hazards': 'https://en.wikipedia.org/wiki/Proportional_hazards_model',
            'Weibull AFT': 'https://lifelines.readthedocs.io/en/latest/fitters/regression/WeibullAFTFitter.html',
            'Log-Normal AFT': 'https://lifelines.readthedocs.io/en/latest/fitters/regression/LogNormalAFTFitter.html',
            'Log-Logistic AFT': 'https://lifelines.readthedocs.io/en/latest/fitters/regression/LogLogisticAFTFitter.html',
            'Random Survival Forest (RSF)': 'https://scikit-survival.readthedocs.io/en/stable/user_guide/random-survival-forest.html',
            'DeepSurv': 'https://github.com/jaredleekatzman/DeepSurv',
            'Extra Survival Trees': 'https://scikit-survival.readthedocs.io/en/latest/api/sksurv.ensemble.ExtraSurvivalTrees.html',
            'Survival Gradient Boosting Machine (SGBM)': 'https://scikit-survival.readthedocs.io/en/stable/user_guide/boosting.html',
            'Survival Support Vector Machine (SSVM)': 'https://scikit-survival.readthedocs.io/en/stable/user_guide/survival-svm.html',
        }
        return links.get(model_name, 'https://lifelines.readthedocs.io/')
