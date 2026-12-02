# -*- coding: utf-8 -*-
"""
User-facing text for the Interpretability step (dialogs, export, plot titles).

TITLE_* constants are message box captions and the msg_* helpers build the
message bodies. Each message tells the user what to do next (Load files,
Prepare Explainer, Browse). Export file names and popup titles are built from
survival_loader.interpretability_plot_label.
"""
from __future__ import annotations

import re
from typing import Optional

from shared.app.survival_loader import interpretability_plot_label

TITLE_MISSING_FILES = 'Missing Files'
TITLE_NO_PIPELINES = 'No Pipelines Available'
TITLE_PIPELINE_NOT_FOUND = 'Pipeline Not Found'
TITLE_SESSION_NOT_READY = 'Session Not Ready'
TITLE_NO_METHOD = 'No Method Selected'
TITLE_LIBRARIES_MISSING = 'Libraries Missing'
TITLE_PREPARE_FAILED = 'Prepare Failed'
TITLE_EXPORT_FAILED = 'Export Failed'
TITLE_EXPORT_SUCCESS = 'Export Successful'
TITLE_PLOT_ERROR = 'Plot Error'
TITLE_PLOT_DISPLAY_ERROR = 'Plot Display Error'

_EXPORT_FILTERS = (
    'PNG Files (*.png);;PDF Files (*.pdf);;SVG Files (*.svg)'
)

INTERPRET_PIPELINE_NO_RESULTS_TEXT = (
    'No results available - please upload Final_Results file from Results section'
)


def msg_load_files_before_prepare() -> str:
    return (
    'Load the model (.pkl), training features, and a hold-out selected-features CSV first.\n\n'
    'The hold-out is Testing Features (default Train/Test split) or External Features '
    '(when the model was trained on all data).\n\n'
    'Use Select Pipeline → Load files, or Browse for each path manually.\n'
    'If search scored an external hold-out, Load files also fills External Features.'
    )


def msg_missing_files_for_plot() -> str:
    return (
        'Load the model, training features, and a hold-out selected-features CSV '
        '(Test, or External when there is no test split) before opening plots.\n\n'
        'Use Select Pipeline → Load files, or Browse for each path manually.'
    )


def msg_session_not_ready(method: Optional[str] = None) -> str:
    hint = f' for {method}' if method else ''
    return (
        f'Click Prepare Explainer{hint} before opening plots.\n\n'
        'The explainer runs once; then you can open any plot for that method.'
    )


def msg_no_pipelines() -> str:
    return (
        f'{INTERPRET_PIPELINE_NO_RESULTS_TEXT}.'
    )


def msg_pipeline_not_found(stem: str) -> str:
    return (
        f"Could not match pipeline '{stem}' to a results row.\n\n"
        'Reload results or pick another pipeline from the list.'
    )


def msg_missing_pipeline_artifacts(stem: str, missing_detail: str) -> str:
    return (
        f"Could not load all files for pipeline '{stem}'.\n\n"
        f'{missing_detail}\n\n'
        'Run classification search for this pipeline, or use Browse to select files manually.'
    )


def msg_prepare_failed(error: str) -> str:
    summary = (error or 'Unknown error').strip().splitlines()[0]
    return (
        'Prepare Explainer could not finish.\n\n'
        f'{summary}\n\n'
        'Check that files match the selected pipeline and try again.'
    )


def msg_plot_data_unavailable() -> str:
    return (
        'Plot data is not available.\n\n'
        'Click Prepare Explainer, then open the plot again.'
    )


def msg_export_success(path: str, dpi: int) -> str:
    ext = (path.rsplit('.', 1)[-1] if '.' in path else '').lower()
    if ext in ('pdf', 'svg'):
        detail = f'Vector format ({ext.upper()}) — resolution-independent.'
    else:
        detail = f'Resolution: {dpi} DPI (PNG / raster exports).'
    return f'Plot saved to:\n{path}\n\n{detail}'


def msg_export_no_plot() -> str:
    return 'No plot found to export. Wait until the plot finishes rendering, then try again.'


def msg_export_widget_missing() -> str:
    return 'Plot widget not found. Close and reopen the plot, then export again.'


def msg_export_failed(error: str) -> str:
    summary = (error or 'Unknown error').strip().splitlines()[0]
    return f'Could not export plot:\n\n{summary}'


def interpretability_export_default_filename(
    method: str,
    plot_id: str,
    gui_mode: str,
) -> str:
    """Human-readable default export stem, e.g. ``SHAP_Summary_Plot``."""
    label = interpretability_plot_label(method, plot_id, gui_mode)

    def _safe(part: str) -> str:
        text = re.sub(r'[^\w\-]+', '_', (part or '').strip())
        return re.sub(r'_+', '_', text).strip('_')

    method_part = _safe(method)
    label_part = _safe(label)
    if method_part and label_part:
        return f'{method_part}_{label_part}'
    return _safe(label or plot_id or 'interpretability_plot')


def interpretability_export_filters() -> str:
    return _EXPORT_FILTERS


def interpretability_popup_title(method: str, plot_id: str, gui_mode: str) -> str:
    """Human-readable popup title: the method followed by the plot label."""
    label = interpretability_plot_label(method, plot_id, gui_mode)
    return f'{method} — {label}'
