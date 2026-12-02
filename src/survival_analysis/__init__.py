# -*- coding: utf-8 -*-
"""
Survival Analysis pipeline package.

Exported here: survival_config constants, survival_validation helpers and SurvivalModels.
survival_gui: SurvivalGUI model selection widget (loaded via shared.app.survival_loader)
search_survival: combinatorial search engine
Survival plots, metrics, interpretability and Results / Visualization integration
Time / event column hooks for File Selection live in main_window.py (survival_validation helpers).
"""

from .survival_config import (
    DEFAULT_EVENT_POSITIVE,
    DEFAULT_SURVIVAL_CONFIG,
    SURVIVAL_MODEL_CATALOG,
    SURVIVAL_GUI_SECTION_ORDER,
    SURVIVAL_MODEL_DISPLAY_ORDER,
    SURVIVAL_MODELS_REQUIRING_FEATURES,
    SURVIVAL_MODELS_DESCRIPTIVE_ONLY,
    get_model_catalog_entry,
)
from .survival_validation import (
    SurvivalColumnRoles,
    suggest_event_column,
    suggest_time_column,
    validate_survival_dataframe,
    build_survival_frame,
)
from .survival_models import SurvivalModels

__all__ = [
    'DEFAULT_EVENT_POSITIVE',
    'DEFAULT_SURVIVAL_CONFIG',
    'SURVIVAL_MODEL_CATALOG',
    'SURVIVAL_GUI_SECTION_ORDER',
    'SURVIVAL_MODEL_DISPLAY_ORDER',
    'SURVIVAL_MODELS_REQUIRING_FEATURES',
    'SURVIVAL_MODELS_DESCRIPTIVE_ONLY',
    'get_model_catalog_entry',
    'SurvivalColumnRoles',
    'suggest_event_column',
    'suggest_time_column',
    'validate_survival_dataframe',
    'build_survival_frame',
    'SurvivalModels',
]
