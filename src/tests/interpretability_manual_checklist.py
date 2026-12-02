# -*- coding: utf-8 -*-
"""
Manual regression checklist for Classification Interpretability.

Run through these steps after changes to InterpretabilityGUI, artifacts, or plot
handlers. Each item should pass before release.
"""
from __future__ import annotations

from typing import Tuple

INTERPRETABILITY_MANUAL_REGRESSION_CHECKLIST: Tuple[str, ...] = (
    'Results: load Final_Results.csv; pipeline combo populates in Interpretability.',
    'Pipeline picker: Select Pipeline → Load files fills .pkl, train CSV, test CSV.',
    'Missing artifacts: pick a pipeline with no on-disk files → clear warning, Browse still works.',
    'Prepare Explainer: SHAP session reaches "Session ready"; plot buttons enable.',
    'Plot without prepare: open plot before Prepare → Session Not Ready message.',
    'Cached plots: open Summary Plot then Bar Plot → second plot opens without full re-run.',
    'SHAP config: change Top features → Prepare again → plots respect new count.',
    'LIME config: Explain on + class combo (multi-class) in Plot Config before Prepare; Instance/ID under Local Explanations.',
    'Permutation config: Train vs Test split changes importance ranking.',
    'PDP/ICE (binary): primary + second feature combos populate after Prepare.',
    'Multi-class: Class label visible before Prepare Explainer; PDP and ICE hidden (no warning banner).',
    'Grouped plots: SHAP sections (Global Explanations / Local Explanations / Dependence Scatter Plot) all open.',
    'Export: Save Plot As uses readable default name; PNG saves at 300 DPI.',
    'Clear files: resets paths, disables plots, clears session cache.',
    'Mode switch: Classification → Regression → back restores saved file paths per mode.',
    'Theme toggle: banners, session badge, and plot buttons restyle in dark/light mode.',
    'ROC/CM: not in Interpretability method list; guide points to Visualization.',
)
